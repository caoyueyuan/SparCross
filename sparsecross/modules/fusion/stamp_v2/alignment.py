"""Receiver-side sparse STAMP 2.0 pose candidate generation."""

import math
import operator
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from sparsecross.modules import BaseModule

from .candidates import (
    deduplicate_candidates,
    normalized_pose_error,
    select_oracle_candidate,
    soft_oracle_target,
)
from .geometry import SE2SolveResult, SE2SolveStatus, solve_weighted_se2
from .matching import SparseMatchResult, build_sparse_correspondences
from .memory import TemporalLandmarks, aggregate_temporal_landmarks
from .reliability import (
    STAMPReliabilityModule,
    compute_gate_b_losses,
)
from .se2 import (
    left_compose_planar_4x4,
    matrix_to_xyyaw,
    wrap_angle,
    xyyaw_to_matrix,
)


_MEMORY_KEYS = (
    "boxes",
    "scores",
    "anchor_embeddings",
    "anchor_velo",
    "anchor_timestamp",
    "anchor_pose",
    "anchor_valid",
)


def select_quality_candidate(
        quality: Tensor, valid: Tensor, canonical: Tensor) -> Tensor:
    """Select the best usable pose using geometry-only quality scores.

    The reported pose is candidate zero with quality zero. A correction must
    have positive quality to replace it. This rule uses no pose ground truth
    and no learned reliability scores.
    """
    usable = valid & canonical & torch.isfinite(quality)
    scores = quality.masked_fill(~usable, float("-inf"))
    return scores.argmax(dim=-1)


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_scalar(value, name: str, *, minimum: float = 0.0) -> float:
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return value


def _prediction_dict(container) -> Optional[Dict]:
    if not isinstance(container, dict):
        return None
    predictions = container.get("preds")
    return predictions if isinstance(predictions, dict) else None


def _select_prediction_rows(predictions, max_boxes: int, device) -> Tuple[Tensor, Tensor, Tensor]:
    boxes_out = torch.zeros(max_boxes, 7, dtype=torch.float32, device=device)
    scores_out = torch.zeros(max_boxes, dtype=torch.float32, device=device)
    valid_out = torch.zeros(max_boxes, dtype=torch.bool, device=device)
    if not isinstance(predictions, dict):
        return boxes_out, scores_out, valid_out

    boxes = predictions.get("box")
    if not isinstance(boxes, Tensor) or boxes.ndim != 2 or boxes.shape[-1] < 7:
        return boxes_out, scores_out, valid_out
    boxes = boxes.to(device=device, dtype=torch.float32)
    count = boxes.shape[0]
    scores = predictions.get("scr")
    has_scores = isinstance(scores, Tensor)
    if has_scores:
        if scores.ndim == 2 and scores.shape[-1] == 1:
            scores = scores[:, 0]
        if scores.ndim != 1 or scores.shape[0] != count:
            return boxes_out, scores_out, valid_out
        scores = scores.to(device=device, dtype=torch.float32)
        eligible = torch.isfinite(scores) & (scores > 0.0)
    else:
        scores = torch.ones(count, dtype=torch.float32, device=device)
        eligible = torch.ones(count, dtype=torch.bool, device=device)

    finite_geometry = (
        torch.isfinite(boxes[:, :2]).all(dim=-1)
        & torch.isfinite(boxes[:, 6])
    )
    eligible = eligible & finite_geometry
    indices = torch.arange(count, device=device, dtype=torch.long)[eligible]
    if has_scores and indices.shape[0] > 0:
        order = torch.argsort(scores[indices], descending=True, stable=True)
        indices = indices[order]
    indices = indices[:max_boxes]
    selected_count = indices.shape[0]
    boxes_out[:selected_count] = boxes[indices, :7]
    scores_out[:selected_count] = scores[indices]
    valid_out[:selected_count] = True
    return boxes_out, scores_out, valid_out


def _select_temporal_rows(
    boxes: Tensor,
    scores: Tensor,
    valid: Tensor,
    frame_support: Tensor,
    max_boxes: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    device = boxes.device
    boxes_out = torch.zeros(max_boxes, 7, dtype=torch.float32, device=device)
    scores_out = torch.zeros(max_boxes, dtype=torch.float32, device=device)
    valid_out = torch.zeros(max_boxes, dtype=torch.bool, device=device)
    support_out = torch.zeros(max_boxes, dtype=torch.float32, device=device)
    eligible = (
        valid.to(dtype=torch.bool)
        & torch.isfinite(boxes[:, :2]).all(dim=-1)
        & torch.isfinite(boxes[:, 6])
        & torch.isfinite(scores)
        & (scores > 0.0)
        & torch.isfinite(frame_support)
    )
    indices = torch.arange(boxes.shape[0], device=device, dtype=torch.long)[eligible]
    if indices.shape[0] > 0:
        order = torch.argsort(scores[indices], descending=True, stable=True)
        indices = indices[order]
    indices = indices[:max_boxes]
    selected_count = indices.shape[0]
    boxes_out[:selected_count] = boxes[indices, :7].to(dtype=torch.float32)
    scores_out[:selected_count] = scores[indices].to(dtype=torch.float32)
    valid_out[:selected_count] = True
    support_out[:selected_count] = frame_support[indices].to(dtype=torch.float32)
    return boxes_out, scores_out, valid_out, support_out


def _memory_signature(memory) -> Optional[Tuple[int, int, int]]:
    if not isinstance(memory, dict) or not all(key in memory for key in _MEMORY_KEYS):
        return None
    values = [memory[key] for key in _MEMORY_KEYS]
    if not all(isinstance(value, Tensor) for value in values):
        return None
    boxes = memory["boxes"]
    scores = memory["scores"]
    embeddings = memory["anchor_embeddings"]
    velocity = memory["anchor_velo"]
    age = memory["anchor_timestamp"]
    pose = memory["anchor_pose"]
    valid = memory["anchor_valid"]
    if boxes.ndim != 3 or boxes.shape[-1] != 7:
        return None
    length, anchors = boxes.shape[:2]
    if scores.shape != (length, anchors):
        return None
    if embeddings.ndim != 3 or embeddings.shape[:2] != (length, anchors):
        return None
    if velocity.shape != (length, anchors, 2):
        return None
    if age.shape not in ((length, anchors), (length, anchors, 1)):
        return None
    if pose.shape != (length, anchors, 4, 4):
        return None
    if valid.shape != (length, anchors):
        return None
    return length, anchors, embeddings.shape[-1]


def _aggregate_memory_batch(memories: Sequence, device) -> Tuple[Optional[TemporalLandmarks], int]:
    signatures = [_memory_signature(memory) for memory in memories]
    template = next((signature for signature in signatures if signature is not None), None)
    if template is None:
        return None, 0
    length, anchors, descriptor_dim = template

    rows = {key: [] for key in _MEMORY_KEYS}
    for memory, signature in zip(memories, signatures):
        if signature is None:
            rows["boxes"].append(torch.zeros(length, anchors, 7, device=device))
            rows["scores"].append(torch.zeros(length, anchors, device=device))
            rows["anchor_embeddings"].append(
                torch.zeros(length, anchors, descriptor_dim, device=device))
            rows["anchor_velo"].append(torch.zeros(length, anchors, 2, device=device))
            rows["anchor_timestamp"].append(
                torch.zeros(length, anchors, 1, device=device))
            rows["anchor_pose"].append(
                torch.eye(4, device=device).reshape(1, 1, 4, 4).expand(
                    length, anchors, -1, -1).clone())
            rows["anchor_valid"].append(
                torch.zeros(length, anchors, dtype=torch.bool, device=device))
            continue
        if signature != template:
            raise ValueError("STAMP memory tensors must share one fixed shape")
        rows["boxes"].append(memory["boxes"].to(device=device, dtype=torch.float32))
        rows["scores"].append(memory["scores"].to(device=device, dtype=torch.float32))
        rows["anchor_embeddings"].append(
            memory["anchor_embeddings"].to(device=device, dtype=torch.float32))
        rows["anchor_velo"].append(
            memory["anchor_velo"].to(device=device, dtype=torch.float32))
        age = memory["anchor_timestamp"].to(device=device, dtype=torch.float32)
        if age.ndim == 2:
            age = age.unsqueeze(-1)
        rows["anchor_timestamp"].append(age)
        rows["anchor_pose"].append(
            memory["anchor_pose"].to(device=device, dtype=torch.float32))
        rows["anchor_valid"].append(
            memory["anchor_valid"].to(device=device, dtype=torch.bool))

    temporal = aggregate_temporal_landmarks(
        torch.stack(rows["boxes"]),
        torch.stack(rows["scores"]),
        torch.stack(rows["anchor_embeddings"]),
        torch.stack(rows["anchor_velo"]),
        torch.stack(rows["anchor_timestamp"]),
        torch.stack(rows["anchor_pose"]),
        torch.stack(rows["anchor_valid"]),
    )
    return temporal, length


def _entropy_evidence(match: SparseMatchResult, threshold: float) -> Tuple[Tensor, Tensor]:
    matched_rows = match.pair_mask.any(dim=-1)
    matched_count = matched_rows.sum(dim=-1)
    entropy_sum = torch.where(
        matched_rows,
        match.match_entropy,
        torch.zeros_like(match.match_entropy),
    ).sum(dim=-1)
    mean_entropy = entropy_sum / matched_count.clamp_min(1)
    entropy_valid = (
        (matched_count > 0)
        & torch.isfinite(mean_entropy)
        & (mean_entropy <= threshold)
    )
    return mean_entropy, entropy_valid


def _empty_temporal_solve(pair_count: int, device) -> SE2SolveResult:
    zeros = torch.zeros(pair_count, dtype=torch.float32, device=device)
    return SE2SolveResult(
        delta_xyyaw=torch.zeros(pair_count, 3, dtype=torch.float32, device=device),
        delta_transform=torch.eye(3, dtype=torch.float32, device=device).expand(
            pair_count, -1, -1).clone(),
        valid=torch.zeros(pair_count, dtype=torch.bool, device=device),
        status=torch.full(
            (pair_count,), int(SE2SolveStatus.INSUFFICIENT_SUPPORT),
            dtype=torch.long, device=device),
        weight_sum=zeros,
        match_count=torch.zeros(pair_count, dtype=torch.long, device=device),
        effective_support=zeros,
        rmse_before=zeros,
        rmse_after=zeros,
        rotation_coherence=zeros,
    )


def _typed_empty_metadata(pose: Tensor) -> Dict:
    device, dtype = pose.device, pose.dtype
    return {
        "agent_ids": (),
        "candidate_pose": torch.empty(0, 3, 4, 4, device=device, dtype=dtype),
        "candidate_valid": torch.empty(0, 3, device=device, dtype=torch.bool),
        "candidate_canonical": torch.empty(0, 3, device=device, dtype=torch.bool),
        "candidate_alias_to": torch.empty(0, 3, device=device, dtype=torch.long),
        "candidate_support_types": torch.empty(
            0, 3, 3, device=device, dtype=torch.bool),
        "candidate_quality": torch.empty(0, 3, device=device, dtype=torch.float32),
        "effective_support": torch.empty(0, 2, device=device, dtype=torch.float32),
        "rmse_before": torch.empty(0, 2, device=device, dtype=torch.float32),
        "rmse_after": torch.empty(0, 2, device=device, dtype=torch.float32),
        "solver_status": torch.empty(0, 2, device=device, dtype=torch.long),
        "mean_match_entropy": torch.empty(0, 2, device=device, dtype=torch.float32),
        "entropy_valid": torch.empty(0, 2, device=device, dtype=torch.bool),
        "selected_index": torch.empty(0, device=device, dtype=torch.long),
        "oracle_index": torch.empty(0, device=device, dtype=torch.long),
        "gt_valid": torch.empty(0, device=device, dtype=torch.bool),
        "gt_pose_vec": torch.empty(0, 3, device=device, dtype=dtype),
        "oracle_error": torch.empty(0, device=device, dtype=torch.float32),
        "reported_error_xyyaw": torch.empty(0, 3, device=device, dtype=dtype),
        "oracle_error_xyyaw": torch.empty(0, 3, device=device, dtype=dtype),
    }


def attach_ground_truth_metadata(
    meta: Dict,
    ego_pose_gt,
    collaborator_supervision,
) -> Dict:
    """Attach training/evaluation-only pose targets to inference metadata.

    The alignment forward path deliberately does not call this helper in
    learned/raw modes.  Keeping this operation outside the deployed inference
    graph prevents ground-truth poses from becoming accidental model inputs.
    """
    if not isinstance(meta, dict) or "candidate_pose" not in meta:
        return meta
    candidate_pose = meta["candidate_pose"]
    pair_count = candidate_pose.shape[0]
    device, dtype = candidate_pose.device, candidate_pose.dtype
    agent_ids = tuple(meta.get("agent_ids", ()))
    if len(agent_ids) != pair_count:
        raise ValueError("alignment metadata agent_ids must match candidate rows")

    gt_vectors = []
    gt_valid_rows = []
    for agent_id in agent_ids:
        coop_gt = None
        if isinstance(collaborator_supervision, dict):
            entry = collaborator_supervision.get(agent_id)
            if isinstance(entry, dict):
                coop_gt = entry.get("pose_gt")
        valid_gt = (
            STAMPSparsePoseAlign._valid_gt_pose(ego_pose_gt)
            and STAMPSparsePoseAlign._valid_gt_pose(coop_gt)
        )
        if valid_gt:
            gt_vectors.append(matrix_to_xyyaw(
                torch.linalg.inv(ego_pose_gt) @ coop_gt).to(
                    device=device, dtype=dtype))
            gt_valid_rows.append(True)
        else:
            gt_vectors.append(torch.full(
                (3,), torch.nan, device=device, dtype=dtype))
            gt_valid_rows.append(False)

    if pair_count:
        gt_pose_vec = torch.stack(gt_vectors)
    else:
        gt_pose_vec = torch.empty(0, 3, device=device, dtype=dtype)
    gt_valid = torch.tensor(gt_valid_rows, dtype=torch.bool, device=device)
    candidate_vec = matrix_to_xyyaw(candidate_pose)
    canonical = meta["candidate_canonical"].to(dtype=torch.bool)
    oracle_mask = canonical & gt_valid[:, None]
    _, oracle_index, internal_oracle_error = select_oracle_candidate(
        candidate_vec, gt_pose_vec, oracle_mask)
    oracle_index = torch.where(
        gt_valid, oracle_index, torch.zeros_like(oracle_index))
    oracle_error = torch.where(
        gt_valid,
        internal_oracle_error,
        torch.full_like(internal_oracle_error, torch.nan),
    )
    pair_indices = torch.arange(pair_count, device=device)
    oracle_vec = candidate_vec[pair_indices, oracle_index]
    reported_error = torch.cat((
        candidate_vec[:, 0, :2] - gt_pose_vec[:, :2],
        wrap_angle(candidate_vec[:, 0, 2] - gt_pose_vec[:, 2]).unsqueeze(-1),
    ), dim=-1)
    oracle_component_error = torch.cat((
        oracle_vec[:, :2] - gt_pose_vec[:, :2],
        wrap_angle(oracle_vec[:, 2] - gt_pose_vec[:, 2]).unsqueeze(-1),
    ), dim=-1)
    nan_components = torch.full_like(reported_error, torch.nan)

    meta.update({
        "oracle_index": oracle_index,
        "gt_valid": gt_valid,
        "gt_pose_vec": gt_pose_vec,
        "oracle_error": oracle_error,
        "reported_error_xyyaw": torch.where(
            gt_valid[:, None], reported_error, nan_components),
        "oracle_error_xyyaw": torch.where(
            gt_valid[:, None], oracle_component_error, nan_components),
    })
    return meta


class STAMPSparsePoseAlign(BaseModule):
    """Generate reported, current-consensus and temporal-consensus hypotheses."""

    def __init__(
        self,
        selection_mode="raw",
        candidate_mode="full",
        min_boxes=3,
        max_boxes=64,
        max_corr_distance=8.0,
        max_corr_yaw=10.0,
        match_distance=8.0,
        match_yaw=15.0,
        max_match_entropy=0.85,
        disable_align=False,
        hypothesis_mask=None,
        reliability_weighting_mode="learned",
        reliability_gate_enabled=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if selection_mode not in ("raw", "oracle", "learned", "quality"):
            raise ValueError(
                "selection_mode must be 'raw', 'oracle', 'learned', or 'quality'")
        if candidate_mode not in ("full", "current_only", "temporal_only", "reported_only"):
            raise ValueError(
                "candidate_mode must be 'full', 'current_only', "
                "'temporal_only', or 'reported_only'")
        self.selection_mode = selection_mode
        self.candidate_mode = candidate_mode
        if hypothesis_mask is not None:
            if (len(hypothesis_mask) != 3
                    or any(type(v) is not bool for v in hypothesis_mask)
                    or not any(hypothesis_mask)):
                raise ValueError("hypothesis_mask must contain three booleans, at least one true")
            if candidate_mode != "full":
                raise ValueError("hypothesis_mask requires candidate_mode='full'")
            hypothesis_mask = tuple(hypothesis_mask)
        self.hypothesis_mask = hypothesis_mask
        self.min_boxes = _positive_integer(min_boxes, "min_boxes")
        self.max_boxes = _positive_integer(max_boxes, "max_boxes")
        if self.min_boxes > self.max_boxes:
            raise ValueError("min_boxes cannot exceed max_boxes")
        self.max_corr_distance = _finite_scalar(
            max_corr_distance, "max_corr_distance")
        self.match_distance = _finite_scalar(match_distance, "match_distance")
        self.max_corr_yaw = math.radians(
            _finite_scalar(max_corr_yaw, "max_corr_yaw"))
        self.match_yaw = math.radians(_finite_scalar(match_yaw, "match_yaw"))
        self.max_match_entropy = _finite_scalar(
            max_match_entropy, "max_match_entropy")
        self.disable_align = bool(disable_align)

        self.reliability: Optional[STAMPReliabilityModule] = None
        if self.selection_mode == "learned":
            self.reliability = STAMPReliabilityModule(
                feature_dim=kwargs.pop("reliability_feature_dim", 16),
                hidden_dim=kwargs.pop("reliability_hidden_dim", 64),
                gate_hidden_dim=kwargs.pop("reliability_gate_hidden_dim", 32),
                temperature=kwargs.pop("reliability_temperature", 0.25),
                weighting_mode=reliability_weighting_mode,
                gate_enabled=reliability_gate_enabled,
            )
            self._loss_weights = {
                "pose": float(kwargs.pop("reliability_loss_pose_weight", 1.0)),
                "kl": float(kwargs.pop("reliability_loss_kl_weight", 0.5)),
                "nll": float(kwargs.pop("reliability_loss_nll_weight", 0.1)),
                "gate": float(kwargs.pop("reliability_loss_gate_weight", 0.5)),
                "identity": float(kwargs.pop("reliability_loss_identity_weight", 0.1)),
            }

    @staticmethod
    def _validate_pose(pose, name: str) -> None:
        if not isinstance(pose, Tensor) or pose.shape != (4, 4):
            raise ValueError(f"{name} must be a 4x4 tensor")
        if not pose.is_floating_point() or not torch.isfinite(pose).all():
            raise ValueError(f"{name} must be finite and floating point")
        determinant = torch.linalg.det(pose)
        if not torch.isfinite(determinant) or determinant.abs() <= 1e-8:
            raise ValueError(f"{name} must be invertible")

    @staticmethod
    def _valid_gt_pose(pose) -> bool:
        if not isinstance(pose, Tensor) or pose.shape != (4, 4):
            return False
        if not pose.is_floating_point() or not torch.isfinite(pose).all():
            return False
        determinant = torch.linalg.det(pose)
        return bool(torch.isfinite(determinant) & (determinant.abs() > 1e-8))

    def forward(
        self,
        ego_poses,
        coop_feats,
        ego_dets,
        ego_memory,
        ego_pose_gts=None,
        coop_pose_gts=None,
        **kwargs,
    ):
        batch_size = len(ego_poses)
        if ego_pose_gts is None:
            ego_pose_gts = [None] * batch_size
        if coop_pose_gts is None:
            coop_pose_gts = [{} for _ in range(batch_size)]
        gather_inputs = (
            ego_poses,
            coop_feats,
            ego_dets,
            ego_memory,
            ego_pose_gts,
            coop_pose_gts,
        )
        if any(len(values) != batch_size for values in gather_inputs):
            raise ValueError("all six gather input lists must have equal length")
        for batch_index, ego_pose in enumerate(ego_poses):
            self._validate_pose(ego_pose, f"ego_poses[{batch_index}]")

        sample_counts = [len(response) for response in coop_feats]
        pair_count = sum(sample_counts)
        if pair_count == 0:
            return {
                "T_c2e": [None for _ in range(batch_size)],
                "alignment_meta": [
                    _typed_empty_metadata(pose) for pose in ego_poses],
            }

        first_pose = ego_poses[0]
        device = first_pose.device
        if any(pose.device != device for pose in ego_poses):
            raise ValueError("all gathered poses must share one device")

        ego_inverse = []
        for ego_pose in ego_poses:
            ego_inverse.append(torch.linalg.inv(ego_pose))

        sample_indices = []
        agent_ids = [[] for _ in range(batch_size)]
        collaborator_poses = []
        raw_relative = []
        source_boxes = []
        source_scores = []
        source_valid = []
        current_targets_by_sample = []
        for detection in ego_dets:
            target = _select_prediction_rows(
                _prediction_dict(detection), self.max_boxes, device)
            current_targets_by_sample.append(target)

        for batch_index, response in enumerate(coop_feats):
            if not isinstance(response, dict):
                raise ValueError("each received_response entry must be a dictionary")
            for agent_id, cpm in response.items():
                if not isinstance(cpm, dict) or "pose" not in cpm:
                    raise ValueError("each collaborator response must contain pose")
                collaborator_pose = cpm["pose"]
                self._validate_pose(collaborator_pose, f"response[{agent_id}].pose")
                if collaborator_pose.device != device:
                    raise ValueError("all gathered poses must share one device")
                sample_indices.append(batch_index)
                agent_ids[batch_index].append(agent_id)
                collaborator_poses.append(collaborator_pose)
                raw_relative.append(ego_inverse[batch_index] @ collaborator_pose)
                boxes, scores, valid = _select_prediction_rows(
                    _prediction_dict(cpm), self.max_boxes, device)
                source_boxes.append(boxes)
                source_scores.append(scores)
                source_valid.append(valid)

        raw_pose = torch.stack(raw_relative)
        collaborator_pose = torch.stack(collaborator_poses)
        source_boxes = torch.stack(source_boxes)
        source_scores = torch.stack(source_scores)
        source_valid = torch.stack(source_valid)
        current_target_boxes = torch.stack([
            current_targets_by_sample[index][0] for index in sample_indices])
        current_target_scores = torch.stack([
            current_targets_by_sample[index][1] for index in sample_indices])
        current_target_valid = torch.stack([
            current_targets_by_sample[index][2] for index in sample_indices])

        raw_planar = xyyaw_to_matrix(matrix_to_xyyaw(raw_pose)).to(dtype=torch.float32)
        current_match = build_sparse_correspondences(
            source_boxes,
            current_target_boxes,
            raw_planar,
            src_scores=source_scores,
            tgt_scores=current_target_scores,
            src_descriptors=None,
            tgt_descriptors=None,
            src_mask=source_valid,
            tgt_mask=current_target_valid,
            max_distance=self.match_distance,
            max_yaw=self.match_yaw,
        )
        current_solve = solve_weighted_se2(
            current_match.transformed_src_xy,
            current_target_boxes[..., :2],
            current_match.pair_weight,
            current_match.pair_mask,
            min_matches=self.min_boxes,
            max_translation=self.max_corr_distance,
            max_yaw=self.max_corr_yaw,
        )
        current_entropy, current_entropy_valid = _entropy_evidence(
            current_match, self.max_match_entropy)
        current_valid = current_solve.valid & current_entropy_valid
        if self.disable_align:
            current_valid = torch.zeros_like(current_valid)
        current_corrected = left_compose_planar_4x4(
            current_solve.delta_transform, raw_pose)
        current_pose = torch.where(
            current_valid[:, None, None], current_corrected, raw_pose)

        temporal, memory_length = _aggregate_memory_batch(ego_memory, device)
        temporal_solve = _empty_temporal_solve(pair_count, device)
        temporal_entropy = torch.zeros(pair_count, device=device)
        temporal_entropy_valid = torch.zeros(
            pair_count, dtype=torch.bool, device=device)
        temporal_valid = torch.zeros(pair_count, dtype=torch.bool, device=device)
        temporal_pose = raw_pose
        temporal_frame_evidence = torch.zeros(pair_count, device=device)
        if temporal is not None:
            temporal_by_sample = [
                _select_temporal_rows(
                    temporal.boxes[index],
                    temporal.scores[index],
                    temporal.valid[index],
                    temporal.frame_support[index],
                    self.max_boxes,
                )
                for index in range(batch_size)
            ]
            temporal_target_boxes = torch.stack([
                temporal_by_sample[index][0] for index in sample_indices])
            temporal_target_scores = torch.stack([
                temporal_by_sample[index][1] for index in sample_indices])
            temporal_target_valid = torch.stack([
                temporal_by_sample[index][2] for index in sample_indices])
            temporal_target_support = torch.stack([
                temporal_by_sample[index][3] for index in sample_indices])
            collaborator_planar = xyyaw_to_matrix(
                matrix_to_xyyaw(collaborator_pose)).to(dtype=torch.float32)
            temporal_match = build_sparse_correspondences(
                source_boxes,
                temporal_target_boxes,
                collaborator_planar,
                src_scores=source_scores,
                tgt_scores=temporal_target_scores,
                src_descriptors=None,
                tgt_descriptors=None,
                src_mask=source_valid,
                tgt_mask=temporal_target_valid,
                max_distance=self.match_distance,
                max_yaw=self.match_yaw,
            )
            temporal_solve = solve_weighted_se2(
                temporal_match.transformed_src_xy,
                temporal_target_boxes[..., :2],
                temporal_match.pair_weight,
                temporal_match.pair_mask,
                min_matches=self.min_boxes,
                max_translation=self.max_corr_distance,
                max_yaw=self.max_corr_yaw,
            )
            temporal_entropy, temporal_entropy_valid = _entropy_evidence(
                temporal_match, self.max_match_entropy)
            temporal_valid = temporal_solve.valid & temporal_entropy_valid
            if self.disable_align:
                temporal_valid = torch.zeros_like(temporal_valid)

            corrected_global = left_compose_planar_4x4(
                temporal_solve.delta_transform, collaborator_pose)
            ego_inverse_pairs = torch.stack([
                ego_inverse[index] for index in sample_indices])
            provisional = ego_inverse_pairs @ corrected_global
            provisional_planar = xyyaw_to_matrix(matrix_to_xyyaw(provisional))
            relative_delta = provisional_planar @ torch.linalg.inv(raw_planar)
            temporal_corrected = left_compose_planar_4x4(relative_delta, raw_pose)
            temporal_pose = torch.where(
                temporal_valid[:, None, None], temporal_corrected, raw_pose)

            matched_weight = torch.where(
                temporal_match.pair_mask,
                temporal_match.pair_weight,
                torch.zeros_like(temporal_match.pair_weight),
            )
            support_numerator = (
                matched_weight
                * temporal_target_support[:, None, :]
            ).sum(dim=(1, 2))
            temporal_frame_evidence = support_numerator / matched_weight.sum(
                dim=(1, 2)).clamp_min(1e-6)

        candidate_pose = torch.stack((raw_pose, current_pose, temporal_pose), dim=1)
        candidate_valid = torch.stack((
            torch.ones(pair_count, dtype=torch.bool, device=device),
            current_valid,
            temporal_valid,
        ), dim=-1)
        # Candidate ablations keep the same trained reliability head and
        # response protocol while masking only the geometric source under
        # study.  The reported pose remains the mandatory safe hypothesis.
        if self.candidate_mode in ("temporal_only", "reported_only"):
            candidate_valid[:, 1] = False
        if self.candidate_mode in ("current_only", "reported_only"):
            candidate_valid[:, 2] = False
        if self.hypothesis_mask is not None:
            candidate_valid &= torch.tensor(
                self.hypothesis_mask, device=device, dtype=torch.bool)[None, :]
        effective_support = torch.stack((
            current_solve.effective_support,
            temporal_solve.effective_support,
        ), dim=-1)
        rmse_before = torch.stack((
            current_solve.rmse_before,
            temporal_solve.rmse_before,
        ), dim=-1)
        rmse_after = torch.stack((
            current_solve.rmse_after,
            temporal_solve.rmse_after,
        ), dim=-1)
        solver_status = torch.stack((
            current_solve.status,
            temporal_solve.status,
        ), dim=-1)
        mean_match_entropy = torch.stack((
            current_entropy,
            temporal_entropy,
        ), dim=-1)
        entropy_valid = torch.stack((
            current_entropy_valid,
            temporal_entropy_valid,
        ), dim=-1)

        match_scale = max(self.match_distance, 1e-6)
        support_scale = float(max(self.max_boxes, 1))
        current_quality = (
            -current_solve.rmse_after / match_scale
            + 0.5 * (current_solve.effective_support / support_scale).clamp(0.0, 1.0)
        )
        frame_scale = float(max(memory_length, 1))
        temporal_quality = (
            -temporal_solve.rmse_after / match_scale
            + 0.25 * (temporal_solve.effective_support / support_scale).clamp(0.0, 1.0)
            + 0.25 * (temporal_frame_evidence / frame_scale).clamp(0.0, 1.0)
        )
        current_quality = torch.where(
            current_valid & torch.isfinite(current_quality),
            current_quality,
            torch.zeros_like(current_quality),
        )
        temporal_quality = torch.where(
            temporal_valid & torch.isfinite(temporal_quality),
            temporal_quality,
            torch.zeros_like(temporal_quality),
        )
        candidate_quality = torch.stack((
            torch.zeros(pair_count, device=device),
            current_quality,
            temporal_quality,
        ), dim=-1)
        candidate_vec = matrix_to_xyyaw(candidate_pose)
        dedup = deduplicate_candidates(
            candidate_vec, candidate_valid, candidate_quality,
            retain_reported=self.hypothesis_mask is None or self.hypothesis_mask[0])

        gt_vectors = []
        gt_valid_rows = []
        for record_index, batch_index in enumerate(sample_indices):
            ego_gt = ego_pose_gts[batch_index]
            supervision = coop_pose_gts[batch_index]
            agent_id = agent_ids[batch_index][
                record_index - sum(sample_counts[:batch_index])]
            coop_gt = None
            if isinstance(supervision, dict):
                entry = supervision.get(agent_id)
                if isinstance(entry, dict):
                    coop_gt = entry.get("pose_gt")
            valid_gt = self._valid_gt_pose(ego_gt) and self._valid_gt_pose(coop_gt)
            if valid_gt:
                gt_vectors.append(matrix_to_xyyaw(
                    torch.linalg.inv(ego_gt) @ coop_gt).to(
                        device=device, dtype=raw_pose.dtype))
                gt_valid_rows.append(True)
            else:
                gt_vectors.append(torch.full(
                    (3,), torch.nan, device=device, dtype=raw_pose.dtype))
                gt_valid_rows.append(False)
        gt_pose_vec = torch.stack(gt_vectors)
        gt_valid = torch.tensor(gt_valid_rows, dtype=torch.bool, device=device)
        oracle_mask = dedup.canonical_mask & gt_valid[:, None]
        _, oracle_index, internal_oracle_error = select_oracle_candidate(
            candidate_vec, gt_pose_vec, oracle_mask)
        oracle_index = torch.where(
            gt_valid, oracle_index, torch.zeros_like(oracle_index))
        nan_error = torch.full_like(internal_oracle_error, torch.nan)
        oracle_error = torch.where(
            gt_valid, internal_oracle_error, nan_error)
        learned_posterior_out = None
        learned_confidence_out = None
        learned_gate_out = None
        if self.selection_mode == "oracle":
            selected_index = oracle_index
        elif self.selection_mode == "quality":
            selected_index = select_quality_candidate(
                candidate_quality, candidate_valid, dedup.canonical_mask)
        elif self.selection_mode == "learned" and self.reliability is not None:
            # --- Gate-B learned selection ---
            learned = self.reliability(
                candidate_vec=candidate_vec,
                candidate_valid=candidate_valid,
                candidate_canonical=dedup.canonical_mask,
                candidate_quality=candidate_quality,
                effective_support=effective_support,
                rmse_before=rmse_before,
                rmse_after=rmse_after,
                mean_match_entropy=mean_match_entropy,
                solver_status=solver_status,
            )
            learned_posterior = learned["posterior"]
            learned_confidence = learned["confidence"]
            learned_gate_output = learned["gate_output"]
            learned_fused_vec = learned["fused_pose_vec"]

            # Convert learned pose vector back to 4x4
            pair_indices_pre = torch.arange(pair_count, device=device)
            learned_fused_pose = xyyaw_to_matrix(learned_fused_vec).to(
                dtype=raw_pose.dtype)
            learned_fused_4x4 = left_compose_planar_4x4(
                learned_fused_pose[:, :3, :3] @ torch.linalg.inv(
                    xyyaw_to_matrix(candidate_vec[:, 0, :]).to(dtype=raw_pose.dtype)[:, :3, :3]
                ),
                raw_pose,
            )
            selected_pose = learned_fused_4x4
            selected_index = torch.zeros_like(oracle_index)

            # Pack learned diagnostics
            learned_posterior_out = learned_posterior
            learned_confidence_out = learned_confidence
            learned_gate_out = learned_gate_output
        else:
            selected_index = torch.zeros_like(oracle_index)

        if self.selection_mode != "learned":
            selected_index = torch.where(
                gt_valid if self.selection_mode == "oracle" else torch.ones_like(gt_valid),
                selected_index,
                torch.zeros_like(selected_index),
            )
        pair_indices = torch.arange(pair_count, device=device)
        if self.selection_mode != "learned":
            selected_pose = candidate_pose[pair_indices, selected_index]
        oracle_vec = candidate_vec[pair_indices, oracle_index]
        reported_error = torch.cat((
            candidate_vec[:, 0, :2] - gt_pose_vec[:, :2],
            wrap_angle(candidate_vec[:, 0, 2] - gt_pose_vec[:, 2]).unsqueeze(-1),
        ), dim=-1)
        oracle_component_error = torch.cat((
            oracle_vec[:, :2] - gt_pose_vec[:, :2],
            wrap_angle(oracle_vec[:, 2] - gt_pose_vec[:, 2]).unsqueeze(-1),
        ), dim=-1)
        nan_components = torch.full_like(reported_error, torch.nan)
        reported_error = torch.where(
            gt_valid[:, None], reported_error, nan_components)
        oracle_component_error = torch.where(
            gt_valid[:, None], oracle_component_error, nan_components)

        output_transforms = []
        metadata = []
        offset = 0
        for batch_index, count in enumerate(sample_counts):
            if count == 0:
                output_transforms.append(None)
                metadata.append(_typed_empty_metadata(ego_poses[batch_index]))
                continue
            section = slice(offset, offset + count)
            output_transforms.append(list(selected_pose[section].unbind(dim=0)))
            meta_entry = {
                "agent_ids": tuple(agent_ids[batch_index]),
                "candidate_pose": candidate_pose[section],
                "candidate_valid": candidate_valid[section],
                "candidate_canonical": dedup.canonical_mask[section],
                "candidate_alias_to": dedup.alias_to[section],
                "candidate_support_types": dedup.support_types[section],
                "candidate_quality": candidate_quality[section],
                "effective_support": effective_support[section],
                "rmse_before": rmse_before[section],
                "rmse_after": rmse_after[section],
                "solver_status": solver_status[section],
                "mean_match_entropy": mean_match_entropy[section],
                "entropy_valid": entropy_valid[section],
                "selected_index": selected_index[section],
                "oracle_index": oracle_index[section],
                "gt_valid": gt_valid[section],
                "gt_pose_vec": gt_pose_vec[section],
                "oracle_error": oracle_error[section],
                "reported_error_xyyaw": reported_error[section],
                "oracle_error_xyyaw": oracle_component_error[section],
            }
            if learned_posterior_out is not None:
                meta_entry["learned_posterior"] = learned_posterior_out[section]
                meta_entry["learned_confidence"] = learned_confidence_out[section]
                meta_entry["learned_gate_output"] = learned_gate_out[section]
                meta_entry["learned_quality_logit"] = learned["quality_logit"][section]
                meta_entry["learned_log_variance"] = learned["log_variance"][section]
                meta_entry["learned_posterior_pose_vec"] = learned["posterior_pose_vec"][section]
                meta_entry["learned_fused_pose_vec"] = learned["fused_pose_vec"][section]
            metadata.append(meta_entry)
            offset += count
        return {"T_c2e": output_transforms, "alignment_meta": metadata}

    # ------------------------------------------------------------------
    #  Gate-B Learned Loss
    # ------------------------------------------------------------------

    def loss(
        self,
        transforms: List,
        alignment_meta: List,
        ego_pose_gts: Optional[List] = None,
        coop_pose_gts: Optional[List] = None,
        **kwargs,
    ) -> Dict[str, Tensor]:
        """Compute Gate-B reliability losses.

        Called only when selection_mode == 'learned' and
        enable_stamp_loss is True in the CAV manager config.
        """
        # Build a parameter-dependent zero so that even all-zero
        # losses keep a grad_fn (prevents backward crashes when a
        # batch has no evaluable pairs).
        device = torch.device("cpu")
        for sample in transforms:
            if sample is not None and len(sample) > 0:
                device = sample[0].device
                break
        for meta in alignment_meta:
            if isinstance(meta, dict) and "candidate_pose" in meta:
                device = meta["candidate_pose"].device
                break

        if self.reliability is None:
            param_zero = torch.tensor(0.0, device=device)
            return {
                "stamp_pose_loss": param_zero,
                "stamp_kl_loss": param_zero,
                "stamp_nll_loss": param_zero,
                "stamp_gate_loss": param_zero,
                "stamp_identity_loss": param_zero,
            }

        all_losses: Dict[str, List[Tensor]] = {
            "stamp_pose_loss": [],
            "stamp_kl_loss": [],
            "stamp_nll_loss": [],
            "stamp_gate_loss": [],
            "stamp_identity_loss": [],
        }

        device = None
        if ego_pose_gts is not None and len(ego_pose_gts) != len(alignment_meta):
            raise ValueError("ego pose supervision must match alignment metadata")
        if coop_pose_gts is not None and len(coop_pose_gts) != len(alignment_meta):
            raise ValueError("collaborator supervision must match alignment metadata")

        for sample_index, meta in enumerate(alignment_meta):
            if meta is None or not isinstance(meta, dict):
                continue
            if "candidate_pose" not in meta:
                continue
            # In the production training path GT arrives through module.gt_keys
            # and is attached only here.  The metadata fallback keeps synthetic
            # unit fixtures and legacy saved metadata readable.
            if ego_pose_gts is not None and coop_pose_gts is not None:
                attach_ground_truth_metadata(
                    meta,
                    ego_pose_gts[sample_index],
                    coop_pose_gts[sample_index],
                )
            if "gt_pose_vec" not in meta:
                continue
            if device is None:
                device = meta["candidate_pose"].device

            pair_count = meta["candidate_pose"].shape[0]
            if pair_count == 0:
                continue

            candidate_vec = matrix_to_xyyaw(meta["candidate_pose"])
            gt_valid = meta.get("gt_valid")
            if gt_valid is None or not gt_valid.any():
                continue

            losses = compute_gate_b_losses(
                {
                    "posterior": meta["learned_posterior"],
                    "posterior_pose_vec": meta["learned_posterior_pose_vec"],
                    "fused_pose_vec": meta["learned_fused_pose_vec"],
                    "gate_output": meta["learned_gate_output"],
                    "quality_logit": meta["learned_quality_logit"],
                    "log_variance": meta["learned_log_variance"],
                },
                candidate_vec=candidate_vec,
                candidate_valid=meta["candidate_valid"],
                candidate_canonical=meta["candidate_canonical"],
                gt_pose_vec=meta["gt_pose_vec"],
                gt_valid=gt_valid,
                max_corr_distance=self.max_corr_distance,
                loss_weights=self._loss_weights,
            )
            for key, value in losses.items():
                if value is not None and torch.isfinite(value):
                    all_losses[key].append(value)

        if device is None:
            device = torch.device("cpu")

        # Build a param-dependent zero so backward never crashes
        params = list(self.reliability.parameters())
        zero = (0.0 * params[0].sum()).to(device=device) if params else torch.tensor(0.0, device=device)

        return {
            key: (torch.stack(values).mean() if values else zero)
            for key, values in all_losses.items()
        }


__all__ = ["STAMPSparsePoseAlign", "attach_ground_truth_metadata"]
