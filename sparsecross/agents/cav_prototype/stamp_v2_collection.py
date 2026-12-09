"""Isolated CAV prototypes for STAMP 2.0 sparse landmark memory."""

import math
import operator

import torch

from sparsecross.agents.cav_prototype.sparsecross_collection import (
    StreamLidarAlignCAV,
    slcOPV2V,
)
from sparsecross.modules.fusion.stamp_v2.memory import (
    extract_foreground_scores,
    select_budget_indices,
    select_frame_landmarks,
)
from sparsecross.utils.box_utils import transform_boxes_3d


_QUERY_FIELDS = ("embeddings", "ref_pts", "timestamp", "pose", "velo")
_ANCHOR_FIELDS = (
    "boxes",
    "scores",
    "anchor_embeddings",
    "anchor_velo",
    "anchor_timestamp",
    "anchor_pose",
    "anchor_valid",
)


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _detach_structure(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, dict):
        return {key: _detach_structure(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_structure(item) for item in value)
    return value


def _as_sequence_flag(prev_exists):
    if isinstance(prev_exists, torch.Tensor):
        if prev_exists.numel() != 1:
            raise ValueError("prev_exists must contain exactly one value")
        return bool(prev_exists.reshape(()))
    return bool(prev_exists)


def _fixed_query_indices(scores, query_count):
    if scores.ndim != 1 or scores.shape[0] == 0:
        raise ValueError("decoder scores must contain at least one query")
    order = torch.argsort(
        torch.nan_to_num(
            scores,
            nan=-torch.inf,
            posinf=-torch.inf,
            neginf=-torch.inf,
        ),
        descending=True,
        stable=True,
    )
    if order.shape[0] < query_count:
        repeats = math.ceil(query_count / order.shape[0])
        order = order.repeat(repeats)
    return order[:query_count]


class StampV2MemoryMixin:
    """Plain cooperative mixin with typed, frame-aligned sparse memory."""

    def __init__(
        self,
        *args,
        anchor_memory_size=64,
        share_query_budget=128,
        **kwargs,
    ):
        explicit_anchor_size = _positive_integer(
            anchor_memory_size, "anchor_memory_size")
        if share_query_budget is None:
            explicit_query_budget = None
        else:
            explicit_query_budget = _positive_integer(
                share_query_budget, "share_query_budget")
        super().__init__(*args, **kwargs)
        self.anchor_memory_size = explicit_anchor_size
        self.share_query_budget = explicit_query_budget

    def _new_memory(self, prev_exists):
        device = self.lidar_pose.device
        dtype = (
            self.lidar_pose.dtype
            if self.lidar_pose.is_floating_point()
            else torch.float32
        )
        memory = {
            "embeddings": torch.zeros(
                self.memory_len,
                self.memory_num_propagated,
                self.memory_emb_dims,
                device=device,
                dtype=dtype,
            ),
            "ref_pts": torch.zeros(
                self.memory_len,
                self.memory_num_propagated,
                self.ref_pts_dim,
                device=device,
                dtype=dtype,
            ),
            "timestamp": torch.zeros(
                self.memory_len,
                self.memory_num_propagated,
                1,
                device=device,
                dtype=dtype,
            ),
            "velo": torch.zeros(
                self.memory_len,
                self.memory_num_propagated,
                2,
                device=device,
                dtype=dtype,
            ),
            "boxes": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                7,
                device=device,
                dtype=dtype,
            ),
            "scores": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                device=device,
                dtype=dtype,
            ),
            "anchor_embeddings": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                self.memory_emb_dims,
                device=device,
                dtype=dtype,
            ),
            "anchor_velo": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                2,
                device=device,
                dtype=dtype,
            ),
            "anchor_timestamp": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                1,
                device=device,
                dtype=dtype,
            ),
            "anchor_valid": torch.zeros(
                self.memory_len,
                self.anchor_memory_size,
                device=device,
                dtype=torch.bool,
            ),
        }
        query_identity = torch.eye(4, device=device, dtype=dtype).reshape(
            1, 1, 4, 4)
        memory["pose"] = query_identity.expand(
            self.memory_len, self.memory_num_propagated, -1, -1).clone()
        memory["anchor_pose"] = query_identity.expand(
            self.memory_len, self.anchor_memory_size, -1, -1).clone()
        memory["prev_exists"] = torch.as_tensor(
            prev_exists, device=device, dtype=dtype).reshape(-1)[:1]
        return memory

    def refresh_memory(self, prev_exists):
        continues = _as_sequence_flag(prev_exists)
        memory = self.data.get("memory")
        expected_fields = set(_QUERY_FIELDS + _ANCHOR_FIELDS)
        can_reuse = (
            continues
            and isinstance(memory, dict)
            and expected_fields.issubset(memory)
        )
        if not can_reuse:
            self.data["memory"] = self._new_memory(prev_exists)
            self.aug_transform = None
            self.T_aug2g = None
            self.T_aug2g_gt = None
            self.T_g2aug = None
            self.T_g2aug_gt = None
            self.T_l2g = None
            self.T_l2aug = None
            self.data.pop("T_aug2g", None)
            self.data.pop("T_aug2g_gt", None)
            return

        for key in _QUERY_FIELDS + _ANCHOR_FIELDS:
            memory[key] = memory[key][:self.memory_len]
        memory["prev_exists"] = torch.as_tensor(
            prev_exists,
            device=memory["timestamp"].device,
            dtype=memory["timestamp"].dtype,
        ).reshape(-1)[:1]

    def prepare_transform(self):
        super().prepare_transform()
        lidar_pose_gt = self.data.get("lidar_poses_gt")
        if lidar_pose_gt is None:
            self.T_g2aug_gt = self.T_g2aug
            self.T_aug2g_gt = self.T_aug2g
        else:
            self.T_g2aug_gt = self.T_l2aug @ lidar_pose_gt.inverse()
            self.T_aug2g_gt = self.T_g2aug_gt.inverse()
        self.data["T_aug2g_gt"] = self.T_aug2g_gt

    def pre_update_memory(self):
        memory = self.data.get("memory")
        if isinstance(memory, dict):
            memory["timestamp"] = memory["timestamp"] + self.timestamp
            if "anchor_timestamp" in memory:
                memory["anchor_timestamp"] = (
                    memory["anchor_timestamp"] + self.timestamp)
        self.refresh_memory(self.data["prev_exists"])

    def post_update_memory(self):
        detection = self.data["detection_local"]
        decoder_boxes = detection["all_bbox_preds"][-1]
        decoder_scores = extract_foreground_scores(
            detection["all_cls_scores"][-1])
        decoder_embeddings = self.data["temp_fusion_feat"]["outs_dec"][:, -1]
        decoder_ref_pts = detection["ref_pts"][:, :self.ref_pts_dim]

        if decoder_boxes.ndim != 2 or decoder_boxes.shape[-1] < 9:
            raise ValueError("all_bbox_preds[-1] must have shape [Q,D>=9]")
        query_count = decoder_boxes.shape[0]
        if (
            decoder_scores.shape != (query_count,)
            or decoder_embeddings.ndim != 2
            or decoder_embeddings.shape[0] != query_count
            or decoder_ref_pts.shape[0] != query_count
        ):
            raise ValueError("decoder outputs must share the same query axis")

        memory = self.data["memory"]
        query_indices = _fixed_query_indices(
            decoder_scores, self.memory_num_propagated)
        query_ref_pts = decoder_ref_pts[query_indices]
        query_embeddings = decoder_embeddings[query_indices]
        query_velocity = decoder_boxes[query_indices, -2:]
        query_timestamp = torch.zeros_like(query_ref_pts[..., :1]) - self.timestamp
        query_pose = torch.eye(
            4, device=query_ref_pts.device, dtype=query_ref_pts.dtype
        ).reshape(1, 4, 4).expand(query_indices.shape[0], -1, -1)

        query_rows = {
            "embeddings": query_embeddings,
            "ref_pts": query_ref_pts,
            "timestamp": query_timestamp,
            "pose": query_pose,
            "velo": query_velocity,
        }
        for key, row in query_rows.items():
            memory[key] = torch.cat((row.unsqueeze(0), memory[key]), dim=0)

        selected = select_frame_landmarks(
            decoder_boxes,
            decoder_scores,
            decoder_embeddings,
            max_landmarks=self.anchor_memory_size,
        )
        selected_count = selected.indices.shape[0]
        anchor_boxes = memory["boxes"].new_zeros(
            self.anchor_memory_size, 7)
        anchor_scores = memory["scores"].new_zeros(
            self.anchor_memory_size)
        anchor_embeddings = memory["anchor_embeddings"].new_zeros(
            self.anchor_memory_size, self.memory_emb_dims)
        anchor_velocity = memory["anchor_velo"].new_zeros(
            self.anchor_memory_size, 2)
        anchor_timestamp = memory["anchor_timestamp"].new_zeros(
            self.anchor_memory_size, 1)
        anchor_pose = torch.eye(
            4,
            device=memory["anchor_pose"].device,
            dtype=memory["anchor_pose"].dtype,
        ).reshape(1, 4, 4).expand(
            self.anchor_memory_size, -1, -1).clone()
        anchor_valid = torch.zeros(
            self.anchor_memory_size,
            device=memory["anchor_valid"].device,
            dtype=torch.bool,
        )

        if selected_count:
            local_boxes = selected.boxes.detach()
            global_boxes = transform_boxes_3d(
                local_boxes,
                self.T_aug2g.detach(),
            ).detach()
            anchor_boxes[:selected_count] = global_boxes
            anchor_scores[:selected_count] = selected.scores.detach()
            anchor_embeddings[:selected_count] = selected.embeddings.detach()
            anchor_velocity[:selected_count] = selected.velocity.detach()
            anchor_timestamp[:selected_count] = (
                torch.zeros_like(anchor_timestamp[:selected_count])
                - self.timestamp
            )
            anchor_pose[:selected_count] = self.T_aug2g.detach()
            anchor_valid[:selected_count] = True

        anchor_rows = {
            "boxes": anchor_boxes,
            "scores": anchor_scores,
            "anchor_embeddings": anchor_embeddings,
            "anchor_velo": anchor_velocity,
            "anchor_timestamp": anchor_timestamp,
            "anchor_pose": anchor_pose,
            "anchor_valid": anchor_valid,
        }
        for key, row in anchor_rows.items():
            memory[key] = torch.cat((row.unsqueeze(0), memory[key]), dim=0)

        memory["ref_pts"] = self.transform_ref_pts(
            memory["ref_pts"], self.T_aug2g)
        memory["timestamp"][1:] = memory["timestamp"][1:] - self.timestamp
        memory["pose"] = (
            self.T_aug2g.reshape(1, 1, 4, 4) @ memory["pose"])
        memory["anchor_timestamp"][1:] = (
            memory["anchor_timestamp"][1:] - self.timestamp)

    def get_response_cpm(self):
        feature = self.data["temp_fusion_feat"]
        scores = extract_foreground_scores(
            self.data["detection_local"]["all_cls_scores"][-1])
        indices = select_budget_indices(
            scores,
            max_queries=self.share_query_budget,
            score_threshold=self.share_score_thr,
        )
        if (
            feature["ref_pts"].shape[0] != scores.shape[0]
            or feature["outs_dec"].shape[0] != scores.shape[0]
        ):
            raise ValueError("response features and scores must share query axis")
        return {
            "ref_pts": feature["ref_pts"][indices],
            "outs_dec": feature["outs_dec"][indices],
            "pose": self.data["T_aug2g"],
            "preds": _detach_structure(
                self.data["detection_local"].get("preds")),
        }


class stamp2OPV2V(StampV2MemoryMixin, slcOPV2V):
    def get_response_cpm(self):
        """Query sharing with an optional fixed budget.

        When ``share_query_budget`` is positive, uses the budget-limited
        ``select_budget_indices`` (STAMP 2.0's low-bandwidth path). When it
        is None, falls back to SA's mask-based threshold sharing (all
        queries above ``share_score_thr``).
        """
        feature = self.data["temp_fusion_feat"]
        scores = extract_foreground_scores(
            self.data["detection_local"]["all_cls_scores"][-1])
        budget = getattr(self, "share_query_budget", None)
        if budget is not None and budget > 0:
            indices = select_budget_indices(
                scores,
                max_queries=budget,
                score_threshold=self.share_score_thr,
            )
        else:
            scores = self.data["detection_local"]["all_cls_scores"][-1]
            scores = scores[
                ..., min(scores.shape[-1] - 1, 1) :
            ].topk(1, dim=-1).values[..., 0]
            indices = scores > self.share_score_thr
        preds = self.data["detection_local"].get("preds", None)
        if preds is not None:
            preds = _detach_structure(preds)
        return {
            "ref_pts": feature["ref_pts"][indices],
            "outs_dec": feature["outs_dec"][indices],
            "pose": self.data["T_aug2g"],
            "preds": preds,
        }


class stamp2DAIRV2XT(StampV2MemoryMixin, StreamLidarAlignCAV):
    pass


__all__ = [
    "StampV2MemoryMixin",
    "stamp2DAIRV2XT",
    "stamp2OPV2V",
]
