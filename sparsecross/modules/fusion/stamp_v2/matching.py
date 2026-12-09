"""Batched sparse box matching for STAMP 2.0 pose hypotheses."""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .se2 import apply_se2, wrap_angle


@dataclass(frozen=True)
class SparseMatchResult:
    """Padded mutual correspondences and their geometric diagnostics."""

    pair_weight: Tensor
    pair_mask: Tensor
    transformed_src_xy: Tensor
    distance: Tensor
    yaw_error: Tensor
    match_entropy: Tensor


def _validate_boxes(name: str, boxes: Tensor) -> None:
    if boxes.ndim != 3 or boxes.shape[-1] < 7:
        raise ValueError(f"{name} must have shape [P, K, 7+]")


def _prepare_mask(
        name: str,
        mask: Optional[Tensor],
        shape: torch.Size,
        device: torch.device) -> Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    if mask.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    return mask.to(device=device, dtype=torch.bool)


def _prepare_scores(
        name: str,
        scores: Optional[Tensor],
        shape: torch.Size,
        device: torch.device) -> Tensor:
    if scores is None:
        return torch.ones(shape, dtype=torch.float32, device=device)
    if scores.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    scores = scores.to(device=device, dtype=torch.float32)
    return torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)


def build_sparse_correspondences(
        src_boxes: Tensor,
        tgt_boxes: Tensor,
        init_transform: Tensor,
        src_scores: Optional[Tensor] = None,
        tgt_scores: Optional[Tensor] = None,
        src_descriptors: Optional[Tensor] = None,
        tgt_descriptors: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
        max_distance: float = 8.0,
        max_yaw: float = math.radians(15.0),
        distance_temperature: float = 2.0,
        yaw_temperature: float = math.radians(5.0),
        descriptor_weight: float = 0.5,
        eps: float = 1e-6) -> SparseMatchResult:
    """Match padded sparse boxes with gated dual-softmax mutual support.

    Source centers and yaws are first mapped through ``init_transform``.  Only
    pairs inside both geometric gates participate in either softmax direction.
    Optional descriptors refine the logits; when either descriptor set is
    absent, matching falls back to geometry and detection confidence.
    """

    _validate_boxes("src_boxes", src_boxes)
    _validate_boxes("tgt_boxes", tgt_boxes)
    if src_boxes.device != tgt_boxes.device or src_boxes.device != init_transform.device:
        raise ValueError("boxes and init_transform must be on the same device")
    if src_boxes.shape[0] != tgt_boxes.shape[0]:
        raise ValueError("source and target batch dimensions must match")
    pair_count, src_count = src_boxes.shape[:2]
    tgt_count = tgt_boxes.shape[1]
    if init_transform.shape != (pair_count, 3, 3):
        raise ValueError("init_transform must have shape [P, 3, 3]")
    scalar_parameters = (
        max_distance,
        max_yaw,
        distance_temperature,
        yaw_temperature,
        descriptor_weight,
        eps,
    )
    if not all(math.isfinite(value) for value in scalar_parameters):
        raise ValueError("matching scalar hyperparameters must be finite")
    if distance_temperature <= 0.0 or yaw_temperature <= 0.0 or eps <= 0.0:
        raise ValueError("softmax temperatures and eps must be positive")
    if max_distance < 0.0 or max_yaw < 0.0:
        raise ValueError("matching gates must be non-negative")

    device = src_boxes.device
    src_boxes_f32 = src_boxes.to(dtype=torch.float32)
    tgt_boxes_f32 = tgt_boxes.to(dtype=torch.float32)
    init_f32 = init_transform.to(dtype=torch.float32)

    src_shape = torch.Size((pair_count, src_count))
    tgt_shape = torch.Size((pair_count, tgt_count))
    src_valid = _prepare_mask("src_mask", src_mask, src_shape, device)
    tgt_valid = _prepare_mask("tgt_mask", tgt_mask, tgt_shape, device)
    src_score = _prepare_scores(
        "src_scores", src_scores, src_shape, device)
    tgt_score = _prepare_scores(
        "tgt_scores", tgt_scores, tgt_shape, device)
    src_score_available = src_score > 0.0
    tgt_score_available = tgt_score > 0.0
    src_finite = torch.isfinite(src_boxes_f32[..., :2]).all(dim=-1)
    src_finite = src_finite & torch.isfinite(src_boxes_f32[..., 6])
    tgt_finite = torch.isfinite(tgt_boxes_f32[..., :2]).all(dim=-1)
    tgt_finite = tgt_finite & torch.isfinite(tgt_boxes_f32[..., 6])
    init_finite = torch.isfinite(init_f32).all(dim=-1).all(dim=-1)
    src_valid = src_valid & src_finite & init_finite.unsqueeze(-1)
    tgt_valid = tgt_valid & tgt_finite & init_finite.unsqueeze(-1)

    safe_src_xy = torch.where(
        src_finite.unsqueeze(-1),
        src_boxes_f32[..., :2],
        torch.zeros_like(src_boxes_f32[..., :2]),
    )
    safe_tgt_xy = torch.where(
        tgt_finite.unsqueeze(-1),
        tgt_boxes_f32[..., :2],
        torch.zeros_like(tgt_boxes_f32[..., :2]),
    )
    safe_src_yaw = torch.where(
        src_finite, src_boxes_f32[..., 6], torch.zeros_like(src_boxes_f32[..., 6]))
    safe_tgt_yaw = torch.where(
        tgt_finite, tgt_boxes_f32[..., 6], torch.zeros_like(tgt_boxes_f32[..., 6]))
    identity = torch.eye(3, dtype=torch.float32, device=device).expand(
        pair_count, -1, -1)
    safe_init = torch.where(init_finite[:, None, None], init_f32, identity)

    transformed_src_xy = apply_se2(safe_init, safe_src_xy)
    transformed_src_xy = torch.nan_to_num(transformed_src_xy)
    init_yaw = torch.atan2(safe_init[:, 1, 0], safe_init[:, 0, 0])
    transformed_src_yaw = wrap_angle(safe_src_yaw + init_yaw.unsqueeze(-1))

    offset = transformed_src_xy[:, :, None, :] - safe_tgt_xy[:, None, :, :]
    distance = torch.linalg.vector_norm(offset, dim=-1)
    finite_max = torch.finfo(torch.float32).max
    distance = torch.nan_to_num(
        distance, nan=finite_max, posinf=finite_max, neginf=finite_max)
    yaw_error = wrap_angle(
        transformed_src_yaw[:, :, None] - safe_tgt_yaw[:, None, :]).abs()
    yaw_error = torch.nan_to_num(
        yaw_error, nan=math.pi, posinf=math.pi, neginf=math.pi)

    pair_gate = (
        src_valid[:, :, None]
        & tgt_valid[:, None, :]
        & src_score_available[:, :, None]
        & tgt_score_available[:, None, :]
    )
    pair_gate = pair_gate & (distance <= max_distance) & (yaw_error <= max_yaw)

    logits = -distance / distance_temperature - yaw_error / yaw_temperature
    if src_descriptors is not None and tgt_descriptors is not None:
        if src_descriptors.ndim != 3 or src_descriptors.shape[:2] != src_shape:
            raise ValueError("src_descriptors must have shape [P, N, D]")
        if tgt_descriptors.ndim != 3 or tgt_descriptors.shape[:2] != tgt_shape:
            raise ValueError("tgt_descriptors must have shape [P, M, D]")
        if src_descriptors.shape[-1] != tgt_descriptors.shape[-1]:
            raise ValueError("source and target descriptor dimensions must match")
        src_descriptor_f32 = src_descriptors.to(device=device, dtype=torch.float32)
        tgt_descriptor_f32 = tgt_descriptors.to(device=device, dtype=torch.float32)
        src_descriptor_finite = torch.isfinite(src_descriptor_f32).all(dim=-1)
        tgt_descriptor_finite = torch.isfinite(tgt_descriptor_f32).all(dim=-1)
        src_descriptor_f32 = torch.nan_to_num(src_descriptor_f32)
        tgt_descriptor_f32 = torch.nan_to_num(tgt_descriptor_f32)
        src_descriptor_f32 = F.normalize(src_descriptor_f32, dim=-1, eps=eps)
        tgt_descriptor_f32 = F.normalize(tgt_descriptor_f32, dim=-1, eps=eps)
        descriptor_similarity = torch.matmul(
            src_descriptor_f32, tgt_descriptor_f32.transpose(-1, -2))
        descriptor_available = (
            src_descriptor_finite[:, :, None]
            & tgt_descriptor_finite[:, None, :]
        )
        descriptor_similarity = torch.where(
            descriptor_available,
            descriptor_similarity,
            torch.zeros_like(descriptor_similarity),
        )
        logits = logits + descriptor_weight * descriptor_similarity
    logits = torch.nan_to_num(logits, nan=-1e4, posinf=1e4, neginf=-1e4)

    pair_weight = torch.zeros(
        (pair_count, src_count, tgt_count), dtype=torch.float32, device=device)
    pair_mask = torch.zeros_like(pair_weight, dtype=torch.bool)
    match_entropy = torch.zeros(
        (pair_count, src_count), dtype=torch.float32, device=device)
    if src_count > 0 and tgt_count > 0:
        masked_logits = torch.where(
            pair_gate, logits, torch.full_like(logits, -1e4))
        row_prob = torch.softmax(masked_logits, dim=-1)
        col_prob = torch.softmax(masked_logits, dim=-2)
        row_prob = torch.where(pair_gate, row_prob, torch.zeros_like(row_prob))
        col_prob = torch.where(pair_gate, col_prob, torch.zeros_like(col_prob))

        with torch.no_grad():
            row_best = row_prob.argmax(dim=-1)
            col_best = col_prob.argmax(dim=-2)
            row_choice = (
                torch.arange(tgt_count, device=device)[None, None, :]
                == row_best.unsqueeze(-1)
            )
            col_choice = (
                torch.arange(src_count, device=device)[None, :, None]
                == col_best.unsqueeze(-2)
            )
            pair_mask = pair_gate & row_choice & col_choice

        probability_product = row_prob * col_prob
        probability_positive = pair_gate & (probability_product > 0.0)
        safe_probability_product = torch.where(
            probability_positive,
            probability_product,
            torch.ones_like(probability_product),
        )
        probability_weight = torch.where(
            probability_positive,
            torch.sqrt(safe_probability_product),
            torch.zeros_like(probability_product),
        )
        safe_src_score = torch.where(
            src_score_available,
            src_score,
            torch.ones_like(src_score),
        )
        safe_tgt_score = torch.where(
            tgt_score_available,
            tgt_score,
            torch.ones_like(tgt_score),
        )
        src_score_root = torch.where(
            src_score_available,
            torch.sqrt(safe_src_score),
            torch.zeros_like(src_score),
        )
        tgt_score_root = torch.where(
            tgt_score_available,
            torch.sqrt(safe_tgt_score),
            torch.zeros_like(tgt_score),
        )
        score_weight = (
            src_score_root[:, :, None]
            * tgt_score_root[:, None, :]
        )
        pair_weight = torch.where(
            pair_mask,
            probability_weight * score_weight,
            torch.zeros_like(probability_weight),
        )
        pair_weight = torch.nan_to_num(pair_weight)

        match_entropy = -(
            row_prob * torch.log(row_prob.clamp_min(eps))).sum(dim=-1)
        match_entropy = match_entropy / math.log(max(tgt_count, 2))
        match_entropy = torch.nan_to_num(match_entropy)
    return SparseMatchResult(
        pair_weight=pair_weight,
        pair_mask=pair_mask,
        transformed_src_xy=transformed_src_xy,
        distance=distance,
        yaw_error=yaw_error,
        match_entropy=match_entropy,
    )
