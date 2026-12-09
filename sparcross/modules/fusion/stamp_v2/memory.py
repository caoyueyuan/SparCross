"""Sparse, aligned temporal landmarks for STAMP 2.0.

The aggregation below deliberately forms canonical one-hop seed clusters.
Compatibility is not transitively closed, so the valid clusters are not a
partition of all detections and may overlap at their boundary.
"""

from dataclasses import dataclass
import math
import operator

import torch
from torch import Tensor


@dataclass(frozen=True)
class FrameLandmarks:
    indices: Tensor
    boxes: Tensor
    scores: Tensor
    embeddings: Tensor
    velocity: Tensor


@dataclass(frozen=True)
class TemporalLandmarks:
    boxes: Tensor
    scores: Tensor
    embeddings: Tensor
    frame_support: Tensor
    dispersion: Tensor
    valid: Tensor


def extract_foreground_scores(all_cls_scores: Tensor) -> Tensor:
    """Reduce decoder class scores to one foreground score per query."""
    if all_cls_scores.ndim < 1 or all_cls_scores.shape[-1] < 1:
        raise ValueError("all_cls_scores must have at least one class")
    first_foreground = 0 if all_cls_scores.shape[-1] == 1 else 1
    return all_cls_scores[..., first_foreground:].amax(dim=-1)


def select_budget_indices(
    scores: Tensor,
    max_queries: int,
    score_threshold: float = 0.0,
) -> Tensor:
    """Select a deterministic, stable confidence-ranked query subset."""
    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    try:
        max_queries = operator.index(max_queries)
    except TypeError as error:
        raise TypeError("max_queries must be an integer") from error
    if max_queries < 0:
        raise ValueError("max_queries must be non-negative")
    if not math.isfinite(float(score_threshold)):
        raise ValueError("score_threshold must be finite")

    eligible = torch.isfinite(scores) & (scores > score_threshold)
    candidate_indices = torch.arange(
        scores.shape[0], device=scores.device, dtype=torch.long)[eligible]
    if max_queries == 0 or candidate_indices.numel() == 0:
        return candidate_indices[:0]
    order = torch.argsort(
        scores[candidate_indices], descending=True, stable=True)
    return candidate_indices[order[:max_queries]]


def select_frame_landmarks(
    boxes: Tensor,
    scores: Tensor,
    embeddings: Tensor,
    max_landmarks: int,
    score_threshold: float = 0.0,
) -> FrameLandmarks:
    """Select all landmark fields with a single decoder-query index."""
    if boxes.ndim != 2 or boxes.shape[-1] < 9:
        raise ValueError("boxes must have shape [Q,D] with at least 9 channels")
    if scores.ndim != 1:
        raise ValueError("scores must have shape [Q]")
    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [Q,C]")
    if boxes.shape[0] != scores.shape[0] or scores.shape[0] != embeddings.shape[0]:
        raise ValueError("boxes, scores, and embeddings must share query count")

    indices = select_budget_indices(
        scores,
        max_queries=max_landmarks,
        score_threshold=score_threshold,
    )
    return FrameLandmarks(
        indices=indices,
        boxes=boxes[indices, :7],
        scores=scores[indices],
        embeddings=embeddings[indices],
        velocity=boxes[indices, -2:],
    )


def motion_compensate_landmarks(
    boxes: Tensor,
    local_velocity: Tensor,
    age: Tensor,
    frame_pose: Tensor,
    valid: Tensor,
) -> Tensor:
    """Advance global box centers using velocity in its observation frame."""
    if boxes.ndim < 2 or boxes.shape[-1] != 7:
        raise ValueError("boxes must end in seven box channels")
    prefix = boxes.shape[:-1]
    if local_velocity.shape != prefix + (2,):
        raise ValueError("local_velocity must match boxes and end in two channels")
    if age.shape == prefix + (1,):
        age_value = age[..., 0]
    elif age.shape == prefix:
        age_value = age
    else:
        raise ValueError("age must match boxes with an optional singleton channel")
    if frame_pose.shape != prefix + (4, 4):
        raise ValueError("frame_pose must match boxes and end in [4,4]")
    if valid.shape != prefix:
        raise ValueError("valid must match the landmark axes")

    rotation = frame_pose[..., :2, :2]
    global_velocity = torch.matmul(
        rotation, local_velocity.unsqueeze(-1)).squeeze(-1)
    finite = (
        torch.isfinite(boxes).all(dim=-1)
        & torch.isfinite(local_velocity).all(dim=-1)
        & torch.isfinite(age_value)
        & torch.isfinite(frame_pose).flatten(start_dim=-2).all(dim=-1)
    )
    update_mask = valid.to(dtype=torch.bool) & finite
    advanced_xy = boxes[..., :2] + global_velocity * age_value.unsqueeze(-1)
    output_xy = torch.where(
        update_mask.unsqueeze(-1), advanced_xy, boxes[..., :2])
    return torch.cat((output_xy, boxes[..., 2:]), dim=-1)


def aggregate_temporal_landmarks(
    boxes: Tensor,
    scores: Tensor,
    embeddings: Tensor,
    local_velocity: Tensor,
    age: Tensor,
    frame_pose: Tensor,
    valid: Tensor,
    min_frame_support: int = 2,
    center_radius: float = 1.5,
    yaw_radius: float = math.radians(15.0),
    descriptor_similarity: float = 0.5,
    eps: float = 1e-6,
) -> TemporalLandmarks:
    """Build finite canonical one-hop clusters from ``[B,L,A]`` memory."""
    if boxes.ndim != 4 or boxes.shape[-1] != 7:
        raise ValueError("boxes must have shape [B,L,A,7]")
    batch_size, memory_length, anchor_count, _ = boxes.shape
    landmark_shape = (batch_size, memory_length, anchor_count)
    if scores.shape != landmark_shape:
        raise ValueError("scores must have shape [B,L,A]")
    if embeddings.ndim != 4 or embeddings.shape[:3] != landmark_shape:
        raise ValueError("embeddings must have shape [B,L,A,C]")
    if local_velocity.shape != landmark_shape + (2,):
        raise ValueError("local_velocity must have shape [B,L,A,2]")
    if age.shape not in (landmark_shape, landmark_shape + (1,)):
        raise ValueError("age must have shape [B,L,A] or [B,L,A,1]")
    if frame_pose.shape != landmark_shape + (4, 4):
        raise ValueError("frame_pose must have shape [B,L,A,4,4]")
    if valid.shape != landmark_shape:
        raise ValueError("valid must have shape [B,L,A]")
    try:
        min_frame_support = operator.index(min_frame_support)
    except TypeError as error:
        raise TypeError("min_frame_support must be an integer") from error
    if min_frame_support < 1:
        raise ValueError("min_frame_support must be positive")
    for name, value in (
        ("center_radius", center_radius),
        ("yaw_radius", yaw_radius),
        ("descriptor_similarity", descriptor_similarity),
        ("eps", eps),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if center_radius < 0 or yaw_radius < 0:
        raise ValueError("center_radius and yaw_radius must be non-negative")
    if not -1.0 <= descriptor_similarity <= 1.0:
        raise ValueError("descriptor_similarity must lie in [-1,1]")
    if eps <= 0:
        raise ValueError("eps must be positive")

    if age.shape[-1:] == (1,):
        age_value = age[..., 0]
    else:
        age_value = age
    descriptor_norm = torch.linalg.vector_norm(embeddings, dim=-1)
    effective_valid = (
        valid.to(dtype=torch.bool)
        & (scores > 0)
        & torch.isfinite(scores)
        & torch.isfinite(boxes).all(dim=-1)
        & torch.isfinite(local_velocity).all(dim=-1)
        & torch.isfinite(age_value)
        & torch.isfinite(frame_pose).flatten(start_dim=-2).all(dim=-1)
        & torch.isfinite(embeddings).all(dim=-1)
        & torch.isfinite(descriptor_norm)
        & (descriptor_norm > eps)
    )

    compensated = motion_compensate_landmarks(
        boxes, local_velocity, age, frame_pose, effective_valid)
    safe_boxes = torch.where(
        effective_valid.unsqueeze(-1), compensated, torch.zeros_like(compensated))
    safe_scores = torch.where(effective_valid, scores, torch.zeros_like(scores))
    safe_embeddings = torch.where(
        effective_valid.unsqueeze(-1), embeddings, torch.zeros_like(embeddings))

    flat_count = memory_length * anchor_count
    flat_boxes = safe_boxes.reshape(batch_size, flat_count, 7)
    flat_scores = safe_scores.reshape(batch_size, flat_count)
    flat_embeddings = safe_embeddings.reshape(
        batch_size, flat_count, embeddings.shape[-1])
    flat_valid = effective_valid.reshape(batch_size, flat_count)

    center_delta = (
        flat_boxes[:, :, None, :2] - flat_boxes[:, None, :, :2])
    center_distance = torch.linalg.vector_norm(center_delta, dim=-1)
    yaw_delta = flat_boxes[:, :, None, 6] - flat_boxes[:, None, :, 6]
    yaw_distance = torch.atan2(
        torch.sin(yaw_delta), torch.cos(yaw_delta)).abs()
    normalized_descriptors = flat_embeddings / torch.linalg.vector_norm(
        flat_embeddings, dim=-1, keepdim=True).clamp_min(eps)
    descriptor_cosine = torch.matmul(
        normalized_descriptors, normalized_descriptors.transpose(-1, -2)
    ).clamp(min=-1.0, max=1.0)

    compatibility = (
        flat_valid[:, :, None]
        & flat_valid[:, None, :]
        & (center_distance <= center_radius)
        & (yaw_distance <= yaw_radius)
        & (descriptor_cosine >= descriptor_similarity)
    )
    frame_support = compatibility.reshape(
        batch_size, flat_count, memory_length, anchor_count
    ).any(dim=-1).sum(dim=-1)

    weights = compatibility.to(dtype=flat_scores.dtype) * flat_scores[:, None, :]
    weight_sum = weights.sum(dim=-1)
    denominator = weight_sum.clamp_min(eps)
    linear_boxes = torch.einsum(
        "bij,bjk->bik", weights, flat_boxes[..., :6]
    ) / denominator.unsqueeze(-1)
    yaw_sine = torch.einsum(
        "bij,bj->bi", weights, torch.sin(flat_boxes[..., 6]))
    yaw_cosine = torch.einsum(
        "bij,bj->bi", weights, torch.cos(flat_boxes[..., 6]))
    circular_resultant_squared = yaw_sine.square() + yaw_cosine.square()
    yaw_observable = (
        (weight_sum > eps)
        & torch.isfinite(weight_sum)
        & torch.isfinite(yaw_sine)
        & torch.isfinite(yaw_cosine)
        & torch.isfinite(circular_resultant_squared)
        & (circular_resultant_squared > (eps * weight_sum).square())
    )
    safe_yaw_sine = torch.where(
        yaw_observable, yaw_sine, torch.zeros_like(yaw_sine))
    safe_yaw_cosine = torch.where(
        yaw_observable, yaw_cosine, torch.ones_like(yaw_cosine))
    aggregate_yaw = torch.atan2(safe_yaw_sine, safe_yaw_cosine)
    aggregate_boxes = torch.cat(
        (linear_boxes, aggregate_yaw.unsqueeze(-1)), dim=-1)
    aggregate_scores = torch.einsum(
        "bij,bj->bi", weights, flat_scores
    ) / denominator
    aggregate_embeddings = torch.einsum(
        "bij,bjk->bik", weights, flat_embeddings
    ) / denominator.unsqueeze(-1)

    residual = flat_boxes[:, None, :, :2] - aggregate_boxes[:, :, None, :2]
    squared_distance = residual.square().sum(dim=-1)
    mean_squared_distance = (
        (weights * squared_distance).sum(dim=-1) / denominator)
    positive_dispersion = mean_squared_distance > 0.0
    safe_mean_squared_distance = torch.where(
        positive_dispersion,
        mean_squared_distance,
        torch.ones_like(mean_squared_distance),
    )
    dispersion_root = torch.sqrt(safe_mean_squared_distance)
    dispersion = torch.where(
        positive_dispersion,
        dispersion_root,
        torch.zeros_like(mean_squared_distance),
    )

    flat_indices = torch.arange(flat_count, device=boxes.device)
    greater_score = flat_scores[:, None, :] > flat_scores[:, :, None]
    equal_score_lower_index = (
        (flat_scores[:, None, :] == flat_scores[:, :, None])
        & (flat_indices[None, None, :] < flat_indices[None, :, None])
    )
    has_better_seed = (
        compatibility & (greater_score | equal_score_lower_index)).any(dim=-1)
    canonical = flat_valid & ~has_better_seed
    output_valid = (
        canonical
        & (frame_support >= min_frame_support)
        & (weight_sum > eps)
        & yaw_observable
    )

    aggregate_boxes = torch.nan_to_num(aggregate_boxes)
    aggregate_scores = torch.nan_to_num(aggregate_scores)
    aggregate_embeddings = torch.nan_to_num(aggregate_embeddings)
    dispersion = torch.nan_to_num(dispersion)
    return TemporalLandmarks(
        boxes=aggregate_boxes,
        scores=aggregate_scores,
        embeddings=aggregate_embeddings,
        frame_support=frame_support,
        dispersion=dispersion,
        valid=output_valid,
    )


__all__ = [
    "FrameLandmarks",
    "TemporalLandmarks",
    "aggregate_temporal_landmarks",
    "extract_foreground_scores",
    "motion_compensate_landmarks",
    "select_budget_indices",
    "select_frame_landmarks",
]
