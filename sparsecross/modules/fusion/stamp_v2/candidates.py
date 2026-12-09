"""Candidate de-duplication and oracle policies for STAMP 2.0."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .se2 import wrap_angle


@dataclass(frozen=True)
class CandidateDedupResult:
    """Unique-candidate mask and provenance of folded candidate types."""

    canonical_mask: Tensor
    alias_to: Tensor
    support_types: Tensor


def _validate_pose_vecs(pose_vecs: Tensor) -> tuple[int, int]:
    if pose_vecs.ndim != 3 or pose_vecs.shape[-1] != 3:
        raise ValueError("pose_vecs must have shape [P,K,3]")
    if pose_vecs.shape[1] != 3:
        raise ValueError(
            "pose_vecs must contain [reported,current,temporal] candidates")
    if not pose_vecs.is_floating_point():
        raise TypeError("pose_vecs must be floating point")
    return pose_vecs.shape[:2]


def _validate_scalar(name: str, value: float, *, positive: bool) -> float:
    value = float(value)
    if not math.isfinite(value) or (value <= 0.0 if positive else value < 0.0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def deduplicate_candidates(
    pose_vecs: Tensor,
    valid: Tensor,
    quality: Tensor,
    trans_eps: float = 0.05,
    yaw_eps: float = math.radians(0.2),
    retain_reported: bool = True,
) -> CandidateDedupResult:
    """Fold duplicate current/temporal hypotheses into canonical types.

    Candidate zero is retained by default. With ``retain_reported=False`` its
    validity is respected, including when folding nearby corrected candidates.
    Invalid non-raw candidates keep their own ``alias_to`` entry but contribute
    no support type.
    """

    pair_count, candidate_count = _validate_pose_vecs(pose_vecs)
    expected_shape = (pair_count, candidate_count)
    if valid.shape != expected_shape:
        raise ValueError("valid must have shape [P,K]")
    if quality.shape != expected_shape:
        raise ValueError("quality must have shape [P,K]")
    trans_eps = _validate_scalar("trans_eps", trans_eps, positive=False)
    yaw_eps = _validate_scalar("yaw_eps", yaw_eps, positive=False)

    device = pose_vecs.device
    valid = valid.to(device=device, dtype=torch.bool)
    quality = quality.to(device=device, dtype=pose_vecs.dtype)
    finite_pose = torch.isfinite(pose_vecs).all(dim=-1)
    effective_valid = valid & finite_pose

    canonical_mask = effective_valid.clone()
    if retain_reported:
        canonical_mask[:, 0] = True
    alias_to = torch.arange(
        candidate_count, device=device, dtype=torch.long
    ).expand(pair_count, candidate_count).clone()
    support_types = torch.diag_embed(canonical_mask)

    safe_pose = torch.where(torch.isfinite(pose_vecs), pose_vecs,
                            torch.zeros_like(pose_vecs))

    def is_duplicate(first: int, second: int) -> Tensor:
        translation = torch.linalg.vector_norm(
            safe_pose[:, first, :2] - safe_pose[:, second, :2], dim=-1)
        yaw = wrap_angle(
            safe_pose[:, first, 2] - safe_pose[:, second, 2]).abs()
        return (
            finite_pose[:, first]
            & finite_pose[:, second]
            & (translation <= trans_eps)
            & (yaw <= yaw_eps)
        )

    for candidate_index in (1, 2):
        duplicate_raw = canonical_mask[:, 0] & canonical_mask[:, candidate_index] & is_duplicate(
            0, candidate_index)
        canonical_mask[:, candidate_index] &= ~duplicate_raw
        alias_to[:, candidate_index] = torch.where(
            duplicate_raw,
            torch.zeros_like(alias_to[:, candidate_index]),
            alias_to[:, candidate_index],
        )
        support_types[:, 0, candidate_index] |= duplicate_raw
        support_types[:, candidate_index, candidate_index] &= ~duplicate_raw

    duplicate_geometry = (
        canonical_mask[:, 1]
        & canonical_mask[:, 2]
        & is_duplicate(1, 2)
    )
    negative_infinity = torch.full_like(quality, -torch.inf)
    safe_quality = torch.where(
        torch.isfinite(quality), quality, negative_infinity)
    keep_temporal = safe_quality[:, 2] > safe_quality[:, 1]
    fold_current = duplicate_geometry & keep_temporal
    fold_temporal = duplicate_geometry & ~keep_temporal

    canonical_mask[:, 1] &= ~fold_current
    canonical_mask[:, 2] &= ~fold_temporal
    alias_to[:, 1] = torch.where(
        fold_current, torch.full_like(alias_to[:, 1], 2), alias_to[:, 1])
    alias_to[:, 2] = torch.where(
        fold_temporal, torch.full_like(alias_to[:, 2], 1), alias_to[:, 2])
    support_types[:, 2, 1] |= fold_current
    support_types[:, 1, 2] |= fold_temporal
    support_types[:, 1, 1] &= ~fold_current
    support_types[:, 2, 2] &= ~fold_temporal

    return CandidateDedupResult(
        canonical_mask=canonical_mask,
        alias_to=alias_to,
        support_types=support_types,
    )


def normalized_pose_error(
    pose_vecs: Tensor,
    gt_pose: Tensor,
    trans_scale: float = 2.0,
    yaw_scale: float = math.radians(2.0),
    eps: float = 1e-6,
) -> Tensor:
    """Return Euclidean x/y/yaw error normalized by 2 m and 2 degrees."""

    pair_count, _ = _validate_pose_vecs(pose_vecs)
    if gt_pose.shape != (pair_count, 3):
        raise ValueError("gt_pose must have shape [P,3]")
    trans_scale = _validate_scalar("trans_scale", trans_scale, positive=True)
    yaw_scale = _validate_scalar("yaw_scale", yaw_scale, positive=True)
    eps = _validate_scalar("eps", eps, positive=True)
    trans_scale = max(trans_scale, eps)
    yaw_scale = max(yaw_scale, eps)

    gt_pose = gt_pose.to(device=pose_vecs.device, dtype=pose_vecs.dtype)
    pose_finite = torch.isfinite(pose_vecs).all(dim=-1)
    gt_finite = torch.isfinite(gt_pose).all(dim=-1)
    finite_pair = pose_finite & gt_finite.unsqueeze(-1)

    safe_pose = torch.where(torch.isfinite(pose_vecs), pose_vecs,
                            torch.zeros_like(pose_vecs))
    safe_gt = torch.where(torch.isfinite(gt_pose), gt_pose,
                          torch.zeros_like(gt_pose))
    xy_error = (safe_pose[..., :2] - safe_gt[:, None, :2]) / trans_scale
    yaw_error = wrap_angle(
        safe_pose[..., 2] - safe_gt[:, None, 2]) / yaw_scale
    error = torch.linalg.vector_norm(
        torch.cat((xy_error, yaw_error.unsqueeze(-1)), dim=-1), dim=-1)
    return torch.where(
        finite_pair, error, torch.full_like(error, torch.inf))


def soft_oracle_target(
    pose_vecs: Tensor,
    gt_pose: Tensor,
    canonical_mask: Tensor,
    temperature: float = 0.25,
    raw_safety_margin: float = 0.05,
) -> Tensor:
    """Build a finite soft target over unique candidates with a raw preference."""

    pair_count, candidate_count = _validate_pose_vecs(pose_vecs)
    if canonical_mask.shape != (pair_count, candidate_count):
        raise ValueError("canonical_mask must have shape [P,K]")
    temperature = _validate_scalar("temperature", temperature, positive=True)
    raw_safety_margin = _validate_scalar(
        "raw_safety_margin", raw_safety_margin, positive=False)

    error = normalized_pose_error(pose_vecs, gt_pose)
    penalty = torch.full_like(error, raw_safety_margin)
    penalty[:, 0] = 0.0
    cost = error + penalty
    canonical_mask = canonical_mask.to(
        device=pose_vecs.device, dtype=torch.bool)
    eligible = canonical_mask & torch.isfinite(cost)

    has_eligible = eligible.any(dim=-1, keepdim=True)
    row_min = cost.masked_fill(~eligible, torch.inf).amin(
        dim=-1, keepdim=True)
    row_min = torch.where(has_eligible, row_min, torch.zeros_like(row_min))
    centered_cost = torch.where(
        eligible, cost - row_min, torch.zeros_like(cost))
    safe_temperature = cost.new_tensor(temperature).clamp_min(
        torch.finfo(cost.dtype).tiny)
    logits = -centered_cost / safe_temperature
    masked_logits = logits.masked_fill(~eligible, -torch.inf)

    raw_fallback = torch.full_like(masked_logits, -torch.inf)
    raw_fallback[:, 0] = 0.0
    safe_logits = torch.where(has_eligible, masked_logits, raw_fallback)
    return torch.softmax(safe_logits, dim=-1)


def select_oracle_candidate(
    pose_vecs: Tensor,
    gt_pose: Tensor,
    canonical_mask: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Select the lowest-error unique candidate with an exact raw fallback."""

    pair_count, candidate_count = _validate_pose_vecs(pose_vecs)
    if canonical_mask.shape != (pair_count, candidate_count):
        raise ValueError("canonical_mask must have shape [P,K]")

    error = normalized_pose_error(pose_vecs, gt_pose)
    canonical_mask = canonical_mask.to(
        device=pose_vecs.device, dtype=torch.bool)
    eligible = canonical_mask & torch.isfinite(error)
    masked_error = error.masked_fill(~eligible, torch.inf)
    selected_index = masked_error.argmin(dim=-1)
    selected_index = torch.where(
        eligible.any(dim=-1), selected_index, torch.zeros_like(selected_index))

    selected_pose = pose_vecs.gather(
        1, selected_index[:, None, None].expand(-1, 1, 3)).squeeze(1)
    selected_error = error.gather(1, selected_index[:, None]).squeeze(1)
    return selected_pose, selected_index, selected_error
