"""Learned reliability selector for STAMP 2.0 Gate-B.

Consumes the candidate bank produced by Subproject A and outputs:
- posterior weights over three SE(2) hypotheses
- tangent-space fused pose
- per-collaborator confidence
- improvement gate prediction
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .candidates import normalized_pose_error, soft_oracle_target
from .geometry import SE2SolveStatus
from .se2 import left_compose_planar_4x4, matrix_to_xyyaw, wrap_angle, xyyaw_to_matrix


def _validate_pair_tensors(
    candidate_vec: Tensor,
    candidate_valid: Tensor,
    candidate_canonical: Tensor,
    candidate_quality: Tensor,
    effective_support: Tensor,
    rmse_before: Tensor,
    rmse_after: Tensor,
    mean_match_entropy: Tensor,
    solver_status: Tensor,
) -> Tuple[int, int]:
    """Validate shapes and return (pair_count, candidate_count)."""
    if candidate_vec.ndim != 3 or candidate_vec.shape[-1] != 3:
        raise ValueError("candidate_vec must have shape [P,3,3]")
    pair_count, candidate_count = candidate_vec.shape[:2]
    if candidate_count != 3:
        raise ValueError("candidate_vec must contain exactly 3 candidate types")

    for name, value in [
        ("candidate_valid", candidate_valid),
        ("candidate_canonical", candidate_canonical),
        ("candidate_quality", candidate_quality),
    ]:
        if value.shape != (pair_count, candidate_count):
            raise ValueError(f"{name} must have shape [{pair_count},{candidate_count}]")

    for name, value in [
        ("effective_support", effective_support),
        ("rmse_before", rmse_before),
        ("rmse_after", rmse_after),
        ("mean_match_entropy", mean_match_entropy),
    ]:
        if value.shape != (pair_count, 2):
            raise ValueError(f"{name} must have shape [{pair_count},2]")

    if solver_status.shape != (pair_count, 2):
        raise ValueError(f"solver_status must have shape [{pair_count},2]")

    return pair_count, candidate_count


def build_candidate_features(
    candidate_vec: Tensor,
    candidate_valid: Tensor,
    candidate_canonical: Tensor,
    candidate_quality: Tensor,
    effective_support: Tensor,
    rmse_before: Tensor,
    rmse_after: Tensor,
    mean_match_entropy: Tensor,
    solver_status: Tensor,
    max_corr_distance: float = 8.0,
    max_boxes: int = 64,
    eps: float = 1e-6,
) -> Tensor:
    """Build a [P,3,F] feature tensor suitable for a learned reliability selector.

    Candidate 0 (reported) receives zeros for all solver-derived fields.
    Candidates 1 (current) and 2 (temporal) share the same 11 solver-slots
    but draw from the appropriate solver index.

    Feature layout (11 solver slots + 5 shared = 16 dims):

    Solver slots (set to zero for candidate 0):
      0   delta_x / max_corr_distance
      1   delta_y / max_corr_distance
      2   sin(delta_yaw)
      3   cos(delta_yaw)
      4   effective_support / max_boxes  (clamped)
      5   rmse_before / max_corr_distance  (clamped)
      6   rmse_after / max_corr_distance  (clamped)
      7   mean_match_entropy
      8   solver_ok  (1.0 if status == OK)
      9   has_sufficient_support  (1.0 if INSUFFICIENT_SUPPORT not set)
     10   has_rotation  (1.0 if UNOBSERVABLE_ROTATION not set)

    Shared slots (same for all 3 candidates):
     11   candidate_quality
     12   candidate_valid  (float)
     13   candidate_canonical  (float)
     14   is_reported  (1.0 for candidate 0, 0.0 otherwise)
     15   is_corrected  (1.0 for candidates 1,2 when valid, 0.0 otherwise)
    """
    pair_count, candidate_count = _validate_pair_tensors(
        candidate_vec, candidate_valid, candidate_canonical,
        candidate_quality, effective_support, rmse_before, rmse_after,
        mean_match_entropy, solver_status,
    )

    device = candidate_vec.device
    dtype = candidate_vec.dtype
    feature_dim = 16

    features = torch.zeros(
        pair_count, candidate_count, feature_dim, device=device, dtype=dtype)

    finite_pose = torch.isfinite(candidate_vec).all(dim=-1)
    safe_vec = torch.where(
        finite_pose.unsqueeze(-1), candidate_vec, torch.zeros_like(candidate_vec))

    reported_xy = safe_vec[:, 0, :2]
    reported_yaw = safe_vec[:, 0, 2]
    max_dist = max(float(max_corr_distance), eps)
    max_box = max(float(max_boxes), 1)

    for k in range(1, candidate_count):
        solver_idx = k - 1

        delta_xy = (safe_vec[:, k, :2] - reported_xy) / max_dist
        delta_yaw = wrap_angle(safe_vec[:, k, 2] - reported_yaw)
        features[:, k, 0] = delta_xy[:, 0]
        features[:, k, 1] = delta_xy[:, 1]
        features[:, k, 2] = torch.sin(delta_yaw)
        features[:, k, 3] = torch.cos(delta_yaw)

        eff = effective_support[:, solver_idx].clamp(0.0, float(max_box))
        features[:, k, 4] = eff / max_box
        before = rmse_before[:, solver_idx].clamp(0.0, max_dist)
        features[:, k, 5] = before / max_dist
        after = rmse_after[:, solver_idx].clamp(0.0, max_dist)
        features[:, k, 6] = after / max_dist

        entropy = mean_match_entropy[:, solver_idx]
        features[:, k, 7] = torch.where(
            torch.isfinite(entropy), entropy.clamp(0.0, 1.0),
            torch.ones_like(entropy))

        status_int = solver_status[:, solver_idx].to(dtype=torch.long)
        ok_mask = status_int == 0
        features[:, k, 8] = ok_mask.to(dtype=dtype)
        features[:, k, 9] = (
            (status_int & int(SE2SolveStatus.INSUFFICIENT_SUPPORT)) == 0
        ).to(dtype=dtype)
        features[:, k, 10] = (
            (status_int & int(SE2SolveStatus.UNOBSERVABLE_ROTATION)) == 0
        ).to(dtype=dtype)

    quality = torch.where(
        torch.isfinite(candidate_quality), candidate_quality,
        torch.zeros_like(candidate_quality))
    features[:, :, 11] = quality
    features[:, :, 12] = candidate_valid.to(dtype=dtype)
    features[:, :, 13] = candidate_canonical.to(dtype=dtype)
    features[:, :, 14] = torch.tensor(
        [1.0, 0.0, 0.0], device=device, dtype=dtype).unsqueeze(0)
    features[:, :, 15] = torch.where(
        candidate_valid.to(dtype=torch.bool) & candidate_canonical.to(dtype=torch.bool),
        torch.tensor([0.0, 1.0, 1.0], device=device, dtype=dtype).unsqueeze(0),
        torch.zeros_like(features[:, :, 15]),
    )

    finite_features = torch.isfinite(features)
    features = torch.where(finite_features, features, torch.zeros_like(features))
    return features


def tangent_space_fuse(
    candidate_vec: Tensor,
    posterior: Tensor,
) -> Tensor:
    """Weighted average of SE(2) vectors treated as tangent-space elements.

    All computations are relative to candidate 0 (reported pose).
    The exponential map for SE(2) is the identity in (dx, dy, dyaw)
    coordinates, so the weighted average is computed directly.

    Args:
        candidate_vec: [P, 3, 3] — (x, y, yaw) per candidate.
        posterior: [P, 3] — normalized weights summing to 1.

    Returns:
        fused_vec: [P, 3] — weighted-average (x, y, yaw).
    """
    weighted_xy = (candidate_vec[:, :, :2] * posterior.unsqueeze(-1)).sum(dim=1)
    weighted_sin = (torch.sin(candidate_vec[:, :, 2]) * posterior).sum(dim=1)
    weighted_cos = (torch.cos(candidate_vec[:, :, 2]) * posterior).sum(dim=1)
    fused_yaw = torch.atan2(weighted_sin, weighted_cos)
    return torch.stack([weighted_xy[:, 0], weighted_xy[:, 1], fused_yaw], dim=-1)


def tangent_delta(
    candidate_vec: Tensor,
    reference_idx: int = 0,
) -> Tensor:
    """Compute tangent-space deltas of non-reference candidates vs reference.

    Args:
        candidate_vec: [P, 3, 3].
        reference_idx: index of the reference candidate (default 0 = reported).

    Returns:
        deltas: [P, 3, 3] — for candidate i:
            [dx_i - dx_ref, dy_i - dy_ref, wrap(yaw_i - yaw_ref)].
            Row `reference_idx` is all zeros.
    """
    pair_count = candidate_vec.shape[0]
    device = candidate_vec.device
    dtype = candidate_vec.dtype
    ref = candidate_vec[:, reference_idx]
    deltas = torch.zeros_like(candidate_vec)
    for k in range(candidate_vec.shape[1]):
        deltas[:, k, 0] = candidate_vec[:, k, 0] - ref[:, 0]
        deltas[:, k, 1] = candidate_vec[:, k, 1] - ref[:, 1]
        deltas[:, k, 2] = wrap_angle(candidate_vec[:, k, 2] - ref[:, 2])
    deltas[:, reference_idx, :] = 0.0
    return deltas


def conservative_interpolate(
    reported_vec: Tensor,
    posterior_vec: Tensor,
    confidence: Tensor,
) -> Tensor:
    """Interpolate from reported to posterior based on confidence.

    Args:
        reported_vec: [P, 3] — reported pose (candidate 0).
        posterior_vec: [P, 3] — posterior fused pose.
        confidence: [P] — scalar in [0, 1].

    Returns:
        final_vec: [P, 3] — interpolated pose vector.
    """
    alpha = confidence.clamp(0.0, 1.0)
    final_xy = (
        reported_vec[:, :2] + alpha.unsqueeze(-1) * (posterior_vec[:, :2] - reported_vec[:, :2])
    )
    delta_yaw = wrap_angle(posterior_vec[:, 2] - reported_vec[:, 2])
    final_yaw = wrap_angle(reported_vec[:, 2] + alpha * delta_yaw)
    return torch.stack([final_xy[:, 0], final_xy[:, 1], final_yaw], dim=-1)


class STAMPReliabilityModule(nn.Module):
    """Learned reliability selector for three SE(2) pose hypotheses.

    Consumes per-candidate geometric evidence and outputs:
    - posterior weights (3-class softmax)
    - tangent-space fused pose
    - improvement gate prediction
    - per-pair confidence

    Conservative at initialization: the improvement gate is biased low
    (sigmoid bias = -2.0 → ~0.12), and the candidate prior is zero-centered.
    """

    def __init__(
        self,
        feature_dim: int = 16,
        hidden_dim: int = 64,
        gate_hidden_dim: int = 32,
        temperature: float = 0.25,
        weighting_mode: str = "learned",
        gate_enabled: bool = True,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.temperature = float(temperature)
        if weighting_mode not in ("learned", "uniform"):
            raise ValueError("weighting_mode must be 'learned' or 'uniform'")
        self.weighting_mode = weighting_mode
        self.gate_enabled = bool(gate_enabled)

        self.candidate_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
        )

        self.quality_head = nn.Linear(self.hidden_dim, 1)
        self.uncertainty_head = nn.Linear(self.hidden_dim, 1)

        self.candidate_prior = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        self.gate_encoder = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.gate_hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(self.gate_hidden_dim),
            nn.Linear(self.gate_hidden_dim, self.gate_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gate_head = nn.Linear(self.gate_hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        # Small-scale init so gradients flow from step 1
        for module in (self.quality_head, self.uncertainty_head):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)

        nn.init.constant_(self.uncertainty_head.bias, 1.0)

        nn.init.normal_(self.gate_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.gate_head.bias, -2.0)

    def _encode_candidates(self, features: Tensor) -> Tensor:
        """Encode per-candidate features into hidden representations.

        Args:
            features: [P, 3, F].

        Returns:
            embeddings: [P, 3, H].
        """
        pair_count, candidate_count, feat_dim = features.shape
        flat = features.reshape(-1, feat_dim)
        encoded = self.candidate_encoder(flat)
        return encoded.reshape(pair_count, candidate_count, self.hidden_dim)

    def _centered_prior(self, device, dtype) -> Tensor:
        prior = self.candidate_prior.to(device=device, dtype=dtype)
        return prior - prior.mean()

    def forward(
        self,
        candidate_vec: Tensor,
        candidate_valid: Tensor,
        candidate_canonical: Tensor,
        candidate_quality: Tensor,
        effective_support: Tensor,
        rmse_before: Tensor,
        rmse_after: Tensor,
        mean_match_entropy: Tensor,
        solver_status: Tensor,
    ) -> Dict[str, Tensor]:
        """Produce learned posterior, fused pose, and confidence.

        Args:
            candidate_vec: [P, 3, 3] — (x, y, yaw) per candidate.
            candidate_valid: [P, 3] bool.
            candidate_canonical: [P, 3] bool (after dedup).
            candidate_quality: [P, 3] float.
            effective_support: [P, 2] float.
            rmse_before: [P, 2], rmse_after: [P, 2] float.
            mean_match_entropy: [P, 2] float.
            solver_status: [P, 2] long.

        Returns dict with keys:
            posterior: [P, 3] — normalized weights.
            posterior_pose_vec: [P, 3] — tangent-space fused pose.
            confidence: [P] — conservative confidence scalar.
            gate_logit: [P] — raw gate logit (pre-sigmoid).
            gate_output: [P] — sigmoid gate output.
            quality_logit: [P, 3] — per-candidate quality.
            log_variance: [P, 3] — per-candidate log variance.
        """
        pair_count, _ = _validate_pair_tensors(
            candidate_vec, candidate_valid, candidate_canonical,
            candidate_quality, effective_support, rmse_before, rmse_after,
            mean_match_entropy, solver_status,
        )
        device = candidate_vec.device
        dtype = candidate_vec.dtype

        features = build_candidate_features(
            candidate_vec, candidate_valid, candidate_canonical,
            candidate_quality, effective_support, rmse_before, rmse_after,
            mean_match_entropy, solver_status,
        )

        embeddings = self._encode_candidates(features)

        quality_logit = self.quality_head(embeddings).squeeze(-1)
        log_variance = self.uncertainty_head(embeddings).squeeze(-1)
        log_variance = log_variance.clamp(min=-5.0, max=5.0)

        centered_prior = self._centered_prior(device, dtype)

        eligible = candidate_valid.to(dtype=torch.bool) & candidate_canonical.to(dtype=torch.bool)
        logits = centered_prior.unsqueeze(0) + quality_logit - 0.5 * log_variance
        posterior = torch.where(
            eligible,
            F.softmax(logits / self.temperature, dim=-1),
            torch.zeros_like(logits),
        )

        if self.weighting_mode == "uniform":
            posterior = eligible.to(dtype=dtype)
        row_sum = posterior.sum(dim=-1, keepdim=True)
        posterior = torch.where(
            row_sum > 0,
            posterior / row_sum.clamp(min=1e-8),
            _fallback_posterior(pair_count, device, dtype),
        )

        posterior_vec = tangent_space_fuse(candidate_vec, posterior)

        pooled = embeddings.reshape(pair_count, -1)
        gate_context = self.gate_encoder(pooled)
        gate_logit = self.gate_head(gate_context).squeeze(-1)
        gate_output = torch.sigmoid(gate_logit)

        evidence_ok = torch.ones(pair_count, device=device, dtype=dtype)
        has_corrected = eligible[:, 1:].any(dim=-1)
        evidence_ok = torch.where(
            has_corrected,
            evidence_ok,
            torch.zeros_like(evidence_ok),
        )
        confidence = gate_output * evidence_ok if self.gate_enabled else evidence_ok

        reported_vec = candidate_vec[:, 0, :]
        fused_vec = conservative_interpolate(reported_vec, posterior_vec, confidence)
        fused_vec = torch.where(
            torch.isfinite(fused_vec).all(dim=-1, keepdim=True),
            fused_vec,
            reported_vec,
        )

        return {
            "posterior": posterior,
            "posterior_pose_vec": posterior_vec,
            "fused_pose_vec": fused_vec,
            "confidence": confidence,
            "gate_logit": gate_logit,
            "gate_output": gate_output,
            "quality_logit": quality_logit,
            "log_variance": log_variance,
        }


def _fallback_posterior(
    pair_count: int, device: torch.device, dtype: torch.dtype,
) -> Tensor:
    posterior = torch.zeros(pair_count, 3, device=device, dtype=dtype)
    posterior[:, 0] = 1.0
    return posterior


def build_improvement_target(
    candidate_vec: Tensor,
    gt_pose_vec: Tensor,
    canonical_mask: Tensor,
    margin: float = 0.8,
) -> Tensor:
    """Binary target for improvement gate: 1.0 if a non-reported canonical
    candidate is closer to GT than the reported pose by the given margin.

    Args:
        candidate_vec: [P, 3, 3].
        gt_pose_vec: [P, 3].
        canonical_mask: [P, 3] bool.
        margin: multiplicative margin (0.8 = candidate must be 20% closer).

    Returns:
        target: [P] — 1.0 if improvement exists, 0.0 otherwise.
    """
    error = normalized_pose_error(candidate_vec, gt_pose_vec)
    reported_error = error[:, 0]
    corrected_error = error[:, 1:].clone()
    invalid = ~canonical_mask[:, 1:]
    corrected_error = corrected_error.masked_fill(invalid, torch.inf)
    best_corrected = corrected_error.amin(dim=-1)

    finite = torch.isfinite(reported_error) & torch.isfinite(best_corrected)
    improved = (best_corrected < reported_error * margin) & (reported_error > 1e-6)
    target = (finite & improved).to(dtype=candidate_vec.dtype)
    return target


def compute_gate_b_losses(
    reliability_output: Dict[str, Tensor],
    candidate_vec: Tensor,
    candidate_valid: Tensor,
    candidate_canonical: Tensor,
    gt_pose_vec: Tensor,
    gt_valid: Tensor,
    max_corr_distance: float = 8.0,
    residual_yaw_limit_rad: float = 0.174533,
    loss_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Tensor]:
    """Compute all five Gate-B losses for one batch-collapsed set of pairs.

    Args:
        reliability_output: dict from STAMPReliabilityModule.forward().
        candidate_vec: [P, 3, 3].
        candidate_valid: [P, 3] bool.
        candidate_canonical: [P, 3] bool.
        gt_pose_vec: [P, 3].
        gt_valid: [P] bool.
        max_corr_distance: normalizer for translation.
        residual_yaw_limit_rad: normalizer for yaw (default ~10 deg).
        loss_weights: optional dict with keys pose, kl, nll, gate, identity.

    Returns:
        loss_dict with keys: stamp_pose_loss, stamp_kl_loss, stamp_nll_loss,
        stamp_gate_loss, stamp_identity_loss.
    """
    if loss_weights is None:
        loss_weights = {}

    device = candidate_vec.device
    dtype = candidate_vec.dtype
    valid = gt_valid.to(dtype=torch.bool)
    if not valid.any():
        zero = torch.tensor(0.0, device=device, dtype=dtype)
        return {
            "stamp_pose_loss": zero,
            "stamp_kl_loss": zero,
            "stamp_nll_loss": zero,
            "stamp_gate_loss": zero,
            "stamp_identity_loss": zero,
        }

    posterior = reliability_output["posterior"][valid]
    posterior_vec = reliability_output["posterior_pose_vec"][valid]
    fused_vec = reliability_output["fused_pose_vec"][valid]
    gate_output = reliability_output["gate_output"][valid]
    quality_logit = reliability_output["quality_logit"][valid]
    log_variance = reliability_output["log_variance"][valid]

    gt = gt_pose_vec[valid]
    cand_vec = candidate_vec[valid]
    cand_valid = candidate_valid[valid]
    cand_canonical = candidate_canonical[valid]

    eps = 1e-6
    norm_trans = max(float(max_corr_distance), eps)
    norm_yaw = max(float(residual_yaw_limit_rad), eps)

    w_pose = float(loss_weights.get("pose", 1.0))
    w_kl = float(loss_weights.get("kl", 0.5))
    w_nll = float(loss_weights.get("nll", 0.1))
    w_gate = float(loss_weights.get("gate", 0.5))
    w_identity = float(loss_weights.get("identity", 0.1))

    # 1. Posterior pose loss — SmoothL1 on normalized xy + sin/cos yaw
    pred_xy = fused_vec[:, :2] / norm_trans
    tgt_xy = gt[:, :2] / norm_trans
    pred_sin = torch.sin(fused_vec[:, 2])
    pred_cos = torch.cos(fused_vec[:, 2])
    tgt_sin = torch.sin(gt[:, 2])
    tgt_cos = torch.cos(gt[:, 2])
    pred_repr = torch.stack([pred_xy[:, 0], pred_xy[:, 1], pred_sin, pred_cos], dim=-1)
    tgt_repr = torch.stack([tgt_xy[:, 0], tgt_xy[:, 1], tgt_sin, tgt_cos], dim=-1)
    loss_pose = F.smooth_l1_loss(pred_repr, tgt_repr, beta=0.25, reduction="mean")

    # 2. KL to soft oracle target
    soft_target = soft_oracle_target(cand_vec, gt, cand_canonical)
    log_posterior = torch.where(
        posterior > 0,
        torch.log(posterior.clamp(min=1e-8)),
        torch.zeros_like(posterior),
    )
    loss_kl = F.kl_div(
        log_posterior, soft_target, reduction="batchmean", log_target=False)

    # 3. Uncertainty NLL
    cand_error = normalized_pose_error(cand_vec, gt)
    eligible = cand_valid.to(dtype=torch.bool) & torch.isfinite(cand_error)
    nll_terms: list[Tensor] = []
    for k in range(3):
        mask = eligible[:, k]
        if mask.any():
            err = cand_error[:, k][mask]
            log_var = log_variance[:, k][mask]
            log_var_clamped = log_var.clamp(min=-5.0, max=5.0)
            var = torch.exp(log_var_clamped)
            nll = 0.5 * (log_var_clamped + err.square() / var.clamp(min=eps))
            nll_terms.append(nll.mean())
    loss_nll = torch.stack(nll_terms).mean() if nll_terms else torch.tensor(
        0.0, device=device, dtype=dtype)

    # 4. Improvement gate BCE
    gate_target = build_improvement_target(cand_vec, gt, cand_canonical)
    loss_gate = F.binary_cross_entropy(
        gate_output.clamp(eps, 1.0 - eps), gate_target, reduction="mean")

    # 5. Identity fallback — encourage posterior[0] = 1 on clean samples
    # Compute reported and best-corrected error manually
    safe_cand = torch.where(
        torch.isfinite(cand_vec), cand_vec, torch.zeros_like(cand_vec))
    safe_gt = torch.where(
        torch.isfinite(gt), gt, torch.zeros_like(gt))
    reported_xy_err = torch.linalg.vector_norm(
        (safe_cand[:, 0, :2] - safe_gt[:, :2]) / norm_trans, dim=-1)
    reported_yaw_err = wrap_angle(
        safe_cand[:, 0, 2] - safe_gt[:, 2]).abs() / norm_yaw
    reported_error = torch.sqrt(reported_xy_err.square() + reported_yaw_err.square())

    corrected_xy_err = torch.linalg.vector_norm(
        (safe_cand[:, 1:, :2] - safe_gt[:, None, :2]) / norm_trans,
        dim=-1,
    )
    corrected_yaw_err = wrap_angle(
        safe_cand[:, 1:, 2] - safe_gt[:, None, 2]
    ).abs() / norm_yaw
    corrected_error = torch.sqrt(
        corrected_xy_err.square() + corrected_yaw_err.square())
    corrected_eligible = (
        cand_valid[:, 1:].to(dtype=torch.bool)
        & cand_canonical[:, 1:].to(dtype=torch.bool)
        & torch.isfinite(corrected_error)
    )
    best_corrected_error = corrected_error.masked_fill(
        ~corrected_eligible, torch.inf).amin(dim=-1)
    clean_mask = (
        (best_corrected_error >= reported_error)
        & torch.isfinite(reported_error)
        & torch.isfinite(best_corrected_error)
    )
    loss_identity = torch.tensor(0.0, device=device, dtype=dtype)
    if clean_mask.any():
        loss_identity = -torch.log(
            posterior[:, 0][clean_mask].clamp(min=eps)).mean()

    return {
        "stamp_pose_loss": loss_pose * w_pose,
        "stamp_kl_loss": loss_kl * w_kl,
        "stamp_nll_loss": loss_nll * w_nll,
        "stamp_gate_loss": loss_gate * w_gate,
        "stamp_identity_loss": loss_identity * w_identity,
    }


__all__ = [
    "STAMPReliabilityModule",
    "build_candidate_features",
    "build_improvement_target",
    "compute_gate_b_losses",
    "conservative_interpolate",
    "tangent_delta",
    "tangent_space_fuse",
]
