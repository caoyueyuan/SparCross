"""Batched weighted SE(2) estimation for sparse STAMP 2.0 matches."""

import math
from dataclasses import dataclass
from enum import IntFlag
from typing import Tuple

import torch
from torch import Tensor

from .se2 import apply_se2, wrap_angle, xyyaw_to_matrix


class SE2SolveStatus(IntFlag):
    OK = 0
    NONFINITE = 1
    INSUFFICIENT_SUPPORT = 2
    ZERO_WEIGHT = 4
    ZERO_SPREAD = 8
    UNOBSERVABLE_ROTATION = 16
    EXCESSIVE_CORRECTION = 32


@dataclass(frozen=True)
class SE2SolveResult:
    delta_xyyaw: Tensor
    delta_transform: Tensor
    valid: Tensor
    status: Tensor
    weight_sum: Tensor
    match_count: Tensor
    effective_support: Tensor
    rmse_before: Tensor
    rmse_after: Tensor
    rotation_coherence: Tensor


@dataclass(frozen=True)
class _SE2Evidence:
    delta_xyyaw: Tensor
    delta_transform: Tensor
    residual_after: Tensor
    weight_sum: Tensor
    normalized_spread: Tensor
    rotation_coherence: Tensor
    current_weight: Tensor
    squared_weight_sum: Tensor
    effective_support: Tensor
    residual_before: Tensor
    rmse_before: Tensor
    rmse_after: Tensor
    rotation_signal: Tensor
    translation_norm: Tensor
    wrapped_yaw: Tensor
    nonfinite: Tensor


def _validate_shapes(
    src_xy: Tensor,
    tgt_xy: Tensor,
    pair_weight: Tensor,
    pair_mask: Tensor,
) -> None:
    if src_xy.ndim != 3 or src_xy.shape[-1] != 2:
        raise ValueError("src_xy must have shape [P,N,2]")
    if tgt_xy.ndim != 3 or tgt_xy.shape[-1] != 2:
        raise ValueError("tgt_xy must have shape [P,M,2]")
    expected = (src_xy.shape[0], src_xy.shape[1], tgt_xy.shape[1])
    if pair_weight.shape != expected:
        raise ValueError("pair_weight must have shape [P,N,M]")
    if pair_mask.shape != expected:
        raise ValueError("pair_mask must have shape [P,N,M]")
    if tgt_xy.shape[0] != src_xy.shape[0]:
        raise ValueError("src_xy and tgt_xy must have the same batch size")


def _solve_once(
    src_pairs: Tensor,
    tgt_pairs: Tensor,
    weight: Tensor,
    eps: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    reduce_dims = (1, 2)
    weight_sum = weight.sum(dim=reduce_dims)
    denominator = weight_sum + eps
    source_centroid = (
        weight.unsqueeze(-1) * src_pairs).sum(dim=reduce_dims) / denominator.unsqueeze(-1)
    target_centroid = (
        weight.unsqueeze(-1) * tgt_pairs).sum(dim=reduce_dims) / denominator.unsqueeze(-1)

    source_centered = src_pairs - source_centroid[:, None, None, :]
    target_centered = tgt_pairs - target_centroid[:, None, None, :]
    sx, sy = source_centered.unbind(dim=-1)
    tx, ty = target_centered.unbind(dim=-1)
    a = (weight * (sx * tx + sy * ty)).sum(dim=reduce_dims)
    b = (weight * (sx * ty - sy * tx)).sum(dim=reduce_dims)

    rotation_energy = a.square() + b.square()
    observable = rotation_energy > eps * eps
    safe_a = torch.where(observable, a, torch.ones_like(a))
    safe_b = torch.where(observable, b, torch.zeros_like(b))
    yaw = torch.atan2(safe_b, safe_a)
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    rotated_source_x = cos_yaw * source_centroid[:, 0] - sin_yaw * source_centroid[:, 1]
    rotated_source_y = sin_yaw * source_centroid[:, 0] + cos_yaw * source_centroid[:, 1]
    translation = torch.stack(
        (
            target_centroid[:, 0] - rotated_source_x,
            target_centroid[:, 1] - rotated_source_y,
        ),
        dim=-1,
    )
    delta_xyyaw = torch.cat((translation, yaw.unsqueeze(-1)), dim=-1)
    delta_transform = xyyaw_to_matrix(delta_xyyaw)

    source_squared_radius = source_centered.square().sum(dim=-1)
    normalized_spread = (
        weight * source_squared_radius).sum(dim=reduce_dims) / denominator
    rotation_signal = torch.sqrt(rotation_energy)
    rotation_coherence = rotation_signal / (
        weight_sum * normalized_spread + eps)
    residual = torch.linalg.vector_norm(
        apply_se2(delta_transform[:, None, :, :], src_pairs) - tgt_pairs,
        dim=-1,
    )
    return (
        delta_xyyaw,
        delta_transform,
        residual,
        weight_sum,
        normalized_spread,
        rotation_coherence,
    )


def _weighted_rmse(residual: Tensor, weight: Tensor, eps: float) -> Tensor:
    weight_sum = weight.sum(dim=(1, 2))
    squared_error = (weight * residual.square()).sum(dim=(1, 2))
    mean_squared_error = squared_error / (weight_sum + eps)
    positive = mean_squared_error > 0.0
    safe_mean_squared_error = torch.where(
        positive, mean_squared_error, torch.ones_like(mean_squared_error))
    root = torch.sqrt(safe_mean_squared_error)
    return torch.where(
        positive,
        root,
        torch.zeros_like(mean_squared_error),
    )


def _with_status(status: Tensor, condition: Tensor, flag: SE2SolveStatus) -> Tensor:
    return status | condition.to(dtype=status.dtype) * int(flag)


def _nonfinite_rows(*evidence: Tensor) -> Tensor:
    batch_size = evidence[0].shape[0]
    if batch_size == 0:
        return torch.zeros(
            0, dtype=torch.bool, device=evidence[0].device)
    return torch.stack([
        ~torch.isfinite(value).reshape(batch_size, -1).all(dim=1)
        for value in evidence
    ]).any(dim=0)


def _where_rows(condition: Tensor, true_value: Tensor, false_value: Tensor) -> Tensor:
    row_shape = (condition.shape[0],) + (1,) * (true_value.ndim - 1)
    return torch.where(condition.reshape(row_shape), true_value, false_value)


def _compute_evidence(
    src_pairs: Tensor,
    tgt_pairs: Tensor,
    original_weight: Tensor,
    huber_delta: float,
    irls_iters: int,
    eps: float,
) -> _SE2Evidence:
    current_weight = original_weight
    estimate = _solve_once(src_pairs, tgt_pairs, current_weight, eps)
    derived_nonfinite = _nonfinite_rows(*estimate)
    for _ in range(max(int(irls_iters), 0)):
        residual = estimate[2]
        robust_factor = torch.minimum(
            torch.ones_like(residual),
            torch.as_tensor(
                huber_delta, dtype=residual.dtype, device=residual.device
            )
            / (residual + eps),
        )
        current_weight = original_weight * robust_factor
        derived_nonfinite = derived_nonfinite | _nonfinite_rows(
            robust_factor, current_weight)
        estimate = _solve_once(src_pairs, tgt_pairs, current_weight, eps)
        derived_nonfinite = derived_nonfinite | _nonfinite_rows(*estimate)

    (
        delta_xyyaw,
        delta_transform,
        residual_after,
        weight_sum,
        normalized_spread,
        rotation_coherence,
    ) = estimate
    squared_weight_sum = current_weight.square().sum(dim=(1, 2))
    effective_support = weight_sum.square() / (squared_weight_sum + eps)
    residual_before = torch.linalg.vector_norm(src_pairs - tgt_pairs, dim=-1)
    rmse_before = _weighted_rmse(residual_before, current_weight, eps)
    rmse_after = _weighted_rmse(residual_after, current_weight, eps)
    rotation_signal = rotation_coherence * (
        weight_sum * normalized_spread + eps)
    translation_norm = torch.linalg.vector_norm(delta_xyyaw[:, :2], dim=-1)
    wrapped_yaw = wrap_angle(delta_xyyaw[:, 2])
    derived_nonfinite = derived_nonfinite | _nonfinite_rows(
        current_weight,
        delta_xyyaw,
        delta_transform,
        residual_after,
        weight_sum,
        normalized_spread,
        rotation_coherence,
        squared_weight_sum,
        effective_support,
        residual_before,
        rmse_before,
        rmse_after,
        rotation_signal,
        translation_norm,
        wrapped_yaw,
    )
    return _SE2Evidence(
        delta_xyyaw=delta_xyyaw,
        delta_transform=delta_transform,
        residual_after=residual_after,
        weight_sum=weight_sum,
        normalized_spread=normalized_spread,
        rotation_coherence=rotation_coherence,
        current_weight=current_weight,
        squared_weight_sum=squared_weight_sum,
        effective_support=effective_support,
        residual_before=residual_before,
        rmse_before=rmse_before,
        rmse_after=rmse_after,
        rotation_signal=rotation_signal,
        translation_norm=translation_norm,
        wrapped_yaw=wrapped_yaw,
        nonfinite=derived_nonfinite,
    )


def solve_weighted_se2(
    src_xy,
    tgt_xy,
    pair_weight,
    pair_mask,
    min_matches=3,
    min_effective=2.0,
    min_spread=0.25,
    huber_delta=1.0,
    irls_iters=2,
    max_translation=8.0,
    max_yaw=math.radians(10.0),
    eps=1e-6,
) -> SE2SolveResult:
    """Estimate one weighted planar correction per batch row."""

    _validate_shapes(src_xy, tgt_xy, pair_weight, pair_mask)
    device = src_xy.device
    src_xy = src_xy.to(dtype=torch.float32)
    tgt_xy = tgt_xy.to(device=device, dtype=torch.float32)
    pair_weight = pair_weight.to(device=device, dtype=torch.float32)
    pair_mask = pair_mask.to(device=device, dtype=torch.bool)

    batch_size, source_count = src_xy.shape[:2]
    target_count = tgt_xy.shape[1]
    src_pairs = src_xy[:, :, None, :].expand(-1, -1, target_count, -1)
    tgt_pairs = tgt_xy[:, None, :, :].expand(-1, source_count, -1, -1)

    zeros_src = torch.zeros_like(src_pairs)
    zeros_tgt = torch.zeros_like(tgt_pairs)
    masked_src = torch.where(pair_mask.unsqueeze(-1), src_pairs, zeros_src)
    masked_tgt = torch.where(pair_mask.unsqueeze(-1), tgt_pairs, zeros_tgt)
    masked_weight = torch.where(pair_mask, pair_weight, torch.zeros_like(pair_weight))
    nonfinite = (
        ~torch.isfinite(masked_src).flatten(start_dim=1).all(dim=1)
        | ~torch.isfinite(masked_tgt).flatten(start_dim=1).all(dim=1)
        | ~torch.isfinite(masked_weight).flatten(start_dim=1).all(dim=1)
        | (masked_weight < 0.0).flatten(start_dim=1).any(dim=1)
    )
    src_pairs = torch.where(torch.isfinite(masked_src), masked_src, zeros_src)
    tgt_pairs = torch.where(torch.isfinite(masked_tgt), masked_tgt, zeros_tgt)
    usable_weight = torch.isfinite(masked_weight) & (masked_weight > 0.0)
    original_weight = torch.where(
        usable_weight, masked_weight, torch.zeros_like(masked_weight))

    with torch.no_grad():
        probe = _compute_evidence(
            src_pairs.detach(),
            tgt_pairs.detach(),
            original_weight.detach(),
            huber_delta,
            irls_iters,
            eps,
        )
    unsafe_rows = nonfinite | probe.nonfinite
    safe_src_pairs = _where_rows(unsafe_rows, zeros_src, src_pairs)
    safe_tgt_pairs = _where_rows(unsafe_rows, zeros_tgt, tgt_pairs)
    safe_weight = _where_rows(
        unsafe_rows, torch.zeros_like(original_weight), original_weight)
    evidence = _compute_evidence(
        safe_src_pairs,
        safe_tgt_pairs,
        safe_weight,
        huber_delta,
        irls_iters,
        eps,
    )
    nonfinite = unsafe_rows | evidence.nonfinite
    delta_xyyaw = _where_rows(
        nonfinite, probe.delta_xyyaw, evidence.delta_xyyaw)
    delta_transform = _where_rows(
        nonfinite, probe.delta_transform, evidence.delta_transform)
    weight_sum = _where_rows(
        nonfinite, probe.weight_sum, evidence.weight_sum)
    normalized_spread = _where_rows(
        nonfinite, probe.normalized_spread, evidence.normalized_spread)
    rotation_coherence = _where_rows(
        nonfinite, probe.rotation_coherence, evidence.rotation_coherence)
    effective_support = _where_rows(
        nonfinite, probe.effective_support, evidence.effective_support)
    rmse_before = _where_rows(
        nonfinite, probe.rmse_before, evidence.rmse_before)
    rmse_after = _where_rows(
        nonfinite, probe.rmse_after, evidence.rmse_after)
    rotation_signal = _where_rows(
        nonfinite, probe.rotation_signal, evidence.rotation_signal)
    translation_norm = _where_rows(
        nonfinite, probe.translation_norm, evidence.translation_norm)
    wrapped_yaw = _where_rows(
        nonfinite, probe.wrapped_yaw, evidence.wrapped_yaw)
    match_count = pair_mask.sum(dim=(1, 2))

    status = torch.zeros(batch_size, dtype=torch.int64, device=device)
    status = _with_status(status, nonfinite, SE2SolveStatus.NONFINITE)
    status = _with_status(
        status,
        (match_count < min_matches) | (effective_support < min_effective),
        SE2SolveStatus.INSUFFICIENT_SUPPORT,
    )
    status = _with_status(
        status, weight_sum <= eps, SE2SolveStatus.ZERO_WEIGHT)
    status = _with_status(
        status, normalized_spread < min_spread, SE2SolveStatus.ZERO_SPREAD)
    status = _with_status(
        status, rotation_signal <= eps, SE2SolveStatus.UNOBSERVABLE_ROTATION)
    excessive = (
        (translation_norm > max_translation) | (wrapped_yaw.abs() > max_yaw))
    status = _with_status(
        status, excessive, SE2SolveStatus.EXCESSIVE_CORRECTION)

    valid = status == int(SE2SolveStatus.OK)
    identity = torch.eye(
        3, dtype=delta_transform.dtype, device=device).expand(batch_size, -1, -1)
    delta_transform = torch.where(
        valid[:, None, None], delta_transform, identity)
    delta_xyyaw = torch.where(
        valid[:, None], delta_xyyaw, torch.zeros_like(delta_xyyaw))
    finite_max = torch.finfo(weight_sum.dtype).max
    delta_transform = torch.nan_to_num(delta_transform)
    delta_xyyaw = torch.nan_to_num(delta_xyyaw)
    weight_sum = torch.nan_to_num(
        weight_sum, nan=0.0, posinf=finite_max, neginf=0.0)
    effective_support = torch.nan_to_num(
        effective_support, nan=0.0, posinf=finite_max, neginf=0.0)
    rmse_before = torch.nan_to_num(
        rmse_before, nan=finite_max, posinf=finite_max, neginf=finite_max)
    rmse_after = torch.nan_to_num(
        rmse_after, nan=finite_max, posinf=finite_max, neginf=finite_max)
    rotation_coherence = torch.nan_to_num(
        rotation_coherence, nan=0.0, posinf=finite_max, neginf=0.0)
    return SE2SolveResult(
        delta_xyyaw=delta_xyyaw,
        delta_transform=delta_transform,
        valid=valid,
        status=status,
        weight_sum=weight_sum,
        match_count=match_count,
        effective_support=effective_support,
        rmse_before=rmse_before,
        rmse_after=rmse_after,
        rotation_coherence=rotation_coherence,
    )
