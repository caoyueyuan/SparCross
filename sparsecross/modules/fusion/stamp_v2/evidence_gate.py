"""Opt-in current-frame match evidence and component-wise residual gating.

No detections, reported poses or descriptor tensors receive gradients. Ground
truth is used only by the loss helpers, never by the gate forward pass.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .se2 import apply_se2, matrix_to_xyyaw, wrap_angle


def interpolate_components(reported_vec, spatial_vec, coefficients):
    """Interpolate xy jointly and yaw on its shortest arc independently."""
    xy = reported_vec[..., :2] + coefficients[..., :1] * (
        spatial_vec[..., :2] - reported_vec[..., :2])
    yaw = wrap_angle(reported_vec[..., 2] + coefficients[..., 1] *
                     wrap_angle(spatial_vec[..., 2] - reported_vec[..., 2]))
    return torch.cat((xy, yaw.unsqueeze(-1)), -1)


@torch.no_grad()
def build_match_evidence(src_boxes, tgt_boxes, src_scores, tgt_scores,
                         initial_planar, delta_planar, match, distance_scale=8.):
    """Return [P,N,12] tokens and [P,N] mask, one per mutual source match.

    Layout: initial xy residual (2), corrected xy residual (2), initial signed
    heading sin/cos (2), source/target score (2), matching weight (1), source
    entropy (1), centered initial source xy (2). Distances share the scale.
    """
    if not math.isfinite(distance_scale) or distance_scale <= 0:
        raise ValueError('distance_scale must be finite and positive')
    count, sources = src_boxes.shape[:2]
    if sources == 0 or tgt_boxes.shape[1] == 0:
        return (src_boxes.new_zeros(count, sources, 12),
                torch.zeros(count, sources, device=src_boxes.device, dtype=torch.bool))
    # The existing matcher guarantees mutual argmax; reject ambiguous rows if
    # callers violate that contract rather than silently choosing a target.
    valid = match.pair_mask.sum(-1) == 1
    indices = match.pair_mask.long().argmax(-1)
    target = tgt_boxes.gather(1, indices[..., None].expand(-1, -1, 7))
    target_score = tgt_scores.gather(1, indices)
    weight = match.pair_weight.gather(2, indices[..., None]).squeeze(-1)
    initial_xy = match.transformed_src_xy
    corrected_xy = apply_se2(delta_planar, initial_xy)
    angle = wrap_angle(src_boxes[..., 6] + matrix_to_xyyaw(initial_planar)[:, None, 2]
                       - target[..., 6])
    core = torch.cat(((initial_xy - target[..., :2]) / distance_scale,
                      (corrected_xy - target[..., :2]) / distance_scale,
                      torch.sin(angle)[..., None], torch.cos(angle)[..., None],
                      src_scores[..., None], target_score[..., None],
                      weight[..., None], match.match_entropy[..., None]), -1)
    valid = valid & torch.isfinite(core).all(-1) & torch.isfinite(initial_xy).all(-1) & (weight > 0)
    safe_xy = torch.where(valid[..., None], initial_xy, torch.zeros_like(initial_xy))
    center = safe_xy.sum(1) / valid.sum(1).clamp_min(1)[:, None]
    local_xy = (safe_xy - center[:, None]) / distance_scale
    features = torch.cat((core, local_xy), -1)
    return torch.where(valid[..., None], features, torch.zeros_like(features)), valid


class MatchEvidenceGate(nn.Module):
    """Global statistics + attention-pooled matches, with separate xy/yaw gates."""

    def __init__(self, temperature=1., initial_bias=-2.):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive')
        if not math.isfinite(initial_bias):
            raise ValueError('initial_bias must be finite')
        self.temperature = float(temperature)
        self.global_encoder = nn.Sequential(nn.Linear(16, 64), nn.ReLU(),
            nn.LayerNorm(64), nn.Linear(64, 64), nn.ReLU())
        self.match_encoder = nn.Sequential(nn.Linear(12, 32), nn.ReLU(),
            nn.LayerNorm(32), nn.Linear(32, 64), nn.ReLU())
        self.attention_score = nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 1))
        self.fusion_projection = nn.Sequential(nn.Linear(128, 64), nn.ReLU())
        self.residual = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64))
        self.fusion_norm = nn.LayerNorm(64)
        self.translation_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.yaw_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        for head in (self.translation_head, self.yaw_head):
            nn.init.normal_(head[-1].weight, std=.01)
            nn.init.constant_(head[-1].bias, initial_bias)

    def forward(self, global_features, match_features, match_mask,
                reported_vec, spatial_vec, usable):
        global_features, match_features = global_features.detach(), match_features.detach()
        reported_vec, spatial_vec = reported_vec.detach(), spatial_vec.detach()
        if not torch.isfinite(reported_vec).all():
            raise ValueError('reported_vec must be finite')
        finite_local = torch.isfinite(match_features).all(-1)
        mask = match_mask.bool() & finite_local
        eligible = (usable.bool() & mask.any(-1) & (finite_local | ~match_mask.bool()).all(-1)
                    & torch.isfinite(global_features).all(-1) & torch.isfinite(spatial_vec).all(-1))
        global_encoding = self.global_encoder(torch.nan_to_num(global_features, nan=0., posinf=0., neginf=0.))
        local_encoding = self.match_encoder(torch.where(mask[..., None], match_features, torch.zeros_like(match_features)))
        score = self.attention_score(torch.cat((
            global_encoding[:, None].expand(-1, match_features.shape[1], -1), local_encoding), -1)).squeeze(-1)
        eligible = eligible & (torch.isfinite(score) | ~mask).all(-1)
        safe_score = torch.where(torch.isfinite(score), score, torch.zeros_like(score))
        # Finite masking avoids softmax(-inf, ..., -inf). Empty sets also work.
        attention = torch.softmax(safe_score.masked_fill(~mask, torch.finfo(safe_score.dtype).min), -1) * mask
        attention = attention / attention.sum(-1, keepdim=True).clamp_min(1e-12)
        pooled = (attention[..., None] * local_encoding).sum(1)
        fused = self.fusion_projection(torch.cat((global_encoding, pooled), -1))
        fused = F.relu(self.fusion_norm(fused + self.residual(fused)))
        logits = torch.cat((self.translation_head(fused), self.yaw_head(fused)), -1)
        eligible = eligible & torch.isfinite(logits).all(-1)
        safe_logits = torch.where(torch.isfinite(logits), logits, torch.zeros_like(logits))
        coefficients = torch.sigmoid(safe_logits / self.temperature) * eligible[:, None]
        safe_spatial = torch.where(eligible[:, None], spatial_vec, reported_vec)
        updated = interpolate_components(reported_vec, safe_spatial, coefficients)
        updated = torch.where(eligible[:, None], updated, reported_vec)
        return dict(coefficients=coefficients, fused_pose_vec=updated,
                    attention=torch.nan_to_num(attention), gate_logits=safe_logits, usable=eligible)


@torch.no_grad()
def continuous_targets(reported_vec, spatial_vec, gt_vec, valid, eps=1e-8):
    """Closest points to GT on the allowed translation segment and yaw arc."""
    finite = (valid.bool() & torch.isfinite(reported_vec).all(-1)
              & torch.isfinite(spatial_vec).all(-1) & torch.isfinite(gt_vec).all(-1))
    raw, spatial, gt = [torch.where(finite[:, None], value, torch.zeros_like(value))
                        for value in (reported_vec, spatial_vec, gt_vec)]
    delta_xy, error_xy = spatial[:, :2] - raw[:, :2], gt[:, :2] - raw[:, :2]
    norm2 = delta_xy.square().sum(-1)
    translation = ((delta_xy * error_xy).sum(-1) / norm2.clamp_min(eps)).clamp(0., 1.)
    delta_yaw = wrap_angle(spatial[:, 2] - raw[:, 2])
    error_yaw = wrap_angle(gt[:, 2] - raw[:, 2])
    observable_yaw = delta_yaw.abs() > eps
    safe_yaw = torch.where(observable_yaw, delta_yaw, torch.ones_like(delta_yaw))
    winding = raw.new_tensor([-2 * math.pi, 0., 2 * math.pi])
    proposals = ((error_yaw[:, None] + winding) / safe_yaw[:, None]).clamp(0., 1.)
    errors = wrap_angle(proposals * delta_yaw[:, None] - error_yaw[:, None]).abs()
    yaw = proposals.gather(1, errors.argmin(-1, keepdim=True)).squeeze(-1)
    mask = torch.stack((norm2 > eps, observable_yaw), -1) & finite[:, None]
    targets = torch.stack((translation, yaw), -1)
    return torch.where(mask, targets, torch.zeros_like(targets)), mask


def evidence_gate_losses(output, reported_vec, spatial_vec, gt_vec, gt_valid, usable,
                         translation_scale=1., yaw_scale=math.pi/180.,
                         coefficient_weight=1., identity_weight=.1,
                         clean_xy=.05, clean_yaw=math.pi/180.*.2):
    """Normalized final-pose loss, observable coefficient loss and clean penalty.

    Loss scale/threshold values are opt-in defaults, not tuned experimental claims.
    Invalid or missing supervision yields graph-connected zeros.
    """
    if translation_scale <= 0 or yaw_scale <= 0:
        raise ValueError('loss scales must be positive')
    valid = (gt_valid.bool() & usable.bool() & output['usable']
             & torch.isfinite(gt_vec).all(-1))
    raw, spatial, gt = [v.detach() for v in (reported_vec, spatial_vec, gt_vec)]
    target, identifiable = continuous_targets(raw, spatial, gt, valid)
    safe_gt = torch.where(valid[:, None], gt, raw)
    pred = output['fused_pose_vec']
    xy_error = (pred[:, :2] - safe_gt[:, :2]) / translation_scale
    yaw_error = wrap_angle(pred[:, 2] - safe_gt[:, 2]) / yaw_scale
    per_pair = F.smooth_l1_loss(xy_error, torch.zeros_like(xy_error), reduction='none').sum(-1)
    per_pair = per_pair + F.smooth_l1_loss(yaw_error, torch.zeros_like(yaw_error), reduction='none')
    pose_loss = (per_pair * valid).sum() / valid.sum().clamp_min(1)
    regression = (output['coefficients'] - target).square()
    coefficient_loss = (regression * identifiable).sum() / identifiable.sum().clamp_min(1)
    clean = (valid & ((raw[:, :2]-safe_gt[:, :2]).norm(dim=-1) <= clean_xy)
             & (wrap_angle(raw[:, 2]-safe_gt[:, 2]).abs() <= clean_yaw))
    identity = (output['coefficients'].square().sum(-1) * clean).sum() / clean.sum().clamp_min(1)
    return dict(evidence_pose_loss=pose_loss,
                evidence_coefficient_loss=coefficient_weight * coefficient_loss,
                evidence_identity_loss=identity_weight * identity)
