"""Opt-in STAMP alignment with match evidence and separate xy/yaw gates.

Geometry reuses G033's current-frame solve. The third metadata slot is always
inactive and exists only for compatibility with existing geometric diagnostics.
"""
import torch

from .alignment import (STAMPSparsePoseAlign, _entropy_evidence,
                        _prediction_dict, _select_prediction_rows,
                        _typed_empty_metadata, attach_ground_truth_metadata)
from .candidates import deduplicate_candidates
from .evidence_gate import MatchEvidenceGate, build_match_evidence, evidence_gate_losses
from .geometry import SE2SolveStatus, solve_weighted_se2
from .matching import build_sparse_correspondences
from .reliability import build_candidate_features
from .se2 import left_compose_planar_4x4, matrix_to_xyyaw, xyyaw_to_matrix


class STAMPMatchEvidenceAlign(STAMPSparsePoseAlign):
    """Receiver-side current geometry followed by learned dual residual scaling."""

    def __init__(self, selection_mode='learned', candidate_mode='current_only',
                 hypothesis_mask=None, evidence_temperature=1.,
                 evidence_initial_bias=-2., evidence_loss=None, **kwargs):
        if selection_mode != 'learned' or candidate_mode != 'current_only' or hypothesis_mask is not None:
            raise ValueError('evidence alignment requires learned/current_only and no hypothesis_mask')
        stale = [key for key in kwargs if key.startswith('reliability_')]
        if stale:
            raise ValueError(f'remove old Gate options before opting in: {stale}')
        super().__init__(selection_mode='raw', candidate_mode='current_only', **kwargs)
        self.selection_mode = 'learned'
        self.reliability = MatchEvidenceGate(evidence_temperature, evidence_initial_bias)
        self.evidence_loss = dict(evidence_loss or {})
        self.align_backend = 'stamp_match_evidence'

    @torch.no_grad()
    def _geometry(self, ego_poses, coop_feats, ego_dets):
        """Build detached geometry; preserve received-message insertion order."""
        device = ego_poses[0].device
        targets = [_select_prediction_rows(_prediction_dict(x), self.max_boxes, device) for x in ego_dets]
        raw_rows, sources, target_rows = [], [], []
        for sample, response in enumerate(coop_feats):
            inverse = torch.linalg.inv(ego_poses[sample])
            for agent_id, message in response.items():
                if not isinstance(message, dict) or 'pose' not in message:
                    raise ValueError('collaborator messages must contain pose')
                pose = message['pose']
                self._validate_pose(pose, f'response[{agent_id}].pose')
                if pose.device != device:
                    raise ValueError('all poses must share one device')
                raw_rows.append(inverse @ pose)
                sources.append(_select_prediction_rows(_prediction_dict(message), self.max_boxes, device))
                target_rows.append(targets[sample])
        raw = torch.stack(raw_rows)
        src_box, src_score, src_mask = [torch.stack(x) for x in zip(*sources)]
        tgt_box, tgt_score, tgt_mask = [torch.stack(x) for x in zip(*target_rows)]
        initial = xyyaw_to_matrix(matrix_to_xyyaw(raw)).float()
        match = build_sparse_correspondences(src_box, tgt_box, initial,
            src_scores=src_score, tgt_scores=tgt_score, src_mask=src_mask, tgt_mask=tgt_mask,
            max_distance=self.match_distance, max_yaw=self.match_yaw)
        solve = solve_weighted_se2(match.transformed_src_xy, tgt_box[..., :2],
            match.pair_weight, match.pair_mask, min_matches=self.min_boxes,
            max_translation=self.max_corr_distance, max_yaw=self.max_corr_yaw)
        entropy, entropy_valid = _entropy_evidence(match, self.max_match_entropy)
        valid = solve.valid & entropy_valid & (not self.disable_align)
        corrected = left_compose_planar_4x4(solve.delta_transform, raw)
        spatial = torch.where(valid[:, None, None], corrected, raw)
        bank = torch.stack((raw, spatial, raw), 1)
        bank_valid = torch.stack((torch.ones_like(valid), valid, torch.zeros_like(valid)), 1)
        quality = -solve.rmse_after / max(self.match_distance, 1e-6)
        quality = quality + .5 * (solve.effective_support / self.max_boxes).clamp(0., 1.)
        quality = torch.where(valid & torch.isfinite(quality), quality, torch.zeros_like(quality))
        bank_quality = torch.stack((torch.zeros_like(quality), quality, torch.zeros_like(quality)), 1)
        vectors = matrix_to_xyyaw(bank)
        dedup = deduplicate_candidates(vectors, bank_valid, bank_quality)
        def with_inactive(value):
            return torch.stack((value, torch.zeros_like(value)), -1)
        status = torch.stack((solve.status, torch.full_like(solve.status, int(SE2SolveStatus.INSUFFICIENT_SUPPORT))), -1)
        meta = dict(candidate_pose=bank, candidate_valid=bank_valid,
            candidate_canonical=dedup.canonical_mask, candidate_alias_to=dedup.alias_to,
            candidate_support_types=dedup.support_types, candidate_quality=bank_quality,
            effective_support=with_inactive(solve.effective_support),
            rmse_before=with_inactive(solve.rmse_before), rmse_after=with_inactive(solve.rmse_after),
            solver_status=status, mean_match_entropy=with_inactive(entropy),
            entropy_valid=with_inactive(entropy_valid), selected_index=torch.zeros_like(solve.status))
        global_features = build_candidate_features(vectors, bank_valid, dedup.canonical_mask,
            bank_quality, meta['effective_support'], meta['rmse_before'], meta['rmse_after'],
            meta['mean_match_entropy'], status, max_corr_distance=self.max_corr_distance,
            max_boxes=self.max_boxes)[:, 1].float()
        local, mask = build_match_evidence(src_box, tgt_box, src_score, tgt_score, initial,
            solve.delta_transform, match, distance_scale=max(self.match_distance, 1e-6))
        # Do not silently salvage a pair whose selected correspondence evidence
        # is nonfinite: the complete spatial correction is disabled for it.
        complete_evidence = (mask == match.pair_mask.any(-1)).all(-1)
        usable = valid & dedup.canonical_mask[:, 1] & complete_evidence
        return meta, global_features, local, mask, vectors, usable

    def forward(self, ego_poses, coop_feats, ego_dets, ego_memory,
                ego_pose_gts=None, coop_pose_gts=None, **kwargs):
        """GT and historical landmark arguments are deliberately not consumed."""
        batch = len(ego_poses)
        if any(len(x) != batch for x in (coop_feats, ego_dets, ego_memory)):
            raise ValueError('all inference input lists must have equal length')
        for i, pose in enumerate(ego_poses):
            self._validate_pose(pose, f'ego_poses[{i}]')
            if pose.device != ego_poses[0].device:
                raise ValueError('all poses must share one device')
        if any(not isinstance(response, dict) for response in coop_feats):
            raise ValueError('received responses must be dictionaries')
        counts = [len(x) for x in coop_feats]
        if not sum(counts):
            return dict(T_c2e=[None] * batch, alignment_meta=[_typed_empty_metadata(x) for x in ego_poses])
        meta, global_features, local, mask, vectors, usable = self._geometry(ego_poses, coop_feats, ego_dets)
        learned = self.reliability(global_features, local, mask, vectors[:, 0].float(),
                                   vectors[:, 1].float(), usable)
        raw = meta['candidate_pose'][:, 0]
        fused_planar = xyyaw_to_matrix(learned['fused_pose_vec'].to(raw.dtype))
        delta = fused_planar @ torch.linalg.inv(xyyaw_to_matrix(vectors[:, 0]))
        rebuilt = left_compose_planar_4x4(delta, raw)
        selected = torch.where(learned['usable'][:, None, None], rebuilt, raw)
        meta.update(evidence_coefficients=learned['coefficients'], evidence_usable=learned['usable'],
            learned_translation_confidence=learned['coefficients'][:, 0],
            learned_yaw_confidence=learned['coefficients'][:, 1],
            learned_fused_pose_vec=learned['fused_pose_vec'], match_attention=learned['attention'],
            match_evidence=local, match_evidence_mask=mask, evidence_global_features=global_features)
        transforms, metadata, offset = [], [], 0
        for i, count in enumerate(counts):
            if not count:
                transforms.append(None)
                metadata.append(_typed_empty_metadata(ego_poses[i]))
                continue
            section = slice(offset, offset + count)
            transforms.append(list(selected[section].unbind(0)))
            metadata.append(dict(agent_ids=tuple(coop_feats[i]), **{k: v[section] for k, v in meta.items()}))
            offset += count
        return dict(T_c2e=transforms, alignment_meta=metadata)

    def loss(self, transforms, alignment_meta, ego_pose_gts=None, coop_pose_gts=None, **kwargs):
        for values in (ego_pose_gts, coop_pose_gts):
            if values is not None and len(values) != len(alignment_meta):
                raise ValueError('GT lists must match alignment metadata')
        rows = []
        for i, meta in enumerate(alignment_meta):
            if not isinstance(meta, dict) or 'evidence_coefficients' not in meta:
                continue
            # Copy: keep inference metadata free from GT as well as the graph.
            supervised = dict(meta)
            if ego_pose_gts is not None and coop_pose_gts is not None:
                attach_ground_truth_metadata(supervised, ego_pose_gts[i], coop_pose_gts[i])
            if 'gt_pose_vec' in supervised:
                rows.append(supervised)
        if not rows:
            zero = sum(p.sum() * 0. for p in self.reliability.parameters())
            return {name: zero for name in ('evidence_pose_loss', 'evidence_coefficient_loss', 'evidence_identity_loss')}
        def cat(key):
            return torch.cat([row[key] for row in rows])
        vectors = matrix_to_xyyaw(cat('candidate_pose')).float()
        output = dict(coefficients=cat('evidence_coefficients'), usable=cat('evidence_usable'),
                      fused_pose_vec=cat('learned_fused_pose_vec'))
        return evidence_gate_losses(output, vectors[:, 0], vectors[:, 1], cat('gt_pose_vec').float(),
            cat('gt_valid'), cat('evidence_usable'), **self.evidence_loss)
