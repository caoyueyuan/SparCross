from typing import Mapping, Any

import torch
import torch.nn as nn
from torch_scatter import scatter_max

from sparsecross.modules import BaseModule, plugin
from sparsecross.modules.utils.misc import MLN
from sparsecross.modules.utils.common import cat_coor_with_idx
import sparsecross.modules.utils.positional_encoding as PE
from sparsecross.modules.plugin.obj_flow import ObjFlow


class PairwisePropagationReliability(nn.Module):
    """Build a lightweight current/history attention-logit bias.

    The five input channels are normalized raw center distance, propagated
    center distance, age difference, historical speed, and current-query
    confidence.  The final projection is zero initialized so enabling this
    module initially leaves the semantic attention logits unchanged.
    """

    def __init__(self,
                 hidden_dim=16,
                 distance_scale=10.0,
                 time_scale=1.0,
                 velocity_scale=10.0,
                 logit_scale=1.0,
                 query_chunk_size=128):
        super().__init__()
        if min(distance_scale, time_scale, velocity_scale) <= 0:
            raise ValueError("reliability normalization scales must be positive")
        if hidden_dim <= 0 or query_chunk_size <= 0:
            raise ValueError("hidden_dim and query_chunk_size must be positive")
        self.register_buffer("feature_scales", torch.tensor([
            distance_scale,
            distance_scale,
            time_scale,
            velocity_scale,
            1.0,
        ]))
        self.logit_scale = float(logit_scale)
        self.query_chunk_size = int(query_chunk_size)
        self.mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self,
                query_position,
                query_age,
                query_confidence,
                history_position,
                history_age,
                history_velocity,
                history_valid=None):
        """Return pair-wise reliability logits with shape ``[B,N,H]``."""
        batch_size, num_queries, _ = query_position.shape
        if query_age.shape != (batch_size, num_queries, 1):
            raise ValueError("query_age must have shape [B,N,1]")
        if query_confidence.shape != (batch_size, num_queries, 1):
            raise ValueError("query_confidence must have shape [B,N,1]")
        if history_position.ndim != 3 or history_position.shape[-1] != 2:
            raise ValueError("history_position must have shape [B,H,2]")
        history_count = history_position.shape[1]
        if history_age.shape != (batch_size, history_count, 1):
            raise ValueError("history_age must have shape [B,H,1]")
        if history_velocity.shape != (batch_size, history_count, 2):
            raise ValueError("history_velocity must have shape [B,H,2]")
        if history_valid is not None and history_valid.shape != (
                batch_size, history_count):
            raise ValueError("history_valid must have shape [B,H]")

        history_position = history_position[:, None]
        history_age = history_age[:, None]
        history_velocity = history_velocity[:, None]
        history_speed = torch.linalg.vector_norm(
            history_velocity, dim=-1, keepdim=True)
        outputs = []
        scales = self.feature_scales.to(
            device=query_position.device, dtype=query_position.dtype)
        for start in range(0, num_queries, self.query_chunk_size):
            stop = min(start + self.query_chunk_size, num_queries)
            position = query_position[:, start:stop, None]
            age = query_age[:, start:stop, None]
            confidence = query_confidence[:, start:stop, None]
            delta_age = (history_age - age).clamp_min(0.0)
            propagated_position = (
                history_position + history_velocity * delta_age)
            raw_distance = torch.linalg.vector_norm(
                position - history_position, dim=-1, keepdim=True)
            propagated_distance = torch.linalg.vector_norm(
                position - propagated_position, dim=-1, keepdim=True)
            features = torch.cat([
                raw_distance,
                propagated_distance,
                delta_age,
                history_speed.expand(-1, stop - start, -1, -1),
                confidence.expand(-1, -1, history_count, -1),
            ], dim=-1)
            features = torch.nan_to_num(features / scales).clamp_(0.0, 10.0)
            outputs.append(self.mlp(features).squeeze(-1))

        logits = torch.cat(outputs, dim=1) * self.logit_scale
        if history_valid is not None:
            logits = logits * history_valid[:, None].to(logits.dtype)
        return logits


class LocalTemporalFusion(BaseModule):
    """Modified from TemporalFusion to standardize input and output keys"""
    def __init__(self,
                 in_channels,
                 transformer,
                 lidar_range,
                 pos_dim=3,
                 num_pose_feat=128,
                 topk_ref_pts=1024,
                 topk_feat=512,
                 num_propagated=256,
                 memory_len=1024,
                 ref_pts_stride=2,
                 transformer_itrs=1,
                 global_ref_time=0,
                 norm_fusion=False,
                 obj_flow_layer=None,
                 temporal_reliability=None,
                 train_reliability_only=False,
                 **kwargs):
        super().__init__(**kwargs)
        self.transformer = plugin.build_plugin_module(transformer)
        if obj_flow_layer is not None:
            self.obj_flow_layer = plugin.build_plugin_module(obj_flow_layer)
        else:
            self.obj_flow_layer = None
        self.embed_dims = self.transformer.embed_dims
        self.num_pose_feat = num_pose_feat
        self.pos_dim = pos_dim
        self.in_channels = in_channels
        self.topk_ref_pts = topk_ref_pts
        self.topk_feat = topk_feat
        self.ref_pts_stride = ref_pts_stride
        self.num_propagated = num_propagated
        self.memory_len = memory_len
        self.transformer_itrs = transformer_itrs
        self.global_ref_time = global_ref_time
        self.norm_fusion = norm_fusion
        self.temporal_reliability_cfg = temporal_reliability
        self.train_reliability_only = train_reliability_only

        self.lidar_range = nn.Parameter(torch.tensor(lidar_range), requires_grad=False)

        self._init_layers()
        self.init_weights()
        if self.train_reliability_only:
            if self.temporal_reliability is None:
                raise ValueError(
                    "train_reliability_only requires temporal_reliability")
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(
                    name.startswith('temporal_reliability.'))

    def _init_layers(self):
        self.query_embedding = nn.Sequential(
            nn.Linear(self.num_pose_feat * self.pos_dim, self.embed_dims),
            nn.ReLU(),
            nn.LayerNorm(self.embed_dims),
            nn.Linear(self.embed_dims, self.embed_dims),
        )

        self.time_embedding = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.LayerNorm(self.embed_dims)
        )

        # encoding ego pose
        pose_nerf_dim = (3 + 3 * 4) * 12
        self.ego_pose_pe = MLN(pose_nerf_dim, f_dim=self.embed_dims)
        self.ego_pose_memory = MLN(pose_nerf_dim, f_dim=self.embed_dims)

        if self.temporal_reliability_cfg is not None:
            cfg = dict(self.temporal_reliability_cfg)
            self.temporal_reliability = PairwisePropagationReliability(**cfg)
            self.temporal_num_heads = self.transformer.decoder.layers[
                0].attentions[0].num_heads
        else:
            self.temporal_reliability = None

    def init_weights(self):
        self.transformer.init_weights()

    def forward(self, local_roi, bev_feat, mem_dict, **kwargs):
        ref_feat, ref_ctr, ref_score = self.gather_topk(
            local_roi, bev_feat, self.ref_pts_stride, self.topk_ref_pts,
            return_scores=True)

        ref_pos = ((ref_ctr - self.lidar_range[:self.pos_dim]) /
                  (self.lidar_range[3:self.pos_dim + 3] - self.lidar_range[:self.pos_dim]))

        ref_time = None
        reference_points = ref_pos.clone()
        query_pos = self.query_embedding(self.embed_pos(reference_points))
        tgt = torch.zeros_like(query_pos)

        tgt, query_pos, reference_points, temp_memory, temp_pos, ext_feat, \
            reliability_bias, history_padding_mask = \
            self.temporal_alignment(query_pos, tgt, reference_points,
                                    ref_feat, mem_dict, ref_time,
                                    ref_ctr=ref_ctr, ref_score=ref_score,
                                    return_reliability=True)
        global_feat = []

        attention_mask = self._merge_attention_mask(
            kwargs.get('attn_mask'), reliability_bias)
        query_mask = self._merge_padding_mask(
            kwargs.get('query_mask'), history_padding_mask,
            reliability_bias)

        for _ in range(self.transformer_itrs):
            tgt = self.transformer(tgt, query_pos,
                                   attn_mask=attention_mask,
                                   temp_memory=temp_memory,
                                   temp_pos=temp_pos,
                                   query_mask=query_mask)[-1]
            global_feat.append(tgt)
        global_feat = torch.stack(global_feat, dim=0)
        local_feat = torch.cat([ref_feat, ext_feat], dim=1)
        local_feat = local_feat[None].repeat(self.transformer_itrs, 1, 1, 1)
        if self.norm_fusion:
            outs_dec = self.local_global_fusion(torch.cat([local_feat, global_feat], dim=-1))
        else:
            # simple addition will lead to large values in long sequences
            outs_dec = local_feat + global_feat

        ref = reference_points * (self.lidar_range[3:] - self.lidar_range[:3]) + self.lidar_range[:3]
        if self.obj_flow_layer is not None:
            C, F = self.obj_flow_layer(ref, outs_dec[-1])
        else:
            C = cat_coor_with_idx(ref)
            F = outs_dec[-1].flatten(0, 1)
        outs = []
        for i in range(len(bev_feat)):
            mask = C[:, 0] == i
            outs.append({
                    'outs_dec': F[mask].unsqueeze(1),
                    'ref_pts': C[mask, 1:],
                })
        return {self.scatter_keys[0]: outs}

    def gather_topk(self, rois, bev_feats, stride, topk,
                    return_scores=False):
        topk_feat, topk_ctr, topk_score = [], [], []
        for roi, bev_feat in zip(rois, bev_feats):
            ctr = bev_feat[f'p{stride}']['ctr']
            feat = bev_feat[f'p{stride}']['feat']
            if 'scr' in roi:
                scores = roi['scr']
            else:
                scores = roi[f'p{stride}']['scr']
            sort_inds = scores.argsort(descending=True)
            if scores.shape[0] < topk:
                n_repeat = topk // len(scores) + 1
                sort_inds = torch.cat([sort_inds] * n_repeat, dim=0)

            topk_inds = sort_inds[:topk]
            topk_ctr.append(ctr[topk_inds])
            topk_feat.append(feat[topk_inds])
            topk_score.append(scores[topk_inds])
        topk_ctr = torch.stack(topk_ctr, dim=0)
        topk_feat = torch.stack(topk_feat, dim=0)
        topk_score = torch.stack(topk_score, dim=0)
        # pad 2d coordinates to 3d if needed
        if topk_ctr.shape[-1] < self.pos_dim:
            pad_dim = self.pos_dim - topk_ctr.shape[-1]
            topk_ctr = torch.cat([topk_ctr, torch.zeros_like(topk_ctr[..., :pad_dim])], dim=-1)
        if return_scores:
            return topk_feat, topk_ctr, topk_score
        return topk_feat, topk_ctr

    def embed_pos(self, pos, dim=None):
        dim = self.num_pose_feat if dim is None else dim
        return getattr(PE, f'pos2posemb{pos.shape[-1]}d')(pos, dim)

    def temporal_alignment(self, query_pos, tgt, ref_pts, ref_feat, mem_dict,
                           ref_time=None, ref_ctr=None, ref_score=None,
                           return_reliability=False):
        B = ref_pts.shape[0]
        mem_dict = self.stack_dict_list(mem_dict)
        x = mem_dict['prev_exists'].view(-1)
        # metric coords --> normalized coords
        temp_ref_pts = ((mem_dict['ref_pts'] - self.lidar_range[:self.pos_dim]) /
                        (self.lidar_range[3:3+self.pos_dim] - self.lidar_range[:self.pos_dim]))
        temp_memory = mem_dict['embeddings']

        reliability_bias = None
        history_padding_mask = None
        if self.temporal_reliability is not None:
            if ref_ctr is None or ref_score is None:
                raise ValueError(
                    "ref_ctr and ref_score are required for temporal reliability")
            history_position = mem_dict['ref_pts'][..., :2].clone()
            history_age = mem_dict['timestamp'].clone().float()
            history_velocity = torch.matmul(
                mem_dict['pose'][..., :2, :2].float(),
                mem_dict['velo'].float().unsqueeze(-1),
            ).squeeze(-1)
            has_previous = x.to(torch.bool)
            history_valid = (
                has_previous[:, None, None]
                & ((history_age[..., 0] > 0)
                   | temp_memory.abs().any(dim=-1))
                & torch.isfinite(history_position).all(dim=-1)
                & torch.isfinite(history_age[..., 0])
                & torch.isfinite(history_velocity).all(dim=-1)
                & torch.isfinite(temp_memory).all(dim=-1)
            )

        if not x.all():
            # pad the recent memory ref pts with pseudo points
            ext_inds = torch.randperm(self.topk_ref_pts)[:self.num_propagated]
            ext_ref_pts = ref_pts[:, ext_inds]
            ext_ref_ctr = ref_ctr[:, ext_inds]
            ext_feat = ref_feat[:, ext_inds]
            # pseudo_ref_pts = pseudo_ref_pts + torch.rand_like(pseudo_ref_pts)
            x = x.view(*((-1,) + (1,) * (ext_ref_pts.ndim - 1)))
            temp_ref_pts[:, 0] = temp_ref_pts[:, 0] * x + ext_ref_pts * (1 - x)
            ext_feat = temp_memory[:, 0] * x + ext_feat * (1 - x)
            if self.temporal_reliability is not None:
                replace = (~has_previous)[:, None, None]
                history_position[:, 0] = torch.where(
                    replace, ext_ref_ctr[..., :2], history_position[:, 0])
                history_age[:, 0] = torch.where(
                    replace, torch.zeros_like(history_age[:, 0]),
                    history_age[:, 0])
                history_velocity[:, 0] = torch.where(
                    replace, torch.zeros_like(history_velocity[:, 0]),
                    history_velocity[:, 0])
        else:
            ext_feat = temp_memory[:, 0]

        temp_pos = self.query_embedding(self.embed_pos(temp_ref_pts))
        rec_pose = torch.eye(
            4, device=query_pos.device).reshape(1, 1, 4, 4).repeat(
            B, query_pos.size(1), 1, 1)

        # Get ego motion-aware tgt and query_pos for the current frame
        rec_motion = torch.cat(
            [torch.zeros_like(tgt[..., :3]),
             rec_pose[..., :3, :].flatten(-2)], dim=-1)
        rec_motion = PE.nerf_positional_encoding(rec_motion)
        tgt = self.ego_pose_memory(tgt, rec_motion)
        query_pos = self.ego_pose_pe(query_pos, rec_motion)

        # get ego motion-aware reference points embeddings and memory for past frames
        memory_ego_motion = torch.cat(
            [mem_dict['velo'], mem_dict['timestamp'],
             mem_dict['pose'][..., :3, :].flatten(-2)], dim=-1).float()
        memory_ego_motion = PE.nerf_positional_encoding(memory_ego_motion)
        temp_pos = self.ego_pose_pe(temp_pos, memory_ego_motion)
        temp_memory = self.ego_pose_memory(temp_memory, memory_ego_motion)

        # get time-aware pos embeddings
        if ref_time is None:
            ref_time = torch.zeros_like(ref_pts[..., :1]) + self.global_ref_time
        query_pos += self.time_embedding(self.embed_pos(ref_time, self.embed_dims))
        temp_pos += self.time_embedding(
            self.embed_pos(mem_dict['timestamp'], self.embed_dims).float())

        if self.temporal_reliability is not None:
            batch_size, memory_length, propagated_count, _ = \
                history_position.shape
            query_position = torch.cat([
                ref_ctr[..., :2], history_position[:, 0]], dim=1).float()
            query_age = torch.cat([
                torch.zeros_like(ref_ctr[..., :1]), history_age[:, 0]],
                dim=1).float()
            query_confidence = torch.cat([
                ref_score[..., None].float(),
                torch.zeros_like(history_age[:, 0]),
            ], dim=1)
            flat_history_valid = history_valid.flatten(1, 2)
            reliability_history = self.temporal_reliability(
                query_position=query_position,
                query_age=query_age,
                query_confidence=query_confidence,
                history_position=history_position.flatten(1, 2),
                history_age=history_age.flatten(1, 2),
                history_velocity=history_velocity.flatten(1, 2),
                history_valid=flat_history_valid,
            )
            current_count = ref_ctr.shape[1]
            reliability_bias = torch.cat([
                reliability_history.new_zeros(
                    batch_size, query_position.shape[1], current_count),
                reliability_history,
            ], dim=-1)
            reliability_bias = reliability_bias[:, None].expand(
                -1, self.temporal_num_heads, -1, -1).reshape(
                    batch_size * self.temporal_num_heads,
                    query_position.shape[1],
                    current_count + memory_length * propagated_count)

            history_key_valid = history_valid.clone()
            history_key_valid[:, 0] |= (~has_previous)[:, None]
            full_key_valid = torch.cat([
                torch.ones(batch_size, current_count,
                           device=history_valid.device, dtype=torch.bool),
                history_key_valid.flatten(1, 2),
            ], dim=1)
            history_padding_mask = ~full_key_valid

        tgt = torch.cat([tgt, temp_memory[:, 0]], dim=1)
        query_pos = torch.cat([query_pos, temp_pos[:, 0]], dim=1)
        ref_pts = torch.cat([ref_pts, temp_ref_pts[:, 0]], dim=1)
        # rec_pose = torch.eye(
        #     4, device=query_pos.device).reshape(1, 1, 4, 4).repeat(
        #     B, query_pos.shape[1] + temp_pos[:, 0].shape[1], 1, 1)
        temp_memory = temp_memory[:, 1:].flatten(1, 2)
        temp_pos = temp_pos[:, 1:].flatten(1, 2)

        aligned = (tgt, query_pos, ref_pts, temp_memory, temp_pos, ext_feat)
        if return_reliability:
            return aligned + (reliability_bias, history_padding_mask)
        return aligned

    @staticmethod
    def _merge_attention_mask(attention_mask, reliability_bias):
        if reliability_bias is None:
            return attention_mask
        if attention_mask is None:
            return reliability_bias
        if attention_mask.dtype == torch.bool:
            additive_mask = reliability_bias.new_zeros(attention_mask.shape)
            additive_mask.masked_fill_(attention_mask, float('-inf'))
        else:
            additive_mask = attention_mask.to(reliability_bias)
        if additive_mask.ndim == 2:
            additive_mask = additive_mask.unsqueeze(0)
        if additive_mask.shape[0] == 1:
            additive_mask = additive_mask.expand(
                reliability_bias.shape[0], -1, -1)
        if additive_mask.shape != reliability_bias.shape:
            raise ValueError("attention mask is incompatible with reliability bias")
        return additive_mask + reliability_bias

    @staticmethod
    def _merge_padding_mask(padding_mask, history_padding_mask,
                            reliability_bias=None):
        if history_padding_mask is None:
            return padding_mask
        if padding_mask is None:
            merged_mask = history_padding_mask
        else:
            if padding_mask.shape != history_padding_mask.shape:
                raise ValueError("padding mask is incompatible with temporal keys")
            if padding_mask.dtype == torch.bool:
                merged_mask = padding_mask | history_padding_mask
            else:
                merged_mask = padding_mask.clone()
                merged_mask.masked_fill_(history_padding_mask, float('-inf'))
                return merged_mask
        if reliability_bias is None:
            return merged_mask
        additive_mask = reliability_bias.new_zeros(merged_mask.shape)
        return additive_mask.masked_fill_(merged_mask, float('-inf'))


class LocalNaiveFusion(BaseModule):
    """This is a naive replacement of LocalTemporalFusion by only selecting the topk points for later spatial fusion"""
    def __init__(self,
                 in_channels,
                 # feature_stride,
                 lidar_range,
                 pos_dim=3,
                 topk_ref_pts=1024,
                 ref_pts_stride=2,
                 transformer_itrs=1,
                 global_ref_time=0,
                 **kwargs):
        super().__init__(**kwargs)
        self.pos_dim = pos_dim
        self.in_channels = in_channels
        # self.feature_stride = feature_stride
        self.topk_ref_pts = topk_ref_pts
        self.ref_pts_stride = ref_pts_stride
        self.transformer_itrs = transformer_itrs
        self.global_ref_time = global_ref_time

        self.lidar_range = nn.Parameter(torch.tensor(lidar_range), requires_grad=False)

    def forward(self, local_roi, bev_feat, mem_dict, **kwargs):
        ref_feat, ref_ctr = self.gather_topk(local_roi, bev_feat, self.ref_pts_stride, self.topk_ref_pts)

        # ref_pos = ((ref_ctr - self.lidar_range[:self.pos_dim]) /
        #           (self.lidar_range[3:self.pos_dim + 3] - self.lidar_range[:self.pos_dim]))
        ref_pos = ref_ctr
        outs_dec = ref_feat[None].repeat(self.transformer_itrs, 1, 1, 1)

        outs = [
            {
                'outs_dec': outs_dec[:, i].permute(1, 0, 2),
                'ref_pts': ref_pos[i],
            } for i in range(len(bev_feat))
        ]

        return {self.scatter_keys[0]: outs}

    def gather_topk(self, rois, bev_feats, stride, topk):
        topk_feat, topk_ctr = [], []
        for roi, bev_feat in zip(rois, bev_feats):
            ctr = bev_feat[f'p{stride}']['ctr']
            feat = bev_feat[f'p{stride}']['feat']
            if 'scr' in roi:
                scores = roi['scr']
            else:
                scores = roi[f'p{stride}']['scr']
            sort_inds = scores.argsort(descending=True)
            if scores.shape[0] < topk:
                n_repeat = topk // len(scores) + 1
                sort_inds = torch.cat([sort_inds] * n_repeat, dim=0)

            topk_inds = sort_inds[:topk]
            topk_ctr.append(ctr[topk_inds])
            topk_feat.append(feat[topk_inds])
        topk_ctr = torch.stack(topk_ctr, dim=0)
        topk_feat = torch.stack(topk_feat, dim=0)
        # pad 2d coordinates to 3d if needed
        if topk_ctr.shape[-1] < self.pos_dim:
            pad_dim = self.pos_dim - topk_ctr.shape[-1]
            topk_ctr = torch.cat([topk_ctr, torch.zeros_like(topk_ctr[..., :pad_dim])], dim=-1)
        return topk_feat, topk_ctr
