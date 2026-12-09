import torch
from torch import nn

from sparsecross.modules import BaseModule
from sparsecross.agents.utils.transform import filter_range_mask


class SpatialAlignment(BaseModule):
    def __init__(self,
                 in_channels,
                 pc_range,
                 voxel_size,
                 stride,
                 fusion_center='union',
                 max_neighbor_dist=None,
                 topk=8,
                 **kwargs):
        super().__init__(**kwargs)
        self.pc_range = nn.Parameter(torch.tensor(pc_range), requires_grad=False)
        self.pix_per_meter = 1 / (voxel_size[0] * stride)
        self.voxel_size = voxel_size[0]
        self.fusion_center = fusion_center
        self.max_neighbor_dist = max_neighbor_dist
        self.topk = topk
        self.mlp_rotation = nn.Sequential(
            nn.Linear(in_channels + 9, 128),
            nn.LeakyReLU(),
            nn.Linear(128, in_channels),
            nn.LeakyReLU(),
        )
        self.pos_emb = nn.Sequential(
            nn.Linear(2, 64),
            nn.LeakyReLU(),
        )
        self.mlp_fusion = nn.Sequential(
            nn.Linear(in_channels + 64, in_channels),
            nn.LeakyReLU(),
            nn.BatchNorm1d(in_channels),
            # nn.Linear(in_channels, in_channels),
            # nn.LeakyReLU(),
            # nn.BatchNorm1d(in_channels),
        )

    def forward(self, transforms, ego_feats, coop_feats, ego_dets, gts, **kwargs):
        fused_feat = []
        for tf, ego_feat, coop_feat, ego_det, gt in zip(
                transforms, ego_feats, coop_feats, ego_dets, gts):
            coor = [ego_feat['ref_pts']]
            feat = [ego_feat['outs_dec'][:, -1]]
            if len(coop_feat) == 0 or tf is None:
                fused_feat.append({
                        'ref_pts': coor[0][:, :2],
                        'outs_dec': feat[0].unsqueeze(1)
                })
                continue

            # fuse coop to ego
            for i, cpfeat in enumerate(coop_feat.values()):
                if tf[i] is None:
                    continue
                coop_pts, coop_feat = self.transform_coop_to_ego(cpfeat, tf[i])
                coor.append(coop_pts)
                feat.append(coop_feat)

            coor, out = self.nearst_nbr_fusion(coor, feat)
            fused_feat.append({
                'ref_pts': coor,
                'outs_dec': out
            })
        return self.format_output(fused_feat)

    def format_output(self, output):
        return {self.scatter_keys[0]: output}

    def transform_coop_to_ego(self, cpfeat, T_c2e):
        coop_pts = cpfeat['ref_pts']
        coop_feat = cpfeat['outs_dec'][:, -1]

        coop_pts = (T_c2e @ torch.cat(
            [coop_pts, torch.ones_like(coop_pts[:, :1])
             ], dim=1).T)[:3].T
        coop_pts_ = coop_pts.clone()
        coop_pts_[:, -1] = 0
        mask = filter_range_mask(coop_pts_, self.pc_range)
        coop_pts = coop_pts[mask]
        coop_feat = coop_feat[mask]
        transforms = T_c2e[:3, :3].reshape(1, -1).repeat(len(coop_feat), 1)
        coop_feat = torch.cat((coop_feat, transforms), dim=1)
        coop_feat = self.mlp_rotation(coop_feat)
        return coop_pts, coop_feat

    @torch.no_grad()
    def get_fusion_center_and_nbrs(self, coor_cat, center_cat=None):
        center_cat = coor_cat if center_cat is None else center_cat
        coor_ind = center_cat[:, :2] * self.pix_per_meter
        uniq_coor, inverse_map = torch.unique(coor_ind.floor(), dim=0, return_inverse=True)
        uniq_coor = uniq_coor / self.pix_per_meter

        dist = torch.norm(uniq_coor[:, :2].unsqueeze(1) - coor_cat[:, :2].unsqueeze(0), dim=2)
        topk_dist, topk = torch.topk(dist, k=min(self.topk, len(coor_cat)), largest=False)
        coor_diff = uniq_coor.unsqueeze(1) - coor_cat[topk.view(-1), :2].view(topk.shape + (2, ))
        return uniq_coor, coor_diff, topk, topk_dist

    def nearst_nbr_fusion(self, coor, feat):
        # coor_cat = cat_coor_with_idx(coor)
        coor_cat = torch.cat(coor, dim=0)
        feat_cat = torch.cat(feat, dim=0)
        center_cat = coor[0] if self.fusion_center == 'ego' else coor_cat
        uniq_coor, coor_diff, topk, topk_dist = self.get_fusion_center_and_nbrs(coor_cat, center_cat)

        feat = feat_cat[topk.view(-1)]
        feat = torch.cat((feat, self.pos_emb(coor_diff.view(feat.shape[0], -1))), dim=-1)
        feat = self.mlp_fusion(feat).view(topk.shape + (feat_cat.shape[-1],))
        if self.max_neighbor_dist is None:
            feat = feat.max(dim=1)[0] + feat.mean(dim=1)
        else:
            valid = topk_dist <= self.max_neighbor_dist
            valid[:, 0] = True
            valid_f = valid.unsqueeze(-1)
            neg_inf = torch.finfo(feat.dtype).min
            feat_max = feat.masked_fill(~valid_f, neg_inf).max(dim=1)[0]
            feat_mean = (feat * valid_f).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1)
            feat = feat_max + feat_mean

        return uniq_coor, feat.unsqueeze(1)
