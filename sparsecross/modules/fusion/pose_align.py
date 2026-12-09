from sparsecross.modules import BaseModule


class ReportedPose(BaseModule):
    """Align queries using the communicated pose during detector pretraining."""

    disable_align = True
    align_backend = "reported"

    def forward(self, ego_poses, coop_feats, ego_dets, **kwargs):
        results = []
        for ego_pose, coop_dict, ego_det in zip(
                ego_poses, coop_feats, ego_dets):
            if len(coop_dict) == 0:
                results.append(None)
                continue

            T_g2e = ego_pose.inverse()
            res = []
            for cpm in coop_dict.values():
                T_c2e = T_g2e @ cpm['pose']
                res.append(T_c2e)
            results.append(res)
        return {self.scatter_keys[0]: results}
