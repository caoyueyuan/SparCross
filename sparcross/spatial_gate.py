"""Spatial gate used to interpolate reported and corrected poses at inference."""

TEMPERATURE = 1 / 3


def apply_g033(alignment):
    import torch
    from sparcross.modules.fusion.stamp_v2.reliability import conservative_interpolate
    alignment.hypothesis_mask = (True, True, False)
    alignment.candidate_mode = "full"
    alignment.selection_mode = "learned"
    alignment.disable_align = False
    reliability = alignment.reliability
    reliability.weighting_mode = "learned"
    reliability.gate_enabled = True
    encode = reliability._encode_candidates
    forward = reliability.forward

    def encode_without_ht(features):
        encoded = encode(features).clone()
        encoded[:, 2, :] = 0
        return encoded

    def spatial_gate_forward(*args, **kwargs):
        output = dict(forward(*args, **kwargs))
        vec = kwargs["candidate_vec"]
        usable = (kwargs["candidate_valid"][:, 1] & kwargs["candidate_canonical"][:, 1]).to(vec.dtype)
        confidence = torch.sigmoid(output["gate_logit"] / TEMPERATURE) * usable
        output["confidence"] = confidence
        output["fused_pose_vec"] = conservative_interpolate(vec[:, 0, :], vec[:, 1, :], confidence)
        return output

    reliability._encode_candidates = encode_without_ht
    reliability.forward = spatial_gate_forward
