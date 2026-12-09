"""Small batched SE(2) tensor primitives used by STAMP 2.0."""

import torch
from torch import Tensor


def wrap_angle(angle: Tensor) -> Tensor:
    """Wrap angles to the principal interval without leaving PyTorch."""

    return torch.atan2(torch.sin(angle), torch.cos(angle))


def xyyaw_to_matrix(pose: Tensor) -> Tensor:
    """Convert ``[..., (x, y, yaw)]`` poses to homogeneous SE(2) matrices."""

    x, y, yaw = pose.unbind(dim=-1)
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    zeros = torch.zeros_like(yaw)
    ones = torch.ones_like(yaw)
    return torch.stack(
        (
            torch.stack((cos_yaw, -sin_yaw, x), dim=-1),
            torch.stack((sin_yaw, cos_yaw, y), dim=-1),
            torch.stack((zeros, zeros, ones), dim=-1),
        ),
        dim=-2,
    )


def matrix_to_xyyaw(transform: Tensor) -> Tensor:
    """Read x, y, and yaw from batched 3x3 or 4x4 transforms."""

    if transform.shape[-2:] not in ((3, 3), (4, 4)):
        raise ValueError("transform must end in 3x3 or 4x4 dimensions")
    return torch.stack(
        (
            transform[..., 0, -1],
            transform[..., 1, -1],
            torch.atan2(transform[..., 1, 0], transform[..., 0, 0]),
        ),
        dim=-1,
    )


def apply_se2(transform: Tensor, points: Tensor) -> Tensor:
    """Apply a batched homogeneous SE(2) transform to 2-D points."""

    if transform.shape[-2:] not in ((3, 3), (4, 4)):
        raise ValueError("transform must end in 3x3 or 4x4 dimensions")
    if points.shape[-1] != 2:
        raise ValueError("points must end in an xy dimension of length two")
    rotation = transform[..., :2, :2]
    translation = transform[..., :2, -1]
    return torch.matmul(points, rotation.transpose(-1, -2)) + translation.unsqueeze(-2)


def left_compose_planar_4x4(delta: Tensor, reported: Tensor) -> Tensor:
    """Left-compose a planar correction while preserving reported z/roll/pitch."""

    if delta.shape[-2:] not in ((3, 3), (4, 4)):
        raise ValueError("delta must end in 3x3 or 4x4 dimensions")
    if reported.shape[-2:] != (4, 4):
        raise ValueError("reported must end in 4x4 dimensions")

    delta = delta.to(device=reported.device, dtype=reported.dtype)
    batch_shape = torch.broadcast_shapes(delta.shape[:-2], reported.shape[:-2])
    delta = delta.expand(batch_shape + delta.shape[-2:])
    reported = reported.expand(batch_shape + (4, 4))
    planar = torch.eye(
        4, dtype=reported.dtype, device=reported.device).expand(batch_shape + (4, 4)).clone()
    planar[..., :2, :2] = delta[..., :2, :2]
    planar[..., :2, 3] = delta[..., :2, -1]
    return planar @ reported
