"""STAMP 2.0 sparse pose-alignment geometry."""

from .geometry import SE2SolveResult, SE2SolveStatus, solve_weighted_se2
from .se2 import (
    apply_se2,
    left_compose_planar_4x4,
    matrix_to_xyyaw,
    wrap_angle,
    xyyaw_to_matrix,
)


def __getattr__(name):
    if name == "STAMPSparsePoseAlign":
        from .alignment import STAMPSparsePoseAlign

        return STAMPSparsePoseAlign
    if name == "STAMPReliabilityModule":
        from .reliability import STAMPReliabilityModule

        return STAMPReliabilityModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "SE2SolveResult",
    "SE2SolveStatus",
    "STAMPSparsePoseAlign",
    "STAMPReliabilityModule",
    "apply_se2",
    "left_compose_planar_4x4",
    "matrix_to_xyyaw",
    "solve_weighted_se2",
    "wrap_angle",
    "xyyaw_to_matrix",
]
