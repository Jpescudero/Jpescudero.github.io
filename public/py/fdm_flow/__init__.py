"""2D incompressible finite-difference solver on a staggered MAC grid.

Pure vectorized NumPy + SciPy (no Cython or Numba) so the same source code
runs natively, in Pyodide, and exports clean arrays/scalars to JSON for
https://jpescudero.github.io.
"""

from .cases import (
    BoundaryCondition,
    CaseSpec,
    make_backward_facing_step_case,
    make_cavity_case,
    make_channel_case,
    make_forward_facing_step_case,
)
from .grid import MACGrid
from .solver import FlowResult, SolverConfig, solve_flow
from .sweeps import (
    DEFAULT_STEP_HEIGHTS,
    StepSweepEntry,
    build_step_sweep_bundle,
    export_step_sweep_json,
    make_step_cases,
    recommended_step_dt,
    run_step_sweep,
)
from .turbulence import make_prandtl_mixing_length, make_smagorinsky_2d

__all__ = [
    "BoundaryCondition",
    "CaseSpec",
    "DEFAULT_STEP_HEIGHTS",
    "FlowResult",
    "MACGrid",
    "SolverConfig",
    "StepSweepEntry",
    "build_step_sweep_bundle",
    "export_step_sweep_json",
    "make_backward_facing_step_case",
    "make_cavity_case",
    "make_channel_case",
    "make_forward_facing_step_case",
    "make_prandtl_mixing_length",
    "make_smagorinsky_2d",
    "make_step_cases",
    "recommended_step_dt",
    "run_step_sweep",
    "solve_flow",
]
