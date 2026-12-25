"""Parametric case specifications for 2D MAC incompressible flow benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .grid import MACGrid

BoundaryKind = Literal["wall", "inlet", "outlet", "slip"]
TopBoundaryKind = Literal["wall", "slip"]
InletProfileKind = Literal["poiseuille", "half_poiseuille"]


@dataclass(frozen=True)
class BoundaryCondition:
    """Boundary specification for one outer side of the rectangular domain.

    Attributes:
        kind: ``"wall"`` (no-slip), ``"inlet"`` (Dirichlet velocity),
            ``"outlet"`` (zero normal gradient for velocity, p = 0 reference),
            or ``"slip"`` (free-slip / symmetry plane: zero normal velocity
            and zero tangential shear stress, du_t/dn = 0).
        u: Tangential/normal u-velocity on this side (scalar or array matching
            the boundary face count). Ignored for ``"outlet"`` and tangential
            ``"slip"`` sides.
        v: Tangential/normal v-velocity on this side (scalar or array matching
            the boundary face count). Ignored for ``"outlet"`` and tangential
            ``"slip"`` sides.
    """

    kind: BoundaryKind = "wall"
    u: float | np.ndarray = 0.0
    v: float | np.ndarray = 0.0


@dataclass(frozen=True)
class CaseSpec:
    """Complete dimensionless problem specification."""

    name: str
    grid: MACGrid
    reynolds: float
    west: BoundaryCondition
    east: BoundaryCondition
    south: BoundaryCondition
    north: BoundaryCondition
    reference_velocity: float = 1.0
    reference_length: float = 1.0
    metadata: dict[str, float | str] | None = None

    def __post_init__(self) -> None:
        if self.reynolds <= 0.0:
            raise ValueError("Reynolds number must be positive.")

    @property
    def has_outlet(self) -> bool:
        return any(
            bc.kind == "outlet" for bc in (self.west, self.east, self.south, self.north)
        )


def _parabolic_profile(y: np.ndarray, y0: float, y1: float, mean_u: float) -> np.ndarray:
    """Fully developed plane Poiseuille profile on [y0, y1] with prescribed mean."""
    h = y1 - y0
    if h <= 0.0:
        raise ValueError("Inlet channel height must be positive.")
    eta = (y - y0) / h
    prof = 6.0 * mean_u * eta * (1.0 - eta)
    return np.where((y >= y0) & (y <= y1), prof, 0.0)


def _half_parabolic_profile(y: np.ndarray, y0: float, y1: float, mean_u: float) -> np.ndarray:
    """Fully developed half-channel Poiseuille profile on [y0, y1].

    Satisfies no-slip ``u(y0) = 0`` and zero-shear ``du/dy(y1) = 0`` (matching
    a free-slip / symmetry top boundary at ``y = y1``) with mean velocity
    ``mean_u`` and peak velocity ``1.5 * mean_u`` at ``y = y1``.
    """
    h = y1 - y0
    if h <= 0.0:
        raise ValueError("Inlet channel height must be positive.")
    eta = (y - y0) / h
    prof = 1.5 * mean_u * eta * (2.0 - eta)
    return np.where((y >= y0) & (y <= y1), prof, 0.0)


def _resolve_step_bcs(
    top_bc: TopBoundaryKind,
    inlet_profile: InletProfileKind | None,
) -> tuple[TopBoundaryKind, InletProfileKind]:
    if top_bc not in ("wall", "slip"):
        raise ValueError(f"top_bc must be 'wall' or 'slip', got {top_bc!r}.")
    if inlet_profile is None:
        resolved_profile: InletProfileKind = "half_poiseuille" if top_bc == "slip" else "poiseuille"
    else:
        if inlet_profile not in ("poiseuille", "half_poiseuille"):
            raise ValueError(
                f"inlet_profile must be 'poiseuille' or 'half_poiseuille', got {inlet_profile!r}."
            )
        resolved_profile = inlet_profile
    return top_bc, resolved_profile


def _compute_inlet_profile(
    y: np.ndarray,
    y0: float,
    y1: float,
    mean_u: float,
    profile_kind: InletProfileKind,
) -> np.ndarray:
    if profile_kind == "half_poiseuille":
        return _half_parabolic_profile(y, y0, y1, mean_u)
    return _parabolic_profile(y, y0, y1, mean_u)


def make_cavity_case(
    reynolds: float,
    nx: int = 64,
    ny: int | None = None,
    lid_velocity: float = 1.0,
    lx: float = 1.0,
    ly: float = 1.0,
) -> CaseSpec:
    """Create the classic dimensionless 2D lid-driven cavity benchmark case.

    Convention (Ghia, Ghia & Shin, 1982):
    - Square cavity [0, 1] x [0, 1] by default.
    - Top lid (y = ly) moves rightward at u = lid_velocity (1.0).
    - West, east, and south walls are stationary no-slip walls.
    - Re = lid_velocity * lx / nu (nu = 1 / Re when lid_velocity = lx = 1).
    """
    ny_resolved = nx if ny is None else ny
    grid = MACGrid(nx=nx, ny=ny_resolved, lx=lx, ly=ly)
    return CaseSpec(
        name="lid_driven_cavity",
        grid=grid,
        reynolds=float(reynolds),
        west=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        east=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        south=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        north=BoundaryCondition(kind="wall", u=float(lid_velocity), v=0.0),
        reference_velocity=float(lid_velocity),
        reference_length=float(lx),
        metadata={
            "benchmark": "Ghia, Ghia & Shin (1982)",
            "re_definition": "U_lid * L / nu",
        },
    )


def make_backward_facing_step_case(
    reynolds: float,
    nx: int = 240,
    ny: int = 40,
    channel_height: float = 1.0,
    step_height: float = 0.5,
    inlet_length: float = 0.0,
    downstream_length: float = 30.0,
    mean_inlet_velocity: float = 1.0,
    top_bc: TopBoundaryKind = "wall",
    inlet_profile: InletProfileKind | None = None,
) -> CaseSpec:
    """Create the 2D laminar backward-facing step (BFS) benchmark case.

    Default geometry matches Gartling (1990) & Erturk (2008) ER = 2 setup:
    - Total downstream channel height ``H = channel_height = 1.0``
    - Step height ``h = step_height = 0.5`` (expansion ratio ``ER = H / (H - h) = 2.0``)
    - Hydraulic diameter of inlet channel ``D_h = 2 * (H - h) = 1.0 = H``
    - ``Re = U_mean * H / nu`` (equals ``Re_Dh = U_mean * D_h / nu`` when ``ER = 2``)
    - When ``top_bc="wall"`` (default), uses a no-slip ceiling and full parabolic
      Poiseuille inlet over ``y in [h, H]`` with ``U_mean = 1.0`` and ``U_max = 1.5``.
    - When ``top_bc="slip"``, applies a free-slip / symmetry ceiling (``v = 0``,
      ``du/dy = 0``) and defaults to a compatible ``"half_poiseuille"`` inlet
      profile (``u(h) = 0``, ``du/dy(H) = 0``).
    - If ``inlet_length > 0``, an explicit upstream channel and solid step block
      ``x < inlet_length, y < step_height`` are added via ``grid.solid_mask``.
    """
    if not (0.0 < step_height < channel_height):
        raise ValueError("step_height must satisfy 0 < step_height < channel_height.")
    if inlet_length < 0.0 or downstream_length <= 0.0:
        raise ValueError("inlet_length >= 0 and downstream_length > 0 are required.")
    top_kind, profile_kind = _resolve_step_bcs(top_bc, inlet_profile)

    lx = float(inlet_length + downstream_length)
    ly = float(channel_height)
    dy = ly / ny
    # Snap step height cleanly to cell faces so the step edge aligns with the MAC grid.
    j_step = int(round(step_height / dy))
    j_step = max(1, min(ny - 2, j_step))
    h_actual = j_step * dy

    dx = lx / nx
    i_step = int(round(inlet_length / dx)) if inlet_length > 0.0 else 0
    x_step = i_step * dx

    solid = np.zeros((ny, nx), dtype=bool)
    if i_step > 0:
        solid[:j_step, :i_step] = True

    grid = MACGrid(nx=nx, ny=ny, lx=lx, ly=ly, solid=solid if i_step > 0 else None)

    u_in = _compute_inlet_profile(grid.yu, h_actual, ly, mean_inlet_velocity, profile_kind)
    # Zero out faces sitting against the vertical lower step wall at x = 0.
    u_in[:j_step] = 0.0
    # Scale slightly so discrete inlet flux matches mean_inlet_velocity * (ly - h_actual).
    target_q = mean_inlet_velocity * (ly - h_actual)
    actual_q = float(np.sum(u_in[j_step:]) * grid.dy)
    if actual_q > 0.0:
        u_in[j_step:] *= target_q / actual_q

    er = ly / (ly - h_actual)
    benchmark_label = (
        "Gartling (1990) / Erturk (2008)"
        if top_kind == "wall" and profile_kind == "poiseuille"
        else f"Free-slip top BFS ({profile_kind} inlet)"
    )
    return CaseSpec(
        name="backward_facing_step",
        grid=grid,
        reynolds=float(reynolds),
        west=BoundaryCondition(kind="inlet", u=u_in, v=0.0),
        east=BoundaryCondition(kind="outlet"),
        south=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        north=BoundaryCondition(kind=top_kind, u=0.0, v=0.0),
        reference_velocity=float(mean_inlet_velocity),
        reference_length=ly,
        metadata={
            "benchmark": benchmark_label,
            "re_definition": "U_mean * H / nu (equals Re_Dh at ER=2)",
            "expansion_ratio": float(er),
            "step_height": float(h_actual),
            "step_height_requested": float(step_height),
            "channel_height": ly,
            "x_step": float(x_step),
            "j_step": float(j_step),
            "i_step": float(i_step),
            "mean_inlet_velocity": float(mean_inlet_velocity),
            "top_bc": top_kind,
            "inlet_profile": profile_kind,
        },
    )


def make_forward_facing_step_case(
    reynolds: float,
    nx: int = 240,
    ny: int = 40,
    channel_height: float = 1.0,
    step_height: float = 0.5,
    upstream_length: float = 6.0,
    downstream_length: float = 14.0,
    mean_inlet_velocity: float = 1.0,
    top_bc: TopBoundaryKind = "wall",
    inlet_profile: InletProfileKind | None = None,
) -> CaseSpec:
    """Create a 2D laminar forward-facing step (FFS) channel benchmark case.

    Geometry:
    - Full upstream channel height ``H = channel_height = 1.0`` on ``x in [0, upstream_length]``
    - Solid step occupies ``x >= x_step, y < h`` with ``h = step_height = 0.5``
      (contraction ratio ``CR = H / (H - h) = 2.0``)
    - When ``top_bc="wall"`` (default), uses a no-slip ceiling and full parabolic
      Poiseuille inlet over ``y in [0, H]`` with ``U_mean = 1.0``.
    - When ``top_bc="slip"``, applies a free-slip / symmetry ceiling (``v = 0``,
      ``du/dy = 0``) and defaults to a compatible ``"half_poiseuille"`` inlet
      profile (``u(0) = 0``, ``du/dy(H) = 0``).
    - Open outlet over ``y in [h, H]`` at ``x = upstream_length + downstream_length``
    - ``Re = U_mean * H / nu`` (note: bulk velocity over the step scales by ``CR``).
    """
    if not (0.0 < step_height < channel_height):
        raise ValueError("step_height must satisfy 0 < step_height < channel_height.")
    if upstream_length <= 0.0 or downstream_length <= 0.0:
        raise ValueError("upstream_length and downstream_length must be positive.")
    top_kind, profile_kind = _resolve_step_bcs(top_bc, inlet_profile)

    lx = float(upstream_length + downstream_length)
    ly = float(channel_height)
    dx = lx / nx
    dy = ly / ny

    j_step = max(1, min(ny - 2, int(round(step_height / dy))))
    i_step = max(2, min(nx - 2, int(round(upstream_length / dx))))
    h_actual = j_step * dy
    x_step = i_step * dx

    solid = np.zeros((ny, nx), dtype=bool)
    solid[:j_step, i_step:] = True
    grid = MACGrid(nx=nx, ny=ny, lx=lx, ly=ly, solid=solid)

    u_in = _compute_inlet_profile(grid.yu, 0.0, ly, mean_inlet_velocity, profile_kind)
    target_q = mean_inlet_velocity * ly
    actual_q = float(np.sum(u_in) * grid.dy)
    if actual_q > 0.0:
        u_in *= target_q / actual_q

    cr = ly / (ly - h_actual)
    benchmark_label = (
        "2D laminar Poiseuille FFS (Marino & Luchini 2009 / Mei & Plotkin 1986 topology)"
        if top_kind == "wall" and profile_kind == "poiseuille"
        else f"Free-slip top FFS ({profile_kind} inlet)"
    )
    return CaseSpec(
        name="forward_facing_step",
        grid=grid,
        reynolds=float(reynolds),
        west=BoundaryCondition(kind="inlet", u=u_in, v=0.0),
        east=BoundaryCondition(kind="outlet"),
        south=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        north=BoundaryCondition(kind=top_kind, u=0.0, v=0.0),
        reference_velocity=float(mean_inlet_velocity * cr * 1.5),
        reference_length=ly,
        metadata={
            "benchmark": benchmark_label,
            "re_definition": "U_mean_inlet * H / nu",
            "contraction_ratio": float(cr),
            "step_height": float(h_actual),
            "step_height_requested": float(step_height),
            "channel_height": ly,
            "x_step": float(x_step),
            "j_step": float(j_step),
            "i_step": float(i_step),
            "mean_inlet_velocity": float(mean_inlet_velocity),
            "top_bc": top_kind,
            "inlet_profile": profile_kind,
        },
    )


def make_channel_case(
    reynolds: float,
    nx: int = 120,
    ny: int = 48,
    channel_length: float = 20.0,
    channel_height: float = 1.0,
    mean_inlet_velocity: float = 1.0,
) -> CaseSpec:
    """Create a 2D plane channel case (Poiseuille or turbulent mixing-length test).

    Convention (Dean 1978 / Kim, Moin & Moser 1987):
    - Full channel height ``H = channel_height = 1.0`` (half-height ``delta = 0.5``)
    - ``Re_m = U_mean * H / nu``
    - Laminar analytical skin friction: ``Cf = 12 / Re_m``
    - Turbulent empirical correlation (Dean 1978): ``Cf = 0.073 * Re_m^(-0.25)``
    """
    grid = MACGrid(nx=nx, ny=ny, lx=float(channel_length), ly=float(channel_height))
    u_in = _parabolic_profile(grid.yu, 0.0, float(channel_height), mean_inlet_velocity)
    target_q = mean_inlet_velocity * channel_height
    actual_q = float(np.sum(u_in) * grid.dy)
    if actual_q > 0.0:
        u_in *= target_q / actual_q

    return CaseSpec(
        name="plane_channel",
        grid=grid,
        reynolds=float(reynolds),
        west=BoundaryCondition(kind="inlet", u=u_in, v=0.0),
        east=BoundaryCondition(kind="outlet"),
        south=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        north=BoundaryCondition(kind="wall", u=0.0, v=0.0),
        reference_velocity=float(mean_inlet_velocity),
        reference_length=float(channel_height),
        metadata={
            "benchmark": "Dean (1978) / Kim, Moin & Moser (1987)",
            "re_definition": "U_mean * H / nu",
            "channel_height": float(channel_height),
            "channel_length": float(channel_length),
            "mean_inlet_velocity": float(mean_inlet_velocity),
        },
    )
