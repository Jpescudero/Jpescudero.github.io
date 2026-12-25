"""Algebraic zero-equation eddy-viscosity closures (pure NumPy/SciPy).

Provides optional ``eddy_viscosity`` callbacks for :class:`fdm_flow.SolverConfig`
so laminar runs (``eddy_viscosity=None``) and eddy-viscosity runs share the
exact same MAC projection solver and can be compared head to head.

References:
    - J. Smagorinsky (1963), Mon. Weather Rev., 91(3), 99-164.
    - E. R. Van Driest (1956), J. Aeronaut. Sci., 23(11), 1007-1011.
    - L. Prandtl (1925), Z. Angew. Math. Mech., 5, 136-139.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from .grid import MACGrid
from .solver import EddyViscosityFn

DEFAULT_WALL_SIDES = ("west", "east", "south", "north")


def compute_strain_rate_magnitude(
    grid: MACGrid, u: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Compute cell-centered strain-rate magnitude |S| = sqrt(2 S_ij S_ij)."""
    inv_dx, inv_dy = 1.0 / grid.dx, 1.0 / grid.dy

    # Normal components directly at cell centers (ny, nx)
    s_xx = (u[:, 1:] - u[:, :-1]) * inv_dx
    s_yy = (v[1:, :] - v[:-1, :]) * inv_dy

    # Shear component S_xy = 0.5 * (du/dy + dv/dx) at grid corners (ny+1, nx+1),
    # then averaged to cell centers (ny, nx).
    up = np.pad(u, ((1, 1), (0, 0)), mode="edge")
    vp = np.pad(v, ((0, 0), (1, 1)), mode="edge")
    dudy_n = (up[1:, :] - up[:-1, :]) * inv_dy
    dvdx_n = (vp[:, 1:] - vp[:, :-1]) * inv_dx
    s_xy_n = 0.5 * (dudy_n + dvdx_n)
    s_xy_c = 0.25 * (
        s_xy_n[:-1, :-1] + s_xy_n[:-1, 1:] + s_xy_n[1:, :-1] + s_xy_n[1:, 1:]
    )

    s_mag = np.sqrt(2.0 * s_xx * s_xx + 2.0 * s_yy * s_yy + 4.0 * s_xy_c * s_xy_c)
    if np.any(grid.solid_mask):
        s_mag = np.where(grid.fluid_mask, s_mag, 0.0)
    return s_mag


def wall_distance_field(
    grid: MACGrid,
    wall_sides: tuple[str, ...] = DEFAULT_WALL_SIDES,
) -> np.ndarray:
    """Compute physical distance from each fluid cell center to the nearest no-slip wall.

    Pass ``wall_sides=("south", "north")`` for open channels/steps so inlet and
    outlet boundaries are not treated as solid walls.
    """
    d = np.full((grid.ny, grid.nx), np.inf, dtype=np.float64)
    if "south" in wall_sides:
        d = np.minimum(d, grid.yc[:, np.newaxis])
    if "north" in wall_sides:
        d = np.minimum(d, (grid.ly - grid.yc)[:, np.newaxis])
    if "west" in wall_sides:
        d = np.minimum(d, grid.xc[np.newaxis, :])
    if "east" in wall_sides:
        d = np.minimum(d, (grid.lx - grid.xc)[np.newaxis, :])

    if np.any(grid.solid_mask):
        # Euclidean distance to solid cell centers, shifted by half a cell face width.
        d_solid = distance_transform_edt(grid.fluid_mask, sampling=(grid.dy, grid.dx))
        d_solid = np.maximum(d_solid - 0.5 * min(grid.dx, grid.dy), 0.0)
        d = np.minimum(d, d_solid)

    return np.where(grid.fluid_mask, d, 0.0)


def make_smagorinsky_2d(
    cs: float = 0.12,
    wall_sides: tuple[str, ...] = DEFAULT_WALL_SIDES,
    use_wall_damping: bool = True,
    a_plus: float = 26.0,
) -> EddyViscosityFn:
    """Create a 2D Smagorinsky eddy-viscosity callback: nu_t = (Cs * Delta * f_d)^2 * |S|.

    When ``use_wall_damping=True``, applies a local Van Driest factor
    ``f_d = 1 - exp(-d^+ / A^+)`` with ``d^+ = d * sqrt(|S| / nu)`` so eddy
    viscosity vanishes smoothly at no-slip walls.
    """
    if cs <= 0.0:
        raise ValueError("Smagorinsky constant cs must be positive.")

    cache: dict[tuple[int, int, float, float], tuple[np.ndarray, float]] = {}

    def eddy_viscosity(
        grid: MACGrid, u: np.ndarray, v: np.ndarray, nu_laminar: float
    ) -> np.ndarray:
        key = (grid.nx, grid.ny, grid.lx, grid.ly)
        if key not in cache:
            delta = float(np.sqrt(grid.dx * grid.dy))
            cache[key] = (wall_distance_field(grid, wall_sides=wall_sides), delta)
        d_wall, delta = cache[key]

        s_mag = compute_strain_rate_magnitude(grid, u, v)
        if use_wall_damping:
            d_plus = d_wall * np.sqrt(s_mag / max(nu_laminar, 1e-14))
            damp = 1.0 - np.exp(-d_plus / a_plus)
        else:
            damp = 1.0

        l_s = cs * delta * damp
        nu_t = (l_s * l_s) * s_mag
        return np.where(grid.fluid_mask, nu_t, 0.0)

    return eddy_viscosity


def make_prandtl_mixing_length(
    kappa: float = 0.41,
    max_length: float | None = None,
    wall_sides: tuple[str, ...] = ("south", "north"),
    a_plus: float = 26.0,
    use_wall_damping: bool = True,
    damping_mode: str = "wall_utau",
) -> EddyViscosityFn:
    """Create a Prandtl mixing-length eddy-viscosity callback: nu_t = l_m^2 * |S|.

    ``l_m = min(kappa * d * f_d, max_length)``, where ``max_length`` defaults to
    ``0.09 * (0.5 * ly)`` (standard channel half-height cap).

    ``damping_mode``:
    - ``"wall_utau"`` (default, physically faithful): estimates friction velocity
      ``u_tau = sqrt(nu * |du/dn|_wall)`` from the fluid row adjacent to the
      south/north walls (with fallback to local strain on vertical walls).
    - ``"local_strain"``: uses local ``sqrt(nu * |S|)`` (tends to over-damp
      the buffer/log layer where ``|S|`` drops below the wall shear rate).
    """
    if kappa <= 0.0:
        raise ValueError("von Karman constant kappa must be positive.")
    if damping_mode not in ("wall_utau", "local_strain"):
        raise ValueError("damping_mode must be 'wall_utau' or 'local_strain'.")

    cache: dict[tuple[int, int, float, float], tuple[np.ndarray, float]] = {}

    def eddy_viscosity(
        grid: MACGrid, u: np.ndarray, v: np.ndarray, nu_laminar: float
    ) -> np.ndarray:
        key = (grid.nx, grid.ny, grid.lx, grid.ly)
        if key not in cache:
            l_cap = float(0.09 * 0.5 * grid.ly) if max_length is None else float(max_length)
            cache[key] = (wall_distance_field(grid, wall_sides=wall_sides), l_cap)
        d_wall, l_cap = cache[key]

        s_mag = compute_strain_rate_magnitude(grid, u, v)
        if use_wall_damping:
            if damping_mode == "wall_utau":
                uc = 0.5 * (u[:, :-1] + u[:, 1:])
                dudn_s = np.maximum(np.abs(uc[0, :]) / (0.5 * grid.dy), 1e-12)
                dudn_n = np.maximum(np.abs(uc[-1, :]) / (0.5 * grid.dy), 1e-12)
                utau_s = np.sqrt(nu_laminar * dudn_s)
                utau_n = np.sqrt(nu_laminar * dudn_n)
                utau = np.where(
                    grid.yc[:, np.newaxis] <= 0.5 * grid.ly,
                    utau_s[np.newaxis, :],
                    utau_n[np.newaxis, :],
                )
                d_plus = d_wall * utau / max(nu_laminar, 1e-14)
            else:
                d_plus = d_wall * np.sqrt(s_mag / max(nu_laminar, 1e-14))
            damp = 1.0 - np.exp(-d_plus / a_plus)
        else:
            damp = 1.0

        l_mix = np.minimum(kappa * d_wall * damp, l_cap)
        nu_t = (l_mix * l_mix) * s_mag
        return np.where(grid.fluid_mask, nu_t, 0.0)

    return eddy_viscosity
