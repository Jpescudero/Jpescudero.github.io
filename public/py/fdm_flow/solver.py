"""Vectorized 2D MAC projection solver (pure NumPy + SciPy, Pyodide-ready)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import SuperLU, splu

from .cases import BoundaryCondition, CaseSpec
from .grid import MACGrid

AdvectionScheme = Literal["central", "upwind1", "quick", "hybrid"]
EddyViscosityFn = Callable[[MACGrid, np.ndarray, np.ndarray, float], np.ndarray]


@dataclass(frozen=True)
class SolverConfig:
    """Numerical parameters for the fractional-step MAC projection solver."""

    advection: AdvectionScheme = "central"
    cfl: float = 0.35
    dt: float | None = None
    theta: float = 0.5  # 0.5 = Crank-Nicolson diffusion, 1.0 = Backward Euler
    max_steps: int = 20000
    tol: float = 1e-6
    check_every: int = 50
    min_steps: int = 200
    use_coarse_init: bool = False
    eddy_viscosity: EddyViscosityFn | None = None


@dataclass
class FlowResult:
    """Converged (or final) flow fields and diagnostics ready for JSON export."""

    case: CaseSpec
    u: np.ndarray  # staggered (ny, nx + 1)
    v: np.ndarray  # staggered (ny + 1, nx)
    p: np.ndarray  # cell-centered (ny, nx)
    nu_eff: np.ndarray  # cell-centered (ny, nx)
    converged: bool
    steps: int
    time_reached: float
    dt: float
    residual_l2: float
    residual_linf: float
    max_div: float
    pe_cell_max: float
    cfl_max: float
    wall_time_s: float
    history: dict[str, list[float]] = field(default_factory=dict)

    @property
    def time_per_step_ms(self) -> float:
        return (1000.0 * self.wall_time_s / self.steps) if self.steps > 0 else 0.0

    def cell_centered_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Interpolate staggered (u, v) to cell centers (ny, nx)."""
        uc = 0.5 * (self.u[:, :-1] + self.u[:, 1:])
        vc = 0.5 * (self.v[:-1, :] + self.v[1:, :])
        solid = self.case.grid.solid_mask
        if np.any(solid):
            uc = np.where(solid, 0.0, uc)
            vc = np.where(solid, 0.0, vc)
        return uc, vc

    def to_dict(self, include_fields: bool = True) -> dict[str, object]:
        """Serialize diagnostics (and optionally cell-centered fields) to JSON-ready dict."""
        g = self.case.grid
        payload: dict[str, object] = {
            "case": self.case.name,
            "reynolds": self.case.reynolds,
            "nx": g.nx,
            "ny": g.ny,
            "lx": g.lx,
            "ly": g.ly,
            "converged": self.converged,
            "steps": self.steps,
            "time_reached": self.time_reached,
            "dt": self.dt,
            "diagnostics": {
                "residual_l2": self.residual_l2,
                "residual_linf": self.residual_linf,
                "max_div": self.max_div,
                "pe_cell_max": self.pe_cell_max,
                "cfl_max": self.cfl_max,
                "wall_time_s": self.wall_time_s,
                "time_per_step_ms": self.time_per_step_ms,
            },
        }
        if self.case.metadata is not None:
            payload["metadata"] = dict(self.case.metadata)
        if include_fields:
            uc, vc = self.cell_centered_velocity()
            payload["x"] = g.xc.tolist()
            payload["y"] = g.yc.tolist()
            payload["u"] = uc.tolist()
            payload["v"] = vc.tolist()
            payload["p"] = self.p.tolist()
            payload["solid"] = g.solid_mask.astype(int).tolist()
        return payload


def _bc_array(value: float | np.ndarray, size: int, name: str) -> np.ndarray:
    arr = np.broadcast_to(np.asarray(value, dtype=np.float64), (size,)).copy()
    if arr.shape != (size,):
        raise ValueError(f"Boundary '{name}' expected length {size}, got {arr.shape}.")
    return arr


def _extract_bc_vectors(case: CaseSpec) -> dict[str, np.ndarray]:
    ny, nx = case.grid.ny, case.grid.nx
    return {
        "u_west": (
            np.zeros(ny, dtype=np.float64)
            if case.west.kind == "slip"
            else _bc_array(case.west.u, ny, "west.u")
        ),
        "u_east": (
            np.zeros(ny, dtype=np.float64)
            if case.east.kind == "slip"
            else _bc_array(case.east.u, ny, "east.u")
        ),
        "u_south": _bc_array(case.south.u, nx + 1, "south.u"),
        "u_north": _bc_array(case.north.u, nx + 1, "north.u"),
        "v_south": (
            np.zeros(nx, dtype=np.float64)
            if case.south.kind == "slip"
            else _bc_array(case.south.v, nx, "south.v")
        ),
        "v_north": (
            np.zeros(nx, dtype=np.float64)
            if case.north.kind == "slip"
            else _bc_array(case.north.v, nx, "north.v")
        ),
        "v_west": _bc_array(case.west.v, ny + 1, "west.v"),
        "v_east": _bc_array(case.east.v, ny + 1, "east.v"),
    }


def _apply_normal_bcs(
    u: np.ndarray,
    v: np.ndarray,
    case: CaseSpec,
    bcs: dict[str, np.ndarray],
    update_outlets: bool = True,
) -> None:
    """Enforce prescribed normal velocities on outer faces and zero inside solids."""
    g = case.grid
    if case.west.kind == "outlet":
        if update_outlets:
            u[:, 0] = np.where(g.fluid_mask[:, 0], u[:, 1], 0.0)
    else:
        u[:, 0] = np.where(g.fluid_mask[:, 0], bcs["u_west"], 0.0)

    if case.east.kind == "outlet":
        if update_outlets:
            u[:, -1] = np.where(g.fluid_mask[:, -1], u[:, -2], 0.0)
    else:
        u[:, -1] = np.where(g.fluid_mask[:, -1], bcs["u_east"], 0.0)

    if case.south.kind == "outlet":
        if update_outlets:
            v[0, :] = np.where(g.fluid_mask[0, :], v[1, :], 0.0)
    else:
        v[0, :] = np.where(g.fluid_mask[0, :], bcs["v_south"], 0.0)

    if case.north.kind == "outlet":
        if update_outlets:
            v[-1, :] = np.where(g.fluid_mask[-1, :], v[-2, :], 0.0)
    else:
        v[-1, :] = np.where(g.fluid_mask[-1, :], bcs["v_north"], 0.0)

    if np.any(g.solid_mask):
        u[:, 1:-1] = np.where(g.u_active[:, 1:-1], u[:, 1:-1], 0.0)
        v[1:-1, :] = np.where(g.v_active[1:-1, :], v[1:-1, :], 0.0)


def _pad_u(
    u: np.ndarray, case: CaseSpec, bcs: dict[str, np.ndarray]
) -> np.ndarray:
    """Return u padded by 1 ghost cell on south/north (shape: (ny+2, nx+1))."""
    up = np.empty((u.shape[0] + 2, u.shape[1]), dtype=np.float64)
    up[1:-1, :] = u

    if case.south.kind in ("outlet", "slip"):
        up[0, :] = u[0, :]
    else:
        up[0, :] = 2.0 * bcs["u_south"] - u[0, :]

    if case.north.kind in ("outlet", "slip"):
        up[-1, :] = u[-1, :]
    else:
        up[-1, :] = 2.0 * bcs["u_north"] - u[-1, :]
    return up


def _pad_v(
    v: np.ndarray, case: CaseSpec, bcs: dict[str, np.ndarray]
) -> np.ndarray:
    """Return v padded by 1 ghost cell on west/east (shape: (ny+1, nx+2))."""
    vp = np.empty((v.shape[0], v.shape[1] + 2), dtype=np.float64)
    vp[:, 1:-1] = v

    if case.west.kind in ("outlet", "slip"):
        vp[:, 0] = v[:, 0]
    else:
        vp[:, 0] = 2.0 * bcs["v_west"] - v[:, 0]

    if case.east.kind in ("outlet", "slip"):
        vp[:, -1] = v[:, -1]
    else:
        vp[:, -1] = 2.0 * bcs["v_east"] - v[:, -1]
    return vp


def _build_velocity_laplacian(
    active: np.ndarray,
    dx: float,
    dy: float,
    axis_bcs: tuple[BoundaryCondition, BoundaryCondition, BoundaryCondition, BoundaryCondition],
    bc_vecs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[sparse.csc_matrix, np.ndarray, np.ndarray]:
    """Assemble sparse Laplacian L and constant BC RHS for active u or v faces.

    axis_bcs order: (west, east, south, north) outer boundary conditions.
    bc_vecs order:  (west_face, east_face, south_wall, north_wall) values.
    For ``u``, west/east are normal faces (already on active array boundary)
    and south/north are tangential walls (half-cell ghost reflection).
    For ``v``, south/north are normal faces and west/east are tangential walls.
    """
    ny_f, nx_f = active.shape
    jj, ii = np.nonzero(active)
    n = jj.size

    idx_map = np.full((ny_f, nx_f), -1, dtype=np.int32)
    idx_map[jj, ii] = np.arange(n, dtype=np.int32)

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    west_bc, east_bc, south_bc, north_bc = axis_bcs
    west_val, east_val, south_val, north_val = bc_vecs

    is_u = ny_f == south_val.size or (west_val.size == ny_f and south_val.size == nx_f)
    # Identify which axis is normal vs tangential from outer boundary positions:
    # u_active never has i=0 or i=nx_f-1 active; v_active never has j=0 or j=ny_f-1 active.
    u_stagger = not np.any(active[:, 0]) and not np.any(active[:, -1])

    diag = np.zeros(n, dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []

    def add_neighbor(
        dj: int,
        di: int,
        coeff: float,
        bc_outer: BoundaryCondition,
        bc_arr: np.ndarray,
        is_tangential: bool,
        coord_idx: np.ndarray,
    ) -> None:
        nj = jj + dj
        ni = ii + di
        in_bounds = (nj >= 0) & (nj < ny_f) & (ni >= 0) & (ni < nx_f)
        k_self = np.arange(n, dtype=np.int32)

        # Case 1: in-bounds active neighbor
        in_active = np.zeros(n, dtype=bool)
        in_active[in_bounds] = active[nj[in_bounds], ni[in_bounds]]
        if np.any(in_active):
            nb_idx = idx_map[nj[in_active], ni[in_active]]
            rows.append(k_self[in_active])
            cols.append(nb_idx)
            vals.append(np.full(nb_idx.size, coeff, dtype=np.float64))
            diag[in_active] -= coeff

        # Case 2: out-of-bounds (tangential outer boundary, half-cell away)
        out = ~in_bounds
        if np.any(out):
            if bc_outer.kind in ("outlet", "slip"):
                # Zero-gradient ghost = self -> cancels with -coeff in stencil
                pass
            else:
                # Ghost = 2 * u_wall - u_self
                diag[out] -= 2.0 * coeff
                rhs[out] += 2.0 * coeff * bc_arr[coord_idx[out]]

        # Case 3: in-bounds inactive neighbor
        in_inactive = in_bounds & ~in_active
        if np.any(in_inactive):
            if is_tangential:
                # Internal solid wall sits half a cell away -> ghost = -u_self
                diag[in_inactive] -= 2.0 * coeff
            else:
                # Normal boundary face (outer wall/inlet/outlet or solid normal face)
                diag[in_inactive] -= coeff
                nj_i = nj[in_inactive]
                ni_i = ni[in_inactive]
                is_outer = (
                    (ni_i == 0)
                    if di == -1
                    else (ni_i == nx_f - 1)
                    if di == 1
                    else (nj_i == 0)
                    if dj == -1
                    else (nj_i == ny_f - 1)
                )
                if np.any(is_outer):
                    k_out = k_self[in_inactive][is_outer]
                    if bc_outer.kind == "outlet":
                        # Zero normal gradient at outlet: neighbor = self -> +coeff cancels -coeff
                        diag[k_out] += coeff
                    elif bc_outer.kind != "slip":
                        rhs[k_out] += coeff * bc_arr[coord_idx[k_out]]

    _ = is_u  # readability clarity
    if u_stagger:
        add_neighbor(0, -1, inv_dx2, west_bc, west_val, is_tangential=False, coord_idx=jj)
        add_neighbor(0, +1, inv_dx2, east_bc, east_val, is_tangential=False, coord_idx=jj)
        add_neighbor(-1, 0, inv_dy2, south_bc, south_val, is_tangential=True, coord_idx=ii)
        add_neighbor(+1, 0, inv_dy2, north_bc, north_val, is_tangential=True, coord_idx=ii)
    else:
        add_neighbor(0, -1, inv_dx2, west_bc, west_val, is_tangential=True, coord_idx=jj)
        add_neighbor(0, +1, inv_dx2, east_bc, east_val, is_tangential=True, coord_idx=jj)
        add_neighbor(-1, 0, inv_dy2, south_bc, south_val, is_tangential=False, coord_idx=ii)
        add_neighbor(+1, 0, inv_dy2, north_bc, north_val, is_tangential=False, coord_idx=ii)

    k_all = np.arange(n, dtype=np.int32)
    rows.append(k_all)
    cols.append(k_all)
    vals.append(diag)

    mat = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsc()
    return mat, rhs, idx_map


def _build_pressure_poisson(
    case: CaseSpec,
) -> tuple[SuperLU, np.ndarray, np.ndarray, int | None]:
    """Assemble and LU-factorize the symmetric MAC pressure-correction Laplacian."""
    g = case.grid
    fluid = g.fluid_mask
    jj, ii = np.nonzero(fluid)
    n = jj.size
    idx_map = np.full((g.ny, g.nx), -1, dtype=np.int32)
    idx_map[jj, ii] = np.arange(n, dtype=np.int32)

    inv_dx2 = 1.0 / (g.dx * g.dx)
    inv_dy2 = 1.0 / (g.dy * g.dy)

    diag = np.zeros(n, dtype=np.float64)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    k_self = np.arange(n, dtype=np.int32)

    def add_face(dj: int, di: int, coeff: float, outer_bc: BoundaryCondition) -> None:
        nj = jj + dj
        ni = ii + di
        in_bounds = (nj >= 0) & (nj < g.ny) & (ni >= 0) & (ni < g.nx)
        in_fluid = np.zeros(n, dtype=bool)
        in_fluid[in_bounds] = fluid[nj[in_bounds], ni[in_bounds]]
        if np.any(in_fluid):
            nb_idx = idx_map[nj[in_fluid], ni[in_fluid]]
            rows.append(k_self[in_fluid])
            cols.append(nb_idx)
            vals.append(np.full(nb_idx.size, coeff, dtype=np.float64))
            diag[in_fluid] -= coeff

        out = ~in_bounds
        if np.any(out) and outer_bc.kind == "outlet":
            # Dirichlet p = 0 on outer outlet face (distance dx/2 -> ghost = -p_self)
            diag[out] -= 2.0 * coeff
        # Solid wall / slip / inlet faces satisfy homogeneous Neumann dp/dn = 0 -> no entry.

    add_face(0, -1, inv_dx2, case.west)
    add_face(0, +1, inv_dx2, case.east)
    add_face(-1, 0, inv_dy2, case.south)
    add_face(+1, 0, inv_dy2, case.north)

    rows.append(k_self)
    cols.append(k_self)
    vals.append(diag)

    mat = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tolil()

    pinned_idx: int | None = None
    if not case.has_outlet:
        pinned_idx = 0
        mat.rows[pinned_idx] = [pinned_idx]
        mat.data[pinned_idx] = [1.0]

    lu = splu(mat.tocsc(), permc_spec="MMD_AT_PLUS_A")
    return lu, jj, ii, pinned_idx


def _compute_advection(
    u: np.ndarray,
    v: np.ndarray,
    case: CaseSpec,
    bcs: dict[str, np.ndarray],
    nu_eff: np.ndarray,
    scheme: AdvectionScheme,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute conservative convective terms (d(uu)/dx + d(vu)/dy, d(uv)/dx + d(vv)/dy)."""
    g = case.grid
    dx, dy = g.dx, g.dy
    inv_dx, inv_dy = 1.0 / dx, 1.0 / dy

    up = _pad_u(u, case, bcs)  # (ny+2, nx+1)
    vp = _pad_v(v, case, bcs)  # (ny+1, nx+2)

    adv_u = np.zeros_like(u)
    adv_v = np.zeros_like(v)

    # ---------- u-momentum at interior faces (j=0..ny-1, i=1..nx-1) ----------
    # Cell-center x-fluxes: F_x[j, i_cell] at x = (i_cell + 0.5) * dx
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])  # (ny, nx)
    if scheme == "central":
        fx_u = u_c * u_c
    elif scheme == "upwind1":
        fx_u = u_c * np.where(u_c >= 0.0, u[:, :-1], u[:, 1:])
    elif scheme == "hybrid":
        pe_x = np.abs(u_c) * dx / np.maximum(nu_eff, 1e-14)
        fx_cent = u_c * u_c
        fx_upw = u_c * np.where(u_c >= 0.0, u[:, :-1], u[:, 1:])
        fx_u = np.where(pe_x <= 2.0, fx_cent, fx_upw)
    else:  # quick (fallback to central where 3-point upstream leaves domain)
        fx_u = u_c * u_c
        if g.nx >= 3:
            uc_m = u_c[:, 1:-1]  # i_cell = 1..nx-2
            phi_pos = 0.75 * u[:, 1:-2] + 0.375 * u[:, 2:-1] - 0.125 * u[:, :-3]
            phi_neg = 0.75 * u[:, 2:-1] + 0.375 * u[:, 1:-2] - 0.125 * u[:, 3:]
            fx_u[:, 1:-1] = uc_m * np.where(uc_m >= 0.0, phi_pos, phi_neg)

    # Horizontal edge y-fluxes for u: G_u at (j_edge=0..ny, i=1..nx-1)
    v_e = 0.5 * (v[:, :-1] + v[:, 1:])  # (ny+1, nx-1)
    u_s = up[:-1, 1:-1]  # (ny+1, nx-1)
    u_n = up[1:, 1:-1]
    if scheme == "central":
        fy_u = v_e * 0.5 * (u_s + u_n)
    elif scheme == "upwind1":
        fy_u = v_e * np.where(v_e >= 0.0, u_s, u_n)
    elif scheme == "hybrid":
        nu_e = np.empty_like(v_e)
        nu_e[1:-1, :] = 0.25 * (
            nu_eff[:-1, :-1] + nu_eff[:-1, 1:] + nu_eff[1:, :-1] + nu_eff[1:, 1:]
        )
        nu_e[0, :] = 0.5 * (nu_eff[0, :-1] + nu_eff[0, 1:])
        nu_e[-1, :] = 0.5 * (nu_eff[-1, :-1] + nu_eff[-1, 1:])
        pe_y = np.abs(v_e) * dy / np.maximum(nu_e, 1e-14)
        fy_cent = v_e * 0.5 * (u_s + u_n)
        fy_upw = v_e * np.where(v_e >= 0.0, u_s, u_n)
        fy_u = np.where(pe_y <= 2.0, fy_cent, fy_upw)
    else:  # quick
        fy_u = v_e * 0.5 * (u_s + u_n)
        if g.ny >= 3:
            ve_m = v_e[1:-1, :]  # j_edge = 1..ny-1
            phi_pos = 0.75 * up[1:-2, 1:-1] + 0.375 * up[2:-1, 1:-1] - 0.125 * up[:-3, 1:-1]
            phi_neg = 0.75 * up[2:-1, 1:-1] + 0.375 * up[1:-2, 1:-1] - 0.125 * up[3:, 1:-1]
            fy_u[1:-1, :] = ve_m * np.where(ve_m >= 0.0, phi_pos, phi_neg)

    adv_u[:, 1:-1] = (fx_u[:, 1:] - fx_u[:, :-1]) * inv_dx + (fy_u[1:, :] - fy_u[:-1, :]) * inv_dy

    # ---------- v-momentum at interior faces (j=1..ny-1, i=0..nx-1) ----------
    v_c = 0.5 * (v[:-1, :] + v[1:, :])  # (ny, nx)
    if scheme == "central":
        fy_v = v_c * v_c
    elif scheme == "upwind1":
        fy_v = v_c * np.where(v_c >= 0.0, v[:-1, :], v[1:, :])
    elif scheme == "hybrid":
        pe_y = np.abs(v_c) * dy / np.maximum(nu_eff, 1e-14)
        fy_cent = v_c * v_c
        fy_upw = v_c * np.where(v_c >= 0.0, v[:-1, :], v[1:, :])
        fy_v = np.where(pe_y <= 2.0, fy_cent, fy_upw)
    else:  # quick
        fy_v = v_c * v_c
        if g.ny >= 3:
            vc_m = v_c[1:-1, :]
            phi_pos = 0.75 * v[1:-2, :] + 0.375 * v[2:-1, :] - 0.125 * v[:-3, :]
            phi_neg = 0.75 * v[2:-1, :] + 0.375 * v[1:-2, :] - 0.125 * v[3:, :]
            fy_v[1:-1, :] = vc_m * np.where(vc_m >= 0.0, phi_pos, phi_neg)

    u_e = 0.5 * (u[:-1, :] + u[1:, :])  # (ny-1, nx+1)
    v_w = vp[1:-1, :-1]  # (ny-1, nx+1)
    v_ea = vp[1:-1, 1:]
    if scheme == "central":
        fx_v = u_e * 0.5 * (v_w + v_ea)
    elif scheme == "upwind1":
        fx_v = u_e * np.where(u_e >= 0.0, v_w, v_ea)
    elif scheme == "hybrid":
        nu_e = np.empty_like(u_e)
        nu_e[:, 1:-1] = 0.25 * (
            nu_eff[:-1, :-1] + nu_eff[:-1, 1:] + nu_eff[1:, :-1] + nu_eff[1:, 1:]
        )
        nu_e[:, 0] = 0.5 * (nu_eff[:-1, 0] + nu_eff[1:, 0])
        nu_e[:, -1] = 0.5 * (nu_eff[:-1, -1] + nu_eff[1:, -1])
        pe_x = np.abs(u_e) * dx / np.maximum(nu_e, 1e-14)
        fx_cent = u_e * 0.5 * (v_w + v_ea)
        fx_upw = u_e * np.where(u_e >= 0.0, v_w, v_ea)
        fx_v = np.where(pe_x <= 2.0, fx_cent, fx_upw)
    else:  # quick
        fx_v = u_e * 0.5 * (v_w + v_ea)
        if g.nx >= 3:
            ue_m = u_e[:, 1:-1]
            phi_pos = 0.75 * vp[1:-1, 1:-2] + 0.375 * vp[1:-1, 2:-1] - 0.125 * vp[1:-1, :-3]
            phi_neg = 0.75 * vp[1:-1, 2:-1] + 0.375 * vp[1:-1, 1:-2] - 0.125 * vp[1:-1, 3:]
            fx_v[:, 1:-1] = ue_m * np.where(ue_m >= 0.0, phi_pos, phi_neg)

    adv_v[1:-1, :] = (fx_v[:, 1:] - fx_v[:, :-1]) * inv_dx + (fy_v[1:, :] - fy_v[:-1, :]) * inv_dy

    adv_u = np.where(g.u_active, adv_u, 0.0)
    adv_v = np.where(g.v_active, adv_v, 0.0)
    return adv_u, adv_v


def _compute_variable_viscous_extra(
    u: np.ndarray,
    v: np.ndarray,
    nu_t: np.ndarray,
    case: CaseSpec,
    bcs: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Conservative stress-divergence contribution from variable eddy viscosity nu_t."""
    g = case.grid
    inv_dx, inv_dy = 1.0 / g.dx, 1.0 / g.dy

    up = _pad_u(u, case, bcs)
    vp = _pad_v(v, case, bcs)

    # Normal stress rates at cell centers (ny, nx)
    dudx_c = (u[:, 1:] - u[:, :-1]) * inv_dx
    dvdy_c = (v[1:, :] - v[:-1, :]) * inv_dy
    txx_c = 2.0 * nu_t * dudx_c
    tyy_c = 2.0 * nu_t * dvdy_c

    # Shear strain rate at cell corners (ny+1, nx+1)
    dudy_n = (up[1:, :] - up[:-1, :]) * inv_dy
    dvdx_n = (vp[:, 1:] - vp[:, :-1]) * inv_dx
    s_xy = dudy_n + dvdx_n

    # Interpolate nu_t to cell corners with zero-gradient padding
    nu_p = np.pad(nu_t, 1, mode="edge")
    nu_n = 0.25 * (nu_p[:-1, :-1] + nu_p[:-1, 1:] + nu_p[1:, :-1] + nu_p[1:, 1:])
    txy_n = nu_n * s_xy

    visc_u = np.zeros_like(u)
    visc_v = np.zeros_like(v)
    visc_u[:, 1:-1] = (txx_c[:, 1:] - txx_c[:, :-1]) * inv_dx + (
        txy_n[1:, 1:-1] - txy_n[:-1, 1:-1]
    ) * inv_dy
    visc_v[1:-1, :] = (txy_n[1:-1, 1:] - txy_n[1:-1, :-1]) * inv_dx + (
        tyy_c[1:, :] - tyy_c[:-1, :]
    ) * inv_dy

    return np.where(g.u_active, visc_u, 0.0), np.where(g.v_active, visc_v, 0.0)


def _interpolate_field(
    src_x: np.ndarray, src_y: np.ndarray, src: np.ndarray, dst_x: np.ndarray, dst_y: np.ndarray
) -> np.ndarray:
    """Bilinear interpolation from separable grid (src_y, src_x) to (dst_y, dst_x)."""
    # Interpolate along x first, then y (pure NumPy, no extra dependency).
    iy_x = np.empty((src_y.size, dst_x.size), dtype=np.float64)
    for j in range(src_y.size):
        iy_x[j, :] = np.interp(dst_x, src_x, src[j, :])
    out = np.empty((dst_y.size, dst_x.size), dtype=np.float64)
    for i in range(dst_x.size):
        out[:, i] = np.interp(dst_y, src_y, iy_x[:, i])
    return out


def _compute_diagnostics(
    u: np.ndarray,
    v: np.ndarray,
    nu_eff: np.ndarray,
    case: CaseSpec,
    dt: float,
) -> tuple[float, float, float]:
    g = case.grid
    div = (u[:, 1:] - u[:, :-1]) / g.dx + (v[1:, :] - v[:-1, :]) / g.dy
    max_div = float(np.max(np.abs(div[g.fluid_mask])))
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    pe_x = np.abs(uc) * g.dx / np.maximum(nu_eff, 1e-14)
    pe_y = np.abs(vc) * g.dy / np.maximum(nu_eff, 1e-14)
    pe_max = float(np.max(np.maximum(pe_x, pe_y)[g.fluid_mask]))
    cfl_max = float(np.max(((np.abs(uc) / g.dx + np.abs(vc) / g.dy) * dt)[g.fluid_mask]))
    return max_div, pe_max, cfl_max


def solve_flow(
    case: CaseSpec,
    config: SolverConfig | None = None,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> FlowResult:
    """Solve 2D steady/transient incompressible Navier-Stokes via MAC projection."""
    cfg = SolverConfig() if config is None else config
    if not (0.0 <= cfg.theta <= 1.0):
        raise ValueError("SolverConfig.theta must lie in [0, 1].")
    if cfg.advection not in ("central", "upwind1", "quick", "hybrid"):
        raise ValueError(f"Unsupported advection scheme: {cfg.advection!r}.")

    t_start = time.perf_counter()
    g = case.grid
    bcs = _extract_bc_vectors(case)
    nu_laminar = 1.0 / case.reynolds

    if initial_state is None and cfg.use_coarse_init and min(g.nx, g.ny) >= 32 and not np.any(g.solid_mask):
        coarse_grid = MACGrid(nx=g.nx // 2, ny=g.ny // 2, lx=g.lx, ly=g.ly)
        coarse_case = CaseSpec(
            name=case.name,
            grid=coarse_grid,
            reynolds=case.reynolds,
            west=case.west,
            east=case.east,
            south=case.south,
            north=case.north,
            reference_velocity=case.reference_velocity,
            reference_length=case.reference_length,
            metadata=case.metadata,
        )
        coarse_cfg = SolverConfig(
            advection=cfg.advection,
            cfl=cfg.cfl,
            dt=None,
            theta=cfg.theta,
            max_steps=cfg.max_steps,
            tol=max(cfg.tol * 20.0, 5e-5),
            check_every=cfg.check_every,
            min_steps=100,
            use_coarse_init=min(coarse_grid.nx, coarse_grid.ny) >= 32,
            eddy_viscosity=cfg.eddy_viscosity,
        )
        coarse_res = solve_flow(coarse_case, coarse_cfg)
        u = _interpolate_field(coarse_grid.xu, coarse_grid.yu, coarse_res.u, g.xu, g.yu)
        v = _interpolate_field(coarse_grid.xv, coarse_grid.yv, coarse_res.v, g.xv, g.yv)
        p = _interpolate_field(coarse_grid.xc, coarse_grid.yc, coarse_res.p, g.xc, g.yc)
    elif initial_state is not None:
        u, v, p = (arr.copy() for arr in initial_state)
    else:
        u, v, p = g.zeros_u(), g.zeros_v(), g.zeros_p()

    _apply_normal_bcs(u, v, case, bcs)

    if cfg.dt is None:
        h_min = min(g.dx, g.dy)
        u_ref = max(abs(case.reference_velocity), 1e-6)
        dt = cfg.cfl * h_min / u_ref
    else:
        dt = float(cfg.dt)
    if dt <= 0.0:
        raise ValueError("Time step dt must be positive.")

    # Pre-build and LU-factorize constant sparse operators once.
    lu_p, p_jj, p_ii, p_pinned = _build_pressure_poisson(case)

    l_u, rhs_bc_u, u_idx_map = _build_velocity_laplacian(
        g.u_active,
        g.dx,
        g.dy,
        (case.west, case.east, case.south, case.north),
        (bcs["u_west"], bcs["u_east"], bcs["u_south"], bcs["u_north"]),
    )
    l_v, rhs_bc_v, v_idx_map = _build_velocity_laplacian(
        g.v_active,
        g.dx,
        g.dy,
        (case.west, case.east, case.south, case.north),
        (bcs["v_west"], bcs["v_east"], bcs["v_south"], bcs["v_north"]),
    )

    u_jj, u_ii = np.nonzero(g.u_active)
    v_jj, v_ii = np.nonzero(g.v_active)
    n_u = u_jj.size
    n_v = v_jj.size
    _ = u_idx_map, v_idx_map

    eye_u = sparse.eye(n_u, format="csc")
    eye_v = sparse.eye(n_v, format="csc")
    a_u_lu = splu((eye_u - cfg.theta * dt * nu_laminar * l_u).tocsc(), permc_spec="MMD_AT_PLUS_A")
    a_v_lu = splu((eye_v - cfg.theta * dt * nu_laminar * l_v).tocsc(), permc_spec="MMD_AT_PLUS_A")
    explicit_u = (1.0 - cfg.theta) * dt * nu_laminar
    explicit_v = (1.0 - cfg.theta) * dt * nu_laminar

    inv_dx = 1.0 / g.dx
    inv_dy = 1.0 / g.dy
    inv_dt = 1.0 / dt

    nu_eff = np.full((g.ny, g.nx), nu_laminar, dtype=np.float64)
    prev_adv_u: np.ndarray | None = None
    prev_adv_v: np.ndarray | None = None

    hist_step: list[float] = []
    hist_res: list[float] = []
    hist_div: list[float] = []

    res_l2 = float("inf")
    res_linf = float("inf")
    converged = False
    steps_done = 0

    for step in range(1, cfg.max_steps + 1):
        u_old_vec = u[u_jj, u_ii].copy()
        v_old_vec = v[v_jj, v_ii].copy()

        if cfg.eddy_viscosity is not None:
            nu_t = np.maximum(cfg.eddy_viscosity(g, u, v, nu_laminar), 0.0)
            nu_eff = nu_laminar + nu_t
            extra_u, extra_v = _compute_variable_viscous_extra(u, v, nu_t, case, bcs)
        else:
            extra_u = extra_v = None

        adv_u, adv_v = _compute_advection(u, v, case, bcs, nu_eff, cfg.advection)
        if prev_adv_u is None or prev_adv_v is None:
            adv_u_eff = adv_u
            adv_v_eff = adv_v
        else:
            # 2nd-order Adams-Bashforth extrapolation for convection
            adv_u_eff = 1.5 * adv_u - 0.5 * prev_adv_u
            adv_v_eff = 1.5 * adv_v - 0.5 * prev_adv_v
        prev_adv_u = adv_u
        prev_adv_v = adv_v

        dpdx = (p[:, 1:] - p[:, :-1]) * inv_dx
        dpdy = (p[1:, :] - p[:-1, :]) * inv_dy

        rhs_u = (
            u_old_vec
            + explicit_u * (l_u @ u_old_vec)
            + dt * nu_laminar * rhs_bc_u
            - dt * (adv_u_eff[u_jj, u_ii] + dpdx[u_jj, u_ii - 1])
        )
        rhs_v = (
            v_old_vec
            + explicit_v * (l_v @ v_old_vec)
            + dt * nu_laminar * rhs_bc_v
            - dt * (adv_v_eff[v_jj, v_ii] + dpdy[v_jj - 1, v_ii])
        )
        if extra_u is not None and extra_v is not None:
            rhs_u = rhs_u + dt * extra_u[u_jj, u_ii]
            rhs_v = rhs_v + dt * extra_v[v_jj, v_ii]

        u_star = u.copy()
        v_star = v.copy()
        u_star[u_jj, u_ii] = a_u_lu.solve(rhs_u)
        v_star[v_jj, v_ii] = a_v_lu.solve(rhs_v)
        _apply_normal_bcs(u_star, v_star, case, bcs)

        # Pressure correction Poisson equation: L_p phi = div(u*) / dt
        div_star = (u_star[:, 1:] - u_star[:, :-1]) * inv_dx + (
            v_star[1:, :] - v_star[:-1, :]
        ) * inv_dy
        rhs_p = div_star[p_jj, p_ii] * inv_dt
        if p_pinned is not None:
            rhs_p = rhs_p - np.mean(rhs_p)
            rhs_p[p_pinned] = 0.0

        phi_vec = lu_p.solve(rhs_p)
        phi = g.zeros_p()
        phi[p_jj, p_ii] = phi_vec
        if p_pinned is not None:
            phi[p_jj, p_ii] -= np.mean(phi[p_jj, p_ii])

        # Velocity projection and incremental pressure update
        u_new_vec = u_star[u_jj, u_ii] - dt * (phi[u_jj, u_ii] - phi[u_jj, u_ii - 1]) * inv_dx
        v_new_vec = v_star[v_jj, v_ii] - dt * (phi[v_jj, v_ii] - phi[v_jj - 1, v_ii]) * inv_dy
        u[u_jj, u_ii] = u_new_vec
        v[v_jj, v_ii] = v_new_vec

        # Project open outlet faces consistently with Dirichlet phi = 0 on the outer face
        # so discrete continuity div(u) = 0 holds to machine precision in outlet cells too.
        if case.west.kind == "outlet":
            u[:, 0] = np.where(g.fluid_mask[:, 0], u_star[:, 0] - 2.0 * dt * phi[:, 0] * inv_dx, 0.0)
        if case.east.kind == "outlet":
            u[:, -1] = np.where(g.fluid_mask[:, -1], u_star[:, -1] + 2.0 * dt * phi[:, -1] * inv_dx, 0.0)
        if case.south.kind == "outlet":
            v[0, :] = np.where(g.fluid_mask[0, :], v_star[0, :] - 2.0 * dt * phi[0, :] * inv_dy, 0.0)
        if case.north.kind == "outlet":
            v[-1, :] = np.where(g.fluid_mask[-1, :], v_star[-1, :] + 2.0 * dt * phi[-1, :] * inv_dy, 0.0)

        _apply_normal_bcs(u, v, case, bcs, update_outlets=False)

        p[p_jj, p_ii] += phi[p_jj, p_ii]
        if p_pinned is not None:
            p[p_jj, p_ii] -= np.mean(p[p_jj, p_ii])

        steps_done = step
        if step % cfg.check_every == 0 or step == cfg.max_steps:
            du = (u_new_vec - u_old_vec) * inv_dt
            dv = (v_new_vec - v_old_vec) * inv_dt
            diff_all = np.concatenate((du, dv))
            res_l2 = float(np.sqrt(np.mean(diff_all * diff_all)))
            res_linf = float(np.max(np.abs(diff_all)))
            div_now = (u[:, 1:] - u[:, :-1]) * inv_dx + (v[1:, :] - v[:-1, :]) * inv_dy
            max_div_now = float(np.max(np.abs(div_now[g.fluid_mask])))
            hist_step.append(float(step))
            hist_res.append(res_linf)
            hist_div.append(max_div_now)

            if not np.isfinite(res_linf):
                raise FloatingPointError(
                    f"Solver diverged at step {step} (Re={case.reynolds}, dt={dt:.5g}, "
                    f"advection={cfg.advection!r}). Try smaller CFL or upwind/quick."
                )
            if step >= cfg.min_steps and res_linf < cfg.tol:
                converged = True
                break

    wall_time_s = time.perf_counter() - t_start
    max_div, pe_max, cfl_max = _compute_diagnostics(u, v, nu_eff, case, dt)

    return FlowResult(
        case=case,
        u=u,
        v=v,
        p=p,
        nu_eff=nu_eff,
        converged=converged,
        steps=steps_done,
        time_reached=steps_done * dt,
        dt=dt,
        residual_l2=res_l2,
        residual_linf=res_linf,
        max_div=max_div,
        pe_cell_max=pe_max,
        cfl_max=cfl_max,
        wall_time_s=wall_time_s,
        history={"step": hist_step, "residual_linf": hist_res, "max_div": hist_div},
    )
