"""Boundary-layer, streamfunction, vorticity, and vortex extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solver import FlowResult


@dataclass(frozen=True)
class BoundaryLayerMetrics:
    """Integral and wall quantities extracted from a 1D wall-normal profile."""

    delta_99: float
    delta_star: float
    theta: float
    shape_factor: float
    tau_w: float
    cf: float
    u_edge: float
    nodes_in_delta99: int
    resolved: bool  # True when >= 5 nodes lie inside delta_99


@dataclass(frozen=True)
class VortexCenter:
    """Primary vortex core location and streamfunction extremum."""

    x: float
    y: float
    psi_min: float


def compute_vorticity(result: FlowResult) -> np.ndarray:
    """Compute ω = ∂v/∂x - ∂u/∂y at interior grid corners (ny-1, nx-1)."""
    g = result.case.grid
    dvdx = (result.v[1:-1, 1:] - result.v[1:-1, :-1]) / g.dx
    dudy = (result.u[1:, 1:-1] - result.u[:-1, 1:-1]) / g.dy
    return dvdx - dudy


def compute_streamfunction(result: FlowResult) -> np.ndarray:
    """Integrate u = ∂ψ/∂y from the south wall (ψ = 0) at grid corners (ny+1, nx+1)."""
    g = result.case.grid
    psi = np.zeros((g.ny + 1, g.nx + 1), dtype=np.float64)
    # Exact discrete trapezoidal integral of staggered u along each vertical column.
    psi[1:, :] = np.cumsum(result.u * g.dy, axis=0)
    return psi


def find_primary_vortex(result: FlowResult) -> VortexCenter:
    """Locate the primary clockwise vortex (minimum ψ) with sub-grid quadratic fit."""
    g = result.case.grid
    psi = compute_streamfunction(result)
    inner = psi[1:-1, 1:-1]
    j_min, i_min = np.unravel_index(int(np.argmin(inner)), inner.shape)
    j = j_min + 1
    i = i_min + 1

    x0 = i * g.dx
    y0 = j * g.dy
    psi0 = float(psi[j, i])

    # Parabolic sub-grid refinement along x and y when away from walls
    if 0 < i < g.nx:
        denom_x = psi[j, i - 1] - 2.0 * psi[j, i] + psi[j, i + 1]
        if denom_x > 1e-14:
            x0 += 0.5 * (psi[j, i - 1] - psi[j, i + 1]) / denom_x * g.dx
    if 0 < j < g.ny:
        denom_y = psi[j - 1, i] - 2.0 * psi[j, i] + psi[j + 1, i]
        if denom_y > 1e-14:
            y0 += 0.5 * (psi[j - 1, i] - psi[j + 1, i]) / denom_y * g.dy

    return VortexCenter(x=float(x0), y=float(y0), psi_min=psi0)


def sample_centerline_u(result: FlowResult, x_target: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Sample horizontal velocity u along vertical line x = x_target (including walls)."""
    g = result.case.grid
    # Linear interpolation across vertical faces x = g.xu (exact at x=0.5 when nx is even!)
    idx = np.searchsorted(g.xu, x_target, side="right") - 1
    idx = int(np.clip(idx, 0, g.nx - 1))
    alpha = (x_target - g.xu[idx]) / g.dx
    u_inner = (1.0 - alpha) * result.u[:, idx] + alpha * result.u[:, idx + 1]

    u_south = float(np.interp(x_target, g.xu, np.broadcast_to(result.case.south.u, (g.nx + 1,))))
    u_north = float(np.interp(x_target, g.xu, np.broadcast_to(result.case.north.u, (g.nx + 1,))))

    y = np.concatenate(([0.0], g.yu, [g.ly]))
    u_prof = np.concatenate(([u_south], u_inner, [u_north]))
    return y, u_prof


def sample_centerline_v(result: FlowResult, y_target: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Sample vertical velocity v along horizontal line y = y_target (including walls)."""
    g = result.case.grid
    idx = np.searchsorted(g.yv, y_target, side="right") - 1
    idx = int(np.clip(idx, 0, g.ny - 1))
    alpha = (y_target - g.yv[idx]) / g.dy
    v_inner = (1.0 - alpha) * result.v[idx, :] + alpha * result.v[idx + 1, :]

    v_west = float(np.interp(y_target, g.yv, np.broadcast_to(result.case.west.v, (g.ny + 1,))))
    v_east = float(np.interp(y_target, g.yv, np.broadcast_to(result.case.east.v, (g.ny + 1,))))

    x = np.concatenate(([0.0], g.xv, [g.lx]))
    v_prof = np.concatenate(([v_west], v_inner, [v_east]))
    return x, v_prof


def wall_shear_second_order(
    u1: float,
    u2: float,
    u_wall: float,
    spacing: float,
    nu_wall: float,
    inward_sign: float = 1.0,
) -> tuple[float, float]:
    """2nd-order dimensionless wall shear stress τ_w* and skin friction Cf.

    Nodes are at wall distance 0 (u_wall), h/2 (u1), and 3h/2 (u2).
    ``inward_sign`` is ``+1.0`` when moving inward from the wall goes in the
    positive coordinate direction (e.g., bottom wall y=0), and ``-1.0`` when
    moving inward goes in the negative direction (e.g., top lid y=ly), so
    ``tau_w = nu * (du/dy)_wall`` retains its physical Cartesian sign.
    """
    dudn_inward = (9.0 * u1 - u2 - 8.0 * u_wall) / (3.0 * spacing)
    tau_w = nu_wall * inward_sign * dudn_inward
    cf = 2.0 * tau_w
    return float(tau_w), float(cf)


def extract_boundary_layer(
    wall_dist: np.ndarray,
    u_profile: np.ndarray,
    nu_wall: float,
    u_wall: float = 0.0,
    u_edge: float | None = None,
    min_nodes_resolved: int = 5,
    inward_sign: float = 1.0,
) -> BoundaryLayerMetrics:
    """Extract δ99, δ*, θ, H, τw*, Cf from a 1D wall-normal velocity profile.

    Works for both stationary walls (u_wall = 0, rising to u_edge > 0 or < 0)
    and moving walls (e.g., cavity lid u_wall = 1) by normalizing the profile
    between ``u_wall`` (0) and ``u_edge`` (1).
    """
    s = np.asarray(wall_dist, dtype=np.float64)
    u = np.asarray(u_profile, dtype=np.float64)
    if s.size < 3 or u.size != s.size:
        raise ValueError("wall_dist and u_profile must have identical length >= 3.")

    if u_edge is None:
        idx_max = int(np.argmax(np.abs(u - u_wall)))
        u_edge_val = float(u[idx_max])
    else:
        u_edge_val = float(u_edge)

    delta_u = u_edge_val - u_wall
    if abs(delta_u) < 1e-12:
        return BoundaryLayerMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, u_edge_val, 0, False)

    # Normalized progress from wall (0) to edge (1)
    f = (u - u_wall) / delta_u
    # Stop at the first index reaching 0.99 (prevents overshoot in reversed core flow)
    reached = np.nonzero(f >= 0.99)[0]
    if reached.size == 0:
        delta_99 = float(s[-1])
        end_idx = s.size - 1
    else:
        k = int(reached[0])
        if k == 0:
            delta_99 = float(s[0])
            end_idx = 1
        else:
            frac = (0.99 - f[k - 1]) / max(f[k] - f[k - 1], 1e-14)
            delta_99 = float(s[k - 1] + frac * (s[k] - s[k - 1]))
            end_idx = k

    # Integral thicknesses over [0, delta_99] with clamped progress in [0, 1]
    s_bl = s[: end_idx + 1]
    f_bl = np.clip(f[: end_idx + 1], 0.0, 1.0)
    delta_star = float(np.trapezoid(1.0 - f_bl, s_bl))
    theta = float(np.trapezoid(f_bl * (1.0 - f_bl), s_bl))
    shape_factor = float(delta_star / theta) if theta > 1e-14 else 0.0

    # 2nd-order staggered wall shear using first two interior nodes (h/2, 3h/2)
    spacing = float(2.0 * s[1]) if abs(s[0]) < 1e-14 else float(2.0 * s[0])
    if abs(s[0]) < 1e-14:
        u1, u2 = float(u[1]), float(u[2])
    else:
        u1, u2 = float(u[0]), float(u[1])
    tau_w, cf = wall_shear_second_order(
        u1, u2, u_wall, spacing, nu_wall, inward_sign=inward_sign
    )

    nodes_in = int(np.sum((s > 0.0) & (s <= delta_99)))
    return BoundaryLayerMetrics(
        delta_99=delta_99,
        delta_star=delta_star,
        theta=theta,
        shape_factor=shape_factor,
        tau_w=tau_w,
        cf=cf,
        u_edge=u_edge_val,
        nodes_in_delta99=nodes_in,
        resolved=nodes_in >= min_nodes_resolved,
    )


def cavity_lid_boundary_layer(
    result: FlowResult, x_target: float = 0.5
) -> BoundaryLayerMetrics:
    """Extract top-lid wall shear (τw*, Cf > 0) and decay depth to u = 0 at x = x_target.

    Note: because the cavity core rotates (u = 0 sits near the vortex center),
    ``delta_99`` here measures the distance from the moving lid down to the
    zero-velocity reversal line (not an external Blasius thickness). Use
    :func:`cavity_bottom_boundary_layer` to inspect the wall boundary layer
    that thins with increasing Reynolds number.
    """
    g = result.case.grid
    y, u_prof = sample_centerline_u(result, x_target=x_target)
    s_inward = (g.ly - y)[::-1]
    u_inward = u_prof[::-1]
    u_lid = float(u_inward[0])
    nu_wall = float(np.mean(result.nu_eff[-1, :]))
    return extract_boundary_layer(
        s_inward, u_inward, nu_wall=nu_wall, u_wall=u_lid, u_edge=0.0, inward_sign=-1.0
    )


def cavity_bottom_boundary_layer(
    result: FlowResult, x_target: float = 0.5
) -> BoundaryLayerMetrics:
    """Extract the bottom-wall boundary layer formed by the return jet (u < 0)."""
    y, u_prof = sample_centerline_u(result, x_target=x_target)
    # Consider lower half up to minimum (peak leftward return velocity)
    u_edge = float(np.min(u_prof))
    nu_wall = float(np.mean(result.nu_eff[0, :]))
    return extract_boundary_layer(
        y, u_prof, nu_wall=nu_wall, u_wall=0.0, u_edge=u_edge, inward_sign=1.0
    )


def wall_shear_along_horizontal_wall(
    result: FlowResult,
    wall: str = "south",
    j_wall: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 2nd-order τ_w*(x) and Cf(x) along a horizontal no-slip wall.

    Returns ``(x, tau_w, cf)`` at cell centers where the fluid cell adjacent
    to the wall is active (fluid). For ``wall="south"``, the wall sits at the
    bottom face of row ``j_wall`` (default ``0``); for ``wall="north"``, it sits
    at the top face of row ``j_wall`` (default ``ny - 1``).
    """
    g = result.case.grid
    uc, _ = result.cell_centered_velocity()
    # Physically, eddy viscosity vanishes at a no-slip wall (nu_t = 0 at y = 0, ly),
    # so wall shear stress uses the molecular viscosity nu = 1 / Re (not nu_eff at dy/2).
    nu_wall = 1.0 / result.case.reynolds
    if wall == "south":
        j0 = 0 if j_wall is None else int(j_wall)
        valid = g.fluid_mask[j0, :] & g.fluid_mask[min(j0 + 1, g.ny - 1), :]
        if j0 > 0:
            valid &= g.solid_mask[j0 - 1, :]
        u1 = uc[j0, valid]
        u2 = uc[j0 + 1, valid]
        dudn = (9.0 * u1 - u2) / (3.0 * g.dy)
        tau_w = nu_wall * dudn
    elif wall == "north":
        j0 = g.ny - 1 if j_wall is None else int(j_wall)
        valid = g.fluid_mask[j0, :] & g.fluid_mask[max(j0 - 1, 0), :]
        u1 = uc[j0, valid]
        u2 = uc[j0 - 1, valid]
        dudn = (9.0 * u1 - u2) / (3.0 * g.dy)
        # Positive sign convention: tau_w > 0 when forward flow is attached along upper wall
        tau_w = nu_wall * dudn
    else:
        raise ValueError("wall must be 'south' or 'north'.")

    return g.xc[valid], tau_w, 2.0 * tau_w


def _zero_crossings(
    x: np.ndarray, values: np.ndarray, transition: str
) -> list[float]:
    """Return linearly interpolated x-locations where ``values`` crosses zero."""
    out: list[float] = []
    for k in range(values.size - 1):
        v0, v1 = float(values[k]), float(values[k + 1])
        cond = (
            (v0 > 0.0 and v1 <= 0.0)
            if transition == "pos_to_neg"
            else (v0 < 0.0 and v1 >= 0.0)
        )
        if cond and abs(v1 - v0) > 1e-15:
            frac = -v0 / (v1 - v0)
            out.append(float(x[k] + frac * (x[k + 1] - x[k])))
    return out


def compute_channel_mass_balance(result: FlowResult) -> tuple[float, float, float]:
    """Return ``(q_in, q_out, rel_error)`` for west-inlet, east-outlet channels."""
    g = result.case.grid
    q_in = float(np.sum(result.u[:, 0] * g.fluid_mask[:, 0]) * g.dy)
    q_out = float(np.sum(result.u[:, -1] * g.fluid_mask[:, -1]) * g.dy)
    rel = abs(q_out - q_in) / max(abs(q_in), 1e-14)
    return q_in, q_out, rel


def _expected_outlet_profile(
    y_vals: np.ndarray,
    y0: float,
    y1: float,
    u_mean_out: float,
    inlet_profile: str,
) -> np.ndarray:
    """Analytical fully developed outlet profile for wall or free-slip top BC."""
    h_out = y1 - y0
    eta = (y_vals - y0) / h_out
    if inlet_profile == "half_poiseuille":
        return 1.5 * u_mean_out * eta * (2.0 - eta)
    return 6.0 * u_mean_out * eta * (1.0 - eta)


def _outlet_cf_theory(
    u_mean_out: float,
    h_out: float,
    reynolds: float,
    inlet_profile: str,
) -> float:
    """Analytical bottom-wall Cf = 2 * tau_w* for fully developed outlet flow."""
    coeff = 6.0 if inlet_profile == "half_poiseuille" else 12.0
    return float(coeff * u_mean_out / (h_out * reynolds))


def _channel_pressure_drop(result: FlowResult) -> float:
    """Return mean inlet-to-outlet pressure drop between first and last columns."""
    g = result.case.grid
    p_in = float(np.mean(result.p[g.fluid_mask[:, 0], 0]))
    p_out = float(np.mean(result.p[g.fluid_mask[:, -1], -1]))
    return p_in - p_out


def extract_bfs_metrics(result: FlowResult) -> dict[str, float | None]:
    """Extract separation/reattachment coordinates and outlet recovery for BFS."""
    meta = result.case.metadata or {}
    g = result.case.grid
    h_chan = float(meta.get("channel_height", g.ly))
    h_step = float(meta.get("step_height", 0.5 * g.ly))
    x_step = float(meta.get("x_step", 0.0))
    u_mean_in = float(meta.get("mean_inlet_velocity", result.case.reference_velocity))
    top_bc = str(meta.get("top_bc", result.case.north.kind))
    inlet_profile = str(
        meta.get("inlet_profile", "half_poiseuille" if top_bc == "slip" else "poiseuille")
    )

    # Lower wall downstream of step
    x_s, tau_s, _ = wall_shear_along_horizontal_wall(result, wall="south", j_wall=0)
    mask_down_s = x_s > x_step + g.dx
    reattach_s = _zero_crossings(x_s[mask_down_s], tau_s[mask_down_s], "neg_to_pos")
    # Pick the primary reattachment (ignore tiny corner eddy close to x_step)
    primary = [xr for xr in reattach_s if xr - x_step > 0.3 * h_step]
    x1 = (primary[0] - x_step) if primary else None

    # Upper wall opposite the step only exists when north is a no-slip wall
    x2: float | None = None
    x3: float | None = None
    if top_bc == "wall":
        x_n, tau_n, _ = wall_shear_along_horizontal_wall(result, wall="north", j_wall=g.ny - 1)
        mask_down_n = x_n > x_step + g.dx
        sep_n = _zero_crossings(x_n[mask_down_n], tau_n[mask_down_n], "pos_to_neg")
        reatt_n = _zero_crossings(x_n[mask_down_n], tau_n[mask_down_n], "neg_to_pos")
        x2 = (sep_n[0] - x_step) if sep_n else None
        x3_candidates = [xr for xr in reatt_n if x2 is not None and (xr - x_step) > x2]
        x3 = (x3_candidates[0] - x_step) if x3_candidates else None

    q_in, q_out, rel_err = compute_channel_mass_balance(result)

    # Analytical downstream Poiseuille (wall) or half-Poiseuille (slip) recovery at outlet
    u_mean_out = u_mean_in * (h_chan - h_step) / h_chan
    u_pois = _expected_outlet_profile(g.yu, 0.0, h_chan, u_mean_out, inlet_profile)
    pois_rmse = float(np.sqrt(np.mean((result.u[:, -1] - u_pois) ** 2)))
    psi = compute_streamfunction(result)

    return {
        "x1_over_H": (x1 / h_chan) if x1 is not None else None,
        "x1_over_h": (x1 / h_step) if x1 is not None else None,
        "x2_over_H": (x2 / h_chan) if x2 is not None else None,
        "x3_over_H": (x3 / h_chan) if x3 is not None else None,
        "pressure_drop": _channel_pressure_drop(result),
        "u_max": float(np.max(result.u)),
        "psi_min": float(np.min(psi)),
        "cf_outlet_theory": _outlet_cf_theory(
            u_mean_out, h_chan, result.case.reynolds, inlet_profile
        ),
        "q_in": q_in,
        "q_out": q_out,
        "mass_error_rel": rel_err,
        "outlet_poiseuille_rmse": pois_rmse,
    }


def extract_ffs_metrics(result: FlowResult) -> dict[str, float | None]:
    """Extract upstream/top separation bubbles and outlet recovery for FFS."""
    meta = result.case.metadata or {}
    g = result.case.grid
    h_chan = float(meta.get("channel_height", g.ly))
    h_step = float(meta.get("step_height", 0.5 * g.ly))
    x_step = float(meta.get("x_step", 0.0))
    j_step = int(meta.get("j_step", 0))
    i_step = int(meta.get("i_step", 0))
    u_mean_in = float(meta.get("mean_inlet_velocity", result.case.reference_velocity))
    top_bc = str(meta.get("top_bc", result.case.north.kind))
    inlet_profile = str(
        meta.get("inlet_profile", "half_poiseuille" if top_bc == "slip" else "poiseuille")
    )

    # Upstream bottom-wall separation point (x < x_step, tau_w: + -> -)
    x_s, tau_s, _ = wall_shear_along_horizontal_wall(result, wall="south", j_wall=0)
    mask_up = x_s < x_step - g.dx
    sep_up = _zero_crossings(x_s[mask_up], tau_s[mask_up], "pos_to_neg")
    x_sep_up = (x_step - sep_up[-1]) if sep_up else None

    # Upstream reattachment height on vertical step face (v changes from - downward to + upward)
    v_face = result.v[1:j_step, i_step - 1]
    y_face = g.yv[1:j_step]
    reatt_y = _zero_crossings(y_face, v_face, "neg_to_pos")
    y_reatt = reatt_y[0] if reatt_y else None

    # Downstream top-of-step separation bubble (tau_w: - -> + on step top y = h_step)
    x_top, tau_top, _ = wall_shear_along_horizontal_wall(result, wall="south", j_wall=j_step)
    mask_top = x_top > x_step + g.dx
    reatt_top = _zero_crossings(x_top[mask_top], tau_top[mask_top], "neg_to_pos")
    x_reatt_top = (reatt_top[0] - x_step) if reatt_top else None

    q_in, q_out, rel_err = compute_channel_mass_balance(result)

    # Analytical downstream Poiseuille (wall) or half-Poiseuille (slip) recovery over [h_step, h_chan]
    h_out = h_chan - h_step
    u_mean_out = u_mean_in * h_chan / h_out
    u_pois = _expected_outlet_profile(g.yu[j_step:], h_step, h_chan, u_mean_out, inlet_profile)
    pois_rmse = float(np.sqrt(np.mean((result.u[j_step:, -1] - u_pois) ** 2)))
    psi = compute_streamfunction(result)
    psi_min_up = float(np.min(psi[:, : i_step + 1])) if i_step >= 0 else 0.0
    psi_min_top = float(np.min(psi[j_step:, i_step:])) if j_step < g.ny else 0.0

    return {
        "x_sep_upstream_over_h": (x_sep_up / h_step) if x_sep_up is not None else None,
        "x_sep_upstream_over_H": (x_sep_up / h_chan) if x_sep_up is not None else None,
        "y_reattach_step_over_h": (y_reatt / h_step) if y_reatt is not None else None,
        "y_reattach_step_over_H": (y_reatt / h_chan) if y_reatt is not None else None,
        "x_reattach_top_over_h": (x_reatt_top / h_step) if x_reatt_top is not None else None,
        "x_reattach_top_over_H": (x_reatt_top / h_chan) if x_reatt_top is not None else None,
        "pressure_drop": _channel_pressure_drop(result),
        "u_max": float(np.max(result.u)),
        "psi_min": float(np.min(psi)),
        "psi_min_upstream": psi_min_up,
        "psi_min_top": psi_min_top,
        "cf_outlet_theory": _outlet_cf_theory(
            u_mean_out, h_out, result.case.reynolds, inlet_profile
        ),
        "q_in": q_in,
        "q_out": q_out,
        "mass_error_rel": rel_err,
        "outlet_poiseuille_rmse": pois_rmse,
    }
