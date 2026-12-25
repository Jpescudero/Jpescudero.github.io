"""Parametric step-height sweep runners and web-ready JSON bundle export.

Pure NumPy/SciPy (Pyodide-compatible). Produces a self-describing JSON schema
designed for a geometry toggle (BFS <-> FFS) and step-height slider on
https://jpescudero.github.io.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from .boundary_layer import (
    compute_streamfunction,
    compute_vorticity,
    extract_bfs_metrics,
    extract_ffs_metrics,
    wall_shear_along_horizontal_wall,
)
from .cases import (
    CaseSpec,
    InletProfileKind,
    TopBoundaryKind,
    make_backward_facing_step_case,
    make_forward_facing_step_case,
)
from .solver import AdvectionScheme, FlowResult, SolverConfig, solve_flow

StepGeometry = Literal["backward_facing_step", "forward_facing_step"]

# Evenly spaced heights that snap cleanly to integer cell faces when ny = 40 (dy = 0.025).
DEFAULT_STEP_HEIGHTS: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50, 0.60)


@dataclass(frozen=True)
class StepSweepEntry:
    """Single solved step-height case paired with extracted flow metrics."""

    geometry: StepGeometry
    step_height_requested: float
    result: FlowResult
    metrics: dict[str, float | None]


def recommended_step_dt(
    case: CaseSpec,
    cfl: float = 0.30,
    dt_cap: float = 0.02,
) -> float:
    """Estimate a safe explicit AB2 time step for a BFS or FFS case."""
    g = case.grid
    meta = case.metadata or {}
    u_mean = float(meta.get("mean_inlet_velocity", 1.0))
    if case.name == "forward_facing_step":
        cr = float(meta.get("contraction_ratio", 2.0))
        # Acceleration over the sharp corner drives both u and v near 1.5 * CR * U_mean.
        u_peak = max(1.5 * cr * u_mean, 1e-6)
        return float(min(dt_cap, cfl * min(g.dx, g.dy) / u_peak))
    u_peak = max(1.5 * u_mean, 1e-6)
    return float(min(dt_cap, cfl * g.dx / u_peak))


def make_step_cases(
    geometry: StepGeometry,
    reynolds: float,
    step_heights: Sequence[float] = DEFAULT_STEP_HEIGHTS,
    top_bc: TopBoundaryKind = "slip",
    inlet_profile: InletProfileKind | None = None,
    nx: int | None = None,
    ny: int = 40,
    channel_height: float = 1.0,
    inlet_length: float = 0.0,
    upstream_length: float = 6.0,
    downstream_length: float | None = None,
    mean_inlet_velocity: float = 1.0,
) -> list[CaseSpec]:
    """Build a list of BFS or FFS cases across multiple step heights."""
    if not step_heights:
        raise ValueError("step_heights must contain at least one value.")

    cases: list[CaseSpec] = []
    if geometry == "backward_facing_step":
        nx_val = 240 if nx is None else nx
        down_val = 30.0 if downstream_length is None else downstream_length
        for h in step_heights:
            cases.append(
                make_backward_facing_step_case(
                    reynolds=reynolds,
                    nx=nx_val,
                    ny=ny,
                    channel_height=channel_height,
                    step_height=float(h),
                    inlet_length=inlet_length,
                    downstream_length=down_val,
                    mean_inlet_velocity=mean_inlet_velocity,
                    top_bc=top_bc,
                    inlet_profile=inlet_profile,
                )
            )
    elif geometry == "forward_facing_step":
        nx_val = 200 if nx is None else nx
        down_val = 14.0 if downstream_length is None else downstream_length
        for h in step_heights:
            cases.append(
                make_forward_facing_step_case(
                    reynolds=reynolds,
                    nx=nx_val,
                    ny=ny,
                    channel_height=channel_height,
                    step_height=float(h),
                    upstream_length=upstream_length,
                    downstream_length=down_val,
                    mean_inlet_velocity=mean_inlet_velocity,
                    top_bc=top_bc,
                    inlet_profile=inlet_profile,
                )
            )
    else:
        raise ValueError(
            f"geometry must be 'backward_facing_step' or 'forward_facing_step', got {geometry!r}."
        )
    return cases


def run_step_sweep(
    geometry: StepGeometry,
    reynolds: float,
    step_heights: Sequence[float] = DEFAULT_STEP_HEIGHTS,
    top_bc: TopBoundaryKind = "slip",
    inlet_profile: InletProfileKind | None = None,
    nx: int | None = None,
    ny: int = 40,
    channel_height: float = 1.0,
    inlet_length: float = 0.0,
    upstream_length: float = 6.0,
    downstream_length: float | None = None,
    mean_inlet_velocity: float = 1.0,
    advection: AdvectionScheme = "quick",
    dt: float | None = None,
    cfl: float = 0.30,
    dt_cap: float = 0.02,
    theta: float = 0.5,
    max_steps: int = 20000,
    tol: float = 1e-5,
    check_every: int = 100,
    min_steps: int = 400,
) -> list[StepSweepEntry]:
    """Solve a parametric sweep over ``step_heights`` for BFS or FFS."""
    cases = make_step_cases(
        geometry=geometry,
        reynolds=reynolds,
        step_heights=step_heights,
        top_bc=top_bc,
        inlet_profile=inlet_profile,
        nx=nx,
        ny=ny,
        channel_height=channel_height,
        inlet_length=inlet_length,
        upstream_length=upstream_length,
        downstream_length=downstream_length,
        mean_inlet_velocity=mean_inlet_velocity,
    )
    extractor = extract_bfs_metrics if geometry == "backward_facing_step" else extract_ffs_metrics
    entries: list[StepSweepEntry] = []
    for h_req, case in zip(step_heights, cases):
        dt_run = recommended_step_dt(case, cfl=cfl, dt_cap=dt_cap) if dt is None else float(dt)
        cfg = SolverConfig(
            advection=advection,
            dt=dt_run,
            theta=theta,
            max_steps=max_steps,
            tol=tol,
            check_every=check_every,
            min_steps=min_steps,
            use_coarse_init=False,
        )
        res = solve_flow(case, cfg)
        entries.append(
            StepSweepEntry(
                geometry=geometry,
                step_height_requested=float(h_req),
                result=res,
                metrics=extractor(res),
            )
        )
    return entries


def _cell_centered_psi_and_omega(result: FlowResult) -> tuple[np.ndarray, np.ndarray]:
    """Return cell-centered streamfunction psi and vorticity omega with shape (ny, nx)."""
    g = result.case.grid
    psi_n = compute_streamfunction(result)
    psi_c = 0.25 * (psi_n[:-1, :-1] + psi_n[:-1, 1:] + psi_n[1:, :-1] + psi_n[1:, 1:])

    omega_in = compute_vorticity(result)
    omega_n = np.pad(omega_in, 1, mode="edge")
    omega_c = 0.25 * (
        omega_n[:-1, :-1] + omega_n[:-1, 1:] + omega_n[1:, :-1] + omega_n[1:, 1:]
    )

    if np.any(g.solid_mask):
        psi_c = np.where(g.solid_mask, 0.0, psi_c)
        omega_c = np.where(g.solid_mask, 0.0, omega_c)
    return psi_c, omega_c


def _rounded_list(arr: np.ndarray, digits: int | None) -> list:
    if digits is not None:
        return np.round(arr, digits).tolist()
    return arr.tolist()


def _serialize_entry(
    entry: StepSweepEntry,
    include_fields: bool,
    stride_x: int,
    round_digits: int | None,
) -> dict[str, object]:
    res = entry.result
    g = res.case.grid
    meta = dict(res.case.metadata or {})
    x_step = float(meta.get("x_step", 0.0))
    j_step = int(meta.get("j_step", 0))
    i_step = int(meta.get("i_step", 0))
    h_actual = float(meta.get("step_height", 0.5))
    top_bc = str(meta.get("top_bc", res.case.north.kind))

    if entry.geometry == "backward_facing_step":
        ratio_name = "expansion_ratio"
        ratio_val = float(meta.get("expansion_ratio", g.ly / (g.ly - h_actual)))
    else:
        ratio_name = "contraction_ratio"
        ratio_val = float(meta.get("contraction_ratio", g.ly / (g.ly - h_actual)))

    base = res.to_dict(include_fields=False)
    wall_cf: dict[str, list[float]] = {}
    x_s, _, cf_s = wall_shear_along_horizontal_wall(res, wall="south", j_wall=0)
    wall_cf["x_south"] = _rounded_list(x_s - x_step, round_digits)
    wall_cf["cf_south"] = _rounded_list(cf_s, round_digits)
    if entry.geometry == "forward_facing_step":
        x_top, _, cf_top = wall_shear_along_horizontal_wall(res, wall="south", j_wall=j_step)
        wall_cf["x_top"] = _rounded_list(x_top - x_step, round_digits)
        wall_cf["cf_top"] = _rounded_list(cf_top, round_digits)
    elif top_bc == "wall":
        x_n, _, cf_n = wall_shear_along_horizontal_wall(res, wall="north", j_wall=g.ny - 1)
        wall_cf["x_north"] = _rounded_list(x_n - x_step, round_digits)
        wall_cf["cf_north"] = _rounded_list(cf_n, round_digits)

    payload: dict[str, object] = {
        "step_height": round(h_actual, 6),
        "step_height_requested": entry.step_height_requested,
        "x_step": x_step,
        "i_step": i_step,
        "j_step": j_step,
        "lx": g.lx,
        "ly": g.ly,
        "nx": g.nx,
        "ny": g.ny,
        "ratio_name": ratio_name,
        "ratio": ratio_val,
        "metadata": meta,
        "scalars": dict(entry.metrics),
        "diagnostics": {
            **base["diagnostics"],  # type: ignore[dict-item]
            "converged": res.converged,
            "steps": res.steps,
            "dt": res.dt,
            "time_reached": res.time_reached,
        },
        "wall_cf": wall_cf,
    }

    if include_fields:
        uc, vc = res.cell_centered_velocity()
        psi_c, omega_c = _cell_centered_psi_and_omega(res)
        sl = slice(None, None, max(1, int(stride_x)))
        payload["field"] = {
            "x": _rounded_list(g.xc[sl] - x_step, round_digits),
            "y": _rounded_list(g.yc, round_digits),
            "u": _rounded_list(uc[:, sl], round_digits),
            "v": _rounded_list(vc[:, sl], round_digits),
            "p": _rounded_list(res.p[:, sl], round_digits),
            "psi": _rounded_list(psi_c[:, sl], round_digits),
            "omega": _rounded_list(omega_c[:, sl], round_digits),
            "solid": g.solid_mask[:, sl].astype(int).tolist(),
        }
    return payload


def build_step_sweep_bundle(
    bfs_entries: Sequence[StepSweepEntry],
    ffs_entries: Sequence[StepSweepEntry],
    include_fields: bool = True,
    stride_x: int = 1,
    round_digits: int | None = 4,
) -> dict[str, object]:
    """Assemble a toggle/slider-ready JSON bundle for BFS and FFS step sweeps."""
    all_entries = [*bfs_entries, *ffs_entries]
    if not all_entries:
        raise ValueError("Provide at least one BFS or FFS sweep entry.")
    ref_case = all_entries[0].result.case
    ref_meta = ref_case.metadata or {}

    geometries: list[str] = []
    if bfs_entries:
        geometries.append("backward_facing_step")
    if ffs_entries:
        geometries.append("forward_facing_step")

    bfs_heights = [
        round(float((e.result.case.metadata or {}).get("step_height", 0.0)), 6)
        for e in bfs_entries
    ]
    ffs_heights = [
        round(float((e.result.case.metadata or {}).get("step_height", 0.0)), 6)
        for e in ffs_entries
    ]
    step_heights = sorted(set(bfs_heights) | set(ffs_heights))

    cases_map: dict[str, list[dict[str, object]]] = {}
    if bfs_entries:
        cases_map["backward_facing_step"] = [
            _serialize_entry(e, include_fields=include_fields, stride_x=stride_x, round_digits=round_digits)
            for e in sorted(bfs_entries, key=lambda x: x.step_height_requested)
        ]
    if ffs_entries:
        cases_map["forward_facing_step"] = [
            _serialize_entry(e, include_fields=include_fields, stride_x=stride_x, round_digits=round_digits)
            for e in sorted(ffs_entries, key=lambda x: x.step_height_requested)
        ]

    return {
        "schema_version": "1.0",
        "reynolds": float(ref_case.reynolds),
        "top_bc": str(ref_meta.get("top_bc", ref_case.north.kind)),
        "inlet_profile": str(ref_meta.get("inlet_profile", "half_poiseuille")),
        "channel_height": float(ref_meta.get("channel_height", ref_case.grid.ly)),
        "controls": {
            "geometry": geometries,
            "step_heights": step_heights,
            "step_heights_by_geometry": {
                g: [round(float(item["step_height"]), 6) for item in items]
                for g, items in cases_map.items()
            },
        },
        "cases": cases_map,
    }


def export_step_sweep_json(bundle: dict[str, object], out_path: str | Path) -> Path:
    """Write a step-sweep bundle as compact UTF-8 JSON for static web hosting."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf-8")
    return path
