/**
 * TypeScript contracts for the live Pyodide-backed BFS / FFS step-height sweep
 * matching `fdm_flow.sweeps.build_step_sweep_bundle` (`schema_version: "1.0"`).
 */

export type StepGeometry = 'backward_facing_step' | 'forward_facing_step';
export type StepTopBc = 'slip' | 'wall';
export type StepMeshQuality = 'fast' | 'fine';
export type StepFieldVariable = 'speed' | 'pressure' | 'omega';

export type PyodideStage =
  | 'idle'
  | 'loading_runtime'
  | 'loading_packages'
  | 'loading_solver'
  | 'solving'
  | 'ready'
  | 'cached'
  | 'error';

export interface StepSolveParams {
  geometry: StepGeometry;
  reynolds: number;
  stepHeight: number;
  topBc: StepTopBc;
  quality: StepMeshQuality;
}

export interface StepCaseScalars {
  // BFS-specific
  x1_over_H?: number | null;
  x1_over_h?: number | null;
  x2_over_H?: number | null;
  x3_over_H?: number | null;
  // FFS-specific
  x_sep_upstream_over_h?: number | null;
  x_sep_upstream_over_H?: number | null;
  y_reattach_step_over_h?: number | null;
  y_reattach_step_over_H?: number | null;
  x_reattach_top_over_h?: number | null;
  x_reattach_top_over_H?: number | null;
  psi_min_upstream?: number;
  psi_min_top?: number;
  // Shared
  pressure_drop: number;
  u_max: number;
  psi_min: number;
  cf_outlet_theory: number;
  q_in: number;
  q_out: number;
  mass_error_rel: number;
  outlet_poiseuille_rmse: number;
}

export interface StepCaseDiagnostics {
  residual_l2: number;
  residual_linf: number;
  max_div: number;
  pe_cell_max: number;
  cfl_max: number;
  wall_time_s: number;
  time_per_step_ms: number;
  converged: boolean;
  steps: number;
  dt: number;
  time_reached: number;
}

export interface StepCaseWallCf {
  x_south: number[];
  cf_south: number[];
  x_top?: number[];
  cf_top?: number[];
  x_north?: number[];
  cf_north?: number[];
}

export interface StepCaseField {
  /** Coordinates relative to step vertical face (`x - x_step`), shape `(nx,)`. */
  x: number[];
  /** Cell-center vertical coordinates `[0, H]`, shape `(ny,)`. */
  y: number[];
  u: number[][];
  v: number[][];
  p: number[][];
  psi: number[][];
  omega: number[][];
  solid: number[][];
}

export interface StepCaseEntry {
  step_height: number;
  step_height_requested: number;
  x_step: number;
  i_step: number;
  j_step: number;
  lx: number;
  ly: number;
  nx: number;
  ny: number;
  ratio_name: 'expansion_ratio' | 'contraction_ratio';
  ratio: number;
  metadata: Record<string, number | string>;
  scalars: StepCaseScalars;
  diagnostics: StepCaseDiagnostics;
  wall_cf: StepCaseWallCf;
  field: StepCaseField;
}

export interface StepSweepBundle {
  schema_version: '1.0';
  reynolds: number;
  top_bc: StepTopBc;
  inlet_profile: 'poiseuille' | 'half_poiseuille';
  channel_height: number;
  controls: {
    geometry: StepGeometry[];
    step_heights: number[];
    step_heights_by_geometry: Partial<Record<StepGeometry, number[]>>;
  };
  cases: Partial<Record<StepGeometry, StepCaseEntry[]>>;
}

export interface StepTrendPoint {
  cacheKey: string;
  geometry: StepGeometry;
  reynolds: number;
  topBc: StepTopBc;
  quality: StepMeshQuality;
  stepHeight: number;
  ratio: number;
  // BFS
  x1OverH: number | null;
  x1Overh: number | null;
  // FFS
  pressureDrop: number;
  uMax: number;
  xSepUpstreamOverh: number | null;
  xReattachTopOverh: number | null;
}

export type StepWorkerRequest = {
  type: 'solve';
  requestId: number;
  baseUrl: string;
  params: StepSolveParams;
};

export type StepWorkerResponse =
  | {
      type: 'stage';
      requestId: number;
      stage: Exclude<PyodideStage, 'idle' | 'ready' | 'cached' | 'error'>;
      message: string;
      pyodideVersion?: string;
    }
  | {
      type: 'result';
      requestId: number;
      bundle: StepSweepBundle;
      entry: StepCaseEntry;
      params: StepSolveParams;
      totalMs: number;
      pyodideVersion: string;
    }
  | {
      type: 'error';
      requestId: number;
      errorKind: 'cfl_divergence' | 'runtime' | 'load';
      message: string;
    };

export function makeStepCacheKey(p: StepSolveParams): string {
  return [
    p.geometry,
    Math.round(p.reynolds),
    p.stepHeight.toFixed(2),
    p.topBc,
    p.quality,
  ].join('|');
}

export function extractTrendPoint(
  params: StepSolveParams,
  entry: StepCaseEntry
): StepTrendPoint {
  return {
    cacheKey: makeStepCacheKey(params),
    geometry: params.geometry,
    reynolds: params.reynolds,
    topBc: params.topBc,
    quality: params.quality,
    stepHeight: entry.step_height,
    ratio: entry.ratio,
    x1OverH: entry.scalars.x1_over_H ?? null,
    x1Overh: entry.scalars.x1_over_h ?? null,
    pressureDrop: entry.scalars.pressure_drop,
    uMax: entry.scalars.u_max,
    xSepUpstreamOverh: entry.scalars.x_sep_upstream_over_h ?? null,
    xReattachTopOverh: entry.scalars.x_reattach_top_over_h ?? null,
  };
}
