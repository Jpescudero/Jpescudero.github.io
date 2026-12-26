/**
 * Core types for the 2D Incompressible MAC (Marker-and-Cell) Finite-Difference Engine.
 * Faithful TypeScript port of `Jpescudero/Lid-Driven-Cavity` (`src/fdm_flow/`).
 */

export type CaseKind = 'cavity' | 'bfs' | 'ffs' | 'channel';
export type FlowRegime = 'laminar' | 'turbulent';
export type AdvectionScheme = 'central' | 'upwind1' | 'quick' | 'hybrid';
export type BoundaryKind = 'wall' | 'inlet' | 'outlet' | 'slip';
export type TopBoundaryKind = 'wall' | 'slip';
export type InletProfileKind = 'poiseuille' | 'half_poiseuille';
export type WallSide = 'west' | 'east' | 'south' | 'north';
export type TurbulentClosureKind = 'smagorinsky' | 'prandtl' | 'hybrid_algebraic';

export interface BoundaryCondition {
  kind: BoundaryKind;
  u: number | Float64Array;
  v: number | Float64Array;
}

export interface MACGrid {
  nx: number;
  ny: number;
  lx: number;
  ly: number;
  dx: number;
  dy: number;
  xc: Float64Array;
  yc: Float64Array;
  xu: Float64Array;
  yu: Float64Array;
  xv: Float64Array;
  yv: Float64Array;
  /** Shape (ny, nx), row-major (j * nx + i): 1 = solid, 0 = fluid */
  solidMask: Uint8Array;
  /** Shape (ny, nx), row-major (j * nx + i): 1 = fluid, 0 = solid */
  fluidMask: Uint8Array;
  hasSolid: boolean;
  /** Shape (ny, nx + 1), row-major (j * (nx + 1) + i): 1 = active interior face */
  uActive: Uint8Array;
  /** Shape (ny + 1, nx), row-major (j * nx + i): 1 = active interior face */
  vActive: Uint8Array;
}

export interface CaseMetadata {
  benchmark: string;
  reDefinition: string;
  expansionRatio?: number;
  contractionRatio?: number;
  stepHeight?: number;
  stepHeightRequested?: number;
  channelHeight?: number;
  channelLength?: number;
  xStep?: number;
  jStep?: number;
  iStep?: number;
  meanInletVelocity?: number;
  topBc?: TopBoundaryKind;
  inletProfile?: InletProfileKind;
}

export interface CaseSpec {
  kind: CaseKind;
  name: string;
  grid: MACGrid;
  reynolds: number;
  west: BoundaryCondition;
  east: BoundaryCondition;
  south: BoundaryCondition;
  north: BoundaryCondition;
  hasOutlet: boolean;
  referenceVelocity: number;
  referenceLength: number;
  metadata: CaseMetadata;
}

export type EddyViscosityFn = (
  grid: MACGrid,
  u: Float64Array,
  v: Float64Array,
  nuLaminar: number,
  outNuT: Float64Array
) => void;

export interface SolverConfig {
  advection?: AdvectionScheme;
  cfl?: number;
  dt?: number;
  theta?: number;
  maxSteps?: number;
  tol?: number;
  checkEvery?: number;
  minSteps?: number;
  useCoarseInit?: boolean;
  eddyViscosity?: EddyViscosityFn | null;
  onProgress?: (snapshot: ProgressSnapshot) => boolean | void;
  progressIntervalMs?: number;
}

export interface FlowState {
  nx: number;
  ny: number;
  u: Float64Array;
  v: Float64Array;
  p: Float64Array;
}

export interface ProgressSnapshot {
  u: Float64Array;
  v: Float64Array;
  p: Float64Array;
  nuEff: Float64Array;
  steps: number;
  residualLinf: number;
  maxDiv: number;
  isCoarsePreview: boolean;
  elapsedMs: number;
}

export interface FlowResult {
  caseSpec: CaseSpec;
  /** Staggered horizontal velocity (ny, nx + 1) */
  u: Float64Array;
  /** Staggered vertical velocity (ny + 1, nx) */
  v: Float64Array;
  /** Cell-centered pressure (ny, nx) */
  p: Float64Array;
  /** Cell-centered effective viscosity nu + nu_t (ny, nx) */
  nuEff: Float64Array;
  converged: boolean;
  steps: number;
  timeReached: number;
  dt: number;
  residualL2: number;
  residualLinf: number;
  maxDiv: number;
  peCellMax: number;
  cflMax: number;
  wallTimeMs: number;
}

export interface BoundaryLayerMetrics {
  delta99: number;
  deltaStar: number;
  theta: number;
  shapeFactor: number;
  tauW: number;
  cf: number;
  uEdge: number;
  nodesInDelta99: number;
  resolved: boolean;
}

export interface VortexCenter {
  x: number;
  y: number;
  psiMin: number;
}

export interface WallCurve {
  x: Float64Array;
  cf: Float64Array;
  cp: Float64Array;
}

export interface FdmStepSweepPoint {
  cacheKey: string;
  kind: 'bfs' | 'ffs';
  reynolds: number;
  regime: FlowRegime;
  topBc: TopBoundaryKind;
  stepHeight: number;
  ratio: number;
  x1OverH: number | null;
  x1OverStep: number | null;
  pressureDrop: number;
  uMax: number;
  xSepUpstreamOverStep: number | null;
  yReattachStepOverStep: number | null;
  xReattachTopOverStep: number | null;
}

export interface FdmDiagnosticsPayload {
  kind: CaseKind;
  regime: FlowRegime;
  topBc: TopBoundaryKind;
  inletProfile?: InletProfileKind;
  closureLabel: string;
  reynolds: number;
  nx: number;
  ny: number;
  lx: number;
  ly: number;
  dx: number;
  dy: number;
  xc: Float64Array;
  yc: Float64Array;
  solidMask: Uint8Array;
  /** Staggered u (ny, nx + 1) for exact centerline/profile sampling & particle advection */
  u: Float64Array;
  /** Staggered v (ny + 1, nx) */
  v: Float64Array;
  /** Cell-centered velocity & scalar fields (ny, nx) */
  uc: Float64Array;
  vc: Float64Array;
  speed: Float64Array;
  p: Float64Array;
  nuRatio: Float64Array;
  /** Corner vorticity (ny - 1, nx - 1) */
  vorticity: Float64Array;
  /** Corner streamfunction (ny + 1, nx + 1) */
  psi: Float64Array;
  psiMin: number;
  psiMax: number;
  speedMax: number;
  pMin: number;
  pMax: number;
  vortMaxAbs: number;
  nuRatioMax: number;
  /** Solver health */
  converged: boolean;
  isPreview: boolean;
  steps: number;
  residualLinf: number;
  maxDiv: number;
  wallTimeMs: number;
  /** Extracted curves & case-specific metrics */
  primaryWall: WallCurve;
  secondaryWall?: WallCurve;
  stepTopWall?: WallCurve;
  centerlineU?: { y: Float64Array; u: Float64Array };
  centerlineV?: { x: Float64Array; v: Float64Array };
  outletProfile?: { y: Float64Array; u: Float64Array; uAnalytical: Float64Array };
  cavityMetrics?: {
    vortex: VortexCenter;
    lidBL: BoundaryLayerMetrics;
    bottomBL: BoundaryLayerMetrics;
    ghiaRmseU: number | null;
    ghiaRmseV: number | null;
    ghiaRefRe: number | null;
  };
  bfsMetrics?: {
    x1OverH: number | null;
    x1OverStep: number | null;
    x2OverH: number | null;
    x3OverH: number | null;
    erturkRef: number | null;
    pressureDrop: number;
    uMax: number;
    psiMin: number;
    cfOutletTheory: number;
    massErrorRel: number;
    outletPoiseuilleRmse: number;
    stepHeight: number;
    expansionRatio: number;
    xStep: number;
    topBc: TopBoundaryKind;
    inletProfile: InletProfileKind;
  };
  ffsMetrics?: {
    xSepUpstreamOverStep: number | null;
    yReattachStepOverStep: number | null;
    xReattachTopOverStep: number | null;
    pressureDrop: number;
    uMax: number;
    psiMin: number;
    psiMinUpstream: number;
    psiMinTop: number;
    cfOutletTheory: number;
    massErrorRel: number;
    outletPoiseuilleRmse: number;
    stepHeight: number;
    contractionRatio: number;
    xStep: number;
    topBc: TopBoundaryKind;
    inletProfile: InletProfileKind;
  };
}
