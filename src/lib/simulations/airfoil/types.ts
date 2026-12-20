/**
 * Pure TypeScript contracts for the 2D coupled inviscid–viscous airfoil solver
 * (port of Krzysztof Fidkowski's MIT-licensed `mfoil`), compatible with
 * `Jpescudero/Xfoil_Matlab/web_contract/contract_spec.md` (Phase 1).
 *
 * Strictly zero-DOM so the engine can run in browsers, Web Workers, Node tests,
 * and be reused directly by future icing / IPS modules.
 */

export type RepanelMode = 'curvature' | 'cosine';

export type AirfoilSpec =
  | {
      type: 'naca';
      /** 4-digit (e.g. "4412") or 5-digit (e.g. "23012") NACA designation */
      code: string;
    }
  | {
      type: 'dat_text';
      name?: string;
      format?: 'selig' | 'lednicer' | 'auto';
      source_file?: string;
      text: string;
      repanel?: RepanelMode;
    }
  | {
      type: 'coordinates';
      name?: string;
      x: number[];
      y: number[];
      repanel?: RepanelMode;
    };

export interface ForcedTransitionSpec {
  /** Forced trip location x_tr/c on the upper (suction) surface, in (0, 1]. null = free e^N. */
  upper?: number | null;
  /** Forced trip location x_tr/c on the lower (pressure) surface, in (0, 1]. null = free e^N. */
  lower?: number | null;
}

export interface AirfoilSolveInput {
  airfoil: AirfoilSpec;
  /** Angle of attack in degrees */
  alpha_deg: number;
  /** Chord-based Reynolds number (required if viscous !== false) */
  Re?: number | null;
  /** Freestream Mach number (Kármán–Tsien compressibility correction) */
  Ma?: number;
  /** Critical e^N amplification factor for free transition (default 9.0) */
  ncrit?: number;
  /** Number of surface panels (N = npanel + 1 nodes, default 199) */
  npanel?: number;
  /** Enable coupled viscous boundary layer (default true) */
  viscous?: boolean;
  /** Max coupled Newton iterations (default 80) */
  max_iter?: number;
  /** Optional forced transition trip locations (x/c) */
  forced_transition?: ForcedTransitionSpec;
  /** Override repaneling strategy for custom .dat / coordinate airfoils */
  repanel?: RepanelMode;
}

export type BoundaryLayerRegime = 'laminar' | 'turbulent';

export interface AirfoilSurfaceData {
  /** Arc-length distance s from stagnation point (normalized by c = 1) */
  s: number[];
  /** Chordwise coordinate x/c */
  x: number[];
  /** Normal coordinate y/c */
  y: number[];
  /** Viscous pressure coefficient Cp */
  Cp: number[];
  /** Inviscid pressure coefficient Cp_inviscid */
  Cp_inviscid: number[];
  /** Boundary-layer edge velocity Ue / V_inf */
  Ue: number[];
  /** Displacement thickness delta* / c */
  delta_star: number[];
  /** Momentum thickness theta / c */
  theta: number[];
  /** Local skin-friction coefficient Cf (freestream-referenced) */
  Cf: number[];
  /** Total shape factor H = delta* / theta */
  H: number[];
  /** Kinematic shape factor Hk */
  Hk: number[];
  /** Momentum-thickness Reynolds number Re_theta */
  Re_theta: number[];
  /** Station regime ("laminar" or "turbulent") */
  regime: BoundaryLayerRegime[];
}

export interface AirfoilScalars {
  CL: number;
  CD: number;
  CD_f: number;
  CD_p: number;
  Cm: number;
  x_tr_top: number | null;
  x_tr_bot: number | null;
}

export interface AirfoilGeometryOutput {
  name: string;
  n_nodes: number;
  x: number[];
  y: number[];
  /** Leading-edge stagnation coordinate (x/c, y/c) */
  x_stag?: number;
  y_stag?: number;
}

export interface AirfoilWakeData {
  x: number[];
  y: number[];
  delta_star: number[];
}

export type AeroAlertSeverity = 'info' | 'warning' | 'critical';

export interface AeroAlert {
  code:
    | 'lsb_upper'
    | 'lsb_lower'
    | 'm_crit_near'
    | 'm_crit_exceeded'
    | 'te_separation_upper'
    | 'te_separation_lower'
    | 'non_converged'
    | 'geometry_warning';
  severity: AeroAlertSeverity;
  title: string;
  detail: string;
}

export interface AirfoilSolveResult {
  converged: boolean;
  residual_norm: number | null;
  iterations: number;
  /** Optional diagnostic string when unconverged or fallback used */
  message?: string;
  scalars: AirfoilScalars;
  geometry: AirfoilGeometryOutput;
  surfaces: {
    upper: AirfoilSurfaceData;
    lower: AirfoilSurfaceData;
  };
  wake?: AirfoilWakeData;
  /** Critical Mach number estimate from min(Cp) & Kármán–Tsien scaling */
  mach_crit?: number | null;
  /** Critical pressure coefficient Cp*(Ma) at current freestream Mach */
  cp_crit?: number | null;
  /** Minimum viscous Cp on the airfoil */
  cp_min?: number | null;
  /** Actionable physical/numerical diagnostics */
  alerts: AeroAlert[];
  /** Alpha echoed back for polar sweeps */
  alpha_deg?: number;
  /** Whether viscous coupling was active */
  viscous?: boolean;
  /** Whether transition was forced on upper/lower */
  transition_forced?: { upper: boolean; lower: boolean };
  /** Effective panel count used */
  npanel?: number;
  /** Repanel mode used */
  repanel_mode?: RepanelMode;
}

export interface PolarPoint {
  alpha_deg: number;
  converged: boolean;
  residual_norm: number | null;
  CL: number;
  CD: number;
  CD_f: number;
  CD_p: number;
  Cm: number;
  LD: number;
  x_tr_top: number | null;
  x_tr_bot: number | null;
}

export interface PolarSweepRequest {
  airfoil: AirfoilSpec;
  alphas_deg: number[];
  Re: number;
  Ma?: number;
  ncrit?: number;
  npanel?: number;
  forced_transition?: ForcedTransitionSpec;
  repanel?: RepanelMode;
}
