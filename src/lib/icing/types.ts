/**
 * Shared TypeScript types for the 2D airfoil icing & accretion engine.
 * Contract source: Jpescudero/ice-simulator/web_contract/PORTING_SPEC.md
 */

export type Naca4Code = string; // e.g. "0012", "2412"

export type IcingRegime = 'Sin congelación' | 'Glaze' | 'Mixto' | 'Rime';

export type RimeDensityModel = 'macklin' | 'fixed';

export interface IcingInputs {
  airfoil: Naca4Code;
  chord_m: number;            // default 0.533
  altitude_m: number;         // default 0.0 (clamped [0, 20000])
  alpha_deg: number;          // degrees
  v_inf_m_s: number;          // m/s (> 0)
  oat_c: number;              // °C (clamped [-75, 50])
  lwc_g_m3: number;           // g/m³
  mvd_um: number;             // µm
  time_total_s: number;       // s (>= 0)
  n_steps: number;            // integer >= 1 (1 live drag, 4 worker release)
  ks_m: number;               // default 0.5e-3 m
  n_panels: number;           // default 100 (forced even for exact LE node)
  n_display_rays: number;     // default 31 (forced odd)
  n_beta_rays: number;        // default 45 (forced odd, >= 11)
  bisect_steps: number;       // default 8
  smooth_passes: number;      // default 2
  smooth_weight: number;      // default 0.30
  transition_neighbors: number; // default 2
  le_cluster_factor: number;  // default 0.22
  te_cluster_factor: number;  // default 0.65
  max_neighbor_ratio: number; // default 1.25
  rime_density_model: RimeDensityModel; // default "macklin"
}

export const DEFAULT_ICING_PARAMS: Readonly<
  Pick<
    IcingInputs,
    | 'altitude_m'
    | 'ks_m'
    | 'n_panels'
    | 'n_display_rays'
    | 'n_beta_rays'
    | 'bisect_steps'
    | 'smooth_passes'
    | 'smooth_weight'
    | 'transition_neighbors'
    | 'le_cluster_factor'
    | 'te_cluster_factor'
    | 'max_neighbor_ratio'
    | 'rime_density_model'
  >
> = {
  altitude_m: 0.0,
  ks_m: 0.5e-3,
  n_panels: 100,
  n_display_rays: 31,
  n_beta_rays: 45,
  bisect_steps: 8,
  smooth_passes: 2,
  smooth_weight: 0.3,
  transition_neighbors: 2,
  le_cluster_factor: 0.22,
  te_cluster_factor: 0.65,
  max_neighbor_ratio: 1.25,
  rime_density_model: 'macklin',
};

export interface AirProperties {
  altitude_m: number;
  oat_c: number;
  T_k: number;
  T_isa_c: number;
  delta_isa_c: number;
  p: number;       // Pa
  rho_a: number;   // kg/m³
  mu_a: number;    // Pa·s
  k_a: number;     // W/(m·K)
  nu_a: number;    // m²/s
  cp_a: number;    // 1005.0 J/(kg·K)
  Pr: number;      // cp_a * mu_a / k_a
  a_sound: number; // m/s
}

export interface AirfoilGeometry {
  name: string;
  chord: number;
  x: Float64Array;     // Node x [m], length N = M + 1
  y: Float64Array;     // Node y [m], length N = M + 1
  s: Float64Array;     // Cumulative arc length at nodes [m], s[0] = 0
  x_mid: Float64Array; // Panel midpoint x [m], length M
  y_mid: Float64Array; // Panel midpoint y [m], length M
  s_mid: Float64Array; // Arc length at panel midpoints [m], length M
  ds: Float64Array;    // Panel length [m], length M
  tx: Float64Array;    // Unit tangent x, length M
  ty: Float64Array;    // Unit tangent y, length M
  nx: Float64Array;    // Outward unit normal x (-ty), length M
  ny: Float64Array;    // Outward unit normal y (tx), length M
  r_le: number;        // Approximate leading-edge radius [m]
  s_le: number;        // Arc length at leading edge (minimum x) [m]
  n_nodes: number;
  n_panels: number;
}

export interface PotentialFlowResult {
  airfoil: AirfoilGeometry;
  alpha_deg: number;
  v_inf: number;
  q: Float64Array;
  gamma: number;
  ue: Float64Array;
  ue_mag: Float64Array;
  cp: Float64Array;
  s_stag: number;
  x_stag: number;
  y_stag: number;
  cl: number;
  v_inf_x: number;
  v_inf_y: number;
  cond_number: number;
  /** Zero-allocation point velocity evaluation (u, v) in global frame. */
  getVelocityInto(x: number, y: number, out: Float64Array): void;
  /** Convenience point velocity evaluation returning [u, v]. */
  getVelocity(x: number, y: number): [number, number];
}

export interface DropletTrajectory {
  xs: Float64Array;
  ys: Float64Array;
  hit: boolean;
}

export interface DropletResult {
  mvd_um: number;
  lwc_g_m3: number;
  beta: Float64Array;
  s_rel: Float64Array;
  s_upper: number;
  s_lower: number;
  x_upper: number;
  y_upper: number;
  x_lower: number;
  y_lower: number;
  y0_upper: number;
  y0_lower: number;
  beta_stag: number;
  beta0_lb: number;
  trajectories: DropletTrajectory[];
  limit_upper_traj: { xs: Float64Array; ys: Float64Array } | null;
  limit_lower_traj: { xs: Float64Array; ys: Float64Array } | null;
  hit_s_rel: Float64Array;
  hit_y0: Float64Array;
}

export interface BranchHeatBalance {
  q_conv: number;
  q_evap: number;
  q_sens: number;
  q_kin: number;
  q_latent_max: number;
  q_net_cool: number;
  freezing_fraction: number;
}

export interface MessingerResult {
  s_rel: Float64Array;
  s_over_c: Float64Array;
  x: Float64Array;
  y: Float64Array;
  ds: Float64Array;
  beta: Float64Array;
  m_imp: Float64Array;
  m_in: Float64Array;
  m_runback: Float64Array;
  h_c: Float64Array;
  h_c_smooth: Float64Array;
  turb_mask: Uint8Array;
  s_tr_upper: number | null;
  s_tr_lower: number | null;
  n_freeze: Float64Array;
  rho_ice: Float64Array;
  thickness_m: Float64Array;
  q_conv: Float64Array;
  q_evap: Float64Array;
  q_sens: Float64Array;
  q_kin: Float64Array;
  q_ips_kw_m2: Float64Array;
  p_ips_total_kw_m: number;
  regime: IcingRegime;
  n_stag: number;
  exposure_s: number;
  ks_m: number;
  t_rec_lam_c: number;
  t_rec_turb_c: number;
  stag_balance: BranchHeatBalance;
  x_ice: Float64Array;
  y_ice: Float64Array;
  node_thickness_m: Float64Array;
  rime_density_model: RimeDensityModel;
  rho_rime_kg_m3: number;
}

export interface ContourIntersection {
  i: number;
  j: number;
  x: number;
  y: number;
}

export interface ContourValidationResult {
  is_valid: boolean;
  n_nodes: number;
  n_segments: number;
  signed_area: number;
  orientation: 'cw' | 'ccw' | 'degenerate';
  n_self_intersections: number;
  intersections: ContourIntersection[];
  min_segment_length: number;
  max_segment_length: number;
  n_degenerate_segments: number;
  has_nan_or_inf: boolean;
  max_neighbor_ratio: number;
  issues: string[];
}

export interface CleanupResult {
  x: Float64Array;
  y: Float64Array;
  x_extruded: Float64Array;
  y_extruded: Float64Array;
  x_smoothed: Float64Array;
  y_smoothed: Float64Array;
  x_clipped: Float64Array;
  y_clipped: Float64Array;
  de_node_m: Float64Array;
  n_loops_clipped: number;
  n_intersections_after_extrude: number;
  n_intersections_after_smooth: number;
  n_intersections_after_repanel: number;
  validation: ContourValidationResult;
}

export interface StepTiming {
  t_laplace_ms: number;
  t_droplets_ms: number;
  t_messinger_ms: number;
  t_cleanup_ms: number;
  t_total_ms: number;
}

export interface IcingStepResult {
  step: number;
  t_start_s: number;
  t_end_s: number;
  dt_s: number;
  foil_in: AirfoilGeometry;
  flow: PotentialFlowResult;
  droplets: DropletResult;
  messinger: MessingerResult;
  cond_number: number;
  impingement_limits: [number, number];
  de_panel_m: Float64Array;
  cleanup: CleanupResult;
  validation: ContourValidationResult;
  timing: StepTiming;
  frozen_mass_kg_m: number;
}

export interface MultiStepResult {
  base_foil: AirfoilGeometry;
  air: AirProperties;
  alpha_deg: number;
  v_inf: number;
  mvd_um: number;
  lwc_g_m3: number;
  time_total_s: number;
  dt_s: number;
  n_steps: number;
  ks_m: number;
  contours: Array<{ step: number; x: Float64Array; y: Float64Array }>;
  geometries: AirfoilGeometry[];
  steps: IcingStepResult[];
  impingement_limits_history: Array<[number, number]>;
  beta_history: Array<{ s_rel: Float64Array; beta: Float64Array }>;
  n_freeze_history: Array<{ s_rel: Float64Array; n_freeze: Float64Array }>;
  cond_numbers: number[];
  validations: ContourValidationResult[];
  total_timing: StepTiming;
  total_frozen_mass_kg_m: number;
  max_cond_number: number;
  final_foil: AirfoilGeometry;
  final_flow: PotentialFlowResult;
  final_droplets: DropletResult;
  final_messinger: MessingerResult;
  rime_density_model: RimeDensityModel;
}

export interface IcingSummary {
  cl: number;
  cp_min: number;
  s_stag: number;
  s_lower: number;
  s_upper: number;
  beta_max: number;
  n_stag: number;
  regime: IcingRegime;
  max_thickness_mm: number;
  total_frozen_mass_kg_m: number;
  p_ips_total_kw_m: number;
  max_cond_number: number;
  clip_count: number;
  t_rec_lam_c: number;
  mach: number;
}

export interface IcingDistributions {
  s: Float64Array;
  x: Float64Array;
  y: Float64Array;
  ue: Float64Array;
  cp: Float64Array;
  beta: Float64Array;
  hc: Float64Array;
  n_freeze: Float64Array;
  thickness_mm: Float64Array;
  q_ips_kw_m2: Float64Array;
}

export interface IcingWorkerPayload {
  summary: IcingSummary;
  distributions: IcingDistributions;
  first_step_distributions?: {
    s: Float64Array;
    beta: Float64Array;
    n_freeze: Float64Array;
    thickness_mm: Float64Array;
    hc: Float64Array;
    q_ips_kw_m2: Float64Array;
  };
  contours: Array<{ step: number; x: Float64Array; y: Float64Array }>;
  impingement_limits: Array<[number, number]>;
  cond_numbers: number[];
  trajectories: DropletTrajectory[];
  limit_upper_traj: { xs: Float64Array; ys: Float64Array } | null;
  limit_lower_traj: { xs: Float64Array; ys: Float64Array } | null;
  m_runback: Float64Array;
  h_c_smooth: Float64Array;
  turb_mask: Uint8Array;
  s_tr_upper: number | null;
  s_tr_lower: number | null;
  x_stag: number;
  y_stag: number;
  x_upper: number;
  y_upper: number;
  x_lower: number;
  y_lower: number;
  beta0_lb: number;
  beta_stag: number;
  t_rec_turb_c: number;
  rime_density_model: RimeDensityModel;
  rho_rime_kg_m3: number;
  air: AirProperties;
  timing: StepTiming;
}
