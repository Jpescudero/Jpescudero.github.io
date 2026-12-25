/**
 * Multi-step 2D ice accretion orchestrator (`LEWICE`-lite v2):
 *   Laplace -> Droplets -> Messinger -> Geometry Cleanup (x n_steps)
 *
 * Preserves the clean airfoil's `r_le_override` across all layers so `h_stag`
 * and Langmuir–Blodgett remain consistent.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/multistep.py
 */

import { buildAirfoilGeometry, naca4 } from './airfoil.ts';
import { getAirProperties } from './atmosphere.ts';
import { computeDropletImpingement } from './droplets.ts';
import { cleanupIceContour, validateContour } from './geometryCleanup.ts';
import { solveMessinger } from './messinger.ts';
import { solvePotentialFlow } from './panelMethod.ts';
import {
  DEFAULT_ICING_PARAMS,
  type AirfoilGeometry,
  type AirProperties,
  type IcingInputs,
  type IcingStepResult,
  type IcingWorkerPayload,
  type MultiStepResult,
  type RimeDensityModel,
  type StepTiming,
} from './types.ts';

export interface MultiStepOptions {
  alpha_deg?: number;
  v_inf?: number;
  mvd_um?: number;
  lwc_g_m3?: number;
  time_total_s?: number;
  n_steps?: number;
  ks_m?: number;
  smooth_passes?: number;
  smooth_weight?: number;
  transition_neighbors?: number;
  n_panels?: number;
  le_cluster_factor?: number;
  te_cluster_factor?: number;
  max_neighbor_ratio?: number;
  n_display_rays?: number;
  n_beta_rays?: number;
  bisect_steps?: number;
  max_cond_number?: number;
  rime_density_model?: RimeDensityModel;
}

/** Run the coupled multi-step icing simulation loop. */
export function runMultistepIcing(
  foil: AirfoilGeometry,
  air: AirProperties,
  opts: MultiStepOptions = {}
): MultiStepResult {
  const alpha_deg = opts.alpha_deg ?? 0.0;
  const v_inf = opts.v_inf ?? 80.0;
  const mvd_um = opts.mvd_um ?? 25.0;
  const lwc_g_m3 = opts.lwc_g_m3 ?? 1.0;
  const time_total_s = opts.time_total_s ?? 360.0;
  const n_steps = opts.n_steps ?? 4;
  const ks_m = opts.ks_m ?? DEFAULT_ICING_PARAMS.ks_m;
  const smooth_passes = opts.smooth_passes ?? DEFAULT_ICING_PARAMS.smooth_passes;
  const smooth_weight = opts.smooth_weight ?? DEFAULT_ICING_PARAMS.smooth_weight;
  const transition_neighbors =
    opts.transition_neighbors ?? DEFAULT_ICING_PARAMS.transition_neighbors;
  const target_panels = opts.n_panels ?? foil.n_panels;
  const le_cluster_factor = opts.le_cluster_factor ?? DEFAULT_ICING_PARAMS.le_cluster_factor;
  const te_cluster_factor = opts.te_cluster_factor ?? DEFAULT_ICING_PARAMS.te_cluster_factor;
  const max_neighbor_ratio = opts.max_neighbor_ratio ?? DEFAULT_ICING_PARAMS.max_neighbor_ratio;
  const n_display_rays = opts.n_display_rays ?? DEFAULT_ICING_PARAMS.n_display_rays;
  const n_beta_rays = opts.n_beta_rays ?? DEFAULT_ICING_PARAMS.n_beta_rays;
  const bisect_steps = opts.bisect_steps ?? DEFAULT_ICING_PARAMS.bisect_steps;
  const max_cond_number = opts.max_cond_number ?? 1.0e8;
  const rime_density_model =
    opts.rime_density_model ?? DEFAULT_ICING_PARAMS.rime_density_model;

  if (!Number.isInteger(n_steps) || n_steps < 1) {
    throw new Error(`n_steps debe ser un entero >= 1 (recibido: ${n_steps}).`);
  }
  if (time_total_s < 0.0) throw new Error('time_total_s debe ser no negativo.');
  if (v_inf <= 0.0) throw new Error('v_inf debe ser estrictamente positiva.');
  if (ks_m < 0.0) throw new Error('ks_m debe ser no negativa.');

  const dt_s = time_total_s / n_steps;
  const val0 = validateContour(foil.x, foil.y);
  const contours: Array<{ step: number; x: Float64Array; y: Float64Array }> = [
    { step: 0, x: foil.x.slice(), y: foil.y.slice() },
  ];
  const geometries: AirfoilGeometry[] = [foil];
  const validations = [val0];
  const steps: IcingStepResult[] = [];
  const impHist: Array<[number, number]> = [];
  const betaHist: Array<{ s_rel: Float64Array; beta: Float64Array }> = [];
  const nHist: Array<{ s_rel: Float64Array; n_freeze: Float64Array }> = [];
  const condHist: number[] = [];

  let totLap = 0.0;
  let totDrop = 0.0;
  let totMess = 0.0;
  let totClean = 0.0;
  let totMass = 0.0;
  let maxCond = 0.0;

  let currentFoil = foil;
  for (let k = 1; k <= n_steps; k++) {
    const tStart = (k - 1) * dt_s;
    const tEnd = k * dt_s;

    // 1. Potential flow (Laplace)
    let t0 = performance.now();
    const flow = solvePotentialFlow(currentFoil, alpha_deg, v_inf);
    const tLap = performance.now() - t0;

    const condK = flow.cond_number;
    if (!Number.isFinite(condK) || condK > max_cond_number) {
      throw new Error(
        `Paso ${k}/${n_steps}: número de condición de Laplace fuera de límite (${condK.toExponential(3)} > ${max_cond_number.toExponential(3)}).`
      );
    }

    // 2. Droplet trajectories & beta(s)
    t0 = performance.now();
    const drops = computeDropletImpingement(
      flow,
      air,
      mvd_um,
      lwc_g_m3,
      n_display_rays,
      n_beta_rays,
      bisect_steps
    );
    const tDrop = performance.now() - t0;

    // 3. Rough thermal boundary layer & 1D Messinger balance
    t0 = performance.now();
    const mess = solveMessinger(
      flow,
      drops,
      air,
      dt_s,
      ks_m,
      smooth_passes,
      rime_density_model
    );
    const tMess = performance.now() - t0;

    const deK = mess.thickness_m.slice();
    let frozenMassK = 0.0;
    for (let i = 0; i < mess.ds.length; i++) {
      frozenMassK += mess.n_freeze[i] * mess.m_in[i] * mess.ds[i];
    }
    frozenMassK *= dt_s;

    // 4. Deterministic geometry cleanup & repaneling
    t0 = performance.now();
    const cleanup = cleanupIceContour(
      currentFoil.x,
      currentFoil.y,
      deK,
      target_panels,
      smooth_passes,
      smooth_weight,
      transition_neighbors,
      0.15,
      le_cluster_factor,
      te_cluster_factor,
      max_neighbor_ratio
    );
    const valK = cleanup.validation;
    if (!valK.is_valid) {
      throw new Error(
        `Paso ${k}/${n_steps}: el contorno tras geometry_cleanup no es válido: ${valK.issues.join('; ')}`
      );
    }
    const nextFoil = buildAirfoilGeometry(
      cleanup.x,
      cleanup.y,
      foil.name,
      foil.chord,
      foil.r_le
    );
    const tClean = performance.now() - t0;

    const timing: StepTiming = {
      t_laplace_ms: tLap,
      t_droplets_ms: tDrop,
      t_messinger_ms: tMess,
      t_cleanup_ms: tClean,
      t_total_ms: tLap + tDrop + tMess + tClean,
    };
    const impLimits: [number, number] = [drops.s_lower, drops.s_upper];

    steps.push({
      step: k,
      t_start_s: tStart,
      t_end_s: tEnd,
      dt_s,
      foil_in: currentFoil,
      flow,
      droplets: drops,
      messinger: mess,
      cond_number: condK,
      impingement_limits: impLimits,
      de_panel_m: deK,
      cleanup,
      validation: valK,
      timing,
      frozen_mass_kg_m: frozenMassK,
    });

    contours.push({ step: k, x: cleanup.x.slice(), y: cleanup.y.slice() });
    geometries.push(nextFoil);
    validations.push(valK);
    impHist.push(impLimits);
    betaHist.push({ s_rel: drops.s_rel.slice(), beta: drops.beta.slice() });
    nHist.push({ s_rel: mess.s_rel.slice(), n_freeze: mess.n_freeze.slice() });
    condHist.push(condK);

    totLap += tLap;
    totDrop += tDrop;
    totMess += tMess;
    totClean += tClean;
    totMass += frozenMassK;
    if (condK > maxCond) maxCond = condK;
    currentFoil = nextFoil;
  }

  const last = steps[steps.length - 1];
  return {
    base_foil: foil,
    air,
    alpha_deg,
    v_inf,
    mvd_um,
    lwc_g_m3,
    time_total_s,
    dt_s,
    n_steps,
    ks_m,
    contours,
    geometries,
    steps,
    impingement_limits_history: impHist,
    beta_history: betaHist,
    n_freeze_history: nHist,
    cond_numbers: condHist,
    validations,
    total_timing: {
      t_laplace_ms: totLap,
      t_droplets_ms: totDrop,
      t_messinger_ms: totMess,
      t_cleanup_ms: totClean,
      t_total_ms: totLap + totDrop + totMess + totClean,
    },
    total_frozen_mass_kg_m: totMass,
    max_cond_number: maxCond,
    final_foil: geometries[geometries.length - 1],
    final_flow: last.flow,
    final_droplets: last.droplets,
    final_messinger: last.messinger,
    rime_density_model,
  };
}

/** Convenience entry point taking `IcingInputs` (and optional custom Selig airfoil). */
export function runIcingFromInputs(
  inputs: IcingInputs,
  customFoil?: AirfoilGeometry
): MultiStepResult {
  const foil =
    customFoil ?? naca4(inputs.airfoil, inputs.n_panels, inputs.chord_m);
  const air = getAirProperties(inputs.altitude_m, inputs.oat_c);
  return runMultistepIcing(foil, air, {
    alpha_deg: inputs.alpha_deg,
    v_inf: inputs.v_inf_m_s,
    mvd_um: inputs.mvd_um,
    lwc_g_m3: inputs.lwc_g_m3,
    time_total_s: inputs.time_total_s,
    n_steps: inputs.n_steps,
    ks_m: inputs.ks_m,
    smooth_passes: inputs.smooth_passes,
    smooth_weight: inputs.smooth_weight,
    transition_neighbors: inputs.transition_neighbors,
    n_panels: inputs.n_panels,
    le_cluster_factor: inputs.le_cluster_factor,
    te_cluster_factor: inputs.te_cluster_factor,
    max_neighbor_ratio: inputs.max_neighbor_ratio,
    n_display_rays: inputs.n_display_rays,
    n_beta_rays: inputs.n_beta_rays,
    bisect_steps: inputs.bisect_steps,
    rime_density_model: inputs.rime_density_model,
  });
}

/** Pack a `MultiStepResult` into a structured-clone / transferable worker payload. */
export function packIcingPayload(ms: MultiStepResult): IcingWorkerPayload {
  const flow = ms.final_flow;
  const drops = ms.final_droplets;
  const mess = ms.final_messinger;
  const first = ms.steps[0];
  const M = mess.thickness_m.length;

  let cpMin = Infinity;
  let betaMax = 0.0;
  let maxThickMm = 0.0;
  const thicknessMm = new Float64Array(M);
  for (let i = 0; i < M; i++) {
    if (flow.cp[i] < cpMin) cpMin = flow.cp[i];
    if (drops.beta[i] > betaMax) betaMax = drops.beta[i];
    const tm = mess.thickness_m[i] * 1000.0;
    thicknessMm[i] = tm;
    if (tm > maxThickMm) maxThickMm = tm;
  }

  let clipCount = 0;
  for (const st of ms.steps) clipCount += st.cleanup.n_loops_clipped;

  let firstDists: IcingWorkerPayload['first_step_distributions'];
  if (ms.steps.length > 1) {
    const fM = first.messinger.thickness_m.length;
    const fThickMm = new Float64Array(fM);
    for (let i = 0; i < fM; i++) fThickMm[i] = first.messinger.thickness_m[i] * 1000.0;
    firstDists = {
      s: first.messinger.s_rel,
      beta: first.droplets.beta,
      n_freeze: first.messinger.n_freeze,
      thickness_mm: fThickMm,
      hc: first.messinger.h_c,
      q_ips_kw_m2: first.messinger.q_ips_kw_m2,
    };
  }

  return {
    summary: {
      cl: flow.cl,
      cp_min: cpMin,
      s_stag: flow.s_stag,
      s_lower: drops.s_lower,
      s_upper: drops.s_upper,
      beta_max: betaMax,
      n_stag: mess.n_stag,
      regime: mess.regime,
      max_thickness_mm: maxThickMm,
      total_frozen_mass_kg_m: ms.total_frozen_mass_kg_m,
      p_ips_total_kw_m: mess.p_ips_total_kw_m,
      max_cond_number: ms.max_cond_number,
      clip_count: clipCount,
      t_rec_lam_c: mess.t_rec_lam_c,
      mach: ms.v_inf / ms.air.a_sound,
    },
    distributions: {
      s: mess.s_rel,
      x: mess.x,
      y: mess.y,
      ue: flow.ue,
      cp: flow.cp,
      beta: drops.beta,
      hc: mess.h_c,
      n_freeze: mess.n_freeze,
      thickness_mm: thicknessMm,
      q_ips_kw_m2: mess.q_ips_kw_m2,
    },
    first_step_distributions: firstDists,
    contours: ms.contours,
    impingement_limits: ms.impingement_limits_history,
    cond_numbers: ms.cond_numbers,
    trajectories: drops.trajectories,
    limit_upper_traj: drops.limit_upper_traj,
    limit_lower_traj: drops.limit_lower_traj,
    m_runback: mess.m_runback,
    h_c_smooth: mess.h_c_smooth,
    turb_mask: mess.turb_mask,
    s_tr_upper: mess.s_tr_upper,
    s_tr_lower: mess.s_tr_lower,
    x_stag: flow.x_stag,
    y_stag: flow.y_stag,
    x_upper: drops.x_upper,
    y_upper: drops.y_upper,
    x_lower: drops.x_lower,
    y_lower: drops.y_lower,
    beta0_lb: drops.beta0_lb,
    beta_stag: drops.beta_stag,
    t_rec_turb_c: mess.t_rec_turb_c,
    rime_density_model: mess.rime_density_model,
    rho_rime_kg_m3: mess.rho_rime_kg_m3,
    air: ms.air,
    timing: ms.total_timing,
  };
}
