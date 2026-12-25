/**
 * Rough thermal boundary layer h_c(s), chained 1D Messinger mass/energy balance,
 * running-wet anti-icing heat flux q_ips(s), and visual ice extrusion.
 *
 * Explicitly marches each branch outward from stagnation (s = 0):
 *   - Upper surface (s >= 0)
 *   - Lower surface (s < 0)
 *
 * Reference: Jpescudero/ice-simulator/src/icing/messinger.py
 */

import {
  CP_WATER,
  LEWIS_FACTOR,
  L_FUSION,
  L_VAP,
  M_RATIO,
  RHO_ICE_GLAZE,
  RHO_ICE_RIME,
  macklinRimeDensity,
  saturationVaporPressure,
} from './atmosphere.ts';
import type {
  AirfoilGeometry,
  AirProperties,
  BranchHeatBalance,
  DropletResult,
  IcingRegime,
  MessingerResult,
  PotentialFlowResult,
  RimeDensityModel,
} from './types.ts';

function resolveRimeDensity(
  rimeDensityModel: RimeDensityModel,
  mvdUm: number,
  vInf: number,
  tInfC: number
): number {
  if (rimeDensityModel === 'macklin') {
    return macklinRimeDensity(mvdUm, vInf, tInfC);
  }
  if (rimeDensityModel === 'fixed') {
    return RHO_ICE_RIME;
  }
  throw new Error(
    `rime_density_model inválido: ${String(rimeDensityModel)}. Usa 'macklin' o 'fixed'.`
  );
}

function heatTermsAtTs(
  tSC: number,
  tInfC: number,
  tRecC: number,
  hC: number,
  mImp: number,
  vInf: number,
  air: AirProperties,
  isWet: boolean
): [number, number, number, number] {
  const qConv = hC * (tSC - tRecC);
  let qEvap = 0.0;
  if (isWet) {
    const eS = saturationVaporPressure(tSC);
    const eInf = saturationVaporPressure(tInfC);
    qEvap = ((M_RATIO * hC * L_VAP) / (air.cp_a * air.p)) * LEWIS_FACTOR * (eS - eInf);
  }
  const qSens = mImp * CP_WATER * (tSC - tInfC);
  const qKin = 0.5 * mImp * vInf * vInf;
  return [qConv, qEvap, qSens, qKin];
}

function computeBranchHc(
  sAbs: Float64Array,
  ds: Float64Array,
  ue: Float64Array,
  air: AirProperties,
  vInf: number,
  rLe: number,
  ksM: number,
  reKCrit = 600.0
): { h_c: Float64Array; turb: Uint8Array; s_tr: number | null } {
  const n = sAbs.length;
  const h_c = new Float64Array(n);
  const turb = new Uint8Array(n);
  if (n === 0) return { h_c, turb, s_tr: null };

  const dLe = Math.max(2.0 * rLe, 1e-6);
  const reD = Math.max((vInf * dLe) / air.nu_a, 1.0);
  const hStag = 1.14 * Math.sqrt(reD) * Math.pow(air.Pr, 0.4) * (air.k_a / dLe);

  const prCorr = Math.pow(air.Pr / 0.71, 1.0 / 3.0);
  const prT = 0.9;
  let iLam = 0.0;
  let iTurb = 0.0;
  let isTurb = false;
  let sTr: number | null = null;

  for (let i = 0; i < n; i++) {
    const uI = Math.max(Math.abs(ue[i]), 1e-6);
    const dsI = ds[i];
    const sI = Math.max(sAbs[i], 0.5 * dsI);

    if (i === 0) {
      iLam = (Math.pow(uI, 1.87) * sI) / 2.87;
    } else {
      const uPrev = Math.max(Math.abs(ue[i - 1]), 1e-6);
      const step = Math.max(sAbs[i] - sAbs[i - 1], 1e-9);
      iLam += 0.5 * (Math.pow(uPrev, 1.87) + Math.pow(uI, 1.87)) * step;
    }

    const hLamRaw =
      (0.296 * prCorr * air.k_a * Math.pow(uI, 1.435)) /
      Math.sqrt(air.nu_a * Math.max(iLam, 1e-30));
    const ratio = sI / (0.3 * dLe);
    const blend = Math.exp(-(ratio * ratio));
    const hLam = blend * hStag + (1.0 - blend) * hLamRaw;

    const reK = ksM > 0.0 ? (uI * ksM) / air.nu_a : 0.0;
    const reS = (uI * sI) / air.nu_a;
    if (!isTurb && ((ksM > 0.0 && reK >= reKCrit) || reS >= 5.0e5)) {
      isTurb = true;
      sTr = sAbs[i];
      iTurb = Math.pow(uI, 3.86) * Math.max(0.5 * dsI, 1e-6);
    }

    if (!isTurb) {
      h_c[i] = Math.max(hLam, 1.0);
      turb[i] = 0;
    } else {
      turb[i] = 1;
      if (i > 0 && turb[i - 1] === 1) {
        const uPrev = Math.max(Math.abs(ue[i - 1]), 1e-6);
        const step = Math.max(sAbs[i] - sAbs[i - 1], 1e-9);
        iTurb += 0.5 * (Math.pow(uPrev, 3.86) + Math.pow(uI, 3.86)) * step;
      }

      let hTurb: number;
      if (ksM > 0.0) {
        const thetaT = Math.max(
          (0.036 * Math.pow(air.nu_a, 0.2) * Math.pow(iTurb, 0.8)) / Math.pow(uI, 3.29),
          1e-7
        );
        const lnArg = (864.0 * thetaT) / ksM + 2.568;
        const lnVal = Math.log(Math.max(lnArg, 1.5));
        const cfHalf = Math.min(0.018, 0.1681 / (lnVal * lnVal));
        const sqrtCf = Math.sqrt(cfHalf);
        const kPlus = Math.max((uI * sqrtCf * ksM) / air.nu_a, 1e-3);
        const stK = 1.92 / (Math.pow(kPlus, 0.45) * Math.pow(air.Pr, 0.8));
        const st = cfHalf / (prT + sqrtCf / stK);
        hTurb = st * air.rho_a * uI * air.cp_a;
      } else {
        const st = 0.0287 * Math.pow(Math.max(reS, 1e3), -0.2) * Math.pow(air.Pr, -0.4);
        hTurb = st * air.rho_a * uI * air.cp_a;
      }
      h_c[i] = Math.max(hTurb, hLam);
    }
  }

  return { h_c, turb, s_tr: sTr };
}

interface BranchMessinger {
  m_imp: Float64Array;
  m_in: Float64Array;
  m_runback: Float64Array;
  n_freeze: Float64Array;
  rho_ice: Float64Array;
  thickness_m: Float64Array;
  q_conv: Float64Array;
  q_evap: Float64Array;
  q_sens: Float64Array;
  q_kin: Float64Array;
  q_ips_kw_m2: Float64Array;
}

function marchBranchMessinger(
  ds: Float64Array,
  beta: Float64Array,
  hC: Float64Array,
  turb: Uint8Array,
  lwcKgM3: number,
  vInf: number,
  air: AirProperties,
  exposureS: number,
  tRecLamC: number,
  tRecTurbC: number,
  mvdUm = 25.0,
  rimeDensityModel: RimeDensityModel = 'macklin'
): BranchMessinger {
  const n = ds.length;
  const m_imp = new Float64Array(n);
  const m_in = new Float64Array(n);
  const m_runback = new Float64Array(n);
  const n_freeze = new Float64Array(n);
  const rho_ice = new Float64Array(n);
  const thickness_m = new Float64Array(n);
  const q_conv = new Float64Array(n);
  const q_evap = new Float64Array(n);
  const q_sens = new Float64Array(n);
  const q_kin = new Float64Array(n);
  const q_ips_kw_m2 = new Float64Array(n);

  const tInfC = air.oat_c;
  const rhoRimeVal = resolveRimeDensity(rimeDensityModel, mvdUm, vInf, tInfC);
  let mRbPrev = 0.0;
  let dsPrev = 0.0;

  for (let i = 0; i < n; i++) {
    const dsI = ds[i];
    const mImpI = lwcKgM3 * vInf * beta[i];
    m_imp[i] = mImpI;
    const tRecI = turb[i] === 1 ? tRecTurbC : tRecLamC;
    const rbIn = i > 0 ? mRbPrev * (dsPrev / dsI) : 0.0;
    const mInI = mImpI + rbIn;
    m_in[i] = mInI;

    const isWet = mInI > 1e-12;
    const [qc, qe, qs, qk] = heatTermsAtTs(0.0, tInfC, tRecI, hC[i], mImpI, vInf, air, isWet);
    q_conv[i] = qc;
    q_evap[i] = qe;
    q_sens[i] = qs;
    q_kin[i] = qk;

    let nI = 0.0;
    let mRbI = 0.0;
    let rhoI = rhoRimeVal;
    let eI = 0.0;
    if (isWet) {
      const qNet = qc + qe + qs - qk;
      nI = Math.min(Math.max(qNet / (mInI * L_FUSION), 0.0), 1.0);
      mRbI = (1.0 - nI) * mInI;
      rhoI = RHO_ICE_GLAZE - (RHO_ICE_GLAZE - rhoRimeVal) * nI;
      eI = (nI * mInI * exposureS) / rhoI;
    }

    n_freeze[i] = nI;
    m_runback[i] = mRbI;
    rho_ice[i] = rhoI;
    thickness_m[i] = eI;

    const [qcIps, qeIps, qsIps, qkIps] = heatTermsAtTs(
      2.0,
      tInfC,
      tRecI,
      hC[i],
      mImpI,
      vInf,
      air,
      isWet
    );
    q_ips_kw_m2[i] = Math.max(0.0, qcIps + qeIps + qsIps - qkIps) / 1000.0;

    mRbPrev = mRbI;
    dsPrev = dsI;
  }

  return {
    m_imp,
    m_in,
    m_runback,
    n_freeze,
    rho_ice,
    thickness_m,
    q_conv,
    q_evap,
    q_sens,
    q_kin,
    q_ips_kw_m2,
  };
}

/** Extrude airfoil nodes along averaged outward normals with light smoothing. */
export function extrudeIceShape(
  foil: AirfoilGeometry,
  panelThicknessM: Float64Array,
  smoothPasses = 2,
  maxThicknessRatio = 0.15
): { x_ice: Float64Array; y_ice: Float64Array; node_thickness_m: Float64Array } {
  const M = foil.n_panels;
  const N = foil.n_nodes;
  const maxE = maxThicknessRatio * foil.chord;

  const nxN = new Float64Array(N);
  const nyN = new Float64Array(N);
  const eN = new Float64Array(N);
  const wN = new Float64Array(N);

  for (let j = 0; j < M; j++) {
    const wj = foil.ds[j];
    const ej = Math.min(Math.max(panelThicknessM[j], 0.0), maxE);
    nxN[j] += foil.nx[j] * wj;
    nyN[j] += foil.ny[j] * wj;
    nxN[j + 1] += foil.nx[j] * wj;
    nyN[j + 1] += foil.ny[j] * wj;

    eN[j] += ej * wj;
    eN[j + 1] += ej * wj;
    wN[j] += wj;
    wN[j + 1] += wj;
  }

  for (let i = 0; i < N; i++) {
    const norm = Math.max(Math.hypot(nxN[i], nyN[i]), 1e-12);
    nxN[i] /= norm;
    nyN[i] /= norm;
    eN[i] = eN[i] / Math.max(wN[i], 1e-12);
  }

  let eS = eN.slice();
  const minSmooth = 1e-7 * foil.chord;
  const passes = Math.max(0, Math.floor(smoothPasses));
  for (let p = 0; p < passes; p++) {
    const nxt = eS.slice();
    for (let i = 1; i < N - 1; i++) {
      const avg = 0.25 * eS[i - 1] + 0.5 * eS[i] + 0.25 * eS[i + 1];
      nxt[i] = eN[i] > 0.0 ? avg : avg > minSmooth ? 0.5 * avg : 0.0;
    }
    eS = nxt;
  }

  if (panelThicknessM[0] <= 0.0) eS[0] = 0.0;
  if (panelThicknessM[M - 1] <= 0.0) eS[N - 1] = 0.0;

  const x_ice = new Float64Array(N);
  const y_ice = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    x_ice[i] = foil.x[i] + eS[i] * nxN[i];
    y_ice[i] = foil.y[i] + eS[i] * nyN[i];
  }
  return { x_ice, y_ice, node_thickness_m: eS };
}

function classifyRegime(
  thicknessM: Float64Array,
  nStag: number,
  tRecLamC: number
): IcingRegime {
  let maxT = 0.0;
  for (let i = 0; i < thicknessM.length; i++) {
    if (thicknessM[i] > maxT) maxT = thicknessM[i];
  }
  if (tRecLamC >= 0.0 || maxT < 1.0e-5) return 'Sin congelación';
  if (nStag >= 0.9) return 'Rime';
  if (nStag <= 0.45) return 'Glaze';
  return 'Mixto';
}

/** Solve rough convection, 1D Messinger balance, anti-icing IPS flux, and visual extrusion. */
export function solveMessinger(
  flow: PotentialFlowResult,
  droplets: DropletResult,
  air: AirProperties,
  exposure_s = 360.0,
  ks_m = 0.5e-3,
  smooth_passes = 2,
  rime_density_model: RimeDensityModel = 'macklin'
): MessingerResult {
  if (exposure_s < 0.0) {
    throw new Error('El tiempo de exposición debe ser no negativo.');
  }
  if (ks_m < 0.0) {
    throw new Error('La rugosidad k_s debe ser no negativa.');
  }
  if (rime_density_model !== 'macklin' && rime_density_model !== 'fixed') {
    throw new Error(
      `rime_density_model inválido: ${String(rime_density_model)}. Usa 'macklin' o 'fixed'.`
    );
  }

  const foil = flow.airfoil;
  const M = foil.n_panels;
  const c = foil.chord;
  const vInf = flow.v_inf;
  const lwcKgM3 = droplets.lwc_g_m3 * 1e-3;
  const rho_rime_kg_m3 = resolveRimeDensity(rime_density_model, droplets.mvd_um, vInf, air.oat_c);

  const rLam = Math.sqrt(air.Pr);
  const rTurb = Math.pow(air.Pr, 1.0 / 3.0);
  const dynTerm = (vInf * vInf) / (2.0 * air.cp_a);
  const t_rec_lam_c = air.oat_c + rLam * dynTerm;
  const t_rec_turb_c = air.oat_c + rTurb * dynTerm;

  const s_rel = new Float64Array(M);
  const s_over_c = new Float64Array(M);
  const upList: number[] = [];
  const loList: number[] = [];
  for (let i = 0; i < M; i++) {
    const sr = foil.s_mid[i] - flow.s_stag;
    s_rel[i] = sr;
    s_over_c[i] = sr / c;
    if (sr >= 0.0) upList.push(i);
    else loList.push(i);
  }

  upList.sort((a, b) => s_rel[a] - s_rel[b]);
  loList.sort((a, b) => -s_rel[a] - -s_rel[b]);

  const gather = (idx: number[], negateS: boolean) => {
    const n = idx.length;
    const sA = new Float64Array(n);
    const dsA = new Float64Array(n);
    const ueA = new Float64Array(n);
    const betaA = new Float64Array(n);
    for (let k = 0; k < n; k++) {
      const i = idx[k];
      sA[k] = negateS ? -s_rel[i] : s_rel[i];
      dsA[k] = foil.ds[i];
      ueA[k] = flow.ue_mag[i];
      betaA[k] = droplets.beta[i];
    }
    return { sA, dsA, ueA, betaA };
  };

  const up = gather(upList, false);
  const lo = gather(loList, true);

  const hcUp = computeBranchHc(up.sA, up.dsA, up.ueA, air, vInf, foil.r_le, ks_m);
  const hcLo = computeBranchHc(lo.sA, lo.dsA, lo.ueA, air, vInf, foil.r_le, ks_m);
  const s_tr_upper = hcUp.s_tr;
  const s_tr_lower = hcLo.s_tr !== null ? -hcLo.s_tr : null;

  const hcUpSm = computeBranchHc(up.sA, up.dsA, up.ueA, air, vInf, foil.r_le, 0.0);
  const hcLoSm = computeBranchHc(lo.sA, lo.dsA, lo.ueA, air, vInf, foil.r_le, 0.0);

  const mUp = marchBranchMessinger(
    up.dsA, up.betaA, hcUp.h_c, hcUp.turb,
    lwcKgM3, vInf, air, exposure_s, t_rec_lam_c, t_rec_turb_c,
    droplets.mvd_um, rime_density_model
  );
  const mLo = marchBranchMessinger(
    lo.dsA, lo.betaA, hcLo.h_c, hcLo.turb,
    lwcKgM3, vInf, air, exposure_s, t_rec_lam_c, t_rec_turb_c,
    droplets.mvd_um, rime_density_model
  );

  const h_c = new Float64Array(M);
  const h_c_smooth = new Float64Array(M);
  const turb_mask = new Uint8Array(M);
  const m_imp = new Float64Array(M);
  const m_in = new Float64Array(M);
  const m_runback = new Float64Array(M);
  const n_freeze = new Float64Array(M);
  const rho_ice = new Float64Array(M);
  const thickness_m = new Float64Array(M);
  const q_conv = new Float64Array(M);
  const q_evap = new Float64Array(M);
  const q_sens = new Float64Array(M);
  const q_kin = new Float64Array(M);
  const q_ips_kw_m2 = new Float64Array(M);

  const scatter = (idx: number[], hcRes: typeof hcUp, hcSmRes: typeof hcUp, mRes: BranchMessinger) => {
    for (let k = 0; k < idx.length; k++) {
      const i = idx[k];
      h_c[i] = hcRes.h_c[k];
      h_c_smooth[i] = hcSmRes.h_c[k];
      turb_mask[i] = hcRes.turb[k];
      m_imp[i] = mRes.m_imp[k];
      m_in[i] = mRes.m_in[k];
      m_runback[i] = mRes.m_runback[k];
      n_freeze[i] = mRes.n_freeze[k];
      rho_ice[i] = mRes.rho_ice[k];
      thickness_m[i] = mRes.thickness_m[k];
      q_conv[i] = mRes.q_conv[k];
      q_evap[i] = mRes.q_evap[k];
      q_sens[i] = mRes.q_sens[k];
      q_kin[i] = mRes.q_kin[k];
      q_ips_kw_m2[i] = mRes.q_ips_kw_m2[k];
    }
  };

  scatter(upList, hcUp, hcUpSm, mUp);
  scatter(loList, hcLo, hcLoSm, mLo);

  let p_ips_total_kw_m = 0.0;
  let iStagRef = -1;
  let bestImpAbs = Infinity;
  let iStagFallback = 0;
  let bestAllAbs = Infinity;

  for (let i = 0; i < M; i++) {
    if (m_in[i] > 1e-12) {
      p_ips_total_kw_m += q_ips_kw_m2[i] * foil.ds[i];
    }
    const as = Math.abs(s_rel[i]);
    if (as < bestAllAbs) {
      bestAllAbs = as;
      iStagFallback = i;
    }
    if (m_imp[i] > 1e-12 && as < bestImpAbs) {
      bestImpAbs = as;
      iStagRef = i;
    }
  }
  if (iStagRef < 0) iStagRef = iStagFallback;

  const n_stag = n_freeze[iStagRef];
  const qc0 = q_conv[iStagRef];
  const qe0 = q_evap[iStagRef];
  const qs0 = q_sens[iStagRef];
  const qk0 = q_kin[iStagRef];
  const stag_balance: BranchHeatBalance = {
    q_conv: qc0,
    q_evap: qe0,
    q_sens: qs0,
    q_kin: qk0,
    q_latent_max: m_in[iStagRef] * L_FUSION,
    q_net_cool: qc0 + qe0 + qs0 - qk0,
    freezing_fraction: n_stag,
  };

  const regime = classifyRegime(thickness_m, n_stag, t_rec_lam_c);
  const { x_ice, y_ice, node_thickness_m } = extrudeIceShape(foil, thickness_m, smooth_passes);

  return {
    s_rel,
    s_over_c,
    x: foil.x_mid.slice(),
    y: foil.y_mid.slice(),
    ds: foil.ds.slice(),
    beta: droplets.beta.slice(),
    m_imp,
    m_in,
    m_runback,
    h_c,
    h_c_smooth,
    turb_mask,
    s_tr_upper,
    s_tr_lower,
    n_freeze,
    rho_ice,
    thickness_m,
    q_conv,
    q_evap,
    q_sens,
    q_kin,
    q_ips_kw_m2,
    p_ips_total_kw_m,
    regime,
    n_stag,
    exposure_s,
    ks_m,
    t_rec_lam_c,
    t_rec_turb_c,
    stag_balance,
    x_ice,
    y_ice,
    node_thickness_m,
    rime_density_model,
    rho_rime_kg_m3,
  };
}
