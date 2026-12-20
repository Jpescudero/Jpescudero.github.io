/**
 * 2D droplet trajectory integration, impingement limits, and collection efficiency beta(s).
 *
 * Uses deterministic RK4 with Schiller–Naumann drag (+ Newton cap for Re_d > 1000)
 * and Fritsch–Carlson monotone cubic Hermite interpolation (matching SciPy's
 * `PchipInterpolator`) for conservative `beta(s)` and `beta_stag`.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/droplets.py
 */

import { RHO_WATER } from './atmosphere.ts';
import type {
  AirProperties,
  DropletResult,
  DropletTrajectory,
  PotentialFlowResult,
} from './types.ts';

/** Drag factor `C_D * Re_d / 24` (Schiller–Naumann for Re_d <= 1000, Newton above). */
function stokesDragRatio(reD: number): number {
  if (reD > 1000.0) {
    return (0.44 / 24.0) * reD;
  }
  return 1.0 + 0.15 * Math.pow(reD, 0.687);
}

/**
 * Langmuir–Blodgett stagnation collection efficiency `beta_0` for an
 * equivalent cylinder of diameter `D = 2 * r_le`.
 */
export function langmuirBlodgettBeta0(
  mvd_um: number,
  v_inf: number,
  r_le: number,
  air: AirProperties
): number {
  const d = Math.max(mvd_um * 1e-6, 1e-9);
  const D = Math.max(2.0 * r_le, 1e-6);
  const K = (RHO_WATER * d * d * v_inf) / (18.0 * air.mu_a * D);
  const Re0 = (air.rho_a * v_inf * d) / air.mu_a;
  const lamRatio = 1.0 / (0.8388 + 0.001483 * Re0 + 0.1847 * Math.sqrt(Re0));
  const K0 = 0.125 + lamRatio * (K - 0.125);
  if (K0 <= 0.125) return 0.0;
  const term = 1.4 * Math.pow(K0 - 0.125, 0.84);
  return term / (1.0 + term);
}

/**
 * SciPy-compatible PCHIP (Fritsch–Carlson monotone cubic Hermite) interpolator
 * for strictly increasing `x` with length >= 2.
 */
class PchipInterpolator {
  private readonly x: Float64Array;
  private readonly y: Float64Array;
  private readonly d: Float64Array; // node derivatives
  private readonly h: Float64Array; // interval widths
  private readonly n: number;

  constructor(x: Float64Array, y: Float64Array) {
    this.x = x;
    this.y = y;
    const n = x.length;
    this.n = n;
    this.h = new Float64Array(n - 1);
    const mk = new Float64Array(n - 1);
    for (let i = 0; i < n - 1; i++) {
      this.h[i] = x[i + 1] - x[i];
      mk[i] = (y[i + 1] - y[i]) / this.h[i];
    }

    const d = new Float64Array(n);
    if (n === 2) {
      d[0] = mk[0];
      d[1] = mk[0];
    } else {
      for (let i = 1; i < n - 1; i++) {
        const m0 = mk[i - 1];
        const m1 = mk[i];
        if (m0 === 0.0 || m1 === 0.0 || m0 * m1 < 0.0) {
          d[i] = 0.0;
        } else {
          const w1 = 2.0 * this.h[i] + this.h[i - 1];
          const w2 = this.h[i] + 2.0 * this.h[i - 1];
          d[i] = (w1 + w2) / (w1 / m0 + w2 / m1);
        }
      }
      d[0] = PchipInterpolator.edgeSlope(this.h[0], this.h[1], mk[0], mk[1]);
      d[n - 1] = PchipInterpolator.edgeSlope(
        this.h[n - 2],
        this.h[n - 3],
        mk[n - 2],
        mk[n - 3]
      );
    }
    this.d = d;
  }

  private static edgeSlope(h0: number, h1: number, m0: number, m1: number): number {
    let slope = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if (Math.sign(slope) !== Math.sign(m0)) {
      return 0.0;
    }
    if (Math.sign(m0) !== Math.sign(m1) && Math.abs(slope) > Math.abs(3.0 * m0)) {
      slope = 3.0 * m0;
    }
    return slope;
  }

  private findInterval(xq: number): number {
    let lo = 0;
    let hi = this.n - 2;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.x[mid] <= xq) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  eval(xq: number): number {
    if (xq <= this.x[0]) return this.y[0];
    if (xq >= this.x[this.n - 1]) return this.y[this.n - 1];
    const k = this.findInterval(xq);
    const hk = this.h[k];
    const t = (xq - this.x[k]) / hk;
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    const h10 = t3 - 2.0 * t2 + t;
    const h01 = -2.0 * t3 + 3.0 * t2;
    const h11 = t3 - t2;
    return (
      h00 * this.y[k] +
      h10 * hk * this.d[k] +
      h01 * this.y[k + 1] +
      h11 * hk * this.d[k + 1]
    );
  }

  derivative(xq: number): number {
    const k = this.findInterval(Math.min(Math.max(xq, this.x[0]), this.x[this.n - 1]));
    const hk = this.h[k];
    const t = (xq - this.x[k]) / hk;
    const t2 = t * t;
    const dh00 = 6.0 * t2 - 6.0 * t;
    const dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    const dh01 = -6.0 * t2 + 6.0 * t;
    const dh11 = 3.0 * t2 - 2.0 * t;
    return (
      (dh00 * this.y[k] + dh01 * this.y[k + 1]) / hk +
      dh10 * this.d[k] +
      dh11 * this.d[k + 1]
    );
  }
}

interface SingleHit {
  hit: boolean;
  s: number;
  x: number;
  y: number;
}

function firstPanelIntersection(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  px0: Float64Array,
  py0: Float64Array,
  pdx: Float64Array,
  pdy: Float64Array,
  panelS0: Float64Array,
  panelDs: Float64Array,
  mPanels: number
): SingleHit {
  const sx = x1 - x0;
  const sy = y1 - y0;
  let bestT = Infinity;
  let bestIdx = -1;
  let bestU = 0.0;

  for (let j = 0; j < mPanels; j++) {
    const dx = pdx[j];
    const dy = pdy[j];
    const denom = sx * dy - sy * dx;
    if (Math.abs(denom) <= 1e-18) continue;
    const qx = px0[j] - x0;
    const qy = py0[j] - y0;
    const t = (qx * dy - qy * dx) / denom;
    if (t < -1e-10 || t > 1.0 + 1e-10) continue;
    const u = (qx * sy - qy * sx) / denom;
    if (u < -1e-10 || u > 1.0 + 1e-10) continue;
    const tc = t < 0.0 ? 0.0 : t > 1.0 ? 1.0 : t;
    if (tc < bestT) {
      bestT = tc;
      bestIdx = j;
      bestU = u < 0.0 ? 0.0 : u > 1.0 ? 1.0 : u;
    }
  }

  if (bestIdx < 0) {
    return { hit: false, s: NaN, x: NaN, y: NaN };
  }
  return {
    hit: true,
    s: panelS0[bestIdx] + bestU * panelDs[bestIdx],
    x: px0[bestIdx] + bestU * pdx[bestIdx],
    y: py0[bestIdx] + bestU * pdy[bestIdx],
  };
}

interface IntegrationContext {
  flow: PotentialFlowResult;
  c: number;
  vInf: number;
  ex: number;
  ey: number;
  pxHat: number;
  pyHat: number;
  stokesCoef: number;
  reCoef: number;
  tauD: number;
  dtStab: number;
  dtConvFar: number;
  dtConvNear: number;
  dtCap: number;
  maxSteps: number;
  sExit: number;
  px0: Float64Array;
  py0: Float64Array;
  pdx: Float64Array;
  pdy: Float64Array;
  panelS0: Float64Array;
  panelDs: Float64Array;
  mPanels: number;
  bbXmin: number;
  bbXmax: number;
  bbYmin: number;
  bbYmax: number;
  velBuf: Float64Array;
}

function makeIntegrationContext(
  flow: PotentialFlowResult,
  air: AirProperties,
  mvd_um: number
): IntegrationContext {
  const foil = flow.airfoil;
  const c = foil.chord;
  const vInf = flow.v_inf;
  const d = Math.max(mvd_um * 1e-6, 1e-9);
  const alphaRad = (flow.alpha_deg * Math.PI) / 180.0;
  const ex = Math.cos(alphaRad);
  const ey = Math.sin(alphaRad);
  const pxHat = -ey;
  const pyHat = ex;

  const stokesCoef = (18.0 * air.mu_a) / (RHO_WATER * d * d);
  const reCoef = (air.rho_a * d) / air.mu_a;
  const tauD = 1.0 / stokesCoef;

  const reEst = reCoef * (0.25 * vInf);
  const dtStab = (0.35 * tauD) / stokesDragRatio(reEst);
  const dtConvFar = (0.06 * c) / vInf;
  const dtConvNear = (0.012 * c) / vInf;
  const dtCap = 0.45 * tauD;
  const dtMinEst = Math.min(dtConvNear, dtStab, dtCap);
  const maxSteps = Math.min(2000, Math.max(450, Math.ceil((3.2 * c) / (vInf * dtMinEst))));

  const mPanels = foil.n_panels;
  const px0 = foil.x.subarray(0, mPanels);
  const py0 = foil.y.subarray(0, mPanels);
  const pdx = new Float64Array(mPanels);
  const pdy = new Float64Array(mPanels);
  for (let j = 0; j < mPanels; j++) {
    pdx[j] = foil.x[j + 1] - foil.x[j];
    pdy[j] = foil.y[j + 1] - foil.y[j];
  }

  let bbXmin = Infinity, bbXmax = -Infinity, bbYmin = Infinity, bbYmax = -Infinity;
  for (let i = 0; i < foil.n_nodes; i++) {
    const xi = foil.x[i];
    const yi = foil.y[i];
    if (xi < bbXmin) bbXmin = xi;
    if (xi > bbXmax) bbXmax = xi;
    if (yi < bbYmin) bbYmin = yi;
    if (yi > bbYmax) bbYmax = yi;
  }

  return {
    flow,
    c,
    vInf,
    ex,
    ey,
    pxHat,
    pyHat,
    stokesCoef,
    reCoef,
    tauD,
    dtStab,
    dtConvFar,
    dtConvNear,
    dtCap,
    maxSteps,
    sExit: 1.15 * c,
    px0,
    py0,
    pdx,
    pdy,
    panelS0: foil.s.subarray(0, mPanels),
    panelDs: foil.ds,
    mPanels,
    bbXmin,
    bbXmax,
    bbYmin,
    bbYmax,
    velBuf: new Float64Array(2),
  };
}

function integrateSingleDroplet(
  ctx: IntegrationContext,
  y0: number,
  storePath: boolean
): { hit: boolean; s: number; x: number; y: number; xs: Float64Array; ys: Float64Array } {
  const {
    flow, c, ex, ey, pxHat, pyHat,
    stokesCoef, reCoef, dtStab, dtConvFar, dtConvNear, dtCap,
    maxSteps, sExit, px0, py0, pdx, pdy, panelS0, panelDs, mPanels,
    bbXmin, bbXmax, bbYmin, bbYmax, velBuf,
  } = ctx;

  let x = -1.5 * c * ex + y0 * pxHat;
  let y = -1.5 * c * ey + y0 * pyHat;
  let vx = flow.v_inf_x;
  let vy = flow.v_inf_y;

  const pathX: number[] | null = storePath ? [x] : null;
  const pathY: number[] | null = storePath ? [y] : null;

  const nearLo = -0.35 * c;
  const nearHi = 1.05 * c;
  const dtNearVal = Math.min(Math.min(dtConvNear, dtStab), dtCap);
  const dtFarVal = Math.min(Math.min(dtConvFar, 2.5 * dtStab), dtCap);

  for (let step = 0; step < maxSteps; step++) {
    const projS = x * ex + y * ey;
    const dt = projS > nearLo && projS < nearHi ? dtNearVal : dtFarVal;
    const h2 = 0.5 * dt;

    // k1
    flow.getVelocityInto(x, y, velBuf);
    let rx = velBuf[0] - vx;
    let ry = velBuf[1] - vy;
    let f = stokesCoef * stokesDragRatio(reCoef * Math.hypot(rx, ry));
    const k1vx = f * rx;
    const k1vy = f * ry;

    // k2
    const k2x = vx + h2 * k1vx;
    const k2y = vy + h2 * k1vy;
    flow.getVelocityInto(x + h2 * vx, y + h2 * vy, velBuf);
    rx = velBuf[0] - k2x;
    ry = velBuf[1] - k2y;
    f = stokesCoef * stokesDragRatio(reCoef * Math.hypot(rx, ry));
    const k2vx = f * rx;
    const k2vy = f * ry;

    // k3
    const k3x = vx + h2 * k2vx;
    const k3y = vy + h2 * k2vy;
    flow.getVelocityInto(x + h2 * k2x, y + h2 * k2y, velBuf);
    rx = velBuf[0] - k3x;
    ry = velBuf[1] - k3y;
    f = stokesCoef * stokesDragRatio(reCoef * Math.hypot(rx, ry));
    const k3vx = f * rx;
    const k3vy = f * ry;

    // k4
    const k4x = vx + dt * k3vx;
    const k4y = vy + dt * k3vy;
    flow.getVelocityInto(x + dt * k3x, y + dt * k3y, velBuf);
    rx = velBuf[0] - k4x;
    ry = velBuf[1] - k4y;
    f = stokesCoef * stokesDragRatio(reCoef * Math.hypot(rx, ry));
    const k4vx = f * rx;
    const k4vy = f * ry;

    const dt6 = dt / 6.0;
    const xn = x + dt6 * (vx + 2.0 * k2x + 2.0 * k3x + k4x);
    const yn = y + dt6 * (vy + 2.0 * k2y + 2.0 * k3y + k4y);
    const vxn = vx + dt6 * (k1vx + 2.0 * k2vx + 2.0 * k3vx + k4vx);
    const vyn = vy + dt6 * (k1vy + 2.0 * k2vy + 2.0 * k3vy + k4vy);

    // Bounding-box filter before exact panel intersection test
    if (
      Math.max(x, xn) >= bbXmin - 1e-9 &&
      Math.min(x, xn) <= bbXmax + 1e-9 &&
      Math.max(y, yn) >= bbYmin - 1e-9 &&
      Math.min(y, yn) <= bbYmax + 1e-9
    ) {
      const inter = firstPanelIntersection(x, y, xn, yn, px0, py0, pdx, pdy, panelS0, panelDs, mPanels);
      if (inter.hit) {
        if (pathX && pathY) {
          pathX.push(inter.x);
          pathY.push(inter.y);
        }
        return {
          hit: true,
          s: inter.s,
          x: inter.x,
          y: inter.y,
          xs: pathX ? Float64Array.from(pathX) : new Float64Array(0),
          ys: pathY ? Float64Array.from(pathY) : new Float64Array(0),
        };
      }
    }

    x = xn;
    y = yn;
    vx = vxn;
    vy = vyn;
    if (pathX && pathY) {
      pathX.push(x);
      pathY.push(y);
    }
    if (x * ex + y * ey > sExit) break;
  }

  return {
    hit: false,
    s: NaN,
    x: NaN,
    y: NaN,
    xs: pathX ? Float64Array.from(pathX) : new Float64Array(0),
    ys: pathY ? Float64Array.from(pathY) : new Float64Array(0),
  };
}

function bisectLimit(
  ctx: IntegrationContext,
  yHit: number,
  yMiss: number,
  nIter: number
): {
  y0: number;
  s: number;
  x: number;
  y: number;
  traj: { xs: Float64Array; ys: Float64Array };
} {
  let yh = yHit;
  let ym = yMiss;
  let bestS = 0.0, bestX = 0.0, bestY = 0.0;

  const h0 = integrateSingleDroplet(ctx, yh, false);
  if (h0.hit) {
    bestS = h0.s;
    bestX = h0.x;
    bestY = h0.y;
  }

  for (let i = 0; i < nIter; i++) {
    const mid = 0.5 * (yh + ym);
    const r = integrateSingleDroplet(ctx, mid, false);
    if (r.hit) {
      yh = mid;
      bestS = r.s;
      bestX = r.x;
      bestY = r.y;
    } else {
      ym = mid;
    }
  }

  const finalRes = integrateSingleDroplet(ctx, yh, true);
  return {
    y0: yh,
    s: bestS,
    x: bestX,
    y: bestY,
    traj: { xs: finalRes.xs, ys: finalRes.ys },
  };
}

/**
 * Compute droplet trajectories, refined impingement limits, and conservative
 * panel collection efficiency `beta(s)`.
 */
export function computeDropletImpingement(
  flow: PotentialFlowResult,
  air: AirProperties,
  mvd_um = 25.0,
  lwc_g_m3 = 1.0,
  n_display_rays = 31,
  n_beta_rays = 45,
  bisect_steps = 8
): DropletResult {
  const foil = flow.airfoil;
  const c = foil.chord;
  const M = foil.n_panels;
  const s_rel = new Float64Array(M);
  for (let i = 0; i < M; i++) s_rel[i] = foil.s_mid[i] - flow.s_stag;

  const beta0_lb = langmuirBlodgettBeta0(mvd_um, flow.v_inf, foil.r_le, air);
  const ctx = makeIntegrationContext(flow, air, mvd_um);

  // Projected transverse launch window covering airfoil at moderate AoA
  let yMin = Infinity;
  let yMax = -Infinity;
  for (let i = 0; i < foil.n_nodes; i++) {
    const yp = foil.x[i] * ctx.pxHat + foil.y[i] * ctx.pyHat;
    if (yp < yMin) yMin = yp;
    if (yp > yMax) yMax = yp;
  }
  const margin = 0.04 * c;
  yMin -= margin;
  yMax += margin;
  if (Math.abs(flow.alpha_deg) < 1e-12) {
    const halfSpan = Math.max(Math.abs(yMin), Math.abs(yMax));
    yMin = -halfSpan;
    yMax = halfSpan;
  }

  // 1. Coarse display sweep
  const nDisp = n_display_rays % 2 === 1 ? n_display_rays : n_display_rays + 1;
  const yDisp = new Float64Array(nDisp);
  const trajectories: DropletTrajectory[] = new Array(nDisp);
  let iLo = -1;
  let iHi = -1;
  for (let k = 0; k < nDisp; k++) {
    const yk = yMin + ((yMax - yMin) * k) / (nDisp - 1);
    yDisp[k] = yk;
    const res = integrateSingleDroplet(ctx, yk, true);
    trajectories[k] = { xs: res.xs, ys: res.ys, hit: res.hit };
    if (res.hit) {
      if (iLo < 0) iLo = k;
      iHi = k;
    }
  }

  if (iLo < 0) {
    return {
      mvd_um,
      lwc_g_m3,
      beta: new Float64Array(M),
      s_rel,
      s_upper: 0.0,
      s_lower: 0.0,
      x_upper: flow.x_stag,
      y_upper: flow.y_stag,
      x_lower: flow.x_stag,
      y_lower: flow.y_stag,
      y0_upper: 0.0,
      y0_lower: 0.0,
      beta_stag: 0.0,
      beta0_lb,
      trajectories,
      limit_upper_traj: null,
      limit_lower_traj: null,
      hit_s_rel: new Float64Array(0),
      hit_y0: new Float64Array(0),
    };
  }

  const yMissLo = iLo > 0 ? yDisp[iLo - 1] : yDisp[0] - 0.05 * c;
  const yMissHi = iHi < nDisp - 1 ? yDisp[iHi + 1] : yDisp[nDisp - 1] + 0.05 * c;

  // 2. Bisection for exact lower & upper impingement limits
  const loLim = bisectLimit(ctx, yDisp[iLo], yMissLo, bisect_steps);
  const hiLim = bisectLimit(ctx, yDisp[iHi], yMissHi, bisect_steps);

  // 3. Fine bundle strictly within [y0_lower, y0_upper]
  let nFine = n_beta_rays % 2 === 1 ? n_beta_rays : n_beta_rays + 1;
  if (nFine < 11) nFine = 11;

  const pairs: Array<{ s: number; y: number }> = [{ s: loLim.s, y: loLim.y0 }];
  for (let k = 1; k < nFine - 1; k++) {
    const yk = loLim.y0 + ((hiLim.y0 - loLim.y0) * k) / (nFine - 1);
    const res = integrateSingleDroplet(ctx, yk, false);
    if (res.hit && Number.isFinite(res.s)) {
      pairs.push({ s: res.s, y: yk });
    }
  }
  pairs.push({ s: hiLim.s, y: hiLim.y0 });
  pairs.sort((a, b) => a.s - b.s);

  // Filter strictly increasing in s for PCHIP
  const sKeep: number[] = [pairs[0].s];
  const yKeep: number[] = [pairs[0].y];
  for (let k = 1; k < pairs.length; k++) {
    if (pairs[k].s > sKeep[sKeep.length - 1] + 1e-12) {
      sKeep.push(pairs[k].s);
      yKeep.push(pairs[k].y);
    }
  }
  const sArr = Float64Array.from(sKeep);
  const yArr = Float64Array.from(yKeep);

  // 4. Conservative beta_i = [y0(s_{i+1}) - y0(s_i)] / ds_i
  const beta = new Float64Array(M);
  let betaStag = 0.0;
  if (sArr.length >= 2) {
    const pchip = new PchipInterpolator(sArr, yArr);
    const sMin = sArr[0];
    const sMax = sArr[sArr.length - 1];
    const yNodes = new Float64Array(foil.n_nodes);
    for (let i = 0; i < foil.n_nodes; i++) {
      const si = foil.s[i];
      if (si <= sMin) yNodes[i] = yArr[0];
      else if (si >= sMax) yNodes[i] = yArr[yArr.length - 1];
      else yNodes[i] = pchip.eval(si);
    }
    for (let i = 0; i < M; i++) {
      const bVal = (yNodes[i + 1] - yNodes[i]) / foil.ds[i];
      beta[i] = bVal > 0.0 ? bVal : 0.0;
    }
    if (sMin <= flow.s_stag && flow.s_stag <= sMax) {
      betaStag = Math.max(0.0, pchip.derivative(flow.s_stag));
    }
  }

  const hitSRel = new Float64Array(sArr.length);
  for (let i = 0; i < sArr.length; i++) hitSRel[i] = sArr[i] - flow.s_stag;

  return {
    mvd_um,
    lwc_g_m3,
    beta,
    s_rel,
    s_upper: hiLim.s - flow.s_stag,
    s_lower: loLim.s - flow.s_stag,
    x_upper: hiLim.x,
    y_upper: hiLim.y,
    x_lower: loLim.x,
    y_lower: loLim.y,
    y0_upper: hiLim.y0,
    y0_lower: loLim.y0,
    beta_stag: betaStag,
    beta0_lb,
    trajectories,
    limit_upper_traj: hiLim.traj,
    limit_lower_traj: loLim.traj,
    hit_s_rel: hitSRel,
    hit_y0: yArr,
  };
}
