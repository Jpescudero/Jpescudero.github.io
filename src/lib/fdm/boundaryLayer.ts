/**
 * Boundary-layer, streamfunction, vorticity, wall-shear Cf(x), wall-pressure Cp(x),
 * and separation/reattachment extraction utilities.
 *
 * Faithful port of `src/fdm_flow/boundary_layer.py`.
 */

import {
  GHIA_U,
  GHIA_V,
  GHIA_V_TYPO_INDICES,
  GHIA_X,
  GHIA_Y,
  interpolateErturkX1OverStep,
  nearestGhiaRe,
} from './benchmarks.ts';
import type {
  BoundaryLayerMetrics,
  FdmDiagnosticsPayload,
  FlowRegime,
  FlowResult,
  InletProfileKind,
  TopBoundaryKind,
  VortexCenter,
  WallCurve,
} from './types.ts';

/** Linear 1D interpolation matching `numpy.interp(xq, x, y)`. */
export function interp1D(xq: Float64Array, x: Float64Array, y: Float64Array): Float64Array {
  const out = new Float64Array(xq.length);
  const n = x.length;
  for (let q = 0; q < xq.length; q++) {
    const xv = xq[q];
    if (xv <= x[0]) {
      out[q] = y[0];
    } else if (xv >= x[n - 1]) {
      out[q] = y[n - 1];
    } else {
      let lo = 0;
      let hi = n - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (x[mid] <= xv) lo = mid;
        else hi = mid;
      }
      const dx = x[hi] - x[lo];
      const t = dx > 1e-15 ? (xv - x[lo]) / dx : 0.0;
      out[q] = y[lo] + t * (y[hi] - y[lo]);
    }
  }
  return out;
}

export function interpScalar(xv: number, x: Float64Array, y: Float64Array): number {
  const n = x.length;
  if (xv <= x[0]) return y[0];
  if (xv >= x[n - 1]) return y[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= xv) lo = mid;
    else hi = mid;
  }
  const dx = x[hi] - x[lo];
  const t = dx > 1e-15 ? (xv - x[lo]) / dx : 0.0;
  return y[lo] + t * (y[hi] - y[lo]);
}

/** Compute ω = ∂v/∂x - ∂u/∂y at interior grid corners (ny - 1, nx - 1). */
export function computeVorticity(res: FlowResult): Float64Array {
  const { nx, ny, dx, dy } = res.caseSpec.grid;
  const { u, v } = res;
  const nyC = ny - 1;
  const nxC = nx - 1;
  const omega = new Float64Array(nyC * nxC);
  const invDx = 1.0 / dx;
  const invDy = 1.0 / dy;
  const nxU = nx + 1;

  for (let j = 0; j < nyC; j++) {
    const rowOut = j * nxC;
    const rowV = (j + 1) * nx;
    const rowU0 = j * nxU;
    const rowU1 = (j + 1) * nxU;
    for (let i = 0; i < nxC; i++) {
      const dvdx = (v[rowV + i + 1] - v[rowV + i]) * invDx;
      const dudy = (u[rowU1 + i + 1] - u[rowU0 + i + 1]) * invDy;
      omega[rowOut + i] = dvdx - dudy;
    }
  }
  return omega;
}

/** Integrate u = ∂ψ/∂y from south wall (ψ = 0) at grid corners (ny + 1, nx + 1). */
export function computeStreamfunction(res: FlowResult): Float64Array {
  const { nx, ny, dy } = res.caseSpec.grid;
  const nxU = nx + 1;
  const psi = new Float64Array((ny + 1) * nxU);
  const { u } = res;

  for (let j = 0; j < ny; j++) {
    const rowPrev = j * nxU;
    const rowNext = (j + 1) * nxU;
    const rowU = j * nxU;
    for (let i = 0; i < nxU; i++) {
      psi[rowNext + i] = psi[rowPrev + i] + u[rowU + i] * dy;
    }
  }
  return psi;
}

/** Locate primary clockwise vortex (minimum ψ) with parabolic sub-grid fit. */
export function findPrimaryVortex(res: FlowResult, psiInput?: Float64Array): VortexCenter {
  const g = res.caseSpec.grid;
  const psi = psiInput ?? computeStreamfunction(res);
  const nxU = g.nx + 1;

  let minVal = Infinity;
  let bestJ = 1;
  let bestI = 1;
  for (let j = 1; j < g.ny; j++) {
    const row = j * nxU;
    for (let i = 1; i < g.nx; i++) {
      const val = psi[row + i];
      if (val < minVal) {
        minVal = val;
        bestJ = j;
        bestI = i;
      }
    }
  }

  let x0 = bestI * g.dx;
  let y0 = bestJ * g.dy;
  const psi0 = minVal;

  if (bestI > 0 && bestI < g.nx) {
    const pL = psi[bestJ * nxU + bestI - 1];
    const pR = psi[bestJ * nxU + bestI + 1];
    const denomX = pL - 2.0 * psi0 + pR;
    if (denomX > 1e-14) {
      x0 += (0.5 * (pL - pR) / denomX) * g.dx;
    }
  }
  if (bestJ > 0 && bestJ < g.ny) {
    const pB = psi[(bestJ - 1) * nxU + bestI];
    const pT = psi[(bestJ + 1) * nxU + bestI];
    const denomY = pB - 2.0 * psi0 + pT;
    if (denomY > 1e-14) {
      y0 += (0.5 * (pB - pT) / denomY) * g.dy;
    }
  }

  return { x: x0, y: y0, psiMin: psi0 };
}

function bcAt(bcVal: number | Float64Array, xTarget: number, coords: Float64Array): number {
  if (typeof bcVal === 'number') return bcVal;
  return interpScalar(xTarget, coords, bcVal);
}

/** Sample horizontal velocity u along vertical line x = xTarget (including walls). */
export function sampleCenterlineU(
  res: FlowResult,
  xTarget = 0.5
): { y: Float64Array; u: Float64Array } {
  const g = res.caseSpec.grid;
  const nxU = g.nx + 1;
  let idx = Math.floor(xTarget / g.dx);
  idx = Math.max(0, Math.min(g.nx - 1, idx));
  const alpha = (xTarget - g.xu[idx]) / g.dx;

  const y = new Float64Array(g.ny + 2);
  const uProf = new Float64Array(g.ny + 2);
  y[0] = 0.0;
  y[g.ny + 1] = g.ly;

  for (let j = 0; j < g.ny; j++) {
    y[j + 1] = g.yu[j];
    const u0 = res.u[j * nxU + idx];
    const u1 = res.u[j * nxU + idx + 1];
    uProf[j + 1] = (1.0 - alpha) * u0 + alpha * u1;
  }
  uProf[0] =
    res.caseSpec.south.kind === 'slip' || res.caseSpec.south.kind === 'outlet'
      ? uProf[1]
      : bcAt(res.caseSpec.south.u, xTarget, g.xu);
  uProf[g.ny + 1] =
    res.caseSpec.north.kind === 'slip' || res.caseSpec.north.kind === 'outlet'
      ? uProf[g.ny]
      : bcAt(res.caseSpec.north.u, xTarget, g.xu);
  return { y, u: uProf };
}

/** Sample vertical velocity v along horizontal line y = yTarget (including walls). */
export function sampleCenterlineV(
  res: FlowResult,
  yTarget = 0.5
): { x: Float64Array; v: Float64Array } {
  const g = res.caseSpec.grid;
  let idx = Math.floor(yTarget / g.dy);
  idx = Math.max(0, Math.min(g.ny - 1, idx));
  const alpha = (yTarget - g.yv[idx]) / g.dy;

  const x = new Float64Array(g.nx + 2);
  const vProf = new Float64Array(g.nx + 2);
  x[0] = 0.0;
  x[g.nx + 1] = g.lx;
  vProf[0] = bcAt(res.caseSpec.west.v, yTarget, g.yv);
  vProf[g.nx + 1] = bcAt(res.caseSpec.east.v, yTarget, g.yv);

  for (let i = 0; i < g.nx; i++) {
    x[i + 1] = g.xv[i];
    const v0 = res.v[idx * g.nx + i];
    const v1 = res.v[(idx + 1) * g.nx + i];
    vProf[i + 1] = (1.0 - alpha) * v0 + alpha * v1;
  }
  return { x, v: vProf };
}

export function wallShearSecondOrder(
  u1: number,
  u2: number,
  uWall: number,
  spacing: number,
  nuWall: number,
  inwardSign = 1.0
): { tauW: number; cf: number } {
  const dudnInward = (9.0 * u1 - u2 - 8.0 * uWall) / (3.0 * spacing);
  const tauW = nuWall * inwardSign * dudnInward;
  return { tauW, cf: 2.0 * tauW };
}

export function extractBoundaryLayer(
  wallDist: Float64Array,
  uProfile: Float64Array,
  nuWall: number,
  uWall = 0.0,
  uEdge?: number,
  minNodesResolved = 5,
  inwardSign = 1.0
): BoundaryLayerMetrics {
  const n = wallDist.length;
  let uEdgeVal: number;
  if (uEdge === undefined) {
    let bestIdx = 0;
    let bestAbs = -1.0;
    for (let k = 0; k < n; k++) {
      const a = Math.abs(uProfile[k] - uWall);
      if (a > bestAbs) {
        bestAbs = a;
        bestIdx = k;
      }
    }
    uEdgeVal = uProfile[bestIdx];
  } else {
    uEdgeVal = uEdge;
  }

  const deltaU = uEdgeVal - uWall;
  if (Math.abs(deltaU) < 1e-12) {
    return {
      delta99: 0,
      deltaStar: 0,
      theta: 0,
      shapeFactor: 0,
      tauW: 0,
      cf: 0,
      uEdge: uEdgeVal,
      nodesInDelta99: 0,
      resolved: false,
    };
  }

  const f = new Float64Array(n);
  let reachedIdx = -1;
  for (let k = 0; k < n; k++) {
    f[k] = (uProfile[k] - uWall) / deltaU;
    if (reachedIdx < 0 && f[k] >= 0.99) reachedIdx = k;
  }

  let delta99: number;
  let endIdx: number;
  if (reachedIdx < 0) {
    delta99 = wallDist[n - 1];
    endIdx = n - 1;
  } else if (reachedIdx === 0) {
    delta99 = wallDist[0];
    endIdx = 1;
  } else {
    const frac = (0.99 - f[reachedIdx - 1]) / Math.max(f[reachedIdx] - f[reachedIdx - 1], 1e-14);
    delta99 = wallDist[reachedIdx - 1] + frac * (wallDist[reachedIdx] - wallDist[reachedIdx - 1]);
    endIdx = reachedIdx;
  }

  let deltaStar = 0.0;
  let theta = 0.0;
  for (let k = 0; k < endIdx; k++) {
    const ds = wallDist[k + 1] - wallDist[k];
    const f0 = Math.max(0.0, Math.min(1.0, f[k]));
    const f1 = Math.max(0.0, Math.min(1.0, f[k + 1]));
    deltaStar += 0.5 * (1.0 - f0 + (1.0 - f1)) * ds;
    theta += 0.5 * (f0 * (1.0 - f0) + f1 * (1.0 - f1)) * ds;
  }
  const shapeFactor = theta > 1e-14 ? deltaStar / theta : 0.0;

  const startsAtZero = Math.abs(wallDist[0]) < 1e-14;
  const spacing = startsAtZero ? 2.0 * wallDist[1] : 2.0 * wallDist[0];
  const u1 = startsAtZero ? uProfile[1] : uProfile[0];
  const u2 = startsAtZero ? uProfile[2] : uProfile[1];
  const { tauW, cf } = wallShearSecondOrder(u1, u2, uWall, spacing, nuWall, inwardSign);

  let nodesIn = 0;
  for (let k = 0; k < n; k++) {
    if (wallDist[k] > 0.0 && wallDist[k] <= delta99) nodesIn++;
  }

  return {
    delta99,
    deltaStar,
    theta,
    shapeFactor,
    tauW,
    cf,
    uEdge: uEdgeVal,
    nodesInDelta99: nodesIn,
    resolved: nodesIn >= minNodesResolved,
  };
}

export function cavityLidBoundaryLayer(res: FlowResult, xTarget = 0.5): BoundaryLayerMetrics {
  const g = res.caseSpec.grid;
  const { y, u } = sampleCenterlineU(res, xTarget);
  const n = y.length;
  const sInward = new Float64Array(n);
  const uInward = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    sInward[k] = g.ly - y[n - 1 - k];
    uInward[k] = u[n - 1 - k];
  }
  // Molecular viscosity at the no-slip lid wall (nu_t = 0 at y = ly)
  const nuWall = 1.0 / res.caseSpec.reynolds;
  return extractBoundaryLayer(sInward, uInward, nuWall, uInward[0], 0.0, 5, -1.0);
}

export function cavityBottomBoundaryLayer(res: FlowResult, xTarget = 0.5): BoundaryLayerMetrics {
  const { y, u } = sampleCenterlineU(res, xTarget);
  let uMin = Infinity;
  for (let k = 0; k < u.length; k++) if (u[k] < uMin) uMin = u[k];
  const nuWall = 1.0 / res.caseSpec.reynolds;
  return extractBoundaryLayer(y, u, nuWall, 0.0, uMin, 5, 1.0);
}

export function wallShearAndPressureAlongHorizontalWall(
  res: FlowResult,
  wall: 'south' | 'north' = 'south',
  jWall?: number,
  uWall = 0.0,
  pRef = 0.0
): WallCurve {
  const g = res.caseSpec.grid;
  const { nx, ny, dy, xc, fluidMask, solidMask } = g;
  const nxU = nx + 1;
  const nuWall = 1.0 / res.caseSpec.reynolds;

  const j0 = wall === 'south' ? (jWall ?? 0) : (jWall ?? ny - 1);
  const j1 = wall === 'south' ? Math.min(j0 + 1, ny - 1) : Math.max(j0 - 1, 0);

  const validIdx: number[] = [];
  for (let i = 0; i < nx; i++) {
    let ok = Boolean(fluidMask[j0 * nx + i] && fluidMask[j1 * nx + i]);
    if (wall === 'south' && j0 > 0) {
      ok = ok && Boolean(solidMask[(j0 - 1) * nx + i]);
    }
    if (ok) validIdx.push(i);
  }

  const m = validIdx.length;
  const xOut = new Float64Array(m);
  const cfOut = new Float64Array(m);
  const cpOut = new Float64Array(m);

  const isFreeSlipWall =
    (wall === 'north' && res.caseSpec.north.kind === 'slip') ||
    (wall === 'south' && j0 === 0 && res.caseSpec.south.kind === 'slip');

  for (let k = 0; k < m; k++) {
    const i = validIdx[k];
    xOut[k] = xc[i];
    if (isFreeSlipWall) {
      cfOut[k] = 0.0;
    } else {
      const u1 = 0.5 * (res.u[j0 * nxU + i] + res.u[j0 * nxU + i + 1]);
      const u2 = 0.5 * (res.u[j1 * nxU + i] + res.u[j1 * nxU + i + 1]);
      // For moving lid (uWall != 0 on north wall), tau_w inward sign gives positive drag on lid
      const dudn = (9.0 * u1 - u2 - 8.0 * uWall) / (3.0 * dy);
      const tauW = uWall !== 0.0 ? -nuWall * dudn : nuWall * dudn;
      cfOut[k] = 2.0 * tauW;
    }
    // Extrapolate cell-centered pressure to wall face (dp/dn = 0 -> p_wall = p[j0, i]), Cp = 2*(p - pRef)
    cpOut[k] = 2.0 * (res.p[j0 * nx + i] - pRef);
  }

  return { x: xOut, cf: cfOut, cp: cpOut };
}

function zeroCrossings(x: Float64Array, values: Float64Array, transition: 'pos_to_neg' | 'neg_to_pos'): number[] {
  const out: number[] = [];
  for (let k = 0; k < values.length - 1; k++) {
    const v0 = values[k];
    const v1 = values[k + 1];
    const cond = transition === 'pos_to_neg' ? v0 > 0.0 && v1 <= 0.0 : v0 < 0.0 && v1 >= 0.0;
    if (cond && Math.abs(v1 - v0) > 1e-15) {
      const frac = -v0 / (v1 - v0);
      out.push(x[k] + frac * (x[k + 1] - x[k]));
    }
  }
  return out;
}

export function computeChannelMassBalance(res: FlowResult): {
  qIn: number;
  qOut: number;
  relError: number;
} {
  const g = res.caseSpec.grid;
  const nxU = g.nx + 1;
  let qIn = 0.0;
  let qOut = 0.0;
  for (let j = 0; j < g.ny; j++) {
    if (g.fluidMask[j * g.nx]) qIn += res.u[j * nxU] * g.dy;
    if (g.fluidMask[j * g.nx + g.nx - 1]) qOut += res.u[j * nxU + g.nx] * g.dy;
  }
  const relError = Math.abs(qOut - qIn) / Math.max(Math.abs(qIn), 1e-14);
  return { qIn, qOut, relError };
}

function resolveCaseTopAndProfile(res: FlowResult): {
  topBc: TopBoundaryKind;
  inletProfile: InletProfileKind;
} {
  const meta = res.caseSpec.metadata;
  const topBc: TopBoundaryKind =
    meta.topBc ?? (res.caseSpec.north.kind === 'slip' ? 'slip' : 'wall');
  const inletProfile: InletProfileKind =
    meta.inletProfile ?? (topBc === 'slip' ? 'half_poiseuille' : 'poiseuille');
  return { topBc, inletProfile };
}

function expectedOutletVelocity(
  eta: number,
  uMeanOut: number,
  inletProfile: InletProfileKind
): number {
  return inletProfile === 'half_poiseuille'
    ? 1.5 * uMeanOut * eta * (2.0 - eta)
    : 6.0 * uMeanOut * eta * (1.0 - eta);
}

function outletCfTheory(
  uMeanOut: number,
  hOut: number,
  reynolds: number,
  inletProfile: InletProfileKind
): number {
  const coeff = inletProfile === 'half_poiseuille' ? 6.0 : 12.0;
  return (coeff * uMeanOut) / (hOut * reynolds);
}

function channelPressureDrop(res: FlowResult): number {
  const g = res.caseSpec.grid;
  const { nx, ny, fluidMask } = g;
  let sumIn = 0.0;
  let cntIn = 0;
  let sumOut = 0.0;
  let cntOut = 0;
  for (let j = 0; j < ny; j++) {
    if (fluidMask[j * nx]) {
      sumIn += res.p[j * nx];
      cntIn++;
    }
    if (fluidMask[j * nx + nx - 1]) {
      sumOut += res.p[j * nx + nx - 1];
      cntOut++;
    }
  }
  const pIn = cntIn > 0 ? sumIn / cntIn : 0.0;
  const pOut = cntOut > 0 ? sumOut / cntOut : 0.0;
  return pIn - pOut;
}

function maxFloat64(arr: Float64Array): number {
  let m = -Infinity;
  for (let k = 0; k < arr.length; k++) {
    if (arr[k] > m) m = arr[k];
  }
  return Number.isFinite(m) ? m : 0.0;
}

function minFloat64(arr: Float64Array): number {
  let m = Infinity;
  for (let k = 0; k < arr.length; k++) {
    if (arr[k] < m) m = arr[k];
  }
  return Number.isFinite(m) ? m : 0.0;
}

export function extractBfsMetrics(res: FlowResult, precomputedPsi?: Float64Array) {
  const meta = res.caseSpec.metadata;
  const g = res.caseSpec.grid;
  const hChan = meta.channelHeight ?? g.ly;
  const hStep = meta.stepHeight ?? 0.5 * g.ly;
  const xStep = meta.xStep ?? 0.0;
  const uMeanIn = meta.meanInletVelocity ?? res.caseSpec.referenceVelocity;
  const { topBc, inletProfile } = resolveCaseTopAndProfile(res);

  const south = wallShearAndPressureAlongHorizontalWall(res, 'south', 0);
  const xsMask: number[] = [];
  const cfsMask: number[] = [];
  for (let k = 0; k < south.x.length; k++) {
    if (south.x[k] > xStep + g.dx) {
      xsMask.push(south.x[k]);
      cfsMask.push(south.cf[k]);
    }
  }
  const reattachS = zeroCrossings(new Float64Array(xsMask), new Float64Array(cfsMask), 'neg_to_pos');
  const primary = reattachS.filter((xr) => xr - xStep > 0.3 * hStep);
  const x1 = primary.length > 0 ? primary[0] - xStep : null;

  // Upper-wall separation bubble only exists when north is a no-slip wall
  let x2: number | null = null;
  let x3: number | null = null;
  if (topBc === 'wall') {
    const north = wallShearAndPressureAlongHorizontalWall(res, 'north', g.ny - 1);
    const xnMask: number[] = [];
    const cfnMask: number[] = [];
    for (let k = 0; k < north.x.length; k++) {
      if (north.x[k] > xStep + g.dx) {
        xnMask.push(north.x[k]);
        cfnMask.push(north.cf[k]);
      }
    }
    const xnArr = new Float64Array(xnMask);
    const cfnArr = new Float64Array(cfnMask);
    const sepN = zeroCrossings(xnArr, cfnArr, 'pos_to_neg');
    const reattN = zeroCrossings(xnArr, cfnArr, 'neg_to_pos');
    x2 = sepN.length > 0 ? sepN[0] - xStep : null;
    const x3Cand = x2 !== null ? reattN.filter((xr) => xr - xStep > x2!) : [];
    x3 = x3Cand.length > 0 ? x3Cand[0] - xStep : null;
  }

  const { relError } = computeChannelMassBalance(res);

  const uMeanOut = (uMeanIn * (hChan - hStep)) / hChan;
  const nxU = g.nx + 1;
  let sumSq = 0.0;
  for (let j = 0; j < g.ny; j++) {
    const eta = g.yu[j] / hChan;
    const uPois = expectedOutletVelocity(eta, uMeanOut, inletProfile);
    const diff = res.u[j * nxU + g.nx] - uPois;
    sumSq += diff * diff;
  }
  const poisRmse = Math.sqrt(sumSq / g.ny);
  const psi = precomputedPsi ?? computeStreamfunction(res);
  const expansionRatio = meta.expansionRatio ?? hChan / (hChan - hStep);
  const isErturkGeometry = topBc === 'wall' && Math.abs(hStep / hChan - 0.5) < 0.01;

  return {
    x1OverH: x1 !== null ? x1 / hChan : null,
    x1OverStep: x1 !== null ? x1 / hStep : null,
    x2OverH: x2 !== null ? x2 / hChan : null,
    x3OverH: x3 !== null ? x3 / hChan : null,
    erturkRef: isErturkGeometry ? interpolateErturkX1OverStep(res.caseSpec.reynolds) : null,
    pressureDrop: channelPressureDrop(res),
    uMax: maxFloat64(res.u),
    psiMin: minFloat64(psi),
    cfOutletTheory: outletCfTheory(uMeanOut, hChan, res.caseSpec.reynolds, inletProfile),
    massErrorRel: relError,
    outletPoiseuilleRmse: poisRmse,
    stepHeight: hStep,
    expansionRatio,
    xStep,
    topBc,
    inletProfile,
  };
}

export function extractFfsMetrics(res: FlowResult, precomputedPsi?: Float64Array) {
  const meta = res.caseSpec.metadata;
  const g = res.caseSpec.grid;
  const hChan = meta.channelHeight ?? g.ly;
  const hStep = meta.stepHeight ?? 0.5 * g.ly;
  const xStep = meta.xStep ?? 0.0;
  const jStep = meta.jStep ?? 0;
  const iStep = meta.iStep ?? 0;
  const uMeanIn = meta.meanInletVelocity ?? 1.0;
  const { topBc, inletProfile } = resolveCaseTopAndProfile(res);

  const south = wallShearAndPressureAlongHorizontalWall(res, 'south', 0);
  const xUp: number[] = [];
  const cfUp: number[] = [];
  for (let k = 0; k < south.x.length; k++) {
    if (south.x[k] < xStep - g.dx) {
      xUp.push(south.x[k]);
      cfUp.push(south.cf[k]);
    }
  }
  const sepUp = zeroCrossings(new Float64Array(xUp), new Float64Array(cfUp), 'pos_to_neg');
  const xSepUp = sepUp.length > 0 ? xStep - sepUp[sepUp.length - 1] : null;

  // Vertical step face reattachment height
  let yReatt: number | null = null;
  if (jStep > 2 && iStep > 0) {
    const yFace = new Float64Array(jStep - 1);
    const vFace = new Float64Array(jStep - 1);
    for (let j = 1; j < jStep; j++) {
      yFace[j - 1] = g.yv[j];
      vFace[j - 1] = res.v[j * g.nx + (iStep - 1)];
    }
    const ry = zeroCrossings(yFace, vFace, 'neg_to_pos');
    if (ry.length > 0) yReatt = ry[0];
  }

  // Top-of-step separation bubble
  const stepTop = wallShearAndPressureAlongHorizontalWall(res, 'south', jStep);
  const xTop: number[] = [];
  const cfTop: number[] = [];
  for (let k = 0; k < stepTop.x.length; k++) {
    if (stepTop.x[k] > xStep + g.dx) {
      xTop.push(stepTop.x[k]);
      cfTop.push(stepTop.cf[k]);
    }
  }
  const reattTop = zeroCrossings(new Float64Array(xTop), new Float64Array(cfTop), 'neg_to_pos');
  const xReattTop = reattTop.length > 0 ? reattTop[0] - xStep : null;

  const { relError } = computeChannelMassBalance(res);

  const hOut = hChan - hStep;
  const uMeanOut = (uMeanIn * hChan) / hOut;
  const nxU = g.nx + 1;
  let sumSq = 0.0;
  const count = g.ny - jStep;
  for (let j = jStep; j < g.ny; j++) {
    const eta = (g.yu[j] - hStep) / hOut;
    const uPois = expectedOutletVelocity(eta, uMeanOut, inletProfile);
    const diff = res.u[j * nxU + g.nx] - uPois;
    sumSq += diff * diff;
  }
  const poisRmse = count > 0 ? Math.sqrt(sumSq / count) : 0.0;

  const psi = precomputedPsi ?? computeStreamfunction(res);
  let psiMinUpstream = 0.0;
  for (let j = 0; j <= g.ny; j++) {
    const row = j * nxU;
    for (let i = 0; i <= Math.min(iStep, g.nx); i++) {
      if (psi[row + i] < psiMinUpstream) psiMinUpstream = psi[row + i];
    }
  }
  let psiMinTop = 0.0;
  for (let j = jStep; j <= g.ny; j++) {
    const row = j * nxU;
    for (let i = Math.max(0, iStep); i <= g.nx; i++) {
      if (psi[row + i] < psiMinTop) psiMinTop = psi[row + i];
    }
  }
  const contractionRatio = meta.contractionRatio ?? hChan / hOut;

  return {
    xSepUpstreamOverStep: xSepUp !== null ? xSepUp / hStep : null,
    yReattachStepOverStep: yReatt !== null ? yReatt / hStep : null,
    xReattachTopOverStep: xReattTop !== null ? xReattTop / hStep : null,
    pressureDrop: channelPressureDrop(res),
    uMax: maxFloat64(res.u),
    psiMin: minFloat64(psi),
    psiMinUpstream,
    psiMinTop,
    cfOutletTheory: outletCfTheory(uMeanOut, hOut, res.caseSpec.reynolds, inletProfile),
    massErrorRel: relError,
    outletPoiseuilleRmse: poisRmse,
    stepHeight: hStep,
    contractionRatio,
    xStep,
    topBc,
    inletProfile,
  };
}

/** Package complete diagnostics & render-ready fields for UI / Web Worker output. */
export function buildDiagnosticsPayload(
  res: FlowResult,
  regime: FlowRegime,
  closureLabel: string,
  isPreview = false
): FdmDiagnosticsPayload {
  const g = res.caseSpec.grid;
  const { nx, ny } = g;
  const nCells = ny * nx;
  const nxU = nx + 1;
  const nuLam = 1.0 / res.caseSpec.reynolds;

  const uc = new Float64Array(nCells);
  const vc = new Float64Array(nCells);
  const speed = new Float64Array(nCells);
  const nuRatio = new Float64Array(nCells);

  let speedMax = 0.0;
  let pMin = Infinity;
  let pMax = -Infinity;
  let nuRatioMax = 1.0;

  for (let j = 0; j < ny; j++) {
    const rowC = j * nx;
    const rowU = j * nxU;
    const rowV0 = j * nx;
    const rowV1 = (j + 1) * nx;
    for (let i = 0; i < nx; i++) {
      const k = rowC + i;
      if (!g.fluidMask[k]) {
        nuRatio[k] = 1.0;
        continue;
      }
      const uVal = 0.5 * (res.u[rowU + i] + res.u[rowU + i + 1]);
      const vVal = 0.5 * (res.v[rowV0 + i] + res.v[rowV1 + i]);
      const spd = Math.hypot(uVal, vVal);
      const nr = res.nuEff[k] / nuLam;
      uc[k] = uVal;
      vc[k] = vVal;
      speed[k] = spd;
      nuRatio[k] = nr;
      if (spd > speedMax) speedMax = spd;
      const pv = res.p[k];
      if (pv < pMin) pMin = pv;
      if (pv > pMax) pMax = pv;
      if (nr > nuRatioMax) nuRatioMax = nr;
    }
  }
  if (!Number.isFinite(pMin)) {
    pMin = 0;
    pMax = 0;
  }

  const vorticity = computeVorticity(res);
  let vortMaxAbs = 0.0;
  for (let k = 0; k < vorticity.length; k++) {
    const a = Math.abs(vorticity[k]);
    if (a > vortMaxAbs) vortMaxAbs = a;
  }

  const psi = computeStreamfunction(res);
  let psiMin = Infinity;
  let psiMax = -Infinity;
  for (let k = 0; k < psi.length; k++) {
    const v = psi[k];
    if (v < psiMin) psiMin = v;
    if (v > psiMax) psiMax = v;
  }

  const { topBc, inletProfile } = resolveCaseTopAndProfile(res);

  // Reference inlet pressure for channel/steps so Cp(x) starts cleanly near 0 at inlet/step
  let pRef = 0.0;
  if (res.caseSpec.kind === 'bfs') {
    const jStepBfs = res.caseSpec.metadata.jStep ?? Math.floor(0.5 * ny);
    const jMid = Math.min(ny - 1, Math.max(jStepBfs, Math.floor(0.5 * (jStepBfs + ny))));
    pRef = res.p[jMid * nx];
  } else if (res.caseSpec.kind === 'ffs') {
    const jMid = Math.floor(0.5 * ny);
    pRef = res.p[jMid * nx];
  }

  const kind = res.caseSpec.kind;
  let primaryWall: WallCurve;
  let secondaryWall: WallCurve | undefined;
  let stepTopWall: WallCurve | undefined;
  let centerlineU: { y: Float64Array; u: Float64Array } | undefined;
  let centerlineV: { x: Float64Array; v: Float64Array } | undefined;
  let outletProfile: { y: Float64Array; u: Float64Array; uAnalytical: Float64Array } | undefined;
  let cavityMetrics: FdmDiagnosticsPayload['cavityMetrics'];
  let bfsMetrics: FdmDiagnosticsPayload['bfsMetrics'];
  let ffsMetrics: FdmDiagnosticsPayload['ffsMetrics'];

  if (kind === 'cavity') {
    // Primary wall for Cavity: moving top lid Cf(x) (+ bottom wall as secondary)
    primaryWall = wallShearAndPressureAlongHorizontalWall(res, 'north', ny - 1, 1.0, 0.0);
    secondaryWall = wallShearAndPressureAlongHorizontalWall(res, 'south', 0, 0.0, 0.0);
    centerlineU = sampleCenterlineU(res, 0.5);
    centerlineV = sampleCenterlineV(res, 0.5);

    const vortex = findPrimaryVortex(res, psi);
    const lidBL = cavityLidBoundaryLayer(res, 0.5);
    const bottomBL = cavityBottomBoundaryLayer(res, 0.5);

    const ghiaRefRe = nearestGhiaRe(res.caseSpec.reynolds);
    let ghiaRmseU: number | null = null;
    let ghiaRmseV: number | null = null;
    if (ghiaRefRe !== null) {
      const uAtGhia = interp1D(GHIA_Y, centerlineU.y, centerlineU.u);
      const refU = GHIA_U[ghiaRefRe];
      let su = 0.0;
      for (let k = 0; k < GHIA_Y.length; k++) {
        const d = uAtGhia[k] - refU[k];
        su += d * d;
      }
      ghiaRmseU = Math.sqrt(su / GHIA_Y.length);

      const vAtGhia = interp1D(GHIA_X, centerlineV.x, centerlineV.v);
      const refV = GHIA_V[ghiaRefRe];
      const bad = GHIA_V_TYPO_INDICES[ghiaRefRe] ?? [];
      let sv = 0.0;
      let cnt = 0;
      for (let k = 0; k < GHIA_X.length; k++) {
        if (bad.includes(k)) continue;
        const d = vAtGhia[k] - refV[k];
        sv += d * d;
        cnt++;
      }
      ghiaRmseV = cnt > 0 ? Math.sqrt(sv / cnt) : null;
    }

    cavityMetrics = { vortex, lidBL, bottomBL, ghiaRmseU, ghiaRmseV, ghiaRefRe };
  } else if (kind === 'bfs') {
    primaryWall = wallShearAndPressureAlongHorizontalWall(res, 'south', 0, 0.0, pRef);
    secondaryWall = wallShearAndPressureAlongHorizontalWall(res, 'north', ny - 1, 0.0, pRef);
    bfsMetrics = extractBfsMetrics(res, psi);

    const hChan = res.caseSpec.metadata.channelHeight ?? g.ly;
    const hStep = res.caseSpec.metadata.stepHeight ?? 0.5 * g.ly;
    const uMeanOut = ((res.caseSpec.metadata.meanInletVelocity ?? 1.0) * (hChan - hStep)) / hChan;
    const yOut = new Float64Array(ny + 2);
    const uOut = new Float64Array(ny + 2);
    const uAna = new Float64Array(ny + 2);
    yOut[0] = 0.0;
    yOut[ny + 1] = hChan;
    for (let j = 0; j < ny; j++) {
      yOut[j + 1] = g.yu[j];
      uOut[j + 1] = res.u[j * nxU + nx];
      const eta = g.yu[j] / hChan;
      uAna[j + 1] = expectedOutletVelocity(eta, uMeanOut, inletProfile);
    }
    if (topBc === 'slip') {
      uOut[ny + 1] = res.u[(ny - 1) * nxU + nx];
      uAna[ny + 1] = expectedOutletVelocity(1.0, uMeanOut, inletProfile);
    }
    outletProfile = { y: yOut, u: uOut, uAnalytical: uAna };
  } else {
    // FFS (or channel)
    const jStep = res.caseSpec.metadata.jStep ?? 0;
    primaryWall = wallShearAndPressureAlongHorizontalWall(res, 'south', 0, 0.0, pRef);
    secondaryWall = wallShearAndPressureAlongHorizontalWall(res, 'north', ny - 1, 0.0, pRef);
    if (jStep > 0) {
      stepTopWall = wallShearAndPressureAlongHorizontalWall(res, 'south', jStep, 0.0, pRef);
    }
    ffsMetrics = extractFfsMetrics(res, psi);

    const hChan = res.caseSpec.metadata.channelHeight ?? g.ly;
    const hStep = res.caseSpec.metadata.stepHeight ?? 0.5 * g.ly;
    const hOut = hChan - hStep;
    const uMeanOut = ((res.caseSpec.metadata.meanInletVelocity ?? 1.0) * hChan) / hOut;
    const m = ny - jStep + 2;
    const yOut = new Float64Array(m);
    const uOut = new Float64Array(m);
    const uAna = new Float64Array(m);
    yOut[0] = hStep;
    yOut[m - 1] = hChan;
    for (let j = jStep; j < ny; j++) {
      const idx = j - jStep + 1;
      yOut[idx] = g.yu[j];
      uOut[idx] = res.u[j * nxU + nx];
      const eta = (g.yu[j] - hStep) / hOut;
      uAna[idx] = expectedOutletVelocity(eta, uMeanOut, inletProfile);
    }
    if (topBc === 'slip') {
      uOut[m - 1] = res.u[(ny - 1) * nxU + nx];
      uAna[m - 1] = expectedOutletVelocity(1.0, uMeanOut, inletProfile);
    }
    outletProfile = { y: yOut, u: uOut, uAnalytical: uAna };
  }

  return {
    kind,
    regime,
    topBc,
    inletProfile,
    closureLabel,
    reynolds: res.caseSpec.reynolds,
    nx,
    ny,
    lx: g.lx,
    ly: g.ly,
    dx: g.dx,
    dy: g.dy,
    xc: g.xc,
    yc: g.yc,
    solidMask: g.solidMask,
    u: res.u,
    v: res.v,
    uc,
    vc,
    speed,
    p: res.p,
    nuRatio,
    vorticity,
    psi,
    psiMin,
    psiMax,
    speedMax,
    pMin,
    pMax,
    vortMaxAbs,
    nuRatioMax,
    converged: res.converged,
    isPreview,
    steps: res.steps,
    residualLinf: res.residualLinf,
    maxDiv: res.maxDiv,
    wallTimeMs: res.wallTimeMs,
    primaryWall,
    secondaryWall,
    stepTopWall,
    centerlineU,
    centerlineV,
    outletProfile,
    cavityMetrics,
    bfsMetrics,
    ffsMetrics,
  };
}
