/**
 * Linear-vortex / constant-source / linear-source 2D panel method kernels,
 * inviscid streamfunction AIC solve, wake streamline construction, and
 * transpiration velocity-mass sensitivity matrix `ue_m` (`mfoil.py` exact port).
 */

import { computeTEInfo, spaceGeom, type PanelGeometry } from './geometry.ts';
import { cosd, luFactor, luSolveMulti, sind } from './math.ts';

export interface InviscidSolution {
  N: number;
  /** Row-major `(N+1) x (N+1)` aerodynamic influence matrix */
  AIC: Float64Array;
  /** Cached LU factors of AIC for fast `ue_m` build */
  aicFactors: ReturnType<typeof luFactor>;
  /** Reference vortex strengths at alpha = 0 deg (`gamref0`) and 90 deg (`gamref90`) */
  gamref0: Float64Array;
  gamref90: Float64Array;
  /** Current vortex strengths at operating alpha */
  gam: Float64Array;
  /** Stagnation point arc-length, coordinates, panel indices, and sensitivities */
  sstag: number;
  xstag: number;
  ystag: number;
  sstag_g: [number, number];
  sstag_ue: [number, number];
  Istag: [number, number];
  sgnue: Float64Array;
  xi: Float64Array;
  /** Wake inviscid edge velocities */
  uewi: Float64Array;
  uewiref0: Float64Array;
  uewiref90: Float64Array;
}

export interface WakeGeometry {
  N: number;
  x: Float64Array;
  y: Float64Array;
  s: Float64Array;
  tx: Float64Array;
  ty: Float64Array;
}

interface PanelLocal {
  tx: number;
  ty: number;
  nx: number;
  ny: number;
  x: number;
  z: number;
  d: number;
  r1: number;
  r2: number;
  theta1: number;
  theta2: number;
}

const INV_2PI = 0.5 / Math.PI;
const INV_4PI = 0.25 / Math.PI;
const EP = 1e-9;

function panelInfo(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): PanelLocal {
  const dx = xj2 - xj1;
  const dz = zj2 - zj1;
  const d = Math.hypot(dx, dz);
  const invD = 1.0 / d;
  const tx = dx * invD;
  const ty = dz * invD;
  const nx = -ty;
  const ny = tx;
  const rx = xi - xj1;
  const rz = zi - zj1;
  const x = rx * tx + rz * ty;
  const z = rx * nx + rz * ny;
  const r1 = Math.hypot(x, z);
  const r2 = Math.hypot(x - d, z);
  const theta1 = Math.atan2(z, x);
  const theta2 = Math.atan2(z, x - d);
  return { tx, ty, nx, ny, x, z, d, r1, r2, theta1, theta2 };
}

export function panelLinvortexVelocity(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number,
  onmid: boolean
): [number, number, number, number] {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  let ug1: number, ug2: number, wg1: number, wg2: number;
  if (onmid) {
    ug1 = 0.25;
    ug2 = 0.25;
    wg1 = -INV_2PI;
    wg2 = INV_2PI;
  } else {
    const dt = p.theta2 - p.theta1;
    const logr12 = Math.log(p.r1 / p.r2);
    const t1u = dt * INV_2PI;
    const t2u = (2 * p.z * logr12 - 2 * p.x * dt) * (INV_4PI / p.d);
    ug1 = t1u + t2u;
    ug2 = -t2u;
    const t1w = -logr12 * INV_2PI;
    const t2w = (p.x * logr12 - p.d + p.z * dt) * (INV_2PI / p.d);
    wg1 = t1w + t2w;
    wg2 = -t2w;
  }
  return [
    ug1 * p.tx + wg1 * p.nx,
    ug1 * p.ty + wg1 * p.ny,
    ug2 * p.tx + wg2 * p.nx,
    ug2 * p.ty + wg2 * p.ny,
  ];
}

export function panelLinvortexStream(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): [number, number] {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  const logr1 = p.r1 < EP ? 0.0 : Math.log(p.r1);
  const logr2 = p.r2 < EP ? 0.0 : Math.log(p.r2);
  const P1 = INV_2PI * (p.z * (p.theta2 - p.theta1) - p.d + p.x * logr1 - (p.x - p.d) * logr2);
  const r12 = p.r1 * p.r1;
  const r22 = p.r2 * p.r2;
  const P2 = p.x * P1 + INV_2PI * (0.5 * r22 * logr2 - 0.5 * r12 * logr1 - 0.25 * r22 + 0.25 * r12);
  const invD = 1.0 / p.d;
  return [P1 - P2 * invD, P2 * invD];
}

export function panelConstsourceVelocity(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): [number, number] {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  let logr1: number;
  let logr2: number;
  let th1 = p.theta1;
  let th2 = p.theta2;
  if (p.r1 < EP) {
    logr1 = 0;
    th1 = Math.PI;
    th2 = Math.PI;
  } else {
    logr1 = Math.log(p.r1);
  }
  if (p.r2 < EP) {
    logr2 = 0;
    th1 = 0;
    th2 = 0;
  } else {
    logr2 = Math.log(p.r2);
  }
  const u = INV_2PI * (logr1 - logr2);
  const w = INV_2PI * (th2 - th1);
  return [u * p.tx + w * p.nx, u * p.ty + w * p.ny];
}

export function panelConstsourceStream(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): number {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  let logr1: number;
  let logr2: number;
  let th1 = p.theta1;
  let th2 = p.theta2;
  if (p.r1 < EP) {
    logr1 = 0;
    th1 = Math.PI;
    th2 = Math.PI;
  } else {
    logr1 = Math.log(p.r1);
  }
  if (p.r2 < EP) {
    logr2 = 0;
    th1 = 0;
    th2 = 0;
  } else {
    logr2 = Math.log(p.r2);
  }
  let P = (p.x * (th1 - th2) + p.d * th2 + p.z * logr1 - p.z * logr2) * INV_2PI;
  P = th1 + th2 > Math.PI ? P - 0.25 * p.d : P + 0.75 * p.d;
  return P;
}

export function panelLinsourceVelocity(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): [number, number, number, number] {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  const logr12 = Math.log(p.r1 / p.r2);
  const dt = p.theta2 - p.theta1;
  const invD = 1.0 / p.d;
  const t1u = logr12 * INV_2PI;
  const t2u = (p.x * logr12 - p.d + p.z * dt) * (INV_2PI * invD);
  const ug1 = t1u - t2u;
  const ug2 = t2u;
  const t1w = dt * INV_2PI;
  const t2w = (-p.z * logr12 + p.x * dt) * (INV_2PI * invD);
  const wg1 = t1w - t2w;
  const wg2 = t2w;
  return [
    ug1 * p.tx + wg1 * p.nx,
    ug1 * p.ty + wg1 * p.ny,
    ug2 * p.tx + wg2 * p.nx,
    ug2 * p.ty + wg2 * p.ny,
  ];
}

export function panelLinsourceStream(
  xj1: number,
  zj1: number,
  xj2: number,
  zj2: number,
  xi: number,
  zi: number
): [number, number] {
  const p = panelInfo(xj1, zj1, xj2, zj2, xi, zi);
  let th1 = p.theta1 < 0 ? p.theta1 + 2 * Math.PI : p.theta1;
  let th2 = p.theta2 < 0 ? p.theta2 + 2 * Math.PI : p.theta2;
  let logr1: number;
  let logr2: number;
  if (p.r1 < EP) {
    logr1 = 0;
    th1 = Math.PI;
    th2 = Math.PI;
  } else {
    logr1 = Math.log(p.r1);
  }
  if (p.r2 < EP) {
    logr2 = 0;
    th1 = 0;
    th2 = 0;
  } else {
    logr2 = Math.log(p.r2);
  }
  const P1 = INV_2PI * (p.x * (th1 - th2) + th2 * p.d + p.z * logr1 - p.z * logr2);
  const P2 = p.x * P1 + INV_2PI * (0.5 * p.r2 * p.r2 * th2 - 0.5 * p.r1 * p.r1 * th1 - 0.5 * p.z * p.d);
  const invD = 1.0 / p.d;
  return [P1 - P2 * invD, P2 * invD];
}

/**
 * Evaluate inviscid velocity at `(px, py)` induced by airfoil panels + vortex distribution `G` + freestream.
 */
export function inviscidVelocity(
  foil: PanelGeometry,
  G: Float64Array,
  Vinf: number,
  alphaDeg: number,
  px: number,
  py: number,
  vxGOut?: Float64Array,
  vyGOut?: Float64Array
): [number, number] {
  const N = foil.N;
  const fx = foil.x;
  const fy = foil.y;
  let vx = 0;
  let vy = 0;
  if (vxGOut && vyGOut) {
    vxGOut.fill(0);
    vyGOut.fill(0);
  }

  const te = computeTEInfo(fx, fy, N);

  for (let j = 0; j < N - 1; j++) {
    const [ax, ay, bx, by] = panelLinvortexVelocity(
      fx[j],
      fy[j],
      fx[j + 1],
      fy[j + 1],
      px,
      py,
      false
    );
    vx += ax * G[j] + bx * G[j + 1];
    vy += ay * G[j] + by * G[j + 1];
    if (vxGOut && vyGOut) {
      vxGOut[j] += ax;
      vyGOut[j] += ay;
      vxGOut[j + 1] += bx;
      vyGOut[j + 1] += by;
    }
  }

  // TE source panel
  const [csx, csy] = panelConstsourceVelocity(fx[N - 1], fy[N - 1], fx[0], fy[0], px, py);
  const f1x = csx * (-0.5 * te.tcp);
  const f1y = csy * (-0.5 * te.tcp);
  const f2x = csx * (0.5 * te.tcp);
  const f2y = csy * (0.5 * te.tcp);
  vx += f1x * G[0] + f2x * G[N - 1];
  vy += f1y * G[0] + f2y * G[N - 1];
  if (vxGOut && vyGOut) {
    vxGOut[0] += f1x;
    vyGOut[0] += f1y;
    vxGOut[N - 1] += f2x;
    vyGOut[N - 1] += f2y;
  }

  // TE vortex panel
  const [vax, vay, vbx, vby] = panelLinvortexVelocity(fx[N - 1], fy[N - 1], fx[0], fy[0], px, py, false);
  const sx = vax + vbx;
  const sy = vay + vby;
  const g1x = sx * (0.5 * te.tdp);
  const g1y = sy * (0.5 * te.tdp);
  const g2x = sx * (-0.5 * te.tdp);
  const g2y = sy * (-0.5 * te.tdp);
  vx += g1x * G[0] + g2x * G[N - 1];
  vy += g1y * G[0] + g2y * G[N - 1];
  if (vxGOut && vyGOut) {
    vxGOut[0] += g1x;
    vyGOut[0] += g1y;
    vxGOut[N - 1] += g2x;
    vyGOut[N - 1] += g2y;
  }

  vx += Vinf * cosd(alphaDeg);
  vy += Vinf * sind(alphaDeg);
  return [vx, vy];
}

/**
 * Assemble and solve the inviscid streamfunction AIC matrix for alpha = 0 and 90 deg (`build_gamma`).
 */
export function buildGamma(foil: PanelGeometry, chord: number, alphaDeg: number): InviscidSolution {
  const N = foil.N;
  const M = N + 1;
  const A = new Float64Array(M * M);
  const rhs = new Float64Array(M * 2);
  const fx = foil.x;
  const fy = foil.y;

  const te = computeTEInfo(fx, fy, N);
  const nogap = Math.abs(te.hTE) < 1e-10 * chord;

  for (let i = 0; i < N; i++) {
    const xi = fx[i];
    const zi = fy[i];
    const row = i * M;
    for (let j = 0; j < N - 1; j++) {
      const [aij, bij] = panelLinvortexStream(fx[j], fy[j], fx[j + 1], fy[j + 1], xi, zi);
      A[row + j] += aij;
      A[row + j + 1] += bij;
    }
    A[row + N] = -1.0;

    rhs[i * 2] = -zi;
    rhs[i * 2 + 1] = xi;

    const aSrc = panelConstsourceStream(fx[N - 1], fy[N - 1], fx[0], fy[0], xi, zi);
    A[row] += -aSrc * (0.5 * te.tcp);
    A[row + N - 1] += aSrc * (0.5 * te.tcp);

    const [aV, bV] = panelLinvortexStream(fx[N - 1], fy[N - 1], fx[0], fy[0], xi, zi);
    const ab = aV + bV;
    A[row] += -ab * (-0.5 * te.tdp);
    A[row + N - 1] += ab * (-0.5 * te.tdp);
  }

  if (nogap) {
    const r = (N - 1) * M;
    for (let j = 0; j < M; j++) A[r + j] = 0;
    A[r + 0] = 1;
    A[r + 1] = -2;
    A[r + 2] = 1;
    A[r + N - 3] = -1;
    A[r + N - 2] = 2;
    A[r + N - 1] = -1;
  }

  // Kutta condition
  A[N * M + 0] = 1.0;
  A[N * M + N - 1] = 1.0;

  const aicFactors = luFactor(A, M);
  const g = luSolveMulti(aicFactors, rhs, 2);

  const gamref0 = new Float64Array(N);
  const gamref90 = new Float64Array(N);
  const gam = new Float64Array(N);
  const ca = cosd(alphaDeg);
  const sa = sind(alphaDeg);
  const sgnue = new Float64Array(N);

  for (let i = 0; i < N; i++) {
    gamref0[i] = g[i * 2];
    gamref90[i] = g[i * 2 + 1];
    gam[i] = gamref0[i] * ca + gamref90[i] * sa;
    sgnue[i] = 1.0;
  }

  return {
    N,
    AIC: A,
    aicFactors,
    gamref0,
    gamref90,
    gam,
    sstag: 0,
    xstag: 0,
    ystag: 0,
    sstag_g: [0, 0],
    sstag_ue: [0, 0],
    Istag: [0, 0],
    sgnue,
    xi: new Float64Array(0),
    uewi: new Float64Array(0),
    uewiref0: new Float64Array(0),
    uewiref90: new Float64Array(0),
  };
}

/**
 * Construct predictor-corrector inviscid wake streamline behind TE (`build_wake`).
 */
export function buildWake(
  foil: PanelGeometry,
  isol: InviscidSolution,
  chord: number,
  wakelen: number,
  Vinf: number,
  alphaDeg: number
): WakeGeometry {
  const N = foil.N;
  const Nw = Math.ceil(N / 10 + 10 * wakelen);
  const ds1 = 0.5 * (foil.s[1] - foil.s[0] + foil.s[N - 1] - foil.s[N - 2]);
  const sv = spaceGeom(ds1, wakelen * chord, Nw);

  const xw = new Float64Array(Nw);
  const yw = new Float64Array(Nw);
  const txw = new Float64Array(Nw);
  const tyw = new Float64Array(Nw);
  const sw = new Float64Array(Nw);

  const x1 = foil.x[0];
  const y1 = foil.y[0];
  const xN = foil.x[N - 1];
  const yN = foil.y[N - 1];
  const xte = 0.5 * (x1 + xN);
  const yte = 0.5 * (y1 + yN);
  const nx = xN - x1;
  const ny = yN - y1;
  const tx = ny;
  const ty = -nx;
  if (tx <= 0) {
    throw new Error('Wrong wake direction; ensure airfoil contour is ordered clockwise (lower TE -> LE -> upper TE).');
  }

  xw[0] = xte + 1e-5 * tx * chord;
  yw[0] = yte + 1e-5 * ty * chord;
  const sTE = foil.s[N - 1];
  for (let i = 0; i < Nw; i++) sw[i] = sTE + sv[i];

  for (let i = 0; i < Nw - 1; i++) {
    let [v1x, v1y] = inviscidVelocity(foil, isol.gam, Vinf, alphaDeg, xw[i], yw[i]);
    const n1 = Math.hypot(v1x, v1y) || 1;
    v1x /= n1;
    v1y /= n1;
    txw[i] = v1x;
    tyw[i] = v1y;

    const ds = sv[i + 1] - sv[i];
    const pxPred = xw[i] + ds * v1x;
    const pyPred = yw[i] + ds * v1y;

    let [v2x, v2y] = inviscidVelocity(foil, isol.gam, Vinf, alphaDeg, pxPred, pyPred);
    const n2 = Math.hypot(v2x, v2y) || 1;
    v2x /= n2;
    v2y /= n2;
    txw[i + 1] = v2x;
    tyw[i + 1] = v2y;

    xw[i + 1] = xw[i] + ds * 0.5 * (v1x + v2x);
    yw[i + 1] = yw[i] + ds * 0.5 * (v1y + v2y);
  }

  const uewi = new Float64Array(Nw);
  const uewiref0 = new Float64Array(Nw);
  const uewiref90 = new Float64Array(Nw);

  for (let i = 0; i < Nw; i++) {
    const [vx, vy] = inviscidVelocity(foil, isol.gam, Vinf, alphaDeg, xw[i], yw[i]);
    uewi[i] = vx * txw[i] + vy * tyw[i];
    const [v0x, v0y] = inviscidVelocity(foil, isol.gamref0, Vinf, 0, xw[i], yw[i]);
    uewiref0[i] = v0x * txw[i] + v0y * tyw[i];
    const [v9x, v9y] = inviscidVelocity(foil, isol.gamref90, Vinf, 90, xw[i], yw[i]);
    uewiref90[i] = v9x * txw[i] + v9y * tyw[i];
  }

  isol.uewi = uewi;
  isol.uewiref0 = uewiref0;
  isol.uewiref90 = uewiref90;

  return { N: Nw, x: xw, y: yw, s: sw, tx: txw, ty: tyw };
}

/**
 * Locate leading-edge stagnation point from inviscid `gam` (`stagpoint_find`).
 */
export function stagpointFind(foil: PanelGeometry, wake: WakeGeometry, isol: InviscidSolution): void {
  const N = foil.N;
  let j = 0;
  for (; j < N; j++) {
    if (isol.gam[j] > 0) break;
  }
  if (j <= 0 || j >= N - 1) {
    throw new Error('Could not locate stagnation point on airfoil leading edge.');
  }

  isol.Istag = [j - 1, j];
  const g0 = isol.gam[j - 1];
  const g1 = isol.gam[j];
  const s0 = foil.s[j - 1];
  const s1 = foil.s[j];
  const den = g1 - g0;
  const w1 = g1 / den;
  const w2 = -g0 / den;

  isol.sstag = w1 * s0 + w2 * s1;
  isol.xstag = foil.x[j - 1] * w1 + foil.x[j] * w2;
  isol.ystag = foil.y[j - 1] * w1 + foil.y[j] * w2;
  const stg1 = (g1 * (s0 - s1)) / (den * den);
  isol.sstag_g = [stg1, -stg1];

  for (let i = 0; i < N; i++) {
    isol.sgnue[i] = i < j ? -1.0 : 1.0;
  }

  const xi = new Float64Array(N + wake.N);
  for (let i = 0; i < N; i++) xi[i] = Math.abs(foil.s[i] - isol.sstag);
  for (let i = 0; i < wake.N; i++) xi[N + i] = wake.s[i] - isol.sstag;
  isol.xi = xi;
}

/**
 * Compute inviscid tangential velocity `ueinv` on airfoil + wake nodes (`get_ueinv`).
 */
export function getUeInv(
  isol: InviscidSolution,
  wake: WakeGeometry,
  alphaDeg: number,
  viscous: boolean
): Float64Array {
  const ca = cosd(alphaDeg);
  const sa = sind(alphaDeg);
  const N = isol.N;
  const Nw = viscous ? wake.N : 0;
  const out = new Float64Array(N + Nw);

  for (let i = 0; i < N; i++) {
    out[i] = isol.sgnue[i] * (isol.gamref0[i] * ca + isol.gamref90[i] * sa);
  }
  if (viscous && Nw > 0) {
    out[N] = out[N - 1];
    for (let i = 1; i < Nw; i++) {
      out[N + i] = isol.uewiref0[i] * ca + isol.uewiref90[i] * sa;
    }
  }
  return out;
}

/**
 * Compute sensitivity matrices `ue_sigma` (`Nsys x (Nsys-2)`) and `ue_m` (`Nsys x Nsys`)
 * relating boundary-layer mass defect `m = ue * delta*` to edge velocity perturbations.
 */
export function calcUeM(
  foil: PanelGeometry,
  wake: WakeGeometry,
  isol: InviscidSolution
): { ueSigma: Float64Array; ueM: Float64Array } {
  const N = foil.N;
  const Nw = wake.N;
  const Nsrc = N + Nw - 2;
  const Nsys = N + Nw;
  const fx = foil.x;
  const fy = foil.y;
  const wx = wake.x;
  const wy = wake.y;
  const wtx = wake.tx;
  const wty = wake.ty;

  // Cgam: [Nw x N]
  const Cgam = new Float64Array(Nw * N);
  const vxG = new Float64Array(N);
  const vyG = new Float64Array(N);
  for (let i = 0; i < Nw; i++) {
    inviscidVelocity(foil, isol.gam, 0, 0, wx[i], wy[i], vxG, vyG);
    const row = i * N;
    const txi = wtx[i];
    const tyi = wty[i];
    for (let j = 0; j < N; j++) {
      Cgam[row + j] = vxG[j] * txi + vyG[j] * tyi;
    }
  }

  // B: [(N+1) x Nsrc]
  const B = new Float64Array((N + 1) * Nsrc);
  for (let i = 0; i < N; i++) {
    const xi = fx[i];
    const zi = fy[i];
    const row = i * Nsrc;
    for (let j = 0; j < N - 1; j++) {
      B[row + j] = panelConstsourceStream(fx[j], fy[j], fx[j + 1], fy[j + 1], xi, zi);
    }
    for (let j = 0; j < Nw - 1; j++) {
      const x0 = wx[j];
      const y0 = wy[j];
      let x2 = wx[j + 1];
      let y2 = wy[j + 1];
      const xm = 0.5 * (x0 + x2);
      const ym = 0.5 * (y0 + y2);
      if (j === Nw - 2) {
        x2 = 2 * x2 - xm;
        y2 = 2 * y2 - ym;
      }
      const [aL, bL] = panelLinsourceStream(x0, y0, xm, ym, xi, zi);
      if (j > 0) {
        B[row + N - 1 + j] += 0.5 * aL + bL;
        B[row + N - 1 + j - 1] += 0.5 * aL;
      } else {
        B[row + N - 1 + j] += bL;
      }
      const [aR, bR] = panelLinsourceStream(xm, ym, x2, y2, xi, zi);
      B[row + N - 1 + j] += aR + 0.5 * bR;
      if (j < Nw - 2) {
        B[row + N - 1 + j + 1] += 0.5 * bR;
      } else {
        B[row + N - 1 + j] += 0.5 * bR;
      }
    }
  }

  // Bp = -AIC^-1 * B, trimmed to [N x Nsrc]
  const BpFull = luSolveMulti(isol.aicFactors, B, Nsrc);
  const Bp = new Float64Array(N * Nsrc);
  for (let i = 0; i < N * Nsrc; i++) Bp[i] = -BpFull[i];

  // Csig: [Nw x Nsrc]
  const Csig = new Float64Array(Nw * Nsrc);
  for (let i = 0; i < Nw; i++) {
    const xi = wx[i];
    const zi = wy[i];
    const txi = wtx[i];
    const tyi = wty[i];
    const row = i * Nsrc;

    const jStart = i === 0 ? 1 : 0;
    const jEnd = i === 0 ? N - 2 : N - 1;
    for (let j = jStart; j < jEnd; j++) {
      const [ux, uy] = panelConstsourceVelocity(fx[j], fy[j], fx[j + 1], fy[j + 1], xi, zi);
      Csig[row + j] = ux * txi + uy * tyi;
    }

    for (let j = 0; j < Nw; j++) {
      const jl = Math.max(j - 1, 0);
      const jr = Math.min(j + 1, Nw - 1);
      const x1 = wx[j];
      const y1 = wy[j];
      const x0 = 0.5 * (wx[jl] + x1);
      const y0 = 0.5 * (wy[jl] + y1);
      let x2 = 0.5 * (x1 + wx[jr]);
      let y2 = 0.5 * (y1 + wy[jr]);
      if (j === Nw - 1) {
        x2 = 2 * x1 - x0;
        y2 = 2 * y1 - y0;
      }
      const d1 = Math.hypot(x1 - x0, y1 - y0);
      const d2 = Math.hypot(x2 - x1, y2 - y1);

      if (i === j) {
        if (j === 0) {
          const dl = Math.hypot(fx[1] - fx[0], fy[1] - fy[0]);
          const du = Math.hypot(fx[N - 1] - fx[N - 2], fy[N - 1] - fy[N - 2]);
          Csig[row + 0] += INV_2PI * (Math.log(dl / d2) + 1);
          Csig[row + N - 2] += INV_2PI * (Math.log(du / d2) + 1);
          Csig[row + N - 1] += -INV_2PI;
        } else if (j === Nw - 1) {
          // Zero self-effect of last ghost panel
        } else {
          const aa = INV_4PI * Math.log(d1 / d2);
          Csig[row + N - 1 + j - 1] += aa + INV_2PI;
          Csig[row + N - 1 + j] += aa - INV_2PI;
        }
      } else {
        if (j === 0) {
          const [ax, ay, bx, by] = panelLinsourceVelocity(x1, y1, x2, y2, xi, zi);
          const a = ax * txi + ay * tyi;
          const b = bx * txi + by * tyi;
          Csig[row + N - 1] += b;
          Csig[row + 0] += a;
          Csig[row + N - 2] += a;
        } else if (j === Nw - 1) {
          const [ux, uy] = panelConstsourceVelocity(x0, y0, x2, y2, xi, zi);
          Csig[row + N + Nw - 3] += ux * txi + uy * tyi;
        } else {
          const [a1x, a1y, b1x, b1y] = panelLinsourceVelocity(x0, y0, x1, y1, xi, zi);
          const [a2x, a2y, b2x, b2y] = panelLinsourceVelocity(x1, y1, x2, y2, xi, zi);
          const a1 = a1x * txi + a1y * tyi;
          const b1 = b1x * txi + b1y * tyi;
          const a2 = a2x * txi + a2y * tyi;
          const b2 = b2x * txi + b2y * tyi;
          Csig[row + N - 1 + j - 1] += a1 + 0.5 * b1;
          Csig[row + N - 1 + j] += 0.5 * a2 + b2;
        }
      }
    }
  }

  // ueSigma = [Bp; Cgam * Bp + Csig] with Dw[0,:] = Bp[N-1,:]
  const ueSigma = new Float64Array(Nsys * Nsrc);
  ueSigma.set(Bp, 0);

  for (let i = 0; i < Nw; i++) {
    const outRow = (N + i) * Nsrc;
    if (i === 0) {
      const bpLast = (N - 1) * Nsrc;
      for (let k = 0; k < Nsrc; k++) ueSigma[outRow + k] = Bp[bpLast + k];
    } else {
      const cgamRow = i * N;
      const csigRow = i * Nsrc;
      for (let k = 0; k < Nsrc; k++) ueSigma[outRow + k] = Csig[csigRow + k];
      for (let j = 0; j < N; j++) {
        const g = Cgam[cgamRow + j];
        if (g === 0) continue;
        const bpRow = j * Nsrc;
        for (let k = 0; k < Nsrc; k++) {
          ueSigma[outRow + k] += g * Bp[bpRow + k];
        }
      }
    }
  }

  const ueM = rebuildUeM(foil, wake, isol, ueSigma);
  return { ueSigma, ueM };
}

/**
 * Rebuild `ue_m = diag(sgnue) * ue_sigma * sigma_m` directly without storing a sparse matrix.
 * Each column of `sigma_m` touches only 2 entries per panel (O(Nsys^2) instead of O(Nsys^3)!).
 */
export function rebuildUeM(
  foil: PanelGeometry,
  wake: WakeGeometry,
  isol: InviscidSolution,
  ueSigma: Float64Array,
  out?: Float64Array
): Float64Array {
  const N = foil.N;
  const Nw = wake.N;
  const Nsrc = N + Nw - 2;
  const Nsys = N + Nw;
  const ueM = out && out.length === Nsys * Nsys ? out : new Float64Array(Nsys * Nsys);
  ueM.fill(0);

  const invDsF = new Float64Array(N - 1);
  for (let j = 0; j < N - 1; j++) invDsF[j] = 1.0 / (foil.s[j + 1] - foil.s[j]);
  const invDsW = new Float64Array(Nw - 1);
  for (let j = 0; j < Nw - 1; j++) invDsW[j] = 1.0 / (wake.s[j + 1] - wake.s[j]);

  for (let i = 0; i < Nsys; i++) {
    const sg = i < N ? isol.sgnue[i] : 1.0;
    const sRow = i * Nsrc;
    const mRow = i * Nsys;

    for (let j = 0; j < N - 1; j++) {
      const c = sg * ueSigma[sRow + j] * invDsF[j];
      ueM[mRow + j] += -isol.sgnue[j] * c;
      ueM[mRow + j + 1] += isol.sgnue[j + 1] * c;
    }
    for (let j = 0; j < Nw - 1; j++) {
      const c = sg * ueSigma[sRow + N - 1 + j] * invDsW[j];
      ueM[mRow + N + j] -= c;
      ueM[mRow + N + j + 1] += c;
    }
  }

  return ueM;
}
