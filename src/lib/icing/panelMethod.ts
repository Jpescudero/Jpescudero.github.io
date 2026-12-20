/**
 * 2D incompressible potential flow solver (Laplace) using the Hess–Smith panel method.
 *
 * Uses flat `Float64Array` storage, LU decomposition with partial pivoting,
 * Hager-style 1-norm condition-number estimation, and zero-allocation point
 * velocity evaluation `getVelocityInto(x, y, out)`.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/panel_method.py
 */

import type { AirfoilGeometry, PotentialFlowResult } from './types.ts';

const INV_2PI = 0.5 / Math.PI;
const HALF_INV_2PI = 0.25 / Math.PI;

/**
 * In-place LU factorization with partial pivoting on row-major `n x n` matrix `lu`.
 * Returns row permutation `piv` (length `n`). Throws on singular pivot.
 */
function luFactorize(lu: Float64Array, n: number): Int32Array {
  const piv = new Int32Array(n);
  for (let i = 0; i < n; i++) piv[i] = i;

  for (let k = 0; k < n; k++) {
    let maxRow = k;
    let maxVal = Math.abs(lu[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(lu[i * n + k]);
      if (v > maxVal) {
        maxVal = v;
        maxRow = i;
      }
    }
    if (!Number.isFinite(maxVal) || maxVal === 0.0) {
      throw new Error('La matriz de Laplace es singular (geometría degenerada).');
    }
    if (maxRow !== k) {
      const tmpP = piv[k];
      piv[k] = piv[maxRow];
      piv[maxRow] = tmpP;
      const rK = k * n;
      const rM = maxRow * n;
      for (let j = 0; j < n; j++) {
        const tmp = lu[rK + j];
        lu[rK + j] = lu[rM + j];
        lu[rM + j] = tmp;
      }
    }
    const diag = lu[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const rI = i * n;
      const factor = lu[rI + k] / diag;
      lu[rI + k] = factor;
      const rK = k * n;
      for (let j = k + 1; j < n; j++) {
        lu[rI + j] -= factor * lu[rK + j];
      }
    }
  }
  return piv;
}

/** Solve `A x = b` using factored `lu` and `piv`. Writes solution into `x`. */
function luSolveInto(
  lu: Float64Array,
  piv: Int32Array,
  n: number,
  b: Float64Array,
  x: Float64Array
): void {
  for (let i = 0; i < n; i++) {
    x[i] = b[piv[i]];
  }
  // Forward substitution (L y = P b)
  for (let i = 1; i < n; i++) {
    const rI = i * n;
    let sum = x[i];
    for (let j = 0; j < i; j++) {
      sum -= lu[rI + j] * x[j];
    }
    x[i] = sum;
  }
  // Back substitution (U x = y)
  for (let i = n - 1; i >= 0; i--) {
    const rI = i * n;
    let sum = x[i];
    for (let j = i + 1; j < n; j++) {
      sum -= lu[rI + j] * x[j];
    }
    x[i] = sum / lu[rI + i];
  }
}

/** Solve `A^T x = b` using factored `lu` and `piv`. Writes solution into `x`. */
function luSolveTransposeInto(
  lu: Float64Array,
  piv: Int32Array,
  n: number,
  b: Float64Array,
  x: Float64Array
): void {
  // Forward solve U^T y = b
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = b[i];
    for (let j = 0; j < i; j++) {
      sum -= lu[j * n + i] * y[j];
    }
    y[i] = sum / lu[i * n + i];
  }
  // Back solve L^T z = y
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let j = i + 1; j < n; j++) {
      sum -= lu[j * n + i] * y[j];
    }
    y[i] = sum;
  }
  // Apply P^T
  for (let i = 0; i < n; i++) {
    x[piv[i]] = y[i];
  }
}

/**
 * 1-norm condition number estimate `||A||_1 * ||A^-1||_1` using Higham's
 * Hager-norm algorithm (LAPACK `dgecon`-style, ~4-5 LU solves).
 */
function estimateCond1(
  A: Float64Array,
  lu: Float64Array,
  piv: Int32Array,
  n: number
): number {
  let normA = 0.0;
  for (let j = 0; j < n; j++) {
    let colSum = 0.0;
    for (let i = 0; i < n; i++) {
      colSum += Math.abs(A[i * n + j]);
    }
    if (colSum > normA) normA = colSum;
  }
  if (!Number.isFinite(normA) || normA === 0.0) return Infinity;

  const v = new Float64Array(n);
  const w = new Float64Array(n);
  const xi = new Float64Array(n);
  const x = new Float64Array(n);
  const invN = 1.0 / n;
  for (let i = 0; i < n; i++) v[i] = invN;

  let gamma = 0.0;
  let lastIdx = -1;
  for (let iter = 0; iter < 5; iter++) {
    luSolveInto(lu, piv, n, v, w);
    let est = 0.0;
    for (let i = 0; i < n; i++) {
      est += Math.abs(w[i]);
      xi[i] = w[i] >= 0.0 ? 1.0 : -1.0;
    }
    if (est <= gamma && iter > 0) break;
    gamma = est;

    luSolveTransposeInto(lu, piv, n, xi, x);
    let maxIdx = 0;
    let maxAbs = Math.abs(x[0]);
    for (let i = 1; i < n; i++) {
      const av = Math.abs(x[i]);
      if (av > maxAbs) {
        maxAbs = av;
        maxIdx = i;
      }
    }
    if (iter > 0 && maxIdx === lastIdx) break;
    lastIdx = maxIdx;
    v.fill(0.0);
    v[maxIdx] = 1.0;
  }
  return normA * gamma;
}

function locateStagnation(
  foil: AirfoilGeometry,
  ue: Float64Array
): { s_stag: number; x_stag: number; y_stag: number } {
  const M = foil.n_panels;
  let bestIdx = -1;
  let bestDist = Infinity;

  for (let i = 0; i < M - 1; i++) {
    if (ue[i] <= 0.0 && ue[i + 1] > 0.0) {
      const d = Math.abs(foil.s_mid[i] - foil.s_le);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
  }

  if (bestIdx >= 0) {
    const u0 = ue[bestIdx];
    const u1 = ue[bestIdx + 1];
    const denom = u1 - u0;
    let w = Math.abs(denom) > 1e-14 ? -u0 / denom : 0.5;
    if (w < 0.0) w = 0.0;
    else if (w > 1.0) w = 1.0;
    const s_stag = (1.0 - w) * foil.s_mid[bestIdx] + w * foil.s_mid[bestIdx + 1];
    const x_stag = interp1D(s_stag, foil.s, foil.x);
    const y_stag = interp1D(s_stag, foil.s, foil.y);
    return { s_stag, x_stag, y_stag };
  }

  // Fallback: minimum speed panel in front 35% of chord
  let minIdx = -1;
  let minSpeed = Infinity;
  const frontLimit = 0.35 * foil.chord;
  for (let i = 0; i < M; i++) {
    if (foil.x_mid[i] < frontLimit) {
      const sp = Math.abs(ue[i]);
      if (sp < minSpeed) {
        minSpeed = sp;
        minIdx = i;
      }
    }
  }
  if (minIdx < 0) {
    for (let i = 0; i < M; i++) {
      const sp = Math.abs(ue[i]);
      if (sp < minSpeed) {
        minSpeed = sp;
        minIdx = i;
      }
    }
  }
  return {
    s_stag: foil.s_mid[minIdx],
    x_stag: foil.x_mid[minIdx],
    y_stag: foil.y_mid[minIdx],
  };
}

function interp1D(xq: number, xs: Float64Array, ys: Float64Array): number {
  const n = xs.length;
  if (xq <= xs[0]) return ys[0];
  if (xq >= xs[n - 1]) return ys[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= xq) lo = mid;
    else hi = mid;
  }
  const dx = xs[hi] - xs[lo];
  const t = dx !== 0.0 ? (xq - xs[lo]) / dx : 0.0;
  return ys[lo] + t * (ys[hi] - ys[lo]);
}

/** Solve 2D potential flow around `foil` with Kutta condition at TE. */
export function solvePotentialFlow(
  foil: AirfoilGeometry,
  alpha_deg = 0.0,
  v_inf = 80.0
): PotentialFlowResult {
  if (v_inf <= 0.0) {
    throw new Error('La velocidad de corriente libre V_inf debe ser positiva.');
  }

  const M = foil.n_panels;
  const N = M + 1;
  const alphaRad = (alpha_deg * Math.PI) / 180.0;
  const v_inf_x = v_inf * Math.cos(alphaRad);
  const v_inf_y = v_inf * Math.sin(alphaRad);

  const x1 = foil.x.subarray(0, M).slice();
  const y1 = foil.y.subarray(0, M).slice();
  const ds = foil.ds.slice();
  const tx = foil.tx.slice();
  const ty = foil.ty.slice();
  const nx = foil.nx.slice();
  const ny = foil.ny.slice();

  const A = new Float64Array(N * N);
  const b = new Float64Array(N);
  const vtSrc = new Float64Array(M * M);
  const vtVorSum = new Float64Array(M);

  const tx0 = tx[0];
  const ty0 = ty[0];
  const txLast = tx[M - 1];
  const tyLast = ty[M - 1];

  for (let i = 0; i < M; i++) {
    const px = foil.x_mid[i];
    const py = foil.y_mid[i];
    const txi = tx[i];
    const tyi = ty[i];
    const nxi = nx[i];
    const nyi = ny[i];
    const rowA = i * N;
    const rowVt = i * M;

    let vnVorSum = 0.0;
    let vtVS = 0.0;

    for (let j = 0; j < M; j++) {
      const txj = tx[j];
      const tyj = ty[j];
      const nxj = nx[j];
      const nyj = ny[j];

      let u_s: number;
      let w_s: number;
      if (i === j) {
        u_s = 0.0;
        w_s = 0.5;
      } else {
        const rx = px - x1[j];
        const ry = py - y1[j];
        const xi = rx * txj + ry * tyj;
        const eta = rx * nxj + ry * nyj;
        const dsj = ds[j];
        const eta2 = eta * eta;
        const xiM = xi - dsj;
        const r1Sq = Math.max(xi * xi + eta2, 1e-24);
        const r2Sq = Math.max(xiM * xiM + eta2, 1e-24);
        u_s = HALF_INV_2PI * Math.log(r1Sq / r2Sq);
        w_s = INV_2PI * Math.atan2(eta * dsj, xi * xiM + eta2);
      }

      const u_s_gx = u_s * txj + w_s * nxj;
      const u_s_gy = u_s * tyj + w_s * nyj;
      const u_v_gx = w_s * txj - u_s * nxj;
      const u_v_gy = w_s * tyj - u_s * nyj;

      A[rowA + j] = u_s_gx * nxi + u_s_gy * nyi;
      vnVorSum += u_v_gx * nxi + u_v_gy * nyi;
      vtSrc[rowVt + j] = u_s_gx * txi + u_s_gy * tyi;
      vtVS += u_v_gx * txi + u_v_gy * tyi;
    }

    A[rowA + M] = vnVorSum;
    vtVorSum[i] = vtVS;
    b[i] = -(v_inf_x * nxi + v_inf_y * nyi);
  }

  // Kutta condition: V_{t,0} + V_{t,M-1} = 0
  const rowKutta = M * N;
  const rowVtLast = (M - 1) * M;
  for (let j = 0; j < M; j++) {
    A[rowKutta + j] = vtSrc[j] + vtSrc[rowVtLast + j];
  }
  A[rowKutta + M] = vtVorSum[0] + vtVorSum[M - 1];
  b[M] = -(v_inf_x * (tx0 + txLast) + v_inf_y * (ty0 + tyLast));

  for (let i = 0; i < N * N; i++) {
    if (!Number.isFinite(A[i])) {
      throw new Error('La matriz de Laplace contiene valores NaN/inf.');
    }
  }
  for (let i = 0; i < N; i++) {
    if (!Number.isFinite(b[i])) {
      throw new Error('El término independiente de Laplace contiene valores NaN/inf.');
    }
  }

  const lu = A.slice();
  const piv = luFactorize(lu, N);
  const cond_number = estimateCond1(A, lu, piv, N);
  if (!Number.isFinite(cond_number)) {
    throw new Error('El número de condición de la matriz de Laplace no es finito.');
  }

  const sol = new Float64Array(N);
  luSolveInto(lu, piv, N, b, sol);
  for (let i = 0; i < N; i++) {
    if (!Number.isFinite(sol[i])) {
      throw new Error('La solución del sistema de Laplace contiene valores NaN/inf.');
    }
  }

  const q = sol.subarray(0, M).slice();
  const gamma = sol[M];

  const ue = new Float64Array(M);
  const ue_mag = new Float64Array(M);
  const cp = new Float64Array(M);
  const invVinf = 1.0 / v_inf;
  let perimeter = 0.0;

  for (let i = 0; i < M; i++) {
    const rowVt = i * M;
    let u = vtVorSum[i] * gamma + v_inf_x * tx[i] + v_inf_y * ty[i];
    for (let j = 0; j < M; j++) {
      u += vtSrc[rowVt + j] * q[j];
    }
    const um = Math.abs(u);
    const ratio = u * invVinf;
    const cpi = 1.0 - ratio * ratio;
    if (!Number.isFinite(u) || !Number.isFinite(cpi)) {
      throw new Error('Las velocidades tangenciales Ue o Cp contienen valores NaN/inf.');
    }
    ue[i] = u;
    ue_mag[i] = um;
    cp[i] = cpi;
    perimeter += ds[i];
  }

  const { s_stag, x_stag, y_stag } = locateStagnation(foil, ue);
  const cl = (2.0 * gamma * perimeter) / (v_inf * foil.chord);

  const getVelocityInto = (px: number, py: number, out: Float64Array): void => {
    let ug = v_inf_x;
    let vg = v_inf_y;
    for (let j = 0; j < M; j++) {
      const rx = px - x1[j];
      const ry = py - y1[j];
      const txj = tx[j];
      const tyj = ty[j];
      const nxj = nx[j];
      const nyj = ny[j];
      const dsj = ds[j];

      const xi = rx * txj + ry * tyj;
      const eta = rx * nxj + ry * nyj;
      const eta2 = eta * eta;
      const xiM = xi - dsj;
      let r1Sq = xi * xi + eta2;
      if (r1Sq < 1e-24) r1Sq = 1e-24;
      let r2Sq = xiM * xiM + eta2;
      if (r2Sq < 1e-24) r2Sq = 1e-24;

      const u_s = HALF_INV_2PI * Math.log(r1Sq / r2Sq);
      const w_s = INV_2PI * Math.atan2(eta * dsj, xi * xiM + eta2);
      const qj = q[j];
      const u_loc = u_s * qj + w_s * gamma;
      const w_loc = w_s * qj - u_s * gamma;
      ug += u_loc * txj + w_loc * nxj;
      vg += u_loc * tyj + w_loc * nyj;
    }
    out[0] = ug;
    out[1] = vg;
  };

  const getVelocity = (px: number, py: number): [number, number] => {
    const out = new Float64Array(2);
    getVelocityInto(px, py, out);
    return [out[0], out[1]];
  };

  return {
    airfoil: foil,
    alpha_deg,
    v_inf,
    q,
    gamma,
    ue,
    ue_mag,
    cp,
    s_stag,
    x_stag,
    y_stag,
    cl,
    v_inf_x,
    v_inf_y,
    cond_number,
    getVelocityInto,
    getVelocity,
  };
}
