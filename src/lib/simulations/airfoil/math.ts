/**
 * Self-contained linear algebra and cubic-spline primitives (Float64Array)
 * matching NumPy / SciPy (`CubicSpline` not-a-knot, `interp1d(..., 'cubic')`,
 * `np.linalg.solve`) with zero external runtime dependencies.
 */

export function sind(deg: number): number {
  return Math.sin((deg * Math.PI) / 180.0);
}

export function cosd(deg: number): number {
  return Math.cos((deg * Math.PI) / 180.0);
}

export function norm2(x: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function dist2D(dx: number, dy: number): number {
  return Math.hypot(dx, dy);
}

/**
 * Dense LU factorization with partial pivoting on an `n x n` row-major matrix.
 * Factorizes in place inside a cloned buffer so caller's matrix is untouched.
 */
export interface LUFactors {
  n: number;
  lu: Float64Array;
  piv: Int32Array;
}

export function luFactor(A: Float64Array, n: number): LUFactors {
  const lu = new Float64Array(A);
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

    if (!Number.isFinite(maxVal) || maxVal < 1e-18) {
      throw new Error(`Singular matrix detected in LU factorization at column ${k}.`);
    }

    if (maxRow !== k) {
      const rowK = k * n;
      const rowM = maxRow * n;
      for (let j = 0; j < n; j++) {
        const tmp = lu[rowK + j];
        lu[rowK + j] = lu[rowM + j];
        lu[rowM + j] = tmp;
      }
      const tp = piv[k];
      piv[k] = piv[maxRow];
      piv[maxRow] = tp;
    }

    const rowK = k * n;
    const pivot = lu[rowK + k];
    const invPivot = 1.0 / pivot;

    for (let i = k + 1; i < n; i++) {
      const rowI = i * n;
      const factor = lu[rowI + k] * invPivot;
      lu[rowI + k] = factor;
      for (let j = k + 1; j < n; j++) {
        lu[rowI + j] -= factor * lu[rowK + j];
      }
    }
  }

  return { n, lu, piv };
}

/**
 * Solve `LU * X = B` for `m` right-hand-side columns stored row-major (`n x m`).
 * Returns a fresh `Float64Array(n * m)`.
 */
export function luSolveMulti(fac: LUFactors, B: Float64Array, m: number): Float64Array {
  const { n, lu, piv } = fac;
  const X = new Float64Array(n * m);

  // Apply row permutation: X = P * B
  for (let i = 0; i < n; i++) {
    const srcRow = piv[i] * m;
    const dstRow = i * m;
    for (let c = 0; c < m; c++) {
      X[dstRow + c] = B[srcRow + c];
    }
  }

  // Forward substitution: L * Y = P * B
  for (let i = 1; i < n; i++) {
    const rowI = i * n;
    const xRowI = i * m;
    for (let k = 0; k < i; k++) {
      const lik = lu[rowI + k];
      if (lik === 0) continue;
      const xRowK = k * m;
      for (let c = 0; c < m; c++) {
        X[xRowI + c] -= lik * X[xRowK + c];
      }
    }
  }

  // Backward substitution: U * X = Y
  for (let i = n - 1; i >= 0; i--) {
    const rowI = i * n;
    const xRowI = i * m;
    for (let k = i + 1; k < n; k++) {
      const uik = lu[rowI + k];
      if (uik === 0) continue;
      const xRowK = k * m;
      for (let c = 0; c < m; c++) {
        X[xRowI + c] -= uik * X[xRowK + c];
      }
    }
    const invDiag = 1.0 / lu[rowI + i];
    for (let c = 0; c < m; c++) {
      X[xRowI + c] *= invDiag;
    }
  }

  return X;
}

/**
 * Solve `A * x = b` for a single RHS vector (`n`).
 */
export function solveDenseVec(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const fac = luFactor(A, n);
  return luSolveMulti(fac, b, 1);
}

/**
 * Solve `A * X = B` for multiple RHS columns stored row-major (`n x m`).
 */
export function solveDenseMulti(
  A: Float64Array,
  B: Float64Array,
  n: number,
  m: number
): Float64Array {
  const fac = luFactor(A, n);
  return luSolveMulti(fac, B, m);
}

/**
 * Fast 3x3 solver (with partial pivoting) for BL station marching & block elimination.
 */
export function solve3x3(
  A: Float64Array,
  b0: number,
  b1: number,
  b2: number
): [number, number, number] {
  const m00 = A[0], m01 = A[1], m02 = A[2];
  const m10 = A[3], m11 = A[4], m12 = A[5];
  const m20 = A[6], m21 = A[7], m22 = A[8];

  const c00 = m11 * m22 - m12 * m21;
  const c01 = m12 * m20 - m10 * m22;
  const c02 = m10 * m21 - m11 * m20;
  const det = m00 * c00 + m01 * c01 + m02 * c02;

  if (!Number.isFinite(det) || Math.abs(det) < 1e-30) {
    // Fall back to pivoted Gaussian elimination for ill-conditioned scaling
    const mat = new Float64Array(A);
    const rhs = new Float64Array([b0, b1, b2]);
    const x = solveDenseVec(mat, rhs, 3);
    return [x[0], x[1], x[2]];
  }

  const invDet = 1.0 / det;
  const c10 = m02 * m21 - m01 * m22;
  const c11 = m00 * m22 - m02 * m20;
  const c12 = m01 * m20 - m00 * m21;
  const c20 = m01 * m12 - m02 * m11;
  const c21 = m02 * m10 - m00 * m12;
  const c22 = m00 * m11 - m01 * m10;

  return [
    (c00 * b0 + c10 * b1 + c20 * b2) * invDet,
    (c01 * b0 + c11 * b1 + c21 * b2) * invDet,
    (c02 * b0 + c12 * b1 + c22 * b2) * invDet,
  ];
}

/**
 * Invert a 3x3 row-major matrix in place into `out`. Falls back to LU if nearly singular.
 */
export function invert3x3(A: Float64Array, out: Float64Array): void {
  const m00 = A[0], m01 = A[1], m02 = A[2];
  const m10 = A[3], m11 = A[4], m12 = A[5];
  const m20 = A[6], m21 = A[7], m22 = A[8];

  const c00 = m11 * m22 - m12 * m21;
  const c01 = m12 * m20 - m10 * m22;
  const c02 = m10 * m21 - m11 * m20;
  const det = m00 * c00 + m01 * c01 + m02 * c02;

  if (!Number.isFinite(det) || Math.abs(det) < 1e-30) {
    const I = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const inv = solveDenseMulti(A, I, 3, 3);
    out.set(inv);
    return;
  }

  const invDet = 1.0 / det;
  out[0] = c00 * invDet;
  out[1] = (m02 * m21 - m01 * m22) * invDet;
  out[2] = (m01 * m12 - m02 * m11) * invDet;
  out[3] = c01 * invDet;
  out[4] = (m00 * m22 - m02 * m20) * invDet;
  out[5] = (m02 * m10 - m00 * m12) * invDet;
  out[6] = c02 * invDet;
  out[7] = (m01 * m20 - m00 * m21) * invDet;
  out[8] = (m00 * m11 - m01 * m10) * invDet;
}

/**
 * Exact 1D CubicSpline with SciPy's default `bc_type='not-a-knot'` boundary condition.
 * Polynomial on interval `[x[i], x[i+1]]` is:
 *   p(t) = c0[i]*t^3 + c1[i]*t^2 + c2[i]*t + c3[i],  t = s - x[i].
 */
export interface CubicSpline1D {
  x: Float64Array;
  c0: Float64Array;
  c1: Float64Array;
  c2: Float64Array;
  c3: Float64Array;
}

export function buildNotAKnotCubicSpline(xIn: ArrayLike<number>, yIn: ArrayLike<number>): CubicSpline1D {
  const n = xIn.length;
  if (n < 2) throw new Error('CubicSpline requires at least 2 points.');

  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = xIn[i];
    y[i] = yIn[i];
    if (i > 0 && x[i] <= x[i - 1]) {
      throw new Error('CubicSpline knots must be strictly increasing.');
    }
  }

  const m = n - 1;
  const c0 = new Float64Array(m);
  const c1 = new Float64Array(m);
  const c2 = new Float64Array(m);
  const c3 = new Float64Array(m);

  if (n === 2) {
    const slope = (y[1] - y[0]) / (x[1] - x[0]);
    c2[0] = slope;
    c3[0] = y[0];
    return { x, c0, c1, c2, c3 };
  }

  if (n === 3) {
    // Unique quadratic through 3 points
    const dx0 = x[1] - x[0];
    const dx1 = x[2] - x[1];
    const d0 = (y[1] - y[0]) / dx0;
    const d1 = (y[2] - y[1]) / dx1;
    const a = (d1 - d0) / (dx0 + dx1);
    c1[0] = a;
    c2[0] = d0 - a * dx0;
    c3[0] = y[0];
    c1[1] = a;
    c2[1] = d0 + a * dx0;
    c3[1] = y[1];
    return { x, c0, c1, c2, c3 };
  }

  // Solve for first derivatives s[0..n-1] (matches scipy.interpolate.CubicSpline not-a-knot)
  const dx = new Float64Array(m);
  const div = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    dx[i] = x[i + 1] - x[i];
    div[i] = (y[i + 1] - y[i]) / dx[i];
  }

  // Almost-tridiagonal system (row 0 has extra entry at col 2; row n-1 at col n-3)
  const lower = new Float64Array(n);
  const diag = new Float64Array(n);
  const upper = new Float64Array(n);
  const rhs = new Float64Array(n);

  // Left not-a-knot condition: f'''(x[1]-) = f'''(x[1]+)
  const d0 = dx[0];
  const d1 = dx[1];
  const d01 = d0 + d1;
  diag[0] = d1;
  upper[0] = d01;
  rhs[0] = ((d0 + 2 * d01) * d1 * div[0] + d0 * d0 * div[1]) / d01;

  // Interior continuity equations (f'' continuous at x[1..n-2])
  for (let i = 1; i < n - 1; i++) {
    const hl = dx[i - 1];
    const hr = dx[i];
    lower[i] = hr;
    diag[i] = 2 * (hl + hr);
    upper[i] = hl;
    rhs[i] = 3 * (hr * div[i - 1] + hl * div[i]);
  }

  // Right not-a-knot condition: f'''(x[n-2]-) = f'''(x[n-2]+)
  const dm2 = dx[n - 3];
  const dm1 = dx[n - 2];
  const dm = dm2 + dm1;
  lower[n - 1] = dm;
  diag[n - 1] = dm2;
  rhs[n - 1] = (dm1 * dm1 * div[n - 3] + (2 * dm + dm1) * dm2 * div[n - 2]) / dm;

  // Eliminate the two corner fill-ins in O(1) using rows 1 and n-2
  // Wait: row 0 actually has [d1, d01, 0, ...] — NO fill-in at col 2 in slope formulation!
  // Confirm! SciPy's slope formulation:
  //   d1 * s[0] + (d0 + d1) * s[1] = ((d0 + 2*(d0+d1))*d1*div[0] + d0^2*div[1]) / (d0+d1)
  //   (dm2 + dm1) * s[n-2] + dm2 * s[n-1] = (dm1^2*div[n-3] + (2*(dm2+dm1)+dm1)*dm2*div[n-2]) / (dm2+dm1)
  // Strictly tridiagonal! Thomas algorithm solves it in exact O(n)!
  for (let i = 1; i < n; i++) {
    const factor = lower[i] / diag[i - 1];
    diag[i] -= factor * upper[i - 1];
    rhs[i] -= factor * rhs[i - 1];
  }

  const s = new Float64Array(n);
  s[n - 1] = rhs[n - 1] / diag[n - 1];
  for (let i = n - 2; i >= 0; i--) {
    s[i] = (rhs[i] - upper[i] * s[i + 1]) / diag[i];
  }

  for (let i = 0; i < m; i++) {
    const h = dx[i];
    const t = (s[i] + s[i + 1] - 2 * div[i]) / h;
    c0[i] = t / h;
    c1[i] = (div[i] - s[i]) / h - t;
    c2[i] = s[i];
    c3[i] = y[i];
  }

  return { x, c0, c1, c2, c3 };
}

function findSegment(knots: Float64Array, val: number): number {
  const m = knots.length - 1;
  if (val <= knots[0]) return 0;
  if (val >= knots[m]) return m - 1;
  let lo = 0;
  let hi = m;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (knots[mid] <= val) lo = mid;
    else hi = mid;
  }
  return lo;
}

export function evalCubicSpline(sp: CubicSpline1D, s: number): number {
  const i = findSegment(sp.x, s);
  const t = s - sp.x[i];
  return ((sp.c0[i] * t + sp.c1[i]) * t + sp.c2[i]) * t + sp.c3[i];
}

export function evalCubicSplineDeriv(sp: CubicSpline1D, s: number): number {
  const i = findSegment(sp.x, s);
  const t = s - sp.x[i];
  return (3 * sp.c0[i] * t + 2 * sp.c1[i]) * t + sp.c2[i];
}

export function evalCubicSplineArray(sp: CubicSpline1D, sArr: ArrayLike<number>): Float64Array {
  const out = new Float64Array(sArr.length);
  for (let i = 0; i < sArr.length; i++) {
    out[i] = evalCubicSpline(sp, sArr[i]);
  }
  return out;
}

export function evalCubicSplineDerivArray(sp: CubicSpline1D, sArr: ArrayLike<number>): Float64Array {
  const out = new Float64Array(sArr.length);
  for (let i = 0; i < sArr.length; i++) {
    out[i] = evalCubicSplineDeriv(sp, sArr[i]);
  }
  return out;
}

export function linspace(start: number, end: number, count: number): Float64Array {
  const out = new Float64Array(count);
  if (count === 1) {
    out[0] = start;
    return out;
  }
  const step = (end - start) / (count - 1);
  for (let i = 0; i < count; i++) {
    out[i] = i === count - 1 ? end : start + i * step;
  }
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
