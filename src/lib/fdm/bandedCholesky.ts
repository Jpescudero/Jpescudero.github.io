/**
 * High-throughput, division-free, square-root-free Banded LDL^T Solver for
 * Symmetric Positive-Definite (SPD) 2D MAC Staggered-Grid Pressure-Poisson Matrices.
 *
 * Optimizations for V8 JIT:
 *   1. Stores both unit lower band `band` (row-major `L_{r, r-d}`) AND pre-transposed
 *      upper band `ltBand` (row-major `(L^T)_{c, c+d} = L_{c+d, c}`) after factorization,
 *      turning backward substitution from a memory-stalling scatter loop into a pure
 *      register-accumulated dot-product gather loop.
 *   2. 4-way loop unrolling (`s0 + s1 + s2 + s3`) breaks CPU FP64 FMA latency chains.
 *   3. Fused diagonal scaling `invD[r]` with zero divisions and zero heap allocations.
 */

export class BandedLDLTSolver {
  readonly n: number;
  readonly bw: number;
  readonly stride: number;
  readonly band: Float64Array;
  readonly ltBand: Float64Array;
  readonly invD: Float64Array;
  private readonly workRow: Float64Array;

  constructor(n: number, bw: number) {
    this.n = n;
    this.bw = bw;
    this.stride = bw + 1;
    this.band = new Float64Array(n * this.stride);
    this.ltBand = new Float64Array(n * this.stride);
    this.invD = new Float64Array(n);
    this.workRow = new Float64Array(this.stride);
  }

  clear(): void {
    this.band.fill(0);
    this.ltBand.fill(0);
    this.invD.fill(0);
  }

  setLowerEntry(r: number, c: number, val: number): void {
    this.band[r * this.stride + (r - c)] = val;
  }

  pinVariable(pinIdx: number): void {
    const stride = this.stride;
    const baseP = pinIdx * stride;
    this.band[baseP] = 1.0;
    for (let d = 1; d <= this.bw; d++) {
      this.band[baseP + d] = 0.0;
    }
    const maxRow = Math.min(this.n - 1, pinIdx + this.bw);
    for (let r = pinIdx + 1; r <= maxRow; r++) {
      this.band[r * stride + (r - pinIdx)] = 0.0;
    }
  }

  /** Factorize A = L D L^T and populate pre-transposed `ltBand` for fast gather back-solve. */
  factorize(): void {
    const { n, bw, stride, band, ltBand, invD, workRow } = this;

    for (let r = 0; r < n; r++) {
      const dMax = r < bw ? r : bw;
      const rBase = r * stride;
      let diag = band[rBase];

      for (let d = dMax; d >= 1; d--) {
        const c = r - d;
        const cBase = c * stride;
        let t = band[rBase + d];
        for (let dk = d + 1; dk <= dMax; dk++) {
          t -= workRow[dk] * band[cBase + (dk - d)];
        }
        workRow[d] = t;
        const lrc = t * invD[c];
        band[rBase + d] = lrc;
        diag -= t * lrc;
      }

      if (!(diag > 0.0)) {
        throw new Error(`BandedLDLTSolver: non-positive pivot D[${r}] = ${diag}`);
      }
      invD[r] = 1.0 / diag;
    }

    // Build gather-friendly transpose: ltBand[c * stride + d] = L_{c + d, c}
    ltBand.fill(0);
    for (let c = 0; c < n; c++) {
      const dMax = n - 1 - c < bw ? n - 1 - c : bw;
      const cBase = c * stride;
      for (let d = 1; d <= dMax; d++) {
        ltBand[cBase + d] = band[(c + d) * stride + d];
      }
    }
  }

  /** Solve A x = rhs into `out` (`out` may alias `rhs`). */
  solve(rhs: Float64Array, out: Float64Array): void {
    const { n, bw, stride, band, ltBand, invD } = this;

    // 1. Forward substitution: L y = rhs (4-way unrolled dot product)
    for (let r = 0; r < n; r++) {
      const dMax = r < bw ? r : bw;
      const rBase = r * stride;
      let s0 = 0.0;
      let s1 = 0.0;
      let s2 = 0.0;
      let s3 = 0.0;
      let d = 1;
      const dLim = dMax - 3;
      for (; d <= dLim; d += 4) {
        const idx = rBase + d;
        const xIdx = r - d;
        s0 += band[idx] * out[xIdx];
        s1 += band[idx + 1] * out[xIdx - 1];
        s2 += band[idx + 2] * out[xIdx - 2];
        s3 += band[idx + 3] * out[xIdx - 3];
      }
      let tail = 0.0;
      for (; d <= dMax; d++) {
        tail += band[rBase + d] * out[r - d];
      }
      out[r] = rhs[r] - (s0 + s1 + (s2 + s3) + tail);
    }

    // 2. Fused diagonal scaling + gather backward substitution: L^T x = D^{-1} y
    for (let c = n - 1; c >= 0; c--) {
      const dMax = n - 1 - c < bw ? n - 1 - c : bw;
      const cBase = c * stride;
      let s0 = 0.0;
      let s1 = 0.0;
      let s2 = 0.0;
      let s3 = 0.0;
      let d = 1;
      const dLim = dMax - 3;
      for (; d <= dLim; d += 4) {
        const idx = cBase + d;
        const xIdx = c + d;
        s0 += ltBand[idx] * out[xIdx];
        s1 += ltBand[idx + 1] * out[xIdx + 1];
        s2 += ltBand[idx + 2] * out[xIdx + 2];
        s3 += ltBand[idx + 3] * out[xIdx + 3];
      }
      let tail = 0.0;
      for (; d <= dMax; d++) {
        tail += ltBand[cBase + d] * out[c + d];
      }
      out[c] = out[c] * invD[c] - (s0 + s1 + (s2 + s3) + tail);
    }
  }
}
