/**
 * 2D Parabolic Finite-Volume Thermal Boundary-Layer Solver coupled one-way
 * to `mfoil` airfoil aerodynamics.
 *
 * Direct pure-TypeScript port of `Jpescudero/Xfoil_Matlab/python/thermal_bl.py`
 * (commit `83aad1c`). Zero DOM dependencies; runs in browsers, Web Workers,
 * Node tests, and can be reused directly by future icing / IPS modules.
 *
 * Features:
 *  - Ideal-gas air properties with Sutherland viscosity aligned to `Laminar-Thermal-Flat-Plate`
 *  - Cached Falkner–Skan laminar profile library (`beta ∈ [-0.198, 2.0]`) sorted by `Hk`
 *  - Exact Hiemenz stagnation initialization (`beta = 1.0`) at `s = 0`
 *  - Turbulent Spalding inner law + Coles wake + Cebeci–Smith eddy viscosity (`Pr_t = 0.85`)
 *  - Conservative Patankar power-law FV marching with discrete streamfunction mass fluxes
 *  - Constant wall temperature (`const_temp`) and constant wall heat flux (`const_flux`)
 *  - FLARE-like non-negative clamping & explicit warnings for separated / LSB stations
 *  - Optional adiabatic recovery edge temperature (`include_recovery`)
 */

import type { AirfoilSolveResult } from './types.ts';

export type ThermalBC = 'const_temp' | 'const_flux';

export interface FluidProperties {
  T_inf: number;
  P_inf: number;
  R: number;
  cp: number;
  k: number;
  mu: number;
  rho: number;
  nu: number;
  alpha: number;
  Pr: number;
}

export interface AirfoilThermalInput {
  chord_m?: number;
  T_inf?: number;
  P_inf?: number;
  Re: number;
  thermal_bc: ThermalBC;
  T_wall?: number;
  q_wall?: number;
  Pr?: number | null;
  Pr_t?: number;
  n_eta?: number;
  substeps?: number;
  include_recovery?: boolean;
}

export interface ThermalSurfaceResult {
  thermal_bc: ThermalBC;
  n_s: number;
  n_eta: number;
  s: Float64Array;
  s_over_c: Float64Array;
  x: Float64Array;
  x_over_c: Float64Array;
  y: Float64Array;
  Ue: Float64Array;
  Cf: Float64Array;
  Hk: Float64Array;
  turb: Uint8Array;
  separated_mask: Uint8Array;
  T_wall: Float64Array;
  T_edge: Float64Array;
  q_wall: Float64Array;
  h: Float64Array;
  Nu_s: Float64Array;
  Nu_c: Float64Array;
  Re_s: Float64Array;
  St: Float64Array;
  delta99: Float64Array;
  delta_T: Float64Array;
  delta2: Float64Array;
  /** Flattened row-major [n_s * n_eta] wall-normal distances [m] */
  n: Float64Array;
  /** Flattened row-major [n_s * n_eta] streamwise velocity [m/s] */
  u: Float64Array;
  /** Flattened row-major [n_s * n_eta] static temperature [K] */
  T: Float64Array;
  /** Flattened row-major [n_s * n_eta] physical X coordinates [m] */
  X: Float64Array;
  /** Flattened row-major [n_s * n_eta] physical Y coordinates [m] */
  Y: Float64Array;
  Q_per_span: number;
  h_mean: number;
  T_wall_max: number;
  T_wall_min: number;
  stagnation_K: number;
  energy_balance_rel_err: number;
  energy_trapz_rel_err: number;
}

export interface ThermalSummary {
  Q_upper_W_per_m: number;
  Q_lower_W_per_m: number;
  Q_total_W_per_m: number;
  h_mean_W_m2K: number;
  Nu_c_mean: number;
  h_stag_W_m2K: number;
  Nu_c_stag: number;
  T_wall_max_K: number;
  T_wall_min_K: number;
  energy_err_upper: number;
  energy_err_lower: number;
  energy_trapz_err_upper: number;
  energy_trapz_err_lower: number;
}

export interface AirfoilThermalResult {
  airfoil: string;
  thermal_bc: ThermalBC;
  chord_m: number;
  Re: number;
  V_inf: number;
  T_wall_set: number | null;
  q_wall_set: number | null;
  Pr_t: number;
  include_recovery: boolean;
  fluid: FluidProperties;
  summary: ThermalSummary;
  surfaces: {
    upper: ThermalSurfaceResult;
    lower: ThermalSurfaceResult;
  };
  warnings: string[];
  n_eta: number;
  substeps: number;
}

// ---------------------------------------------------------------------------
// Fluid properties (exact match to thermal_bl.py FluidProperties.air)
// ---------------------------------------------------------------------------

export function createAirProperties(opts: {
  T_inf?: number;
  P_inf?: number;
  Pr?: number | null;
  k?: number | null;
  cp?: number;
  R?: number;
} = {}): FluidProperties {
  const T = opts.T_inf ?? 300.0;
  const P = opts.P_inf ?? 101325.0;
  const cp = opts.cp ?? 1005.0;
  const R = opts.R ?? 287.0;
  if (!(T > 0) || !(P > 0)) {
    throw new Error('T_inf and P_inf must be positive.');
  }
  const mu = (1.458e-6 * Math.pow(T, 1.5)) / (T + 110.4);
  const rho = P / (R * T);
  const nu = mu / rho;

  let kVal: number;
  let prVal: number;
  if (opts.Pr !== undefined && opts.Pr !== null && (opts.k === undefined || opts.k === null)) {
    prVal = opts.Pr;
    if (!(prVal > 0)) throw new Error('Pr must be positive.');
    kVal = (cp * mu) / prVal;
  } else {
    kVal = opts.k ?? 0.0262;
    if (!(kVal > 0)) throw new Error('k must be positive.');
    prVal = opts.Pr ?? (cp * mu) / kVal;
    if (!(prVal > 0)) throw new Error('Pr must be positive.');
  }
  const alpha = kVal / (rho * cp);
  return { T_inf: T, P_inf: P, R, cp, k: kVal, mu, rho, nu, alpha, Pr: prVal };
}

// ---------------------------------------------------------------------------
// Small numeric helpers (zero dependencies)
// ---------------------------------------------------------------------------

function trapz(y: Float64Array, x: Float64Array): number {
  let acc = 0;
  for (let i = 1; i < x.length; i++) {
    acc += 0.5 * (y[i - 1] + y[i]) * (x[i] - x[i - 1]);
  }
  return acc;
}

function interp1D(xq: number, xp: Float64Array, fp: Float64Array, leftVal?: number, rightVal?: number): number {
  const n = xp.length;
  if (xq <= xp[0]) return leftVal ?? fp[0];
  if (xq >= xp[n - 1]) return rightVal ?? fp[n - 1];
  let lo = 0;
  let hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xp[mid] <= xq) lo = mid;
    else hi = mid;
  }
  const dx = xp[hi] - xp[lo];
  const t = dx > 1e-30 ? (xq - xp[lo]) / dx : 0;
  return fp[lo] + t * (fp[hi] - fp[lo]);
}

/** Match `np.gradient(f, x, edge_order=2)` on a strictly increasing 1D grid. */
function gradient1DEdge2(f: Float64Array, x: Float64Array, out: Float64Array): void {
  const n = f.length;
  if (n === 1) {
    out[0] = 0;
    return;
  }
  if (n === 2) {
    const g = (f[1] - f[0]) / Math.max(x[1] - x[0], 1e-30);
    out[0] = g;
    out[1] = g;
    return;
  }
  // Left boundary (2nd-order forward non-uniform formula)
  {
    const h0 = x[1] - x[0];
    const h1 = x[2] - x[1];
    const hs = h0 + h1;
    const a = -(2 * h0 + h1) / (h0 * hs);
    const b = hs / (h0 * h1);
    const c = -h0 / (h1 * hs);
    out[0] = a * f[0] + b * f[1] + c * f[2];
  }
  // Interior (2nd-order central non-uniform formula)
  for (let i = 1; i < n - 1; i++) {
    const hs = x[i] - x[i - 1];
    const hd = x[i + 1] - x[i];
    out[i] =
      (-hd / (hs * (hs + hd))) * f[i - 1] +
      ((hd - hs) / (hs * hd)) * f[i] +
      (hs / (hd * (hs + hd))) * f[i + 1];
  }
  // Right boundary (2nd-order backward non-uniform formula)
  {
    const h0 = x[n - 2] - x[n - 3];
    const h1 = x[n - 1] - x[n - 2];
    const hs = h0 + h1;
    const a = h1 / (h0 * hs);
    const b = -hs / (h0 * h1);
    const c = (2 * h1 + h0) / (h1 * hs);
    out[n - 1] = a * f[n - 3] + b * f[n - 2] + c * f[n - 1];
  }
}

/** Match `np.gradient(f, edge_order=2)` with unit spacing. */
function gradientUniformEdge2(f: Float64Array): Float64Array {
  const n = f.length;
  const out = new Float64Array(n);
  if (n < 2) return out;
  if (n === 2) {
    out[0] = f[1] - f[0];
    out[1] = f[1] - f[0];
    return out;
  }
  out[0] = -1.5 * f[0] + 2.0 * f[1] - 0.5 * f[2];
  for (let i = 1; i < n - 1; i++) {
    out[i] = 0.5 * (f[i + 1] - f[i - 1]);
  }
  out[n - 1] = 0.5 * f[n - 3] - 2.0 * f[n - 2] + 1.5 * f[n - 1];
  return out;
}

/** Robust Brent/bisection root finder on bracket [a, b] where f(a)*f(b) <= 0. */
function brentRoot(fn: (x: number) => number, aIn: number, bIn: number, xtol = 1e-11, maxIter = 120): number {
  let a = aIn;
  let b = bIn;
  let fa = fn(a);
  let fb = fn(b);
  if (Math.abs(fa) === 0) return a;
  if (Math.abs(fb) === 0) return b;
  if (fa * fb > 0) {
    return Math.abs(fa) < Math.abs(fb) ? a : b;
  }
  let c = a;
  let fc = fa;
  let d = b - a;
  let e = d;
  for (let iter = 0; iter < maxIter; iter++) {
    if (fb * fc > 0) {
      c = a;
      fc = fa;
      d = b - a;
      e = d;
    }
    if (Math.abs(fc) < Math.abs(fb)) {
      a = b; b = c; c = a;
      fa = fb; fb = fc; fc = fa;
    }
    const tol = 2 * 2.220446049250313e-16 * Math.abs(b) + 0.5 * xtol;
    const xm = 0.5 * (c - b);
    if (Math.abs(xm) <= tol || fb === 0) return b;
    if (Math.abs(e) >= tol && Math.abs(fa) > Math.abs(fb)) {
      const s = fb / fa;
      let p: number;
      let q: number;
      if (a === c) {
        p = 2 * xm * s;
        q = 1 - s;
      } else {
        q = fa / fc;
        const r = fb / fc;
        p = s * (2 * xm * q * (q - r) - (b - a) * (r - 1));
        q = (q - 1) * (r - 1) * (s - 1);
      }
      if (p > 0) q = -q;
      p = Math.abs(p);
      if (2 * p < Math.min(3 * xm * q - Math.abs(tol * q), Math.abs(e * q))) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a = b;
    fa = fb;
    if (Math.abs(d) > tol) b += d;
    else b += xm >= 0 ? tol : -tol;
    fb = fn(b);
  }
  return b;
}

/** Thomas tridiagonal solver solving `lower[i]*x[i-1] + diag[i]*x[i] + upper[i]*x[i+1] = rhs[i]`. */
function solveTridiagonal(
  lower: Float64Array,
  diag: Float64Array,
  upper: Float64Array,
  rhs: Float64Array,
  n: number,
  out: Float64Array,
  workC: Float64Array,
  workD: Float64Array
): void {
  let inv = 1.0 / diag[0];
  workC[0] = upper[0] * inv;
  workD[0] = rhs[0] * inv;
  for (let i = 1; i < n; i++) {
    const denom = diag[i] - lower[i] * workC[i - 1];
    inv = 1.0 / denom;
    workC[i] = i < n - 1 ? upper[i] * inv : 0;
    workD[i] = (rhs[i] - lower[i] * workD[i - 1]) * inv;
  }
  out[n - 1] = workD[n - 1];
  for (let i = n - 2; i >= 0; i--) {
    out[i] = workD[i] - workC[i] * out[i + 1];
  }
}

// ---------------------------------------------------------------------------
// Falkner–Skan similarity ODE & exact thermal similarity solver
// ---------------------------------------------------------------------------

export interface FalknerSkanHydro {
  beta: number;
  eta: Float64Array;
  f: Float64Array;
  fp: Float64Array;
  fpp: Float64Array;
  fdd0: number;
  disp: number;
  mom: number;
  H: number;
}

export interface FalknerSkanThermalExact {
  eta_vel: Float64Array;
  f: Float64Array;
  fp: Float64Array;
  eta_th: Float64Array;
  theta: Float64Array;
  thetad0: number;
  nu_coeff: number;
  mom: number;
  disp: number;
  H: number;
  fdd0: number;
}

export function solveFalknerSkanODE(beta: number, etaMax = 10.0, nPts = 401): FalknerSkanHydro {
  const eta = new Float64Array(nPts);
  const dEta = etaMax / (nPts - 1);
  for (let i = 0; i < nPts; i++) eta[i] = i * dEta;

  const f = new Float64Array(nPts);
  const fp = new Float64Array(nPts);
  const fpp = new Float64Array(nPts);

  const shoot = (s: number): number => {
    let y0 = 0;
    let y1 = 0;
    let y2 = s;
    f[0] = 0;
    fp[0] = 0;
    fpp[0] = s;
    const h = dEta;
    const hh = 0.5 * h;
    for (let k = 0; k < nPts - 1; k++) {
      const k10 = y1;
      const k11 = y2;
      const k12 = -y0 * y2 - beta * (1 - y1 * y1);

      const a0 = y0 + hh * k10;
      const a1 = y1 + hh * k11;
      const a2 = y2 + hh * k12;
      const k20 = a1;
      const k21 = a2;
      const k22 = -a0 * a2 - beta * (1 - a1 * a1);

      const b0 = y0 + hh * k20;
      const b1 = y1 + hh * k21;
      const b2 = y2 + hh * k22;
      const k30 = b1;
      const k31 = b2;
      const k32 = -b0 * b2 - beta * (1 - b1 * b1);

      const c0 = y0 + h * k30;
      const c1 = y1 + h * k31;
      const c2 = y2 + h * k32;
      const k40 = c1;
      const k41 = c2;
      const k42 = -c0 * c2 - beta * (1 - c1 * c1);

      y0 += (h / 6) * (k10 + 2 * k20 + 2 * k30 + k40);
      y1 += (h / 6) * (k11 + 2 * k21 + 2 * k31 + k41);
      y2 += (h / 6) * (k12 + 2 * k22 + 2 * k32 + k42);
      if (!Number.isFinite(y0) || !Number.isFinite(y1) || !Number.isFinite(y2)) {
        return y1 >= 0 ? 10.0 : -10.0;
      }
      if (y1 < -1e-3) return -10.0;
      if (y1 > 1.01 && y2 > 0) return 10.0;
      f[k + 1] = y0;
      fp[k + 1] = y1;
      fpp[k + 1] = y2;
    }
    return y1 - 1.0;
  };

  let lo: number;
  let hi: number;
  if (beta >= 0) {
    const sEst = beta > 0 ? 0.4696 + 0.76 * Math.pow(beta, 0.85) : 0.4696;
    lo = Math.max(0, sEst - 0.5);
    hi = sEst + 0.6;
  } else {
    const sEst = Math.max(0.01, 0.4696 * Math.sqrt(Math.max(0, 1 + beta / 0.19884)));
    lo = 0;
    hi = Math.max(0.25, sEst + 0.25);
  }

  let fLo = shoot(lo);
  let step = 0;
  while (fLo > 0 && lo > 0 && step < 10) {
    lo = Math.max(0, lo - 0.3);
    fLo = shoot(lo);
    step++;
  }
  let fHi = shoot(hi);
  step = 0;
  while (fHi < 0 && step < 15) {
    hi += 0.4;
    fHi = shoot(hi);
    step++;
  }

  const sOpt = brentRoot(shoot, lo, hi, 1e-11, 120);
  shoot(sOpt);

  for (let i = 0; i < nPts; i++) {
    if (fp[i] < 0) fp[i] = 0;
    else if (fp[i] > 1) fp[i] = 1;
  }

  const disp = eta[nPts - 1] - f[nPts - 1];
  const momIntegrand = new Float64Array(nPts);
  for (let i = 0; i < nPts; i++) momIntegrand[i] = fp[i] * (1 - fp[i]);
  const mom = trapz(momIntegrand, eta);

  return {
    beta,
    eta,
    f: new Float64Array(f),
    fp: new Float64Array(fp),
    fpp: new Float64Array(fpp),
    fdd0: fpp[0],
    disp,
    mom,
    H: disp / mom,
  };
}

const EXACT_CACHE = new Map<string, FalknerSkanThermalExact>();

export function solveFalknerSkanThermalExact(
  beta: number,
  Pr: number,
  thermalBC: ThermalBC = 'const_temp',
  etaMaxVel = 10.0
): FalknerSkanThermalExact {
  const key = `${beta.toFixed(6)}|${Pr.toFixed(6)}|${thermalBC}|${etaMaxVel}`;
  const hit = EXACT_CACHE.get(key);
  if (hit) return hit;

  const sol = solveFalknerSkanODE(beta, etaMaxVel, 601);
  const etaVel = sol.eta;
  const fVel = sol.f;
  const fdVel = sol.fp;

  const etaMaxTh = Math.max(etaMaxVel, 14.0 / Math.sqrt(Math.max(Pr, 1e-4)));
  const innerEnd = Math.min(6.0, etaMaxTh);
  const nInner = 601;
  const nOutExtra = etaMaxTh > 6.0 ? Math.max(400, Math.floor(40 * (etaMaxTh - 6.0))) - 1 : 0;
  const nTh = nInner + nOutExtra;
  const etaTh = new Float64Array(nTh);
  for (let i = 0; i < nInner; i++) etaTh[i] = (i / (nInner - 1)) * innerEnd;
  for (let i = 0; i < nOutExtra; i++) {
    etaTh[nInner + i] = 6.0 + ((i + 1) / nOutExtra) * (etaMaxTh - 6.0);
  }

  const fTh = new Float64Array(nTh);
  const fdTh = new Float64Array(nTh);
  const etaVelEnd = etaVel[etaVel.length - 1];
  const fVelEnd = fVel[fVel.length - 1];
  for (let i = 0; i < nTh; i++) {
    const e = etaTh[i];
    fTh[i] = e <= etaVelEnd ? interp1D(e, etaVel, fVel) : fVelEnd + (e - etaVelEnd);
    fdTh[i] = interp1D(e, etaVel, fdVel);
  }

  let theta: Float64Array;
  let thetad0: number;

  if (thermalBC === 'const_temp') {
    const g = new Float64Array(nTh);
    let intF = 0;
    g[0] = 1.0;
    for (let i = 1; i < nTh; i++) {
      intF += 0.5 * (fTh[i - 1] + fTh[i]) * (etaTh[i] - etaTh[i - 1]);
      const arg = Math.max(-50.0, Math.min(500.0, Pr * intF));
      g[i] = Math.exp(-arg);
    }
    const intG = new Float64Array(nTh);
    for (let i = 1; i < nTh; i++) {
      intG[i] = intG[i - 1] + 0.5 * (g[i - 1] + g[i]) * (etaTh[i] - etaTh[i - 1]);
    }
    const total = intG[nTh - 1];
    theta = new Float64Array(nTh);
    for (let i = 0; i < nTh; i++) {
      theta[i] = Math.max(0, Math.min(1, 1.0 - intG[i] / total));
    }
    thetad0 = -1.0 / total;
  } else {
    const lower = new Float64Array(nTh);
    const diag = new Float64Array(nTh);
    const upper = new Float64Array(nTh);
    const rhs = new Float64Array(nTh);
    const h0 = etaTh[1] - etaTh[0];
    diag[0] = 1.0;
    upper[0] = -1.0;
    rhs[0] = h0;
    for (let i = 1; i < nTh - 1; i++) {
      const hm = etaTh[i] - etaTh[i - 1];
      const hp = etaTh[i + 1] - etaTh[i];
      const hsum = hm + hp;
      const b = Pr * fTh[i];
      const c = Pr * (1 - beta) * fdTh[i];
      lower[i] = (2 - b * hp) / (hm * hsum);
      diag[i] = -2 / (hm * hp) + (b * (hp - hm)) / (hm * hp) - c;
      upper[i] = (2 + b * hm) / (hp * hsum);
    }
    diag[nTh - 1] = 1.0;
    rhs[nTh - 1] = 0.0;
    const phi = new Float64Array(nTh);
    solveTridiagonal(lower, diag, upper, rhs, nTh, phi, new Float64Array(nTh), new Float64Array(nTh));
    const phi0 = phi[0];
    theta = new Float64Array(nTh);
    for (let i = 0; i < nTh; i++) {
      theta[i] = Math.max(0, Math.min(1, phi[i] / phi0));
    }
    thetad0 = -1.0 / phi0;
  }

  const out: FalknerSkanThermalExact = {
    eta_vel: etaVel,
    f: fVel,
    fp: fdVel,
    eta_th: etaTh,
    theta,
    thetad0,
    nu_coeff: -thetad0 / Math.sqrt(2.0 - beta),
    mom: sol.mom,
    disp: sol.disp,
    H: sol.H,
    fdd0: sol.fdd0,
  };
  if (EXACT_CACHE.size < 64) EXACT_CACHE.set(key, out);
  return out;
}

// ---------------------------------------------------------------------------
// Cached Falkner–Skan laminar profile library sorted by Hk
// ---------------------------------------------------------------------------

interface FSTable {
  H: Float64Array;
  beta: Float64Array;
  mom: Float64Array;
  eta: Float64Array;
  fp: Float64Array[];
  H_min: number;
  H_max: number;
}

let cachedFSTable: FSTable | null = null;

function getFSTable(): FSTable {
  if (cachedFSTable) return cachedFSTable;
  const betas = [
    -0.198, -0.195, -0.19, -0.18, -0.165, -0.15, -0.13, -0.10, -0.07,
    -0.04, 0.0, 0.05, 0.10, 0.18, 0.28, 0.40, 0.55, 0.75, 1.0,
    1.3, 1.6, 2.0,
  ];
  const entries = betas.map((b) => solveFalknerSkanODE(b, 10.0, 401));
  entries.sort((a, b) => a.H - b.H);
  const H = Float64Array.from(entries.map((e) => e.H));
  cachedFSTable = {
    H,
    beta: Float64Array.from(entries.map((e) => e.beta)),
    mom: Float64Array.from(entries.map((e) => e.mom)),
    eta: entries[0].eta,
    fp: entries.map((e) => e.fp),
    H_min: H[0],
    H_max: H[H.length - 1],
  };
  return cachedFSTable;
}

function laminarVelocityProfile(
  tbl: FSTable,
  Hk: number,
  ue: number,
  theta: number,
  n: Float64Array,
  uOut: Float64Array,
  fpTmp: Float64Array
): { delta99: number; clamped: boolean } {
  let hUse = Hk;
  let clamped = false;
  if (hUse > tbl.H_max) {
    hUse = tbl.H_max;
    clamped = true;
  } else if (hUse < tbl.H_min) {
    hUse = tbl.H_min;
  }

  let idx = 0;
  while (idx < tbl.H.length && tbl.H[idx] < hUse) idx++;

  let momInt: number;
  const nEtaTbl = tbl.eta.length;
  if (idx === 0) {
    fpTmp.set(tbl.fp[0]);
    momInt = tbl.mom[0];
  } else if (idx >= tbl.H.length) {
    fpTmp.set(tbl.fp[tbl.H.length - 1]);
    momInt = tbl.mom[tbl.H.length - 1];
  } else {
    const w = (hUse - tbl.H[idx - 1]) / (tbl.H[idx] - tbl.H[idx - 1]);
    const om = 1 - w;
    const f0 = tbl.fp[idx - 1];
    const f1 = tbl.fp[idx];
    for (let k = 0; k < nEtaTbl; k++) fpTmp[k] = om * f0[k] + w * f1[k];
    momInt = om * tbl.mom[idx - 1] + w * tbl.mom[idx];
  }

  const scale = Math.max(theta, 1e-12) / Math.max(momInt, 1e-6);
  for (let j = 0; j < n.length; j++) {
    uOut[j] = ue * interp1D(n[j] / scale, tbl.eta, fpTmp, 0.0, 1.0);
  }
  const eta99 = interp1D(0.99, fpTmp, tbl.eta);
  return { delta99: eta99 * scale, clamped };
}

// ---------------------------------------------------------------------------
// Turbulent composite Spalding + Coles wake & Cebeci–Smith eddy viscosity
// ---------------------------------------------------------------------------

const KAPPA = 0.41;
const B_LOG = 5.0;
const A_PLUS = 26.0;
const ALPHA_CLAUSER = 0.0168;
const EKT = Math.exp(-KAPPA * B_LOG);

function spaldingUPlusScalar(yp: number): number {
  const y = Math.max(yp, 0);
  let up = y < 10.0 ? y : Math.log(Math.max(y, 1.0)) / KAPPA + B_LOG;
  for (let k = 0; k < 7; k++) {
    const ku = Math.max(0, Math.min(40, KAPPA * up));
    const eku = Math.exp(ku);
    const ku2 = ku * ku;
    const f = up + EKT * (eku - 1 - ku - 0.5 * ku2 - (ku2 * ku) / 6) - y;
    const df = Math.max(1.0, 1 + KAPPA * EKT * (eku - 1 - ku - 0.5 * ku2));
    const step = Math.max(-5.0, Math.min(5.0, f / df));
    up = Math.max(up - step, 0);
  }
  return up;
}

function turbulentProfileAndNut(
  ue: number,
  ds: number,
  theta: number,
  cf: number,
  nu: number,
  n: Float64Array,
  uOut: Float64Array,
  nutOut: Float64Array,
  uRatTmp: Float64Array,
  dudnTmp: Float64Array
): { delta99: number; sep: boolean } {
  const sep = cf <= 1e-6;
  const cfEff = Math.max(cf, 1e-5);
  const ueEff = Math.max(ue, 1e-9);
  const uTau = ueEff * Math.sqrt(0.5 * cfEff);
  const upEdge = ueEff / uTau;

  const thEff = Math.max(theta, 1e-12);
  const dsEff = Math.max(ds, thEff);
  const HEff = Math.max(1.15, Math.min(3.8, dsEff / thEff));
  const delta = Math.max((thEff * HEff * (HEff + 1)) / (HEff - 1), (5.0 * nu) / uTau);

  const deltaPlus = Math.max((delta * uTau) / nu, 1.0);
  const upInnerEdge = spaldingUPlusScalar(deltaPlus);
  const piWake = Math.max(0, 0.5 * KAPPA * (upEdge - upInnerEdge));
  const wakeCoef = (2 * piWake) / KAPPA;
  const invDelta = 1.0 / Math.max(delta, 1e-12);
  const invNu = uTau / nu;

  const M = n.length;
  for (let j = 0; j < M; j++) {
    const y = n[j];
    if (y < delta) {
      const xi = Math.max(0, Math.min(1, y * invDelta));
      const sw = Math.sin(0.5 * Math.PI * xi);
      const wake = wakeCoef * sw * sw;
      const upIn = spaldingUPlusScalar(y * invNu);
      const ur = Math.max(0, Math.min(1, (upIn + wake) / upEdge));
      uRatTmp[j] = ur;
      uOut[j] = ueEff * ur;
    } else {
      uRatTmp[j] = 1.0;
      uOut[j] = ueEff;
    }
  }

  const d99 = uRatTmp[M - 1] >= 0.99 ? interp1D(0.99, uRatTmp, n) : delta;

  gradient1DEdge2(uOut, n, dudnTmp);
  dudnTmp[0] = (uTau * uTau) / nu;
  for (let j = 0; j < M; j++) {
    const y = n[j];
    if (y >= 2.0 * delta) {
      nutOut[j] = 0;
      continue;
    }
    const dudn = dudnTmp[j] > 0 ? dudnTmp[j] : 0;
    const yp = y * invNu;
    const lMix = KAPPA * y * (1 - Math.exp(-yp / A_PLUS));
    const nutIn = lMix * lMix * dudn;
    const r = Math.max(0, Math.min(3, y * invDelta));
    const r2 = r * r;
    const gammaK = 1 / (1 + 5.5 * r2 * r2 * r2);
    const nutOutC = ALPHA_CLAUSER * ueEff * dsEff * gammaK;
    nutOut[j] = nutIn < nutOutC ? nutIn : nutOutC;
  }
  nutOut[0] = 0;

  return { delta99: d99, sep };
}

// ---------------------------------------------------------------------------
// Stretched wall-normal grid & Patankar power-law FV energy marching
// ---------------------------------------------------------------------------

function makeStretchedEta(nEta: number, dEtaWall: number): Float64Array {
  const m = nEta - 1;
  const d0 = Math.max(1e-6, Math.min(0.5 / m, dEtaWall));
  const sumLen = (r: number) =>
    Math.abs(r - 1.0) < 1e-9 ? d0 * m : (d0 * (Math.pow(r, m) - 1.0)) / (r - 1.0);

  const eta = new Float64Array(nEta);
  if (sumLen(1.0) >= 1.0) {
    for (let i = 0; i < nEta; i++) eta[i] = i / m;
    return eta;
  }
  const r = brentRoot((rv) => sumLen(rv) - 1.0, 1.0 + 1e-7, 1.5, 1e-10, 120);
  let step = d0;
  let acc = 0;
  for (let i = 0; i < m; i++) {
    acc += step;
    eta[i + 1] = acc;
    step *= r;
  }
  eta[m] = 1.0;
  return eta;
}

function powerLawA(pe: number): number {
  const t = 1.0 - 0.1 * Math.abs(pe);
  if (t <= 0) return 0;
  const t2 = t * t;
  return t2 * t2 * t;
}

function computeDeltaT99(n: Float64Array, T: Float64Array, TWall: number, TEdge: number): number {
  const dT = TWall - TEdge;
  if (Math.abs(dT) < 1e-12) return 0;
  const M = n.length;
  let prev = (T[0] - TEdge) / dT;
  if (prev <= 0.01) return 0;
  for (let k = 1; k < M; k++) {
    const curr = (T[k] - TEdge) / dT;
    if (curr <= 0.01) {
      const den = curr - prev;
      if (Math.abs(den) < 1e-15) return n[k];
      return n[k - 1] + ((0.01 - prev) / den) * (n[k] - n[k - 1]);
    }
    prev = curr;
  }
  return n[M - 1];
}

interface RefinedSurface {
  s: Float64Array;
  x: Float64Array;
  y: Float64Array;
  ue: Float64Array;
  ds: Float64Array;
  th: Float64Array;
  cf: Float64Array;
  hk: Float64Array;
  turb: Uint8Array;
}

function refineSurfaceStations(
  s: number[],
  x: number[],
  y: number[],
  ue: number[],
  ds: number[],
  th: number[],
  cf: number[],
  hk: number[],
  turb: boolean[],
  substeps: number
): RefinedSurface {
  const nIn = s.length;
  const sub = Math.max(1, Math.round(substeps));
  if (sub <= 1 || nIn < 2) {
    return {
      s: Float64Array.from(s),
      x: Float64Array.from(x),
      y: Float64Array.from(y),
      ue: Float64Array.from(ue),
      ds: Float64Array.from(ds),
      th: Float64Array.from(th),
      cf: Float64Array.from(cf),
      hk: Float64Array.from(hk),
      turb: Uint8Array.from(turb, (b) => (b ? 1 : 0)),
    };
  }
  const nOut = (nIn - 1) * sub + 1;
  const os = new Float64Array(nOut);
  const ox = new Float64Array(nOut);
  const oy = new Float64Array(nOut);
  const oue = new Float64Array(nOut);
  const ods = new Float64Array(nOut);
  const oth = new Float64Array(nOut);
  const ocf = new Float64Array(nOut);
  const ohk = new Float64Array(nOut);
  const oturb = new Uint8Array(nOut);

  let idx = 0;
  for (let i = 0; i < nIn - 1; i++) {
    for (let k = 0; k < sub; k++) {
      const t = k / sub;
      os[idx] = s[i] + t * (s[i + 1] - s[i]);
      ox[idx] = x[i] + t * (x[i + 1] - x[i]);
      oy[idx] = y[i] + t * (y[i + 1] - y[i]);
      oue[idx] = ue[i] + t * (ue[i + 1] - ue[i]);
      ods[idx] = ds[i] + t * (ds[i + 1] - ds[i]);
      oth[idx] = th[i] + t * (th[i + 1] - th[i]);
      ocf[idx] = cf[i] + t * (cf[i + 1] - cf[i]);
      ohk[idx] = hk[i] + t * (hk[i + 1] - hk[i]);
      oturb[idx] = turb[i] ? 1 : 0;
      idx++;
    }
  }
  os[idx] = s[nIn - 1];
  ox[idx] = x[nIn - 1];
  oy[idx] = y[nIn - 1];
  oue[idx] = ue[nIn - 1];
  ods[idx] = ds[nIn - 1];
  oth[idx] = th[nIn - 1];
  ocf[idx] = cf[nIn - 1];
  ohk[idx] = hk[nIn - 1];
  oturb[idx] = turb[nIn - 1] ? 1 : 0;

  return { s: os, x: ox, y: oy, ue: oue, ds: ods, th: oth, cf: ocf, hk: ohk, turb: oturb };
}

// ---------------------------------------------------------------------------
// Public core solver for a single surface
// ---------------------------------------------------------------------------

export interface SurfaceThermalInput {
  s: ArrayLike<number>;
  x: ArrayLike<number>;
  y: ArrayLike<number>;
  ue: ArrayLike<number>;
  delta_star: ArrayLike<number>;
  theta: ArrayLike<number>;
  cf: ArrayLike<number>;
  hk: ArrayLike<number>;
  turb: ArrayLike<boolean | number>;
  fluid: FluidProperties;
  thermal_bc?: ThermalBC;
  T_wall?: number;
  q_wall?: number;
  Pr_t?: number;
  n_eta?: number;
  substeps?: number;
  is_upper?: boolean;
  stagnation_K?: number | null;
  include_recovery?: boolean;
  V_inf_ref?: number;
  initial_profile?: {
    eta_th: Float64Array;
    theta: Float64Array;
    thetad0: number;
    scale: number;
  };
  s_origin_offset?: number;
}

export function solveThermalSurface(input: SurfaceThermalInput): ThermalSurfaceResult {
  const thermalBC: ThermalBC = input.thermal_bc ?? 'const_temp';
  const TWallSet = input.T_wall ?? 320.0;
  const qWallSet = input.q_wall ?? 500.0;
  const PrT = input.Pr_t ?? 0.85;
  const nEta = Math.max(40, Math.round(input.n_eta ?? 160));
  const substeps = Math.max(1, Math.round(input.substeps ?? 2));
  const isUpper = input.is_upper ?? true;
  const includeRecovery = input.include_recovery ?? false;
  const sOriginOffset = input.s_origin_offset ?? 0.0;
  const fluid = input.fluid;

  const nIn = input.s.length;
  const sArr: number[] = [];
  const xArr: number[] = [];
  const yArr: number[] = [];
  const ueArr: number[] = [];
  const dsArr: number[] = [];
  const thArr: number[] = [];
  const cfArr: number[] = [];
  const hkArr: number[] = [];
  const turbArr: boolean[] = [];

  let ueMax = 0;
  for (let i = 0; i < nIn; i++) {
    const u = Math.max(0, input.ue[i]);
    if (u > ueMax) ueMax = u;
    sArr.push(input.s[i]);
    xArr.push(input.x[i]);
    yArr.push(input.y[i]);
    ueArr.push(u);
    dsArr.push(Math.max(1e-12, input.delta_star[i]));
    thArr.push(Math.max(1e-12, input.theta[i]));
    cfArr.push(input.cf[i]);
    hkArr.push(input.hk[i]);
    turbArr.push(Boolean(input.turb[i]));
  }

  let K: number;
  if (input.stagnation_K !== undefined && input.stagnation_K !== null) {
    K = input.stagnation_K;
  } else if (sArr[0] > 0 && ueArr[0] > 0) {
    K = ueArr[0] / sArr[0];
  } else if (nIn >= 2 && sArr[1] > sArr[0]) {
    K = (ueArr[1] - ueArr[0]) / (sArr[1] - sArr[0]);
  } else {
    K = 0;
  }

  const hasStagNode = !input.initial_profile && sArr[0] > 1e-12 && K > 0;
  const hiemenz = hasStagNode || !input.initial_profile
    ? solveFalknerSkanThermalExact(1.0, fluid.Pr, 'const_temp')
    : null;

  if (hasStagNode && hiemenz) {
    const ell0 = Math.sqrt(fluid.nu / K);
    sArr.unshift(0);
    xArr.unshift(xArr[0]);
    yArr.unshift(yArr[0]);
    ueArr.unshift(0);
    dsArr.unshift(hiemenz.disp * ell0);
    thArr.unshift(hiemenz.mom * ell0);
    cfArr.unshift(0);
    hkArr.unshift(hiemenz.H);
    turbArr.unshift(false);
  }

  const ref = refineSurfaceStations(sArr, xArr, yArr, ueArr, dsArr, thArr, cfArr, hkArr, turbArr, substeps);
  const Ns = ref.s.length;
  const rhoCp = fluid.rho * fluid.cp;
  const Pr = fluid.Pr;
  const nu = fluid.nu;
  const alpha = fluid.alpha;
  const kF = fluid.k;
  const TInf = fluid.T_inf;
  const VInfSq = input.V_inf_ref !== undefined ? input.V_inf_ref * input.V_inf_ref : ueMax * ueMax;

  const TEdge = new Float64Array(Ns);
  for (let i = 0; i < Ns; i++) {
    if (includeRecovery) {
      const rFac = ref.turb[i] ? Math.pow(Pr, 1 / 3) : Math.sqrt(Pr);
      TEdge[i] = TInf + (0.5 * VInfSq) / fluid.cp - ((1 - rFac) * 0.5 * ref.ue[i] * ref.ue[i]) / fluid.cp;
    } else {
      TEdge[i] = TInf;
    }
  }

  const tbl = getFSTable();
  const prFactor = Math.max(1.0, 1.45 / Math.sqrt(Math.max(Pr, 1e-3)));
  const HDom = new Float64Array(Ns);
  let hAcc = 0;
  for (let i = 0; i < Ns; i++) {
    let deltaEst: number;
    if (!ref.turb[i]) {
      const hUse = Math.max(tbl.H_min, Math.min(tbl.H_max, ref.hk[i]));
      const momInt = interp1D(hUse, tbl.H, tbl.mom);
      deltaEst = (7.0 * ref.th[i]) / Math.max(momInt, 1e-6);
    } else {
      deltaEst = Math.max(12.0 * ref.th[i], 3.5 * ref.ds[i]);
    }
    const hRaw = Math.max(1e-6, deltaEst * prFactor);
    if (hRaw > hAcc) hAcc = hRaw;
    HDom[i] = hAcc;
  }

  let anyTurb = false;
  for (let i = 0; i < Ns; i++) if (ref.turb[i]) { anyTurb = true; break; }
  let dEtaWall = anyTurb ? 3.0e-5 : 2.5e-4;
  if (Pr > 5.0) dEtaWall = Math.min(dEtaWall, 5.0e-5 / Math.sqrt(Pr / 5.0));
  const eta = makeStretchedEta(nEta, dEtaWall);

  // Flattened [Ns * nEta] output grids
  const nGrid = new Float64Array(Ns * nEta);
  const uGrid = new Float64Array(Ns * nEta);
  const TGrid = new Float64Array(Ns * nEta);
  const delta99 = new Float64Array(Ns);
  const deltaT = new Float64Array(Ns);
  const qwArr = new Float64Array(Ns);
  const TwArr = new Float64Array(Ns);
  const sepMask = new Uint8Array(Ns);

  // Reusable scratch buffers
  const nI = new Float64Array(nEta);
  const uI = new Float64Array(nEta);
  const nutI = new Float64Array(nEta);
  const alphaEff = new Float64Array(nEta);
  const nF = new Float64Array(nEta - 1);
  const dnC = new Float64Array(nEta - 1);
  const psiPrev = new Float64Array(nEta - 1);
  const psiCurr = new Float64Array(nEta - 1);
  const TPrev = new Float64Array(nEta);
  const TCurr = new Float64Array(nEta);
  const cN = new Float64Array(nEta - 1);
  const Mf = new Float64Array(nEta - 1);
  const FW = new Float64Array(nEta);
  const lower = new Float64Array(nEta);
  const diag = new Float64Array(nEta);
  const upper = new Float64Array(nEta);
  const rhs = new Float64Array(nEta);
  const workC = new Float64Array(nEta);
  const workD = new Float64Array(nEta);
  const fpTmp = new Float64Array(tbl.eta.length);
  const uRatTmp = new Float64Array(nEta);
  const dudnTmp = new Float64Array(nEta);

  let EStartDisc = 0;
  let EEndDisc = 0;
  let QOuterTot = 0;

  for (let i = 0; i < Ns; i++) {
    const H = HDom[i];
    for (let j = 0; j < nEta; j++) nI[j] = eta[j] * H;
    nGrid.set(nI, i * nEta);

    let d99I: number;
    let sepI: boolean;
    if (!ref.turb[i]) {
      const lr = laminarVelocityProfile(tbl, ref.hk[i], ref.ue[i], ref.th[i], nI, uI, fpTmp);
      d99I = lr.delta99;
      sepI = lr.clamped || (ref.cf[i] <= 0 && i > 0);
      nutI.fill(0);
    } else {
      const tr = turbulentProfileAndNut(
        ref.ue[i], ref.ds[i], ref.th[i], ref.cf[i], nu, nI, uI, nutI, uRatTmp, dudnTmp
      );
      d99I = tr.delta99;
      sepI = tr.sep;
    }

    uGrid.set(uI, i * nEta);
    delta99[i] = d99I;
    sepMask[i] = sepI ? 1 : 0;

    for (let j = 0; j < nEta; j++) alphaEff[j] = alpha + nutI[j] / PrT;

    // Cell faces & cumulative streamfunction at faces
    let psiAcc = 0;
    for (let j = 0; j < nEta - 1; j++) {
      const dn = nI[j + 1] - nI[j];
      dnC[j] = dn;
      const nf = 0.5 * (nI[j] + nI[j + 1]);
      nF[j] = nf;
      const uf = 0.5 * (uI[j] + uI[j + 1]);
      psiCurr[j] = psiAcc + 0.5 * (uI[j] + uf) * (nf - nI[j]);
      psiAcc += uf * dn;
    }

    if (i === 0) {
      if (input.initial_profile) {
        const ic = input.initial_profile;
        for (let j = 0; j < nEta; j++) {
          const th = interp1D(nI[j] / ic.scale, ic.eta_th, ic.theta, 1.0, 0.0);
          if (thermalBC === 'const_temp') {
            TCurr[j] = TEdge[0] + (TWallSet - TEdge[0]) * th;
          } else {
            const dTw0 = (qWallSet * ic.scale) / (-kF * ic.thetad0);
            TCurr[j] = TEdge[0] + dTw0 * th;
          }
        }
        qwArr[0] =
          thermalBC === 'const_temp'
            ? (-kF * (TWallSet - TEdge[0]) * ic.thetad0) / ic.scale
            : qWallSet;
      } else {
        const hm = hiemenz!;
        const ell0 = Math.sqrt(nu / Math.max(K, 1e-12));
        const h0 = (-kF * hm.thetad0) / ell0;
        for (let j = 0; j < nEta; j++) {
          const th = interp1D(nI[j] / ell0, hm.eta_th, hm.theta, 1.0, 0.0);
          if (thermalBC === 'const_temp') {
            TCurr[j] = TEdge[0] + (TWallSet - TEdge[0]) * th;
          } else {
            TCurr[j] = TEdge[0] + (qWallSet / h0) * th;
          }
        }
        qwArr[0] = thermalBC === 'const_temp' ? h0 * (TWallSet - TEdge[0]) : qWallSet;
      }
      TGrid.set(TCurr, 0);
      TwArr[0] = TCurr[0];
      deltaT[0] = computeDeltaT99(nI, TCurr, TwArr[0], TEdge[0]);

      let eSum = psiCurr[0] * (TCurr[0] - TEdge[0]);
      for (let j = 1; j < nEta - 1; j++) {
        eSum += (psiCurr[j] - psiCurr[j - 1]) * (TCurr[j] - TEdge[0]);
      }
      EStartDisc = rhoCp * eSum;
      EEndDisc = EStartDisc;
      TPrev.set(TCurr);
      psiPrev.set(psiCurr);
      continue;
    }

    const dsStep = ref.s[i] - ref.s[i - 1];
    if (dsStep <= 1e-15) {
      TCurr.set(TPrev);
      qwArr[i] = qwArr[i - 1];
    } else {
      // Patankar power-law finite-volume energy step
      for (let j = 0; j < nEta - 1; j++) {
        const af = 0.5 * (alphaEff[j] + alphaEff[j + 1]);
        const df = (dsStep * af) / dnC[j];
        const mf = -(psiCurr[j] - psiPrev[j]);
        Mf[j] = mf;
        const pe = df > 1e-30 ? mf / df : Math.sign(mf) * 1e6;
        const dA = df * powerLawA(pe);
        const cn = dA + (mf < 0 ? -mf : 0);
        const cs = dA + (mf > 0 ? mf : 0);
        cN[j] = cn;
        if (j < nEta - 2) lower[j + 1] = -cs;
      }
      FW[0] = Math.max(0, psiPrev[0]);
      for (let j = 1; j < nEta - 1; j++) {
        FW[j] = Math.max(0, psiPrev[j] - psiPrev[j - 1]);
      }
      FW[nEta - 1] = 0;

      for (let j = 1; j < nEta - 1; j++) {
        // lower[j] holds -c_S_next[j-1], so -lower[j] === c_S_next[j-1]
        diag[j] = FW[j] + cN[j] - lower[j];
        upper[j] = -cN[j];
        rhs[j] = FW[j] * TPrev[j];
      }

      if (thermalBC === 'const_temp') {
        diag[0] = 1.0;
        upper[0] = 0.0;
        rhs[0] = TWallSet;
      } else {
        diag[0] = FW[0] + cN[0];
        upper[0] = -cN[0];
        rhs[0] = FW[0] * TPrev[0] + dsStep * (qWallSet / rhoCp);
      }

      lower[nEta - 1] = 0;
      diag[nEta - 1] = 1.0;
      rhs[nEta - 1] = TEdge[i];

      solveTridiagonal(lower, diag, upper, rhs, nEta, TCurr, workC, workD);

      const qw =
        thermalBC === 'const_temp'
          ? (rhoCp / dsStep) * ((FW[0] + cN[0]) * TCurr[0] - cN[0] * TCurr[1] - FW[0] * TPrev[0])
          : qWallSet;
      qwArr[i] = qw;

      const last = nEta - 2;
      const qOut =
        (rhoCp / dsStep) *
        (cN[last] * (TCurr[last] - TCurr[last + 1]) + Mf[last] * (TCurr[last] - TEdge[i]));
      QOuterTot += qOut * dsStep;

      let eSum = psiCurr[0] * (TCurr[0] - TEdge[i]);
      for (let j = 1; j < nEta - 1; j++) {
        eSum += (psiCurr[j] - psiCurr[j - 1]) * (TCurr[j] - TEdge[i]);
      }
      EEndDisc = rhoCp * eSum;
    }

    TGrid.set(TCurr, i * nEta);
    TwArr[i] = TCurr[0];
    deltaT[i] = computeDeltaT99(nI, TCurr, TwArr[i], TEdge[i]);
    TPrev.set(TCurr);
    psiPrev.set(psiCurr);
  }

  // Discrete & trapezoidal global energy balance checks
  let energyBalanceRelErr = Number.NaN;
  let energyTrapzRelErr = Number.NaN;
  if (!includeRecovery) {
    let QIn = 0;
    for (let i = 1; i < Ns; i++) QIn += qwArr[i] * (ref.s[i] - ref.s[i - 1]);
    const dEDisc = EEndDisc - EStartDisc;
    energyBalanceRelErr = Math.abs(QIn - QOuterTot - dEDisc) / Math.max(Math.abs(QIn), Math.abs(dEDisc), 1e-12);

    const e0Arr = new Float64Array(nEta);
    const e1Arr = new Float64Array(nEta);
    const lastOff = (Ns - 1) * nEta;
    for (let j = 0; j < nEta; j++) {
      e0Arr[j] = uGrid[j] * (TGrid[j] - TInf);
      e1Arr[j] = uGrid[lastOff + j] * (TGrid[lastOff + j] - TInf);
    }
    const E0 = rhoCp * trapz(e0Arr, nGrid.subarray(0, nEta));
    const E1 = rhoCp * trapz(e1Arr, nGrid.subarray(lastOff, lastOff + nEta));
    const dETrap = E1 - E0;
    energyTrapzRelErr = Math.abs(QIn - dETrap) / Math.max(Math.abs(QIn), Math.abs(dETrap), 1e-12);
  }

  // Derived convective quantities
  const hArr = new Float64Array(Ns);
  const NuS = new Float64Array(Ns);
  const NuC = new Float64Array(Ns);
  const ReS = new Float64Array(Ns);
  const St = new Float64Array(Ns);
  const delta2 = new Float64Array(Ns);
  const intBuf = new Float64Array(nEta);

  let TwMin = Infinity;
  let TwMax = -Infinity;

  for (let i = 0; i < Ns; i++) {
    const dTw = TwArr[i] - TEdge[i];
    const hVal = Math.abs(dTw) > 1e-12 ? qwArr[i] / dTw : 0;
    hArr[i] = hVal;
    const sEff = Math.max(ref.s[i] + sOriginOffset, 1e-12);
    NuS[i] = (hVal * sEff) / kF;
    ReS[i] = (ref.ue[i] * sEff) / nu;
    St[i] = ref.ue[i] > 1e-9 ? hVal / (rhoCp * ref.ue[i]) : 0;
    if (TwArr[i] < TwMin) TwMin = TwArr[i];
    if (TwArr[i] > TwMax) TwMax = TwArr[i];

    if (ref.ue[i] > 1e-9 && Math.abs(dTw) > 1e-12) {
      const off = i * nEta;
      for (let j = 0; j < nEta; j++) {
        intBuf[j] = (uGrid[off + j] / ref.ue[i]) * ((TGrid[off + j] - TEdge[i]) / dTw);
      }
      delta2[i] = trapz(intBuf, nGrid.subarray(off, off + nEta));
    }
  }

  // Physical 2D grid coordinates around airfoil contour
  const gx = gradientUniformEdge2(ref.x);
  const gy = gradientUniformEdge2(ref.y);
  const XGrid = new Float64Array(Ns * nEta);
  const YGrid = new Float64Array(Ns * nEta);
  for (let i = 0; i < Ns; i++) {
    const mag = Math.max(Math.hypot(gx[i], gy[i]), 1e-12);
    const tx = gx[i] / mag;
    const ty = gy[i] / mag;
    const nx = isUpper ? -ty : ty;
    const ny = isUpper ? tx : -tx;
    const off = i * nEta;
    const xi = ref.x[i];
    const yi = ref.y[i];
    for (let j = 0; j < nEta; j++) {
      const dist = nGrid[off + j];
      XGrid[off + j] = xi + nx * dist;
      YGrid[off + j] = yi + ny * dist;
    }
  }

  const QPerSpan = trapz(qwArr, ref.s);
  const sLen = ref.s[Ns - 1] - ref.s[0];
  const hMean = sLen > 0 ? trapz(hArr, ref.s) / sLen : 0;

  return {
    thermal_bc: thermalBC,
    n_s: Ns,
    n_eta: nEta,
    s: ref.s,
    s_over_c: new Float64Array(Ns),
    x: ref.x,
    x_over_c: new Float64Array(Ns),
    y: ref.y,
    Ue: ref.ue,
    Cf: ref.cf,
    Hk: ref.hk,
    turb: ref.turb,
    separated_mask: sepMask,
    T_wall: TwArr,
    T_edge: TEdge,
    q_wall: qwArr,
    h: hArr,
    Nu_s: NuS,
    Nu_c: NuC,
    Re_s: ReS,
    St,
    delta99,
    delta_T: deltaT,
    delta2,
    n: nGrid,
    u: uGrid,
    T: TGrid,
    X: XGrid,
    Y: YGrid,
    Q_per_span: QPerSpan,
    h_mean: hMean,
    T_wall_max: TwMax,
    T_wall_min: TwMin,
    stagnation_K: K,
    energy_balance_rel_err: energyBalanceRelErr,
    energy_trapz_rel_err: energyTrapzRelErr,
  };
}

// ---------------------------------------------------------------------------
// Public airfoil-level wrapper coupled directly to `solveAirfoil` results
// ---------------------------------------------------------------------------

export function solveAirfoilThermalBL(
  aeroResult: AirfoilSolveResult,
  input: AirfoilThermalInput
): AirfoilThermalResult {
  if (!aeroResult.converged) {
    throw new Error('Cannot compute thermal BL from an unconverged aerodynamic solution.');
  }
  const upperIn = aeroResult.surfaces.upper;
  const lowerIn = aeroResult.surfaces.lower;
  if (!upperIn.theta.length || !lowerIn.theta.length) {
    throw new Error('Aerodynamic result must be viscous (containing theta, delta_star, Cf, Hk).');
  }

  const chordM = Math.max(0.01, input.chord_m ?? 1.0);
  const TInf = input.T_inf ?? 300.0;
  const PInf = input.P_inf ?? 101325.0;
  const thermalBC = input.thermal_bc;
  const TWall = input.T_wall ?? 320.0;
  const qWall = input.q_wall ?? 500.0;
  const PrT = input.Pr_t ?? 0.85;
  const nEta = Math.max(40, Math.round(input.n_eta ?? 160));
  const substeps = Math.max(1, Math.round(input.substeps ?? 2));
  const includeRecovery = input.include_recovery ?? false;

  const fluid = createAirProperties({ T_inf: TInf, P_inf: PInf, Pr: input.Pr ?? null });
  const VInf = (input.Re * fluid.nu) / chordM;

  // Stagnation velocity gradient K = dUe/ds|_0 averaged across upper & lower
  const kVals: number[] = [];
  for (const sd of [upperIn, lowerIn]) {
    const s0 = sd.s[0] * chordM;
    const u0 = sd.Ue[0] * VInf;
    if (s0 > 1e-12 && u0 > 0) kVals.push(u0 / s0);
  }
  const stagK = kVals.length ? kVals.reduce((a, b) => a + b, 0) / kVals.length : 0;

  const solveSide = (sd: typeof upperIn, isUpper: boolean): ThermalSurfaceResult => {
    const n = sd.s.length;
    const sM = new Float64Array(n);
    const xM = new Float64Array(n);
    const yM = new Float64Array(n);
    const ueMs = new Float64Array(n);
    const dsM = new Float64Array(n);
    const thM = new Float64Array(n);
    const turb = new Array<boolean>(n);
    for (let i = 0; i < n; i++) {
      sM[i] = sd.s[i] * chordM;
      xM[i] = sd.x[i] * chordM;
      yM[i] = sd.y[i] * chordM;
      ueMs[i] = sd.Ue[i] * VInf;
      dsM[i] = sd.delta_star[i] * chordM;
      thM[i] = sd.theta[i] * chordM;
      turb[i] = sd.regime[i] === 'turbulent';
    }
    const res = solveThermalSurface({
      s: sM,
      x: xM,
      y: yM,
      ue: ueMs,
      delta_star: dsM,
      theta: thM,
      cf: sd.Cf,
      hk: sd.Hk,
      turb,
      fluid,
      thermal_bc: thermalBC,
      T_wall: TWall,
      q_wall: qWall,
      Pr_t: PrT,
      n_eta: nEta,
      substeps,
      is_upper: isUpper,
      stagnation_K: stagK,
      include_recovery: includeRecovery,
      V_inf_ref: VInf,
    });
    for (let i = 0; i < res.n_s; i++) {
      res.Nu_c[i] = (res.h[i] * chordM) / fluid.k;
      res.x_over_c[i] = res.x[i] / chordM;
      res.s_over_c[i] = res.s[i] / chordM;
    }
    return res;
  };

  const upper = solveSide(upperIn, true);
  const lower = solveSide(lowerIn, false);

  const QTotal = upper.Q_per_span + lower.Q_per_span;
  const LTotal = (upper.s[upper.n_s - 1] - upper.s[0]) + (lower.s[lower.n_s - 1] - lower.s[0]);
  const hMean = (trapz(upper.h, upper.s) + trapz(lower.h, lower.s)) / Math.max(LTotal, 1e-12);
  const hStag = 0.5 * (upper.h[0] + lower.h[0]);

  const tbl = getFSTable();
  const warnings: string[] = [];
  for (const [side, sd] of [['upper', upper], ['lower', lower]] as const) {
    let nSep = 0;
    for (let i = 0; i < sd.n_s; i++) if (sd.separated_mask[i]) nSep++;
    if (nSep > 0) {
      warnings.push(
        `${side} surface has ${nSep} separated/LSB stations (Cf<=0 or Hk>${tbl.H_max.toFixed(2)}); FLARE-like non-negative velocity clamping applied.`
      );
    }
  }

  return {
    airfoil: aeroResult.geometry.name,
    thermal_bc: thermalBC,
    chord_m: chordM,
    Re: input.Re,
    V_inf: VInf,
    T_wall_set: thermalBC === 'const_temp' ? TWall : null,
    q_wall_set: thermalBC === 'const_flux' ? qWall : null,
    Pr_t: PrT,
    include_recovery: includeRecovery,
    fluid,
    summary: {
      Q_upper_W_per_m: upper.Q_per_span,
      Q_lower_W_per_m: lower.Q_per_span,
      Q_total_W_per_m: QTotal,
      h_mean_W_m2K: hMean,
      Nu_c_mean: (hMean * chordM) / fluid.k,
      h_stag_W_m2K: hStag,
      Nu_c_stag: 0.5 * (upper.Nu_c[0] + lower.Nu_c[0]),
      T_wall_max_K: Math.max(upper.T_wall_max, lower.T_wall_max),
      T_wall_min_K: Math.min(upper.T_wall_min, lower.T_wall_min),
      energy_err_upper: upper.energy_balance_rel_err,
      energy_err_lower: lower.energy_balance_rel_err,
      energy_trapz_err_upper: upper.energy_trapz_rel_err,
      energy_trapz_err_lower: lower.energy_trapz_rel_err,
    },
    surfaces: { upper, lower },
    warnings,
    n_eta: nEta,
    substeps,
  };
}
