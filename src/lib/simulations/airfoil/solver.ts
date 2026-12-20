/**
 * Coupled inviscid–viscous 2D airfoil solver (TypeScript port of K. J. Fidkowski's
 * MIT-licensed `mfoil`) using EXACT block-elimination / Schur complement for the
 * global Newton linear solve:
 *   - Eliminates the 3*Nsys block-bidiagonal boundary-layer variables (th, ds, sa)
 *     in O(Nsys^2) flops, keeping full machine-precision equivalence to SciPy spsolve.
 *   - Reduces dense LU factorization from (4*Nsys x 4*Nsys) (~920x920) to
 *     (Nsys x Nsys) (~230x230) -> ~64x fewer flops in LU!
 *
 * Pure zero-DOM module reusable across browser, Web Worker, Node tests, and future
 * icing / IPS modules.
 */

import {
  marchAmplification,
  residualNorm3,
  residualStation,
  residualTransition,
  solveStationInitStep,
  stagnationState,
  thwaitesInit,
} from './blSystem.ts';
import {
  cloneParam,
  createDefaultParam,
  getCf,
  getCp,
  getCttr,
  getH,
  getHk,
  getRet,
  getRho,
  getUk,
  initThermo,
  type BLParam,
  type Vec4,
} from './closures.ts';
import {
  computeTEInfo,
  makeAirfoilPanels,
  resolveAirfoilGeometry,
  type PanelGeometry,
} from './geometry.ts';
import { cosd, invert3x3, luFactor, luSolveMulti, norm2, sind, solveDenseVec } from './math.ts';
import {
  buildGamma,
  buildWake,
  calcUeM,
  getUeInv,
  rebuildUeM,
  stagpointFind,
  type InviscidSolution,
  type WakeGeometry,
} from './panel.ts';
import type {
  AeroAlert,
  AirfoilSolveInput,
  AirfoilSolveResult,
  AirfoilSurfaceData,
  BoundaryLayerRegime,
  ForcedTransitionSpec,
  PolarPoint,
  RepanelMode,
} from './types.ts';

const GAMMA_AIR = 1.4;

/**
 * Exact isentropic critical pressure coefficient Cp*(M) where local flow hits M = 1.
 */
export function computeCpCrit(mach: number): number | null {
  if (!Number.isFinite(mach) || mach <= 0.02 || mach >= 0.999) return null;
  const g = GAMMA_AIR;
  const m2 = mach * mach;
  const ratio = (2 + (g - 1) * m2) / (g + 1);
  return (2 / (g * m2)) * (Math.pow(ratio, g / (g - 1)) - 1);
}

/**
 * Estimate critical Mach number M_crit from minimum viscous Cp via Kármán–Tsien
 * scaling on the inferred incompressible Cp_0,min (1D bisection).
 */
export function estimateCriticalMach(cpMin: number, currentMach: number): number | null {
  if (!Number.isFinite(cpMin) || cpMin >= -1e-4) return null;

  // Invert Kármán–Tsien to recover approximate incompressible Cp0
  let cp0 = cpMin;
  if (currentMach > 0.02 && currentMach < 0.95) {
    const beta = Math.sqrt(1 - currentMach * currentMach);
    const lam = (currentMach * currentMach) / ((1 + beta) * (1 + beta));
    const denom = 1 - 0.5 * lam * (1 + beta) * cpMin;
    if (denom > 1e-4) {
      cp0 = (beta * cpMin) / denom;
    }
  }

  const f = (M: number): number => {
    const beta = Math.sqrt(1 - M * M);
    const lam = (M * M) / ((1 + beta) * (1 + beta));
    const ktDen = beta + 0.5 * lam * (1 + beta) * cp0;
    if (ktDen <= 1e-4) return -1e6; // Kármán–Tsien pole already exceeded (deeply supercritical)
    const cpKT = cp0 / ktDen;
    const cpStar = computeCpCrit(M) ?? -1e6;
    return cpKT - cpStar;
  };

  let lo = 0.05;
  let hi = 0.96;
  const fLo = f(lo);
  const fHi = f(hi);
  if (!Number.isFinite(fLo) || !Number.isFinite(fHi) || fLo <= 0 || fHi >= 0) {
    return fLo <= 0 ? lo : null;
  }
  for (let i = 0; i < 40; i++) {
    const mid = 0.5 * (lo + hi);
    const fm = f(mid);
    if (Math.abs(fm) < 1e-6 || hi - lo < 1e-5) return mid;
    if (fm > 0) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/**
 * Derive actionable engineering alerts (LSB, M_crit proximity, TE separation) from a solved result.
 */
export function computeAeroAlerts(
  surfaces: { upper: AirfoilSurfaceData; lower: AirfoilSurfaceData },
  mach: number,
  cpMin: number | null,
  cpCrit: number | null,
  machCrit: number | null,
  converged: boolean,
  geomWarnings: string[],
  viscous: boolean
): AeroAlert[] {
  const alerts: AeroAlert[] = [];

  for (const w of geomWarnings) {
    alerts.push({
      code: 'geometry_warning',
      severity: 'info',
      title: 'Geometry Normalized',
      detail: w,
    });
  }

  if (!converged) {
    alerts.push({
      code: 'non_converged',
      severity: 'critical',
      title: 'Solver Did Not Converge',
      detail: 'Residual did not reach tolerance (likely deep stall, massive separation, or sharp geometry).',
    });
  }

  // Compressibility / critical Mach check
  if (mach > 0.05) {
    if (
      (cpMin !== null && cpCrit !== null && cpMin <= cpCrit) ||
      (machCrit !== null && mach >= machCrit)
    ) {
      alerts.push({
        code: 'm_crit_exceeded',
        severity: 'critical',
        title: `Sonic Pocket Exceeded${machCrit !== null ? ` (M ≥ M_crit ≈ ${machCrit.toFixed(2)})` : ''}`,
        detail: `Min Cp (${cpMin?.toFixed(2) ?? '—'}) dropped below Cp* (${cpCrit?.toFixed(2) ?? '—'}). Kármán–Tsien subsonic model loses validity past M_crit.`,
      });
    } else if (machCrit !== null && machCrit - mach <= 0.1) {
      alerts.push({
        code: 'm_crit_near',
        severity: 'warning',
        title: `Approaching M_crit (≈ ${machCrit.toFixed(2)})`,
        detail: `Margin ΔM = ${(machCrit - mach).toFixed(2)} (Cp_min = ${cpMin?.toFixed(2) ?? '—'} vs Cp* = ${cpCrit?.toFixed(2) ?? '—'}).`,
      });
    }
  }

  if (!viscous) return alerts;

  const checkSurface = (surf: AirfoilSurfaceData, side: 'upper' | 'lower') => {
    const label = side === 'upper' ? 'Upper' : 'Lower';
    // 1. Laminar separation bubble (LSB): laminar Cf < 0 followed by turbulent reattachment Cf > 0
    let negStart: number | null = null;
    let reattachedAt: number | null = null;
    for (let i = 0; i < surf.x.length; i++) {
      if (surf.regime[i] === 'laminar' && surf.Cf[i] < 0) {
        if (negStart === null) negStart = surf.x[i];
      } else if (negStart !== null && surf.regime[i] === 'turbulent' && surf.Cf[i] > 0) {
        reattachedAt = surf.x[i];
        break;
      }
    }
    if (negStart !== null) {
      const bubbleLen = reattachedAt !== null ? reattachedAt - negStart : null;
      alerts.push({
        code: side === 'upper' ? 'lsb_upper' : 'lsb_lower',
        severity: 'warning',
        title: `Laminar Separation Bubble (${label})`,
        detail:
          reattachedAt !== null && bubbleLen !== null
            ? `Separated at x/c ≈ ${negStart.toFixed(2)}, reattached turbulent near ${reattachedAt.toFixed(2)} (length ${(bubbleLen * 100).toFixed(0)}%c).`
            : `Laminar reversed flow (Cf < 0) starting near x/c ≈ ${negStart.toFixed(2)}.`,
      });
    }

    // 2. Trailing-edge turbulent separation (x/c >= 0.70, Cf <= 0 or H > 2.4)
    let minTeCf = Infinity;
    let maxTeH = 0;
    let teSepX: number | null = null;
    for (let i = 0; i < surf.x.length; i++) {
      if (surf.x[i] >= 0.70 && surf.regime[i] === 'turbulent') {
        if (surf.Cf[i] < minTeCf) minTeCf = surf.Cf[i];
        if (surf.H[i] > maxTeH) maxTeH = surf.H[i];
        if (teSepX === null && (surf.Cf[i] <= 0 || surf.H[i] > 2.8)) {
          teSepX = surf.x[i];
        }
      }
    }
    if (teSepX !== null) {
      alerts.push({
        code: side === 'upper' ? 'te_separation_upper' : 'te_separation_lower',
        severity: 'critical',
        title: `Trailing-Edge Separation (${label})`,
        detail: `Turbulent separation onset near x/c ≈ ${teSepX.toFixed(2)} (max H = ${maxTeH.toFixed(2)}, min Cf = ${minTeCf.toExponential(1)}).`,
      });
    } else if (maxTeH > 2.4) {
      alerts.push({
        code: side === 'upper' ? 'te_separation_upper' : 'te_separation_lower',
        severity: 'warning',
        title: `High TE Adverse Gradient (${label})`,
        detail: `Elevated trailing-edge shape factor H = ${maxTeH.toFixed(2)} (> 2.4); approaching incipient separation.`,
      });
    }
  };

  checkSurface(surfaces.upper, 'upper');
  checkSurface(surfaces.lower, 'lower');

  return alerts;
}

/**
 * Stateful `mfoil` engine class supporting warm-start continuation across alpha sweeps.
 */
export class MFoilEngine {
  name: string;
  chord: number;
  wakelen = 1.0;
  xref: [number, number] = [0.25, 0.0];
  geomWarnings: string[];
  repanelMode: RepanelMode;
  npanel: number;

  foil: PanelGeometry;
  wake: WakeGeometry = {
    N: 0,
    x: new Float64Array(0),
    y: new Float64Array(0),
    s: new Float64Array(0),
    tx: new Float64Array(0),
    ty: new Float64Array(0),
  };

  param: BLParam = createDefaultParam();
  alpha = 0;
  Re = 1e5;
  Ma = 0;
  rho = 1.0;
  Vinf = 1.0;
  viscous = true;
  initbl = true;
  redowake = false;
  forcedTrip: ForcedTransitionSpec = {};

  isol: InviscidSolution | null = null;
  ueSigma: Float64Array = new Float64Array(0);
  ueM: Float64Array = new Float64Array(0);
  wgap: Float64Array = new Float64Array(0);
  Is: [number[], number[], number[]] = [[], [], []];
  turb: Uint8Array = new Uint8Array(0);
  Xt: [[number, number], [number, number]] = [
    [0, 0],
    [0, 0],
  ];
  xtLast = 0;

  // Global state U stored row-major as 4 x Nsys: row 0=th, 1=ds, 2=sa, 3=ue
  Nsys = 0;
  U: Float64Array = new Float64Array(0);
  conv = false;
  iterations = 0;
  resNorm = 0;

  // Post-processing
  cp: Float64Array = new Float64Array(0);
  cpi: Float64Array = new Float64Array(0);
  cl = 0;
  cm = 0;
  cdpi = 0;
  cd = 0;
  cdf = 0;
  cdp = 0;

  constructor(spec: AirfoilSolveInput['airfoil'], npanel = 199, repanel?: RepanelMode) {
    const geom = resolveAirfoilGeometry(spec);
    this.name = geom.name;
    this.chord = geom.chord;
    this.geomWarnings = geom.warnings;
    this.npanel = Math.max(40, Math.min(300, Math.round(npanel)));
    this.repanelMode =
      repanel ?? (spec.type !== 'naca' && spec.repanel ? spec.repanel : 'curvature');
    this.foil = makeAirfoilPanels(geom.points, this.npanel, this.repanelMode);
  }

  /**
   * Convert a chordwise forced trip `x_tr/c` into arc-length `xi` from stagnation on surface `si`.
   */
  private getForcedXi(si: 0 | 1): number | null {
    const xTr = si === 0 ? this.forcedTrip.lower : this.forcedTrip.upper;
    if (xTr === null || xTr === undefined || !Number.isFinite(xTr) || xTr >= 1.0) return null;
    const clampedX = Math.max(0.005, Math.min(0.995, xTr));
    const idxList = this.Is[si];
    const fx = this.foil.x;
    const xi = this.isol!.xi;
    for (let k = 1; k < idxList.length; k++) {
      const i0 = idxList[k - 1];
      const i1 = idxList[k];
      if (fx[i1] >= clampedX && fx[i1] > fx[i0]) {
        const t = (clampedX - fx[i0]) / (fx[i1] - fx[i0]);
        return xi[i0] + Math.max(0, Math.min(1, t)) * (xi[i1] - xi[i0]);
      }
    }
    return null;
  }

  private buildParamForSurface(si: number): BLParam {
    const p = cloneParam(this.param);
    p.wake = si === 2;
    p.turb = p.wake;
    p.simi = false;
    return p;
  }

  private stationParam(p: BLParam, j: number): void {
    p.turb = this.turb[j] === 1;
    p.simi = j === this.isol!.Istag[0] || j === this.isol!.Istag[1];
  }

  private identifySurfaces(): void {
    const isol = this.isol!;
    const lo: number[] = [];
    for (let i = isol.Istag[0]; i >= 0; i--) lo.push(i);
    const up: number[] = [];
    for (let i = isol.Istag[1]; i < this.foil.N; i++) up.push(i);
    const wk: number[] = [];
    for (let i = 0; i < this.wake.N; i++) wk.push(this.foil.N + i);
    this.Is = [lo, up, wk];
  }

  private setWakeGap(): void {
    const te = computeTEInfo(this.foil.x, this.foil.y, this.foil.N);
    const flen = 2.5;
    const dtdx = Math.min(Math.max(te.dtdx, -3 / flen), 3 / flen);
    const Lw = flen * te.hTE;
    const Nw = this.wake.N;
    const wgap = new Float64Array(Nw);
    const N = this.foil.N;
    const xi = this.isol!.xi;
    if (Lw > 1e-14) {
      for (let i = 0; i < Nw; i++) {
        const xib = (xi[N + i] - xi[N]) / Lw;
        if (xib <= 1) {
          wgap[i] = te.hTE * (1 + (2 + flen * dtdx) * xib) * (1 - xib) * (1 - xib);
        }
      }
    }
    this.wgap = wgap;
  }

  private solveInviscidInternal(): void {
    this.viscous = false;
    initThermo(this.param, this.rho, this.Vinf, this.chord, Math.max(this.Re, 1), this.Ma);
    this.isol = buildGamma(this.foil, this.chord, this.alpha);
    this.calcForce();
    this.conv = true;
  }

  private rebuildIsol(): void {
    const isol = this.isol!;
    const ca = cosd(this.alpha);
    const sa = sind(this.alpha);
    for (let i = 0; i < isol.N; i++) {
      isol.gam[i] = isol.gamref0[i] * ca + isol.gamref90[i] * sa;
    }
    if (!this.viscous) {
      stagpointFind(this.foil, this.wake, isol);
    } else if (this.redowake) {
      this.wake = buildWake(this.foil, isol, this.chord, this.wakelen, this.Vinf, this.alpha);
      this.identifySurfaces();
      const mat = calcUeM(this.foil, this.wake, isol);
      this.ueSigma = mat.ueSigma;
      this.ueM = mat.ueM;
    }
  }

  private stagpointMove(): void {
    const isol = this.isol!;
    const N = this.foil.N;
    const Nsys = this.Nsys;
    const ueRow = 3 * Nsys;
    let I0 = isol.Istag[0];
    let I1 = isol.Istag[1];

    let newpanel = true;
    if (this.U[ueRow + I1] < 0) {
      let j = I1;
      for (; j < N; j++) {
        if (this.U[ueRow + j] > 0) break;
      }
      if (j >= N) throw new Error('Stagnation point moved off upper trailing edge (deep stall / reversed flow).');
      for (let k = I1; k < j; k++) this.U[ueRow + k] *= -1;
      I0 = j - 1;
      I1 = j;
    } else if (this.U[ueRow + I0] < 0) {
      let j = I0;
      for (; j >= 0; j--) {
        if (this.U[ueRow + j] > 0) break;
      }
      if (j < 0) throw new Error('Stagnation point moved off lower trailing edge (deep negative stall).');
      for (let k = j + 1; k <= I0; k++) this.U[ueRow + k] *= -1;
      I0 = j;
      I1 = j + 1;
    } else {
      newpanel = false;
    }

    const ue0 = this.U[ueRow + I0];
    const ue1 = this.U[ueRow + I1];
    if (!(ue0 > 0 && ue1 > 0)) {
      throw new Error('Stagnation velocity sign error.');
    }
    const den = ue0 + ue1;
    const w1 = ue1 / den;
    const w2 = ue0 / den;
    const s0 = this.foil.s[I0];
    const s1 = this.foil.s[I1];
    isol.sstag = w1 * s0 + w2 * s1;
    isol.xstag = this.foil.x[I0] * w1 + this.foil.x[I1] * w2;
    isol.ystag = this.foil.y[I0] * w1 + this.foil.y[I1] * w2;
    const ds = (s1 - s0) / (den * den);
    isol.sstag_ue = [ue1 * ds, -ue0 * ds];

    for (let i = 0; i < N; i++) isol.xi[i] = Math.abs(this.foil.s[i] - isol.sstag);
    for (let i = 0; i < this.wake.N; i++) isol.xi[N + i] = this.wake.s[i] - isol.sstag;

    if (newpanel) {
      isol.Istag = [I0, I1];
      for (let i = 0; i < N; i++) isol.sgnue[i] = i <= I0 ? -1.0 : 1.0;
      this.identifySurfaces();
      rebuildUeM(this.foil, this.wake, isol, this.ueSigma, this.ueM);
    }
  }

  private computeWakeInitRes(param: BLParam): {
    R: [number, number, number];
    RUl: Float64Array;
    RUu: Float64Array;
    il: number;
    iu: number;
    iw: number;
  } {
    const il = this.Is[0][this.Is[0].length - 1];
    const iu = this.Is[1][this.Is[1].length - 1];
    const iw = this.Is[2][0];
    const Nsys = this.Nsys;
    const Ul: Vec4 = [this.U[il], this.U[Nsys + il], this.U[2 * Nsys + il], this.U[3 * Nsys + il]];
    const Uu: Vec4 = [this.U[iu], this.U[Nsys + iu], this.U[2 * Nsys + iu], this.U[3 * Nsys + iu]];
    const Uw: Vec4 = [this.U[iw], this.U[Nsys + iw], this.U[2 * Nsys + iw], this.U[3 * Nsys + iw]];
    const te = computeTEInfo(this.foil.x, this.foil.y, this.foil.N);

    const p = cloneParam(param);
    p.turb = true;
    p.wake = false;

    let ctl = Ul[2];
    let ctlG: Vec4 = [0, 0, 1, 0];
    if (!this.turb[il]) {
      const c = getCttr(Ul, p);
      ctl = c.val;
      ctlG = c.g;
    }
    let ctu = Uu[2];
    let ctuG: Vec4 = [0, 0, 1, 0];
    if (!this.turb[iu]) {
      const c = getCttr(Uu, p);
      ctu = c.val;
      ctuG = c.g;
    }
    const thsum = Ul[0] + Uu[0];
    const ctw = (ctl * Ul[0] + ctu * Uu[0]) / thsum;
    const ctwUl: Vec4 = [
      (ctlG[0] * Ul[0] + (ctl - ctw)) / thsum,
      (ctlG[1] * Ul[0]) / thsum,
      (ctlG[2] * Ul[0]) / thsum,
      (ctlG[3] * Ul[0]) / thsum,
    ];
    const ctwUu: Vec4 = [
      (ctuG[0] * Uu[0] + (ctu - ctw)) / thsum,
      (ctuG[1] * Uu[0]) / thsum,
      (ctuG[2] * Uu[0]) / thsum,
      (ctuG[3] * Uu[0]) / thsum,
    ];

    const R: [number, number, number] = [
      Uw[0] - (Ul[0] + Uu[0]),
      Uw[1] - (Ul[1] + Uu[1] + te.hTE),
      Uw[2] - ctw,
    ];
    const RUl = new Float64Array([
      -1, 0, 0, 0,
      0, -1, 0, 0,
      -ctwUl[0], -ctwUl[1], -ctwUl[2], -ctwUl[3],
    ]);
    const RUu = new Float64Array([
      -1, 0, 0, 0,
      0, -1, 0, 0,
      -ctwUu[0], -ctwUu[1], -ctwUu[2], -ctwUu[3],
    ]);
    return { R, RUl, RUu, il, iu, iw };
  }

  private storeTransition(si: 0 | 1, i: number): void {
    const xt = this.xtLast;
    const i0 = this.Is[si][i - 1];
    const i1 = this.Is[si][i];
    const xi0 = this.isol!.xi[i0];
    const xi1 = this.isol!.xi[i1];
    const x0 = this.foil.x[i0];
    const x1 = this.foil.x[i1];
    this.Xt[si][0] = xt;
    this.Xt[si][1] = x0 + ((xt - xi0) / (xi1 - xi0)) * (x1 - x0);
  }

  private initBoundaryLayer(): void {
    const Hmaxl = 3.8;
    const Hmaxt = 2.5;
    const ueinv = getUeInv(this.isol!, this.wake, this.alpha, true);
    const Nsys = this.foil.N + this.wake.N;
    this.Nsys = Nsys;

    if (!this.initbl && this.U.length === 4 * Nsys) {
      for (let i = 0; i < Nsys; i++) this.U[3 * Nsys + i] = ueinv[i];
      return;
    }

    this.U = new Float64Array(4 * Nsys);
    this.turb = new Uint8Array(Nsys);
    this.Xt = [
      [0, 0],
      [0, 0],
    ];

    const xiAll = this.isol!.xi;

    for (let si = 0; si < 3; si++) {
      const Is = this.Is[si];
      const N = Is.length;
      const xi = new Float64Array(N);
      const ue = new Float64Array(N);
      const aux = new Float64Array(N);
      let uemax = 0;
      for (let i = 0; i < N; i++) {
        const j = Is[i];
        xi[i] = xiAll[j];
        ue[i] = ueinv[j];
        if (Math.abs(ue[i]) > uemax) uemax = Math.abs(ue[i]);
        if (si === 2) aux[i] = this.wgap[i];
      }
      for (let i = 0; i < N; i++) {
        if (ue[i] < 1e-8 * uemax) ue[i] = 1e-8 * uemax;
      }

      const Uloc = new Float64Array(4 * N);
      const p = this.buildParamForSurface(si);
      const forcedXi = si < 2 ? this.getForcedXi(si as 0 | 1) : null;

      let i0 = 0;
      if (si < 2) {
        const hitstag = xi[0] < 1e-8 * xi[N - 1];
        const K = hitstag ? ue[1] / xi[1] : ue[0] / xi[0];
        const [th0, ds0] = thwaitesInit(K, p.mu0 / p.rho0);
        const xst = 1e-6;
        const Ust: Vec4 = [th0, ds0, 0, K * xst];
        for (let it = 0; it < 20; it++) {
          p.turb = false;
          p.simi = true;
          const res = residualStation(p, xst, xst, Ust, Ust, 0, 0);
          p.simi = false;
          if (residualNorm3(res.R) < 1e-10) break;
          const A = new Float64Array([
            res.RU[0 * 8 + 4] + res.RU[0 * 8 + 0],
            res.RU[0 * 8 + 5] + res.RU[0 * 8 + 1],
            res.RU[0 * 8 + 6] + res.RU[0 * 8 + 2],
            res.RU[1 * 8 + 4] + res.RU[1 * 8 + 0],
            res.RU[1 * 8 + 5] + res.RU[1 * 8 + 1],
            res.RU[1 * 8 + 6] + res.RU[1 * 8 + 2],
            res.RU[2 * 8 + 4] + res.RU[2 * 8 + 0],
            res.RU[2 * 8 + 5] + res.RU[2 * 8 + 1],
            res.RU[2 * 8 + 6] + res.RU[2 * 8 + 2],
          ]);
          const d = solveDenseVec(A, new Float64Array([-res.R[0], -res.R[1], -res.R[2]]), 3);
          const dm = Math.max(Math.abs(d[0] / Ust[0]), Math.abs(d[1] / Ust[1]));
          const om = dm < 0.2 ? 1.0 : 0.2 / dm;
          Ust[0] += om * d[0];
          Ust[1] += om * d[1];
          Ust[2] += om * d[2];
        }
        if (hitstag) {
          Uloc[0] = Ust[0]; Uloc[N] = Ust[1]; Uloc[2 * N] = Ust[2]; Uloc[3 * N] = ue[0];
          i0 = 1;
        }
        Uloc[i0] = Ust[0];
        Uloc[N + i0] = Ust[1];
        Uloc[2 * N + i0] = Ust[2];
        Uloc[3 * N + i0] = ue[i0];
      } else {
        const w = this.computeWakeInitRes(this.param);
        Uloc[0] = this.U[w.iw] - w.R[0];
        Uloc[N] = this.U[Nsys + w.iw] - w.R[1];
        Uloc[2 * N] = this.U[2 * Nsys + w.iw] - w.R[2];
        Uloc[3 * N] = ue[0];
        p.turb = true;
        this.turb[Is[0]] = 1;
      }

      let tran = false;
      let i = i0 + 1;
      while (i < N) {
        const U1: Vec4 = [Uloc[i - 1], Uloc[N + i - 1], Uloc[2 * N + i - 1], Uloc[3 * N + i - 1]];
        const Ui: Vec4 = [U1[0], U1[1], U1[2], ue[i]];
        let ctInit = 0;
        if (tran) {
          ctInit = getCttr(Ui, p).val;
          Ui[2] = ctInit;
        }
        this.turb[Is[i]] = tran || p.turb ? 1 : 0;

        let direct = true;
        let Hktgt = 0;
        const nNewton = 30;
        const iNswitch = 12;
        let it = 0;

        for (; it < nNewton; it++) {
          let R: [number, number, number];
          let RU: Float64Array;
          if (tran) {
            try {
              const res = residualTransition(p, xi[i - 1], xi[i], U1, Ui, aux[i - 1], aux[i], forcedXi);
              R = res.R;
              RU = res.RU;
              this.xtLast = res.xt ?? 0.5 * (xi[i - 1] + xi[i]);
            } catch {
              this.xtLast = 0.5 * (xi[i - 1] + xi[i]);
              Ui[0] = U1[0]; Ui[1] = U1[1]; Ui[2] = ctInit; Ui[3] = ue[i];
              break;
            }
          } else {
            const res = residualStation(p, xi[i - 1], xi[i], U1, Ui, aux[i - 1], aux[i]);
            R = res.R;
            RU = res.RU;
          }

          if (residualNorm3(R) < 1e-10) break;

          const dU = solveStationInitStep(p, direct, Hktgt, R, RU, Ui);
          let dm = Math.max(Math.abs(dU[0] / U1[0]), Math.abs(dU[1] / U1[1]));
          if (!direct) dm = Math.max(dm, Math.abs(dU[3] / U1[3]));
          if (p.turb) dm = Math.max(dm, Math.abs(dU[2] / U1[2]));
          else if (direct) dm = Math.max(dm, Math.abs(dU[2] / 10));

          const om = dm > 0.3 ? 0.3 / dm : 1.0;
          const Utrial: Vec4 = [Ui[0] + om * dU[0], Ui[1] + om * dU[1], Ui[2] + om * dU[2], Ui[3] + om * dU[3]];
          if (p.turb) Utrial[2] = Math.max(Math.min(Utrial[2], 0.3), 1e-7);

          const Hmax = p.turb ? Hmaxt : Hmaxl;
          const HkTrial = getHk(Utrial, p).val;
          if (direct && (HkTrial > Hmax || it > iNswitch)) {
            direct = false;
            const HkPrev = getHk(U1, p).val;
            const Hkr = (xi[i] - xi[i - 1]) / U1[0];
            if (p.wake) {
              let H2 = HkPrev;
              for (let k = 0; k < 6; k++) {
                H2 -= (H2 + 0.03 * Hkr * Math.pow(H2 - 1, 3) - HkPrev) / (1 + 0.09 * Hkr * Math.pow(H2 - 1, 2));
              }
              Hktgt = Math.max(H2, 1.01);
            } else if (p.turb) {
              Hktgt = HkPrev - 0.15 * Hkr;
            } else {
              Hktgt = HkPrev + 0.03 * Hkr;
            }
            if (!p.wake) Hktgt = Math.max(Hktgt, Hmax);
            if (it > iNswitch) {
              Ui[0] = U1[0]; Ui[1] = U1[1]; Ui[2] = U1[2]; Ui[3] = ue[i];
            }
          } else {
            Ui[0] = Utrial[0]; Ui[1] = Utrial[1]; Ui[2] = Utrial[2]; Ui[3] = Utrial[3];
          }
        }

        if (it >= nNewton) {
          const ratio = Math.sqrt(Math.max(1e-6, xi[i] / Math.max(xi[i - 1], 1e-12)));
          Ui[0] = U1[0] * ratio;
          Ui[1] = U1[1] * ratio;
          Ui[2] = U1[2];
          Ui[3] = ue[i];
        }

        Uloc[i] = Ui[0];
        Uloc[N + i] = Ui[1];
        Uloc[2 * N + i] = Ui[2];
        Uloc[3 * N + i] = Ui[3];

        // Trigger transition (free e^N OR forced trip x_tr)
        const triggerFree = !p.turb && !tran && Ui[2] > p.ncrit;
        const triggerForced = !p.turb && !tran && forcedXi !== null && xi[i] >= forcedXi;
        if (triggerFree || triggerForced) {
          tran = true;
          continue;
        }
        if (tran) {
          this.storeTransition(si as 0 | 1, i);
          p.turb = true;
          tran = false;
        }
        i++;
      }

      for (let k = 0; k < N; k++) {
        const j = Is[k];
        this.U[j] = Uloc[k];
        this.U[Nsys + j] = Uloc[N + k];
        this.U[2 * Nsys + j] = Uloc[2 * N + k];
        this.U[3 * Nsys + j] = Uloc[3 * N + k];
      }
    }
  }

  /**
   * Assemble global BL residuals & blocks and solve `(4*Nsys x 4*Nsys)` coupled Newton
   * step via **exact block-forward Schur complement** (reducing dense LU from 920×920 to 230×230).
   */
  private buildAndSolveGlobalStep(): {
    Rnorm: number;
    dU: Float64Array | null;
  } {
    const Nsys = this.Nsys;
    const N = this.foil.N;
    const Nw = this.wake.N;
    const isol = this.isol!;
    const xiAll = isol.xi;

    // Guard tiny/negative ue before assembling
    const ueRow = 3 * Nsys;
    let uemax = 0;
    for (let i = 0; i < Nsys; i++) {
      const v = Math.abs(this.U[ueRow + i]);
      if (v > uemax) uemax = v;
    }
    const ueFloor = 1e-10 * uemax;
    for (let i = 0; i < Nsys; i++) {
      if (this.U[ueRow + i] < ueFloor) this.U[ueRow + i] = ueFloor;
    }

    // Store residual R_BL (3*Nsys) and per-node sparse Jacobian blocks
    const RBL = new Float64Array(3 * Nsys);
    const RxCol = new Float64Array(3 * Nsys); // R_x @ x_st (for stagnation sensitivity)

    // For each node g:
    //   A_self[g]  (3x3), A_prev[g] (3x3), A_extra (special for stag/wake)
    //   B_self[g]  (3),   B_prev[g] (3),   B_extra (special for stag/wake)
    //   And 2 global columns from R_st * st_ue[0/1] at columns Ist[0], Ist[1]!
    const As = new Float64Array(Nsys * 9);
    const Ap = new Float64Array(Nsys * 9);
    const Bs = new Float64Array(Nsys * 3);
    const Bp = new Float64Array(Nsys * 3);

    // Track per-surface special coupled first-point blocks
    interface SurfFirstInfo {
      i0: number;
      g0: number;
      g1: number;
      A01: Float64Array; // 3x3 (row g0 w.r.t. z[g1])
      B01: [number, number, number]; // row g0 w.r.t. u[g1]
      // Only if i0 === 1 (hit stagnation):
      gStag?: number;
      Ast1?: Float64Array;
      Ast2?: Float64Array;
      Bst1?: [number, number, number];
      Bst2?: [number, number, number];
    }
    const surfFirst: [SurfFirstInfo, SurfFirstInfo] = [
      { i0: 0, g0: 0, g1: 0, A01: new Float64Array(9), B01: [0, 0, 0] },
      { i0: 0, g0: 0, g1: 0, A01: new Float64Array(9), B01: [0, 0, 0] },
    ];
    let wakeTE = {
      il: 0,
      iu: 0,
      iw: 0,
      Ail: new Float64Array(9),
      Aiu: new Float64Array(9),
      Bil: [0, 0, 0] as [number, number, number],
      Biu: [0, 0, 0] as [number, number, number],
    };

    const getU4 = (g: number): Vec4 => [
      this.U[g],
      this.U[Nsys + g],
      this.U[2 * Nsys + g],
      this.U[3 * Nsys + g],
    ];
    const xSt = (g: number) => (g < N ? -isol.sgnue[g] : -1.0);

    for (let si = 0; si < 3; si++) {
      const Is = this.Is[si];
      const len = Is.length;
      const p = this.buildParamForSurface(si);
      const forcedXi = si < 2 ? this.getForcedXi(si as 0 | 1) : null;
      const i0 = si < 2 && xiAll[Is[0]] < 1e-8 * xiAll[Is[len - 1]] ? 1 : 0;

      if (si < 2) {
        const g0 = Is[i0];
        const g1 = Is[i0 + 1];
        const st = stagnationState(getU4(g0), getU4(g1), xiAll[g0], xiAll[g1]);
        p.turb = false;
        p.simi = true;
        const r1 = residualStation(p, st.xst, st.xst, st.Ust, st.Ust, 0, 0);
        p.simi = false;

        // R1_Ust = RU[:,0:4] + RU[:,4:8] (3x4)
        const R1Ust = new Float64Array(12);
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 4; c++) {
            R1Ust[r * 4 + c] = r1.RU[r * 8 + c] + r1.RU[r * 8 + 4 + c];
          }
        }
        // R1_U = R1Ust * UstU (3x8), R1_x = R1Ust * UstX (3x2)
        const R1U = new Float64Array(24);
        const R1X = new Float64Array(6);
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 8; c++) {
            let acc = 0;
            for (let k = 0; k < 4; k++) acc += R1Ust[r * 4 + k] * st.UstU[k * 8 + c];
            R1U[r * 8 + c] = acc;
          }
          for (let c = 0; c < 2; c++) {
            let acc = 0;
            for (let k = 0; k < 4; k++) acc += R1Ust[r * 4 + k] * st.UstX[k * 2 + c];
            R1X[r * 2 + c] = acc;
          }
        }

        const sf = surfFirst[si];
        sf.i0 = i0;
        sf.g0 = g0;
        sf.g1 = g1;

        RBL[3 * g0 + 0] = r1.R[0];
        RBL[3 * g0 + 1] = r1.R[1];
        RBL[3 * g0 + 2] = r1.R[2];
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            As[g0 * 9 + r * 3 + c] = R1U[r * 8 + c];
            sf.A01[r * 3 + c] = R1U[r * 8 + 4 + c];
          }
          Bs[g0 * 3 + r] = R1U[r * 8 + 3];
          sf.B01[r] = R1U[r * 8 + 7];
          RxCol[3 * g0 + r] += R1X[r * 2 + 0] * xSt(g0) + R1X[r * 2 + 1] * xSt(g1);
        }

        if (i0 === 1) {
          const gst = Is[0];
          const Ust0 = getU4(gst);
          sf.gStag = gst;
          sf.Ast1 = new Float64Array(9);
          sf.Ast2 = new Float64Array(9);
          sf.Bst1 = [0, 0, 0];
          sf.Bst2 = [0, 0, 0];
          for (let r = 0; r < 3; r++) {
            RBL[3 * gst + r] = Ust0[r] - st.Ust[r];
            As[gst * 9 + r * 3 + r] = 1.0;
            for (let c = 0; c < 3; c++) {
              sf.Ast1[r * 3 + c] = -st.UstU[r * 8 + c];
              sf.Ast2[r * 3 + c] = -st.UstU[r * 8 + 4 + c];
            }
            sf.Bst1[r] = -st.UstU[r * 8 + 3];
            sf.Bst2[r] = -st.UstU[r * 8 + 7];
            RxCol[3 * gst + r] += -st.UstX[r * 2 + 0] * xSt(g0) - st.UstX[r * 2 + 1] * xSt(g1);
          }
        }
      } else {
        const w = this.computeWakeInitRes(p);
        p.turb = true;
        p.wake = true;
        wakeTE = {
          il: w.il,
          iu: w.iu,
          iw: w.iw,
          Ail: new Float64Array(9),
          Aiu: new Float64Array(9),
          Bil: [w.RUl[3], w.RUl[7], w.RUl[11]],
          Biu: [w.RUu[3], w.RUu[7], w.RUu[11]],
        };
        for (let r = 0; r < 3; r++) {
          RBL[3 * w.iw + r] = w.R[r];
          As[w.iw * 9 + r * 3 + r] = 1.0;
          for (let c = 0; c < 3; c++) {
            wakeTE.Ail[r * 3 + c] = w.RUl[r * 4 + c];
            wakeTE.Aiu[r * 3 + c] = w.RUu[r * 4 + c];
          }
        }
      }

      // March remaining stations on surface si
      for (let i = i0 + 1; i < len; i++) {
        const gp = Is[i - 1];
        const gc = Is[i];
        const auxP = si === 2 ? this.wgap[i - 1] : 0;
        const auxC = si === 2 ? this.wgap[i] : 0;
        const tran = this.turb[gp] !== this.turb[gc];
        const res = tran
          ? residualTransition(p, xiAll[gp], xiAll[gc], getU4(gp), getU4(gc), auxP, auxC, forcedXi)
          : residualStation(p, xiAll[gp], xiAll[gc], getU4(gp), getU4(gc), auxP, auxC);
        if (tran) {
          this.xtLast = res.xt ?? 0.5 * (xiAll[gp] + xiAll[gc]);
          this.storeTransition(si as 0 | 1, i);
          p.turb = true;
        }
        for (let r = 0; r < 3; r++) {
          RBL[3 * gc + r] += res.R[r];
          for (let c = 0; c < 3; c++) {
            Ap[gc * 9 + r * 3 + c] = res.RU[r * 8 + c];
            As[gc * 9 + r * 3 + c] = res.RU[r * 8 + 4 + c];
          }
          Bp[gc * 3 + r] = res.RU[r * 8 + 3];
          Bs[gc * 3 + r] = res.RU[r * 8 + 7];
          RxCol[3 * gc + r] += res.Rx[r * 2 + 0] * xSt(gp) + res.Rx[r * 2 + 1] * xSt(gc);
        }
      }
    }

    // Update forces & check convergence before solving linear step
    this.calcForce();
    const Rnorm = norm2(RBL);
    if (Rnorm < this.param.rtol) {
      return { Rnorm, dU: null };
    }

    // -------------------------------------------------------------------------
    // Exact block-elimination: z = z0 + Z * du
    // z0: (3*Nsys), Z: (3*Nsys x Nsys) row-major [node*3 + eq][ueCol]
    // -------------------------------------------------------------------------
    const z0 = new Float64Array(3 * Nsys);
    const Z = new Float64Array(3 * Nsys * Nsys);
    const colSt0 = isol.Istag[0];
    const colSt1 = isol.Istag[1];
    const stUe0 = isol.sstag_ue[0];
    const stUe1 = isol.sstag_ue[1];

    const addRhsNode = (g: number, r0: number, r1: number, r2: number, bVec: Float64Array, col: number) => {
      bVec[0] = -r0;
      bVec[1] = -r1;
      bVec[2] = -r2;
      void g; void col;
    };
    void addRhsNode;

    // Solve surface 0 & 1 (coupled 6x6 first block [g0, g1], then forward 3x3 march)
    const invTmp = new Float64Array(9);
    const blk6 = new Float64Array(36);

    for (let si = 0; si < 2; si++) {
      const Is = this.Is[si];
      const sf = surfFirst[si];
      const { i0, g0, g1, A01, B01 } = sf;

      // Build 6x6 block for [z[g0]; z[g1]]
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          blk6[r * 6 + c] = As[g0 * 9 + r * 3 + c];
          blk6[r * 6 + 3 + c] = A01[r * 3 + c];
          blk6[(3 + r) * 6 + c] = Ap[g1 * 9 + r * 3 + c];
          blk6[(3 + r) * 6 + 3 + c] = As[g1 * 9 + r * 3 + c];
        }
      }
      const fac6 = luFactor(blk6, 6);

      // Solve for z0 and Z rows of [g0, g1]
      const rhs6 = new Float64Array(6 * (1 + Nsys));
      const stride = 1 + Nsys;
      for (let r = 0; r < 3; r++) {
        rhs6[r * stride] = -RBL[3 * g0 + r];
        rhs6[(3 + r) * stride] = -RBL[3 * g1 + r];
        // Self & neighbor ue columns
        rhs6[r * stride + 1 + g0] -= Bs[g0 * 3 + r];
        rhs6[r * stride + 1 + g1] -= B01[r];
        rhs6[(3 + r) * stride + 1 + g0] -= Bp[g1 * 3 + r];
        rhs6[(3 + r) * stride + 1 + g1] -= Bs[g1 * 3 + r];
        // Global stagnation sensitivity columns
        rhs6[r * stride + 1 + colSt0] -= RxCol[3 * g0 + r] * stUe0;
        rhs6[r * stride + 1 + colSt1] -= RxCol[3 * g0 + r] * stUe1;
        rhs6[(3 + r) * stride + 1 + colSt0] -= RxCol[3 * g1 + r] * stUe0;
        rhs6[(3 + r) * stride + 1 + colSt1] -= RxCol[3 * g1 + r] * stUe1;
      }

      const sol6 = luSolveMulti(fac6, rhs6, stride);
      for (let r = 0; r < 3; r++) {
        z0[3 * g0 + r] = sol6[r * stride];
        z0[3 * g1 + r] = sol6[(3 + r) * stride];
        const dst0 = (3 * g0 + r) * Nsys;
        const dst1 = (3 * g1 + r) * Nsys;
        const src0 = r * stride + 1;
        const src1 = (3 + r) * stride + 1;
        for (let k = 0; k < Nsys; k++) {
          Z[dst0 + k] = sol6[src0 + k];
          Z[dst1 + k] = sol6[src1 + k];
        }
      }

      // If hit stagnation (i0 === 1), back-substitute z[gStag]
      if (i0 === 1 && sf.gStag !== undefined && sf.Ast1 && sf.Ast2 && sf.Bst1 && sf.Bst2) {
        const gst = sf.gStag;
        for (let r = 0; r < 3; r++) {
          let v0 = -RBL[3 * gst + r];
          for (let c = 0; c < 3; c++) {
            v0 -= sf.Ast1[r * 3 + c] * z0[3 * g0 + c] + sf.Ast2[r * 3 + c] * z0[3 * g1 + c];
          }
          z0[3 * gst + r] = v0;

          const dst = (3 * gst + r) * Nsys;
          const a1r0 = sf.Ast1[r * 3 + 0], a1r1 = sf.Ast1[r * 3 + 1], a1r2 = sf.Ast1[r * 3 + 2];
          const a2r0 = sf.Ast2[r * 3 + 0], a2r1 = sf.Ast2[r * 3 + 1], a2r2 = sf.Ast2[r * 3 + 2];
          const z00 = (3 * g0 + 0) * Nsys, z01 = (3 * g0 + 1) * Nsys, z02 = (3 * g0 + 2) * Nsys;
          const z10 = (3 * g1 + 0) * Nsys, z11 = (3 * g1 + 1) * Nsys, z12 = (3 * g1 + 2) * Nsys;
          for (let k = 0; k < Nsys; k++) {
            Z[dst + k] =
              -(
                a1r0 * Z[z00 + k] + a1r1 * Z[z01 + k] + a1r2 * Z[z02 + k] +
                a2r0 * Z[z10 + k] + a2r1 * Z[z11 + k] + a2r2 * Z[z12 + k]
              );
          }
          Z[dst + g0] -= sf.Bst1[r];
          Z[dst + g1] -= sf.Bst2[r];
          Z[dst + colSt0] -= RxCol[3 * gst + r] * stUe0;
          Z[dst + colSt1] -= RxCol[3 * gst + r] * stUe1;
        }
      }

      // Forward march remaining nodes i = i0+2 .. len-1
      for (let i = i0 + 2; i < Is.length; i++) {
        const gp = Is[i - 1];
        const gc = Is[i];
        invert3x3(As.subarray(gc * 9, gc * 9 + 9), invTmp);

        // Compute rhs0 = -R - Ap * z0[gp]
        const q0 = -(RBL[3 * gc + 0] + Ap[gc * 9 + 0] * z0[3 * gp] + Ap[gc * 9 + 1] * z0[3 * gp + 1] + Ap[gc * 9 + 2] * z0[3 * gp + 2]);
        const q1 = -(RBL[3 * gc + 1] + Ap[gc * 9 + 3] * z0[3 * gp] + Ap[gc * 9 + 4] * z0[3 * gp + 1] + Ap[gc * 9 + 5] * z0[3 * gp + 2]);
        const q2 = -(RBL[3 * gc + 2] + Ap[gc * 9 + 6] * z0[3 * gp] + Ap[gc * 9 + 7] * z0[3 * gp + 1] + Ap[gc * 9 + 8] * z0[3 * gp + 2]);
        z0[3 * gc + 0] = invTmp[0] * q0 + invTmp[1] * q1 + invTmp[2] * q2;
        z0[3 * gc + 1] = invTmp[3] * q0 + invTmp[4] * q1 + invTmp[5] * q2;
        z0[3 * gc + 2] = invTmp[6] * q0 + invTmp[7] * q1 + invTmp[8] * q2;

        // T = -invTmp * Ap (3x3)
        const T00 = -(invTmp[0] * Ap[gc * 9 + 0] + invTmp[1] * Ap[gc * 9 + 3] + invTmp[2] * Ap[gc * 9 + 6]);
        const T01 = -(invTmp[0] * Ap[gc * 9 + 1] + invTmp[1] * Ap[gc * 9 + 4] + invTmp[2] * Ap[gc * 9 + 7]);
        const T02 = -(invTmp[0] * Ap[gc * 9 + 2] + invTmp[1] * Ap[gc * 9 + 5] + invTmp[2] * Ap[gc * 9 + 8]);
        const T10 = -(invTmp[3] * Ap[gc * 9 + 0] + invTmp[4] * Ap[gc * 9 + 3] + invTmp[5] * Ap[gc * 9 + 6]);
        const T11 = -(invTmp[3] * Ap[gc * 9 + 1] + invTmp[4] * Ap[gc * 9 + 4] + invTmp[5] * Ap[gc * 9 + 7]);
        const T12 = -(invTmp[3] * Ap[gc * 9 + 2] + invTmp[4] * Ap[gc * 9 + 5] + invTmp[5] * Ap[gc * 9 + 8]);
        const T20 = -(invTmp[6] * Ap[gc * 9 + 0] + invTmp[7] * Ap[gc * 9 + 3] + invTmp[8] * Ap[gc * 9 + 6]);
        const T21 = -(invTmp[6] * Ap[gc * 9 + 1] + invTmp[7] * Ap[gc * 9 + 4] + invTmp[8] * Ap[gc * 9 + 7]);
        const T22 = -(invTmp[6] * Ap[gc * 9 + 2] + invTmp[7] * Ap[gc * 9 + 5] + invTmp[8] * Ap[gc * 9 + 8]);

        const zp0 = (3 * gp + 0) * Nsys;
        const zp1 = (3 * gp + 1) * Nsys;
        const zp2 = (3 * gp + 2) * Nsys;
        const zc0 = (3 * gc + 0) * Nsys;
        const zc1 = (3 * gc + 1) * Nsys;
        const zc2 = (3 * gc + 2) * Nsys;

        for (let k = 0; k < Nsys; k++) {
          const v0 = Z[zp0 + k];
          const v1 = Z[zp1 + k];
          const v2 = Z[zp2 + k];
          Z[zc0 + k] = T00 * v0 + T01 * v1 + T02 * v2;
          Z[zc1 + k] = T10 * v0 + T11 * v1 + T12 * v2;
          Z[zc2 + k] = T20 * v0 + T21 * v1 + T22 * v2;
        }

        // Subtract invTmp * B sparse columns: gp, gc, colSt0, colSt1
        const addCol = (col: number, b0: number, b1: number, b2: number) => {
          Z[zc0 + col] -= invTmp[0] * b0 + invTmp[1] * b1 + invTmp[2] * b2;
          Z[zc1 + col] -= invTmp[3] * b0 + invTmp[4] * b1 + invTmp[5] * b2;
          Z[zc2 + col] -= invTmp[6] * b0 + invTmp[7] * b1 + invTmp[8] * b2;
        };
        addCol(gp, Bp[gc * 3], Bp[gc * 3 + 1], Bp[gc * 3 + 2]);
        addCol(gc, Bs[gc * 3], Bs[gc * 3 + 1], Bs[gc * 3 + 2]);
        addCol(colSt0, RxCol[3 * gc] * stUe0, RxCol[3 * gc + 1] * stUe0, RxCol[3 * gc + 2] * stUe0);
        addCol(colSt1, RxCol[3 * gc] * stUe1, RxCol[3 * gc + 1] * stUe1, RxCol[3 * gc + 2] * stUe1);
      }
    }

    // Solve wake starting node iw = Is[2][0] (As = I_3!)
    {
      const { il, iu, iw, Ail, Aiu, Bil, Biu } = wakeTE;
      for (let r = 0; r < 3; r++) {
        let v0 = -RBL[3 * iw + r];
        for (let c = 0; c < 3; c++) {
          v0 -= Ail[r * 3 + c] * z0[3 * il + c] + Aiu[r * 3 + c] * z0[3 * iu + c];
        }
        z0[3 * iw + r] = v0;

        const dst = (3 * iw + r) * Nsys;
        const l0 = Ail[r * 3 + 0], l1 = Ail[r * 3 + 1], l2 = Ail[r * 3 + 2];
        const u0 = Aiu[r * 3 + 0], u1 = Aiu[r * 3 + 1], u2 = Aiu[r * 3 + 2];
        const zl0 = (3 * il + 0) * Nsys, zl1 = (3 * il + 1) * Nsys, zl2 = (3 * il + 2) * Nsys;
        const zu0 = (3 * iu + 0) * Nsys, zu1 = (3 * iu + 1) * Nsys, zu2 = (3 * iu + 2) * Nsys;
        for (let k = 0; k < Nsys; k++) {
          Z[dst + k] =
            -(
              l0 * Z[zl0 + k] + l1 * Z[zl1 + k] + l2 * Z[zl2 + k] +
              u0 * Z[zu0 + k] + u1 * Z[zu1 + k] + u2 * Z[zu2 + k]
            );
        }
        Z[dst + il] -= Bil[r];
        Z[dst + iu] -= Biu[r];
        Z[dst + colSt0] -= RxCol[3 * iw + r] * stUe0;
        Z[dst + colSt1] -= RxCol[3 * iw + r] * stUe1;
      }

      // Forward march remaining wake nodes i = 1 .. Nw-1
      const wIs = this.Is[2];
      for (let i = 1; i < Nw; i++) {
        const gp = wIs[i - 1];
        const gc = wIs[i];
        invert3x3(As.subarray(gc * 9, gc * 9 + 9), invTmp);

        const q0 = -(RBL[3 * gc + 0] + Ap[gc * 9 + 0] * z0[3 * gp] + Ap[gc * 9 + 1] * z0[3 * gp + 1] + Ap[gc * 9 + 2] * z0[3 * gp + 2]);
        const q1 = -(RBL[3 * gc + 1] + Ap[gc * 9 + 3] * z0[3 * gp] + Ap[gc * 9 + 4] * z0[3 * gp + 1] + Ap[gc * 9 + 5] * z0[3 * gp + 2]);
        const q2 = -(RBL[3 * gc + 2] + Ap[gc * 9 + 6] * z0[3 * gp] + Ap[gc * 9 + 7] * z0[3 * gp + 1] + Ap[gc * 9 + 8] * z0[3 * gp + 2]);
        z0[3 * gc + 0] = invTmp[0] * q0 + invTmp[1] * q1 + invTmp[2] * q2;
        z0[3 * gc + 1] = invTmp[3] * q0 + invTmp[4] * q1 + invTmp[5] * q2;
        z0[3 * gc + 2] = invTmp[6] * q0 + invTmp[7] * q1 + invTmp[8] * q2;

        const T00 = -(invTmp[0] * Ap[gc * 9 + 0] + invTmp[1] * Ap[gc * 9 + 3] + invTmp[2] * Ap[gc * 9 + 6]);
        const T01 = -(invTmp[0] * Ap[gc * 9 + 1] + invTmp[1] * Ap[gc * 9 + 4] + invTmp[2] * Ap[gc * 9 + 7]);
        const T02 = -(invTmp[0] * Ap[gc * 9 + 2] + invTmp[1] * Ap[gc * 9 + 5] + invTmp[2] * Ap[gc * 9 + 8]);
        const T10 = -(invTmp[3] * Ap[gc * 9 + 0] + invTmp[4] * Ap[gc * 9 + 3] + invTmp[5] * Ap[gc * 9 + 6]);
        const T11 = -(invTmp[3] * Ap[gc * 9 + 1] + invTmp[4] * Ap[gc * 9 + 4] + invTmp[5] * Ap[gc * 9 + 7]);
        const T12 = -(invTmp[3] * Ap[gc * 9 + 2] + invTmp[4] * Ap[gc * 9 + 5] + invTmp[5] * Ap[gc * 9 + 8]);
        const T20 = -(invTmp[6] * Ap[gc * 9 + 0] + invTmp[7] * Ap[gc * 9 + 3] + invTmp[8] * Ap[gc * 9 + 6]);
        const T21 = -(invTmp[6] * Ap[gc * 9 + 1] + invTmp[7] * Ap[gc * 9 + 4] + invTmp[8] * Ap[gc * 9 + 7]);
        const T22 = -(invTmp[6] * Ap[gc * 9 + 2] + invTmp[7] * Ap[gc * 9 + 5] + invTmp[8] * Ap[gc * 9 + 8]);

        const zp0 = (3 * gp + 0) * Nsys;
        const zp1 = (3 * gp + 1) * Nsys;
        const zp2 = (3 * gp + 2) * Nsys;
        const zc0 = (3 * gc + 0) * Nsys;
        const zc1 = (3 * gc + 1) * Nsys;
        const zc2 = (3 * gc + 2) * Nsys;

        for (let k = 0; k < Nsys; k++) {
          const v0 = Z[zp0 + k];
          const v1 = Z[zp1 + k];
          const v2 = Z[zp2 + k];
          Z[zc0 + k] = T00 * v0 + T01 * v1 + T02 * v2;
          Z[zc1 + k] = T10 * v0 + T11 * v1 + T12 * v2;
          Z[zc2 + k] = T20 * v0 + T21 * v1 + T22 * v2;
        }
        const addCol = (col: number, b0: number, b1: number, b2: number) => {
          Z[zc0 + col] -= invTmp[0] * b0 + invTmp[1] * b1 + invTmp[2] * b2;
          Z[zc1 + col] -= invTmp[3] * b0 + invTmp[4] * b1 + invTmp[5] * b2;
          Z[zc2 + col] -= invTmp[6] * b0 + invTmp[7] * b1 + invTmp[8] * b2;
        };
        addCol(gp, Bp[gc * 3], Bp[gc * 3 + 1], Bp[gc * 3 + 2]);
        addCol(gc, Bs[gc * 3], Bs[gc * 3 + 1], Bs[gc * 3 + 2]);
        addCol(colSt0, RxCol[3 * gc] * stUe0, RxCol[3 * gc + 1] * stUe0, RxCol[3 * gc + 2] * stUe0);
        addCol(colSt1, RxCol[3 * gc] * stUe1, RxCol[3 * gc + 1] * stUe1, RxCol[3 * gc + 2] * stUe1);
      }
    }

    // -------------------------------------------------------------------------
    // Form Schur complement S = I - ue_m @ dm_du  (Nsys x Nsys)
    // and RHS rhsU = -(R_ue - ue_m @ m0)
    // -------------------------------------------------------------------------
    const ueinv = getUeInv(isol, this.wake, this.alpha, true);
    const m = new Float64Array(Nsys);
    const m0 = new Float64Array(Nsys);
    const dmDu = new Float64Array(Nsys * Nsys);

    for (let j = 0; j < Nsys; j++) {
      const ueJ = this.U[ueRow + j];
      const dsJ = this.U[Nsys + j];
      m[j] = ueJ * dsJ;
      m0[j] = ueJ * z0[3 * j + 1];
      const dsRowSrc = (3 * j + 1) * Nsys;
      const dst = j * Nsys;
      for (let k = 0; k < Nsys; k++) {
        dmDu[dst + k] = ueJ * Z[dsRowSrc + k];
      }
      dmDu[dst + j] += dsJ;
    }

    const ueM = this.ueM;
    const S = new Float64Array(Nsys * Nsys);
    const rhsU = new Float64Array(Nsys);

    for (let i = 0; i < Nsys; i++) {
      const mRow = i * Nsys;
      let ueMm = 0;
      let ueMm0 = 0;
      for (let j = 0; j < Nsys; j++) {
        const w = ueM[mRow + j];
        ueMm += w * m[j];
        ueMm0 += w * m0[j];
      }
      const rUe = this.U[ueRow + i] - (ueinv[i] + ueMm);
      rhsU[i] = -(rUe - ueMm0);

      // S[i, k] = delta_ik - sum_j ueM[i, j] * dmDu[j, k]
      for (let j = 0; j < Nsys; j++) {
        const w = ueM[mRow + j];
        if (w === 0) continue;
        const dj = j * Nsys;
        for (let k = 0; k < Nsys; k++) {
          S[mRow + k] -= w * dmDu[dj + k];
        }
      }
      S[mRow + i] += 1.0;
    }

    const du = solveDenseVec(S, rhsU, Nsys);

    // Recover dU (4 x Nsys)
    const dU = new Float64Array(4 * Nsys);
    for (let g = 0; g < Nsys; g++) {
      for (let r = 0; r < 3; r++) {
        const zr = (3 * g + r) * Nsys;
        let v = z0[3 * g + r];
        for (let k = 0; k < Nsys; k++) v += Z[zr + k] * du[k];
        dU[r * Nsys + g] = v;
      }
      dU[ueRow + g] = du[g];
    }

    return { Rnorm, dU };
  }

  private updateState(dU: Float64Array): void {
    const Nsys = this.Nsys;
    let ctmax = 0;
    for (let i = 0; i < Nsys; i++) {
      if (this.turb[i] && this.U[2 * Nsys + i] > ctmax) ctmax = this.U[2 * Nsys + i];
    }

    let omega = 1.0;

    // Limit th, ds decrease
    for (let k = 0; k < 2; k++) {
      let fmin = 0;
      const off = k * Nsys;
      for (let i = 0; i < Nsys; i++) {
        const ratio = dU[off + i] / this.U[off + i];
        if (ratio < fmin) fmin = ratio;
      }
      if (fmin < -0.5) omega = Math.min(omega, Math.abs(0.5 / fmin));
    }

    // Limit negative amp / ctau
    const saOff = 2 * Nsys;
    let duAmpMax = 0;
    let duCtMax = 0;
    for (let i = 0; i < Nsys; i++) {
      const u = this.U[saOff + i];
      const du = dU[saOff + i];
      const isT = this.turb[i] === 1;
      if (isT) {
        if (Math.abs(du) > duCtMax) duCtMax = Math.abs(du);
      } else {
        if (Math.abs(du) > duAmpMax) duAmpMax = Math.abs(du);
      }
      if (!isT && u < 0.2) continue;
      if (isT && u < 0.1 * ctmax) continue;
      if (u === 0 || du === 0) continue;
      if (u + du < 0) {
        omega = Math.min(omega, 0.8 * Math.abs(u / du));
      }
    }
    if (duAmpMax > 0) omega = Math.min(omega, 2.0 / duAmpMax);
    if (duCtMax > 0) omega = Math.min(omega, 0.05 / duCtMax);

    // Limit ue changes
    const ueOff = 3 * Nsys;
    let fmax = 0;
    for (let i = 0; i < Nsys; i++) {
      const r = Math.abs(dU[ueOff + i]) / this.Vinf;
      if (r > fmax) fmax = r;
    }
    if (fmax > 0) omega = Math.min(omega, 0.2 / fmax);

    for (let i = 0; i < 4 * Nsys; i++) {
      this.U[i] += omega * dU[i];
      if (!Number.isFinite(this.U[i])) {
        throw new Error('Solution diverged to non-finite state during Newton update.');
      }
    }

    // Enforce Hk floor
    for (let si = 0; si < 3; si++) {
      const Hkmin = si === 2 ? 1.00005 : 1.02;
      const p = this.buildParamForSurface(si);
      for (const j of this.Is[si]) {
        this.stationParam(p, j);
        const Uj: Vec4 = [this.U[j], this.U[Nsys + j], this.U[saOff + j], this.U[ueOff + j]];
        const Hk = getHk(Uj, p).val;
        if (Hk < Hkmin) {
          this.U[Nsys + j] += 2 * (Hkmin - Hk) * this.U[Nsys + j];
        }
      }
    }

    // Enforce positive ctau
    for (let i = 0; i < Nsys; i++) {
      if (this.turb[i] && this.U[saOff + i] < 0) {
        this.U[saOff + i] = Math.max(1e-7, 0.1 * ctmax);
      }
    }
  }

  private updateTransition(): void {
    const Nsys = this.Nsys;
    const saOff = 2 * Nsys;
    const xi = this.isol!.xi;

    for (let si = 0; si < 2; si++) {
      const Is = this.Is[si];
      const len = Is.length;
      const p = this.buildParamForSurface(si);
      const forcedXi = this.getForcedXi(si as 0 | 1);

      let ilam0 = len - 1;
      for (let i = 0; i < len; i++) {
        if (this.turb[Is[i]]) {
          ilam0 = i - 1;
          break;
        }
      }

      const saSave = new Float64Array(len);
      for (let i = 0; i < len; i++) saSave[i] = this.U[saOff + Is[i]];

      const ilam = marchAmplification(this.U, Nsys, Is, xi, this.turb, p, forcedXi);
      if (ilam === ilam0) {
        for (let i = 0; i < len; i++) this.U[saOff + Is[i]] = saSave[i];
        continue;
      }

      if (ilam < ilam0) {
        p.turb = true;
        const j0 = Is[ilam + 1];
        const U0: Vec4 = [this.U[j0], this.U[Nsys + j0], this.U[saOff + j0], this.U[3 * Nsys + j0]];
        const sa0 = getCttr(U0, p).val;
        const sa1 = ilam0 < len - 1 ? this.U[saOff + Is[ilam0 + 1]] : sa0;
        const dx = xi[Is[Math.min(ilam0 + 1, len - 1)]] - xi[j0];
        for (let i = ilam + 1; i <= ilam0; i++) {
          const f = ilam + 1 === ilam0 ? 1 : dx === 0 || i === ilam + 1 ? 0 : (xi[Is[i]] - xi[j0]) / dx;
          const v = sa0 + f * (sa1 - sa0);
          if (!(v > 0)) {
            throw new Error('Negative shear-stress coefficient during transition update.');
          }
          this.U[saOff + Is[i]] = v;
          this.turb[Is[i]] = 1;
        }
      } else {
        for (let i = Math.max(0, ilam0); i <= ilam; i++) {
          this.turb[Is[i]] = 0;
        }
      }
    }
  }

  private calcForce(): void {
    const N = this.foil.N;
    const Nsys = this.Nsys;
    const chord = this.chord;
    const [xr, yr] = this.xref;
    const ca = cosd(this.alpha);
    const sa = sind(this.alpha);
    const qinf = 0.5 * this.rho * this.Vinf * this.Vinf;

    const ue = this.viscous
      ? this.U.subarray(3 * Nsys, 3 * Nsys + N)
      : getUeInv(this.isol!, this.wake, this.alpha, false);
    const ueinv = getUeInv(this.isol!, this.wake, this.alpha, false);

    const cp = new Float64Array(N);
    const cpi = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      cp[i] = getCp(ue[i], this.param).val;
      cpi[i] = getCp(ueinv[i], this.param).val;
    }
    this.cp = cp;
    this.cpi = cpi;

    let cl = 0;
    let cm = 0;
    let cdpi = 0;
    const fx = this.foil.x;
    const fy = this.foil.y;

    for (let i0 = 1; i0 <= N; i0++) {
      const i = i0 === N ? 0 : i0;
      const ip = i0 === N ? N - 1 : i0 - 1;
      const dxv = fx[i] - fx[ip];
      const dyv = fy[i] - fy[ip];
      const dx1 = fx[ip] - xr;
      const dy1 = fy[ip] - yr;
      const dx2 = fx[i] - xr;
      const dy2 = fy[i] - yr;
      const dx1nds = dxv * dx1 + dyv * dy1;
      const dx2nds = dxv * dx2 + dyv * dy2;
      const dx = -dxv * ca - dyv * sa;
      const dz = dyv * ca - dxv * sa;
      const cp1 = cp[ip];
      const cp2 = cp[i];
      const cpbar = 0.5 * (cp1 + cp2);
      cl += dx * cpbar;
      cm += (cp1 * dx1nds) / 3 + (cp1 * dx2nds) / 6 + (cp2 * dx1nds) / 6 + (cp2 * dx2nds) / 3;
      cdpi += dz * cpbar;
    }

    this.cl = cl / chord;
    this.cm = cm / (chord * chord);
    this.cdpi = cdpi / chord;

    let cd = 0;
    let cdf = 0;
    if (this.viscous && this.wake.N > 0) {
      const iw = this.Is[2][this.Is[2].length - 1];
      const Uw: Vec4 = [this.U[iw], this.U[Nsys + iw], this.U[2 * Nsys + iw], this.U[3 * Nsys + iw]];
      const H = getH(Uw).val;
      const uk = getUk(Uw[3], this.param).val;
      cd = 2.0 * Uw[0] * Math.pow(uk / this.Vinf, 0.5 * (5 + H));

      let Df = 0;
      for (let si = 0; si < 2; si++) {
        const Is = this.Is[si];
        const p = this.buildParamForSurface(si);
        let cf1 = 0;
        let ue1 = 0;
        let rho1 = this.rho;
        let x1 = this.isol!.xstag;
        let y1 = this.isol!.ystag;
        for (const j of Is) {
          this.stationParam(p, j);
          const Uj: Vec4 = [this.U[j], this.U[Nsys + j], this.U[2 * Nsys + j], this.U[3 * Nsys + j]];
          const cf2 = getCf(Uj, p).val;
          const ue2 = getUk(Uj[3], p).val;
          const rho2 = getRho(Uj, p).val;
          const x2 = fx[j];
          const y2 = fy[j];
          const dx = (x2 - x1) * ca + (y2 - y1) * sa;
          Df += 0.25 * (rho1 * cf1 * ue1 * ue1 + rho2 * cf2 * ue2 * ue2) * dx;
          cf1 = cf2;
          ue1 = ue2;
          rho1 = rho2;
          x1 = x2;
          y1 = y2;
        }
      }
      cdf = Df / (qinf * chord);
    }

    this.cd = cd;
    this.cdf = cdf;
    this.cdp = cd - cdf;
  }

  /**
   * Solve current operating condition and return a web-contract-compatible result.
   */
  solve(opts: {
    alpha_deg: number;
    Re?: number | null;
    Ma?: number;
    ncrit?: number;
    viscous?: boolean;
    max_iter?: number;
    initbl?: boolean;
    forced_transition?: ForcedTransitionSpec;
  }): AirfoilSolveResult {
    this.alpha = opts.alpha_deg;
    this.Ma = Math.max(0, Math.min(0.85, opts.Ma ?? 0));
    this.param.ncrit = Math.max(1, Math.min(20, opts.ncrit ?? 9.0));
    this.param.niglob = opts.max_iter ?? 80;
    this.forcedTrip = opts.forced_transition ?? {};
    const wantViscous = opts.viscous ?? (opts.Re !== null && opts.Re !== undefined);
    this.initbl = opts.initbl ?? true;
    this.iterations = 0;
    this.conv = false;

    if (!wantViscous) {
      this.solveInviscidInternal();
      return this.extractResult(true, undefined);
    }

    const Re = opts.Re;
    if (Re === null || Re === undefined || !Number.isFinite(Re) || Re <= 0) {
      throw new Error('Valid positive Reynolds number Re is required for viscous solves.');
    }
    this.Re = Re;

    try {
      if (!this.isol || this.initbl) {
        this.solveInviscidInternal();
        this.viscous = true;
        this.conv = false;
        initThermo(this.param, this.rho, this.Vinf, this.chord, this.Re, this.Ma);
        this.wake = buildWake(this.foil, this.isol!, this.chord, this.wakelen, this.Vinf, this.alpha);
        stagpointFind(this.foil, this.wake, this.isol!);
        this.identifySurfaces();
        this.setWakeGap();
        const mat = calcUeM(this.foil, this.wake, this.isol!);
        this.ueSigma = mat.ueSigma;
        this.ueM = mat.ueM;
      } else {
        this.viscous = true;
        this.conv = false;
        initThermo(this.param, this.rho, this.Vinf, this.chord, this.Re, this.Ma);
        this.rebuildIsol();
      }

      this.initBoundaryLayer();
      this.stagpointMove();

      // Coupled Newton loop
      let lastRnorm = Infinity;
      for (let it = 0; it < this.param.niglob; it++) {
        this.iterations = it + 1;
        const step = this.buildAndSolveGlobalStep();
        lastRnorm = step.Rnorm;
        this.resNorm = lastRnorm;
        if (!Number.isFinite(lastRnorm)) {
          this.conv = false;
          return this.extractResult(false, 'Non-finite residual norm (deep stall or extreme gradient).');
        }
        if (step.dU === null) {
          this.conv = true;
          break;
        }
        this.updateState(step.dU);
        this.stagpointMove();
        this.updateTransition();
      }

      this.calcForce();
      return this.extractResult(
        this.conv,
        this.conv ? undefined : `Did not converge within ${this.param.niglob} iterations (||R|| = ${lastRnorm.toExponential(2)}).`
      );
    } catch (err) {
      this.conv = false;
      const msg = err instanceof Error ? err.message : 'Numerical solver failure.';
      return {
        converged: false,
        residual_norm: Number.isFinite(this.resNorm) ? this.resNorm : null,
        iterations: this.iterations,
        message: msg,
        scalars: {
          CL: Number.NaN,
          CD: Number.NaN,
          CD_f: Number.NaN,
          CD_p: Number.NaN,
          Cm: Number.NaN,
          x_tr_top: null,
          x_tr_bot: null,
        },
        geometry: {
          name: this.name,
          n_nodes: this.foil.N,
          x: Array.from(this.foil.x),
          y: Array.from(this.foil.y),
        },
        surfaces: {
          upper: emptySurface(),
          lower: emptySurface(),
        },
        alerts: [
          {
            code: 'non_converged',
            severity: 'critical',
            title: 'Numerical Limit Reached',
            detail: msg,
          },
        ],
        alpha_deg: this.alpha,
        viscous: wantViscous,
        npanel: this.npanel,
        repanel_mode: this.repanelMode,
      };
    }
  }

  private extractTransitionX(si: 0 | 1): number {
    const Is = this.Is[si];
    let anyTurb = false;
    let allTurb = true;
    for (const j of Is) {
      if (this.turb[j]) anyTurb = true;
      else allTurb = false;
    }
    if (!anyTurb) return 1.0;
    if (allTurb) return this.foil.x[Is[0]];
    return Math.max(0.0, Math.min(1.0, this.Xt[si][1]));
  }

  private extractSurface(si: 0 | 1): AirfoilSurfaceData {
    const Is = this.Is[si];
    const Nsys = this.Nsys;
    const p = this.buildParamForSurface(si);
    const ueinv = getUeInv(this.isol!, this.wake, this.alpha, true);

    const s: number[] = [];
    const x: number[] = [];
    const y: number[] = [];
    const Cp: number[] = [];
    const Cp_inviscid: number[] = [];
    const Ue: number[] = [];
    const delta_star: number[] = [];
    const theta: number[] = [];
    const Cf: number[] = [];
    const H: number[] = [];
    const Hk: number[] = [];
    const Re_theta: number[] = [];
    const regime: BoundaryLayerRegime[] = [];

    for (const j of Is) {
      this.stationParam(p, j);
      const Uj: Vec4 = [this.U[j], this.U[Nsys + j], this.U[2 * Nsys + j], this.U[3 * Nsys + j]];
      const uk = getUk(Uj[3], p).val;
      const cfloc = getCf(Uj, p).val;
      const cfFree = (cfloc * uk * uk) / (p.Vinf * p.Vinf);
      const ret = getRet(Uj, p).val;
      const hk = getHk(Uj, p).val;
      const th = Uj[0];
      const ds = Uj[1];
      const hTot = th > 1e-12 ? ds / th : hk;

      s.push(this.isol!.xi[j]);
      x.push(this.foil.x[j]);
      y.push(this.foil.y[j]);
      Cp.push(this.cp[j]);
      Cp_inviscid.push(this.cpi[j]);
      Ue.push(uk);
      delta_star.push(ds);
      theta.push(th);
      Cf.push(cfFree);
      H.push(hTot);
      Hk.push(hk);
      Re_theta.push(ret);
      regime.push(this.turb[j] ? 'turbulent' : 'laminar');
      void ueinv;
    }

    return { s, x, y, Cp, Cp_inviscid, Ue, delta_star, theta, Cf, H, Hk, Re_theta, regime };
  }

  private extractResult(converged: boolean, message?: string): AirfoilSolveResult {
    const N = this.foil.N;
    let upper: AirfoilSurfaceData;
    let lower: AirfoilSurfaceData;
    let xTrTop: number | null = null;
    let xTrBot: number | null = null;
    let wakeData: AirfoilSolveResult['wake'];

    if (this.viscous) {
      xTrBot = this.extractTransitionX(0);
      xTrTop = this.extractTransitionX(1);
      upper = this.extractSurface(1);
      lower = this.extractSurface(0);
      wakeData = {
        x: Array.from(this.wake.x),
        y: Array.from(this.wake.y),
        delta_star: Array.from(this.U.subarray(this.Nsys + N, this.Nsys + N + this.wake.N)),
      };
    } else {
      let leIdx = 0;
      for (let i = 1; i < N; i++) {
        if (this.foil.x[i] < this.foil.x[leIdx]) leIdx = i;
      }
      const makeInv = (indices: number[]): AirfoilSurfaceData => {
        const x: number[] = [];
        const y: number[] = [];
        const Cp: number[] = [];
        const Cp_inviscid: number[] = [];
        const Ue: number[] = [];
        for (const idx of indices) {
          x.push(this.foil.x[idx]);
          y.push(this.foil.y[idx]);
          Cp.push(this.cp[idx]);
          Cp_inviscid.push(this.cpi[idx]);
          Ue.push(Math.abs(this.isol!.gam[idx]));
        }
        return {
          s: [],
          x,
          y,
          Cp,
          Cp_inviscid,
          Ue,
          delta_star: [],
          theta: [],
          Cf: [],
          H: [],
          Hk: [],
          Re_theta: [],
          regime: [],
        };
      };
      const upIdx: number[] = [];
      for (let i = leIdx; i < N; i++) upIdx.push(i);
      const loIdx: number[] = [];
      for (let i = leIdx; i >= 0; i--) loIdx.push(i);
      upper = makeInv(upIdx);
      lower = makeInv(loIdx);
    }

    let cpMin = Infinity;
    for (let i = 0; i < N; i++) {
      if (Number.isFinite(this.cp[i]) && this.cp[i] < cpMin) cpMin = this.cp[i];
    }
    const cpMinVal = Number.isFinite(cpMin) ? cpMin : null;
    const cpCrit = computeCpCrit(this.Ma);
    const machCrit = cpMinVal !== null ? estimateCriticalMach(cpMinVal, this.Ma) : null;

    const alerts = computeAeroAlerts(
      { upper, lower },
      this.Ma,
      cpMinVal,
      cpCrit,
      machCrit,
      converged,
      this.geomWarnings,
      this.viscous
    );

    // Reject obviously unphysical runaway values even if Newton hit a bad fixed point
    const finiteScalars =
      Number.isFinite(this.cl) &&
      Number.isFinite(this.cd) &&
      Number.isFinite(this.cm) &&
      Math.abs(this.cl) < 10 &&
      (!this.viscous || (this.cd > -1e-4 && this.cd < 5));

    return {
      converged: converged && finiteScalars,
      residual_norm: this.viscous ? this.resNorm : 0,
      iterations: this.iterations,
      message: !finiteScalars ? 'Unphysical coefficient magnitude detected.' : message,
      scalars: {
        CL: this.cl,
        CD: this.cd,
        CD_f: this.cdf,
        CD_p: this.cdp,
        Cm: this.cm,
        x_tr_top: xTrTop,
        x_tr_bot: xTrBot,
      },
      geometry: {
        name: this.name,
        n_nodes: N,
        x: Array.from(this.foil.x),
        y: Array.from(this.foil.y),
        x_stag: this.isol?.xstag,
        y_stag: this.isol?.ystag,
      },
      surfaces: { upper, lower },
      wake: wakeData,
      mach_crit: machCrit,
      cp_crit: cpCrit,
      cp_min: cpMinVal,
      alerts,
      alpha_deg: this.alpha,
      viscous: this.viscous,
      transition_forced: {
        upper: this.forcedTrip.upper !== null && this.forcedTrip.upper !== undefined,
        lower: this.forcedTrip.lower !== null && this.forcedTrip.lower !== undefined,
      },
      npanel: this.npanel,
      repanel_mode: this.repanelMode,
    };
  }
}

function emptySurface(): AirfoilSurfaceData {
  return {
    s: [], x: [], y: [], Cp: [], Cp_inviscid: [], Ue: [],
    delta_star: [], theta: [], Cf: [], H: [], Hk: [], Re_theta: [], regime: [],
  };
}

/**
 * High-level single-point solver matching `airfoil_io.py:solve_case` with
 * automatic continuation fallback from `alpha = 0` for high-alpha robustness.
 */
export function solveAirfoil(input: AirfoilSolveInput): AirfoilSolveResult {
  const npanel = input.npanel ?? 199;
  const maxIter = input.max_iter ?? 80;
  const viscous = input.viscous ?? (input.Re !== null && input.Re !== undefined);

  let engine: MFoilEngine;
  try {
    engine = new MFoilEngine(input.airfoil, npanel, input.repanel);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Invalid airfoil geometry.';
    return {
      converged: false,
      residual_norm: null,
      iterations: 0,
      message: msg,
      scalars: {
        CL: Number.NaN, CD: Number.NaN, CD_f: Number.NaN, CD_p: Number.NaN, Cm: Number.NaN,
        x_tr_top: null, x_tr_bot: null,
      },
      geometry: { name: 'Invalid Geometry', n_nodes: 0, x: [], y: [] },
      surfaces: { upper: emptySurface(), lower: emptySurface() },
      alerts: [{ code: 'non_converged', severity: 'critical', title: 'Invalid Geometry', detail: msg }],
      alpha_deg: input.alpha_deg,
      viscous,
      npanel,
    };
  }

  let res = engine.solve({
    alpha_deg: input.alpha_deg,
    Re: input.Re,
    Ma: input.Ma ?? 0,
    ncrit: input.ncrit ?? 9.0,
    viscous,
    max_iter: maxIter,
    initbl: true,
    forced_transition: input.forced_transition,
  });

  // Continuation fallback from 0 deg for steep angles of attack / sensitive .dat airfoils
  if (viscous && !res.converged && Math.abs(input.alpha_deg) > 3.0) {
    try {
      const cont = new MFoilEngine(input.airfoil, npanel, input.repanel);
      cont.redowake = true;
      const step = input.alpha_deg > 0 ? 2.0 : -2.0;
      const alphas: number[] = [];
      for (let a = 0; step > 0 ? a < input.alpha_deg : a > input.alpha_deg; a += step) {
        alphas.push(a);
      }
      alphas.push(input.alpha_deg);
      let prevOk = false;
      for (let k = 0; k < alphas.length; k++) {
        res = cont.solve({
          alpha_deg: alphas[k],
          Re: input.Re,
          Ma: input.Ma ?? 0,
          ncrit: input.ncrit ?? 9.0,
          viscous: true,
          max_iter: maxIter,
          initbl: !prevOk,
          forced_transition: input.forced_transition,
        });
        prevOk = res.converged;
      }
    } catch {
      // Keep original unconverged result
    }
  }

  return res;
}

/**
 * Two-branch alpha sweep polar solver (`0 -> +max` and `0 -> -min`) with warm-start
 * continuation, midpoint sub-stepping, and incremental progress callbacks.
 */
export function solvePolar(
  input: {
    airfoil: AirfoilSolveInput['airfoil'];
    alphas_deg: number[];
    Re: number;
    Ma?: number;
    ncrit?: number;
    npanel?: number;
    forced_transition?: ForcedTransitionSpec;
    repanel?: RepanelMode;
  },
  onProgress?: (completed: number, total: number, point: PolarPoint) => void,
  shouldCancel?: () => boolean
): PolarPoint[] {
  const alphas = [...new Set(input.alphas_deg.map((a) => Number(a.toFixed(4))))].sort((a, b) => a - b);
  const pos = alphas.filter((a) => a >= 0).sort((a, b) => a - b);
  const neg = alphas.filter((a) => a < 0).sort((a, b) => b - a);

  const npanel = input.npanel ?? 199;
  const total = alphas.length;
  let completed = 0;
  const results = new Map<number, PolarPoint>();

  const toPolar = (alpha: number, r: AirfoilSolveResult): PolarPoint => {
    const ok = r.converged && Number.isFinite(r.scalars.CL) && Number.isFinite(r.scalars.CD) && r.scalars.CD > 0;
    return {
      alpha_deg: alpha,
      converged: ok,
      residual_norm: r.residual_norm,
      CL: ok ? r.scalars.CL : Number.NaN,
      CD: ok ? r.scalars.CD : Number.NaN,
      CD_f: ok ? r.scalars.CD_f : Number.NaN,
      CD_p: ok ? r.scalars.CD_p : Number.NaN,
      Cm: ok ? r.scalars.Cm : Number.NaN,
      LD: ok && r.scalars.CD > 1e-6 ? r.scalars.CL / r.scalars.CD : Number.NaN,
      x_tr_top: ok ? r.scalars.x_tr_top : null,
      x_tr_bot: ok ? r.scalars.x_tr_bot : null,
    };
  };

  const runBranch = (branch: number[]) => {
    if (branch.length === 0) return;
    let eng = new MFoilEngine(input.airfoil, npanel, input.repanel);
    eng.redowake = false;
    let prevOk = false;
    let prevAlpha: number | null = null;

    for (const a of branch) {
      if (shouldCancel?.()) return;
      let res = eng.solve({
        alpha_deg: a,
        Re: input.Re,
        Ma: input.Ma ?? 0,
        ncrit: input.ncrit ?? 9.0,
        viscous: true,
        max_iter: 60,
        initbl: !prevOk,
        forced_transition: input.forced_transition,
      });

      // Midpoint sub-step fallback
      if (!res.converged && prevOk && prevAlpha !== null && Math.abs(a - prevAlpha) >= 0.75) {
        const midEng = new MFoilEngine(input.airfoil, npanel, input.repanel);
        const r0 = midEng.solve({
          alpha_deg: prevAlpha, Re: input.Re, Ma: input.Ma ?? 0, ncrit: input.ncrit ?? 9.0,
          viscous: true, max_iter: 60, initbl: true, forced_transition: input.forced_transition,
        });
        if (r0.converged) {
          const midA = 0.5 * (prevAlpha + a);
          const rm = midEng.solve({
            alpha_deg: midA, Re: input.Re, Ma: input.Ma ?? 0, ncrit: input.ncrit ?? 9.0,
            viscous: true, max_iter: 60, initbl: false, forced_transition: input.forced_transition,
          });
          if (rm.converged) {
            const rf = midEng.solve({
              alpha_deg: a, Re: input.Re, Ma: input.Ma ?? 0, ncrit: input.ncrit ?? 9.0,
              viscous: true, max_iter: 60, initbl: false, forced_transition: input.forced_transition,
            });
            if (rf.converged) {
              eng = midEng;
              res = rf;
            }
          }
        }
      }

      // Fresh BL init fallback
      if (!res.converged) {
        const fresh = new MFoilEngine(input.airfoil, npanel, input.repanel);
        const rf = fresh.solve({
          alpha_deg: a, Re: input.Re, Ma: input.Ma ?? 0, ncrit: input.ncrit ?? 9.0,
          viscous: true, max_iter: 60, initbl: true, forced_transition: input.forced_transition,
        });
        eng = fresh;
        res = rf;
      }

      prevOk = res.converged;
      if (res.converged) prevAlpha = a;
      const pt = toPolar(a, res);
      results.set(a, pt);
      completed++;
      onProgress?.(completed, total, pt);
    }
  };

  runBranch(pos);
  if (!shouldCancel?.()) runBranch(neg);

  return alphas.filter((a) => results.has(a)).map((a) => results.get(a)!);
}
