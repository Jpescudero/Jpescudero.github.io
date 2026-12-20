/**
 * Boundary-layer residual equations, stagnation initialization, wake initialization,
 * transition residual (supporting both free e^N amplification and optional forced trip x_tr),
 * and initial BL marching (`mfoil.py` exact port).
 */

import {
  cloneParam,
  getCDixt,
  getCf,
  getCfxt,
  getCteq,
  getCttr,
  getDamp,
  getDe,
  getH,
  getHk,
  getHs,
  getHss,
  getHw,
  getMach2,
  getRet,
  getUk,
  getUpw,
  getUq,
  getUs,
  upwind,
  type BLParam,
  type Vec4,
  type Vec8,
} from './closures.ts';
import { norm2, solve3x3, solveDenseVec } from './math.ts';

export interface ResidualResult {
  /** 3-component residual `[Rmom, Rshape, Rlag]` */
  R: [number, number, number];
  /** Row-major `3 x 8` Jacobian `[R_U1 | R_U2]` */
  RU: Float64Array;
  /** Row-major `3 x 2` Jacobian `[R_x1, R_x2]` */
  Rx: Float64Array;
  /** Transition location `xt` (arc length xi), if transition station */
  xt?: number;
}

export interface StagnationResult {
  Ust: Vec4;
  UstU: Float64Array; // 4x8 row-major
  UstX: Float64Array; // 4x2 row-major
  xst: number;
}

export function thwaitesInit(K: number, nu: number): [number, number] {
  const th = Math.sqrt((0.45 * nu) / (6.0 * Math.max(K, 1e-12)));
  return [th, 2.2 * th];
}

export function stagnationState(
  U1: ArrayLike<number>,
  U2: ArrayLike<number>,
  x1: number,
  x2: number
): StagnationResult {
  const dx = x2 - x1;
  const rx = x2 / x1;
  const rxX0 = -rx / x1;
  const rxX1 = 1 / x1;

  const w1 = x2 / dx;
  const w1X0 = (w1 / dx);
  const w1X1 = (-w1 / dx) + 1 / dx;
  const w2 = -x1 / dx;
  const w2X0 = (w2 / dx) - 1 / dx;
  const w2X1 = -w2 / dx;

  const wk1 = rx / dx;
  const wk1X0 = rxX0 / dx + wk1 / dx;
  const wk1X1 = rxX1 / dx - wk1 / dx;
  const wk2 = -1 / (rx * dx);
  const wk2X0 = -wk2 * (rxX0 / rx - 1 / dx);
  const wk2X1 = -wk2 * (rxX1 / rx + 1 / dx);

  const K = wk1 * U1[3] + wk2 * U2[3];
  const KX0 = U1[3] * wk1X0 + U2[3] * wk2X0;
  const KX1 = U1[3] * wk1X1 + U2[3] * wk2X1;

  const xst = 1e-6;
  const Ust: Vec4 = [
    U1[0] * w1 + U2[0] * w2,
    U1[1] * w1 + U2[1] * w2,
    U1[2] * w1 + U2[2] * w2,
    K * xst,
  ];

  const UstU = new Float64Array(4 * 8);
  UstU[0 * 8 + 0] = w1;
  UstU[0 * 8 + 4] = w2;
  UstU[1 * 8 + 1] = w1;
  UstU[1 * 8 + 5] = w2;
  UstU[2 * 8 + 2] = w1;
  UstU[2 * 8 + 6] = w2;
  UstU[3 * 8 + 3] = wk1 * xst;
  UstU[3 * 8 + 7] = wk2 * xst;

  const UstX = new Float64Array(4 * 2);
  for (let r = 0; r < 3; r++) {
    UstX[r * 2 + 0] = U1[r] * w1X0 + U2[r] * w2X0;
    UstX[r * 2 + 1] = U1[r] * w1X1 + U2[r] * w2X1;
  }
  UstX[3 * 2 + 0] = KX0 * xst;
  UstX[3 * 2 + 1] = KX1 * xst;

  return { Ust, UstU, UstX, xst };
}

/**
 * Station residual `[Rmom, Rshape, Rlag]` and Jacobians `[RU (3x8), Rx (3x2)]`.
 */
export function residualStation(
  param: BLParam,
  x1: number,
  x2: number,
  U1in: ArrayLike<number>,
  U2in: ArrayLike<number>,
  aux1: number,
  aux2: number
): ResidualResult {
  const U1: Vec4 = [U1in[0], U1in[1] - aux1, U1in[2], U1in[3]];
  const U2: Vec4 = [U2in[0], U2in[1] - aux2, U2in[2], U2in[3]];
  const Um: Vec4 = [
    0.5 * (U1[0] + U2[0]),
    0.5 * (U1[1] + U2[1]),
    0.5 * (U1[2] + U2[2]),
    0.5 * (U1[3] + U2[3]),
  ];

  const uk1 = getUk(U1[3], param);
  const uk2 = getUk(U2[3], param);

  let thlog = Math.log(U2[0] / U1[0]);
  const thlogU: Vec8 = [-1 / U1[0], 0, 0, 0, 1 / U2[0], 0, 0, 0];
  let uelog = Math.log(uk2.val / uk1.val);
  const uelogU: Vec8 = [0, 0, 0, -uk1.du / uk1.val, 0, 0, 0, uk2.du / uk2.val];
  let xlog = Math.log(x2 / x1);
  let xlogX0 = -1 / x1;
  let xlogX1 = 1 / x2;
  let dx = x2 - x1;
  let dxX0 = -1;
  let dxX1 = 1;

  const upw = getUpw(U1, U2, param);
  const H1 = getH(U1);
  const H2 = getH(U2);
  const H = 0.5 * (H1.val + H2.val);
  const HU: Vec8 = [
    0.5 * H1.g[0], 0.5 * H1.g[1], 0.5 * H1.g[2], 0.5 * H1.g[3],
    0.5 * H2.g[0], 0.5 * H2.g[1], 0.5 * H2.g[2], 0.5 * H2.g[3],
  ];

  const Hs1 = getHs(U1, param);
  const Hs2 = getHs(U2, param);
  const Hs = upwind(0.5, null, Hs1.val, Hs1.g, Hs2.val, Hs2.g);
  let Hslog = Math.log(Hs2.val / Hs1.val);
  const HslogU: Vec8 = [
    -Hs1.g[0] / Hs1.val, -Hs1.g[1] / Hs1.val, -Hs1.g[2] / Hs1.val, -Hs1.g[3] / Hs1.val,
    Hs2.g[0] / Hs2.val, Hs2.g[1] / Hs2.val, Hs2.g[2] / Hs2.val, Hs2.g[3] / Hs2.val,
  ];

  if (param.simi) {
    thlog = 0;
    thlogU.fill(0);
    Hslog = 0;
    HslogU.fill(0);
    uelog = 1;
    uelogU.fill(0);
    xlog = 1;
    xlogX0 = 0;
    xlogX1 = 0;
    dx = 0.5 * (x1 + x2);
    dxX0 = 0.5;
    dxX1 = 0.5;
  }

  const Hw1 = getHw(U1, aux1);
  const Hw2 = getHw(U2, aux2);
  const Hw = 0.5 * (Hw1.val + Hw2.val);
  const HwU: Vec8 = [
    0.5 * Hw1.g[0], 0.5 * Hw1.g[1], 0.5 * Hw1.g[2], 0.5 * Hw1.g[3],
    0.5 * Hw2.g[0], 0.5 * Hw2.g[1], 0.5 * Hw2.g[2], 0.5 * Hw2.g[3],
  ];

  // Third equation: shear lag (turbulent) or amplification (laminar)
  let Rlag: number;
  const RlagU: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  let RlagX0 = 0;
  let RlagX1 = 0;

  if (param.turb) {
    const salog = Math.log(U2[2] / U1[2]);
    const salogU: Vec8 = [0, 0, -1 / U1[2], 0, 0, 0, 1 / U2[2], 0];
    const de1 = getDe(U1, param);
    const de2 = getDe(U2, param);
    const de = upwind(0.5, null, de1.val, de1.g, de2.val, de2.g);
    const Us1 = getUs(U1, param);
    const Us2 = getUs(U2, param);
    const Us = upwind(0.5, null, Us1.val, Us1.g, Us2.val, Us2.g);
    const Hk1 = getHk(U1, param);
    const Hk2 = getHk(U2, param);
    const Hk = upwind(upw.val, upw.g, Hk1.val, Hk1.g, Hk2.val, Hk2.g);
    const Ret1 = getRet(U1, param);
    const Ret2 = getRet(U2, param);
    const Ret = upwind(0.5, null, Ret1.val, Ret1.g, Ret2.val, Ret2.g);
    const cf1 = getCf(U1, param);
    const cf2 = getCf(U2, param);
    const cf = upwind(upw.val, upw.g, cf1.val, cf1.g, cf2.val, cf2.g);
    const dsa = 0.5 * (U1[1] + U2[1]);
    const dsaU: Vec8 = [0, 0.5, 0, 0, 0, 0.5, 0, 0];
    const uq = getUq(dsa, dsaU, cf.val, cf.g, Hk.val, Hk.g, Ret.val, Ret.g, param);
    const cteq1 = getCteq(U1, param);
    const cteq2 = getCteq(U2, param);
    const cteq = upwind(upw.val, upw.g, cteq1.val, cteq1.g, cteq2.val, cteq2.g);
    const saa = upwind(upw.val, upw.g, U1[2], [0, 0, 1, 0], U2[2], [0, 0, 1, 0]);

    const Clag = param.SlagK / param.GB / (1 + Us.val);
    const ald = param.wake ? param.Dlr : 1.0;
    const cdiff = cteq.val - ald * saa.val;
    const uqTerm = uq.val * dx - uelog;
    Rlag = Clag * cdiff * dx - 2 * de.val * salog + 2 * de.val * uqTerm * param.Cuq;

    const clagFac = -Clag / (1 + Us.val);
    for (let k = 0; k < 8; k++) {
      const ClagG = clagFac * Us.g[k];
      RlagU[k] =
        ClagG * cdiff * dx +
        Clag * (cteq.g[k] - ald * saa.g[k]) * dx -
        2 * de.g[k] * salog -
        2 * de.val * salogU[k] +
        2 * de.g[k] * uqTerm * param.Cuq +
        2 * de.val * (uq.g[k] * dx - uelogU[k]) * param.Cuq;
    }
    const dLagDx = Clag * cdiff + 2 * de.val * uq.val;
    RlagX0 = dLagDx * dxX0;
    RlagX1 = dLagDx * dxX1;
  } else if (param.simi) {
    Rlag = U1[2] + U2[2];
    RlagU[2] = 1;
    RlagU[6] = 1;
  } else {
    const d1 = getDamp(U1, param);
    const d2 = getDamp(U2, param);
    const damp = upwind(0.5, null, d1.val, d1.g, d2.val, d2.g);
    Rlag = U2[2] - U1[2] - damp.val * dx;
    RlagU[2] = -1;
    RlagU[6] = 1;
    for (let k = 0; k < 8; k++) RlagU[k] -= damp.g[k] * dx;
    RlagX0 = -damp.val * dxX0;
    RlagX1 = -damp.val * dxX1;
  }

  // Momentum equation
  const Ms1 = getMach2(U1, param);
  const Ms2 = getMach2(U2, param);
  const Ms = upwind(0.5, null, Ms1.val, Ms1.g, Ms2.val, Ms2.g);
  const cfxt1 = getCfxt(U1, x1, param);
  const cfxt2 = getCfxt(U2, x2, param);
  const cfxtm = getCfxt(Um, 0.5 * (x1 + x2), param);
  const cfxt = 0.25 * cfxt1.val + 0.5 * cfxtm.val + 0.25 * cfxt2.val;
  const cfxtU: Vec8 = [
    0.25 * (cfxt1.g[0] + cfxtm.g[0]), 0.25 * (cfxt1.g[1] + cfxtm.g[1]),
    0.25 * (cfxt1.g[2] + cfxtm.g[2]), 0.25 * (cfxt1.g[3] + cfxtm.g[3]),
    0.25 * (cfxtm.g[0] + cfxt2.g[0]), 0.25 * (cfxtm.g[1] + cfxt2.g[1]),
    0.25 * (cfxtm.g[2] + cfxt2.g[2]), 0.25 * (cfxtm.g[3] + cfxt2.g[3]),
  ];
  const cfxtX0 = 0.25 * (cfxt1.gx + cfxtm.gx);
  const cfxtX1 = 0.25 * (cfxtm.gx + cfxt2.gx);

  const coefM = 2 + H + Hw - Ms.val;
  const Rmom = thlog + coefM * uelog - 0.5 * xlog * cfxt;
  const RmomU: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < 8; k++) {
    RmomU[k] = thlogU[k] + (HU[k] + HwU[k] - Ms.g[k]) * uelog + coefM * uelogU[k] - 0.5 * xlog * cfxtU[k];
  }
  const RmomX0 = -0.5 * xlogX0 * cfxt - 0.5 * xlog * cfxtX0;
  const RmomX1 = -0.5 * xlogX1 * cfxt - 0.5 * xlog * cfxtX1;

  // Shape parameter equation
  const cDixt1 = getCDixt(U1, x1, param);
  const cDixt2 = getCDixt(U2, x2, param);
  const cDixt = upwind(upw.val, upw.g, cDixt1.val, cDixt1.g, cDixt2.val, cDixt2.g);
  const cDixtX0 = (1 - upw.val) * cDixt1.gx;
  const cDixtX1 = upw.val * cDixt2.gx;

  const cfxtu = upwind(upw.val, upw.g, cfxt1.val, cfxt1.g, cfxt2.val, cfxt2.g);
  const cfxtuX0 = (1 - upw.val) * cfxt1.gx;
  const cfxtuX1 = upw.val * cfxt2.gx;

  const Hss1 = getHss(U1, param);
  const Hss2 = getHss(U2, param);
  const Hss = upwind(0.5, null, Hss1.val, Hss1.g, Hss2.val, Hss2.g);

  const coefS = (2 * Hss.val) / Hs.val + 1 - H - Hw;
  const diffS = 0.5 * cfxtu.val - cDixt.val;
  const Rshape = Hslog + coefS * uelog + xlog * diffS;
  const RshapeU: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  const invHs = 1 / Hs.val;
  const invHs2 = invHs * invHs;
  for (let k = 0; k < 8; k++) {
    const coefSG = 2 * Hss.g[k] * invHs - 2 * Hss.val * invHs2 * Hs.g[k] - HU[k] - HwU[k];
    RshapeU[k] =
      HslogU[k] +
      coefSG * uelog +
      coefS * uelogU[k] +
      xlog * (0.5 * cfxtu.g[k] - cDixt.g[k]);
  }
  const RshapeX0 = xlogX0 * diffS + xlog * (0.5 * cfxtuX0 - cDixtX0);
  const RshapeX1 = xlogX1 * diffS + xlog * (0.5 * cfxtuX1 - cDixtX1);

  const RU = new Float64Array(24);
  for (let k = 0; k < 8; k++) {
    RU[k] = RmomU[k];
    RU[8 + k] = RshapeU[k];
    RU[16 + k] = RlagU[k];
  }
  const Rx = new Float64Array([RmomX0, RmomX1, RshapeX0, RshapeX1, RlagX0, RlagX1]);

  return { R: [Rmom, Rshape, Rlag], RU, Rx };
}

/**
 * Combined laminar + turbulent residual for a transition interval `[x1, x2]`.
 * When `forcedXi` is provided (and inside `[x1, x2]`), pins transition at `forcedXi`
 * (forced trip mode, matching XFOIL `XTR` semantics); otherwise solves e^N = ncrit.
 */
export function residualTransition(
  baseParam: BLParam,
  x1: number,
  x2: number,
  U1: ArrayLike<number>,
  U2: ArrayLike<number>,
  aux1: number,
  aux2: number,
  forcedXi: number | null = null
): ResidualResult {
  const dx = x2 - x1;
  const ncrit = baseParam.ncrit;

  const pLam = cloneParam(baseParam);
  pLam.wake = false;
  pLam.turb = false;
  pLam.simi = false;

  const pTurb = cloneParam(baseParam);
  pTurb.wake = false;
  pTurb.turb = true;
  pTurb.simi = false;

  let xt = x1 + 0.5 * dx;
  let xtU1: Vec4 = [0, 0, 0, 0];
  let xtU2: Vec4 = [0, 0, 0, 0];
  let xtX1 = 0;
  let xtX2 = 0;

  if (forcedXi !== null) {
    // Forced trip pinned inside the panel interval (clamped away from endpoints to avoid log(0))
    xt = Math.max(x1 + 1e-6 * dx, Math.min(x2 - 1e-6 * dx, forcedXi));
  } else {
    const nNewton = 20;
    const damp1 = getDamp(U1, pLam);
    let dampt = damp1;
    let RxtXt = -1;
    let w1 = 0.5;
    let w2 = 0.5;
    const Ut: Vec4 = [0, 0, ncrit, 0];
    const UtXt: Vec4 = [
      (U2[0] - U1[0]) / dx,
      (U2[1] - U1[1]) / dx,
      0,
      (U2[3] - U1[3]) / dx,
    ];

    for (let it = 0; it < nNewton; it++) {
      w2 = (xt - x1) / dx;
      w1 = 1 - w2;
      Ut[0] = w1 * U1[0] + w2 * U2[0];
      Ut[1] = w1 * U1[1] + w2 * U2[1];
      Ut[2] = ncrit;
      Ut[3] = w1 * U1[3] + w2 * U2[3];

      dampt = getDamp(Ut, pLam);
      dampt.g[2] = 0;

      const Rxt = ncrit - U1[2] - 0.5 * (xt - x1) * (damp1.val + dampt.val);
      const dotDt =
        dampt.g[0] * UtXt[0] + dampt.g[1] * UtXt[1] + dampt.g[3] * UtXt[3];
      RxtXt = -0.5 * (damp1.val + dampt.val) - 0.5 * (xt - x1) * dotDt;
      let dxt = -Rxt / RxtXt;
      const dmax = 0.2 * dx * (1.1 - it / nNewton);
      if (Math.abs(dxt) > dmax) dxt = Math.sign(dxt) * dmax;
      if (Math.abs(Rxt) < 1e-10) break;
      xt += dxt;
    }

    const halfDx = -0.5 * (xt - x1);
    const RxtU1: Vec4 = [
      halfDx * (damp1.g[0] + dampt.g[0] * w1),
      halfDx * (damp1.g[1] + dampt.g[1] * w1),
      halfDx * (damp1.g[2] + dampt.g[2] * w1) - 1,
      halfDx * (damp1.g[3] + dampt.g[3] * w1),
    ];
    const RxtU2: Vec4 = [
      halfDx * dampt.g[0] * w2,
      halfDx * dampt.g[1] * w2,
      halfDx * dampt.g[2] * w2,
      halfDx * dampt.g[3] * w2,
    ];
    const utX1: Vec4 = [
      ((U2[0] - U1[0]) * (w2 - 1)) / dx,
      ((U2[1] - U1[1]) * (w2 - 1)) / dx,
      0,
      ((U2[3] - U1[3]) * (w2 - 1)) / dx,
    ];
    const utX2: Vec4 = [
      ((U2[0] - U1[0]) * -w2) / dx,
      ((U2[1] - U1[1]) * -w2) / dx,
      0,
      ((U2[3] - U1[3]) * -w2) / dx,
    ];
    const dotX1 = dampt.g[0] * utX1[0] + dampt.g[1] * utX1[1] + dampt.g[3] * utX1[3];
    const dotX2 = dampt.g[0] * utX2[0] + dampt.g[1] * utX2[1] + dampt.g[3] * utX2[3];
    const RxtX1 = 0.5 * (damp1.val + dampt.val) - 0.5 * (xt - x1) * dotX1;
    const RxtX2 = -0.5 * (xt - x1) * dotX2;

    const invRxt = -1 / RxtXt;
    xtU1 = [RxtU1[0] * invRxt, RxtU1[1] * invRxt, RxtU1[2] * invRxt, RxtU1[3] * invRxt];
    xtU2 = [RxtU2[0] * invRxt, RxtU2[1] * invRxt, RxtU2[2] * invRxt, RxtU2[3] * invRxt];
    xtX1 = RxtX1 * invRxt;
    xtX2 = RxtX2 * invRxt;
  }

  const w2 = (xt - x1) / dx;
  const w1 = 1 - w2;
  const dU: Vec4 = [U2[0] - U1[0], U2[1] - U1[1], U2[2] - U1[2], U2[3] - U1[3]];
  const UtXt: Vec4 = [dU[0] / dx, dU[1] / dx, 0, dU[3] / dx];
  const Ut: Vec4 = [
    w1 * U1[0] + w2 * U2[0],
    w1 * U1[1] + w2 * U2[1],
    ncrit,
    w1 * U1[3] + w2 * U2[3],
  ];

  // Ut_x1, Ut_x2 (4)
  const UtX1: Vec4 = [
    (dU[0] * (w2 - 1)) / dx + UtXt[0] * xtX1,
    (dU[1] * (w2 - 1)) / dx + UtXt[1] * xtX1,
    0,
    (dU[3] * (w2 - 1)) / dx + UtXt[3] * xtX1,
  ];
  const UtX2: Vec4 = [
    (dU[0] * -w2) / dx + UtXt[0] * xtX2,
    (dU[1] * -w2) / dx + UtXt[1] * xtX2,
    0,
    (dU[3] * -w2) / dx + UtXt[3] * xtX2,
  ];

  // Ut_U1, Ut_U2 (4x4 row-major)
  const UtU1 = new Float64Array(16);
  const UtU2 = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    UtU1[r * 4 + r] = w1;
    UtU2[r * 4 + r] = w2;
    for (let c = 0; c < 4; c++) {
      UtU1[r * 4 + c] += (dU[r] * xtU1[c]) / dx;
      UtU2[r * 4 + c] += (dU[r] * xtU2[c]) / dx;
    }
  }

  // Laminar state at transition (row 2 = constant ncrit)
  const Utl: Vec4 = [Ut[0], Ut[1], ncrit, Ut[3]];
  const UtlU1 = new Float64Array(UtU1);
  const UtlU2 = new Float64Array(UtU2);
  const UtlX1: Vec4 = [...UtX1];
  const UtlX2: Vec4 = [...UtX2];
  for (let c = 0; c < 4; c++) {
    UtlU1[8 + c] = 0;
    UtlU2[8 + c] = 0;
  }
  UtlX1[2] = 0;
  UtlX2[2] = 0;

  // Turbulent state at transition (row 2 = getCttr(Ut))
  const cttr = getCttr(Ut, pTurb);
  const Utt: Vec4 = [Ut[0], Ut[1], cttr.val, Ut[3]];
  const UttU1 = new Float64Array(UtU1);
  const UttU2 = new Float64Array(UtU2);
  const UttX1: Vec4 = [...UtX1];
  const UttX2: Vec4 = [...UtX2];
  for (let c = 0; c < 4; c++) {
    let s1 = 0;
    let s2 = 0;
    for (let r = 0; r < 4; r++) {
      s1 += cttr.g[r] * UtU1[r * 4 + c];
      s2 += cttr.g[r] * UtU2[r * 4 + c];
    }
    UttU1[8 + c] = s1;
    UttU2[8 + c] = s2;
  }
  UttX1[2] =
    cttr.g[0] * UtX1[0] + cttr.g[1] * UtX1[1] + cttr.g[2] * UtX1[2] + cttr.g[3] * UtX1[3];
  UttX2[2] =
    cttr.g[0] * UtX2[0] + cttr.g[1] * UtX2[1] + cttr.g[2] * UtX2[2] + cttr.g[3] * UtX2[3];

  const Rl = residualStation(pLam, x1, xt, U1, Utl, aux1, aux2);
  const Rt = residualStation(pTurb, xt, x2, Utt, U2, aux1, aux2);

  // Combined 3 equations:
  // - Free transition: R = Rl + Rt (Rl.R[2] couples n at xt = ncrit)
  // - Forced trip:     R[0..1] = Rl[0..1] + Rt[0..1], R[2] = Rt[2] (no artificial n=ncrit jump!)
  const useRlLag = forcedXi === null ? 1.0 : 0.0;
  const R: [number, number, number] = [
    Rl.R[0] + Rt.R[0],
    Rl.R[1] + Rt.R[1],
    useRlLag * Rl.R[2] + Rt.R[2],
  ];
  if (!Number.isFinite(R[0]) || !Number.isFinite(R[1]) || !Number.isFinite(R[2])) {
    throw new Error('Non-finite transition residual.');
  }

  const RU = new Float64Array(24);
  const Rx = new Float64Array(6);

  for (let r = 0; r < 3; r++) {
    const wl = r === 2 ? useRlLag : 1.0;
    const rlx0 = wl * Rl.Rx[r * 2 + 0];
    const rlx1 = wl * Rl.Rx[r * 2 + 1];
    const rtx0 = Rt.Rx[r * 2 + 0];
    const rtx1 = Rt.Rx[r * 2 + 1];

    for (let c = 0; c < 4; c++) {
      let s1 = wl * Rl.RU[r * 8 + c];
      let s2 = Rt.RU[r * 8 + 4 + c];
      for (let k = 0; k < 4; k++) {
        s1 += wl * Rl.RU[r * 8 + 4 + k] * UtlU1[k * 4 + c] + Rt.RU[r * 8 + k] * UttU1[k * 4 + c];
        s2 += wl * Rl.RU[r * 8 + 4 + k] * UtlU2[k * 4 + c] + Rt.RU[r * 8 + k] * UttU2[k * 4 + c];
      }
      s1 += (rlx1 + rtx0) * xtU1[c];
      s2 += (rlx1 + rtx0) * xtU2[c];
      RU[r * 8 + c] = s1;
      RU[r * 8 + 4 + c] = s2;
    }

    let dx1 = rlx0 + (rlx1 + rtx0) * xtX1;
    let dx2 = rtx1 + (rlx1 + rtx0) * xtX2;
    for (let k = 0; k < 4; k++) {
      dx1 += wl * Rl.RU[r * 8 + 4 + k] * UtlX1[k] + Rt.RU[r * 8 + k] * UttX1[k];
      dx2 += wl * Rl.RU[r * 8 + 4 + k] * UtlX2[k] + Rt.RU[r * 8 + k] * UttX2[k];
    }
    Rx[r * 2 + 0] = dx1;
    Rx[r * 2 + 1] = dx2;
  }

  return { R, RU, Rx, xt };
}

/**
 * March Tollmien–Schlichting amplification factor along surface stations (or trip early
 * if `forcedXi` is set). Returns index of last laminar station before transition.
 */
export function marchAmplification(
  U: Float64Array,
  Nsys: number,
  Is: number[],
  xi: Float64Array,
  turb: Uint8Array,
  baseParam: BLParam,
  forcedXi: number | null
): number {
  const N = Is.length;
  const p = cloneParam(baseParam);
  p.turb = false;
  p.wake = false;
  p.simi = false;

  U[2 * Nsys + Is[0]] = 0.0;
  const saLocal = new Float64Array(N);
  saLocal[0] = 0.0;

  let i = 1;
  while (i < N) {
    // Forced transition check: stop before station i if x >= x_tr_forced
    if (forcedXi !== null && xi[Is[i]] >= forcedXi) {
      break;
    }

    const i0 = Is[i - 1];
    const i1 = Is[i];
    const U1: Vec4 = [U[i0], U[Nsys + i0], saLocal[i - 1], U[3 * Nsys + i0]];
    const U2: Vec4 = [U[i1], U[Nsys + i1], U[2 * Nsys + i1], U[3 * Nsys + i1]];
    if (turb[i1]) U2[2] = U1[2] * 1.01;
    const dx = xi[i1] - xi[i0];

    const nNewton = 20;
    const damp1 = getDamp(U1, p);
    for (let it = 0; it < nNewton; it++) {
      const damp2 = getDamp(U2, p);
      const dampVal = 0.5 * (damp1.val + damp2.val);
      const Ramp = U2[2] - U1[2] - dampVal * dx;
      if (Math.abs(Ramp) < 1e-12) break;
      const RampU = 1.0 - 0.5 * damp2.g[2] * dx;
      const dU = -Ramp / RampU;
      const dmax = 0.5 * (1.01 - it / nNewton);
      const omega = Math.abs(dU) > dmax ? dmax / Math.abs(dU) : 1.0;
      U2[2] += omega * dU;
    }

    if (U2[2] > p.ncrit) {
      break;
    }
    if (!Number.isFinite(U2[2])) {
      throw new Error('Non-finite amplification factor during transition march.');
    }
    U[2 * Nsys + i1] = U2[2];
    saLocal[i] = U2[2];
    i++;
  }

  return i - 1;
}

/**
 * Helper to march a single station in direct mode (`ue` fixed) or inverse mode (`Hk` fixed)
 * during BL initialization.
 */
export function solveStationInitStep(
  param: BLParam,
  direct: boolean,
  Hktgt: number,
  R: [number, number, number],
  RU: Float64Array,
  Ui: Vec4
): Vec4 {
  if (direct) {
    const A = new Float64Array([
      RU[0 * 8 + 4], RU[0 * 8 + 5], RU[0 * 8 + 6],
      RU[1 * 8 + 4], RU[1 * 8 + 5], RU[1 * 8 + 6],
      RU[2 * 8 + 4], RU[2 * 8 + 5], RU[2 * 8 + 6],
    ]);
    const d = solve3x3(A, -R[0], -R[1], -R[2]);
    return [d[0], d[1], d[2], 0];
  }
  const Hk = getHk(Ui, param);
  const A = new Float64Array([
    RU[0 * 8 + 4], RU[0 * 8 + 5], RU[0 * 8 + 6], RU[0 * 8 + 7],
    RU[1 * 8 + 4], RU[1 * 8 + 5], RU[1 * 8 + 6], RU[1 * 8 + 7],
    RU[2 * 8 + 4], RU[2 * 8 + 5], RU[2 * 8 + 6], RU[2 * 8 + 7],
    Hk.g[0], Hk.g[1], Hk.g[2], Hk.g[3],
  ]);
  const b = new Float64Array([-R[0], -R[1], -R[2], Hktgt - Hk.val]);
  const d = solveDenseVec(A, b, 4);
  return [d[0], d[1], d[2], d[3]];
}

export function residualNorm3(R: [number, number, number]): number {
  return norm2(R);
}
