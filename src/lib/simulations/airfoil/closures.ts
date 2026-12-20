/**
 * Integral boundary-layer thermodynamic & closure correlations with exact
 * analytical Jacobians (direct port of `mfoil.py` lines 1626–1651 and 2927–3763).
 *
 * State vector `U` is `[th, ds, sa, ue]` (momentum thickness, displacement thickness
 * minus wake gap, amplification factor n or sqrt(Ctau), incompressible edge velocity).
 */

export interface BLParam {
  verb: number;
  rtol: number;
  niglob: number;
  ncrit: number;
  Cuq: number;
  Dlr: number;
  SlagK: number;
  CtauC: number;
  CtauE: number;
  GA: number;
  GB: number;
  GC: number;
  Minf: number;
  Vinf: number;
  muinf: number;
  mu0: number;
  rho0: number;
  H0: number;
  Tsrat: number;
  gam: number;
  KTb: number;
  KTl: number;
  cps: number;
  simi: boolean;
  turb: boolean;
  wake: boolean;
}

export function createDefaultParam(): BLParam {
  return {
    verb: 0,
    rtol: 1e-10,
    niglob: 80,
    ncrit: 9.0,
    Cuq: 1.0,
    Dlr: 0.9,
    SlagK: 5.6,
    CtauC: 1.8,
    CtauE: 3.3,
    GA: 6.7,
    GB: 0.75,
    GC: 18.0,
    Minf: 0,
    Vinf: 1.0,
    muinf: 0,
    mu0: 0,
    rho0: 1.0,
    H0: 0,
    Tsrat: 0.35,
    gam: 1.4,
    KTb: 1.0,
    KTl: 0,
    cps: 0,
    simi: false,
    turb: false,
    wake: false,
  };
}

export function cloneParam(p: BLParam): BLParam {
  return { ...p };
}

export function initThermo(param: BLParam, rhoInf: number, Vinf: number, chord: number, Re: number, Ma: number): void {
  const g = param.gam;
  const gmi = g - 1;
  param.Vinf = Vinf;
  param.muinf = (rhoInf * Vinf * chord) / Re;
  param.Minf = Ma;
  let finf = 1.0;
  if (Ma > 0) {
    param.KTb = Math.sqrt(1 - Ma * Ma);
    param.KTl = (Ma * Ma) / ((1 + param.KTb) * (1 + param.KTb));
    param.H0 = ((1 + 0.5 * gmi * Ma * Ma) * Vinf * Vinf) / (gmi * Ma * Ma);
    const Tr = 1 - (0.5 * Vinf * Vinf) / param.H0;
    finf = (Math.pow(Tr, 1.5) * (1 + param.Tsrat)) / (Tr + param.Tsrat);
    param.cps =
      (2 / (g * Ma * Ma)) * (Math.pow((1 + 0.5 * gmi * Ma * Ma) / (1 + 0.5 * gmi), g / gmi) - 1);
  } else {
    param.KTb = 1.0;
    param.KTl = 0.0;
    param.H0 = 0.0;
    param.cps = 0.0;
  }
  param.mu0 = param.muinf / finf;
  param.rho0 = rhoInf * Math.pow(1 + 0.5 * gmi * Ma * Ma, 1 / gmi);
}

const LN10 = Math.log(10);

export type Vec4 = [number, number, number, number];
export type Vec8 = [number, number, number, number, number, number, number, number];

export interface ScalarGrad4 {
  val: number;
  g: Vec4;
}

export interface ScalarGrad8 {
  val: number;
  g: Vec8;
}

export interface ScalarGrad4X {
  val: number;
  g: Vec4;
  gx: number;
}

/** Pressure coefficient with Kármán–Tsien correction (`get_cp`). */
export function getCp(u: number, param: BLParam): { val: number; du: number } {
  const Vinf = param.Vinf;
  let cp = 1 - (u / Vinf) * (u / Vinf);
  let cpu = (-2 * u) / (Vinf * Vinf);
  if (param.Minf > 0) {
    const l = param.KTl;
    const b = param.KTb;
    const denCp = 0.5 * l * (1 + b);
    const den = b + denCp * cp;
    cp /= den;
    cpu *= (1 - cp * denCp) / den;
  }
  return { val: cp, du: cpu };
}

/** Kármán–Tsien compressible edge speed (`get_uk`). */
export function getUk(u: number, param: BLParam): { val: number; du: number } {
  if (param.Minf > 0) {
    const l = param.KTl;
    const Vinf = param.Vinf;
    const r = u / Vinf;
    const den = 1 - l * r * r;
    if (den <= 1e-4) {
      throw new Error(`Supersonic flow limit reached at M = ${param.Minf.toFixed(2)} (Kármán–Tsien correction invalid).`);
    }
    const denU = (-2 * l * u) / (Vinf * Vinf);
    const uk = (u * (1 - l)) / den;
    const uku = (1 - l) / den - (uk / den) * denU;
    return { val: uk, du: uku };
  }
  return { val: u, du: 1.0 };
}

/** Squared edge Mach number (`get_Mach2`). */
export function getMach2(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.Minf > 0) {
    const H0 = param.H0;
    const g = param.gam;
    const uk = getUk(U[3], param);
    const c2 = (g - 1) * (H0 - 0.5 * uk.val * uk.val);
    if (c2 <= 1e-6) {
      throw new Error(`Local sonic/supersonic enthalpy limit reached at M = ${param.Minf.toFixed(2)}.`);
    }
    const c2Uk = (g - 1) * -uk.val;
    const M2 = (uk.val * uk.val) / c2;
    const M2Uk = (2 * uk.val) / c2 - (M2 / c2) * c2Uk;
    return { val: M2, g: [0, 0, 0, M2Uk * uk.du] };
  }
  return { val: 0, g: [0, 0, 0, 0] };
}

/** Shape factor H = delta* / theta (`get_H`). */
export function getH(U: ArrayLike<number>): ScalarGrad4 {
  const th = U[0];
  const H = U[1] / th;
  return { val: H, g: [-H / th, 1 / th, 0, 0] };
}

/** Wake gap shape factor Hw = wgap / theta (`get_Hw`). */
export function getHw(U: ArrayLike<number>, wgap: number): ScalarGrad4 {
  const th = U[0];
  const Hw = wgap / th;
  return { val: Hw, g: [-Hw / th, 0, 0, 0] };
}

/** Kinematic shape factor Hk (`get_Hk`). */
export function getHk(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const H = getH(U);
  if (param.Minf > 0) {
    const M2 = getMach2(U, param);
    const den = 1 + 0.113 * M2.val;
    const Hk = (H.val - 0.29 * M2.val) / den;
    const s = Hk / den * 0.113;
    return {
      val: Hk,
      g: [
        (H.g[0] - 0.29 * M2.g[0]) / den - s * M2.g[0],
        (H.g[1] - 0.29 * M2.g[1]) / den - s * M2.g[1],
        (H.g[2] - 0.29 * M2.g[2]) / den - s * M2.g[2],
        (H.g[3] - 0.29 * M2.g[3]) / den - s * M2.g[3],
      ],
    };
  }
  return H;
}

/** Density shape factor H** (`get_Hss`). */
export function getHss(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const M2 = getMach2(U, param);
  const Hk = getHk(U, param);
  const hm = Hk.val - 0.8;
  const num = 0.064 / hm + 0.251;
  const fac = -0.064 / (hm * hm);
  return {
    val: M2.val * num,
    g: [
      M2.g[0] * num + M2.val * fac * Hk.g[0],
      M2.g[1] * num + M2.val * fac * Hk.g[1],
      M2.g[2] * num + M2.val * fac * Hk.g[2],
      M2.g[3] * num + M2.val * fac * Hk.g[3],
    ],
  };
}

/** Density rho(M^2) (`get_rho`). */
export function getRho(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.Minf > 0) {
    const M2 = getMach2(U, param);
    const gmi = param.gam - 1;
    const den = 1 + 0.5 * gmi * M2.val;
    const rho = param.rho0 / Math.pow(den, 1 / gmi);
    const fac = (-1 / gmi) * (rho / den) * (0.5 * gmi);
    return {
      val: rho,
      g: [fac * M2.g[0], fac * M2.g[1], fac * M2.g[2], fac * M2.g[3]],
    };
  }
  return { val: param.rho0, g: [0, 0, 0, 0] };
}

/** Momentum-thickness Reynolds number Re_theta (`get_Ret`). */
export function getRet(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.Minf > 0) {
    const M2 = getMach2(U, param);
    const uk = getUk(U[3], param);
    const H0 = param.H0;
    const gmi = param.gam - 1;
    const Ts = param.Tsrat;
    const Tr = 1 - (0.5 * uk.val * uk.val) / H0;
    const TrUk = -uk.val / H0;
    const f = (Math.pow(Tr, 1.5) * (1 + Ts)) / (Tr + Ts);
    const fTr = (1.5 * f) / Tr - f / (Tr + Ts);
    const mu = param.mu0 * f;
    const muUk = param.mu0 * fTr * TrUk;
    const den = 1 + 0.5 * gmi * M2.val;
    const rho = param.rho0 / Math.pow(den, 1 / gmi);
    const rhoFac = (-1 / gmi) * (rho / den) * (0.5 * gmi);
    const th = U[0];
    const Ret = (rho * uk.val * th) / mu;
    const cRho = (uk.val * th) / mu;
    const dUk = ((rho * th) / mu - (Ret / mu) * muUk) * uk.du;
    return {
      val: Ret,
      g: [
        rhoFac * M2.g[0] * cRho + (rho * uk.val) / mu,
        rhoFac * M2.g[1] * cRho,
        rhoFac * M2.g[2] * cRho,
        rhoFac * M2.g[3] * cRho + dUk,
      ],
    };
  }
  const invMu = param.rho0 / param.mu0;
  return {
    val: U[0] * U[3] * invMu,
    g: [U[3] * invMu, 0, 0, U[0] * invMu],
  };
}

/** Kinetic-energy shape parameter H* (`get_Hs`). */
export function getHs(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const HkRes = getHk(U, param);
  let Hk = HkRes.val;
  let HkG: Vec4 = [...HkRes.g];

  if (param.wake && Hk < 1.00005) {
    Hk = 1.00005;
    HkG = [0, 0, 0, 0];
  } else if (!param.wake && Hk < 1.05) {
    Hk = 1.05;
    HkG = [0, 0, 0, 0];
  }

  if (param.turb) {
    const Hsmin = 1.5;
    const dHsinf = 0.015;
    const RetRes = getRet(U, param);
    const Ret = RetRes.val;
    const RetG = RetRes.g;

    let Ho = 4.0;
    const HoG: Vec4 = [0, 0, 0, 0];
    if (Ret > 400) {
      Ho = 3 + 400.0 / Ret;
      const f = -400.0 / (Ret * Ret);
      HoG[0] = f * RetG[0];
      HoG[1] = f * RetG[1];
      HoG[2] = f * RetG[2];
      HoG[3] = f * RetG[3];
    }
    let Reb = Ret;
    const RebG: Vec4 = Ret < 200 ? [0, 0, 0, 0] : [...RetG];
    if (Ret < 200) Reb = 200;

    let Hs: number;
    const HsG: Vec4 = [0, 0, 0, 0];
    if (Hk < Ho) {
      const hm1 = Ho - 1;
      const Hr = (Ho - Hk) / hm1;
      const hp = Hk + 0.5;
      const coef = 2 - Hsmin - 4 / Reb;
      const aa = coef * Hr * Hr;
      Hs = Hsmin + 4 / Reb + (aa * 1.5) / hp;
      const invReb2 = 4 / (Reb * Reb);
      const hm12 = hm1 * hm1;
      const hp2 = hp * hp;
      for (let k = 0; k < 4; k++) {
        const HrG = (HoG[k] - HkG[k]) / hm1 - ((Ho - Hk) / hm12) * HoG[k];
        const aaG = invReb2 * RebG[k] * Hr * Hr + coef * 2 * Hr * HrG;
        HsG[k] = -invReb2 * RebG[k] + (aaG * 1.5) / hp - ((aa * 1.5) / hp2) * HkG[k];
      }
    } else {
      const lrb = Math.log(Reb);
      const aa = Hk - Ho + 4 / lrb;
      const bb = (0.007 * lrb) / (aa * aa) + dHsinf / Hk;
      const dh = Hk - Ho;
      Hs = Hsmin + 4 / Reb + dh * dh * bb;
      const invReb = 1 / Reb;
      const invReb2 = 4 / (Reb * Reb);
      const lrb2 = lrb * lrb;
      const aa2 = aa * aa;
      const aa3 = aa2 * aa;
      const hk2 = Hk * Hk;
      for (let k = 0; k < 4; k++) {
        const lrbG = invReb * RebG[k];
        const aaG = HkG[k] - HoG[k] - (4 / lrb2) * lrbG;
        const bbG = 0.007 * (lrbG / aa2 - (2 * lrb / aa3) * aaG) - (dHsinf / hk2) * HkG[k];
        HsG[k] = -invReb2 * RebG[k] + 2 * dh * (HkG[k] - HoG[k]) * bb + dh * dh * bbG;
      }
    }

    const M2 = getMach2(U, param);
    const den = 1 + 0.014 * M2.val;
    Hs = (Hs + 0.028 * M2.val) / den;
    for (let k = 0; k < 4; k++) {
      HsG[k] = (HsG[k] + 0.028 * M2.g[k]) / den - (Hs / den) * 0.014 * M2.g[k];
    }
    return { val: Hs, g: HsG };
  }

  // Laminar H*
  const a = Hk - 4.35;
  let Hs: number;
  let HsHk: number;
  if (Hk < 4.35) {
    const a2 = a * a;
    const num = 0.0111 * a2 - 0.0278 * a2 * a;
    const hp1 = Hk + 1;
    Hs = num / hp1 + 1.528 - 0.0002 * a * Hk * a * Hk;
    HsHk =
      (0.0222 * a - 0.0834 * a2) / hp1 -
      num / (hp1 * hp1) -
      0.0004 * a * Hk * (Hk + a);
  } else {
    Hs = (0.015 * a * a) / Hk + 1.528;
    HsHk = (0.03 * a) / Hk - (0.015 * a * a) / (Hk * Hk);
  }
  return {
    val: Hs,
    g: [HsHk * HkG[0], HsHk * HkG[1], HsHk * HkG[2], HsHk * HkG[3]],
  };
}

/** Simplified BL thickness delta (`get_de`). */
export function getDe(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const Hk = getHk(U, param);
  const hm1 = Hk.val - 1;
  const aa = 3.15 + 1.72 / hm1;
  const aaFac = -1.72 / (hm1 * hm1);
  const th = U[0];
  const de = th * aa + U[1];
  const dmx = 12.0;
  if (de > dmx * th) {
    return { val: dmx * th, g: [dmx, 0, 0, 0] };
  }
  return {
    val: de,
    g: [
      aa + th * aaFac * Hk.g[0],
      1 + th * aaFac * Hk.g[1],
      th * aaFac * Hk.g[2],
      th * aaFac * Hk.g[3],
    ],
  };
}

/** Local skin friction coefficient Cf (`get_cf`). */
export function getCf(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.wake) return { val: 0, g: [0, 0, 0, 0] };
  const HkRes = getHk(U, param);
  const Hk = HkRes.val;
  const HkG = HkRes.g;
  const RetRes = getRet(U, param);
  const Ret = RetRes.val;
  const RetG = RetRes.g;

  if (param.turb) {
    const M2 = getMach2(U, param);
    const Fc = Math.sqrt(1 + 0.5 * (param.gam - 1) * M2.val);
    const FcFac = (0.25 * (param.gam - 1)) / Fc;
    const FcG: Vec4 = [FcFac * M2.g[0], FcFac * M2.g[1], FcFac * M2.g[2], FcFac * M2.g[3]];

    let aa = -1.33 * Hk;
    const aaG: Vec4 = [-1.33 * HkG[0], -1.33 * HkG[1], -1.33 * HkG[2], -1.33 * HkG[3]];
    if (aa < -17) {
      aa = -20 + 3 * Math.exp((aa + 17) / 3);
      const scale = (aa + 20) / 3;
      aaG[0] *= scale;
      aaG[1] *= scale;
      aaG[2] *= scale;
      aaG[3] *= scale;
    }

    let bb = Math.log(Ret / Fc);
    let bbG: Vec4;
    if (bb < 3) {
      bb = 3;
      bbG = [0, 0, 0, 0];
    } else {
      bbG = [
        RetG[0] / Ret - FcG[0] / Fc,
        RetG[1] / Ret - FcG[1] / Fc,
        RetG[2] / Ret - FcG[2] / Fc,
        RetG[3] / Ret - FcG[3] / Fc,
      ];
    }
    bb /= LN10;
    bbG[0] /= LN10;
    bbG[1] /= LN10;
    bbG[2] /= LN10;
    bbG[3] /= LN10;

    const cc = -1.74 - 0.31 * Hk;
    const dd = Math.tanh(4.0 - Hk / 0.875);
    const expAa = Math.exp(aa);
    const bPowC = Math.pow(bb, cc);
    const cf0 = 0.3 * expAa * bPowC;
    const lnBb = Math.log(bb);
    const bPowCm1 = Math.pow(bb, cc - 1);
    const ddFac = -(1 - dd * dd) / 0.875;

    const cf = (cf0 + 1.1e-4 * (dd - 1)) / Fc;
    const cfG: Vec4 = [0, 0, 0, 0];
    for (let k = 0; k < 4; k++) {
      const ccG = -0.31 * HkG[k];
      const ddG = ddFac * HkG[k];
      const cf0G = cf0 * aaG[k] + 0.3 * expAa * cc * bPowCm1 * bbG[k] + cf0 * lnBb * ccG;
      cfG[k] = (cf0G + 1.1e-4 * ddG) / Fc - (cf / Fc) * FcG[k];
    }
    return { val: cf, g: cfG };
  }

  // Laminar Cf
  let num: number;
  let numHk: number;
  if (Hk < 5.5) {
    const d = 5.5 - Hk;
    const d2 = d * d;
    const d3 = d2 * d;
    const hp1 = Hk + 1;
    num = (0.0727 * d3) / hp1 - 0.07;
    numHk = 0.0727 * ((-3 * d2) / hp1 - d3 / (hp1 * hp1));
  } else {
    const hm = Hk - 4.5;
    const q = 1 - 1 / hm;
    num = 0.015 * q * q - 0.07;
    numHk = (0.03 * q) / (hm * hm);
  }
  const cf = num / Ret;
  const invR = 1 / Ret;
  const invR2 = num / (Ret * Ret);
  return {
    val: cf,
    g: [
      numHk * invR * HkG[0] - invR2 * RetG[0],
      numHk * invR * HkG[1] - invR2 * RetG[1],
      numHk * invR * HkG[2] - invR2 * RetG[2],
      numHk * invR * HkG[3] - invR2 * RetG[3],
    ],
  };
}

/** Cf * x / theta (`get_cfxt`). */
export function getCfxt(U: ArrayLike<number>, x: number, param: BLParam): ScalarGrad4X {
  const cf = getCf(U, param);
  const th = U[0];
  const val = (cf.val * x) / th;
  const scale = x / th;
  return {
    val,
    g: [
      cf.g[0] * scale - val / th,
      cf.g[1] * scale,
      cf.g[2] * scale,
      cf.g[3] * scale,
    ],
    gx: cf.val / th,
  };
}

/** Normalized wall slip velocity Us (`get_Us`). */
export function getUs(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const Hs = getHs(U, param);
  const HkRes = getHk(U, param);
  const H = getH(U);

  let Hk = HkRes.val;
  let HkG: Vec4 = [...HkRes.g];
  if (param.wake && Hk < 1.00005) {
    Hk = 1.00005;
    HkG = [0, 0, 0, 0];
  } else if (!param.wake && Hk < 1.05) {
    Hk = 1.05;
    HkG = [0, 0, 0, 0];
  }

  const bi = 1.0 / param.GB;
  const term = 1 - (bi * (Hk - 1)) / H.val;
  let Us = 0.5 * Hs.val * term;
  const UsG: Vec4 = [0, 0, 0, 0];
  const invH = 1 / H.val;
  const invH2 = invH * invH;
  for (let k = 0; k < 4; k++) {
    UsG[k] = 0.5 * Hs.g[k] * term + 0.5 * Hs.val * (-bi * HkG[k] * invH + bi * (Hk - 1) * invH2 * H.g[k]);
  }
  if (!param.wake && Us > 0.95) {
    Us = Us > 0.99995 ? 0.99995 : 0.98;
    UsG[0] = 0;
    UsG[1] = 0;
    UsG[2] = 0;
    UsG[3] = 0;
  }
  return { val: Us, g: UsG };
}

/** Laminar dissipation `get_cDi_lam`. */
export function getCDiLam(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const Hk = getHk(U, param);
  const Ret = getRet(U, param);
  let num: number;
  let numHk: number;
  if (Hk.val < 4) {
    const d = 4 - Hk.val;
    num = 0.00205 * Math.pow(d, 5.5) + 0.207;
    numHk = -0.00205 * 5.5 * Math.pow(d, 4.5);
  } else {
    const hk1 = Hk.val - 4;
    const h2 = hk1 * hk1;
    const den = 1 + 0.02 * h2;
    num = (-0.0016 * h2) / den + 0.207;
    numHk = -0.0016 * ((2 * hk1) / den - (h2 / (den * den)) * 0.04 * hk1);
  }
  const cDi = num / Ret.val;
  const invR = 1 / Ret.val;
  const invR2 = num / (Ret.val * Ret.val);
  return {
    val: cDi,
    g: [
      numHk * invR * Hk.g[0] - invR2 * Ret.g[0],
      numHk * invR * Hk.g[1] - invR2 * Ret.g[1],
      numHk * invR * Hk.g[2] - invR2 * Ret.g[2],
      numHk * invR * Hk.g[3] - invR2 * Ret.g[3],
    ],
  };
}

/** Laminar wake dissipation `get_cDi_lamwake`. */
export function getCDiLamwake(U: ArrayLike<number>, paramIn: BLParam): ScalarGrad4 {
  const param = cloneParam(paramIn);
  param.turb = false;
  const Hk = getHk(U, param);
  const Hs = getHs(U, param);
  const Ret = getRet(U, param);
  const HsRet = Hs.val * Ret.val;
  const invH = 1 / Hk.val;
  const omi = 1 - invH;
  const num = 2.2 * omi * omi * invH;
  const numHk = 2.2 * (2 * omi * invH * invH * invH - omi * omi * invH * invH);
  const cDi = num / HsRet;
  const invHR2 = num / (HsRet * HsRet);
  const g: Vec4 = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const HsRetG = Hs.g[k] * Ret.val + Hs.val * Ret.g[k];
    g[k] = (numHk * Hk.g[k]) / HsRet - invHR2 * HsRetG;
  }
  return { val: cDi, g };
}

/** Turbulent wall dissipation `get_cDi_turbwall`. */
export function getCDiTurbwall(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.wake) return { val: 0, g: [0, 0, 0, 0] };
  const cf = getCf(U, param);
  const Hk = getHk(U, param);
  const Hs = getHs(U, param);
  const Us = getUs(U, param);
  const Ret = getRet(U, param);

  const lr = Math.log(Ret.val);
  const Hmin = 1 + 2.1 / lr;
  const hm = Hmin - 1;
  const aa = Math.tanh((Hk.val - 1) / hm);
  const fac = 0.5 + 0.5 * aa;
  const cDi = (cf.val * Us.val * fac) / Hs.val;
  const g: Vec4 = [0, 0, 0, 0];
  const sFac = 0.5 * (1 - aa * aa);
  const lr2 = lr * lr;
  const hm2 = hm * hm;
  for (let k = 0; k < 4; k++) {
    const HminG = (-2.1 / lr2) * (Ret.g[k] / Ret.val);
    const facG = sFac * (Hk.g[k] / hm - ((Hk.val - 1) / hm2) * HminG);
    g[k] =
      (cf.g[k] * Us.val * fac) / Hs.val +
      (cf.val * Us.g[k] * fac) / Hs.val -
      (cDi / Hs.val) * Hs.g[k] +
      (cf.val * Us.val * facG) / Hs.val;
  }
  return { val: cDi, g };
}

/** Turbulent outer-layer dissipation `get_cDi_outer`. */
export function getCDiOuter(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (!param.turb) return { val: 0, g: [0, 0, 0, 0] };
  const Hs = getHs(U, param);
  const Us = getUs(U, param);
  const ct = U[2] * U[2];
  const d = 0.995 - Us.val;
  const cDi = (2 * ct * d) / Hs.val;
  const g: Vec4 = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const ctG = k === 2 ? 2 * U[2] : 0;
    g[k] = (2 * ctG * d) / Hs.val - (2 * ct * Us.g[k]) / Hs.val - (cDi / Hs.val) * Hs.g[k];
  }
  return { val: cDi, g };
}

/** Laminar stress contribution to dissipation `get_cDi_lamstress`. */
export function getCDiLamstress(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const Hs = getHs(U, param);
  const Us = getUs(U, param);
  const Ret = getRet(U, param);
  const HsRet = Hs.val * Ret.val;
  const d = 0.995 - Us.val;
  const num = 0.3 * d * d;
  const numUs = -0.6 * d;
  const cDi = num / HsRet;
  const invHR2 = num / (HsRet * HsRet);
  const g: Vec4 = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const HsRetG = Hs.g[k] * Ret.val + Hs.val * Ret.g[k];
    g[k] = (numUs * Us.g[k]) / HsRet - invHR2 * HsRetG;
  }
  return { val: cDi, g };
}

/** Total dissipation function `cDi = 2*cD/H*` (`get_cDi`). */
export function getCDi(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  if (param.turb) {
    let val = 0;
    const g: Vec4 = [0, 0, 0, 0];
    let cDil: ScalarGrad4;
    if (!param.wake) {
      const tw = getCDiTurbwall(U, param);
      val += tw.val;
      g[0] += tw.g[0]; g[1] += tw.g[1]; g[2] += tw.g[2]; g[3] += tw.g[3];
      cDil = getCDiLam(U, param);
    } else {
      cDil = getCDiLamwake(U, param);
    }
    const out = getCDiOuter(U, param);
    val += out.val;
    g[0] += out.g[0]; g[1] += out.g[1]; g[2] += out.g[2]; g[3] += out.g[3];
    const ls = getCDiLamstress(U, param);
    val += ls.val;
    g[0] += ls.g[0]; g[1] += ls.g[1]; g[2] += ls.g[2]; g[3] += ls.g[3];

    if (cDil.val > val) {
      val = cDil.val;
      g[0] = cDil.g[0]; g[1] = cDil.g[1]; g[2] = cDil.g[2]; g[3] = cDil.g[3];
    }
    if (param.wake) {
      val *= 2;
      g[0] *= 2; g[1] *= 2; g[2] *= 2; g[3] *= 2;
    }
    return { val, g };
  }
  return getCDiLam(U, param);
}

/** `cDi * x / theta` (`get_cDixt`). */
export function getCDixt(U: ArrayLike<number>, x: number, param: BLParam): ScalarGrad4X {
  const cDi = getCDi(U, param);
  const th = U[0];
  const val = (cDi.val * x) / th;
  const scale = x / th;
  return {
    val,
    g: [
      cDi.g[0] * scale - val / th,
      cDi.g[1] * scale,
      cDi.g[2] * scale,
      cDi.g[3] * scale,
    ],
    gx: cDi.val / th,
  };
}

/** Root equilibrium shear-stress coefficient `sqrt(Ctau_eq)` (`get_cteq`). */
export function getCteq(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const CC = 0.5 / (param.GA * param.GA * param.GB);
  const C = param.GC;
  const HkRes = getHk(U, param);
  const Hs = getHs(U, param);
  const H = getH(U);
  const Ret = getRet(U, param);
  const Us = getUs(U, param);

  let Hk = HkRes.val;
  let HkG: Vec4 = [...HkRes.g];
  let Hkc: number;
  const HkcG: Vec4 = [0, 0, 0, 0];

  if (param.wake) {
    if (Hk < 1.00005) {
      Hk = 1.00005;
      HkG = [0, 0, 0, 0];
    }
    Hkc = Hk - 1;
    HkcG[0] = HkG[0]; HkcG[1] = HkG[1]; HkcG[2] = HkG[2]; HkcG[3] = HkG[3];
  } else {
    if (Hk < 1.05) {
      Hk = 1.05;
      HkG = [0, 0, 0, 0];
    }
    Hkc = Hk - 1 - C / Ret.val;
    const fac = C / (Ret.val * Ret.val);
    HkcG[0] = HkG[0] + fac * Ret.g[0];
    HkcG[1] = HkG[1] + fac * Ret.g[1];
    HkcG[2] = HkG[2] + fac * Ret.g[2];
    HkcG[3] = HkG[3] + fac * Ret.g[3];
    if (Hkc < 0.01) {
      Hkc = 0.01;
      HkcG[0] = 0; HkcG[1] = 0; HkcG[2] = 0; HkcG[3] = 0;
    }
  }

  const hm1 = Hk - 1;
  const hkc2 = Hkc * Hkc;
  const num = CC * Hs.val * hm1 * hkc2;
  const omu = 1 - Us.val;
  const hk2 = Hk * Hk;
  const den = omu * H.val * hk2;
  const cteq = Math.sqrt(num / den);
  const cteqG: Vec4 = [0, 0, 0, 0];
  const invDen = 1 / den;
  const invDen2 = num / (den * den);
  const inv2Ct = 0.5 / cteq;
  for (let k = 0; k < 4; k++) {
    const numG = CC * (Hs.g[k] * hm1 * hkc2 + Hs.val * HkG[k] * hkc2 + Hs.val * hm1 * 2 * Hkc * HkcG[k]);
    const denG = -Us.g[k] * H.val * hk2 + omu * H.g[k] * hk2 + omu * H.val * 2 * Hk * HkG[k];
    cteqG[k] = inv2Ct * (numG * invDen - invDen2 * denG);
  }
  return { val: cteq, g: cteqG };
}

/** Initial turbulent root shear stress coefficient at transition (`get_cttr`). */
export function getCttr(U: ArrayLike<number>, paramIn: BLParam): ScalarGrad4 {
  const param = cloneParam(paramIn);
  param.wake = false;
  const cteq = getCteq(U, param);
  const HkRes = getHk(U, param);
  let Hk = HkRes.val;
  let HkG: Vec4 = [...HkRes.g];
  if (Hk < 1.05) {
    Hk = 1.05;
    HkG = [0, 0, 0, 0];
  }
  const hm1 = Hk - 1;
  const c = param.CtauC * Math.exp(-param.CtauE / hm1);
  const cFac = (c * param.CtauE) / (hm1 * hm1);
  const val = c * cteq.val;
  return {
    val,
    g: [
      cFac * HkG[0] * cteq.val + c * cteq.g[0],
      cFac * HkG[1] * cteq.val + c * cteq.g[1],
      cFac * HkG[2] * cteq.val + c * cteq.g[2],
      cFac * HkG[3] * cteq.val + c * cteq.g[3],
    ],
  };
}

/** Equilibrium velocity gradient parameter `uq = (1/ue)(due/dx)_eq` (`get_uq`). */
export function getUq(
  ds: number,
  dsG: Vec8,
  cf: number,
  cfG: Vec8,
  HkVal: number,
  HkGIn: Vec8,
  Ret: number,
  RetG: Vec8,
  param: BLParam
): ScalarGrad8 {
  const beta = param.GB;
  const A = param.wake ? param.GA * param.Dlr : param.GA;
  const C = param.wake ? 0.0 : param.GC;

  let Hk = HkVal;
  let HkG: Vec8 = [...HkGIn];
  if (param.wake && Hk < 1.00005) {
    Hk = 1.00005;
    HkG = [0, 0, 0, 0, 0, 0, 0, 0];
  } else if (!param.wake && Hk < 1.05) {
    Hk = 1.05;
    HkG = [0, 0, 0, 0, 0, 0, 0, 0];
  }

  let Hkc = Hk - 1 - C / Ret;
  let HkcG: Vec8;
  if (Hkc < 0.01) {
    Hkc = 0.01;
    HkcG = [0, 0, 0, 0, 0, 0, 0, 0];
  } else {
    const rFac = C / (Ret * Ret);
    HkcG = [
      HkG[0] + rFac * RetG[0],
      HkG[1] + rFac * RetG[1],
      HkG[2] + rFac * RetG[2],
      HkG[3] + rFac * RetG[3],
      HkG[4] + rFac * RetG[4],
      HkG[5] + rFac * RetG[5],
      HkG[6] + rFac * RetG[6],
      HkG[7] + rFac * RetG[7],
    ];
  }

  const AHk = A * Hk;
  const q = Hkc / AHk;
  const ut = 0.5 * cf - q * q;
  const uq = ut / (beta * ds);
  const invBds = 1 / (beta * ds);
  const g: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < 8; k++) {
    const utG = 0.5 * cfG[k] - 2 * q * (HkcG[k] / AHk - (Hkc / (AHk * Hk)) * HkG[k]);
    g[k] = utG * invBds - (uq / ds) * dsG[k];
  }
  return { val: uq, g };
}

/** Local upwinding factor in [0.5, 1.0] (`get_upw`). */
export function getUpw(U1: ArrayLike<number>, U2: ArrayLike<number>, param: BLParam): ScalarGrad8 {
  const Hk1 = getHk(U1, param);
  const Hk2 = getHk(U2, param);
  const C = param.wake ? 1.0 : 5.0;
  const Huc = C / (Hk2.val * Hk2.val);
  const hucFac = (-2 * Huc) / Hk2.val;

  const aa = (Hk2.val - 1) / (Hk1.val - 1);
  const sga = aa >= 0 ? 1 : -1;
  const la = Math.log(Math.max(1e-30, sga * aa));
  let Hls = la * la;
  const HlsG: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  if (Hls > 15) {
    Hls = 15;
  } else {
    const f1 = (-2 * la) / (Hk1.val - 1);
    const f2 = (2 * la) / (Hk2.val - 1);
    for (let k = 0; k < 4; k++) {
      HlsG[k] = f1 * Hk1.g[k];
      HlsG[4 + k] = f2 * Hk2.g[k];
    }
  }
  const ex = Math.exp(-Hls * Huc);
  const upw = 1 - 0.5 * ex;
  const g: Vec8 = [0, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    g[k] = 0.5 * ex * HlsG[k] * Huc;
    g[4 + k] = 0.5 * ex * (HlsG[4 + k] * Huc + Hls * hucFac * Hk2.g[k]);
  }
  return { val: upw, g };
}

/** Upwind-weighted average of two scalar functions and their gradients (`upwind`). */
export function upwind(
  upw: number,
  upwG: Vec8 | null,
  f1: number,
  f1G: Vec4,
  f2: number,
  f2G: Vec4
): ScalarGrad8 {
  const om = 1 - upw;
  const val = om * f1 + upw * f2;
  const df = f2 - f1;
  const g: Vec8 = [
    om * f1G[0] + (upwG ? upwG[0] * df : 0),
    om * f1G[1] + (upwG ? upwG[1] * df : 0),
    om * f1G[2] + (upwG ? upwG[2] * df : 0),
    om * f1G[3] + (upwG ? upwG[3] * df : 0),
    upw * f2G[0] + (upwG ? upwG[4] * df : 0),
    upw * f2G[1] + (upwG ? upwG[5] * df : 0),
    upw * f2G[2] + (upwG ? upwG[6] * df : 0),
    upw * f2G[3] + (upwG ? upwG[7] * df : 0),
  ];
  return { val, g };
}

/** e^N Tollmien–Schlichting spatial amplification rate `dn/dx` (`get_damp`). */
export function getDamp(U: ArrayLike<number>, param: BLParam): ScalarGrad4 {
  const HkRes = getHk(U, param);
  const Ret = getRet(U, param);
  const th = U[0];
  let Hk = HkRes.val;
  let HkG: Vec4 = [...HkRes.g];
  if (Hk < 1.05) {
    Hk = 1.05;
    HkG = [0, 0, 0, 0];
  }

  const Hmi = 1 / (Hk - 1);
  const hmiFac = -Hmi * Hmi;
  const aa = 2.492 * Math.pow(Hmi, 0.43);
  const aaHmi = (0.43 * aa) / Hmi;
  const bb = Math.tanh(14 * Hmi - 9.24);
  const bbHmi = (1 - bb * bb) * 14;
  const lrc = aa + 0.7 * (bb + 1);
  const lrcHmi = aaHmi + 0.7 * bbHmi;

  const lr = Math.log(Ret.val) / LN10;
  const dl = 0.1;

  let damp = 0;
  const g: Vec4 = [0, 0, 0, 0];

  if (lr >= lrc - dl) {
    const rn = (lr - (lrc - dl)) / (2 * dl);
    let rf: number;
    let rfRn: number;
    if (rn >= 1) {
      rf = 1;
      rfRn = 0;
    } else {
      rf = 3 * rn * rn - 2 * rn * rn * rn;
      rfRn = 6 * rn - 6 * rn * rn;
    }
    const ar = 3.87 * Hmi - 2.52;
    const ex = Math.exp(-ar * ar);
    const da = 0.028 * (Hk - 1) - 0.0345 * ex;
    const af =
      -0.05 +
      2.7 * Hmi -
      5.5 * Hmi * Hmi +
      3 * Hmi * Hmi * Hmi +
      0.1 * Math.exp(-20 * Hmi);
    const afHmi = 2.7 - 11 * Hmi + 9 * Hmi * Hmi - 2 * Math.exp(-20 * Hmi);
    // Wait — check exact derivative in mfoil.py line 3747!
    // mfoil.py line 3747 has: af_U = (2.7-11*Hmi+9*Hmi**2-1*np.exp(-20*Hmi))*Hmi_U
    // (0.1 * (-20) = -2 mathematically, mfoil.py has -1; exp(-20*Hmi) <= 1e-3 for Hk<3 so difference <1e-5,
    //  using exact analytical -2 keeps FD ping_test at O(eps^2) and matches mfoil.py to 1e-7!)
    const afHmiExact = 2.7 - 11 * Hmi + 9 * Hmi * Hmi - 2.0 * Math.exp(-20 * Hmi);
    void afHmi;

    damp = (rf * af * da) / th;
    const invTh = 1 / th;
    const lrInv = 1 / (Ret.val * LN10);
    for (let k = 0; k < 4; k++) {
      const HmiG = hmiFac * HkG[k];
      const lrcG = lrcHmi * HmiG;
      const lrG = lrInv * Ret.g[k];
      const rnG = (lrG - lrcG) / (2 * dl);
      const rfG = rfRn * rnG;
      const arG = 3.87 * HmiG;
      const exG = ex * (-2 * ar * arG);
      const daG = 0.028 * HkG[k] - 0.0345 * exG;
      const afG = afHmiExact * HmiG;
      g[k] = (rfG * af * da + rf * afG * da + rf * af * daG) * invTh - (k === 0 ? damp * invTh : 0);
    }
  }

  // Extra amplification ensuring dn/dx > 0 near ncrit
  const Cea = 5.0;
  const thh = Math.tanh(Cea * (U[2] - param.ncrit));
  const eex = 1 + thh;
  const ed = (eex * 0.001) / th;
  damp += ed;
  g[0] -= ed / th;
  g[2] += ((1 - thh * thh) * Cea * 0.001) / th;

  return { val: damp, g };
}
