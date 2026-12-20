import assert from 'node:assert/strict';
import test from 'node:test';
import {
  residualStation,
  residualTransition,
  stagnationState,
} from '../src/lib/simulations/airfoil/blSystem.ts';
import {
  createDefaultParam,
  getCDi,
  getCf,
  getCteq,
  getCttr,
  getDamp,
  getDe,
  getHk,
  getHs,
  getHss,
  getRet,
  getUpw,
  getUs,
  initThermo,
  type Vec4,
} from '../src/lib/simulations/airfoil/closures.ts';

function checkScalarGrad(
  name: string,
  fn: (U: Vec4) => { val: number; g: Vec4 },
  U0: Vec4,
  relStep = 1e-6,
  tol = 1e-4
) {
  const base = fn(U0);
  for (let k = 0; k < 4; k++) {
    const h = Math.max(Math.abs(U0[k]) * relStep, relStep * 1e-3);
    const Up: Vec4 = [...U0];
    const Um: Vec4 = [...U0];
    Up[k] += h;
    Um[k] -= h;
    const fp = fn(Up).val;
    const fm = fn(Um).val;
    const fd = (fp - fm) / (2 * h);
    const err = Math.abs(fd - base.g[k]);
    const scale = Math.max(1.0, Math.abs(fd), Math.abs(base.g[k]));
    assert.ok(
      err / scale < tol,
      `${name} d/dU[${k}] mismatch: analytic=${base.g[k].toExponential(6)}, fd=${fd.toExponential(6)}, relErr=${(err / scale).toExponential(2)}`
    );
  }
}

test('BL closure analytical Jacobians match central finite differences', () => {
  const pLam = createDefaultParam();
  initThermo(pLam, 1.0, 1.0, 1.0, 4e5, 0.2);
  pLam.turb = false;
  pLam.wake = false;

  const pTurb = createDefaultParam();
  initThermo(pTurb, 1.0, 1.0, 1.0, 6e5, 0.25);
  pTurb.turb = true;
  pTurb.wake = false;

  const ULam: Vec4 = [0.00045, 0.00118, 4.2, 1.18];
  const UTurb: Vec4 = [0.0021, 0.0033, 0.055, 1.05];

  checkScalarGrad('lam Hk', (U) => getHk(U, pLam), ULam);
  checkScalarGrad('lam Hs', (U) => getHs(U, pLam), ULam);
  checkScalarGrad('lam Hss', (U) => getHss(U, pLam), ULam);
  checkScalarGrad('lam Ret', (U) => getRet(U, pLam), ULam);
  checkScalarGrad('lam Cf', (U) => getCf(U, pLam), ULam);
  checkScalarGrad('lam cDi', (U) => getCDi(U, pLam), ULam);
  checkScalarGrad('lam damp', (U) => getDamp(U, pLam), ULam);

  checkScalarGrad('turb Hk', (U) => getHk(U, pTurb), UTurb);
  checkScalarGrad('turb Hs', (U) => getHs(U, pTurb), UTurb);
  checkScalarGrad('turb Hss', (U) => getHss(U, pTurb), UTurb);
  checkScalarGrad('turb de', (U) => getDe(U, pTurb), UTurb);
  checkScalarGrad('turb Us', (U) => getUs(U, pTurb), UTurb);
  checkScalarGrad('turb Cf', (U) => getCf(U, pTurb), UTurb);
  checkScalarGrad('turb cDi', (U) => getCDi(U, pTurb), UTurb);
  checkScalarGrad('turb cteq', (U) => getCteq(U, pTurb), UTurb);
  checkScalarGrad('turb cttr', (U) => getCttr(U, pTurb), UTurb);

  // getUpw
  const U1: Vec4 = [0.0018, 0.0027, 0.05, 1.12];
  const U2: Vec4 = [0.0022, 0.0035, 0.058, 1.05];
  const upw0 = getUpw(U1, U2, pTurb);
  for (let k = 0; k < 8; k++) {
    const is1 = k < 4;
    const idx = k % 4;
    const base = is1 ? U1[idx] : U2[idx];
    const h = Math.max(Math.abs(base) * 1e-6, 1e-9);
    const a1: Vec4 = [...U1];
    const a2: Vec4 = [...U2];
    const b1: Vec4 = [...U1];
    const b2: Vec4 = [...U2];
    if (is1) { a1[idx] += h; b1[idx] -= h; }
    else { a2[idx] += h; b2[idx] -= h; }
    const fd = (getUpw(a1, a2, pTurb).val - getUpw(b1, b2, pTurb).val) / (2 * h);
    const err = Math.abs(fd - upw0.g[k]);
    assert.ok(err < 1e-3 * Math.max(1, Math.abs(fd)), `upw g[${k}] mismatch: ${upw0.g[k]} vs ${fd}`);
  }
});

test('residualStation, stagnationState, and residualTransition Jacobians match FD', () => {
  const p = createDefaultParam();
  initThermo(p, 1.0, 1.0, 1.0, 5e5, 0.15);
  p.turb = true;
  p.wake = false;

  const U1: Vec4 = [0.0016, 0.0025, 0.048, 1.15];
  const U2: Vec4 = [0.0019, 0.0031, 0.056, 1.08];
  const x1 = 0.42;
  const x2 = 0.46;
  const res = residualStation(p, x1, x2, U1, U2, 0, 0);

  for (let k = 0; k < 8; k++) {
    const is1 = k < 4;
    const idx = k % 4;
    const base = is1 ? U1[idx] : U2[idx];
    const h = Math.max(Math.abs(base) * 1e-6, 1e-9);
    const a1: Vec4 = [...U1]; const a2: Vec4 = [...U2];
    const b1: Vec4 = [...U1]; const b2: Vec4 = [...U2];
    if (is1) { a1[idx] += h; b1[idx] -= h; }
    else { a2[idx] += h; b2[idx] -= h; }
    const rp = residualStation(p, x1, x2, a1, a2, 0, 0).R;
    const rm = residualStation(p, x1, x2, b1, b2, 0, 0).R;
    for (let r = 0; r < 3; r++) {
      const fd = (rp[r] - rm[r]) / (2 * h);
      const an = res.RU[r * 8 + k];
      const scale = Math.max(1.0, Math.abs(fd), Math.abs(an));
      assert.ok(
        Math.abs(fd - an) / scale < 1e-4,
        `residualStation RU[${r},${k}] mismatch: ${an} vs ${fd}`
      );
    }
  }

  // Rx check
  const hx = 1e-6;
  for (let side = 0; side < 2; side++) {
    const rp = residualStation(p, side === 0 ? x1 + hx : x1, side === 1 ? x2 + hx : x2, U1, U2, 0, 0).R;
    const rm = residualStation(p, side === 0 ? x1 - hx : x1, side === 1 ? x2 - hx : x2, U1, U2, 0, 0).R;
    for (let r = 0; r < 3; r++) {
      const fd = (rp[r] - rm[r]) / (2 * hx);
      const an = res.Rx[r * 2 + side];
      const scale = Math.max(1.0, Math.abs(fd), Math.abs(an));
      assert.ok(
        Math.abs(fd - an) / scale < 1e-4,
        `residualStation Rx[${r},${side}] mismatch: ${an} vs ${fd}`
      );
    }
  }

  // stagnationState check
  const Us1: Vec4 = [0.00018, 0.00040, 0.0, 0.35];
  const Us2: Vec4 = [0.00021, 0.00047, 0.0, 0.62];
  const st = stagnationState(Us1, Us2, 0.012, 0.025);
  for (let side = 0; side < 2; side++) {
    const h = 1e-6;
    const sp = stagnationState(Us1, Us2, side === 0 ? 0.012 + h : 0.012, side === 1 ? 0.025 + h : 0.025);
    const sm = stagnationState(Us1, Us2, side === 0 ? 0.012 - h : 0.012, side === 1 ? 0.025 - h : 0.025);
    for (let r = 0; r < 4; r++) {
      const fd = (sp.Ust[r] - sm.Ust[r]) / (2 * h);
      const an = st.UstX[r * 2 + side];
      assert.ok(Math.abs(fd - an) < 1e-4 * Math.max(1, Math.abs(fd)), `stagnation UstX[${r},${side}] mismatch`);
    }
  }

  // residualTransition forced-trip Jacobian check
  const pTr = createDefaultParam();
  initThermo(pTr, 1.0, 1.0, 1.0, 3e5, 0.1);
  const Ut1: Vec4 = [0.00055, 0.00145, 7.8, 1.25];
  const Ut2: Vec4 = [0.00072, 0.00155, 0.06, 1.21];
  const rtr = residualTransition(pTr, 0.45, 0.49, Ut1, Ut2, 0, 0, 0.47);
  for (let k = 0; k < 8; k++) {
    const is1 = k < 4;
    const idx = k % 4;
    const base = is1 ? Ut1[idx] : Ut2[idx];
    const h = Math.max(Math.abs(base) * 1e-6, 1e-9);
    const a1: Vec4 = [...Ut1]; const a2: Vec4 = [...Ut2];
    const b1: Vec4 = [...Ut1]; const b2: Vec4 = [...Ut2];
    if (is1) { a1[idx] += h; b1[idx] -= h; }
    else { a2[idx] += h; b2[idx] -= h; }
    const rp = residualTransition(pTr, 0.45, 0.49, a1, a2, 0, 0, 0.47).R;
    const rm = residualTransition(pTr, 0.45, 0.49, b1, b2, 0, 0, 0.47).R;
    for (let r = 0; r < 3; r++) {
      const fd = (rp[r] - rm[r]) / (2 * h);
      const an = rtr.RU[r * 8 + k];
      const scale = Math.max(1.0, Math.abs(fd), Math.abs(an));
      assert.ok(
        Math.abs(fd - an) / scale < 1e-3,
        `residualTransition(forced) RU[${r},${k}] mismatch: ${an} vs ${fd}`
      );
    }
  }
});
