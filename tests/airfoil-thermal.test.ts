import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  createAirProperties,
  solveAirfoil,
  solveAirfoilThermalBL,
  solveFalknerSkanThermalExact,
  solveThermalSurface,
  type AirfoilSolveInput,
  type ThermalBC,
  type ThermalSummary,
} from '../src/lib/simulations/airfoil/index.ts';

interface ThermalValidationSummary {
  blasius: Array<{
    beta: number;
    Pr: number;
    thermal_bc: ThermalBC;
    nu_num: number;
    nu_exact: number;
    rel_err: number;
    energy_err: number;
  }>;
  falkner_skan: Array<{
    beta: number;
    Pr: number;
    thermal_bc: ThermalBC;
    nu_num: number;
    nu_exact: number;
    rel_err: number;
    energy_err: number;
  }>;
  turbulent_flat_plate: Record<
    ThermalBC,
    {
      mean_rel_err_kc: number;
      mean_rel_err_rc: number;
      St_end: number;
      St_rc_end: number;
      energy_err: number;
    }
  >;
  naca0012_symmetry: Record<
    ThermalBC,
    {
      max_dh: number;
      max_dT_wall: number;
      Q_total_W_per_m: number;
      h_mean_W_m2K: number;
      energy_err_upper: number;
      energy_trapz_err_upper: number;
    }
  >;
  naca4412_nominal: {
    const_temp: ThermalSummary;
    const_flux: ThermalSummary;
    warnings: string[];
  };
  clark_y: {
    const_temp: ThermalSummary;
    const_flux: ThermalSummary;
  };
  grid_convergence_naca4412: Array<{
    n_eta: number;
    Q_total_W_per_m: number;
    q_rel_diff_pct: number;
  }>;
}

const __dirname = dirname(fileURLToPath(import.meta.url));
const summaryPath = join(__dirname, 'fixtures', 'thermal_validation_summary.json');
const golden = JSON.parse(readFileSync(summaryPath, 'utf-8')) as ThermalValidationSummary;

const aeroCasesPath = join(__dirname, 'fixtures', 'validation_cases.json');
const aeroCases = JSON.parse(readFileSync(aeroCasesPath, 'utf-8')) as {
  cases: Array<{ id: string; input: AirfoilSolveInput }>;
};

function interp1(xq: number, xp: Float64Array, fp: Float64Array, leftVal: number, rightVal: number): number {
  const n = xp.length;
  if (xq <= xp[0]) return leftVal;
  if (xq >= xp[n - 1]) return rightVal;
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

function runFalknerSkanMarch(beta: number, Pr: number, thermal_bc: ThermalBC, n_eta = 160, n_s = 120) {
  const fluid = createAirProperties({ T_inf: 300.0, P_inf: 101325.0, Pr });
  const m = beta / (2.0 - beta);
  const L = 1.0;
  const U_ref = 10.0;
  const s0 = 0.05;
  const s = new Float64Array(n_s);
  const y = new Float64Array(n_s);
  const ue = new Float64Array(n_s);
  const ds = new Float64Array(n_s);
  const th = new Float64Array(n_s);
  const cf = new Float64Array(n_s);
  const hk = new Float64Array(n_s);
  const turb = new Uint8Array(n_s);

  const exact = solveFalknerSkanThermalExact(beta, Pr, thermal_bc);
  const ell = new Float64Array(n_s);
  for (let i = 0; i < n_s; i++) {
    const si = s0 + (i / (n_s - 1)) * (L - s0);
    s[i] = si;
    y[i] = 0;
    const u = U_ref * Math.pow(si / L, m);
    ue[i] = u;
    const e = Math.sqrt(((2.0 - beta) * fluid.nu * si) / u);
    ell[i] = e;
    th[i] = exact.mom * e;
    ds[i] = exact.disp * e;
    cf[i] = (2.0 * exact.fdd0) / Math.sqrt((2.0 - beta) * ((u * si) / fluid.nu));
    hk[i] = exact.H;
    turb[i] = 0;
  }

  const res = solveThermalSurface({
    s,
    x: s,
    y,
    ue,
    delta_star: ds,
    theta: th,
    cf,
    hk,
    turb,
    fluid,
    thermal_bc,
    T_wall: 320.0,
    q_wall: 500.0,
    n_eta,
    substeps: 1,
    is_upper: true,
    initial_profile: {
      eta_th: exact.eta_th,
      theta: exact.theta,
      thetad0: exact.thetad0,
      scale: ell[0],
    },
  });

  const last = res.n_s - 1;
  const nuNum = res.Nu_s[last] / Math.sqrt(res.Re_s[last]);
  const nuExact = exact.nu_coeff;
  const relErr = Math.abs(nuNum - nuExact) / nuExact;

  const off = last * res.n_eta;
  const dTw = res.T_wall[last] - fluid.T_inf;
  let sqErr = 0;
  for (let j = 0; j < res.n_eta; j++) {
    const thNum = (res.T[off + j] - fluid.T_inf) / dTw;
    const thEx = interp1(res.n[off + j] / ell[last], exact.eta_th, exact.theta, 1.0, 0.0);
    const d = thNum - thEx;
    sqErr += d * d;
  }
  const fieldRmse = Math.sqrt(sqErr / res.n_eta);
  return {
    nuNum,
    nuExact,
    relErr,
    fieldRmse,
    energyErr: res.energy_balance_rel_err,
  };
}

function runTurbulentFlatPlate(thermal_bc: ThermalBC, n_eta = 180) {
  const fluid = createAirProperties({ T_inf: 300.0, P_inf: 101325.0 });
  const L = 1.0;
  const ReL = 1.0e7;
  const UInf = (ReL * fluid.nu) / L;
  const nS = 160;
  const s = new Float64Array(nS);
  const y = new Float64Array(nS);
  const ue = new Float64Array(nS);
  const cf = new Float64Array(nS);
  const th = new Float64Array(nS);
  const ds = new Float64Array(nS);
  const hk = new Float64Array(nS);
  const turb = new Uint8Array(nS);

  const sStart = 0.02;
  const ratio = Math.pow(L / sStart, 1 / (nS - 1));
  for (let i = 0; i < nS; i++) {
    const si = sStart * Math.pow(ratio, i);
    const rex = (UInf * si) / fluid.nu;
    s[i] = si;
    y[i] = 0;
    ue[i] = UInf;
    cf[i] = 0.0592 * Math.pow(rex, -0.2);
    th[i] = 0.036 * si * Math.pow(rex, -0.2);
    ds[i] = (9 / 7) * th[i];
    hk[i] = 9 / 7;
    turb[i] = 1;
  }

  const icExact = solveFalknerSkanThermalExact(0.0, fluid.Pr, thermal_bc);
  const res = solveThermalSurface({
    s,
    x: s,
    y,
    ue,
    delta_star: ds,
    theta: th,
    cf,
    hk,
    turb,
    fluid,
    thermal_bc,
    T_wall: 320.0,
    q_wall: 1500.0,
    n_eta,
    substeps: 1,
    is_upper: true,
    initial_profile: {
      eta_th: icExact.eta_th,
      theta: icExact.theta,
      thetad0: icExact.thetad0,
      scale: th[0] * 0.15,
    },
  });

  const kcConst = thermal_bc === 'const_temp' ? 0.0287 : 0.0300;
  let sumKc = 0;
  let sumRc = 0;
  let count = 0;
  for (let i = 0; i < res.n_s; i++) {
    if (res.s[i] < 0.4) continue;
    const stKc = kcConst * Math.pow(res.Re_s[i], -0.2) * Math.pow(fluid.Pr, -0.4);
    const stRc = 0.5 * res.Cf[i] * Math.pow(fluid.Pr, -2 / 3);
    sumKc += Math.abs(res.St[i] - stKc) / stKc;
    sumRc += Math.abs(res.St[i] - stRc) / stRc;
    count++;
  }
  return {
    meanRelErrKc: sumKc / count,
    meanRelErrRc: sumRc / count,
    energyErr: res.energy_balance_rel_err,
    StEnd: res.St[res.n_s - 1],
  };
}

function assertRelClose(got: number, ref: number, relTol: number, label: string) {
  const denom = Math.max(Math.abs(ref), 1e-12);
  const rel = Math.abs(got - ref) / denom;
  assert.ok(rel < relTol, `${label}: got=${got}, ref=${ref}, relErr=${(rel * 100).toFixed(4)}%`);
}

test('Thermal BL 1: Blasius flat plate (const_temp & const_flux, Pr sweep)', () => {
  for (const bc of ['const_temp', 'const_flux'] as const) {
    for (const pr of [0.1, 0.708, 1.0, 10.0]) {
      const r = runFalknerSkanMarch(0.0, pr, bc);
      const ref = golden.blasius.find((g) => g.thermal_bc === bc && g.Pr === pr);
      assert.ok(ref, `Missing golden Blasius entry for ${bc} Pr=${pr}`);
      console.log(
        `  [Blasius ${bc} Pr=${pr}] Nu/sqrtRe=${r.nuNum.toFixed(5)} (exact=${r.nuExact.toFixed(5)}, err=${(100 * r.relErr).toFixed(3)}%), E_err=${r.energyErr.toExponential(2)}`
      );
      assert.ok(r.relErr < 0.005, `Blasius ${bc} Pr=${pr}: rel_err=${r.relErr}`);
      assert.ok(r.energyErr < 1e-11, `Blasius ${bc} Pr=${pr}: energy_err=${r.energyErr}`);
      assertRelClose(r.nuExact, ref.nu_exact, 1e-4, `Blasius exact ${bc} Pr=${pr}`);
      assertRelClose(r.nuNum, ref.nu_num, 5e-3, `Blasius num ${bc} Pr=${pr}`);
    }
  }
});

test('Thermal BL 2: Falkner–Skan wedge flows (beta = -0.15, 0.0, 0.4, 1.0)', () => {
  for (const bc of ['const_temp', 'const_flux'] as const) {
    for (const beta of [-0.15, 0.0, 0.4, 1.0]) {
      const r = runFalknerSkanMarch(beta, 0.708, bc);
      const ref = golden.falkner_skan.find((g) => g.thermal_bc === bc && g.beta === beta);
      assert.ok(ref, `Missing golden Falkner-Skan entry for ${bc} beta=${beta}`);
      console.log(
        `  [FS ${bc} beta=${beta}] Nu/sqrtRe=${r.nuNum.toFixed(5)} (exact=${r.nuExact.toFixed(5)}, err=${(100 * r.relErr).toFixed(3)}%), E_err=${r.energyErr.toExponential(2)}`
      );
      assert.ok(r.relErr < 0.005, `FS ${bc} beta=${beta}: rel_err=${r.relErr}`);
      assert.ok(r.energyErr < 1e-11, `FS ${bc} beta=${beta}: energy_err=${r.energyErr}`);
      assertRelClose(r.nuExact, ref.nu_exact, 1e-4, `FS exact ${bc} beta=${beta}`);
      assertRelClose(r.nuNum, ref.nu_num, 5e-3, `FS num ${bc} beta=${beta}`);
    }
  }
});

test('Thermal BL 3: Turbulent flat plate (Re_L = 1e7, Pr = 0.708)', () => {
  for (const bc of ['const_temp', 'const_flux'] as const) {
    const r = runTurbulentFlatPlate(bc);
    const ref = golden.turbulent_flat_plate[bc];
    console.log(
      `  [Turb ${bc}] St_end=${r.StEnd.toExponential(4)}, RC_err=${(100 * r.meanRelErrRc).toFixed(2)}%, KC_err=${(100 * r.meanRelErrKc).toFixed(2)}%, E_err=${r.energyErr.toExponential(2)}`
    );
    assert.ok(r.meanRelErrRc < 0.06, `Turb ${bc}: RC err=${r.meanRelErrRc}`);
    assert.ok(r.meanRelErrKc < 0.12, `Turb ${bc}: KC err=${r.meanRelErrKc}`);
    assert.ok(r.energyErr < 1e-11, `Turb ${bc}: energy_err=${r.energyErr}`);
    assertRelClose(r.StEnd, ref.St_end, 0.01, `Turb ${bc} St_end`);
  }
});

test('Thermal BL 4: NACA 0012 exact upper/lower symmetry (alpha = 0 deg, Re = 1e6)', () => {
  const aero = solveAirfoil({
    airfoil: { type: 'naca', code: '0012' },
    alpha_deg: 0.0,
    Re: 1.0e6,
    Ma: 0.0,
    npanel: 199,
  });
  assert.equal(aero.converged, true);

  for (const bc of ['const_temp', 'const_flux'] as const) {
    const res = solveAirfoilThermalBL(aero, {
      Re: 1.0e6,
      thermal_bc: bc,
      T_wall: 320.0,
      q_wall: 500.0,
    });
    const up = res.surfaces.upper;
    const lo = res.surfaces.lower;
    let maxDh = 0;
    let maxDTw = 0;
    for (let i = 0; i < up.n_s; i++) {
      maxDh = Math.max(maxDh, Math.abs(up.h[i] - lo.h[i]));
      maxDTw = Math.max(maxDTw, Math.abs(up.T_wall[i] - lo.T_wall[i]));
    }
    const ref = golden.naca0012_symmetry[bc];
    console.log(
      `  [NACA 0012 ${bc}] max|dh|=${maxDh.toExponential(2)}, max|dTw|=${maxDTw.toExponential(2)}, Q=${res.summary.Q_total_W_per_m.toFixed(3)}, E_disc=${res.summary.energy_err_upper.toExponential(2)}, E_trapz=${res.summary.energy_trapz_err_upper.toExponential(2)}`
    );
    assert.ok(maxDh < 1e-6, `NACA 0012 ${bc}: max|dh|=${maxDh}`);
    assert.ok(maxDTw < 1e-6, `NACA 0012 ${bc}: max|dTw|=${maxDTw}`);
    assert.ok(res.summary.energy_err_upper < 1e-10);
    assert.ok(res.summary.energy_trapz_err_upper < 1e-3);
    assertRelClose(res.summary.Q_total_W_per_m, ref.Q_total_W_per_m, 0.01, `NACA 0012 ${bc} Q_total`);
  }
});

test('Thermal BL 5: NACA 4412 nominal & Clark Y vs golden summary', () => {
  const aero4412 = solveAirfoil({
    airfoil: { type: 'naca', code: '4412' },
    alpha_deg: 3.0,
    Re: 3.0e5,
    Ma: 32.0 / 300.0,
    npanel: 199,
  });
  assert.equal(aero4412.converged, true);

  const t0 = performance.now();
  const r4412ct = solveAirfoilThermalBL(aero4412, {
    Re: 3.0e5,
    chord_m: 1.0,
    T_inf: 300.0,
    P_inf: 101325.0,
    thermal_bc: 'const_temp',
    T_wall: 320.0,
  });
  const dtCt = performance.now() - t0;
  const r4412cf = solveAirfoilThermalBL(aero4412, {
    Re: 3.0e5,
    chord_m: 1.0,
    T_inf: 300.0,
    P_inf: 101325.0,
    thermal_bc: 'const_flux',
    q_wall: 500.0,
  });

  for (const [bc, res] of [
    ['const_temp', r4412ct],
    ['const_flux', r4412cf],
  ] as const) {
    const sm = res.summary;
    const ref = golden.naca4412_nominal[bc];
    console.log(
      `  [NACA 4412 ${bc}] Q=${sm.Q_total_W_per_m.toFixed(3)} (ref=${ref.Q_total_W_per_m.toFixed(3)}), h_stag=${sm.h_stag_W_m2K.toFixed(3)}, Tw=[${sm.T_wall_min_K.toFixed(2)}, ${sm.T_wall_max_K.toFixed(2)}], E_disc=(${sm.energy_err_upper.toExponential(1)}, ${sm.energy_err_lower.toExponential(1)}), E_trapz=(${sm.energy_trapz_err_upper.toExponential(1)}, ${sm.energy_trapz_err_lower.toExponential(1)})`
    );
    assertRelClose(sm.Q_total_W_per_m, ref.Q_total_W_per_m, 0.01, `NACA 4412 ${bc} Q_total`);
    assertRelClose(sm.Q_upper_W_per_m, ref.Q_upper_W_per_m, 0.01, `NACA 4412 ${bc} Q_upper`);
    assertRelClose(sm.Q_lower_W_per_m, ref.Q_lower_W_per_m, 0.01, `NACA 4412 ${bc} Q_lower`);
    assertRelClose(sm.h_mean_W_m2K, ref.h_mean_W_m2K, 0.01, `NACA 4412 ${bc} h_mean`);
    assertRelClose(sm.h_stag_W_m2K, ref.h_stag_W_m2K, 0.01, `NACA 4412 ${bc} h_stag`);
    assertRelClose(sm.T_wall_min_K, ref.T_wall_min_K, 0.01, `NACA 4412 ${bc} T_wall_min`);
    assertRelClose(sm.T_wall_max_K, ref.T_wall_max_K, 0.01, `NACA 4412 ${bc} T_wall_max`);
    assert.ok(sm.energy_err_upper < 1e-10);
    assert.ok(sm.energy_err_lower < 1e-10);
    assert.ok(sm.energy_trapz_err_upper < 1e-3);
    assert.ok(sm.energy_trapz_err_lower < 1e-3);
  }
  console.log(`  [Timing] NACA 4412 const_temp n_eta=160 substeps=2: ${dtCt.toFixed(1)} ms`);
  assert.ok(
    r4412ct.warnings.some((w) => w.includes('separated/LSB')),
    'Expected NACA 4412 upper-surface separation/LSB warning'
  );

  // Clark Y custom .dat benchmark (from validation_cases.json fixture)
  const cyCase = aeroCases.cases.find((c) => c.id === 'clark_y_custom_dat');
  assert.ok(cyCase, 'Missing clark_y_custom_dat in validation_cases.json');
  const aeroCy = solveAirfoil(cyCase.input);
  assert.equal(aeroCy.converged, true);

  for (const bc of ['const_temp', 'const_flux'] as const) {
    const res = solveAirfoilThermalBL(aeroCy, {
      Re: cyCase.input.Re ?? 4.0e5,
      chord_m: 1.0,
      T_inf: 300.0,
      P_inf: 101325.0,
      thermal_bc: bc,
      T_wall: 320.0,
      q_wall: 500.0,
    });
    const sm = res.summary;
    const ref = golden.clark_y[bc];
    console.log(
      `  [Clark Y ${bc}] Q=${sm.Q_total_W_per_m.toFixed(3)} (ref=${ref.Q_total_W_per_m.toFixed(3)}), h_stag=${sm.h_stag_W_m2K.toFixed(3)}, Tw=[${sm.T_wall_min_K.toFixed(2)}, ${sm.T_wall_max_K.toFixed(2)}]`
    );
    assertRelClose(sm.Q_total_W_per_m, ref.Q_total_W_per_m, 0.01, `Clark Y ${bc} Q_total`);
    assertRelClose(sm.h_mean_W_m2K, ref.h_mean_W_m2K, 0.01, `Clark Y ${bc} h_mean`);
    assertRelClose(sm.h_stag_W_m2K, ref.h_stag_W_m2K, 0.01, `Clark Y ${bc} h_stag`);
    assertRelClose(sm.T_wall_min_K, ref.T_wall_min_K, 0.01, `Clark Y ${bc} T_wall_min`);
    assertRelClose(sm.T_wall_max_K, ref.T_wall_max_K, 0.01, `Clark Y ${bc} T_wall_max`);
    assert.ok(sm.energy_err_upper < 1e-10);
    assert.ok(sm.energy_err_lower < 1e-10);
    assert.ok(sm.energy_trapz_err_upper < 1e-3);
    assert.ok(sm.energy_trapz_err_lower < 1e-3);
  }
});

test('Thermal BL 6: include_recovery uses stagnation temperature physics cleanly', () => {
  const aero = solveAirfoil({
    airfoil: { type: 'naca', code: '4412' },
    alpha_deg: 3.0,
    Re: 3.0e5,
    Ma: 32.0 / 300.0,
    npanel: 199,
  });
  const res = solveAirfoilThermalBL(aero, {
    Re: 3.0e5,
    chord_m: 1.0,
    T_inf: 300.0,
    P_inf: 101325.0,
    thermal_bc: 'const_temp',
    T_wall: 320.0,
    include_recovery: true,
    n_eta: 80,
    substeps: 1,
  });
  const up = res.surfaces.upper;
  const stagEdgeExpected = 300.0 + (0.5 * res.V_inf * res.V_inf) / res.fluid.cp;
  assert.ok(
    Math.abs(up.T_edge[0] - stagEdgeExpected) < 1e-6,
    `Expected stagnation T_edge=${stagEdgeExpected}, got ${up.T_edge[0]}`
  );
  assert.ok(Number.isNaN(up.energy_balance_rel_err));
  assert.ok(Number.isFinite(res.summary.Q_total_W_per_m));
});
