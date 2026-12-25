import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  RHO_ICE_GLAZE,
  RHO_ICE_RIME,
  RHO_ICE_RIME_MIN,
  macklinRimeDensity,
  packIcingPayload,
  runIcingFromInputs,
  type IcingInputs,
  type IcingRegime,
  type RimeDensityModel,
} from '../src/lib/icing/index.ts';

interface ValidationSummary {
  cl: number;
  cp_min: number;
  s_stag: number;
  s_lower: number;
  s_upper: number;
  beta_max: number;
  n_stag: number;
  regime: IcingRegime;
  max_thickness_mm: number;
  total_frozen_mass_kg_m: number;
  p_ips_total_kw_m: number;
  max_cond_number: number;
  clip_count: number;
  t_rec_lam_c: number;
  mach: number;
}

interface ValidationDistributions {
  s: number[];
  x: number[];
  y: number[];
  ue: number[];
  cp: number[];
  beta: number[];
  hc: number[];
  n_freeze: number[];
  thickness_mm: number[];
  q_ips_kw_m2: number[];
}

interface ValidationCase {
  id: string;
  description: string;
  inputs: IcingInputs;
  summary: ValidationSummary;
  distributions: ValidationDistributions;
  multistep_layers?: {
    contours: Array<{ step: number; x: number[]; y: number[] }>;
    impingement_limits: Array<[number, number]>;
    cond_numbers: number[];
  };
}

interface ValidationSuite {
  schema_version: string;
  source_repo: string;
  significant_digits: number;
  cases: ValidationCase[];
}

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixturePath = join(__dirname, 'fixtures', 'icing_validation_cases.json');
const suite = JSON.parse(readFileSync(fixturePath, 'utf-8')) as ValidationSuite;

test('Icing validation fixture matches v2.1 contract schema_version 1.1.0', () => {
  assert.equal(suite.schema_version, '1.1.0');
  assert.equal(suite.cases.length, 6);
  for (const gc of suite.cases) {
    assert.equal(gc.inputs.rime_density_model, 'macklin');
  }
});

test('macklinRimeDensity empirical correlation, clamps, and monotonicity', () => {
  // Warm cutoff (t_surface_c >= -0.05) -> glaze density
  assert.equal(macklinRimeDensity(20, 67, -0.05), RHO_ICE_GLAZE);
  assert.equal(macklinRimeDensity(20, 67, 0.0), RHO_ICE_GLAZE);
  assert.equal(macklinRimeDensity(20, 67, 2.0), RHO_ICE_GLAZE);

  // NASA TM-105743 g_m15F (Pure Rime, -15 F / -28.4 C, 20 um, 67 m/s) -> ~878 kg/m3
  const rhoNasa = macklinRimeDensity(20, 67, -28.4);
  assert.ok(isClose(rhoNasa, 878.0, 0.01, 1.0), `expected ~878 kg/m3, got ${rhoNasa}`);

  // Floor clamp (300 kg/m3) for slow/tiny/frigid droplets and non-positive speed
  assert.equal(macklinRimeDensity(10, 10, -40), RHO_ICE_RIME_MIN);
  assert.equal(macklinRimeDensity(25, 0, -25), RHO_ICE_RIME_MIN);
  assert.equal(macklinRimeDensity(25, -5, -25), RHO_ICE_RIME_MIN);

  // Ceiling clamp (917 kg/m3) for Cold Rime preset (25 um, 80 m/s, -25 C)
  assert.equal(macklinRimeDensity(25, 80, -25), RHO_ICE_GLAZE);

  // Monotonicity: larger MVD, higher speed, or warmer sub-freezing surface -> denser rime
  assert.ok(macklinRimeDensity(20, 50, -30) > macklinRimeDensity(15, 50, -30));
  assert.ok(macklinRimeDensity(18, 60, -30) > macklinRimeDensity(18, 40, -30));
  assert.ok(macklinRimeDensity(18, 50, -20) > macklinRimeDensity(18, 50, -35));
});

test('Icing rime_density_model: macklin vs fixed comparison and validation error', () => {
  const rime1 = suite.cases.find((c) => c.id === 'naca0012_rime_1step')!;
  const resMacklin = packIcingPayload(
    runIcingFromInputs({ ...rime1.inputs, rime_density_model: 'macklin' })
  );
  const resFixed = packIcingPayload(
    runIcingFromInputs({ ...rime1.inputs, rime_density_model: 'fixed' })
  );

  assert.equal(resMacklin.rime_density_model, 'macklin');
  assert.equal(resMacklin.rho_rime_kg_m3, RHO_ICE_GLAZE);
  assert.equal(resFixed.rime_density_model, 'fixed');
  assert.equal(resFixed.rho_rime_kg_m3, RHO_ICE_RIME);

  // Same frozen mass in single-step pure rime, but Macklin is significantly thinner
  assert.ok(
    isClose(resMacklin.summary.total_frozen_mass_kg_m, resFixed.summary.total_frozen_mass_kg_m, 1e-6, 1e-9),
    'frozen mass must be identical between macklin and fixed in single-step rime'
  );
  assert.ok(resMacklin.summary.max_thickness_mm < resFixed.summary.max_thickness_mm);
  assert.ok(isClose(resFixed.summary.max_thickness_mm, 22.9583, 1e-3, 1e-3));
  assert.ok(isClose(resMacklin.summary.max_thickness_mm, 12.5182, 1e-3, 1e-3));

  // Invalid model throws explicitly
  assert.throws(
    () =>
      runIcingFromInputs({
        ...rime1.inputs,
        rime_density_model: 'invalid' as RimeDensityModel,
      }),
    /rime_density_model/
  );
});

function isClose(got: number, ref: number, rtol: number, atol: number): boolean {
  return Math.abs(got - ref) <= atol + rtol * Math.abs(ref);
}

function assertArrayClose(
  label: string,
  got: Float64Array,
  ref: number[],
  rtol: number,
  atol: number
): void {
  assert.equal(got.length, ref.length, `${label}: length mismatch (${got.length} vs ${ref.length})`);
  let worstDiff = 0;
  let worstIdx = -1;
  let worstGot = 0;
  let worstRef = 0;
  for (let i = 0; i < ref.length; i++) {
    const tol = atol + rtol * Math.abs(ref[i]);
    const diff = Math.abs(got[i] - ref[i]);
    if (diff > tol && diff > worstDiff) {
      worstDiff = diff;
      worstIdx = i;
      worstGot = got[i];
      worstRef = ref[i];
    }
  }
  assert.equal(
    worstIdx,
    -1,
    `${label}[${worstIdx}]: got=${worstGot}, ref=${worstRef}, |diff|=${worstDiff.toExponential(3)} (rtol=${rtol}, atol=${atol})`
  );
}

for (const gc of suite.cases) {
  test(`Icing golden case: ${gc.id}`, () => {
    const ms = runIcingFromInputs(gc.inputs);
    const payload = packIcingPayload(ms);
    const s = payload.summary;
    const r = gc.summary;
    const t = payload.timing;

    console.log(
      `  [${gc.id}] total=${t.t_total_ms.toFixed(1)} ms ` +
        `(lap=${t.t_laplace_ms.toFixed(1)}, drop=${t.t_droplets_ms.toFixed(1)}, ` +
        `mess=${t.t_messinger_ms.toFixed(1)}, clean=${t.t_cleanup_ms.toFixed(1)}) ` +
        `| regime=${s.regime} n_stag=${s.n_stag.toFixed(4)} max_t=${s.max_thickness_mm.toFixed(3)} mm`
    );

    // Exact categorical / integer matches
    assert.equal(s.regime, r.regime, `${gc.id}: regime mismatch`);
    assert.equal(s.clip_count, r.clip_count, `${gc.id}: clip_count mismatch`);

    // Scalar checks (PORTING_SPEC.md section 5)
    const scalarKeys: Array<keyof ValidationSummary> = [
      'cl',
      'cp_min',
      's_stag',
      's_lower',
      's_upper',
      'beta_max',
      'n_stag',
      'max_thickness_mm',
      'total_frozen_mass_kg_m',
      'p_ips_total_kw_m',
      't_rec_lam_c',
      'mach',
    ];
    for (const key of scalarKeys) {
      const gv = s[key] as number;
      const rv = r[key] as number;
      assert.ok(
        isClose(gv, rv, 1e-4, 1e-6),
        `${gc.id} scalar '${key}': got=${gv}, ref=${rv}, |diff|=${Math.abs(gv - rv).toExponential(3)}`
      );
    }

    // Condition number (1-norm estimate vs SVD np.linalg.cond -> looser tol)
    assert.ok(
      Number.isFinite(s.max_cond_number) && s.max_cond_number < 1e8,
      `${gc.id}: invalid max_cond_number=${s.max_cond_number}`
    );

    // Distributions (PORTING_SPEC.md section 5)
    const d = payload.distributions;
    const rd = gc.distributions;
    assertArrayClose(`${gc.id}.ue`, d.ue, rd.ue, 5e-4, 1e-4);
    assertArrayClose(`${gc.id}.cp`, d.cp, rd.cp, 5e-4, 1e-4);
    assertArrayClose(`${gc.id}.hc`, d.hc, rd.hc, 5e-4, 1e-4);
    assertArrayClose(`${gc.id}.q_ips_kw_m2`, d.q_ips_kw_m2, rd.q_ips_kw_m2, 5e-4, 1e-4);

    assertArrayClose(`${gc.id}.beta`, d.beta, rd.beta, 5e-4, 1e-5);
    assertArrayClose(`${gc.id}.n_freeze`, d.n_freeze, rd.n_freeze, 5e-4, 1e-5);
    assertArrayClose(`${gc.id}.thickness_mm`, d.thickness_mm, rd.thickness_mm, 5e-4, 1e-5);
    assertArrayClose(`${gc.id}.s`, d.s, rd.s, 5e-4, 1e-5);
    assertArrayClose(`${gc.id}.x`, d.x, rd.x, 5e-4, 1e-5);
    assertArrayClose(`${gc.id}.y`, d.y, rd.y, 5e-4, 1e-5);

    // Multi-step contours (PORTING_SPEC.md section 5)
    if (gc.multistep_layers) {
      assert.equal(
        payload.contours.length,
        gc.multistep_layers.contours.length,
        `${gc.id}: contour count mismatch`
      );
      for (let k = 0; k < gc.multistep_layers.contours.length; k++) {
        const refC = gc.multistep_layers.contours[k];
        const gotC = payload.contours[k];
        assertArrayClose(`${gc.id}.contour[${k}].x`, gotC.x, refC.x, 1e-3, 5e-5);
        assertArrayClose(`${gc.id}.contour[${k}].y`, gotC.y, refC.y, 1e-3, 5e-5);
      }
      for (let k = 0; k < gc.multistep_layers.impingement_limits.length; k++) {
        const [rLo, rHi] = gc.multistep_layers.impingement_limits[k];
        const [gLo, gHi] = payload.impingement_limits[k];
        assert.ok(isClose(gLo, rLo, 1e-3, 5e-5), `${gc.id}.imp[${k}].lo: ${gLo} vs ${rLo}`);
        assert.ok(isClose(gHi, rHi, 1e-3, 5e-5), `${gc.id}.imp[${k}].hi: ${gHi} vs ${rHi}`);
      }
    }
  });
}

test('Icing V8 benchmark: n_steps = 1 vs n_steps = 4 breakdown', () => {
  const c1 = suite.cases.find((c) => c.id === 'naca0012_rime_1step')!;
  const c4 = suite.cases.find((c) => c.id === 'naca0012_rime_4step')!;

  // Warmup JIT
  runIcingFromInputs(c1.inputs);

  const runs = 3;
  const avg = (inputs: IcingInputs) => {
    let lap = 0, drop = 0, mess = 0, clean = 0, tot = 0;
    for (let i = 0; i < runs; i++) {
      const t = runIcingFromInputs(inputs).total_timing;
      lap += t.t_laplace_ms;
      drop += t.t_droplets_ms;
      mess += t.t_messinger_ms;
      clean += t.t_cleanup_ms;
      tot += t.t_total_ms;
    }
    return {
      lap: lap / runs,
      drop: drop / runs,
      mess: mess / runs,
      clean: clean / runs,
      tot: tot / runs,
    };
  };

  const b1 = avg(c1.inputs);
  const b4 = avg(c4.inputs);
  console.log('\n  === V8 Benchmark (avg of 3 runs) ===');
  console.log(
    `  n_steps=1: total=${b1.tot.toFixed(2)} ms | ` +
      `Laplace=${b1.lap.toFixed(2)} ms, Droplets=${b1.drop.toFixed(2)} ms, ` +
      `Messinger=${b1.mess.toFixed(2)} ms, Cleanup=${b1.clean.toFixed(2)} ms`
  );
  console.log(
    `  n_steps=4: total=${b4.tot.toFixed(2)} ms | ` +
      `Laplace=${b4.lap.toFixed(2)} ms, Droplets=${b4.drop.toFixed(2)} ms, ` +
      `Messinger=${b4.mess.toFixed(2)} ms, Cleanup=${b4.clean.toFixed(2)} ms`
  );
});
