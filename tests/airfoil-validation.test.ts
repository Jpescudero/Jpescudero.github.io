import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { solveAirfoil, type AirfoilSolveInput } from '../src/lib/simulations/airfoil/index.ts';

interface GoldenSurface {
  x: number[];
  Cp: number[];
  delta_star: number[];
  theta: number[];
}

interface GoldenCase {
  id: string;
  description: string;
  input: AirfoilSolveInput;
  output: {
    converged: boolean;
    residual_norm: number;
    scalars: {
      CL: number;
      CD: number;
      CD_f: number;
      CD_p: number;
      Cm: number;
      x_tr_top: number;
      x_tr_bot: number;
    };
    surfaces: {
      upper: GoldenSurface;
      lower: GoldenSurface;
    };
  };
}

interface GoldenSuite {
  cases: GoldenCase[];
}

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixturePath = join(__dirname, 'fixtures', 'validation_cases.json');
const suite = JSON.parse(readFileSync(fixturePath, 'utf-8')) as GoldenSuite;

/** Linearly interpolate ref(x) at target x values within overlapping domain [0.02, 0.98]. */
function interpErrors(
  refX: number[],
  refY: number[],
  gotX: number[],
  gotY: number[]
): { rmse: number; relL2: number; count: number } {
  const sample = (xs: number[], ys: number[], xq: number): number | null => {
    for (let i = 1; i < xs.length; i++) {
      const x0 = xs[i - 1];
      const x1 = xs[i];
      if ((xq >= x0 && xq <= x1) || (xq <= x0 && xq >= x1)) {
        const dx = x1 - x0;
        const t = Math.abs(dx) > 1e-12 ? (xq - x0) / dx : 0;
        return ys[i - 1] + t * (ys[i] - ys[i - 1]);
      }
    }
    return null;
  };

  let sqErr = 0;
  let sqRef = 0;
  let n = 0;
  for (let i = 0; i < refX.length; i++) {
    const x = refX[i];
    if (x < 0.02 || x > 0.98) continue;
    const g = sample(gotX, gotY, x);
    if (g === null) continue;
    const d = g - refY[i];
    sqErr += d * d;
    sqRef += refY[i] * refY[i];
    n++;
  }
  const rmse = n > 0 ? Math.sqrt(sqErr / n) : Infinity;
  const relL2 = sqRef > 1e-24 ? Math.sqrt(sqErr / sqRef) : 0;
  return { rmse, relL2, count: n };
}

for (const gc of suite.cases) {
  test(`Golden validation case: ${gc.id}`, () => {
    const t0 = performance.now();
    const res = solveAirfoil(gc.input);
    const dtMs = performance.now() - t0;

    assert.equal(res.converged, true, `${gc.id} failed to converge: ${res.message ?? ''}`);

    const rs = gc.output.scalars;
    const gs = res.scalars;
    const dCL = Math.abs(gs.CL - rs.CL);
    const dCD = Math.abs(gs.CD - rs.CD);
    const dCm = Math.abs(gs.Cm - rs.Cm);
    const dXtrTop = Math.abs((gs.x_tr_top ?? -1) - rs.x_tr_top);
    const dXtrBot = Math.abs((gs.x_tr_bot ?? -1) - rs.x_tr_bot);

    // Log compact timing & accuracy metrics
    console.log(
      `  [${gc.id}] ${dtMs.toFixed(0)} ms, ${res.iterations} it, ` +
        `dCL=${dCL.toExponential(1)}, dCD=${dCD.toExponential(1)}, dCm=${dCm.toExponential(1)}, ` +
        `dXtr=(${dXtrTop.toExponential(1)}, ${dXtrBot.toExponential(1)})`
    );

    // Strict tolerances from Jpescudero/Xfoil_Matlab/web_contract/contract_spec.md
    assert.ok(dCL < 1e-4, `${gc.id}: |ΔCL|=${dCL} (got ${gs.CL}, ref ${rs.CL})`);
    assert.ok(dCD < 5e-5, `${gc.id}: |ΔCD|=${dCD} (got ${gs.CD}, ref ${rs.CD})`);
    assert.ok(dCm < 1e-4, `${gc.id}: |ΔCm|=${dCm} (got ${gs.Cm}, ref ${rs.Cm})`);
    assert.ok(dXtrTop < 1e-3, `${gc.id}: |Δx_tr_top|=${dXtrTop} (got ${gs.x_tr_top}, ref ${rs.x_tr_top})`);
    assert.ok(dXtrBot < 1e-3, `${gc.id}: |Δx_tr_bot|=${dXtrBot} (got ${gs.x_tr_bot}, ref ${rs.x_tr_bot})`);

    for (const side of ['upper', 'lower'] as const) {
      const refS = gc.output.surfaces[side];
      const gotS = res.surfaces[side];

      const cpErr = interpErrors(refS.x, refS.Cp, gotS.x, gotS.Cp);
      const dsErr = interpErrors(refS.x, refS.delta_star, gotS.x, gotS.delta_star);
      const thErr = interpErrors(refS.x, refS.theta, gotS.x, gotS.theta);

      assert.ok(cpErr.count > 20, `${gc.id} ${side}: insufficient Cp overlap points`);
      assert.ok(cpErr.rmse < 1e-3, `${gc.id} ${side}: Cp RMSE=${cpErr.rmse}`);
      assert.ok(dsErr.relL2 < 0.005, `${gc.id} ${side}: delta* rel L2=${(dsErr.relL2 * 100).toFixed(3)}%`);
      assert.ok(thErr.relL2 < 0.005, `${gc.id} ${side}: theta rel L2=${(thErr.relL2 * 100).toFixed(3)}%`);
    }
  });
}
