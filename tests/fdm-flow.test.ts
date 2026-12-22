import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ERTURK_2008_X1_OVER_H_STEP,
  GARTLING_1990_RE800,
  GHIA_PRIMARY_VORTEX,
  buildDiagnosticsPayload,
  computeWallDistanceField,
  createMACGrid,
  extractBfsMetrics,
  extractFfsMetrics,
  makeBackwardFacingStepCase,
  makeCavityCase,
  makeChannelCase,
  makeForwardFacingStepCase,
  makeOptimalTurbulentClosure,
  solveFlow,
  wallShearAndPressureAlongHorizontalWall,
} from '../src/lib/fdm/index.ts';

test('Lid-Driven Cavity matches Ghia, Ghia & Shin (1982) at Re = 100, 400, 1000', () => {
  const cases = [
    { re: 100, scheme: 'central' as const, maxRmse: 0.006 },
    { re: 400, scheme: 'central' as const, maxRmse: 0.008 },
    { re: 1000, scheme: 'quick' as const, maxRmse: 0.012 },
  ];

  let prevLidCf = Infinity;
  let prevBotDelta = Infinity;

  for (const c of cases) {
    const cs = makeCavityCase(c.re, 64);
    const res = solveFlow(cs, {
      advection: c.scheme,
      cfl: 0.72,
      tol: 2.5e-5,
      maxSteps: 10000,
      useCoarseInit: true,
    });

    assert.equal(res.converged, true, `Cavity Re=${c.re} should converge`);
    assert.ok(res.maxDiv < 1e-11, `Cavity Re=${c.re} maxDiv=${res.maxDiv} should be ~machine zero`);

    const diag = buildDiagnosticsPayload(res, 'laminar', 'Laminar');
    const cm = diag.cavityMetrics!;
    assert.ok(cm.ghiaRmseU !== null && cm.ghiaRmseU < c.maxRmse, `u RMSE ${cm.ghiaRmseU} < ${c.maxRmse}`);
    assert.ok(cm.ghiaRmseV !== null && cm.ghiaRmseV < c.maxRmse, `v RMSE ${cm.ghiaRmseV} < ${c.maxRmse}`);

    const gv = GHIA_PRIMARY_VORTEX[c.re];
    assert.ok(Math.abs(cm.vortex.x - gv.x) < 0.02, `Vortex x ${cm.vortex.x} vs ${gv.x}`);
    assert.ok(Math.abs(cm.vortex.y - gv.y) < 0.02, `Vortex y ${cm.vortex.y} vs ${gv.y}`);
    assert.ok(Math.abs(cm.vortex.psiMin - gv.psiMin) < 0.006, `psiMin ${cm.vortex.psiMin} vs ${gv.psiMin}`);

    // Boundary-layer physics: lid Cf > 0 decreases with Re, bottom BL thins with Re
    assert.ok(cm.lidBL.cf > 0 && cm.lidBL.cf < prevLidCf);
    assert.ok(cm.bottomBL.tauW < 0 && cm.bottomBL.delta99 < prevBotDelta);
    prevLidCf = cm.lidBL.cf;
    prevBotDelta = cm.bottomBL.delta99;
  }
});

test('Backward-Facing Step (ER = 2.0) matches Erturk (2008), Gartling (1990), and Poiseuille recovery', () => {
  for (const [re, nx, ny, L, relTol] of [
    [100, 160, 32, 16.0, 0.12],
    [400, 200, 40, 24.0, 0.10],
  ] as const) {
    const cs = makeBackwardFacingStepCase(re, { nx, ny, downstreamLength: L });
    const res = solveFlow(cs, {
      advection: 'quick',
      dt: 0.032,
      tol: 3e-5,
      maxSteps: 8000,
      useCoarseInit: true,
    });

    assert.equal(res.converged, true);
    assert.ok(res.maxDiv < 1e-11);
    const m = extractBfsMetrics(res);
    assert.ok(m.massErrorRel < 1e-10);
    assert.ok(m.outletPoiseuilleRmse < 0.02);
    assert.ok(m.x1OverStep !== null);
    const ref = ERTURK_2008_X1_OVER_H_STEP[re];
    assert.ok(Math.abs(m.x1OverStep - ref) / ref < relTol, `BFS Re=${re} x1/h=${m.x1OverStep} vs ${ref}`);
  }

  // Gartling (1990) Re = 800 dual-bubble benchmark
  const cs800 = makeBackwardFacingStepCase(800, { nx: 240, ny: 40, downstreamLength: 30.0 });
  const res800 = solveFlow(cs800, {
    advection: 'quick',
    dt: 0.032,
    tol: 1.5e-4,
    maxSteps: 9000,
    useCoarseInit: true,
  });
  assert.equal(res800.converged, true);
  const m800 = extractBfsMetrics(res800);
  assert.ok(m800.x1OverH !== null && Math.abs(m800.x1OverH - GARTLING_1990_RE800.x1OverH) < 0.5);
  assert.ok(m800.x2OverH !== null && Math.abs(m800.x2OverH - GARTLING_1990_RE800.x2OverH) < 0.6);
  assert.ok(m800.x3OverH !== null && Math.abs(m800.x3OverH - GARTLING_1990_RE800.x3OverH) < 0.8);
});

test('Forward-Facing Step (CR = 2.0) resolves dual separation bubbles and mass conservation', () => {
  const m100 = extractFfsMetrics(
    solveFlow(makeForwardFacingStepCase(100, { nx: 180, ny: 36, upstreamLength: 5.0, downstreamLength: 13.0 }), {
      advection: 'quick',
      dt: 0.011,
      tol: 4e-5,
      maxSteps: 6000,
      useCoarseInit: true,
    })
  );
  const m400 = extractFfsMetrics(
    solveFlow(makeForwardFacingStepCase(400, { nx: 180, ny: 36, upstreamLength: 5.0, downstreamLength: 13.0 }), {
      advection: 'quick',
      dt: 0.011,
      tol: 4e-5,
      maxSteps: 6000,
      useCoarseInit: true,
    })
  );

  assert.ok(m100.massErrorRel < 1e-10 && m400.massErrorRel < 1e-10);
  assert.ok(m100.xSepUpstreamOverStep !== null && m100.xSepUpstreamOverStep > 0);
  assert.ok(m400.xSepUpstreamOverStep !== null && m400.xSepUpstreamOverStep > m100.xSepUpstreamOverStep);
  assert.ok((m400.xReattachTopOverStep ?? 0) > (m100.xReattachTopOverStep ?? 0));
  assert.ok(m100.outletPoiseuilleRmse < 0.05 && m400.outletPoiseuilleRmse < 0.05);
});

test('Turbulent Prandtl mixing-length closure matches Dean (1978) channel physics and shortens high-Re BFS bubble', () => {
  // Exact 2D solid wall-distance verification
  const solid = new Uint8Array(10 * 20);
  for (let j = 0; j < 5; j++) for (let i = 10; i < 20; i++) solid[j * 20 + i] = 1;
  const g = createMACGrid(20, 10, 2.0, 1.0, solid);
  const d = computeWallDistanceField(g, ['south', 'north']);
  assert.equal(d[0 * 20 + 15], 0.0);
  assert.ok(Math.abs(d[0] - 0.5 * g.dy) < 1e-12);
  assert.ok(Math.abs(d[9 * 20 + 15] - 0.5 * g.dy) < 1e-12);

  // Plane channel Re_m = 5600: Cf moves from laminar Poiseuille (0.00214) to turbulent Dean (0.00844)
  const reM = 5600;
  const cfDean = 0.073 * Math.pow(reM, -0.25);
  const cfLam = 12.0 / reM;
  const ch = makeChannelCase(reM, 80, 40, 20.0);
  const turb = makeOptimalTurbulentClosure('channel');
  const resT = solveFlow(ch, {
    advection: 'quick',
    dt: 0.03,
    tol: 6e-5,
    maxSteps: 5000,
    useCoarseInit: true,
    eddyViscosity: turb.fn,
  });
  assert.equal(resT.converged, true);

  const south = wallShearAndPressureAlongHorizontalWall(resT, 'south', 0);
  let sumCf = 0;
  let cnt = 0;
  for (let k = 0; k < south.x.length; k++) {
    if (south.x[k] > 14.0) {
      sumCf += south.cf[k];
      cnt++;
    }
  }
  const cfTurb = sumCf / cnt;
  assert.ok(cfTurb > 2.5 * cfLam);
  assert.ok(Math.abs(cfTurb - cfDean) < 0.3 * cfDean, `Cf=${cfTurb} close to Dean=${cfDean}`);

  // High-Re BFS Re = 5000: turbulent shear-layer mixing shortens primary bubble into ~[5.5, 9.5] h
  const bfsT = makeOptimalTurbulentClosure('bfs');
  const resBfsT = solveFlow(makeBackwardFacingStepCase(5000, { nx: 160, ny: 32, downstreamLength: 24.0 }), {
    advection: 'quick',
    dt: 0.032,
    tol: 1.5e-4,
    maxSteps: 5000,
    useCoarseInit: true,
    eddyViscosity: bfsT.fn,
  });
  assert.equal(resBfsT.converged, true);
  const mBfsT = extractBfsMetrics(resBfsT);
  assert.ok(
    mBfsT.x1OverStep !== null && mBfsT.x1OverStep > 5.0 && mBfsT.x1OverStep < 10.0,
    `Turbulent BFS x1/h=${mBfsT.x1OverStep} in physical turbulent range`
  );
});
