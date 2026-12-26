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
  halfParabolicProfile,
  makeBackwardFacingStepCase,
  makeCavityCase,
  makeChannelCase,
  makeForwardFacingStepCase,
  makeOptimalTurbulentClosure,
  recommendedStepDt,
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

test('Free-slip top BC enforces v=0, du/dy=0, zero ceiling Cf, and analytical half-Poiseuille recovery', () => {
  // Verify halfParabolicProfile properties: u(y0)=0, peak 1.5*Um at y1, mean Um
  const yTest = Float64Array.from([0.4, 0.55, 0.7, 0.85, 1.0]);
  const prof = halfParabolicProfile(yTest, 0.4, 1.0, 1.0);
  assert.ok(Math.abs(prof[0]) < 1e-14);
  assert.ok(Math.abs(prof[prof.length - 1] - 1.5) < 1e-14);

  const cs = makeBackwardFacingStepCase(100, {
    nx: 140,
    ny: 20,
    stepHeight: 0.4,
    downstreamLength: 28.0,
    topBc: 'slip',
  });
  assert.equal(cs.north.kind, 'slip');
  assert.equal(cs.metadata.topBc, 'slip');
  assert.equal(cs.metadata.inletProfile, 'half_poiseuille');

  const res = solveFlow(cs, {
    advection: 'quick',
    dt: 0.05,
    tol: 3e-5,
    maxSteps: 6000,
    useCoarseInit: true,
  });
  assert.equal(res.converged, true);
  assert.ok(res.maxDiv < 1e-12);

  // Impermeable top symmetry plane: v = 0 identically on j = ny
  const { nx, ny } = cs.grid;
  for (let i = 0; i < nx; i++) {
    assert.equal(res.v[ny * nx + i], 0.0);
  }

  const diag = buildDiagnosticsPayload(res, 'laminar', 'Laminar');
  const m = diag.bfsMetrics!;
  assert.equal(diag.topBc, 'slip');
  assert.equal(m.x2OverH, null, 'Free-slip top must not report upper-wall separation x2');
  assert.equal(m.x3OverH, null, 'Free-slip top must not report upper-wall reattachment x3');
  assert.ok(m.massErrorRel < 1e-10);
  assert.ok(m.outletPoiseuilleRmse < 0.015, `Half-Poiseuille outlet RMSE ${m.outletPoiseuilleRmse} < 0.015`);

  // Ceiling Cf is identically zero on free-slip plane; downstream south-wall Cf matches 6*U_out/(H*Re)
  for (let k = 0; k < diag.secondaryWall!.cf.length; k++) {
    assert.equal(diag.secondaryWall!.cf[k], 0.0);
  }
  const cfOutActual = diag.primaryWall.cf[diag.primaryWall.cf.length - 2];
  assert.ok(
    Math.abs(cfOutActual - m.cfOutletTheory) / m.cfOutletTheory < 0.06,
    `Outlet Cf ${cfOutActual} vs half-Poiseuille theory ${m.cfOutletTheory}`
  );

  // Outlet profile at y = H preserves free-slip peak (~1.5 * U_mean,out = 1.5 * 0.6 = 0.9)
  const op = diag.outletProfile!;
  assert.ok(Math.abs(op.uAnalytical[op.uAnalytical.length - 1] - 0.9) < 1e-12);
  assert.ok(Math.abs(op.u[op.u.length - 1] - 0.9) < 0.02);

  // Turbulent closure with free-slip excludes north wall from damping and suppresses upper bubble
  const turbSlip = makeOptimalTurbulentClosure('bfs', 'slip');
  const resTurb = solveFlow(
    makeBackwardFacingStepCase(3000, { nx: 120, ny: 20, stepHeight: 0.5, downstreamLength: 24.0, topBc: 'slip' }),
    {
      advection: 'quick',
      dt: 0.05,
      tol: 1.5e-4,
      maxSteps: 4500,
      useCoarseInit: true,
      eddyViscosity: turbSlip.fn,
    }
  );
  assert.equal(resTurb.converged, true);
  const diagTurb = buildDiagnosticsPayload(resTurb, 'turbulent', turbSlip.label);
  assert.ok(diagTurb.nuRatioMax > 1.5);
  assert.equal(diagTurb.bfsMetrics!.x2OverH, null);
});

test('Variable step-height h/H sweep (BFS & FFS, Re = 400, slip) matches Python cross-validation & null bubbles', () => {
  // BFS cross-validation at ny = 40, Re = 400, topBc = 'slip':
  // Python reference: h/H = 0.20 -> x1/H = 2.10; h/H = 0.60 -> x1/H = 17.50, x1/h = 29.17
  const bfs02 = solveFlow(
    makeBackwardFacingStepCase(400, { nx: 240, ny: 40, stepHeight: 0.2, downstreamLength: 30.0, topBc: 'slip' }),
    { advection: 'quick', dt: 0.032, tol: 4e-5, maxSteps: 9000, useCoarseInit: true }
  );
  const bfs06 = solveFlow(
    makeBackwardFacingStepCase(400, { nx: 240, ny: 40, stepHeight: 0.6, downstreamLength: 30.0, topBc: 'slip' }),
    { advection: 'quick', dt: 0.032, tol: 4e-5, maxSteps: 11000, useCoarseInit: true }
  );
  assert.ok(bfs02.converged && bfs06.converged);
  assert.ok(bfs02.maxDiv < 1e-12 && bfs06.maxDiv < 1e-12);

  const mb02 = extractBfsMetrics(bfs02);
  const mb06 = extractBfsMetrics(bfs06);
  assert.ok(mb02.x1OverH !== null && Math.abs(mb02.x1OverH - 2.1) < 0.15, `BFS h=0.20 x1/H=${mb02.x1OverH}`);
  assert.ok(mb06.x1OverH !== null && Math.abs(mb06.x1OverH - 17.5) < 0.25, `BFS h=0.60 x1/H=${mb06.x1OverH}`);
  assert.ok(mb06.x1OverStep !== null && Math.abs(mb06.x1OverStep - 29.17) < 0.4, `BFS h=0.60 x1/h=${mb06.x1OverStep}`);
  assert.ok(mb06.x1OverH > mb02.x1OverH && mb06.massErrorRel < 1e-10);

  // FFS cross-validation at nx = 200, ny = 40, Re = 400, topBc = 'slip':
  // Python reference: h/H = 0.20 -> dp = 0.64, u_max = 1.79, bubbles = null;
  //                   h/H = 0.30 -> bubbles = null;
  //                   h/H = 0.60 -> dp = 5.94, u_max = 3.60, bubbles resolved (!== null)
  const ffsCase02 = makeForwardFacingStepCase(400, {
    nx: 200,
    ny: 40,
    stepHeight: 0.2,
    upstreamLength: 6.0,
    downstreamLength: 14.0,
    topBc: 'slip',
  });
  const ffsCase03 = makeForwardFacingStepCase(400, {
    nx: 200,
    ny: 40,
    stepHeight: 0.3,
    upstreamLength: 6.0,
    downstreamLength: 14.0,
    topBc: 'slip',
  });
  const ffsCase06 = makeForwardFacingStepCase(400, {
    nx: 200,
    ny: 40,
    stepHeight: 0.6,
    upstreamLength: 6.0,
    downstreamLength: 14.0,
    topBc: 'slip',
  });

  // Verify recommendedStepDt scales inversely with contraction ratio CR
  assert.ok(recommendedStepDt(ffsCase06) < recommendedStepDt(ffsCase02));

  const rf02 = solveFlow(ffsCase02, { advection: 'quick', dt: 0.016, tol: 4e-5, maxSteps: 6500, useCoarseInit: true });
  const rf03 = solveFlow(ffsCase03, { advection: 'quick', dt: 0.015, tol: 4e-5, maxSteps: 6500, useCoarseInit: true });
  const rf06 = solveFlow(ffsCase06, { advection: 'quick', dt: 0.0088, tol: 4e-5, maxSteps: 8500, useCoarseInit: true });
  assert.ok(rf02.converged && rf03.converged && rf06.converged);

  const mf02 = extractFfsMetrics(rf02);
  const mf03 = extractFfsMetrics(rf03);
  const mf06 = extractFfsMetrics(rf06);

  assert.equal(mf02.xSepUpstreamOverStep, null);
  assert.equal(mf02.xReattachTopOverStep, null);
  assert.equal(mf03.xSepUpstreamOverStep, null);
  assert.equal(mf03.xReattachTopOverStep, null);

  assert.ok(Math.abs(mf02.pressureDrop - 0.64) < 0.05, `FFS h=0.20 dp=${mf02.pressureDrop}`);
  assert.ok(Math.abs(mf02.uMax - 1.79) < 0.06, `FFS h=0.20 uMax=${mf02.uMax}`);

  assert.ok(mf06.xSepUpstreamOverStep !== null && mf06.xReattachTopOverStep !== null);
  assert.ok(Math.abs(mf06.pressureDrop - 5.94) < 0.15, `FFS h=0.60 dp=${mf06.pressureDrop}`);
  assert.ok(Math.abs(mf06.uMax - 3.6) < 0.08, `FFS h=0.60 uMax=${mf06.uMax}`);
  assert.ok(mf06.pressureDrop > mf03.pressureDrop && mf03.pressureDrop > mf02.pressureDrop);
  assert.ok(mf06.uMax > mf03.uMax && mf03.uMax > mf02.uMax);
  assert.ok(mf02.massErrorRel < 1e-10 && mf03.massErrorRel < 1e-10 && mf06.massErrorRel < 1e-10);
  // At Re = 400 in free-slip FFS, L_down = 14H is shorter than the half-channel entrance length (~32-64H),
  // so u_max (1.79 at h=0.20 vs 1.875 asymptotic; 3.60 at h=0.60 vs 3.75 asymptotic) approaches 1.5*CR from below.
  assert.ok(mf02.outletPoiseuilleRmse < 0.06, `FFS h=0.20 outlet RMSE ${mf02.outletPoiseuilleRmse} < 0.06`);
  assert.ok(mf06.uMax < 1.5 * mf06.contractionRatio && mf06.outletPoiseuilleRmse < 0.14);

  // At lower Re = 80 where L_down = 14H exceeds the half-channel development length, outlet recovers exact half-Poiseuille
  const ffsLowRe = extractFfsMetrics(
    solveFlow(
      makeForwardFacingStepCase(80, {
        nx: 120,
        ny: 20,
        stepHeight: 0.5,
        upstreamLength: 5.0,
        downstreamLength: 15.0,
        topBc: 'slip',
      }),
      { advection: 'quick', dt: 0.02, tol: 3e-5, maxSteps: 4000, useCoarseInit: true }
    )
  );
  assert.ok(ffsLowRe.outletPoiseuilleRmse < 0.015, `Low-Re FFS half-Poiseuille RMSE ${ffsLowRe.outletPoiseuilleRmse}`);
});
