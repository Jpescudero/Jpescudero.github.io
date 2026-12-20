import assert from 'node:assert/strict';
import test from 'node:test';
import {
  solveAirfoil,
  solvePolar,
} from '../src/lib/simulations/airfoil/index.ts';

test('Forced transition trips boundary layer at requested x_tr and increases CD', () => {
  const free = solveAirfoil({
    airfoil: { type: 'naca', code: '4412' },
    alpha_deg: 2.0,
    Re: 5e5,
    Ma: 0.0,
    ncrit: 9.0,
    npanel: 160,
  });
  const forced = solveAirfoil({
    airfoil: { type: 'naca', code: '4412' },
    alpha_deg: 2.0,
    Re: 5e5,
    Ma: 0.0,
    ncrit: 9.0,
    npanel: 160,
    forced_transition: { upper: 0.15, lower: 0.25 },
  });

  assert.equal(free.converged, true);
  assert.equal(forced.converged, true);
  assert.ok((forced.scalars.x_tr_top ?? 1) <= 0.18, `Expected forced x_tr_top near 0.15, got ${forced.scalars.x_tr_top}`);
  assert.ok((forced.scalars.x_tr_bot ?? 1) <= 0.28, `Expected forced x_tr_bot near 0.25, got ${forced.scalars.x_tr_bot}`);
  assert.ok(forced.scalars.CD > free.scalars.CD, 'Forced early trip must increase total drag');
});

test('Critical Mach alert triggers at high subsonic Mach and lift', () => {
  const res = solveAirfoil({
    airfoil: { type: 'naca', code: '0012' },
    alpha_deg: 6.0,
    Re: 2e6,
    Ma: 0.45,
    npanel: 120,
  });
  assert.equal(res.converged, true);
  const hasMachAlert = res.alerts.some(
    (a) => a.code === 'm_crit_near' || a.code === 'm_crit_exceeded'
  );
  assert.equal(hasMachAlert, true, `Expected M_crit alert at Ma=0.45, alpha=6; M_crit=${res.mach_crit}, cp_min=${res.cp_min}`);
});

test('Deep stall and invalid geometry fail gracefully without throwing', () => {
  const badGeom = solveAirfoil({
    airfoil: { type: 'dat_text', text: 'BAD\n0 0\n1 0' },
    alpha_deg: 0,
    Re: 3e5,
  });
  assert.equal(badGeom.converged, false);
  assert.ok(badGeom.alerts.some((a) => a.code === 'non_converged'));

  const deepStall = solveAirfoil({
    airfoil: { type: 'naca', code: '0012' },
    alpha_deg: 28.0,
    Re: 2e5,
    npanel: 100,
    max_iter: 40,
  });
  assert.equal(typeof deepStall.converged, 'boolean');
  assert.ok(Array.isArray(deepStall.alerts));
});

test('Polar sweep executes cleanly with two-branch continuation', () => {
  const pts = solvePolar({
    airfoil: { type: 'naca', code: '2412' },
    alphas_deg: [-2, 0, 2, 4, 6],
    Re: 4e5,
    Ma: 0.1,
    npanel: 120,
  });
  assert.equal(pts.length, 5);
  assert.ok(pts.every((p) => p.converged));
  // Monotonic CL across attached regime [-2, 6]
  for (let i = 1; i < pts.length; i++) {
    assert.ok(pts[i].CL > pts[i - 1].CL, `CL should increase from alpha=${pts[i - 1].alpha_deg} to ${pts[i].alpha_deg}`);
  }
});
