import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CLARK_Y_DAT,
  buildNaca4Code,
  generateNacaPoints,
  makeAirfoilPanels,
  parseAirfoilDatText,
} from '../src/lib/simulations/airfoil/index.ts';

test('Selig and Lednicer .dat round-trip parsing matches exactly', () => {
  const selig = parseAirfoilDatText(CLARK_Y_DAT, 'Clark Y');
  assert.equal(selig.format, 'selig');
  assert.equal(selig.name, 'CLARK Y AIRFOIL');
  assert.ok(selig.points.n > 50);

  // Convert CW selig points (lower TE -> LE -> upper TE) into Lednicer (upper LE->TE, lower LE->TE)
  let leIdx = 0;
  for (let i = 1; i < selig.points.n; i++) {
    if (selig.points.x[i] < selig.points.x[leIdx]) leIdx = i;
  }
  const upper: Array<[number, number]> = [];
  for (let i = leIdx; i < selig.points.n; i++) {
    upper.push([selig.points.x[i], selig.points.y[i]]);
  }
  const lower: Array<[number, number]> = [];
  for (let i = leIdx; i >= 0; i--) {
    lower.push([selig.points.x[i], selig.points.y[i]]);
  }

  const lines = [
    'CLARK Y LEDNICER',
    `  ${upper.length.toFixed(1)}  ${lower.length.toFixed(1)}`,
    '',
    ...upper.map(([x, y]) => `  ${x.toFixed(6)}  ${y.toFixed(6)}`),
    '',
    ...lower.map(([x, y]) => `  ${x.toFixed(6)}  ${y.toFixed(6)}`),
  ];
  const led = parseAirfoilDatText(lines.join('\n'), 'Clark Y');
  assert.equal(led.format, 'lednicer');
  assert.equal(led.points.n, selig.points.n);

  let maxErr = 0;
  for (let i = 0; i < selig.points.n; i++) {
    maxErr = Math.max(
      maxErr,
      Math.abs(selig.points.x[i] - led.points.x[i]),
      Math.abs(selig.points.y[i] - led.points.y[i])
    );
  }
  assert.ok(maxErr < 1e-6, `Expected round-trip error < 1e-6, got ${maxErr}`);
});

test('Parser rejects empty, degenerate, and self-intersecting .dat inputs', () => {
  assert.throws(() => parseAirfoilDatText(''), /Empty/);
  assert.throws(() => parseAirfoilDatText('NO COORDS\nhello\nworld'), /No numeric/);

  // Collapsed flat line (10 unique points, zero thickness)
  const flatLine = ['FLAT', '1.0 0.0', '0.8 0.0', '0.6 0.0', '0.4 0.0', '0.2 0.0', '0.0 0.0', '0.25 0.0', '0.5 0.0', '0.75 0.0', '1.0 0.0'].join('\n');
  assert.throws(() => parseAirfoilDatText(flatLine), /too thin|nearly zero/);

  // Self-intersecting bowtie contour
  const bowtie = [
    'BOWTIE',
    '1.0 0.02',
    '0.7 0.08',
    '0.3 -0.08',
    '0.0 0.0',
    '0.3 0.08',
    '0.7 -0.08',
    '1.0 -0.02',
    '1.0 -0.01',
    '0.95 -0.025',
    '0.9 -0.03',
  ].join('\n');
  assert.throws(() => parseAirfoilDatText(bowtie), /Self-intersecting/);
});

test('Cosine and curvature repaneling both produce monotonic CW contours', () => {
  const geom = generateNacaPoints(buildNaca4Code(4, 4, 12));
  assert.equal(geom.name, 'NACA 4412');

  for (const mode of ['curvature', 'cosine'] as const) {
    const panels = makeAirfoilPanels(geom.points, 120, mode);
    assert.equal(panels.N, 121);
    assert.ok(Number.isFinite(panels.x[0]) && Number.isFinite(panels.y[0]));
    for (let i = 1; i < panels.N; i++) {
      assert.ok(panels.s[i] > panels.s[i - 1], `Non-monotonic s in ${mode} mode at i=${i}`);
    }
  }
});

test('Chord normalization handles unscaled .dat coordinates', () => {
  const base = parseAirfoilDatText(CLARK_Y_DAT);
  const lines = ['SCALED CLARK Y'];
  for (let i = base.points.n - 1; i >= 0; i--) {
    lines.push(`${(base.points.x[i] * 250 + 10).toFixed(4)} ${(base.points.y[i] * 250).toFixed(4)}`);
  }
  const scaled = parseAirfoilDatText(lines.join('\n'));
  assert.equal(scaled.chord, 1.0);
  assert.ok(scaled.warnings.length >= 1);
  assert.ok(Math.abs(Math.min(...scaled.points.x)) < 1e-6);
  assert.ok(Math.abs(Math.max(...scaled.points.x) - 1.0) < 1e-6);
});
