/**
 * Parametric case specifications for 2D MAC incompressible flow benchmarks.
 * Exact port of `src/fdm_flow/cases.py`.
 */

import { createMACGrid } from './grid.ts';
import type { BoundaryCondition, CaseSpec } from './types.ts';

function parabolicProfile(y: Float64Array, y0: number, y1: number, meanU: number): Float64Array {
  const h = y1 - y0;
  if (h <= 0.0) {
    throw new Error('Inlet channel height must be positive.');
  }
  const out = new Float64Array(y.length);
  for (let j = 0; j < y.length; j++) {
    const yv = y[j];
    if (yv >= y0 && yv <= y1) {
      const eta = (yv - y0) / h;
      out[j] = 6.0 * meanU * eta * (1.0 - eta);
    }
  }
  return out;
}

export function makeCavityCase(
  reynolds: number,
  nx = 64,
  ny?: number,
  lidVelocity = 1.0,
  lx = 1.0,
  ly = 1.0
): CaseSpec {
  if (reynolds <= 0) throw new Error('Reynolds number must be positive.');
  const nyResolved = ny ?? nx;
  const grid = createMACGrid(nx, nyResolved, lx, ly);
  return {
    kind: 'cavity',
    name: 'lid_driven_cavity',
    grid,
    reynolds,
    west: { kind: 'wall', u: 0.0, v: 0.0 },
    east: { kind: 'wall', u: 0.0, v: 0.0 },
    south: { kind: 'wall', u: 0.0, v: 0.0 },
    north: { kind: 'wall', u: lidVelocity, v: 0.0 },
    hasOutlet: false,
    referenceVelocity: lidVelocity,
    referenceLength: lx,
    metadata: {
      benchmark: 'Ghia, Ghia & Shin (1982)',
      reDefinition: 'U_lid · L / ν',
    },
  };
}

export interface BfsOptions {
  nx?: number;
  ny?: number;
  channelHeight?: number;
  stepHeight?: number;
  inletLength?: number;
  downstreamLength?: number;
  meanInletVelocity?: number;
}

export function makeBackwardFacingStepCase(reynolds: number, opts: BfsOptions = {}): CaseSpec {
  if (reynolds <= 0) throw new Error('Reynolds number must be positive.');
  const nx = opts.nx ?? 240;
  const ny = opts.ny ?? 40;
  const channelHeight = opts.channelHeight ?? 1.0;
  const stepHeight = opts.stepHeight ?? 0.5;
  const inletLength = opts.inletLength ?? 0.0;
  const downstreamLength = opts.downstreamLength ?? 30.0;
  const meanInletVelocity = opts.meanInletVelocity ?? 1.0;

  if (!(0.0 < stepHeight && stepHeight < channelHeight)) {
    throw new Error('stepHeight must satisfy 0 < stepHeight < channelHeight.');
  }
  if (inletLength < 0.0 || downstreamLength <= 0.0) {
    throw new Error('inletLength >= 0 and downstreamLength > 0 are required.');
  }

  const lx = inletLength + downstreamLength;
  const ly = channelHeight;
  const dy = ly / ny;
  let jStep = Math.round(stepHeight / dy);
  jStep = Math.max(1, Math.min(ny - 2, jStep));
  const hActual = jStep * dy;

  const dx = lx / nx;
  const iStep = inletLength > 0.0 ? Math.round(inletLength / dx) : 0;
  const xStep = iStep * dx;

  let solid: Uint8Array | null = null;
  if (iStep > 0) {
    solid = new Uint8Array(ny * nx);
    for (let j = 0; j < jStep; j++) {
      for (let i = 0; i < iStep; i++) {
        solid[j * nx + i] = 1;
      }
    }
  }

  const grid = createMACGrid(nx, ny, lx, ly, solid);
  const uIn = parabolicProfile(grid.yu, hActual, ly, meanInletVelocity);
  for (let j = 0; j < jStep; j++) uIn[j] = 0.0;

  const targetQ = meanInletVelocity * (ly - hActual);
  let actualQ = 0.0;
  for (let j = jStep; j < ny; j++) actualQ += uIn[j] * grid.dy;
  if (actualQ > 0.0) {
    const scale = targetQ / actualQ;
    for (let j = jStep; j < ny; j++) uIn[j] *= scale;
  }

  const er = ly / (ly - hActual);
  const west: BoundaryCondition = { kind: 'inlet', u: uIn, v: 0.0 };
  const east: BoundaryCondition = { kind: 'outlet', u: 0.0, v: 0.0 };
  const south: BoundaryCondition = { kind: 'wall', u: 0.0, v: 0.0 };
  const north: BoundaryCondition = { kind: 'wall', u: 0.0, v: 0.0 };

  return {
    kind: 'bfs',
    name: 'backward_facing_step',
    grid,
    reynolds,
    west,
    east,
    south,
    north,
    hasOutlet: true,
    referenceVelocity: meanInletVelocity,
    referenceLength: ly,
    metadata: {
      benchmark: 'Gartling (1990) / Erturk (2008)',
      reDefinition: 'U_mean · H / ν (= Re_Dh at ER = 2)',
      expansionRatio: er,
      stepHeight: hActual,
      channelHeight: ly,
      xStep,
      jStep,
      iStep,
      meanInletVelocity,
    },
  };
}

export interface FfsOptions {
  nx?: number;
  ny?: number;
  channelHeight?: number;
  stepHeight?: number;
  upstreamLength?: number;
  downstreamLength?: number;
  meanInletVelocity?: number;
}

export function makeForwardFacingStepCase(reynolds: number, opts: FfsOptions = {}): CaseSpec {
  if (reynolds <= 0) throw new Error('Reynolds number must be positive.');
  const nx = opts.nx ?? 200;
  const ny = opts.ny ?? 40;
  const channelHeight = opts.channelHeight ?? 1.0;
  const stepHeight = opts.stepHeight ?? 0.5;
  const upstreamLength = opts.upstreamLength ?? 6.0;
  const downstreamLength = opts.downstreamLength ?? 14.0;
  const meanInletVelocity = opts.meanInletVelocity ?? 1.0;

  if (!(0.0 < stepHeight && stepHeight < channelHeight)) {
    throw new Error('stepHeight must satisfy 0 < stepHeight < channelHeight.');
  }
  if (upstreamLength <= 0.0 || downstreamLength <= 0.0) {
    throw new Error('upstreamLength and downstreamLength must be positive.');
  }

  const lx = upstreamLength + downstreamLength;
  const ly = channelHeight;
  const dx = lx / nx;
  const dy = ly / ny;

  const jStep = Math.max(1, Math.min(ny - 2, Math.round(stepHeight / dy)));
  const iStep = Math.max(2, Math.min(nx - 2, Math.round(upstreamLength / dx)));
  const hActual = jStep * dy;
  const xStep = iStep * dx;

  const solid = new Uint8Array(ny * nx);
  for (let j = 0; j < jStep; j++) {
    for (let i = iStep; i < nx; i++) {
      solid[j * nx + i] = 1;
    }
  }

  const grid = createMACGrid(nx, ny, lx, ly, solid);
  const uIn = parabolicProfile(grid.yu, 0.0, ly, meanInletVelocity);
  const targetQ = meanInletVelocity * ly;
  let actualQ = 0.0;
  for (let j = 0; j < ny; j++) actualQ += uIn[j] * grid.dy;
  if (actualQ > 0.0) {
    const scale = targetQ / actualQ;
    for (let j = 0; j < ny; j++) uIn[j] *= scale;
  }

  const cr = ly / (ly - hActual);
  return {
    kind: 'ffs',
    name: 'forward_facing_step',
    grid,
    reynolds,
    west: { kind: 'inlet', u: uIn, v: 0.0 },
    east: { kind: 'outlet', u: 0.0, v: 0.0 },
    south: { kind: 'wall', u: 0.0, v: 0.0 },
    north: { kind: 'wall', u: 0.0, v: 0.0 },
    hasOutlet: true,
    referenceVelocity: meanInletVelocity * cr * 1.5,
    referenceLength: ly,
    metadata: {
      benchmark: '2D Poiseuille FFS (Dual Separation & Poiseuille Recovery)',
      reDefinition: 'U_mean,in · H / ν',
      contractionRatio: cr,
      stepHeight: hActual,
      channelHeight: ly,
      xStep,
      jStep,
      iStep,
      meanInletVelocity,
    },
  };
}

export function makeChannelCase(
  reynolds: number,
  nx = 100,
  ny = 48,
  channelLength = 25.0,
  channelHeight = 1.0,
  meanInletVelocity = 1.0
): CaseSpec {
  if (reynolds <= 0) throw new Error('Reynolds number must be positive.');
  const grid = createMACGrid(nx, ny, channelLength, channelHeight);
  const uIn = parabolicProfile(grid.yu, 0.0, channelHeight, meanInletVelocity);
  const targetQ = meanInletVelocity * channelHeight;
  let actualQ = 0.0;
  for (let j = 0; j < ny; j++) actualQ += uIn[j] * grid.dy;
  if (actualQ > 0.0) {
    const scale = targetQ / actualQ;
    for (let j = 0; j < ny; j++) uIn[j] *= scale;
  }

  return {
    kind: 'channel',
    name: 'plane_channel',
    grid,
    reynolds,
    west: { kind: 'inlet', u: uIn, v: 0.0 },
    east: { kind: 'outlet', u: 0.0, v: 0.0 },
    south: { kind: 'wall', u: 0.0, v: 0.0 },
    north: { kind: 'wall', u: 0.0, v: 0.0 },
    hasOutlet: true,
    referenceVelocity: meanInletVelocity,
    referenceLength: channelHeight,
    metadata: {
      benchmark: 'Dean (1978) / Kim, Moin & Moser (1987)',
      reDefinition: 'U_mean · H / ν',
      channelHeight,
      channelLength,
      meanInletVelocity,
    },
  };
}
