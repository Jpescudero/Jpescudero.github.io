/**
 * 2D uniform staggered MAC (Marker-and-Cell) grid and solid masking.
 * Exact port of `src/fdm_flow/grid.py`.
 */

import type { MACGrid } from './types.ts';

export function createMACGrid(
  nx: number,
  ny: number,
  lx = 1.0,
  ly = 1.0,
  solidInput?: Uint8Array | null
): MACGrid {
  if (nx < 4 || ny < 4) {
    throw new Error('Grid resolution must be at least 4x4.');
  }
  if (lx <= 0.0 || ly <= 0.0) {
    throw new Error('Domain lengths lx and ly must be positive.');
  }

  const dx = lx / nx;
  const dy = ly / ny;
  const nCells = ny * nx;

  const solidMask = new Uint8Array(nCells);
  const fluidMask = new Uint8Array(nCells);
  let hasSolid = false;

  if (solidInput) {
    if (solidInput.length !== nCells) {
      throw new Error(`solidMask must have length ${nCells}, got ${solidInput.length}.`);
    }
    for (let k = 0; k < nCells; k++) {
      const s = solidInput[k] ? 1 : 0;
      solidMask[k] = s;
      fluidMask[k] = s ? 0 : 1;
      if (s) hasSolid = true;
    }
  } else {
    fluidMask.fill(1);
  }

  // Interior active velocity faces strictly separate two fluid cells.
  const uActive = new Uint8Array(ny * (nx + 1));
  for (let j = 0; j < ny; j++) {
    const rowCell = j * nx;
    const rowU = j * (nx + 1);
    for (let i = 1; i < nx; i++) {
      uActive[rowU + i] = fluidMask[rowCell + i - 1] & fluidMask[rowCell + i];
    }
  }

  const vActive = new Uint8Array((ny + 1) * nx);
  for (let j = 1; j < ny; j++) {
    const rowBelow = (j - 1) * nx;
    const rowAbove = j * nx;
    const rowV = j * nx;
    for (let i = 0; i < nx; i++) {
      vActive[rowV + i] = fluidMask[rowBelow + i] & fluidMask[rowAbove + i];
    }
  }

  const xc = new Float64Array(nx);
  const xu = new Float64Array(nx + 1);
  const xv = new Float64Array(nx);
  for (let i = 0; i < nx; i++) {
    const xCenter = (i + 0.5) * dx;
    xc[i] = xCenter;
    xv[i] = xCenter;
    xu[i] = i * dx;
  }
  xu[nx] = nx * dx;

  const yc = new Float64Array(ny);
  const yu = new Float64Array(ny);
  const yv = new Float64Array(ny + 1);
  for (let j = 0; j < ny; j++) {
    const yCenter = (j + 0.5) * dy;
    yc[j] = yCenter;
    yu[j] = yCenter;
    yv[j] = j * dy;
  }
  yv[ny] = ny * dy;

  return {
    nx,
    ny,
    lx,
    ly,
    dx,
    dy,
    xc,
    yc,
    xu,
    yu,
    xv,
    yv,
    solidMask,
    fluidMask,
    hasSolid,
    uActive,
    vActive,
  };
}
