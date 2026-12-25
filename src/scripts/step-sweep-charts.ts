/**
 * HiDPI Canvas 2D renderers for the Pyodide BFS/FFS Step-Height Lab:
 *   1) `drawStepFieldViewport`: 2D scalar field (`|u|`, `p`, `ω`), Marching-Squares
 *      streamfunction `ψ` contours (highlighting recirculation `ψ < 0` and optional
 *      upper-wall `ψ > q_in` bubbles), hatched solid step mask, free-slip / no-slip
 *      top boundary cue, and separation/reattachment markers.
 *   2) `drawStepTrendChart`: Dual-axis accumulated sweep comparison vs `h/H`:
 *        - BFS: `x₁/H` and `x₁/h` vs `h/H`
 *        - FFS: `Δp` and `u_max` vs `h/H` with theoretical `1.5 · CR` curve
 *   3) `drawStepWallCfChart`: Skin friction `Cf(x)` along bottom, step-top (FFS),
 *      and upper wall (BFS `top_bc="wall"`).
 */

import type {
  StepCaseEntry,
  StepFieldVariable,
  StepGeometry,
  StepTopBc,
  StepTrendPoint,
} from '@/lib/simulations/stepSweepTypes.ts';
import { getFdmPalette, resizeCanvasHiDPI } from './fdm-viewport.ts';

type RgbStop = [number, number, number, number];

const SPEED_STOPS_DARK: RgbStop[] = [
  [0.0, 13, 19, 33],
  [0.22, 29, 45, 68],
  [0.48, 52, 98, 136],
  [0.72, 86, 182, 222],
  [0.9, 232, 168, 102],
  [1.0, 232, 122, 72],
];

const SPEED_STOPS_LIGHT: RgbStop[] = [
  [0.0, 240, 235, 216],
  [0.25, 184, 203, 220],
  [0.52, 88, 130, 166],
  [0.78, 29, 58, 92],
  [0.92, 186, 98, 54],
  [1.0, 214, 92, 42],
];

const DIVERGING_STOPS_DARK: RgbStop[] = [
  [0.0, 56, 189, 248],
  [0.28, 42, 84, 126],
  [0.5, 20, 30, 50],
  [0.72, 152, 78, 50],
  [1.0, 238, 138, 82],
];

const DIVERGING_STOPS_LIGHT: RgbStop[] = [
  [0.0, 2, 132, 199],
  [0.28, 125, 178, 214],
  [0.5, 242, 237, 222],
  [0.72, 224, 154, 114],
  [1.0, 196, 76, 34],
];

function sampleColormap(stops: RgbStop[], tRaw: number): [number, number, number] {
  const t = tRaw < 0 ? 0 : tRaw > 1 ? 1 : tRaw;
  for (let k = 0; k < stops.length - 1; k++) {
    const s0 = stops[k];
    const s1 = stops[k + 1];
    if (t >= s0[0] && t <= s1[0]) {
      const f = (t - s0[0]) / Math.max(s1[0] - s0[0], 1e-6);
      return [
        (s0[1] + f * (s1[1] - s0[1])) | 0,
        (s0[2] + f * (s1[2] - s0[2])) | 0,
        (s0[3] + f * (s1[3] - s0[3])) | 0,
      ];
    }
  }
  const last = stops[stops.length - 1];
  return [last[1], last[2], last[3]];
}

function getStops(mode: StepFieldVariable, isDark: boolean): RgbStop[] {
  if (mode === 'speed') return isDark ? SPEED_STOPS_DARK : SPEED_STOPS_LIGHT;
  return isDark ? DIVERGING_STOPS_DARK : DIVERGING_STOPS_LIGHT;
}

function drawHatchedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  fill: string,
  hatch: string,
  stroke: string
): void {
  if (w <= 0 || h <= 0) return;
  ctx.save();
  ctx.fillStyle = fill;
  ctx.fillRect(x, y, w, h);

  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();

  ctx.strokeStyle = hatch;
  ctx.lineWidth = 1;
  for (let d = -h; d < w + h; d += 9) {
    ctx.beginPath();
    ctx.moveTo(x + d, y);
    ctx.lineTo(x + d + h, y + h);
    ctx.stroke();
  }
  ctx.restore();

  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.4;
  ctx.strokeRect(x, y, w, h);
}

function bilinearSample2D(
  grid2d: number[][],
  solid: number[][],
  xs: number[],
  ys: number[],
  x: number,
  y: number
): number {
  const nx = xs.length;
  const ny = ys.length;
  const x0Dom = xs[0];
  const y0Dom = ys[0];
  const dx = nx > 1 ? xs[1] - xs[0] : 1;
  const dy = ny > 1 ? ys[1] - ys[0] : 1;

  const fx = (x - x0Dom) / dx;
  const fy = (y - y0Dom) / dy;
  const i0 = Math.max(0, Math.min(nx - 1, Math.floor(fx)));
  const j0 = Math.max(0, Math.min(ny - 1, Math.floor(fy)));
  const i1 = Math.min(nx - 1, i0 + 1);
  const j1 = Math.min(ny - 1, j0 + 1);
  const tx = Math.max(0, Math.min(1, fx - i0));
  const ty = Math.max(0, Math.min(1, fy - j0));

  let sum = 0;
  let wSum = 0;
  const add = (j: number, i: number, w: number) => {
    if (!solid[j][i]) {
      sum += w * grid2d[j][i];
      wSum += w;
    }
  };
  add(j0, i0, (1 - tx) * (1 - ty));
  add(j0, i1, tx * (1 - ty));
  add(j1, i0, (1 - tx) * ty);
  add(j1, i1, tx * ty);
  return wSum > 1e-8 ? sum / wSum : 0;
}

/**
 * Marching-Squares iso-contours on cell-centered 2D `psi` array (`ny × nx`).
 * Skips quads touching any `solid == 1` cell so contours stay cleanly in fluid.
 */
function drawPsiContour2D(
  ctx: CanvasRenderingContext2D,
  psi: number[][],
  solid: number[][],
  xs: number[],
  ys: number[],
  level: number,
  xMin: number,
  xMax: number,
  toPxX: (x: number) => number,
  toPxY: (y: number) => number
): void {
  const ny = ys.length;
  const nx = xs.length;

  ctx.beginPath();
  for (let j = 0; j < ny - 1; j++) {
    const y0 = ys[j];
    const y1 = ys[j + 1];
    const dy = y1 - y0;

    for (let i = 0; i < nx - 1; i++) {
      const x0 = xs[i];
      const x1 = xs[i + 1];
      if (x1 < xMin || x0 > xMax) continue;
      if (
        solid[j][i] ||
        solid[j][i + 1] ||
        solid[j + 1][i + 1] ||
        solid[j + 1][i]
      ) {
        continue;
      }

      const p00 = psi[j][i] - level;
      const p10 = psi[j][i + 1] - level;
      const p11 = psi[j + 1][i + 1] - level;
      const p01 = psi[j + 1][i] - level;

      let code = 0;
      if (p00 >= 0) code |= 1;
      if (p10 >= 0) code |= 2;
      if (p11 >= 0) code |= 4;
      if (p01 >= 0) code |= 8;
      if (code === 0 || code === 15) continue;

      const dx = x1 - x0;
      const edgePt = (e: number): [number, number] => {
        if (e === 0) {
          const t = p00 / (p00 - p10 || 1e-16);
          return [toPxX(x0 + t * dx), toPxY(y0)];
        }
        if (e === 1) {
          const t = p10 / (p10 - p11 || 1e-16);
          return [toPxX(x1), toPxY(y0 + t * dy)];
        }
        if (e === 2) {
          const t = p01 / (p01 - p11 || 1e-16);
          return [toPxX(x0 + t * dx), toPxY(y1)];
        }
        const t = p00 / (p00 - p01 || 1e-16);
        return [toPxX(x0), toPxY(y0 + t * dy)];
      };

      const addSeg = (eA: number, eB: number) => {
        const [ax, ay] = edgePt(eA);
        const [bx, by] = edgePt(eB);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      };

      switch (code) {
        case 1:
        case 14:
          addSeg(3, 0);
          break;
        case 2:
        case 13:
          addSeg(0, 1);
          break;
        case 3:
        case 12:
          addSeg(3, 1);
          break;
        case 4:
        case 11:
          addSeg(1, 2);
          break;
        case 6:
        case 9:
          addSeg(0, 2);
          break;
        case 7:
        case 8:
          addSeg(3, 2);
          break;
        case 5: {
          const c = 0.25 * (p00 + p10 + p11 + p01);
          if (c >= 0) {
            addSeg(3, 2);
            addSeg(0, 1);
          } else {
            addSeg(3, 0);
            addSeg(1, 2);
          }
          break;
        }
        case 10: {
          const c = 0.25 * (p00 + p10 + p11 + p01);
          if (c >= 0) {
            addSeg(3, 0);
            addSeg(1, 2);
          } else {
            addSeg(3, 2);
            addSeg(0, 1);
          }
          break;
        }
      }
    }
  }
  ctx.stroke();
}

let offRaster: HTMLCanvasElement | null = null;
let offRasterKey = '';

function getStepWindowX(
  entry: StepCaseEntry,
  geometry: StepGeometry,
  zoomFocus: boolean
): [number, number] {
  const domMin = -entry.x_step;
  const domMax = entry.lx - entry.x_step;
  if (!zoomFocus) return [domMin, domMax];

  if (geometry === 'backward_facing_step') {
    const x1H = entry.scalars.x1_over_H ?? 5.0;
    const x3H = entry.scalars.x3_over_H ?? 0.0;
    const xEnd = Math.min(domMax, Math.max(10.0, Math.max(x1H, x3H) * 1.25));
    return [0, xEnd];
  }
  // FFS: step face is at x = 0 in shifted coordinates
  return [Math.max(domMin, -3.5), Math.min(domMax, 7.5)];
}

export interface StepFieldDrawOptions {
  geometry: StepGeometry;
  topBc: StepTopBc;
  variable: StepFieldVariable;
  showStreamlines: boolean;
  zoomFocus: boolean;
  cacheKey: string;
}

export function drawStepFieldViewport(
  canvas: HTMLCanvasElement,
  entry: StepCaseEntry | null,
  opts: StepFieldDrawOptions
): void {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return;
  const { width, height, ctx } = sized;
  const pal = getFdmPalette();

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  if (!entry) {
    ctx.font = '500 11px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      'Click "Compute" to launch Pyodide & solve the real Python MAC engine.',
      width * 0.5,
      height * 0.5 - 8
    );
    ctx.font = '400 10px "JetBrains Mono", monospace';
    ctx.fillText(
      'Runs fdm_flow (NumPy 2.x + SciPy splu) lazily inside a Web Worker.',
      width * 0.5,
      height * 0.5 + 12
    );
    return;
  }

  const { field } = entry;
  const { x: xs, y: ys, u, v, p, psi, omega, solid } = field;
  const ny = ys.length;
  const nx = xs.length;
  const dx = entry.lx / entry.nx;
  const dy = entry.ly / entry.ny;

  const [xMin, xMax] = getStepWindowX(entry, opts.geometry, opts.zoomFocus);
  const yMin = 0.0;
  const yMax = entry.ly;

  const padL = 44;
  const padR = 16;
  const padT = 30;
  const padB = 34;
  const availW = Math.max(60, width - padL - padR);
  const availH = Math.max(60, height - padT - padB);
  const plotH = Math.min(availH, Math.max(150, Math.floor(availW * 0.44)));
  const plotW = availW;
  const plotX = padL;
  const plotY = padT + Math.floor((availH - plotH) * 0.52);

  const toPxX = (x: number) => plotX + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * plotW;
  const toPxY = (y: number) => plotY + (1.0 - (y - yMin) / Math.max(yMax - yMin, 1e-9)) * plotH;

  // Build scalar 2D grid and value range inside current window
  let vMin = Infinity;
  let vMax = -Infinity;
  let unitLabel = '|u|';
  const scalarGrid: number[][] = Array.from({ length: ny }, () => new Array<number>(nx).fill(0));
  const absOmegas: number[] = [];

  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      if (solid[j][i]) continue;
      let val = 0;
      if (opts.variable === 'speed') {
        val = Math.hypot(u[j][i], v[j][i]);
      } else if (opts.variable === 'pressure') {
        val = p[j][i];
      } else {
        val = omega[j][i];
        if (xs[i] >= xMin && xs[i] <= xMax) {
          absOmegas.push(Math.abs(val));
        }
      }
      scalarGrid[j][i] = val;
      if (xs[i] >= xMin && xs[i] <= xMax) {
        if (val < vMin) vMin = val;
        if (val > vMax) vMax = val;
      }
    }
  }

  if (opts.variable === 'speed') {
    vMin = 0.0;
    vMax = Math.max(vMax, 0.2);
    unitLabel = '|u|';
  } else if (opts.variable === 'pressure') {
    if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
      vMin = -0.5;
      vMax = 0.5;
    } else if (Math.abs(vMax - vMin) < 1e-5) {
      vMax = vMin + 1e-4;
    }
    unitLabel = 'p*';
  } else {
    absOmegas.sort((a, b) => a - b);
    const p97 =
      absOmegas.length > 0 ? absOmegas[Math.min(absOmegas.length - 1, Math.floor(absOmegas.length * 0.97))] : 6.0;
    const cap = Math.max(2.0, Math.min(p97 * 1.15, 22.0));
    vMin = -cap;
    vMax = cap;
    unitLabel = 'ω*';
  }

  // Render bilinearly interpolated scalar raster
  if (!offRaster) offRaster = document.createElement('canvas');
  const rW = 240;
  const rH = 96;
  const key = `${opts.cacheKey}|${opts.variable}|${pal.isDark}|${xMin.toFixed(2)}|${xMax.toFixed(2)}`;
  const stops = getStops(opts.variable, pal.isDark);

  if (offRasterKey !== key || offRaster.width !== rW || offRaster.height !== rH) {
    offRasterKey = key;
    offRaster.width = rW;
    offRaster.height = rH;
    const octx = offRaster.getContext('2d')!;
    const img = octx.createImageData(rW, rH);
    const data = img.data;
    const x0Dom = -entry.x_step;

    for (let py = 0; py < rH; py++) {
      const y = yMax * (1.0 - (py + 0.5) / rH);
      const jCell = Math.max(0, Math.min(ny - 1, Math.floor(y / dy)));
      for (let px = 0; px < rW; px++) {
        const x = xMin + ((px + 0.5) / rW) * (xMax - xMin);
        const iCell = Math.max(0, Math.min(nx - 1, Math.floor((x - x0Dom) / dx)));
        const idx = (py * rW + px) * 4;
        if (solid[jCell][iCell]) {
          data[idx + 3] = 0;
          continue;
        }
        const val = bilinearSample2D(scalarGrid, solid, xs, ys, x, y);
        const t = (val - vMin) / Math.max(vMax - vMin, 1e-8);
        const [r, g, b] = sampleColormap(stops, t);
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 242;
      }
    }
    octx.putImageData(img, 0, 0);
  }

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(offRaster, plotX, plotY, plotW, plotH);
  ctx.restore();

  // Streamfunction contours ψ
  if (opts.showStreamlines) {
    let psiMin = 0;
    let psiMax = 0;
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        if (solid[j][i]) continue;
        const val = psi[j][i];
        if (val < psiMin) psiMin = val;
        if (val > psiMax) psiMax = val;
      }
    }
    const qIn = Math.max(entry.scalars.q_in ?? psiMax, 1e-4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    // Core streamlines (0 < ψ < q_in)
    ctx.strokeStyle = pal.isDark ? pal.streamMain : 'rgba(255, 252, 244, 0.72)';
    ctx.lineWidth = 1.1;
    const nCore = 9;
    for (let k = 1; k < nCore; k++) {
      const f = k / nCore;
      const shaped = f < 0.5 ? 0.5 * Math.pow(2 * f, 1.2) : 1 - 0.5 * Math.pow(2 * (1 - f), 1.2);
      drawPsiContour2D(ctx, psi, solid, xs, ys, qIn * shaped, xMin, xMax, toPxX, toPxY);
    }

    // Recirculation bubble contours (ψ < 0) highlighted in terracotta
    if (psiMin < -2e-5) {
      ctx.strokeStyle = pal.streamRecirc;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      drawPsiContour2D(ctx, psi, solid, xs, ys, -Math.min(1e-4, Math.abs(psiMin) * 0.15), xMin, xMax, toPxX, toPxY);
      ctx.setLineDash([]);

      ctx.lineWidth = 1.3;
      const nBub = Math.abs(psiMin) > 0.002 ? 4 : 2;
      for (let k = 1; k <= nBub; k++) {
        drawPsiContour2D(ctx, psi, solid, xs, ys, psiMin * (k / (nBub + 1)), xMin, xMax, toPxX, toPxY);
      }
    }

    // Upper-wall bubble contours (ψ > q_in, BFS with top_bc="wall")
    if (opts.topBc === 'wall' && psiMax > qIn + 2e-4) {
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 1.3;
      const excess = psiMax - qIn;
      for (let k = 1; k <= 3; k++) {
        drawPsiContour2D(ctx, psi, solid, xs, ys, qIn + excess * (k / 4), xMin, xMax, toPxX, toPxY);
      }
    }

    ctx.restore();
  }

  // Hatched solid step mask
  const hStep = entry.step_height;
  if (opts.geometry === 'backward_facing_step') {
    const ledgeW = 14;
    const stepTopY = toPxY(hStep);
    drawHatchedRect(
      ctx,
      plotX - ledgeW,
      stepTopY,
      ledgeW,
      plotY + plotH - stepTopY,
      pal.solidFill,
      pal.solidHatch,
      pal.solidStroke
    );
    // Inlet profile arrows (half-Poiseuille for slip, full parabola for wall)
    ctx.strokeStyle = pal.cyan;
    ctx.lineWidth = 1.15;
    const nArr = 4;
    for (let k = 1; k <= nArr; k++) {
      const f = k / (nArr + (opts.topBc === 'slip' ? 0.25 : 1));
      const y = hStep + f * (entry.ly - hStep);
      const uRel = opts.topBc === 'slip' ? f * (2 - f) : 4 * f * (1 - f);
      const py = toPxY(y);
      ctx.beginPath();
      ctx.moveTo(plotX - ledgeW, py);
      ctx.lineTo(plotX - ledgeW + 4 + 10 * uRel, py);
      ctx.stroke();
    }
  } else {
    // FFS solid block occupies x >= 0, y < hStep
    const sx = Math.max(plotX, toPxX(0));
    const sy = toPxY(hStep);
    if (sx < plotX + plotW) {
      drawHatchedRect(
        ctx,
        sx,
        sy,
        plotX + plotW - sx,
        plotY + plotH - sy,
        pal.solidFill,
        pal.solidHatch,
        pal.solidStroke
      );
    }
  }

  // Domain border (left, bottom, right solid; top dashed cyan if free-slip!)
  ctx.strokeStyle = pal.solidStroke;
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(plotX, plotY);
  ctx.lineTo(plotX, plotY + plotH);
  ctx.lineTo(plotX + plotW, plotY + plotH);
  ctx.lineTo(plotX + plotW, plotY);
  ctx.stroke();

  if (opts.topBc === 'slip') {
    ctx.save();
    ctx.strokeStyle = pal.cyan;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(plotX, plotY);
    ctx.lineTo(plotX + plotW, plotY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = '600 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.cyan;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('free-slip (v=0, ∂u/∂y=0)', plotX + 4, plotY - 5);
    ctx.restore();
  } else {
    ctx.strokeStyle = pal.solidStroke;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(plotX, plotY);
    ctx.lineTo(plotX + plotW, plotY);
    ctx.stroke();
    ctx.font = '600 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('no-slip wall (u=v=0)', plotX + 4, plotY - 5);
  }

  // Separation / reattachment markers
  ctx.font = '600 9px "JetBrains Mono", monospace';
  if (opts.geometry === 'backward_facing_step') {
    const x1H = entry.scalars.x1_over_H;
    const x1h = entry.scalars.x1_over_h;
    if (x1H != null && x1H >= xMin && x1H <= xMax) {
      const rx = toPxX(x1H);
      const ry = plotY + plotH;
      ctx.fillStyle = pal.accent;
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx - 4.5, ry + 7);
      ctx.lineTo(rx + 4.5, ry + 7);
      ctx.closePath();
      ctx.fill();

      const tag = `x₁/H=${x1H.toFixed(2)}` + (x1h != null ? ` (${x1h.toFixed(1)}h)` : '');
      const tw = ctx.measureText(tag).width;
      const lx = Math.min(plotX + plotW - tw * 0.5 - 6, Math.max(plotX + tw * 0.5 + 6, rx));
      const ly = ry - 14;
      ctx.fillStyle = pal.isDark ? 'rgba(13, 19, 33, 0.86)' : 'rgba(247, 243, 230, 0.90)';
      ctx.fillRect(lx - tw * 0.5 - 4, ly - 7, tw + 8, 13);
      ctx.fillStyle = pal.accent;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, lx, ly);
    }
    const x2H = entry.scalars.x2_over_H;
    const x3H = entry.scalars.x3_over_H;
    if (x2H != null && x3H != null && x2H <= xMax) {
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(toPxX(Math.max(xMin, x2H)), plotY + 1.5);
      ctx.lineTo(toPxX(Math.min(xMax, x3H)), plotY + 1.5);
      ctx.stroke();
    }
  } else {
    const xSep = entry.scalars.x_sep_upstream_over_h;
    const yAtt = entry.scalars.y_reattach_step_over_h;
    const xTop = entry.scalars.x_reattach_top_over_h;

    if (xSep != null) {
      const xsPos = -xSep * hStep;
      if (xsPos >= xMin && xsPos <= xMax) {
        const px = toPxX(xsPos);
        const py = plotY + plotH;
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        ctx.fillStyle = pal.isDark ? 'rgba(13,19,33,0.85)' : 'rgba(247,243,230,0.9)';
        const lbl = `x_sep=${xSep.toFixed(2)}h`;
        const tw = ctx.measureText(lbl).width;
        ctx.fillRect(px - tw - 8, py - 19, tw + 6, 12);
        ctx.fillStyle = pal.accent;
        ctx.fillText(lbl, px - 5, py - 9);
      }
    }
    if (yAtt != null) {
      const px = toPxX(0);
      const py = toPxY(yAtt * hStep);
      ctx.fillStyle = pal.ok;
      ctx.beginPath();
      ctx.moveTo(px, py - 4);
      ctx.lineTo(px + 4, py);
      ctx.lineTo(px, py + 4);
      ctx.lineTo(px - 4, py);
      ctx.closePath();
      ctx.fill();
    }
    if (xTop != null) {
      const xrPos = xTop * hStep;
      if (xrPos >= xMin && xrPos <= xMax) {
        const px = toPxX(xrPos);
        const py = toPxY(hStep);
        ctx.fillStyle = pal.cyan;
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fill();
        const lbl = `x_top=${xTop.toFixed(2)}h`;
        const tw = ctx.measureText(lbl).width;
        const bx = Math.min(plotX + plotW - tw - 8, px + 6);
        ctx.fillStyle = pal.isDark ? 'rgba(13,19,33,0.85)' : 'rgba(247,243,230,0.9)';
        ctx.fillRect(bx - 3, py - 19, tw + 6, 12);
        ctx.fillStyle = pal.cyan;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(lbl, bx, py - 9);
      }
    }
  }

  // Axis ticks & labels
  ctx.fillStyle = pal.textMuted;
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yTickPad = opts.geometry === 'backward_facing_step' ? 18 : 7;
  for (const yf of [0, 0.5, 1.0]) {
    ctx.fillText((yf * yMax).toFixed(1), plotX - yTickPad, toPxY(yf * yMax));
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let k = 0; k <= 5; k++) {
    const xv = xMin + (k / 5) * (xMax - xMin);
    const txt =
      opts.geometry === 'forward_facing_step' && xv > 0.01 ? `+${xv.toFixed(1)}` : xv.toFixed(1);
    ctx.fillText(txt, toPxX(xv), plotY + plotH + 7);
  }
  ctx.fillText(
    opts.geometry === 'backward_facing_step' ? 'x / H' : '(x − x_step) / H',
    plotX + plotW * 0.5,
    plotY + plotH + 20
  );

  // Horizontal colorbar (top-right)
  const cbW = 86;
  const cbH = 6;
  const cbX = plotX + plotW - cbW;
  const cbY = plotY - 13;
  const grad = ctx.createLinearGradient(cbX, 0, cbX + cbW, 0);
  for (const [pos, r, g, b] of stops) {
    grad.addColorStop(pos, `rgb(${r}, ${g}, ${b})`);
  }
  ctx.fillStyle = grad;
  ctx.fillRect(cbX, cbY, cbW, cbH);
  ctx.strokeStyle = pal.axis;
  ctx.lineWidth = 0.8;
  ctx.strokeRect(cbX, cbY, cbW, cbH);

  ctx.font = '500 8.5px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  ctx.fillStyle = pal.textMuted;
  ctx.fillText(`${unitLabel} [${vMin.toFixed(2)}..${vMax.toFixed(2)}]`, cbX - 5, cbY + cbH * 0.5);
}

/**
 * Dual-axis accumulated sweep comparison chart vs `h/H`.
 */
export function drawStepTrendChart(
  canvas: HTMLCanvasElement,
  geometry: StepGeometry,
  points: StepTrendPoint[],
  activeCacheKey: string | null,
  contextLabel: string
): void {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return;
  const { width, height, ctx } = sized;
  const pal = getFdmPalette();

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  const padL = 48;
  const padR = 50;
  const padT = 34;
  const padB = 36;
  const plotW = Math.max(60, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);
  const plotX = padL;
  const plotY = padT;

  const xMin = 0.15;
  const xMax = 0.65;
  const toX = (h: number) => plotX + ((h - xMin) / (xMax - xMin)) * plotW;

  const sorted = [...points].sort((a, b) => a.stepHeight - b.stepHeight);

  // Compute left and right Y-axis domains
  let lMin = 0;
  let lMax = geometry === 'backward_facing_step' ? 20 : 6.5;
  let rMin = 0;
  let rMax = geometry === 'backward_facing_step' ? 35 : 4.5;

  if (sorted.length > 0) {
    if (geometry === 'backward_facing_step') {
      const valsH = sorted.map((p) => p.x1OverH).filter((v): v is number => v !== null);
      const valsh = sorted.map((p) => p.x1Overh).filter((v): v is number => v !== null);
      if (valsH.length > 0) lMax = Math.max(5, Math.max(...valsH) * 1.18);
      if (valsh.length > 0) rMax = Math.max(10, Math.max(...valsh) * 1.18);
    } else {
      const dps = sorted.map((p) => p.pressureDrop);
      const uMaxs = sorted.map((p) => p.uMax);
      lMin = Math.min(0, Math.min(...dps) * 1.1);
      lMax = Math.max(1.0, Math.max(...dps) * 1.18);
      rMin = 1.0;
      rMax = Math.max(4.5, Math.max(...uMaxs) * 1.12);
    }
  } else if (geometry === 'forward_facing_step') {
    rMin = 1.0;
    rMax = 4.6;
  }

  const toYL = (v: number) => plotY + (1.0 - (v - lMin) / Math.max(lMax - lMin, 1e-6)) * plotH;
  const toYR = (v: number) => plotY + (1.0 - (v - rMin) / Math.max(rMax - rMin, 1e-6)) * plotH;

  // Grid
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const py = plotY + (k / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(plotX, py);
    ctx.lineTo(plotX + plotW, py);
    ctx.stroke();
  }
  for (let h = 0.2; h <= 0.601; h += 0.1) {
    const px = toX(h);
    ctx.beginPath();
    ctx.moveTo(px, plotY);
    ctx.lineTo(px, plotY + plotH);
    ctx.stroke();
  }

  ctx.strokeStyle = pal.axis;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  // Left & right tick labels
  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const py = plotY + (k / 4) * plotH;
    const lv = lMax - (k / 4) * (lMax - lMin);
    const rv = rMax - (k / 4) * (rMax - rMin);
    ctx.fillStyle = pal.accent;
    ctx.textAlign = 'right';
    ctx.fillText(lv.toFixed(1), plotX - 6, py);
    ctx.fillStyle = pal.cyan;
    ctx.textAlign = 'left';
    ctx.fillText(rv.toFixed(1), plotX + plotW + 6, py);
  }

  // X ticks
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let h = 0.2; h <= 0.601; h += 0.1) {
    ctx.fillText(h.toFixed(2), toX(h), plotY + plotH + 6);
  }
  ctx.fillText('Step Height Ratio h / H', plotX + plotW * 0.5, plotY + plotH + 20);

  // Axis headers & context subtitle
  ctx.font = '600 9px "JetBrains Mono", monospace';
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'left';
  ctx.fillStyle = pal.accent;
  ctx.fillText(geometry === 'backward_facing_step' ? 'x₁ / H' : 'Δp', plotX, plotY - 6);
  ctx.textAlign = 'right';
  ctx.fillStyle = pal.cyan;
  ctx.fillText(
    geometry === 'backward_facing_step' ? 'x₁ / h' : 'u_max (dashed: 1.5·CR)',
    plotX + plotW,
    plotY - 6
  );

  ctx.textAlign = 'center';
  ctx.fillStyle = pal.textMuted;
  ctx.font = '500 8.5px "JetBrains Mono", monospace';
  ctx.fillText(contextLabel, plotX + plotW * 0.5, plotY - 19);

  // FFS theoretical curve: u_max = 1.5 * CR = 1.5 / (1 - h/H)
  if (geometry === 'forward_facing_step') {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();
    ctx.strokeStyle = pal.ok;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let k = 0; k <= 50; k++) {
      const h = xMin + (k / 50) * (xMax - xMin);
      const uTheory = 1.5 / (1.0 - h);
      const px = toX(h);
      const py = toYR(uTheory);
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  if (sorted.length === 0) {
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      'No solved points yet for this configuration.',
      plotX + plotW * 0.5,
      plotY + plotH * 0.5 - 7
    );
    ctx.font = '400 9.5px "JetBrains Mono", monospace';
    ctx.fillText(
      'Click "Compute" or "Run Sweep (0.20–0.60)".',
      plotX + plotW * 0.5,
      plotY + plotH * 0.5 + 10
    );
    return;
  }

  // Draw Left & Right curves with dynamic anti-overlap label placement
  const drawSeries = (
    pts: Array<{ x: number; y: number; active: boolean; above: boolean }>,
    toY: (v: number) => number,
    color: string
  ) => {
    if (pts.length >= 2) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      pts.forEach((pt, idx) => {
        const px = toX(pt.x);
        const py = toY(pt.y);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    for (const pt of pts) {
      const px = toX(pt.x);
      const py = toY(pt.y);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(px, py, pt.active ? 5.2 : 3.4, 0, Math.PI * 2);
      ctx.fill();
      if (pt.active) {
        ctx.strokeStyle = pal.text;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(px, py, 7.6, 0, Math.PI * 2);
        ctx.stroke();
      }
      if (pts.length <= 7 || pt.active) {
        ctx.font = '600 8.5px "JetBrains Mono", monospace';
        ctx.fillStyle = color;
        ctx.textAlign = 'center';
        ctx.textBaseline = pt.above ? 'bottom' : 'top';
        const gap = pt.active ? 11 : 8;
        const rawY = py + (pt.above ? -gap : gap);
        const clampedY = pt.above
          ? Math.max(plotY + 11, rawY)
          : Math.min(plotY + plotH - 11, rawY);
        ctx.fillText(pt.y.toFixed(2), px, clampedY);
      }
    }
  };

  if (geometry === 'backward_facing_step') {
    const leftPts = sorted
      .filter((p) => p.x1OverH !== null)
      .map((p) => {
        const yL = p.x1OverH as number;
        const pyL = toYL(yL);
        const pyR = p.x1Overh !== null ? toYR(p.x1Overh) : pyL + 1;
        return { x: p.stepHeight, y: yL, active: p.cacheKey === activeCacheKey, above: pyL <= pyR };
      });
    const rightPts = sorted
      .filter((p) => p.x1Overh !== null)
      .map((p) => {
        const yR = p.x1Overh as number;
        const pyR = toYR(yR);
        const pyL = p.x1OverH !== null ? toYL(p.x1OverH) : pyR + 1;
        return { x: p.stepHeight, y: yR, active: p.cacheKey === activeCacheKey, above: pyR < pyL };
      });
    drawSeries(leftPts, toYL, pal.accent);
    drawSeries(rightPts, toYR, pal.cyan);
  } else {
    const leftPts = sorted.map((p) => {
      const pyL = toYL(p.pressureDrop);
      const pyR = toYR(p.uMax);
      return {
        x: p.stepHeight,
        y: p.pressureDrop,
        active: p.cacheKey === activeCacheKey,
        above: pyL <= pyR,
      };
    });
    const rightPts = sorted.map((p) => {
      const pyL = toYL(p.pressureDrop);
      const pyR = toYR(p.uMax);
      return {
        x: p.stepHeight,
        y: p.uMax,
        active: p.cacheKey === activeCacheKey,
        above: pyR < pyL,
      };
    });
    drawSeries(leftPts, toYL, pal.accent);
    drawSeries(rightPts, toYR, pal.cyan);
  }
}

/**
 * Secondary tab renderer for wall skin friction Cf(x) from the Pyodide bundle.
 */
export function drawStepWallCfChart(
  canvas: HTMLCanvasElement,
  entry: StepCaseEntry | null,
  geometry: StepGeometry,
  zoomFocus: boolean
): void {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return;
  const { width, height, ctx } = sized;
  const pal = getFdmPalette();

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  if (!entry) {
    ctx.font = '500 10px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Run Compute to inspect wall skin friction Cf(x).', width * 0.5, height * 0.5);
    return;
  }

  const [xMin, xMax] = getStepWindowX(entry, geometry, zoomFocus);
  const { wall_cf } = entry;
  const allSeries: Array<{ x: number[]; y: number[]; color: string; dash: number[]; label: string }> = [
    { x: wall_cf.x_south, y: wall_cf.cf_south, color: pal.accent, dash: [], label: 'South Wall' },
  ];
  if (wall_cf.x_top && wall_cf.cf_top) {
    allSeries.push({
      x: wall_cf.x_top,
      y: wall_cf.cf_top,
      color: pal.cyan,
      dash: [],
      label: 'Step Top',
    });
  } else if (wall_cf.x_north && wall_cf.cf_north) {
    allSeries.push({
      x: wall_cf.x_north,
      y: wall_cf.cf_north,
      color: pal.cyan,
      dash: [4, 3],
      label: 'Upper Wall',
    });
  }

  let lo = 0;
  let hi = 0.01;
  for (const s of allSeries) {
    for (let k = 0; k < s.x.length; k++) {
      if (s.x[k] < xMin || s.x[k] > xMax) continue;
      if (s.y[k] < lo) lo = s.y[k];
      if (s.y[k] > hi) hi = s.y[k];
    }
  }
  const pad = 0.14 * Math.max(hi - lo, 0.01);
  const yMin = lo - pad;
  const yMax = hi + pad;

  const padL = 54;
  const padR = 18;
  const padT = 30;
  const padB = 34;
  const plotW = Math.max(60, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);
  const plotX = padL;
  const plotY = padT;
  const toX = (x: number) => plotX + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * plotW;
  const toY = (y: number) => plotY + (1.0 - (y - yMin) / Math.max(yMax - yMin, 1e-9)) * plotH;

  ctx.strokeStyle = pal.grid;
  for (let k = 0; k <= 4; k++) {
    const py = plotY + (k / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(plotX, py);
    ctx.lineTo(plotX + plotW, py);
    ctx.stroke();
  }
  if (yMin < 0 && yMax > 0) {
    const y0 = toY(0);
    ctx.strokeStyle = pal.axis;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(plotX, y0);
    ctx.lineTo(plotX + plotW, y0);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const cfTheory = entry.scalars.cf_outlet_theory;
  if (cfTheory >= yMin && cfTheory <= yMax) {
    const py = toY(cfTheory);
    ctx.strokeStyle = pal.ok;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(plotX, py);
    ctx.lineTo(plotX + plotW, py);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotX, plotY, plotW, plotH);
  ctx.clip();
  for (const s of allSeries) {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2.0;
    ctx.setLineDash(s.dash);
    ctx.beginPath();
    let started = false;
    for (let k = 0; k < s.x.length; k++) {
      if (s.x[k] < xMin || s.x[k] > xMax) continue;
      const px = toX(s.x[k]);
      const py = toY(s.y[k]);
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();

  ctx.strokeStyle = pal.axis;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const v = yMax - (k / 4) * (yMax - yMin);
    ctx.fillText(v.toFixed(3), plotX - 6, plotY + (k / 4) * plotH);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let k = 0; k <= 5; k++) {
    const xv = xMin + (k / 5) * (xMax - xMin);
    ctx.fillText(xv.toFixed(1), toX(xv), plotY + plotH + 6);
  }
  ctx.fillText(
    geometry === 'backward_facing_step' ? 'x / H' : '(x − x_step) / H',
    plotX + plotW * 0.5,
    plotY + plotH + 20
  );

  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = pal.text;
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  ctx.fillText('Skin Friction Cf(x) (dotted: outlet theory)', plotX, plotY - 7);
}
