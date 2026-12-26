/**
 * Viewport 01 Canvas 2D Renderer for the Live 2D MAC Flow Simulator:
 *   - Bilinearly interpolated 2D scalar field (`|V|`, `p`, `ω`, `ν_eff/ν`) via ImageData
 *   - Exact Marching-Squares iso-contours on discrete streamfunction `ψ(x, y)`
 *     (main streamlines + highlighted terracotta recirculation / secondary vortex loops)
 *   - 60 FPS live-advected fluid particles moving through the staggered `(u, v)` field
 *   - Architectural hatched solid step blocks, moving-lid / Poiseuille inlet indicators,
 *     vortex / reattachment annotations (`x₁/h`, `x₂/H`, `x₃/H`), and synchronized `x` probe
 */

import { GHIA_PRIMARY_VORTEX } from '@/lib/fdm/benchmarks.ts';
import type { FdmDiagnosticsPayload } from '@/lib/fdm/types.ts';

export type ScalarFieldMode = 'speed' | 'pressure' | 'vorticity' | 'nu_ratio';

export interface FdmViewportOptions {
  fieldMode: ScalarFieldMode;
  showStreamlines: boolean;
  showParticles: boolean;
  zoomFocus: boolean; // focused around step on BFS/FFS vs full channel length
  probeX: number | null; // physical x coordinate in [0, lx]
  errorMessage?: string | null;
}

export interface FdmViewportTransform {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  plotX: number;
  plotY: number;
  plotW: number;
  plotH: number;
  toPxX: (x: number) => number;
  toPxY: (y: number) => number;
  fromPxX: (px: number) => number;
}

export interface FlowParticle {
  x: number;
  y: number;
  prevX: number;
  prevY: number;
  age: number;
  maxAge: number;
}

export function getFdmPalette() {
  const isDark = document.documentElement.classList.contains('dark');
  return isDark
    ? {
        isDark: true,
        bg: '#0d1321',
        panelBg: '#11192b',
        grid: 'rgba(116, 140, 171, 0.14)',
        axis: 'rgba(158, 179, 203, 0.42)',
        text: '#f0ebd8',
        textMuted: '#9eb3cb',
        solidFill: '#1a273d',
        solidHatch: 'rgba(158, 179, 203, 0.20)',
        solidStroke: '#f0ebd8',
        streamMain: 'rgba(240, 235, 216, 0.50)',
        streamRecirc: '#e88d55',
        particle: 'rgba(240, 235, 216, 0.86)',
        particleRecirc: 'rgba(232, 141, 85, 0.92)',
        accent: '#e88d55',
        cyan: '#56ccf2',
        steel: '#748cab',
        ok: '#65c18c',
        probe: 'rgba(240, 235, 216, 0.78)',
      }
    : {
        isDark: false,
        bg: '#f7f3e6',
        panelBg: '#efe9d5',
        grid: 'rgba(29, 45, 68, 0.10)',
        axis: 'rgba(29, 45, 68, 0.36)',
        text: '#0d1321',
        textMuted: '#3e5c76',
        solidFill: '#1d2d44',
        solidHatch: 'rgba(240, 235, 216, 0.20)',
        solidStroke: '#0d1321',
        streamMain: 'rgba(240, 235, 216, 0.68)',
        streamMainLightBg: 'rgba(13, 19, 33, 0.46)',
        streamRecirc: '#c85a2b',
        particle: 'rgba(255, 252, 242, 0.88)',
        particleLight: 'rgba(13, 19, 33, 0.72)',
        particleRecirc: 'rgba(200, 90, 43, 0.92)',
        accent: '#c85a2b',
        cyan: '#0284c7',
        steel: '#3e5c76',
        ok: '#1f7a4d',
        probe: 'rgba(13, 19, 33, 0.72)',
      };
}

export function resizeCanvasHiDPI(
  canvas: HTMLCanvasElement
): { width: number; height: number; ctx: CanvasRenderingContext2D } | null {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.floor(rect.width * dpr));
  const targetH = Math.max(1, Math.floor(rect.height * dpr));
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width: rect.width, height: rect.height, ctx };
}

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

const TURB_STOPS_DARK: RgbStop[] = [
  [0.0, 13, 19, 33],
  [0.25, 36, 58, 88],
  [0.55, 146, 88, 58],
  [0.82, 232, 141, 85],
  [1.0, 252, 218, 158],
];

const TURB_STOPS_LIGHT: RgbStop[] = [
  [0.0, 242, 237, 222],
  [0.28, 216, 196, 168],
  [0.58, 214, 132, 82],
  [0.85, 192, 78, 36],
  [1.0, 124, 36, 16],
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

// Reusable offscreen canvas for crisp scalar field blitting
let offCanvas: HTMLCanvasElement | null = null;
let cachedFieldKey = '';

function getFieldStops(mode: ScalarFieldMode, isDark: boolean): RgbStop[] {
  if (mode === 'speed') return isDark ? SPEED_STOPS_DARK : SPEED_STOPS_LIGHT;
  if (mode === 'nu_ratio') return isDark ? TURB_STOPS_DARK : TURB_STOPS_LIGHT;
  return isDark ? DIVERGING_STOPS_DARK : DIVERGING_STOPS_LIGHT;
}

function getViewportDomain(payload: FdmDiagnosticsPayload, zoomFocus: boolean): [number, number] {
  if (!zoomFocus || payload.kind === 'cavity') {
    return [0, payload.lx];
  }
  if (payload.kind === 'bfs') {
    // Focus on [0, 16H] (or up to 1.35 * x1 if longer) so recirculation bubbles fill the viewport cleanly
    const x1H = payload.bfsMetrics?.x1OverH ?? 4.0;
    const x3H = payload.bfsMetrics?.x3OverH ?? 0.0;
    const xEnd = Math.min(payload.lx, Math.max(12.0, Math.max(x1H, x3H) * 1.35));
    return [0, xEnd];
  }
  // FFS: focus around step x_step = 6.0 -> [2.0, 14.5]
  const xStep = payload.ffsMetrics?.xStep ?? 6.0;
  return [Math.max(0, xStep - 3.8), Math.min(payload.lx, xStep + 8.8)];
}

function bilinearSampleCellField(
  field: Float64Array,
  fluidMask: Uint8Array,
  nx: number,
  ny: number,
  dx: number,
  dy: number,
  x: number,
  y: number
): number {
  const fx = x / dx - 0.5;
  const fy = y / dy - 0.5;
  const i0 = Math.max(0, Math.min(nx - 1, Math.floor(fx)));
  const j0 = Math.max(0, Math.min(ny - 1, Math.floor(fy)));
  const i1 = Math.min(nx - 1, i0 + 1);
  const j1 = Math.min(ny - 1, j0 + 1);
  const tx = Math.max(0, Math.min(1, fx - i0));
  const ty = Math.max(0, Math.min(1, fy - j0));

  const k00 = j0 * nx + i0;
  const k10 = j0 * nx + i1;
  const k01 = j1 * nx + i0;
  const k11 = j1 * nx + i1;

  // Avoid bleeding zero values across solid block boundaries
  let sum = 0.0;
  let wSum = 0.0;
  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;
  if (!fluidMask[k00]) {
    sum += w00 * field[k00];
    wSum += w00;
  }
  if (!fluidMask[k10]) {
    sum += w10 * field[k10];
    wSum += w10;
  }
  if (!fluidMask[k01]) {
    sum += w01 * field[k01];
    wSum += w01;
  }
  if (!fluidMask[k11]) {
    sum += w11 * field[k11];
    wSum += w11;
  }
  return wSum > 1e-8 ? sum / wSum : 0.0;
}

function renderScalarRaster(
  payload: FdmDiagnosticsPayload,
  mode: ScalarFieldMode,
  isDark: boolean,
  xMin: number,
  xMax: number
): { canvas: HTMLCanvasElement; vMin: number; vMax: number; unitLabel: string } {
  if (!offCanvas) offCanvas = document.createElement('canvas');

  const { nx, ny, dx, dy, solidMask } = payload;
  const stops = getFieldStops(mode, isDark);

  let vMin = 0;
  let vMax = 1;
  let unitLabel = '|V| / U_ref';

  if (mode === 'speed') {
    vMin = 0.0;
    vMax = Math.max(payload.speedMax, 0.2);
    unitLabel = '|V|';
  } else if (mode === 'pressure') {
    const span = Math.max(Math.abs(payload.pMin), Math.abs(payload.pMax), 0.02);
    // Center symmetric diverging scale around domain mid-pressure inside view window
    let pLo = Infinity;
    let pHi = -Infinity;
    const iStart = Math.max(0, Math.floor(xMin / dx));
    const iEnd = Math.min(nx - 1, Math.ceil(xMax / dx));
    for (let j = 0; j < ny; j++) {
      for (let i = iStart; i <= iEnd; i++) {
        const k = j * nx + i;
        if (solidMask[k]) continue;
        const pv = payload.p[k];
        if (pv < pLo) pLo = pv;
        if (pv > pHi) pHi = pv;
      }
    }
    if (!Number.isFinite(pLo)) {
      vMin = -span;
      vMax = span;
    } else {
      vMin = pLo;
      vMax = Math.max(pHi, pLo + 1e-4);
    }
    unitLabel = 'p*';
  } else if (mode === 'vorticity') {
    const cap = Math.max(2.5, Math.min(payload.vortMaxAbs * 0.45, 18.0));
    vMin = -cap;
    vMax = cap;
    unitLabel = 'ω*';
  } else {
    vMin = 1.0;
    vMax = Math.max(payload.nuRatioMax, 2.0);
    unitLabel = 'ν_eff / ν';
  }

  const hKey = (payload.bfsMetrics?.stepHeight ?? payload.ffsMetrics?.stepHeight ?? 0).toFixed(3);
  const key = `${payload.kind}:${payload.regime}:${payload.topBc}:${hKey}:${payload.reynolds}:${payload.steps}:${payload.wallTimeMs.toFixed(1)}:${mode}:${isDark}:${xMin.toFixed(2)}:${xMax.toFixed(2)}`;
  const rW = payload.kind === 'cavity' ? 160 : 240;
  const rH = payload.kind === 'cavity' ? 160 : 96;

  if (key === cachedFieldKey && offCanvas.width === rW && offCanvas.height === rH) {
    return { canvas: offCanvas, vMin, vMax, unitLabel };
  }
  cachedFieldKey = key;
  offCanvas.width = rW;
  offCanvas.height = rH;
  const octx = offCanvas.getContext('2d')!;
  const img = octx.createImageData(rW, rH);
  const data = img.data;

  const nyC = ny - 1;
  const nxC = nx - 1;

  for (let py = 0; py < rH; py++) {
    // Canvas y goes top (ly) to bottom (0)
    const y = payload.ly * (1.0 - (py + 0.5) / rH);
    const jCell = Math.max(0, Math.min(ny - 1, Math.floor(y / dy)));

    for (let px = 0; px < rW; px++) {
      const x = xMin + ((px + 0.5) / rW) * (xMax - xMin);
      const iCell = Math.max(0, Math.min(nx - 1, Math.floor(x / dx)));
      const outIdx = (py * rW + px) * 4;

      if (solidMask[jCell * nx + iCell]) {
        data[outIdx + 3] = 0;
        continue;
      }

      let val: number;
      if (mode === 'speed') {
        val = bilinearSampleCellField(payload.speed, solidMask, nx, ny, dx, dy, x, y);
      } else if (mode === 'pressure') {
        val = bilinearSampleCellField(payload.p, solidMask, nx, ny, dx, dy, x, y);
      } else if (mode === 'nu_ratio') {
        val = bilinearSampleCellField(payload.nuRatio, solidMask, nx, ny, dx, dy, x, y);
      } else {
        // Vorticity sits on interior corners ((i+1)*dx, (j+1)*dy) for i=0..nx-2, j=0..ny-2
        const fx = Math.max(0, Math.min(nxC - 1.0001, x / dx - 1.0));
        const fy = Math.max(0, Math.min(nyC - 1.0001, y / dy - 1.0));
        const i0 = Math.floor(fx);
        const j0 = Math.floor(fy);
        const tx = fx - i0;
        const ty = fy - j0;
        const w00 = payload.vorticity[j0 * nxC + i0];
        const w10 = payload.vorticity[j0 * nxC + Math.min(nxC - 1, i0 + 1)];
        const w01 = payload.vorticity[Math.min(nyC - 1, j0 + 1) * nxC + i0];
        const w11 = payload.vorticity[Math.min(nyC - 1, j0 + 1) * nxC + Math.min(nxC - 1, i0 + 1)];
        val = (1 - ty) * ((1 - tx) * w00 + tx * w10) + ty * ((1 - tx) * w01 + tx * w11);
      }

      const t = (val - vMin) / Math.max(vMax - vMin, 1e-8);
      const [r, g, b] = sampleColormap(stops, t);
      data[outIdx] = r;
      data[outIdx + 1] = g;
      data[outIdx + 2] = b;
      data[outIdx + 3] = 242;
    }
  }

  octx.putImageData(img, 0, 0);
  return { canvas: offCanvas, vMin, vMax, unitLabel };
}

/**
 * Exact Marching-Squares iso-contour drawer on corner streamfunction `psi` of shape `(ny+1, nx+1)`.
 */
function drawPsiContourLevel(
  ctx: CanvasRenderingContext2D,
  psi: Float64Array,
  solidMask: Uint8Array,
  nx: number,
  ny: number,
  dx: number,
  dy: number,
  level: number,
  xMin: number,
  xMax: number,
  toPxX: (x: number) => number,
  toPxY: (y: number) => number
): void {
  const nxU = nx + 1;
  const iStart = Math.max(0, Math.floor(xMin / dx));
  const iEnd = Math.min(nx - 1, Math.ceil(xMax / dx) - 1);

  ctx.beginPath();
  for (let j = 0; j < ny; j++) {
    const r0 = j * nxU;
    const r1 = (j + 1) * nxU;
    const y0 = j * dy;
    const y1 = (j + 1) * dy;

    for (let i = iStart; i <= iEnd; i++) {
      if (solidMask[j * nx + i]) continue;

      const p00 = psi[r0 + i] - level;
      const p10 = psi[r0 + i + 1] - level;
      const p11 = psi[r1 + i + 1] - level;
      const p01 = psi[r1 + i] - level;

      let code = 0;
      if (p00 >= 0) code |= 1;
      if (p10 >= 0) code |= 2;
      if (p11 >= 0) code |= 4;
      if (p01 >= 0) code |= 8;
      if (code === 0 || code === 15) continue;

      const x0 = i * dx;
      const x1 = (i + 1) * dx;

      // Edge interpolations: 0 = bottom, 1 = right, 2 = top, 3 = left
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
          const center = 0.25 * (p00 + p10 + p11 + p01);
          if (center >= 0) {
            addSeg(3, 2);
            addSeg(0, 1);
          } else {
            addSeg(3, 0);
            addSeg(1, 2);
          }
          break;
        }
        case 10: {
          const center = 0.25 * (p00 + p10 + p11 + p01);
          if (center >= 0) {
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

function drawStreamlines(
  ctx: CanvasRenderingContext2D,
  payload: FdmDiagnosticsPayload,
  pal: ReturnType<typeof getFdmPalette>,
  xMin: number,
  xMax: number,
  toPxX: (x: number) => number,
  toPxY: (y: number) => number
): void {
  const { psi, psiMin, psiMax, solidMask, nx, ny, dx, dy, kind } = payload;
  const mainStroke = pal.isDark ? pal.streamMain : 'rgba(255, 252, 244, 0.72)';

  ctx.save();
  if (kind === 'cavity') {
    // Primary clockwise vortex loops (psi < 0): non-linear spacing clusters contours beautifully near walls & core
    if (psiMin < -1e-4) {
      const nMain = 11;
      ctx.strokeStyle = mainStroke;
      ctx.lineWidth = 1.15;
      for (let k = 1; k <= nMain; k++) {
        const f = Math.pow(k / (nMain + 1), 1.45);
        drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, psiMin * f, xMin, xMax, toPxX, toPxY);
      }
    }
    // Secondary corner Moffatt eddies (psi > 0 in bottom-left & bottom-right corners!)
    if (psiMax > 2e-5) {
      const cornerLevels = [1e-5, 5e-5, 1.8e-4, 5e-4, 1.2e-3, 2.5e-3].filter((lv) => lv < psiMax * 0.92);
      ctx.strokeStyle = pal.streamRecirc;
      ctx.lineWidth = 1.3;
      for (const lv of cornerLevels) {
        drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, lv, xMin, xMax, toPxX, toPxY);
      }
    }
  } else {
    // Channel / Step flows: total volumetric flow rate Q_in = psi at top wall
    const qIn = Math.max(psi[ny * (nx + 1)], 1e-4);

    // Main core streamlines (0 < psi < Q_in)
    const nCore = 10;
    ctx.strokeStyle = mainStroke;
    ctx.lineWidth = 1.1;
    for (let k = 1; k < nCore; k++) {
      const f = k / nCore;
      // Gently cluster near walls to highlight shear-layer deflection
      const shaped = f < 0.5 ? 0.5 * Math.pow(2 * f, 1.25) : 1 - 0.5 * Math.pow(2 * (1 - f), 1.25);
      drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, qIn * shaped, xMin, xMax, toPxX, toPxY);
    }

    // Dividing streamline (psi = 0 on bottom / step, psi = Q_in on upper wall bubble)
    ctx.strokeStyle = pal.streamRecirc;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    if (psiMin < -2e-4) {
      drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, -1e-4, xMin, xMax, toPxX, toPxY);
    }
    if (payload.topBc !== 'slip' && psiMax > qIn + 2e-4) {
      drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, qIn + 1e-4, xMin, xMax, toPxX, toPxY);
    }
    ctx.setLineDash([]);

    // Closed recirculation loops inside lower / step bubbles (psi < 0)
    if (psiMin < -3e-4) {
      ctx.strokeStyle = pal.streamRecirc;
      ctx.lineWidth = 1.25;
      const nBub = 4;
      for (let k = 1; k <= nBub; k++) {
        const lv = psiMin * (k / (nBub + 1));
        drawPsiContourLevel(ctx, psi, solidMask, nx, ny, dx, dy, lv, xMin, xMax, toPxX, toPxY);
      }
    }

    // Closed recirculation loops inside upper-wall bubble (psi > Q_in, BFS no-slip wall Re >= 400)
    if (payload.topBc !== 'slip' && psiMax > qIn + 3e-4) {
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 1.25;
      const excess = psiMax - qIn;
      for (let k = 1; k <= 3; k++) {
        drawPsiContourLevel(
          ctx,
          psi,
          solidMask,
          nx,
          ny,
          dx,
          dy,
          qIn + excess * (k / 4),
          xMin,
          xMax,
          toPxX,
          toPxY
        );
      }
    }
  }
  ctx.restore();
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
  const step = 9;
  for (let d = -h; d < w + h; d += step) {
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

/** Sample velocity `(u, v)` at any physical `(x, y)` for smooth particle advection. */
export function sampleVelocityAt(
  payload: FdmDiagnosticsPayload,
  x: number,
  y: number
): [number, number, boolean] {
  const { nx, ny, dx, dy, lx, ly, solidMask, uc, vc } = payload;
  if (x < 0 || x > lx || y < 0 || y > ly) return [0, 0, false];
  const iCell = Math.min(nx - 1, Math.max(0, Math.floor(x / dx)));
  const jCell = Math.min(ny - 1, Math.max(0, Math.floor(y / dy)));
  if (solidMask[jCell * nx + iCell]) return [0, 0, false];
  const u = bilinearSampleCellField(uc, solidMask, nx, ny, dx, dy, x, y);
  const v = bilinearSampleCellField(vc, solidMask, nx, ny, dx, dy, x, y);
  return [u, v, true];
}

export function createParticlePool(count = 135): FlowParticle[] {
  return Array.from({ length: count }, (_, i) => ({
    x: ((i * 0.6180339) % 1),
    y: ((i * 0.381966) % 1),
    prevX: 0,
    prevY: 0,
    age: (i * 17) % 140,
    maxAge: 110 + (i % 70),
  }));
}

function respawnParticle(
  p: FlowParticle,
  idx: number,
  payload: FdmDiagnosticsPayload,
  xMin: number,
  xMax: number
): void {
  const r1 = Math.random();
  const r2 = Math.random();
  if (payload.kind === 'cavity') {
    p.x = 0.03 + r1 * 0.94;
    p.y = 0.03 + r2 * 0.94;
  } else {
    const hStep = payload.bfsMetrics?.stepHeight ?? payload.ffsMetrics?.stepHeight ?? 0.5;
    // 55% enter near left of visible window, 45% seeded across domain (including recirculation zones!)
    if (idx % 10 < 5) {
      p.x = xMin + r1 * 0.08 * (xMax - xMin);
      const yLo = payload.kind === 'bfs' && p.x < 0.15 ? Math.min(0.92, hStep + 0.02) : 0.04;
      p.y = yLo + r2 * Math.max(0.03, 0.96 - yLo);
    } else {
      p.x = xMin + r1 * (xMax - xMin);
      p.y = 0.03 + r2 * 0.94;
      const i = Math.min(payload.nx - 1, Math.floor(p.x / payload.dx));
      const j = Math.min(payload.ny - 1, Math.floor(p.y / payload.dy));
      if (payload.solidMask[j * payload.nx + i]) {
        const yOpen = Math.min(0.94, hStep + 0.025);
        p.y = yOpen + r2 * Math.max(0.03, 0.97 - yOpen);
      }
    }
  }
  p.prevX = p.x;
  p.prevY = p.y;
  p.age = 0;
  p.maxAge = 100 + Math.floor(Math.random() * 90);
}

export function stepParticles(
  particles: FlowParticle[],
  payload: FdmDiagnosticsPayload,
  dtSec: number,
  zoomFocus: boolean
): void {
  const [xMin, xMax] = getViewportDomain(payload, zoomFocus);
  // Visual advection speed normalized so flow motion looks crisp and lively across all geometries
  const physSpeed = payload.kind === 'cavity' ? 0.42 : (xMax - xMin) * 0.24;

  for (let i = 0; i < particles.length; i++) {
    const p = particles[i];
    p.age++;
    if (p.age > p.maxAge || p.x < xMin - 0.05 || p.x > xMax + 0.05 || p.y < 0.005 || p.y > payload.ly - 0.005) {
      respawnParticle(p, i, payload, xMin, xMax);
      continue;
    }

    const [u, v, valid] = sampleVelocityAt(payload, p.x, p.y);
    if (!valid || (Math.abs(u) + Math.abs(v) < 1e-4 && p.age > 25)) {
      respawnParticle(p, i, payload, xMin, xMax);
      continue;
    }

    p.prevX = p.x;
    p.prevY = p.y;
    const scale = (physSpeed * dtSec) / Math.max(payload.speedMax, 0.5);
    // RK2 midpoint step so particles hug curved vortex streamlines cleanly
    const mx = p.x + 0.5 * u * scale;
    const my = p.y + 0.5 * v * scale;
    const [um, vm, okM] = sampleVelocityAt(payload, mx, my);
    if (okM) {
      p.x += um * scale;
      p.y += vm * scale;
    } else {
      respawnParticle(p, i, payload, xMin, xMax);
    }
  }
}

export function drawFdmViewport(
  canvas: HTMLCanvasElement,
  payload: FdmDiagnosticsPayload | null,
  particles: FlowParticle[],
  opts: FdmViewportOptions
): FdmViewportTransform | null {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return null;
  const { width, height, ctx } = sized;
  const pal = getFdmPalette();

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  if (!payload) {
    ctx.font = '500 11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    if (opts.errorMessage) {
      ctx.fillStyle = pal.accent;
      ctx.fillText('Web Worker / Solver Error', width * 0.5, height * 0.5 - 8);
      ctx.font = '400 10px "JetBrains Mono", monospace';
      ctx.fillStyle = pal.textMuted;
      ctx.fillText(opts.errorMessage.slice(0, 88), width * 0.5, height * 0.5 + 12);
    } else {
      ctx.fillStyle = pal.textMuted;
      ctx.fillText('Solving 2D MAC Navier–Stokes…', width * 0.5, height * 0.5);
    }
    return null;
  }

  const [xMin, xMax] = getViewportDomain(payload, opts.zoomFocus);
  const yMin = 0.0;
  const yMax = payload.ly;

  // Layout margins: keep Cavity strictly square 1:1; give BFS/FFS wide wind-tunnel aspect
  const padL = 42;
  const padR = 16;
  const padT = 30;
  const padB = 34;
  const availW = Math.max(60, width - padL - padR);
  const availH = Math.max(60, height - padT - padB);

  let plotW = availW;
  let plotH = availH;
  let plotX = padL;
  let plotY = padT;

  if (payload.kind === 'cavity') {
    const side = Math.min(availW - 76, availH);
    plotW = side;
    plotH = side;
    plotX = padL + Math.max(0, Math.floor((availW - 68 - side) * 0.5));
    plotY = padT + Math.floor((availH - side) * 0.5);
  } else {
    plotH = Math.min(availH, Math.max(150, Math.floor(availW * 0.44)));
    plotY = padT + Math.floor((availH - plotH) * 0.52);
  }

  const toPxX = (x: number) => plotX + ((x - xMin) / (xMax - xMin)) * plotW;
  const toPxY = (y: number) => plotY + (1.0 - (y - yMin) / (yMax - yMin)) * plotH;
  const fromPxX = (px: number) =>
    Math.max(xMin, Math.min(xMax, xMin + ((px - plotX) / Math.max(plotW, 1)) * (xMax - xMin)));

  // 1. Scalar Heatmap Raster
  const raster = renderScalarRaster(payload, opts.fieldMode, pal.isDark, xMin, xMax);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(raster.canvas, plotX, plotY, plotW, plotH);
  ctx.restore();

  // 2. Exact Streamfunction Contours
  if (opts.showStreamlines) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();
    drawStreamlines(ctx, payload, pal, xMin, xMax, toPxX, toPxY);
    ctx.restore();
  }

  // 3. Animated Fluid Particles
  if (opts.showParticles && particles.length > 0) {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();
    ctx.lineCap = 'round';

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      if (p.age < 2 || p.x < xMin || p.x > xMax) continue;
      const x1 = toPxX(p.x);
      const y1 = toPxY(p.y);
      const x0 = toPxX(p.prevX);
      const y0 = toPxY(p.prevY);
      if (Math.hypot(x1 - x0, y1 - y0) > 26) continue;

      const [uNow] = sampleVelocityAt(payload, p.x, p.y);
      const isReversed = payload.kind !== 'cavity' && uNow < -0.01;
      const lifeAlpha = Math.sin((Math.PI * Math.min(p.age, p.maxAge)) / p.maxAge);

      ctx.strokeStyle = isReversed ? pal.particleRecirc : pal.particle;
      ctx.globalAlpha = 0.35 + 0.6 * lifeAlpha;
      ctx.lineWidth = isReversed ? 1.65 : 1.35;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();

      ctx.fillStyle = isReversed ? pal.particleRecirc : pal.particle;
      ctx.beginPath();
      ctx.arc(x1, y1, isReversed ? 1.5 : 1.15, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
    ctx.globalAlpha = 1;
  }

  // 4. Hatched Solid Geometry Overlays & Boundary Indicators
  if (payload.kind === 'bfs') {
    const hStep = payload.bfsMetrics?.stepHeight ?? 0.5;
    // Left step ledge block outside/at x = 0 so the backward step geometry is unmistakably visible!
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
    // Mini inlet velocity arrows on [hStep, 1.0] (half-Poiseuille for slip, full parabola for wall)
    const isSlip = payload.topBc === 'slip';
    ctx.strokeStyle = pal.cyan;
    ctx.lineWidth = 1.15;
    const nArr = 4;
    for (let k = 1; k <= nArr; k++) {
      const f = k / (nArr + (isSlip ? 0.25 : 1));
      const y = hStep + f * (payload.ly - hStep);
      const uRel = isSlip ? f * (2 - f) : 4 * f * (1 - f);
      const py = toPxY(y);
      const len = 4 + 10 * uRel;
      ctx.beginPath();
      ctx.moveTo(plotX - ledgeW, py);
      ctx.lineTo(plotX - ledgeW + len, py);
      ctx.stroke();
    }
  } else if (payload.kind === 'ffs') {
    const hStep = payload.ffsMetrics?.stepHeight ?? 0.5;
    const xStep = payload.ffsMetrics?.xStep ?? 6.0;
    const sx = Math.max(plotX, toPxX(xStep));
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
  } else if (payload.kind === 'cavity') {
    // Moving top lid indicator bar + velocity arrow
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(plotX, plotY - 1);
    ctx.lineTo(plotX + plotW, plotY - 1);
    ctx.stroke();

    const midX = plotX + plotW * 0.5;
    const lidArrowY = plotY - 11;
    ctx.strokeStyle = pal.accent;
    ctx.fillStyle = pal.accent;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(midX - 28, lidArrowY);
    ctx.lineTo(midX + 28, lidArrowY);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(midX + 31, lidArrowY);
    ctx.lineTo(midX + 24, lidArrowY - 3.5);
    ctx.lineTo(midX + 24, lidArrowY + 3.5);
    ctx.closePath();
    ctx.fill();

    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillText('U_lid = 1 →', midX + 36, lidArrowY + 3);
  }

  // Domain border (top border dashed cyan in free-slip mode on BFS/FFS)
  if (payload.kind !== 'cavity') {
    ctx.strokeStyle = pal.solidStroke;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(plotX, plotY);
    ctx.lineTo(plotX, plotY + plotH);
    ctx.lineTo(plotX + plotW, plotY + plotH);
    ctx.lineTo(plotX + plotW, plotY);
    ctx.stroke();

    if (payload.topBc === 'slip') {
      ctx.save();
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 1.85;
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
      ctx.lineWidth = 1.45;
      ctx.beginPath();
      ctx.moveTo(plotX, plotY);
      ctx.lineTo(plotX + plotW, plotY);
      ctx.stroke();
      ctx.font = '500 8.5px "JetBrains Mono", monospace';
      ctx.fillStyle = pal.textMuted;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      ctx.fillText('no-slip wall (u=v=0)', plotX + 4, plotY - 5);
    }
    ctx.textBaseline = 'alphabetic';
  } else {
    ctx.strokeStyle = pal.solidStroke;
    ctx.lineWidth = 1.3;
    ctx.strokeRect(plotX, plotY, plotW, plotH);
  }

  // 5. Physical Feature Annotations (Vortex Core / Reattachment Markers)
  ctx.font = '600 9px "JetBrains Mono", monospace';
  const pillBg = pal.isDark ? 'rgba(13, 19, 33, 0.84)' : 'rgba(247, 243, 230, 0.88)';
  if (payload.kind === 'cavity' && payload.cavityMetrics) {
    const v = payload.cavityMetrics.vortex;
    const vx = toPxX(v.x);
    const vy = toPxY(v.y);

    // Ghia reference ring if near a benchmark Re
    const ghiaRe = payload.cavityMetrics.ghiaRefRe;
    if (ghiaRe !== null && GHIA_PRIMARY_VORTEX[ghiaRe] && payload.regime === 'laminar') {
      const gv = GHIA_PRIMARY_VORTEX[ghiaRe];
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(toPxX(gv.x), toPxY(gv.y), 6.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Simulated primary vortex crosshair
    ctx.strokeStyle = pal.accent;
    ctx.fillStyle = pal.accent;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(vx, vy, 3.3, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(vx - 7, vy);
    ctx.lineTo(vx + 7, vy);
    ctx.moveTo(vx, vy - 7);
    ctx.lineTo(vx, vy + 7);
    ctx.stroke();
  } else if (payload.kind === 'bfs' && payload.bfsMetrics) {
    const m = payload.bfsMetrics;
    if (m.x1OverH !== null && m.x1OverH >= xMin && m.x1OverH <= xMax) {
      const rx = toPxX(m.x1OverH);
      const ry = plotY + plotH;
      ctx.fillStyle = pal.accent;
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx - 4.5, ry + 6.5);
      ctx.lineTo(rx + 4.5, ry + 6.5);
      ctx.closePath();
      ctx.fill();

      const tag =
        m.x1OverStep !== null
          ? `x₁/H=${m.x1OverH.toFixed(2)} (${m.x1OverStep.toFixed(1)}h)`
          : `x₁/H=${m.x1OverH.toFixed(2)}`;
      const tw = ctx.measureText(tag).width;
      const lx = Math.min(plotX + plotW - tw * 0.5 - 6, Math.max(plotX + tw * 0.5 + 6, rx));
      const ly = ry - 13;
      ctx.fillStyle = pillBg;
      ctx.fillRect(lx - tw * 0.5 - 4, ly - 7, tw + 8, 13);
      ctx.fillStyle = pal.accent;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, lx, ly);
      ctx.textBaseline = 'alphabetic';
    }
    if (payload.topBc !== 'slip' && m.x2OverH !== null && m.x3OverH !== null && m.x2OverH <= xMax) {
      const x2Px = toPxX(Math.max(xMin, m.x2OverH));
      const x3Px = toPxX(Math.min(xMax, m.x3OverH));
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(x2Px, plotY + 1.5);
      ctx.lineTo(x3Px, plotY + 1.5);
      ctx.stroke();
    }
  } else if (payload.kind === 'ffs' && payload.ffsMetrics) {
    const m = payload.ffsMetrics;
    const xStep = m.xStep;
    const hStep = m.stepHeight;
    if (m.xSepUpstreamOverStep !== null) {
      const xs = xStep - m.xSepUpstreamOverStep * hStep;
      if (xs >= xMin && xs <= xMax) {
        const px = toPxX(xs);
        const py = plotY + plotH;
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();

        const lbl = `x_sep/h=${m.xSepUpstreamOverStep.toFixed(2)}`;
        const tw = ctx.measureText(lbl).width;
        const bx = Math.max(plotX + 4, Math.min(toPxX(xStep) - tw - 8, px - tw - 4));
        ctx.fillStyle = pillBg;
        ctx.fillRect(bx - 3, py - 19, tw + 6, 12);
        ctx.fillStyle = pal.accent;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(lbl, bx, py - 8);
      }
    }
    if (m.yReattachStepOverStep !== null && xStep >= xMin && xStep <= xMax) {
      const px = toPxX(xStep);
      const py = toPxY(m.yReattachStepOverStep * hStep);
      ctx.fillStyle = pal.ok;
      ctx.beginPath();
      ctx.moveTo(px, py - 4.2);
      ctx.lineTo(px + 4.2, py);
      ctx.lineTo(px, py + 4.2);
      ctx.lineTo(px - 4.2, py);
      ctx.closePath();
      ctx.fill();

      const lbl = `y_att/h=${m.yReattachStepOverStep.toFixed(2)}`;
      const tw = ctx.measureText(lbl).width;
      const bx = Math.min(plotX + plotW - tw - 6, px + 7);
      const by = Math.min(plotY + plotH - 8, Math.max(toPxY(hStep) + 12, py));
      ctx.fillStyle = pillBg;
      ctx.fillRect(bx - 3, by - 6, tw + 6, 12);
      ctx.fillStyle = pal.ok;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(lbl, bx, by);
    }
    if (m.xReattachTopOverStep !== null) {
      const xr = xStep + m.xReattachTopOverStep * hStep;
      if (xr >= xMin && xr <= xMax) {
        const px = toPxX(xr);
        const py = toPxY(hStep);
        ctx.fillStyle = pal.cyan;
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();

        const lbl = `x_top/h=${m.xReattachTopOverStep.toFixed(2)}`;
        const tw = ctx.measureText(lbl).width;
        const bx = Math.min(plotX + plotW - tw - 6, px + 6);
        const by = Math.max(plotY + 15, py - 8);
        ctx.fillStyle = pillBg;
        ctx.fillRect(bx - 3, by - 11, tw + 6, 12);
        ctx.fillStyle = pal.cyan;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'bottom';
        ctx.fillText(lbl, bx, by);
      }
    }
    ctx.textBaseline = 'alphabetic';
  }

  // 6. Synchronized Vertical Probe Line
  const probeX = opts.probeX !== null ? Math.max(xMin, Math.min(xMax, opts.probeX)) : null;
  if (probeX !== null) {
    const px = toPxX(probeX);
    ctx.save();
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(px, plotY);
    ctx.lineTo(px, plotY + plotH);
    ctx.stroke();
    ctx.restore();
  }

  // 7. Axes Ticks & Legend Colorbar
  ctx.fillStyle = pal.textMuted;
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  const yTickPad = payload.kind === 'bfs' ? 18 : 7;
  for (const yf of [0, 0.5, 1.0]) {
    const yVal = yf * yMax;
    ctx.fillText(yVal.toFixed(1), plotX - yTickPad, toPxY(yVal));
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const nXTicks = payload.kind === 'cavity' ? 4 : 5;
  const xStepRef = payload.kind === 'ffs' ? (payload.ffsMetrics?.xStep ?? 6.0) : 0.0;
  for (let k = 0; k <= nXTicks; k++) {
    const xv = xMin + (k / nXTicks) * (xMax - xMin);
    const labelVal = xv - xStepRef;
    const txt =
      payload.kind === 'cavity'
        ? xv.toFixed(2).replace(/0$/, '')
        : labelVal >= 0 && payload.kind === 'ffs'
          ? `+${labelVal.toFixed(1)}`
          : labelVal.toFixed(1);
    ctx.fillText(txt, toPxX(xv), plotY + plotH + 7);
  }

  const xAxisTitle =
    payload.kind === 'cavity'
      ? 'x / L'
      : payload.kind === 'ffs'
        ? '(x − x_step) / H'
        : 'x / H';
  ctx.fillText(xAxisTitle, plotX + plotW * 0.5, plotY + plotH + 20);

  const stops = getFieldStops(opts.fieldMode, pal.isDark);
  if (payload.kind === 'cavity') {
    // Dedicated vertical colorbar in right margin so top lid label never collides
    const cbW = 9;
    const cbH = Math.max(80, plotH * 0.78);
    const cbX = plotX + plotW + 18;
    const cbY = plotY + (plotH - cbH) * 0.5;
    const grad = ctx.createLinearGradient(0, cbY + cbH, 0, cbY);
    for (const [pos, r, g, b] of stops) {
      grad.addColorStop(pos, `rgb(${r}, ${g}, ${b})`);
    }
    ctx.fillStyle = grad;
    ctx.fillRect(cbX, cbY, cbW, cbH);
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 0.8;
    ctx.strokeRect(cbX, cbY, cbW, cbH);

    ctx.font = '600 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(raster.unitLabel, cbX, cbY - 4);
    ctx.font = '500 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textBaseline = 'top';
    ctx.fillText(raster.vMax.toFixed(2), cbX + cbW + 5, cbY);
    ctx.textBaseline = 'bottom';
    ctx.fillText(raster.vMin.toFixed(2), cbX + cbW + 5, cbY + cbH);
  } else {
    // Compact top-right horizontal colorbar for wide step channels
    const cbW = 96;
    const cbH = 6;
    const cbX = plotX + plotW - cbW;
    const cbY = plotY - 14;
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
    ctx.fillText(
      `${raster.unitLabel} [${raster.vMin.toFixed(2)}..${raster.vMax.toFixed(2)}]`,
      cbX - 5,
      cbY + cbH * 0.5
    );
  }

  return { xMin, xMax, yMin, yMax, plotX, plotY, plotW, plotH, toPxX, toPxY, fromPxX };
}
