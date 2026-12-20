/**
 * Viewport 01 Canvas Renderer:
 *   - 2D airfoil contour rotated nose-up by alpha (horizontal freestream)
 *   - Visually scaled displacement thickness delta* along outward surface normals,
 *     color-coded for laminar vs. turbulent boundary layer
 *   - Stagnation point marker & upper/lower x_tr transition markers
 *   - Optional Cp pressure vectors normal to the airfoil surface
 *   - Optional cached potential-flow streamlines computed with real panel velocities
 *   - Synchronized chordwise hover/drag probe (x/c)
 */

import {
  buildGamma,
  inviscidVelocity,
  type AirfoilSolveResult,
  type AirfoilThermalResult,
  type ThermalSurfaceResult,
} from '@/lib/simulations/airfoil';

export interface AirfoilViewportOptions {
  blScale: number;
  showCpVectors: boolean;
  showStreamlines: boolean;
  showThermalField: boolean;
  thermalNormalScale: number;
  thermal: AirfoilThermalResult | null;
  probeX: number; // [0..1]
}

interface StreamlineCache {
  key: string;
  lines: Array<Array<[number, number]>>; // in airfoil coordinates (x, y)
}

export function getAirfoilPalette() {
  const isDark = document.documentElement.classList.contains('dark');
  return isDark
    ? {
        bg: '#0d1321',
        grid: 'rgba(116, 140, 171, 0.13)',
        axis: 'rgba(116, 140, 171, 0.42)',
        text: '#f0ebd8',
        textMuted: '#9eb3cb',
        foilFill: '#1d2d44',
        foilStroke: '#f0ebd8',
        chord: 'rgba(240, 235, 216, 0.30)',
        lamStroke: '#748cab',
        lamFill: 'rgba(116, 140, 171, 0.30)',
        turbStroke: '#e88d55',
        turbFill: 'rgba(232, 141, 85, 0.32)',
        lowerRef: '#748cab',
        upperRef: '#e88d55',
        inviscidRef: 'rgba(240, 235, 216, 0.34)',
        stream: 'rgba(158, 179, 203, 0.32)',
        cpSuction: 'rgba(232, 141, 85, 0.72)',
        cpPressure: 'rgba(116, 140, 171, 0.72)',
        stag: '#f0ebd8',
        probe: 'rgba(240, 235, 216, 0.65)',
        deltaTStroke: '#56ccf2',
        delta99Stroke: 'rgba(240, 235, 216, 0.85)',
        alertCrit: '#ef6b6b',
        alertWarn: '#e88d55',
        alertOk: '#65c18c',
      }
    : {
        bg: '#f7f3e6',
        grid: 'rgba(29, 45, 68, 0.09)',
        axis: 'rgba(29, 45, 68, 0.36)',
        text: '#0d1321',
        textMuted: '#3e5c76',
        foilFill: '#1d2d44',
        foilStroke: '#0d1321',
        chord: 'rgba(13, 19, 33, 0.25)',
        lamStroke: '#3e5c76',
        lamFill: 'rgba(62, 92, 118, 0.24)',
        turbStroke: '#c85a2b',
        turbFill: 'rgba(200, 90, 43, 0.28)',
        lowerRef: '#1d2d44',
        upperRef: '#c85a2b',
        inviscidRef: 'rgba(13, 19, 33, 0.30)',
        stream: 'rgba(62, 92, 118, 0.28)',
        cpSuction: 'rgba(200, 90, 43, 0.68)',
        cpPressure: 'rgba(29, 45, 68, 0.65)',
        stag: '#0d1321',
        probe: 'rgba(13, 19, 33, 0.62)',
        deltaTStroke: '#0284c7',
        delta99Stroke: 'rgba(29, 45, 68, 0.78)',
        alertCrit: '#b82929',
        alertWarn: '#c85a2b',
        alertOk: '#1f7a4d',
      };
}

/**
 * Sample a BoundaryLayerLab-harmonized thermal RGBA color for normalized
 * excess temperature `t in [0, 1]`. Supports both heated (`cooling = false`)
 * and cooled (`cooling = true`) walls.
 */
function thermalRgba(tRaw: number, alphaMax: number, cooling: boolean, isDark: boolean): string {
  const t = Math.max(0, Math.min(1, tRaw));
  // Smooth fade-out near ambient air so the outer 1.20*max(dT, d99) boundary blends cleanly
  const alpha = alphaMax * Math.pow(t, 0.62);
  if (cooling) {
    // Cool cyan/steel ramp
    const stops: Array<[number, number, number, number]> = isDark
      ? [
          [0.0, 29, 45, 68],
          [0.35, 38, 108, 158],
          [0.72, 56, 189, 248],
          [1.0, 210, 242, 255],
        ]
      : [
          [0.0, 186, 218, 240],
          [0.35, 62, 128, 178],
          [0.72, 2, 132, 199],
          [1.0, 12, 74, 110],
        ];
    return lerpRgb(stops, t, alpha);
  }
  const stops: Array<[number, number, number, number]> = isDark
    ? [
        [0.0, 29, 45, 68],
        [0.24, 92, 52, 78],
        [0.52, 184, 72, 46],
        [0.80, 232, 141, 85],
        [1.0, 247, 224, 166],
      ]
    : [
        [0.0, 232, 215, 192],
        [0.25, 232, 162, 112],
        [0.58, 200, 90, 43],
        [0.85, 154, 48, 22],
        [1.0, 112, 28, 14],
      ];
  return lerpRgb(stops, t, alpha);
}

function lerpRgb(stops: Array<[number, number, number, number]>, t: number, alpha: number): string {
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, r0, g0, b0] = stops[i - 1];
      const [t1, r1, g1, b1] = stops[i];
      const u = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
      const r = Math.round(r0 + u * (r1 - r0));
      const g = Math.round(g0 + u * (g1 - g0));
      const b = Math.round(b0 + u * (b1 - b0));
      return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
    }
  }
  const last = stops[stops.length - 1];
  return `rgba(${last[1]},${last[2]},${last[3]},${alpha.toFixed(3)})`;
}

function drawThermalSurfaceHalo(
  ctx: CanvasRenderingContext2D,
  sd: ThermalSurfaceResult,
  chordM: number,
  tRef: number,
  tSpan: number,
  cooling: boolean,
  scaleNormal: number,
  toScreen: (ax: number, ay: number) => [number, number],
  pal: ReturnType<typeof getAirfoilPalette>,
  isDark: boolean
) {
  const Ns = sd.n_s;
  const nEta = sd.n_eta;
  if (Ns < 3 || nEta < 4) return;

  const invC = 1.0 / Math.max(chordM, 1e-6);
  const absSpan = Math.max(Math.abs(tSpan), 1e-6);
  const alphaMax = isDark ? 0.94 : 0.86;
  const stride = Math.max(1, Math.floor(Ns / 130));

  const idxList: number[] = [];
  for (let i = 0; i < Ns; i += stride) idxList.push(i);
  if (idxList[idxList.length - 1] !== Ns - 1) idxList.push(Ns - 1);

  // Precompute unit outward normals (normalized from outer grid point)
  const nxArr = new Float64Array(Ns);
  const nyArr = new Float64Array(Ns);
  const capArr = new Float64Array(Ns);
  for (let i = 0; i < Ns; i++) {
    const offLast = i * nEta + (nEta - 1);
    const nLast = sd.n[offLast];
    if (nLast > 1e-12) {
      nxArr[i] = (sd.X[offLast] - sd.x[i]) / nLast;
      nyArr[i] = (sd.Y[offLast] - sd.y[i]) / nLast;
    }
    // Smooth clip envelope: 1.20 * max(delta_T, delta99)
    capArr[i] = Math.min(nLast, 1.20 * Math.max(sd.delta_T[i], sd.delta99[i]));
  }

  // Draw streamwise trapezoids with smooth normal linear gradients
  const gradStops = [0.0, 0.14, 0.30, 0.50, 0.72, 0.90, 1.0];
  for (let k = 0; k < idxList.length - 1; k++) {
    const i0 = idxList[k];
    const i1 = idxList[k + 1];
    const cap0 = capArr[i0];
    const cap1 = capArr[i1];
    const capMid = 0.5 * (cap0 + cap1);
    if (capMid <= 1e-9) continue;

    const ax0 = sd.x[i0] * invC;
    const ay0 = sd.y[i0] * invC;
    const ax1 = sd.x[i1] * invC;
    const ay1 = sd.y[i1] * invC;
    const ox0 = ax0 + scaleNormal * nxArr[i0] * cap0 * invC;
    const oy0 = ay0 + scaleNormal * nyArr[i0] * cap0 * invC;
    const ox1 = ax1 + scaleNormal * nxArr[i1] * cap1 * invC;
    const oy1 = ay1 + scaleNormal * nyArr[i1] * cap1 * invC;

    const [sx0, sy0] = toScreen(ax0, ay0);
    const [sx1, sy1] = toScreen(ax1, ay1);
    const [ex0, ey0] = toScreen(ox0, oy0);
    const [ex1, ey1] = toScreen(ox1, oy1);

    const mx0 = 0.5 * (sx0 + sx1);
    const my0 = 0.5 * (sy0 + sy1);
    const mx1 = 0.5 * (ex0 + ex1);
    const my1 = 0.5 * (ey0 + ey1);
    if (Math.hypot(mx1 - mx0, my1 - my0) < 0.3) continue;

    const grad = ctx.createLinearGradient(mx0, my0, mx1, my1);
    const off0 = i0 * nEta;
    const off1 = i1 * nEta;
    for (const f of gradStops) {
      const nTarget0 = f * cap0;
      const nTarget1 = f * cap1;
      const T0 = sampleNormal(sd.n, sd.T, off0, nEta, nTarget0);
      const T1 = sampleNormal(sd.n, sd.T, off1, nEta, nTarget1);
      const Tmid = 0.5 * (T0 + T1);
      const normT = cooling ? (tRef - Tmid) / absSpan : (Tmid - tRef) / absSpan;
      grad.addColorStop(f, thermalRgba(normT, alphaMax, cooling, isDark));
    }

    ctx.beginPath();
    ctx.moveTo(sx0, sy0);
    ctx.lineTo(sx1, sy1);
    ctx.lineTo(ex1, ey1);
    ctx.lineTo(ex0, ey0);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();
  }

  // Dashed delta_T,99 curve
  ctx.save();
  ctx.strokeStyle = pal.deltaTStroke;
  ctx.lineWidth = 1.45;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  for (let k = 0; k < idxList.length; k++) {
    const i = idxList[k];
    const [px, py] = toScreen(
      sd.x[i] * invC + scaleNormal * nxArr[i] * sd.delta_T[i] * invC,
      sd.y[i] * invC + scaleNormal * nyArr[i] * sd.delta_T[i] * invC
    );
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();

  // Dotted hydrodynamic delta_99 curve
  ctx.strokeStyle = pal.delta99Stroke;
  ctx.lineWidth = 1.1;
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  for (let k = 0; k < idxList.length; k++) {
    const i = idxList[k];
    const [px, py] = toScreen(
      sd.x[i] * invC + scaleNormal * nxArr[i] * sd.delta99[i] * invC,
      sd.y[i] * invC + scaleNormal * nyArr[i] * sd.delta99[i] * invC
    );
    if (k === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();
}

function sampleNormal(
  nGrid: Float64Array,
  TGrid: Float64Array,
  off: number,
  nEta: number,
  nq: number
): number {
  if (nq <= nGrid[off]) return TGrid[off];
  const last = off + nEta - 1;
  if (nq >= nGrid[last]) return TGrid[last];
  let lo = 0;
  let hi = nEta - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (nGrid[off + mid] <= nq) lo = mid;
    else hi = mid;
  }
  const dn = nGrid[off + hi] - nGrid[off + lo];
  const t = dn > 1e-18 ? (nq - nGrid[off + lo]) / dn : 0;
  return TGrid[off + lo] + t * (TGrid[off + hi] - TGrid[off + lo]);
}

function drawThermalColorbar(
  ctx: CanvasRenderingContext2D,
  h: number,
  tRef: number,
  tEdgeEnd: number,
  cooling: boolean,
  pal: ReturnType<typeof getAirfoilPalette>,
  isDark: boolean
) {
  const barW = 108;
  const barH = 7;
  const x0 = 12;
  const y0 = h - 22;
  const grad = ctx.createLinearGradient(x0, y0, x0 + barW, y0);
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    grad.addColorStop(f, thermalRgba(f, 0.95, cooling, isDark));
  }
  ctx.save();
  ctx.fillStyle = grad;
  ctx.fillRect(x0, y0, barW, barH);
  ctx.strokeStyle = pal.axis;
  ctx.lineWidth = 0.8;
  ctx.strokeRect(x0, y0, barW, barH);

  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'left';
  const lowLbl = cooling ? `${tEdgeEnd.toFixed(1)} K` : `${tRef.toFixed(0)} K`;
  const highLbl = cooling ? `${tRef.toFixed(0)} K` : `${tEdgeEnd.toFixed(1)} K`;
  ctx.fillText(cooling ? highLbl : lowLbl, x0, y0 - 2);
  ctx.textAlign = 'right';
  ctx.fillText(cooling ? lowLbl : highLbl, x0 + barW, y0 - 2);
  ctx.restore();
}

let streamlineCache: StreamlineCache = { key: '', lines: [] };

/**
 * Compute lightweight real potential-flow streamlines from a decimated panel set
 * (cached per airfoil geometry + alpha so rendering stays 60 FPS).
 */
function getPotentialStreamlines(res: AirfoilSolveResult): Array<Array<[number, number]>> {
  const alpha = res.alpha_deg ?? 0;
  const g = res.geometry;
  if (g.x.length < 20) return [];
  const key = `${g.name}|${g.n_nodes}|${alpha.toFixed(2)}|${g.y[Math.floor(g.x.length / 4)].toFixed(4)}`;
  if (streamlineCache.key === key) return streamlineCache.lines;

  // Subsample contour to ~61 nodes for ultra-fast streamline tracing (< 10 ms)
  const stride = Math.max(1, Math.floor((g.x.length - 1) / 60));
  const sx: number[] = [];
  const sy: number[] = [];
  for (let i = 0; i < g.x.length - 1; i += stride) {
    sx.push(g.x[i]);
    sy.push(g.y[i]);
  }
  sx.push(g.x[g.x.length - 1]);
  sy.push(g.y[g.y.length - 1]);

  const N = sx.length;
  const fx = Float64Array.from(sx);
  const fy = Float64Array.from(sy);
  const s = new Float64Array(N);
  for (let i = 1; i < N; i++) {
    s[i] = s[i - 1] + Math.hypot(fx[i] - fx[i - 1], fy[i] - fy[i - 1]);
  }

  const foil = { N, x: fx, y: fy, s, tx: new Float64Array(N), ty: new Float64Array(N) };
  let lines: Array<Array<[number, number]>> = [];
  try {
    const isol = buildGamma(foil, 1.0, alpha);
    const rad = (alpha * Math.PI) / 180;
    const ca = Math.cos(rad);
    const sa = Math.sin(rad);

    // Seed points perpendicular to freestream upstream at x_wind = -0.55
    const ySeeds = [-0.46, -0.34, -0.23, -0.14, -0.07, -0.01, 0.05, 0.13, 0.22, 0.33, 0.45];
    const step = 0.035;
    const maxSteps = 78;

    const toFoil = (xw: number, yw: number): [number, number] => [
      0.5 + (xw - 0.5) * ca - yw * sa,
      (xw - 0.5) * sa + yw * ca,
    ];

    // Inside-polygon guard (ray casting) to stop lines that hit the airfoil
    const isNearBody = (px: number, py: number) => {
      if (px < -0.02 || px > 1.02 || Math.abs(py) > 0.28) return false;
      for (let i = 0; i < N; i++) {
        if ((fx[i] - px) * (fx[i] - px) + (fy[i] - py) * (fy[i] - py) < 0.00022) return true;
      }
      return false;
    };

    lines = ySeeds.map((yw0) => {
      let [px, py] = toFoil(-0.55, yw0);
      const pts: Array<[number, number]> = [[px, py]];
      for (let k = 0; k < maxSteps; k++) {
        const [v1x, v1y] = inviscidVelocity(foil, isol.gam, 1.0, alpha, px, py);
        const m1 = Math.hypot(v1x, v1y);
        if (!Number.isFinite(m1) || m1 < 0.05) break;
        const u1x = v1x / m1;
        const u1y = v1y / m1;
        const mx = px + 0.5 * step * u1x;
        const my = py + 0.5 * step * u1y;
        const [v2x, v2y] = inviscidVelocity(foil, isol.gam, 1.0, alpha, mx, my);
        const m2 = Math.hypot(v2x, v2y);
        if (!Number.isFinite(m2) || m2 < 0.05) break;
        px += step * (v2x / m2);
        py += step * (v2y / m2);
        if (isNearBody(px, py) || px > 1.65) break;
        pts.push([px, py]);
      }
      return pts;
    });
  } catch {
    lines = [];
  }

  streamlineCache = { key, lines };
  return lines;
}

/** Rotate airfoil coordinates (x, y) nose-up by alpha around quarter-chord (0.25, 0) for horizontal freestream. */
function makeTransform(w: number, h: number, alphaDeg: number) {
  const rad = (alphaDeg * Math.PI) / 180;
  const ca = Math.cos(rad);
  const sa = Math.sin(rad);
  const scale = Math.min(w / 1.48, h / 0.86);
  const originX = w * 0.5 - 0.25 * scale;
  const originY = h * 0.52;

  const toScreen = (ax: number, ay: number): [number, number] => {
    const dx = ax - 0.25;
    const dy = ay;
    // Rotate nose-up (+alpha turns +x down, leading edge x=0 up)
    const rx = dx * ca + dy * sa;
    const ry = -dx * sa + dy * ca;
    return [originX + rx * scale, originY - ry * scale];
  };

  const toAirfoilFromScreenX = (sx: number): number => {
    const rx = (sx - originX) / scale;
    return Math.max(0, Math.min(1, 0.25 + rx / (Math.abs(ca) > 0.2 ? ca : 1)));
  };

  return { scale, toScreen, toAirfoilFromScreenX, ca, sa };
}

export function screenXToAirfoilX(w: number, h: number, alphaDeg: number, clientOffsetX: number): number {
  const tr = makeTransform(w, h, alphaDeg);
  return tr.toAirfoilFromScreenX(clientOffsetX);
}

/** Compute outward normal unit vector for a surface marching from stagnation to TE. */
function surfaceOutwardNormal(
  x: number[],
  y: number[],
  i: number,
  side: 'upper' | 'lower'
): [number, number] {
  const i0 = Math.max(0, i - 1);
  const i1 = Math.min(x.length - 1, i + 1);
  const tx = x[i1] - x[i0];
  const ty = y[i1] - y[i0];
  const len = Math.hypot(tx, ty) || 1;
  // Upper marches LE->TE (+x): outward normal points up (-ty, +tx)
  // Lower marches LE->TE (+x): outward normal points down (+ty, -tx)
  if (side === 'upper') return [-ty / len, tx / len];
  return [ty / len, -tx / len];
}

export function drawAirfoilViewport(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  res: AirfoilSolveResult | null,
  opts: AirfoilViewportOptions,
  stale: boolean
): void {
  const pal = getAirfoilPalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (!res || res.geometry.x.length < 4) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '500 12px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('No valid airfoil geometry loaded.', w / 2, h / 2);
    return;
  }

  const alpha = res.alpha_deg ?? 0;
  const tr = makeTransform(w, h, alpha);
  const { toScreen, scale } = tr;

  // 1. Subtle engineering grid in wind coordinates
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  const gridStep = scale * 0.2;
  const cx0 = w * 0.5;
  const cy0 = h * 0.52;
  for (let gx = cx0 % gridStep; gx < w; gx += gridStep) {
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, h);
    ctx.stroke();
  }
  for (let gy = cy0 % gridStep; gy < h; gy += gridStep) {
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(w, gy);
    ctx.stroke();
  }

  // Horizontal freestream arrow indicator on the left edge
  ctx.save();
  ctx.strokeStyle = pal.axis;
  ctx.fillStyle = pal.axis;
  ctx.lineWidth = 1;
  for (const fy of [0.22, 0.52, 0.80]) {
    const yy = h * fy;
    ctx.beginPath();
    ctx.moveTo(14, yy);
    ctx.lineTo(42, yy);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(42, yy);
    ctx.lineTo(36, yy - 3);
    ctx.lineTo(36, yy + 3);
    ctx.closePath();
    ctx.fill();
  }
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.fillText(`V∞ · α = ${alpha >= 0 ? '+' : '−'}${Math.abs(alpha).toFixed(1)}°`, 14, h * 0.22 - 10);
  ctx.restore();

  // 2. Optional cached potential-flow streamlines
  if (opts.showStreamlines) {
    const lines = getPotentialStreamlines(res);
    ctx.save();
    ctx.strokeStyle = pal.stream;
    ctx.lineWidth = 1.1;
    for (const line of lines) {
      if (line.length < 2) continue;
      ctx.beginPath();
      const [x0, y0] = toScreen(line[0][0], line[0][1]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < line.length; i++) {
        const [px, py] = toScreen(line[i][0], line[i][1]);
        ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  // 3. Draw wake centerline (if viscous)
  if (res.wake && res.wake.x.length > 1) {
    ctx.save();
    ctx.strokeStyle = pal.turbStroke;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    const [wx0, wy0] = toScreen(res.wake.x[0], res.wake.y[0]);
    ctx.moveTo(wx0, wy0);
    for (let i = 1; i < res.wake.x.length; i++) {
      const [wx, wy] = toScreen(res.wake.x[i], res.wake.y[i]);
      ctx.lineTo(wx, wy);
    }
    ctx.stroke();
    ctx.restore();
  }

  const hasThermal =
    opts.showThermalField &&
    opts.thermal !== null &&
    opts.thermal.surfaces.upper.n_s > 2 &&
    opts.thermal.surfaces.lower.n_s > 2;
  const isDark = document.documentElement.classList.contains('dark');

  let thRef = 300;
  let thExtreme = 320;
  let thCooling = false;

  // 4. Thermal 2D field halo (replaces delta* ribbon when enabled) OR displacement thickness delta*
  if (hasThermal && opts.thermal) {
    const th = opts.thermal;
    thRef = th.fluid.T_inf;
    const tMin = th.summary.T_wall_min_K;
    const tMax = th.summary.T_wall_max_K;
    if (th.thermal_bc === 'const_temp' && th.T_wall_set !== null) {
      thCooling = th.T_wall_set < thRef;
      thExtreme = th.T_wall_set;
    } else {
      thCooling = (th.q_wall_set ?? 0) < 0;
      thExtreme = thCooling ? tMin : Math.min(tMax, thRef + Math.max(10, (tMax - thRef) * 0.92));
    }
    const span = thCooling ? thRef - thExtreme : thExtreme - thRef;
    drawThermalSurfaceHalo(
      ctx, th.surfaces.upper, th.chord_m, thRef, span, thCooling, opts.thermalNormalScale, toScreen, pal, isDark
    );
    drawThermalSurfaceHalo(
      ctx, th.surfaces.lower, th.chord_m, thRef, span, thCooling, opts.thermalNormalScale, toScreen, pal, isDark
    );
  } else if (res.viscous && res.surfaces.upper.delta_star.length > 2) {
    const drawSurfaceBL = (side: 'upper' | 'lower') => {
      const surf = res.surfaces[side];
      const n = surf.x.length;
      if (n < 3) return;

      const ox: number[] = [];
      const oy: number[] = [];
      for (let i = 0; i < n; i++) {
        const [nx, ny] = surfaceOutwardNormal(surf.x, surf.y, i, side);
        const thick = Math.max(0, Math.min(0.08, surf.delta_star[i])) * opts.blScale;
        ox.push(surf.x[i] + nx * thick);
        oy.push(surf.y[i] + ny * thick);
      }

      // Draw contiguous laminar & turbulent ribbon segments
      let start = 0;
      while (start < n - 1) {
        const reg = surf.regime[start];
        let end = start + 1;
        while (end < n && surf.regime[end] === reg) end++;
        const segEnd = Math.min(n - 1, end);

        ctx.beginPath();
        const [sx0, sy0] = toScreen(surf.x[start], surf.y[start]);
        ctx.moveTo(sx0, sy0);
        for (let i = start + 1; i <= segEnd; i++) {
          const [px, py] = toScreen(surf.x[i], surf.y[i]);
          ctx.lineTo(px, py);
        }
        for (let i = segEnd; i >= start; i--) {
          const [px, py] = toScreen(ox[i], oy[i]);
          ctx.lineTo(px, py);
        }
        ctx.closePath();
        ctx.fillStyle = reg === 'turbulent' ? pal.turbFill : pal.lamFill;
        ctx.fill();

        ctx.beginPath();
        const [ex0, ey0] = toScreen(ox[start], oy[start]);
        ctx.moveTo(ex0, ey0);
        for (let i = start + 1; i <= segEnd; i++) {
          const [px, py] = toScreen(ox[i], oy[i]);
          ctx.lineTo(px, py);
        }
        ctx.strokeStyle = reg === 'turbulent' ? pal.turbStroke : pal.lamStroke;
        ctx.lineWidth = 1.9;
        ctx.stroke();

        start = end;
      }
    };

    drawSurfaceBL('upper');
    drawSurfaceBL('lower');
  }

  // 5. Optional Cp pressure vectors normal to airfoil surface
  if (opts.showCpVectors) {
    const drawCpVecs = (side: 'upper' | 'lower') => {
      const surf = res.surfaces[side];
      const n = surf.x.length;
      const step = Math.max(3, Math.floor(n / 22));
      const cpScale = 0.055; // chord units per unit Cp
      for (let i = 1; i < n; i += step) {
        const cp = surf.Cp[i];
        if (!Number.isFinite(cp)) continue;
        const [nx, ny] = surfaceOutwardNormal(surf.x, surf.y, i, side);
        // Suction (Cp < 0) points outward; pressure (Cp > 0) points inward (drawn outside pushing in)
        const mag = Math.min(0.24, Math.abs(cp) * cpScale);
        if (mag < 0.008) continue;
        const [bx, by] = toScreen(surf.x[i], surf.y[i]);
        const [tx, ty] = toScreen(surf.x[i] + nx * mag, surf.y[i] + ny * mag);

        const isSuction = cp < 0;
        ctx.strokeStyle = isSuction ? pal.cpSuction : pal.cpPressure;
        ctx.fillStyle = isSuction ? pal.cpSuction : pal.cpPressure;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(tx, ty);
        ctx.stroke();

        // Arrowhead direction
        const [ax, ay, px, py] = isSuction ? [tx, ty, bx, by] : [bx, by, tx, ty];
        const dx = ax - px;
        const dy = ay - py;
        const len = Math.hypot(dx, dy) || 1;
        const ux = dx / len;
        const uy = dy / len;
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ax - ux * 4.5 + uy * 2.2, ay - uy * 4.5 - ux * 2.2);
        ctx.lineTo(ax - ux * 4.5 - uy * 2.2, ay - uy * 4.5 + ux * 2.2);
        ctx.closePath();
        ctx.fill();
      }
    };
    drawCpVecs('upper');
    drawCpVecs('lower');
  }

  // 6. Solid airfoil body & dashed chord line
  const gx = res.geometry.x;
  const gy = res.geometry.y;
  ctx.beginPath();
  const [p0x, p0y] = toScreen(gx[0], gy[0]);
  ctx.moveTo(p0x, p0y);
  for (let i = 1; i < gx.length; i++) {
    const [px, py] = toScreen(gx[i], gy[i]);
    ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = pal.foilFill;
  ctx.fill();
  ctx.strokeStyle = pal.foilStroke;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Chord line & quarter-chord marker
  ctx.save();
  const [leX, leY] = toScreen(0, 0);
  const [teX, teY] = toScreen(1, 0);
  ctx.strokeStyle = pal.chord;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(leX, leY);
  ctx.lineTo(teX, teY);
  ctx.stroke();
  ctx.restore();

  const [qcX, qcY] = toScreen(0.25, 0);
  ctx.strokeStyle = pal.foilStroke;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.arc(qcX, qcY, 3, 0, Math.PI * 2);
  ctx.stroke();

  // 7. Leading-edge stagnation point marker
  if (
    res.geometry.x_stag !== undefined &&
    res.geometry.y_stag !== undefined &&
    Number.isFinite(res.geometry.x_stag)
  ) {
    const [stX, stY] = toScreen(res.geometry.x_stag, res.geometry.y_stag);
    ctx.save();
    ctx.fillStyle = pal.stag;
    ctx.beginPath();
    ctx.moveTo(stX, stY - 5);
    ctx.lineTo(stX + 5, stY);
    ctx.lineTo(stX, stY + 5);
    ctx.lineTo(stX - 5, stY);
    ctx.closePath();
    ctx.fill();
    ctx.strokeStyle = pal.bg;
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
  }

  // 8. Transition markers x_tr (upper & lower)
  const drawTrMarker = (side: 'upper' | 'lower', xTr: number | null) => {
    if (xTr === null || !Number.isFinite(xTr) || xTr >= 0.995) return;
    const surf = res.surfaces[side];
    if (surf.x.length < 2) return;
    // Find surface point nearest xTr
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < surf.x.length; i++) {
      const d = Math.abs(surf.x[i] - xTr);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    const [nx, ny] = surfaceOutwardNormal(surf.x, surf.y, best, side);
    const [sx, sy] = toScreen(surf.x[best], surf.y[best]);
    const [ex, ey] = toScreen(surf.x[best] + nx * 0.095, surf.y[best] + ny * 0.095);

    ctx.save();
    ctx.strokeStyle = pal.turbStroke;
    ctx.fillStyle = pal.turbStroke;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = '600 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = side === 'upper' ? 'bottom' : 'top';
    ctx.fillText(`x_tr ${xTr.toFixed(2)}`, ex, ey + (side === 'upper' ? -3 : 3));
    ctx.restore();
  };

  if (res.viscous) {
    drawTrMarker('upper', res.scalars.x_tr_top);
    drawTrMarker('lower', res.scalars.x_tr_bot);
  }

  // 9. Synchronized chordwise probe line
  const [prTopX, prTopY] = toScreen(opts.probeX, 0.22);
  const [prBotX, prBotY] = toScreen(opts.probeX, -0.22);
  ctx.save();
  ctx.strokeStyle = pal.probe;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(prTopX, prTopY);
  ctx.lineTo(prBotX, prBotY);
  ctx.stroke();
  ctx.restore();

  // 10. Corner status watermark + thermal colorbar if active
  if (hasThermal && opts.thermal) {
    drawThermalColorbar(ctx, h, thRef, thExtreme, thCooling, pal, isDark);
  }
  ctx.save();
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = pal.textMuted;
  const scaleTag = hasThermal
    ? `BL ×${opts.thermalNormalScale} (T field)`
    : `δ* ×${opts.blScale}`;
  ctx.fillText(`${res.geometry.name} · ${res.npanel ?? 199} panels · ${scaleTag}`, w - 12, h - 10);

  if (stale) {
    ctx.textAlign = hasThermal ? 'right' : 'left';
    ctx.fillStyle = pal.alertCrit;
    ctx.fillText('SHOWING LAST CONVERGED STATE', hasThermal ? w - 12 : 12, hasThermal ? 18 : h - 10);
  }
  ctx.restore();
}
