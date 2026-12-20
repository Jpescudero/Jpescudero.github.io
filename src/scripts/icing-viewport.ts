/**
 * Viewport 01 Canvas 2D Renderer for 2D Airfoil Icing:
 *   - Zoomed leading-edge view (or full-chord toggle)
 *   - Potential-flow streamlines around the active contour
 *   - Real droplet trajectories (hit vs. miss) + highlighted limiting trajectories
 *   - Explicit stagnation point and upper/lower impingement limit markers
 *   - Concentric ice-accretion layers (k = 0..n_steps) colored by n(s)
 *     (opaque white for rime n≈1, translucent cyan-blue for glaze n≈0)
 *   - Subtle runback arrows along the surface where n < 1
 *   - Synchronized hover/drag probe (s/c)
 */

import type { IcingWorkerPayload, PotentialFlowResult } from '@/lib/icing';

export interface IcingViewportOptions {
  zoomMode: 'le' | 'full';
  showStreamlines: boolean;
  showTrajectories: boolean;
  showRunback: boolean;
  probeSOverC: number | null;
  chordM: number;
  alphaDeg: number;
}

export function getIcingPalette() {
  const isDark = document.documentElement.classList.contains('dark');
  return isDark
    ? {
        bg: '#0d1321',
        grid: 'rgba(116, 140, 171, 0.13)',
        axis: 'rgba(116, 140, 171, 0.38)',
        text: '#f0ebd8',
        textMuted: '#9eb3cb',
        foilFill: '#1d2d44',
        foilStroke: '#f0ebd8',
        layerRing: 'rgba(191, 219, 254, 0.55)',
        rimeRgb: [244, 248, 252] as [number, number, number],
        glazeRgb: [56, 189, 248] as [number, number, number],
        stream: 'rgba(158, 179, 203, 0.28)',
        dropHit: 'rgba(232, 141, 85, 0.62)',
        dropMiss: 'rgba(116, 140, 171, 0.26)',
        dropLimit: '#e88d55',
        impUpper: '#e88d55',
        impLower: '#56ccf2',
        stag: '#f0ebd8',
        runback: '#56ccf2',
        probe: 'rgba(240, 235, 216, 0.65)',
        alertCrit: '#ef6b6b',
        alertWarn: '#e88d55',
        alertOk: '#65c18c',
      }
    : {
        bg: '#f7f3e6',
        grid: 'rgba(29, 45, 68, 0.09)',
        axis: 'rgba(29, 45, 68, 0.34)',
        text: '#0d1321',
        textMuted: '#3e5c76',
        foilFill: '#1d2d44',
        foilStroke: '#0d1321',
        layerRing: 'rgba(29, 78, 216, 0.42)',
        rimeRgb: [252, 252, 255] as [number, number, number],
        glazeRgb: [14, 165, 233] as [number, number, number],
        stream: 'rgba(62, 92, 118, 0.24)',
        dropHit: 'rgba(200, 90, 43, 0.62)',
        dropMiss: 'rgba(62, 92, 118, 0.24)',
        dropLimit: '#c85a2b',
        impUpper: '#c85a2b',
        impLower: '#0284c7',
        stag: '#0d1321',
        runback: '#0284c7',
        probe: 'rgba(13, 19, 33, 0.62)',
        alertCrit: '#b82929',
        alertWarn: '#c85a2b',
        alertOk: '#1f7a4d',
      };
}

function iceColorFromN(n: number, pal: ReturnType<typeof getIcingPalette>, alphaOverride?: number): string {
  const t = Math.min(Math.max(n, 0), 1);
  const r = Math.round(pal.glazeRgb[0] + (pal.rimeRgb[0] - pal.glazeRgb[0]) * t);
  const g = Math.round(pal.glazeRgb[1] + (pal.rimeRgb[1] - pal.glazeRgb[1]) * t);
  const b = Math.round(pal.glazeRgb[2] + (pal.rimeRgb[2] - pal.glazeRgb[2]) * t);
  const a = alphaOverride ?? 0.5 + 0.45 * t;
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(2)})`;
}

export function resizeCanvasHiDPI(canvas: HTMLCanvasElement): { width: number; height: number; ctx: CanvasRenderingContext2D } | null {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.round(rect.width * dpr);
  const targetH = Math.round(rect.height * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { width: rect.width, height: rect.height, ctx };
}

/** Sample approximate streamlines from the cached panel-method flow (if supplied). */
export function computeStreamlines(
  flow: PotentialFlowResult,
  yOffsets: number[],
  xStart: number,
  xEnd: number,
  stepLen: number
): Array<Array<[number, number]>> {
  const lines: Array<Array<[number, number]>> = [];
  const vel = new Float64Array(2);
  const c = flow.airfoil.chord;
  const alphaRad = (flow.alpha_deg * Math.PI) / 180;
  const ex = Math.cos(alphaRad);
  const ey = Math.sin(alphaRad);
  const pxHat = -ey;
  const pyHat = ex;

  for (const y0 of yOffsets) {
    let x = xStart * ex + y0 * pxHat;
    let y = xStart * ey + y0 * pyHat;
    const pts: Array<[number, number]> = [[x, y]];
    for (let s = 0; s < 140; s++) {
      flow.getVelocityInto(x, y, vel);
      const mag = Math.hypot(vel[0], vel[1]);
      if (mag < 1e-4) break;
      const xn = x + (vel[0] / mag) * stepLen;
      const yn = y + (vel[1] / mag) * stepLen;
      // Avoid tunneling through the leading edge
      if (xn * ex + yn * ey > xEnd) {
        pts.push([xn, yn]);
        break;
      }
      if (Math.hypot(xn - flow.x_stag, yn - flow.y_stag) < 0.008 * c && s > 4) {
        break;
      }
      x = xn;
      y = yn;
      pts.push([x, y]);
    }
    if (pts.length > 2) lines.push(pts);
  }
  return lines;
}

export interface ViewportTransform {
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  toPx: (x: number, y: number) => [number, number];
  fromPx: (px: number, py: number) => [number, number];
}

export function getViewportTransform(
  width: number,
  height: number,
  chordM: number,
  zoomMode: 'le' | 'full',
  payload: IcingWorkerPayload | null
): ViewportTransform {
  let xMin: number;
  let xMax: number;
  let yCenter = 0;
  let spanX: number;

  if (zoomMode === 'le') {
    xMin = -0.14 * chordM;
    xMax = 0.24 * chordM;
    spanX = xMax - xMin;
    if (payload && payload.contours.length > 0) {
      const base = payload.contours[0];
      let leY = 0;
      let minX = Infinity;
      for (let i = 0; i < base.x.length; i++) {
        if (base.x[i] < minX) {
          minX = base.x[i];
          leY = base.y[i];
        }
      }
      yCenter = leY;
    }
  } else {
    xMin = -0.16 * chordM;
    xMax = 1.08 * chordM;
    spanX = xMax - xMin;
  }

  const aspect = width / Math.max(height, 1);
  const spanY = spanX / aspect;
  const yMin = yCenter - 0.5 * spanY;
  const yMax = yCenter + 0.5 * spanY;

  const toPx = (x: number, y: number): [number, number] => [
    ((x - xMin) / (xMax - xMin)) * width,
    height - ((y - yMin) / (yMax - yMin)) * height,
  ];
  const fromPx = (px: number, py: number): [number, number] => [
    xMin + (px / width) * (xMax - xMin),
    yMin + ((height - py) / height) * (yMax - yMin),
  ];

  return { xMin, xMax, yMin, yMax, toPx, fromPx };
}

export function drawIcingViewport(
  canvas: HTMLCanvasElement,
  payload: IcingWorkerPayload | null,
  streamlines: Array<Array<[number, number]>>,
  opts: IcingViewportOptions
): ViewportTransform | null {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return null;
  const { width, height, ctx } = sized;
  const pal = getIcingPalette();

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  const chord = opts.chordM;
  const xf = getViewportTransform(width, height, chord, opts.zoomMode, payload);

  // Subtle coordinate grid in % chord
  const stepC = opts.zoomMode === 'le' ? 0.05 : 0.2;
  const stepM = stepC * chord;
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let gx = Math.floor(xf.xMin / stepM) * stepM; gx <= xf.xMax; gx += stepM) {
    const [px] = xf.toPx(gx, 0);
    ctx.moveTo(px, 0);
    ctx.lineTo(px, height);
  }
  for (let gy = Math.floor(xf.yMin / stepM) * stepM; gy <= xf.yMax; gy += stepM) {
    const [, py] = xf.toPx(0, gy);
    ctx.moveTo(0, py);
    ctx.lineTo(width, py);
  }
  ctx.stroke();

  // Chord reference axis (y = 0)
  const [, y0Px] = xf.toPx(0, 0);
  if (y0Px >= 0 && y0Px <= height) {
    ctx.strokeStyle = pal.axis;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, y0Px);
    ctx.lineTo(width, y0Px);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Axis ticks at bottom
  ctx.fillStyle = pal.textMuted;
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  for (let gx = Math.ceil(xf.xMin / stepM) * stepM; gx <= xf.xMax; gx += stepM) {
    const [px] = xf.toPx(gx, 0);
    if (px < 20 || px > width - 20) continue;
    const pct = (gx / chord) * 100;
    ctx.fillText(`${pct.toFixed(0)}%c`, px, height - 6);
  }

  if (!payload) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Calculando flujo y trayectorias...', width * 0.5, height * 0.5);
    return xf;
  }

  // 1. Optional streamlines
  if (opts.showStreamlines && streamlines.length > 0) {
    ctx.strokeStyle = pal.stream;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const line of streamlines) {
      for (let i = 0; i < line.length; i++) {
        const [px, py] = xf.toPx(line[i][0], line[i][1]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
  }

  // 2. Droplet trajectories (miss behind hit)
  if (opts.showTrajectories) {
    ctx.lineWidth = 1;
    ctx.strokeStyle = pal.dropMiss;
    ctx.beginPath();
    for (const tr of payload.trajectories) {
      if (tr.hit || tr.xs.length < 2) continue;
      for (let i = 0; i < tr.xs.length; i++) {
        const [px, py] = xf.toPx(tr.xs[i], tr.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
    ctx.stroke();

    ctx.strokeStyle = pal.dropHit;
    ctx.beginPath();
    for (const tr of payload.trajectories) {
      if (!tr.hit || tr.xs.length < 2) continue;
      for (let i = 0; i < tr.xs.length; i++) {
        const [px, py] = xf.toPx(tr.xs[i], tr.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
    }
    ctx.stroke();

    // Limiting trajectories (dashed copper)
    ctx.strokeStyle = pal.dropLimit;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    for (const lim of [payload.limit_upper_traj, payload.limit_lower_traj]) {
      if (!lim || lim.xs.length < 2) continue;
      ctx.beginPath();
      for (let i = 0; i < lim.xs.length; i++) {
        const [px, py] = xf.toPx(lim.xs[i], lim.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // 3. Concentric multi-step ice accretion layers (outermost fill + ring outlines)
  const contours = payload.contours;
  const nMean = payload.summary.n_stag;
  if (contours.length > 1) {
    const outer = contours[contours.length - 1];
    ctx.fillStyle = iceColorFromN(nMean, pal, 0.42 + 0.35 * nMean);
    ctx.beginPath();
    for (let i = 0; i < outer.x.length; i++) {
      const [px, py] = xf.toPx(outer.x[i], outer.y[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();

    // Color-coded outer rim segments by local n_freeze
    const d = payload.distributions;
    if (d.x.length > 1 && outer.x.length === d.x.length + 1) {
      ctx.lineWidth = 2.6;
      for (let i = 0; i < d.x.length; i++) {
        if (d.thickness_mm[i] <= 0.01) continue;
        const [px0, py0] = xf.toPx(outer.x[i], outer.y[i]);
        const [px1, py1] = xf.toPx(outer.x[i + 1], outer.y[i + 1]);
        ctx.strokeStyle = iceColorFromN(d.n_freeze[i], pal, 0.92);
        ctx.beginPath();
        ctx.moveTo(px0, py0);
        ctx.lineTo(px1, py1);
        ctx.stroke();
      }
    }

    // Intermediate growth rings k = 1..n_steps
    ctx.lineWidth = 1.05;
    for (let k = 1; k < contours.length; k++) {
      const layer = contours[k];
      const isLast = k === contours.length - 1;
      ctx.strokeStyle = isLast ? iceColorFromN(nMean, pal, 0.95) : pal.layerRing;
      ctx.beginPath();
      for (let i = 0; i < layer.x.length; i++) {
        const [px, py] = xf.toPx(layer.x[i], layer.y[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }

  // 4. Clean base airfoil (k = 0) drawn cleanly on top so ice silhouette pops clearly
  const base = contours[0];
  if (base && base.x.length > 2) {
    ctx.fillStyle = pal.foilFill;
    ctx.strokeStyle = pal.foilStroke;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < base.x.length; i++) {
      const [px, py] = xf.toPx(base.x[i], base.y[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // 5. Subtle runback direction arrows where m_runback > 0 (n < 1)
  if (opts.showRunback) {
    const d = payload.distributions;
    const rb = payload.m_runback;
    const arrowLenPx = opts.zoomMode === 'le' ? 12 : 8;
    const stride = opts.zoomMode === 'le' ? 2 : 4;
    ctx.strokeStyle = pal.runback;
    ctx.fillStyle = pal.runback;
    ctx.lineWidth = 1.1;

    for (let i = 1; i < d.x.length - 1; i += stride) {
      if (rb[i] <= 1e-5 || d.n_freeze[i] >= 0.98) continue;
      if (d.x[i] < xf.xMin || d.x[i] > xf.xMax) continue;
      const dx = d.x[i + 1] - d.x[i - 1];
      const dy = d.y[i + 1] - d.y[i - 1];
      const len = Math.hypot(dx, dy);
      if (len < 1e-12) continue;
      // Tangent points forward on lower (s < 0), backward on upper (s > 0).
      // Runback always moves AWAY from stagnation: +t for s > 0, -t for s < 0.
      const dir = d.s[i] >= 0 ? 1 : -1;
      const [px, py] = xf.toPx(d.x[i], d.y[i]);
      const txPx = (dx / len) * dir;
      const tyPx = -(dy / len) * dir;
      const nxPx = -tyPx;
      const nyPx = txPx;
      const off = 9;
      const ax = px + nxPx * off;
      const ay = py + nyPx * off;
      const bx = ax + txPx * arrowLenPx;
      const by = ay + tyPx * arrowLenPx;

      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx - txPx * 4 + nxPx * 2.5, by - tyPx * 4 + nyPx * 2.5);
      ctx.lineTo(bx - txPx * 4 - nxPx * 2.5, by - tyPx * 4 - nyPx * 2.5);
      ctx.closePath();
      ctx.fill();
    }
  }

  // 6. Impingement limits & stagnation markers
  const drawMarker = (x: number, y: number, color: string, label: string, dyLabel: number) => {
    const [px, py] = xf.toPx(x, y);
    if (px < -10 || px > width + 10 || py < -10 || py > height + 10) return;
    ctx.fillStyle = color;
    ctx.strokeStyle = pal.bg;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(px, py, 4.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.font = 'bold 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = color;
    ctx.fillText(label, px + 7, py + dyLabel);
  };

  drawMarker(payload.x_stag, payload.y_stag, pal.stag, 'Stag', 3);
  if (payload.summary.s_upper > 1e-5) {
    drawMarker(payload.x_upper, payload.y_upper, pal.impUpper, 's_up', -5);
  }
  if (payload.summary.s_lower < -1e-5) {
    drawMarker(payload.x_lower, payload.y_lower, pal.impLower, 's_lo', 11);
  }

  // 7. Synchronized probe marker (s/c)
  if (opts.probeSOverC !== null) {
    const d = payload.distributions;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < d.s.length; i++) {
      const dist = Math.abs(d.s[i] / chord - opts.probeSOverC);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    }
    const [px, py] = xf.toPx(d.x[best], d.y[best]);
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(px, py, 7, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Corner regime / alpha tag
  ctx.fillStyle = pal.textMuted;
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillText(
    `${opts.zoomMode === 'le' ? 'LE Zoom (−14%..+24% c)' : 'Full Airfoil'} · α=${opts.alphaDeg.toFixed(1)}° · Capas=${contours.length - 1}`,
    10,
    16
  );

  return xf;
}
