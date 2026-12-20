/**
 * Viewport 02 Tabbed Engineering Charts:
 *   Tab 'cp'    : Pressure coefficient -Cp(x) (aerodynamic inverted vertical axis),
 *                 optional inviscid reference & critical Cp*(M) line.
 *   Tab 'bl'    : Boundary-layer distributions Cf(x) (left axis) + delta*(x) or H(x)
 *                 (right axis) with laminar/turbulent transition markers.
 *   Tab 'polar' : Side-by-side CL(alpha) and CL–CD polar plots with current
 *                 operating point highlighted and click-to-jump alpha hit testing.
 */

import type {
  AirfoilSolveResult,
  AirfoilThermalResult,
  PolarPoint,
} from '@/lib/simulations/airfoil';
import { getAirfoilPalette } from './airfoil-viewport';

export type ChartTab = 'cp' | 'bl' | 'thermal' | 'polar';
export type BLSecondaryMetric = 'delta_star' | 'H';
export type ThermalChartView = 'h' | 'nu' | 'thickness' | 'profiles';

export interface ChartDrawState {
  tab: ChartTab;
  blMetric: BLSecondaryMetric;
  thermalView: ThermalChartView;
  thermal: AirfoilThermalResult | null;
  showInviscidCp: boolean;
  probeX: number; // [0..1]
  polarPoints: PolarPoint[];
  currentAlpha: number;
  currentCL: number | null;
  currentCD: number | null;
}

function drawGridBox(
  ctx: CanvasRenderingContext2D,
  x0: number,
  y0: number,
  pw: number,
  ph: number,
  pal: ReturnType<typeof getAirfoilPalette>,
  nx = 5,
  ny = 4
) {
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  for (let i = 0; i <= nx; i++) {
    const gx = x0 + (i / nx) * pw;
    ctx.beginPath();
    ctx.moveTo(gx, y0);
    ctx.lineTo(gx, y0 + ph);
    ctx.stroke();
  }
  for (let j = 0; j <= ny; j++) {
    const gy = y0 + (j / ny) * ph;
    ctx.beginPath();
    ctx.moveTo(x0, gy);
    ctx.lineTo(x0 + pw, gy);
    ctx.stroke();
  }
  ctx.strokeStyle = pal.axis;
  ctx.lineWidth = 1.1;
  ctx.strokeRect(x0, y0, pw, ph);
}

function sampleAtX(xs: number[], ys: number[], xq: number): number | null {
  for (let i = 1; i < xs.length; i++) {
    if ((xq >= xs[i - 1] && xq <= xs[i]) || (xq <= xs[i - 1] && xq >= xs[i])) {
      const dx = xs[i] - xs[i - 1];
      const t = Math.abs(dx) > 1e-12 ? (xq - xs[i - 1]) / dx : 0;
      return ys[i - 1] + t * (ys[i] - ys[i - 1]);
    }
  }
  return null;
}

export function chartScreenXToProbeX(w: number, clientOffsetX: number): number {
  const padL = w < 440 ? 46 : 54;
  const padR = w < 440 ? 46 : 54;
  const pw = Math.max(10, w - padL - padR);
  return Math.max(0, Math.min(1, (clientOffsetX - padL) / pw));
}

export function hitTestPolarAlpha(
  w: number,
  h: number,
  points: PolarPoint[],
  clientX: number,
  clientY: number
): number | null {
  const conv = points.filter((p) => p.converged && Number.isFinite(p.CL));
  if (conv.length < 2) return null;

  const padT = 26;
  const padB = 34;
  const gap = 36;
  const padL = 48;
  const padR = 16;
  const pw = Math.max(10, (w - padL - padR - gap) * 0.5);
  const ph = Math.max(10, h - padT - padB);
  // Only hit-test left CL(alpha) panel
  if (clientX < padL - 8 || clientX > padL + pw + 8 || clientY < padT - 8 || clientY > padT + ph + 8) {
    return null;
  }

  let minA = Infinity;
  let maxA = -Infinity;
  for (const p of conv) {
    if (p.alpha_deg < minA) minA = p.alpha_deg;
    if (p.alpha_deg > maxA) maxA = p.alpha_deg;
  }
  if (maxA <= minA) return null;
  const targetAlpha = minA + ((clientX - padL) / pw) * (maxA - minA);
  let best: PolarPoint | null = null;
  let bestD = Infinity;
  for (const p of conv) {
    const d = Math.abs(p.alpha_deg - targetAlpha);
    if (d < bestD) {
      bestD = d;
      best = p;
    }
  }
  return best ? best.alpha_deg : null;
}

export function drawAirfoilCharts(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  res: AirfoilSolveResult | null,
  state: ChartDrawState
): void {
  const pal = getAirfoilPalette();
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, w, h);

  if (state.tab === 'polar') {
    drawPolarTab(ctx, w, h, state, pal);
    return;
  }

  if (state.tab === 'thermal') {
    drawThermalTab(ctx, w, h, res, state, pal);
    return;
  }

  if (!res || res.surfaces.upper.x.length < 2) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '500 12px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Run a valid airfoil case to inspect distributions.', w / 2, h / 2);
    return;
  }

  if (state.tab === 'cp') {
    drawCpTab(ctx, w, h, res, state, pal);
  } else {
    drawBLTab(ctx, w, h, res, state, pal);
  }
}

function drawCpTab(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  res: AirfoilSolveResult,
  state: ChartDrawState,
  pal: ReturnType<typeof getAirfoilPalette>
): void {
  const padL = w < 440 ? 46 : 54;
  const padR = 22;
  const padT = 26;
  const padB = 34;
  const pw = Math.max(10, w - padL - padR);
  const ph = Math.max(10, h - padT - padB);

  const up = res.surfaces.upper;
  const lo = res.surfaces.lower;

  let cpMin = -1.5;
  let cpMax = 1.05;
  for (const arr of [up.Cp, lo.Cp]) {
    for (const v of arr) {
      if (Number.isFinite(v)) {
        if (v < cpMin) cpMin = v;
        if (v > cpMax) cpMax = v;
      }
    }
  }
  // Clamp extreme suction spikes visually while giving breathing room
  cpMin = Math.max(-8, Math.floor((cpMin - 0.15) * 2) / 2);
  cpMax = Math.min(1.5, Math.ceil((cpMax + 0.05) * 2) / 2);

  // Inverted Y axis: cpMin (-Cp high) at TOP, cpMax (+1) at BOTTOM
  const xToPx = (x: number) => padL + x * pw;
  const cpToPx = (cp: number) => padT + ((cp - cpMin) / (cpMax - cpMin)) * ph;

  drawGridBox(ctx, padL, padT, pw, ph, pal, 5, 5);

  // Zero Cp dashed line
  if (0 >= cpMin && 0 <= cpMax) {
    const y0 = cpToPx(0);
    ctx.save();
    ctx.strokeStyle = pal.axis;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(padL + pw, y0);
    ctx.stroke();
    ctx.restore();
  }

  // Critical Cp*(M) horizontal line if visible
  if (res.cp_crit !== null && res.cp_crit !== undefined && res.cp_crit >= cpMin && res.cp_crit <= cpMax) {
    const yc = cpToPx(res.cp_crit);
    ctx.save();
    ctx.strokeStyle = pal.alertCrit;
    ctx.lineWidth = 1.2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, yc);
    ctx.lineTo(padL + pw, yc);
    ctx.stroke();
    ctx.font = '600 9px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.alertCrit;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`Cp* = ${res.cp_crit.toFixed(2)}`, padL + pw - 4, yc - 2);
    ctx.restore();
  }

  const plotCurve = (xs: number[], ys: number[], color: string, lw: number, dash: number[] = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(ys[i])) continue;
      const px = xToPx(xs[i]);
      const py = Math.max(padT, Math.min(padT + ph, cpToPx(ys[i])));
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  };

  if (state.showInviscidCp) {
    plotCurve(up.x, up.Cp_inviscid, pal.inviscidRef, 1.1, [4, 3]);
    plotCurve(lo.x, lo.Cp_inviscid, pal.inviscidRef, 1.1, [4, 3]);
  }
  plotCurve(lo.x, lo.Cp, pal.lowerRef, 2.0);
  plotCurve(up.x, up.Cp, pal.upperRef, 2.2);

  // Axis ticks & labels
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 5; i++) {
    const val = cpMin + (i / 5) * (cpMax - cpMin);
    ctx.fillText(val.toFixed(1), padL - 6, padT + (i / 5) * ph);
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 5; i++) {
    const xv = i / 5;
    ctx.fillText(xv.toFixed(1), xToPx(xv), padT + ph + 6);
  }
  ctx.fillStyle = pal.text;
  ctx.font = '600 9.5px "Saira", sans-serif';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('Cp (INVERTED ↑ SUCTION)', padL, padT - 6);
  ctx.textAlign = 'center';
  ctx.fillText('x / c', padL + pw / 2, h - 4);

  // Legend
  ctx.textAlign = 'right';
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.upperRef;
  ctx.fillText('— Upper', padL + pw - 58, padT - 6);
  ctx.fillStyle = pal.lowerRef;
  ctx.fillText('— Lower', padL + pw, padT - 6);

  // Synchronized probe cursor & sample dots
  const pxProbe = xToPx(state.probeX);
  ctx.save();
  ctx.strokeStyle = pal.probe;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pxProbe, padT);
  ctx.lineTo(pxProbe, padT + ph);
  ctx.stroke();
  ctx.restore();

  const cpu = sampleAtX(up.x, up.Cp, state.probeX);
  const cpl = sampleAtX(lo.x, lo.Cp, state.probeX);
  if (cpu !== null) {
    ctx.fillStyle = pal.upperRef;
    ctx.beginPath();
    ctx.arc(pxProbe, Math.max(padT, Math.min(padT + ph, cpToPx(cpu))), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
  if (cpl !== null) {
    ctx.fillStyle = pal.lowerRef;
    ctx.beginPath();
    ctx.arc(pxProbe, Math.max(padT, Math.min(padT + ph, cpToPx(cpl))), 3.5, 0, Math.PI * 2);
    ctx.fill();
  }
  if (cpu !== null || cpl !== null) {
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.text;
    ctx.textAlign = state.probeX > 0.65 ? 'right' : 'left';
    const tx = state.probeX > 0.65 ? pxProbe - 6 : pxProbe + 6;
    ctx.textBaseline = 'top';
    ctx.fillText(
      `x/c=${state.probeX.toFixed(2)}  U:${cpu?.toFixed(2) ?? '—'}  L:${cpl?.toFixed(2) ?? '—'}`,
      tx,
      padT + 5
    );
  }
}

function drawBLTab(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  res: AirfoilSolveResult,
  state: ChartDrawState,
  pal: ReturnType<typeof getAirfoilPalette>
): void {
  const padL = w < 440 ? 46 : 54;
  const padR = w < 440 ? 46 : 54;
  const padT = 26;
  const padB = 34;
  const pw = Math.max(10, w - padL - padR);
  const ph = Math.max(10, h - padT - padB);

  const up = res.surfaces.upper;
  const lo = res.surfaces.lower;
  const secKey = state.blMetric;

  let cfMin = 0;
  let cfMax = 0.008;
  for (const arr of [up.Cf, lo.Cf]) {
    for (const v of arr) {
      if (Number.isFinite(v)) {
        if (v < cfMin) cfMin = v;
        if (v > cfMax) cfMax = v;
      }
    }
  }
  cfMin = Math.min(-0.0005, cfMin * 1.1);
  cfMax = Math.min(0.03, Math.max(0.004, cfMax * 1.12));

  let sMin = 0;
  let sMax = secKey === 'H' ? 4.5 : 0.015;
  const secUp = secKey === 'H' ? up.H : up.delta_star;
  const secLo = secKey === 'H' ? lo.H : lo.delta_star;
  for (const arr of [secUp, secLo]) {
    for (const v of arr) {
      if (Number.isFinite(v) && v > sMax) sMax = v;
    }
  }
  sMax = secKey === 'H' ? Math.min(10, Math.max(4.0, sMax * 1.1)) : Math.min(0.08, sMax * 1.15);

  const xToPx = (x: number) => padL + x * pw;
  const cfToPx = (v: number) => padT + ph - ((v - cfMin) / (cfMax - cfMin)) * ph;
  const secToPx = (v: number) => padT + ph - ((v - sMin) / (sMax - sMin)) * ph;

  drawGridBox(ctx, padL, padT, pw, ph, pal, 5, 4);

  // Cf = 0 separation reference line
  const yZero = cfToPx(0);
  ctx.save();
  ctx.strokeStyle = pal.alertCrit;
  ctx.globalAlpha = 0.45;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(padL, yZero);
  ctx.lineTo(padL + pw, yZero);
  ctx.stroke();
  ctx.restore();

  // Transition vertical markers
  if (res.scalars.x_tr_top !== null && res.scalars.x_tr_top < 0.995) {
    ctx.save();
    ctx.strokeStyle = pal.upperRef;
    ctx.globalAlpha = 0.45;
    ctx.setLineDash([2, 3]);
    const xtr = xToPx(res.scalars.x_tr_top);
    ctx.beginPath();
    ctx.moveTo(xtr, padT);
    ctx.lineTo(xtr, padT + ph);
    ctx.stroke();
    ctx.restore();
  }

  const drawCurve = (
    xs: number[],
    ys: number[],
    yMap: (v: number) => number,
    color: string,
    lw: number,
    dash: number[] = []
  ) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(ys[i])) continue;
      const px = xToPx(xs[i]);
      const py = Math.max(padT, Math.min(padT + ph, yMap(ys[i])));
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  };

  // Solid = Cf (left axis), Dashed = delta*/c or H (right axis)
  drawCurve(lo.x, lo.Cf, cfToPx, pal.lowerRef, 1.8);
  drawCurve(up.x, up.Cf, cfToPx, pal.upperRef, 2.0);
  drawCurve(lo.x, secLo, secToPx, pal.lowerRef, 1.5, [5, 3]);
  drawCurve(up.x, secUp, secToPx, pal.upperRef, 1.6, [5, 3]);

  // Axis ticks
  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const v = cfMin + (i / 4) * (cfMax - cfMin);
    ctx.fillText((v * 1000).toFixed(1), padL - 5, cfToPx(v));
  }
  ctx.textAlign = 'left';
  for (let i = 0; i <= 4; i++) {
    const v = sMin + (i / 4) * (sMax - sMin);
    ctx.fillText(secKey === 'H' ? v.toFixed(1) : (v * 100).toFixed(2), padL + pw + 5, secToPx(v));
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 5; i++) {
    ctx.fillText((i / 5).toFixed(1), xToPx(i / 5), padT + ph + 6);
  }

  ctx.font = '600 9.5px "Saira", sans-serif';
  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('— Cf ×10³ (L)', padL, padT - 6);
  ctx.textAlign = 'right';
  ctx.fillText(secKey === 'H' ? '--- H (R)' : '--- δ*/c % (R)', padL + pw, padT - 6);
  ctx.textAlign = 'center';
  ctx.fillText('x / c', padL + pw / 2, h - 4);

  // Synchronized probe line & readout
  const pxProbe = xToPx(state.probeX);
  ctx.save();
  ctx.strokeStyle = pal.probe;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pxProbe, padT);
  ctx.lineTo(pxProbe, padT + ph);
  ctx.stroke();
  ctx.restore();

  const cfU = sampleAtX(up.x, up.Cf, state.probeX);
  const sU = sampleAtX(up.x, secUp, state.probeX);
  if (cfU !== null || sU !== null) {
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.text;
    ctx.textAlign = state.probeX > 0.62 ? 'right' : 'left';
    ctx.textBaseline = 'top';
    const tx = state.probeX > 0.62 ? pxProbe - 6 : pxProbe + 6;
    const sLabel =
      secKey === 'H' ? `H=${sU?.toFixed(2) ?? '—'}` : `δ*=${sU !== null ? (sU * 100).toFixed(2) + '%c' : '—'}`;
    ctx.fillText(`U: Cf=${cfU !== null ? (cfU * 1000).toFixed(2) + '‰' : '—'} ${sLabel}`, tx, padT + 5);
  }
}

function drawPolarTab(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  state: ChartDrawState,
  pal: ReturnType<typeof getAirfoilPalette>
): void {
  const conv = state.polarPoints.filter(
    (p) => p.converged && Number.isFinite(p.CL) && Number.isFinite(p.CD) && p.CD > 0
  );

  if (conv.length === 0) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '500 11.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Click "Run Polar" below to compute CL(α) & CL–CD in a Web Worker.', w / 2, h / 2);
    return;
  }

  const padT = 26;
  const padB = 34;
  const gap = 36;
  const padL = 48;
  const padR = 16;
  const pw = Math.max(10, (w - padL - padR - gap) * 0.5);
  const ph = Math.max(10, h - padT - padB);

  let minA = Infinity;
  let maxA = -Infinity;
  let minCL = Infinity;
  let maxCL = -Infinity;
  let maxCD = 0.02;
  for (const p of conv) {
    if (p.alpha_deg < minA) minA = p.alpha_deg;
    if (p.alpha_deg > maxA) maxA = p.alpha_deg;
    if (p.CL < minCL) minCL = p.CL;
    if (p.CL > maxCL) maxCL = p.CL;
    if (p.CD > maxCD) maxCD = p.CD;
  }
  if (maxA <= minA) { minA -= 1; maxA += 1; }
  const clPad = Math.max(0.1, (maxCL - minCL) * 0.12);
  minCL -= clPad;
  maxCL += clPad;
  maxCD = Math.max(0.015, maxCD * 1.15);

  const yCL = (cl: number) => padT + ph - ((cl - minCL) / (maxCL - minCL)) * ph;

  // --- LEFT SUBPLOT: CL(alpha) ---
  drawGridBox(ctx, padL, padT, pw, ph, pal, 4, 4);
  const xA = (a: number) => padL + ((a - minA) / (maxA - minA)) * pw;
  const sortedA = [...conv].sort((a, b) => a.alpha_deg - b.alpha_deg);

  ctx.strokeStyle = pal.upperRef;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  sortedA.forEach((p, i) => {
    const px = xA(p.alpha_deg);
    const py = yCL(p.CL);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.fillStyle = pal.upperRef;
  for (const p of sortedA) {
    ctx.beginPath();
    ctx.arc(xA(p.alpha_deg), yCL(p.CL), 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Operating point highlight on CL(alpha)
  if (state.currentCL !== null && Number.isFinite(state.currentCL)) {
    const ox = xA(Math.max(minA, Math.min(maxA, state.currentAlpha)));
    const oy = Math.max(padT, Math.min(padT + ph, yCL(state.currentCL)));
    ctx.fillStyle = pal.bg;
    ctx.strokeStyle = pal.text;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ox, oy, 5.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Left labels
  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const v = minCL + (i / 4) * (maxCL - minCL);
    ctx.fillText(v.toFixed(2), padL - 5, yCL(v));
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 4; i++) {
    const v = minA + (i / 4) * (maxA - minA);
    ctx.fillText(`${v.toFixed(0)}°`, xA(v), padT + ph + 6);
  }
  ctx.font = '600 9.5px "Saira", sans-serif';
  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('CL(α) · CLICK TO JUMP', padL, padT - 6);
  ctx.textAlign = 'center';
  ctx.fillText('α [deg]', padL + pw / 2, h - 4);

  // --- RIGHT SUBPLOT: CL vs CD (drag polar) ---
  const x0R = padL + pw + gap;
  drawGridBox(ctx, x0R, padT, pw, ph, pal, 4, 4);
  const xCD = (cd: number) => x0R + (cd / maxCD) * pw;

  ctx.strokeStyle = pal.lowerRef;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  sortedA.forEach((p, i) => {
    const px = Math.max(x0R, Math.min(x0R + pw, xCD(p.CD)));
    const py = yCL(p.CL);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.stroke();

  ctx.fillStyle = pal.lowerRef;
  for (const p of sortedA) {
    ctx.beginPath();
    ctx.arc(Math.max(x0R, Math.min(x0R + pw, xCD(p.CD))), yCL(p.CL), 2.5, 0, Math.PI * 2);
    ctx.fill();
  }

  // Highlight operating point on CL–CD
  if (
    state.currentCL !== null &&
    state.currentCD !== null &&
    Number.isFinite(state.currentCL) &&
    Number.isFinite(state.currentCD)
  ) {
    const ox = Math.max(x0R, Math.min(x0R + pw, xCD(state.currentCD)));
    const oy = Math.max(padT, Math.min(padT + ph, yCL(state.currentCL)));
    ctx.fillStyle = pal.bg;
    ctx.strokeStyle = pal.upperRef;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ox, oy, 5.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 4; i++) {
    const v = (i / 4) * maxCD;
    ctx.fillText((v * 10000).toFixed(0), xCD(v), padT + ph + 6);
  }
  ctx.font = '600 9.5px "Saira", sans-serif';
  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText('DRAG POLAR (CL vs CD)', x0R, padT - 6);
  ctx.textAlign = 'center';
  ctx.fillText('CD [counts = ×10⁻⁴]', x0R + pw / 2, h - 4);
}

function sampleTypedAtX(xs: Float64Array, ys: Float64Array, xq: number): number | null {
  for (let i = 1; i < xs.length; i++) {
    if ((xq >= xs[i - 1] && xq <= xs[i]) || (xq <= xs[i - 1] && xq >= xs[i])) {
      const dx = xs[i] - xs[i - 1];
      const t = Math.abs(dx) > 1e-12 ? (xq - xs[i - 1]) / dx : 0;
      return ys[i - 1] + t * (ys[i] - ys[i - 1]);
    }
  }
  return null;
}

function percentile99(arr: Float64Array, startIdx = 1): number {
  const vals: number[] = [];
  for (let i = startIdx; i < arr.length; i++) {
    const v = arr[i];
    if (Number.isFinite(v)) vals.push(v);
  }
  if (vals.length === 0) return 1;
  vals.sort((a, b) => a - b);
  return vals[Math.min(vals.length - 1, Math.floor(0.985 * vals.length))];
}

function drawThermalTab(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  aero: AirfoilSolveResult | null,
  state: ChartDrawState,
  pal: ReturnType<typeof getAirfoilPalette>
): void {
  const th = state.thermal;
  if (!th || th.surfaces.upper.n_s < 3) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '500 11.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('Enable Thermal BL below to compute h(x), q_w / T_w, δ_T, and θ(n).', w / 2, h / 2);
    return;
  }

  const up = th.surfaces.upper;
  const lo = th.surfaces.lower;
  const xtrTop = aero?.scalars.x_tr_top ?? null;
  const xtrBot = aero?.scalars.x_tr_bot ?? null;

  const plotTyped = (
    xs: Float64Array,
    ys: Float64Array,
    xMap: (v: number) => number,
    yMap: (v: number) => number,
    yTop: number,
    yBot: number,
    color: string,
    lw: number,
    dash: number[] = []
  ) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(ys[i])) continue;
      const px = xMap(xs[i]);
      const py = Math.max(yTop, Math.min(yBot, yMap(ys[i])));
      if (!started) {
        ctx.moveTo(px, py);
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    ctx.stroke();
    ctx.restore();
  };

  const drawXtrLines = (xMap: (v: number) => number, yTop: number, ph: number) => {
    if (xtrTop !== null && xtrTop < 0.995) {
      ctx.save();
      ctx.strokeStyle = pal.upperRef;
      ctx.globalAlpha = 0.5;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(xMap(xtrTop), yTop);
      ctx.lineTo(xMap(xtrTop), yTop + ph);
      ctx.stroke();
      ctx.restore();
    }
    if (xtrBot !== null && xtrBot < 0.995) {
      ctx.save();
      ctx.strokeStyle = pal.lowerRef;
      ctx.globalAlpha = 0.4;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(xMap(xtrBot), yTop);
      ctx.lineTo(xMap(xtrBot), yTop + ph);
      ctx.stroke();
      ctx.restore();
    }
  };

  if (state.thermalView === 'thickness') {
    const padL = w < 440 ? 46 : 54;
    const padR = 22;
    const padT = 26;
    const padB = 34;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);
    const xToPx = (x: number) => padL + x * pw;

    let maxMm = 2;
    for (const arr of [up.delta_T, up.delta99, lo.delta_T, lo.delta99]) {
      for (let i = 0; i < arr.length; i++) {
        const mm = arr[i] * 1000;
        if (Number.isFinite(mm) && mm > maxMm) maxMm = mm;
      }
    }
    maxMm *= 1.12;
    const yToPx = (mm: number) => padT + ph - (mm / maxMm) * ph;
    const toMm = (arr: Float64Array) => {
      const out = new Float64Array(arr.length);
      for (let i = 0; i < arr.length; i++) out[i] = arr[i] * 1000;
      return out;
    };

    drawGridBox(ctx, padL, padT, pw, ph, pal, 5, 4);
    drawXtrLines(xToPx, padT, ph);
    const u99 = toMm(up.delta99);
    const uT = toMm(up.delta_T);
    const l99 = toMm(lo.delta99);
    const lT = toMm(lo.delta_T);

    plotTyped(up.x_over_c, u99, xToPx, yToPx, padT, padT + ph, pal.delta99Stroke, 1.5, [2, 3]);
    plotTyped(up.x_over_c, uT, xToPx, yToPx, padT, padT + ph, pal.upperRef, 2.2);
    plotTyped(lo.x_over_c, l99, xToPx, yToPx, padT, padT + ph, pal.delta99Stroke, 1.2, [2, 3]);
    plotTyped(lo.x_over_c, lT, xToPx, yToPx, padT, padT + ph, pal.lowerRef, 1.8, [5, 3]);

    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; i++) {
      const v = (i / 4) * maxMm;
      ctx.fillText(v.toFixed(1), padL - 5, yToPx(v));
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 5; i++) ctx.fillText((i / 5).toFixed(1), xToPx(i / 5), padT + ph + 6);

    ctx.font = '600 9.5px "Saira", sans-serif';
    ctx.fillStyle = pal.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(`δ_T,99 vs δ_99 [mm] (c = ${th.chord_m.toFixed(2)} m)`, padL, padT - 6);
    ctx.textAlign = 'right';
    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.upperRef;
    ctx.fillText('— U δ_T', padL + pw - 92, padT - 6);
    ctx.fillStyle = pal.lowerRef;
    ctx.fillText('-- L δ_T', padL + pw - 44, padT - 6);
    ctx.fillStyle = pal.textMuted;
    ctx.fillText('··· δ_99', padL + pw, padT - 6);
    ctx.textAlign = 'center';
    ctx.fillText('x / c', padL + pw / 2, h - 4);

    // Probe
    const pxP = xToPx(state.probeX);
    ctx.save();
    ctx.strokeStyle = pal.probe;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pxP, padT);
    ctx.lineTo(pxP, padT + ph);
    ctx.stroke();
    ctx.restore();
    const dtU = sampleTypedAtX(up.x_over_c, uT, state.probeX);
    const d99U = sampleTypedAtX(up.x_over_c, u99, state.probeX);
    if (dtU !== null || d99U !== null) {
      ctx.fillStyle = pal.text;
      ctx.textAlign = state.probeX > 0.62 ? 'right' : 'left';
      ctx.textBaseline = 'top';
      ctx.fillText(
        `U: δ_T=${dtU?.toFixed(2) ?? '—'} mm · δ_99=${d99U?.toFixed(2) ?? '—'} mm`,
        state.probeX > 0.62 ? pxP - 6 : pxP + 6,
        padT + 5
      );
    }
    return;
  }

  if (state.thermalView === 'profiles') {
    const padL = w < 440 ? 46 : 54;
    const padR = 22;
    const padT = 26;
    const padB = 34;
    const pw = Math.max(10, w - padL - padR);
    const ph = Math.max(10, h - padT - padB);
    const targets = [
      { xc: 0.05, color: pal.alertOk },
      { xc: 0.35, color: pal.lowerRef },
      { xc: 0.80, color: pal.upperRef },
    ];
    const indices = targets.map((t) => {
      let best = 0;
      let bd = Infinity;
      for (let i = 0; i < up.n_s; i++) {
        const d = Math.abs(up.x_over_c[i] - t.xc);
        if (d < bd) { bd = d; best = i; }
      }
      return { ...t, idx: best };
    });

    let maxNmm = 1.0;
    for (const s of indices) {
      maxNmm = Math.max(maxNmm, 1.35 * Math.max(up.delta_T[s.idx], up.delta99[s.idx]) * 1000);
    }
    const xMap = (theta: number) => padL + Math.max(0, Math.min(1, theta)) * pw;
    const yMap = (nmm: number) => padT + ph - (nmm / maxNmm) * ph;

    drawGridBox(ctx, padL, padT, pw, ph, pal, 5, 4);

    for (const s of indices) {
      const off = s.idx * up.n_eta;
      const dTw = up.T_wall[s.idx] - up.T_edge[s.idx];
      if (Math.abs(dTw) < 1e-12) continue;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let j = 0; j < up.n_eta; j++) {
        const nmm = up.n[off + j] * 1000;
        if (nmm > maxNmm * 1.05) break;
        const theta = (up.T[off + j] - up.T_edge[s.idx]) / dTw;
        const px = xMap(theta);
        const py = Math.max(padT, Math.min(padT + ph, yMap(nmm)));
        if (j === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    ctx.font = '500 9px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.textMuted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= 4; i++) {
      const v = (i / 4) * maxNmm;
      ctx.fillText(v.toFixed(1), padL - 5, yMap(v));
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= 5; i++) ctx.fillText((i / 5).toFixed(1), xMap(i / 5), padT + ph + 6);

    ctx.font = '600 9.5px "Saira", sans-serif';
    ctx.fillStyle = pal.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText('UPPER-SURFACE θ(n) PROFILES · n [mm]', padL, padT - 6);
    ctx.textAlign = 'center';
    ctx.fillText('θ = (T − T_edge) / (T_w − T_edge)', padL + pw / 2, h - 4);

    // Compact legend top-right inside box
    ctx.font = '500 9.5px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    indices.forEach((s, k) => {
      ctx.fillStyle = s.color;
      ctx.fillText(`— x/c = ${up.x_over_c[s.idx].toFixed(2)}`, padL + pw - 8, padT + 6 + k * 14);
    });
    return;
  }

  // Default stacked two-panel distribution view:
  //   TOP: h(x) [W/(m²·K)] or Nu_c(x)
  //   BOTTOM: q_w(x) [W/m²] (const_temp) OR T_w(x) - T_inf [K] (const_flux)
  const padL = w < 440 ? 48 : 56;
  const padR = 18;
  const padT = 22;
  const padB = 28;
  const gap = 24;
  const pw = Math.max(10, w - padL - padR);
  const ph = Math.max(40, (h - padT - padB - gap) * 0.5);
  const y0Top = padT;
  const y0Bot = padT + ph + gap;
  const xToPx = (x: number) => padL + x * pw;

  // --- TOP PANEL: h(x) or Nu_c(x) ---
  const useNu = state.thermalView === 'nu';
  const topU = useNu ? up.Nu_c : up.h;
  const topL = useNu ? lo.Nu_c : lo.h;
  const topP99 = Math.max(percentile99(topU, 1), percentile99(topL, 1));
  const topMax = Math.max(1, topP99 * 1.32);
  const yTop = (v: number) => y0Top + ph - (v / topMax) * ph;

  drawGridBox(ctx, padL, y0Top, pw, ph, pal, 5, 3);
  drawXtrLines(xToPx, y0Top, ph);
  plotTyped(lo.x_over_c, topL, xToPx, yTop, y0Top, y0Top + ph, pal.lowerRef, 1.7, [5, 3]);
  plotTyped(up.x_over_c, topU, xToPx, yTop, y0Top, y0Top + ph, pal.upperRef, 2.0);

  ctx.font = '500 8.5px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 3; i++) {
    const v = (i / 3) * topMax;
    ctx.fillText(useNu ? v.toFixed(0) : v.toFixed(0), padL - 5, yTop(v));
  }
  ctx.font = '600 9px "Saira", sans-serif';
  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText(useNu ? 'Nu_c(x) = h·c / k' : 'h(x) [W/(m²·K)]', padL, y0Top - 4);
  ctx.textAlign = 'right';
  ctx.font = '500 8.5px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.upperRef;
  ctx.fillText('— Upper', padL + pw - 52, y0Top - 4);
  ctx.fillStyle = pal.lowerRef;
  ctx.fillText('-- Lower', padL + pw, y0Top - 4);

  // --- BOTTOM PANEL: q_w(x) (const_temp) or T_w - T_inf (const_flux) ---
  const isCT = th.thermal_bc === 'const_temp';
  const botU = isCT ? up.q_wall : Float64Array.from(up.T_wall, (v) => v - th.fluid.T_inf);
  const botL = isCT ? lo.q_wall : Float64Array.from(lo.T_wall, (v) => v - th.fluid.T_inf);

  let botMin = 0;
  let botMax = 1;
  if (isCT) {
    let minV = 0;
    let maxV = 0;
    for (const arr of [botU, botL]) {
      for (let i = 1; i < arr.length; i++) {
        if (Number.isFinite(arr[i])) {
          if (arr[i] < minV) minV = arr[i];
          if (arr[i] > maxV) maxV = arr[i];
        }
      }
    }
    const pU = percentile99(botU, 1);
    const pL = percentile99(botL, 1);
    botMin = minV < -1e-6 ? minV * 1.15 : 0;
    botMax = Math.max(botMin + 10, Math.min(maxV * 1.15, Math.max(pU, pL) * 1.32));
  } else {
    let minV = 0;
    let maxV = 0;
    for (const arr of [botU, botL]) {
      for (let i = 0; i < arr.length; i++) {
        if (Number.isFinite(arr[i])) {
          if (arr[i] < minV) minV = arr[i];
          if (arr[i] > maxV) maxV = arr[i];
        }
      }
    }
    const pad = Math.max(2, (maxV - minV) * 0.12);
    botMin = minV < 0 ? minV - pad : 0;
    botMax = maxV > 0 ? maxV + pad : 0;
    if (botMax <= botMin) botMax = botMin + 10;
  }
  const yBot = (v: number) => y0Bot + ph - ((v - botMin) / (botMax - botMin)) * ph;

  drawGridBox(ctx, padL, y0Bot, pw, ph, pal, 5, 3);
  drawXtrLines(xToPx, y0Bot, ph);
  plotTyped(lo.x_over_c, botL, xToPx, yBot, y0Bot, y0Bot + ph, pal.lowerRef, 1.7, [5, 3]);
  plotTyped(up.x_over_c, botU, xToPx, yBot, y0Bot, y0Bot + ph, pal.upperRef, 2.0);

  ctx.font = '500 8.5px "JetBrains Mono", monospace';
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 3; i++) {
    const v = botMin + (i / 3) * (botMax - botMin);
    ctx.fillText(isCT ? v.toFixed(0) : v.toFixed(1), padL - 5, yBot(v));
  }
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= 5; i++) ctx.fillText((i / 5).toFixed(1), xToPx(i / 5), y0Bot + ph + 5);

  ctx.font = '600 9px "Saira", sans-serif';
  ctx.fillStyle = pal.text;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillText(
    isCT ? 'q_w(x) [W/m²] (const T_w)' : 'T_w(x) − T_∞ [K] (const q_w)',
    padL,
    y0Bot - 4
  );
  ctx.textAlign = 'center';
  ctx.fillText('x / c', padL + pw / 2, h - 3);

  // Synchronized probe line across both subplots
  const pxP = xToPx(state.probeX);
  ctx.save();
  ctx.strokeStyle = pal.probe;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pxP, y0Top);
  ctx.lineTo(pxP, y0Top + ph);
  ctx.moveTo(pxP, y0Bot);
  ctx.lineTo(pxP, y0Bot + ph);
  ctx.stroke();
  ctx.restore();

  const tvU = sampleTypedAtX(up.x_over_c, topU, state.probeX);
  const bvU = sampleTypedAtX(up.x_over_c, botU, state.probeX);
  if (tvU !== null) {
    ctx.font = '500 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.text;
    ctx.textAlign = state.probeX > 0.62 ? 'right' : 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      useNu ? `U: Nu_c=${tvU.toFixed(0)}` : `U: h=${tvU.toFixed(1)}`,
      state.probeX > 0.62 ? pxP - 5 : pxP + 5,
      y0Top + 4
    );
  }
  if (bvU !== null) {
    ctx.font = '500 8.5px "JetBrains Mono", monospace';
    ctx.fillStyle = pal.text;
    ctx.textAlign = state.probeX > 0.62 ? 'right' : 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(
      isCT ? `U: q_w=${bvU.toFixed(0)} W/m²` : `U: ΔT_w=${bvU.toFixed(1)} K`,
      state.probeX > 0.62 ? pxP - 5 : pxP + 5,
      y0Bot + 4
    );
  }
}
