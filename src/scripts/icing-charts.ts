/**
 * Viewport 02 Synchronized Tabbed Engineering Charts for 2D Airfoil Icing:
 *   Tab 1 ('impingement'): beta(s) & ice thickness e(s) [mm] vs s/c
 *                          (with optional Layer 1 vs Final comparison)
 *   Tab 2 ('thermal'):     n(s), h_c(s) [W/(m²·K)] (+ smooth ref), q_ips(s) [kW/m²]
 */

import type { IcingWorkerPayload } from '@/lib/icing';
import { getIcingPalette, resizeCanvasHiDPI } from './icing-viewport.ts';

export type IcingChartTab = 'impingement' | 'thermal';

export interface IcingChartOptions {
  tab: IcingChartTab;
  compareFirstStep: boolean;
  probeSOverC: number | null;
  chordM: number;
}

export interface ChartTransform {
  xMin: number;
  xMax: number;
  padL: number;
  padR: number;
  plotW: number;
  toX: (sOverC: number) => number;
  fromPxX: (px: number) => number;
}

function niceMax(v: number, fallback = 1): number {
  if (!Number.isFinite(v) || v <= 0) return fallback;
  const pow = Math.pow(10, Math.floor(Math.log10(v)));
  const scaled = v / pow;
  if (scaled <= 1.2) return 1.2 * pow;
  if (scaled <= 1.5) return 1.5 * pow;
  if (scaled <= 2) return 2 * pow;
  if (scaled <= 2.5) return 2.5 * pow;
  if (scaled <= 3) return 3 * pow;
  if (scaled <= 4) return 4 * pow;
  if (scaled <= 5) return 5 * pow;
  if (scaled <= 6) return 6 * pow;
  if (scaled <= 8) return 8 * pow;
  return 10 * pow;
}

function getDomainRange(payload: IcingWorkerPayload, chord: number): [number, number] {
  const sLo = payload.summary.s_lower / chord;
  const sHi = payload.summary.s_upper / chord;
  const span = Math.max(Math.abs(sLo), Math.abs(sHi), 0.08);
  const bound = Math.min(0.45, Math.max(0.14, span * 1.9));
  return [-bound, bound];
}

function drawPolyline(
  ctx: CanvasRenderingContext2D,
  sArr: Float64Array,
  yArr: Float64Array,
  chord: number,
  xMin: number,
  xMax: number,
  toX: (x: number) => number,
  toY: (y: number) => number,
  color: string,
  lineWidth = 1.8,
  dash: number[] = []
) {
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  for (let i = 0; i < sArr.length; i++) {
    const sc = sArr[i] / chord;
    if (sc < xMin || sc > xMax) continue;
    const px = toX(sc);
    const py = toY(yArr[i]);
    if (!started) {
      ctx.moveTo(px, py);
      started = true;
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.stroke();
  ctx.setLineDash([]);
}

export function drawIcingChart(
  canvas: HTMLCanvasElement,
  payload: IcingWorkerPayload | null,
  opts: IcingChartOptions
): ChartTransform | null {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return null;
  const { width, height, ctx } = sized;
  const pal = getIcingPalette();

  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  const padL = 48;
  const padR = 50;
  const padT = 28;
  const padB = 34;
  const plotW = Math.max(10, width - padL - padR);
  const plotH = Math.max(10, height - padT - padB);

  const chord = opts.chordM;
  const [xMin, xMax] = payload ? getDomainRange(payload, chord) : [-0.2, 0.2];
  const toX = (sc: number) => padL + ((sc - xMin) / (xMax - xMin)) * plotW;
  const fromPxX = (px: number) => xMin + ((px - padL) / plotW) * (xMax - xMin);

  const xf: ChartTransform = { xMin, xMax, padL, padR, plotW, toX, fromPxX };

  if (!payload) {
    ctx.fillStyle = pal.textMuted;
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('Esperando resultados del solver...', width * 0.5, height * 0.5);
    return xf;
  }

  // Horizontal grid
  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const py = padT + (plotH * i) / 4;
    ctx.moveTo(padL, py);
    ctx.lineTo(padL + plotW, py);
  }
  // Vertical grid (s/c)
  const nVTicks = 4;
  for (let i = 0; i <= nVTicks; i++) {
    const sc = xMin + ((xMax - xMin) * i) / nVTicks;
    const px = toX(sc);
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
  }
  ctx.stroke();

  // Plot frame axes
  ctx.strokeStyle = pal.axis;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, padT);
  ctx.lineTo(padL, padT + plotH);
  ctx.lineTo(padL + plotW, padT + plotH);
  ctx.lineTo(padL + plotW, padT);
  ctx.stroke();

  // Vertical markers: stagnation (s/c = 0) & impingement limits
  const sLo = payload.summary.s_lower / chord;
  const sHi = payload.summary.s_upper / chord;
  const drawVMark = (sc: number, color: string, label: string, dash: number[]) => {
    if (sc < xMin || sc > xMax) return;
    const px = toX(sc);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = color;
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(label, px, padT - 4);
  };
  drawVMark(0, pal.stag, 'stag', [2, 3]);
  if (sLo < -1e-5) drawVMark(sLo, pal.impLower, 's_lo', [3, 3]);
  if (sHi > 1e-5) drawVMark(sHi, pal.impUpper, 's_up', [3, 3]);

  // X-axis ticks
  ctx.fillStyle = pal.textMuted;
  ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  for (let i = 0; i <= nVTicks; i++) {
    const sc = xMin + ((xMax - xMin) * i) / nVTicks;
    ctx.fillText(sc.toFixed(2), toX(sc), padT + plotH + 13);
  }
  ctx.fillText('s / c  (− Intradós  |  + Extradós)', padL + plotW * 0.5, height - 6);

  const d = payload.distributions;

  if (opts.tab === 'impingement') {
    let maxBeta = Math.max(payload.summary.beta_max, payload.beta0_lb, 0.2);
    let maxThick = Math.max(payload.summary.max_thickness_mm, 0.5);
    const first = payload.first_step_distributions;
    if (opts.compareFirstStep && first) {
      for (let i = 0; i < first.beta.length; i++) {
        if (first.beta[i] > maxBeta) maxBeta = first.beta[i];
        if (first.thickness_mm[i] > maxThick) maxThick = first.thickness_mm[i];
      }
    }
    const y1Max = niceMax(maxBeta * 1.15, 1.0);
    const y2Max = niceMax(maxThick * 1.18, 1.0);
    const toY1 = (v: number) => padT + plotH - (v / y1Max) * plotH;
    const toY2 = (v: number) => padT + plotH - (v / y2Max) * plotH;

    // Optional Layer 1 comparison (dashed)
    if (opts.compareFirstStep && first) {
      drawPolyline(ctx, first.s, first.beta, chord, xMin, xMax, toX, toY1, 'rgba(232,141,85,0.45)', 1.3, [4, 3]);
      drawPolyline(ctx, first.s, first.thickness_mm, chord, xMin, xMax, toX, toY2, 'rgba(86,204,242,0.45)', 1.3, [4, 3]);
    }

    // Final beta(s) & thickness_mm(s)
    drawPolyline(ctx, d.s, d.beta, chord, xMin, xMax, toX, toY1, pal.impUpper, 2.0);
    drawPolyline(ctx, d.s, d.thickness_mm, chord, xMin, xMax, toX, toY2, pal.impLower, 2.0);

    // Langmuir–Blodgett beta_0 reference point at s = 0
    const [bx0, by0] = [toX(0), toY1(payload.beta0_lb)];
    ctx.fillStyle = pal.bg;
    ctx.strokeStyle = pal.impUpper;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(bx0, by0, 3.6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Left Y-axis labels (beta)
    ctx.fillStyle = pal.impUpper;
    ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    for (let i = 0; i <= 4; i++) {
      const v = (y1Max * (4 - i)) / 4;
      ctx.fillText(v.toFixed(2), padL - 6, padT + (plotH * i) / 4 + 3);
    }
    ctx.save();
    ctx.translate(12, padT + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('β(s) [−]', 0, 0);
    ctx.restore();

    // Right Y-axis labels (thickness mm)
    ctx.fillStyle = pal.impLower;
    ctx.textAlign = 'left';
    for (let i = 0; i <= 4; i++) {
      const v = (y2Max * (4 - i)) / 4;
      ctx.fillText(v.toFixed(1), padL + plotW + 6, padT + (plotH * i) / 4 + 3);
    }
    ctx.save();
    ctx.translate(width - 10, padT + plotH * 0.5);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('e(s) [mm/paso]', 0, 0);
    ctx.restore();

    // Compact legend
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = pal.impUpper;
    ctx.fillText('— β(s)  ○ β₀ L–B', padL + 6, padT + 12);
    ctx.fillStyle = pal.impLower;
    ctx.fillText('— e(s) [mm]', padL + 6, padT + 24);
  } else {
    // Tab 2: Thermal / Messinger (n(s) left [0..1], h_c(s) & q_ips(s) normalized on right)
    let maxHc = 100;
    let maxQ = 5;
    for (let i = 0; i < d.s.length; i++) {
      const sc = d.s[i] / chord;
      if (sc < xMin || sc > xMax) continue;
      if (d.hc[i] > maxHc) maxHc = d.hc[i];
      if (d.q_ips_kw_m2[i] > maxQ) maxQ = d.q_ips_kw_m2[i];
    }
    const hcMax = niceMax(maxHc * 1.12, 200);
    const qMax = niceMax(maxQ * 1.15, 10);

    const toYn = (v: number) => padT + plotH - Math.min(Math.max(v, 0), 1) * plotH;
    const toYhc = (v: number) => padT + plotH - (v / hcMax) * plotH;
    const toYq = (v: number) => padT + plotH - (v / qMax) * plotH;

    // Smooth h_c reference (dashed)
    drawPolyline(ctx, d.s, payload.h_c_smooth, chord, xMin, xMax, toX, toYhc, pal.axis, 1.1, [3, 3]);
    // Rough h_c(s)
    drawPolyline(ctx, d.s, d.hc, chord, xMin, xMax, toX, toYhc, pal.textMuted, 1.7);
    // q_ips(s) [kW/m²]
    drawPolyline(ctx, d.s, d.q_ips_kw_m2, chord, xMin, xMax, toX, toYq, pal.impUpper, 1.9);
    // Freezing fraction n(s)
    drawPolyline(ctx, d.s, d.n_freeze, chord, xMin, xMax, toX, toYn, pal.impLower, 2.2);

    // Left Y-axis labels: n(s) in [0, 1]
    ctx.fillStyle = pal.impLower;
    ctx.font = '9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    for (let i = 0; i <= 4; i++) {
      const v = (4 - i) / 4;
      ctx.fillText(v.toFixed(2), padL - 6, padT + (plotH * i) / 4 + 3);
    }
    ctx.save();
    ctx.translate(12, padT + plotH * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('n(s) [0–1]', 0, 0);
    ctx.restore();

    // Right Y-axis labels: q_ips [kW/m²] (and h_c peak note)
    ctx.fillStyle = pal.impUpper;
    ctx.textAlign = 'left';
    for (let i = 0; i <= 4; i++) {
      const v = (qMax * (4 - i)) / 4;
      ctx.fillText(v.toFixed(0), padL + plotW + 6, padT + (plotH * i) / 4 + 3);
    }
    ctx.save();
    ctx.translate(width - 10, padT + plotH * 0.5);
    ctx.rotate(Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('q_ips [kW/m²]', 0, 0);
    ctx.restore();

    // Compact legend
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = pal.impLower;
    ctx.fillText('— n(s) congelación', padL + 6, padT + 12);
    ctx.fillStyle = pal.impUpper;
    ctx.fillText(`— q_ips [kW/m²]`, padL + 6, padT + 24);
    ctx.fillStyle = pal.textMuted;
    ctx.fillText(`— h_c (máx ${hcMax.toFixed(0)} W/m²K)`, padL + 6, padT + 36);
  }

  // Synchronized vertical hover probe line
  if (opts.probeSOverC !== null && opts.probeSOverC >= xMin && opts.probeSOverC <= xMax) {
    const px = toX(opts.probeSOverC);
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  return xf;
}
