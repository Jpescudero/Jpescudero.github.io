/**
 * Viewport 02 Synchronized Engineering & Validation Charts for the 2D MAC Flow Lab:
 *   Tab 1 ('cf'):         Skin Friction Coefficient Cf(x) with shaded reversed-flow
 *                         recirculation zones (Cf < 0), reattachment pins, Poiseuille
 *                         asymptotes, and optional Laminar vs. Turbulent overlay.
 *   Tab 2 ('validation'): Direct comparison against published benchmarks:
 *                          - Cavity: u(y) at x=0.5 (or v(x) at y=0.5) vs. Ghia et al. (1982)
 *                          - BFS:    x₁/h vs. Re against Erturk (2008), Gartling (1990), & turbulent band
 *                          - FFS:    Outlet u(y) vs. exact analytical contracted Poiseuille parabola
 *   Tab 3 ('profile'):    Interactive velocity profile u(y) at the mouse probe x-station
 *                         with vector arrows & reversed-flow shading.
 *   Tab 4 ('cp'):         Wall Pressure Coefficient Cp(x) (diffuser recovery in BFS,
 *                         contraction drop in FFS, corner impingement in Cavity).
 */

import {
  ERTURK_2008_BFS_POINTS,
  GARTLING_1990_RE800,
  GHIA_U,
  GHIA_V,
  GHIA_V_TYPO_INDICES,
  GHIA_X,
  GHIA_Y,
} from '@/lib/fdm/benchmarks.ts';
import type {
  FdmDiagnosticsPayload,
  FdmStepSweepPoint,
  WallCurve,
} from '@/lib/fdm/types.ts';
import { getFdmPalette, resizeCanvasHiDPI } from './fdm-viewport.ts';

export type FdmChartTab = 'cf' | 'validation' | 'profile' | 'cp' | 'sweep';

export interface FdmChartOptions {
  tab: FdmChartTab;
  showUpperWall: boolean;
  cavityValAxis: 'u' | 'v';
  zoomFocus: boolean;
  probeX: number | null;
  laminarComparison: FdmDiagnosticsPayload | null;
  sweepPoints?: FdmStepSweepPoint[];
  activeSweepKey?: string | null;
  sweepContextLabel?: string;
}

export interface FdmChartTransform {
  isSpatialX: boolean;
  isStepSweepX?: boolean;
  xMin: number;
  xMax: number;
  plotX: number;
  plotW: number;
  fromPxX: (px: number) => number;
}

function niceSymmetricOrRange(vMin: number, vMax: number): [number, number] {
  if (!Number.isFinite(vMin) || !Number.isFinite(vMax) || Math.abs(vMax - vMin) < 1e-8) {
    return [-0.1, 0.1];
  }
  const pad = 0.12 * (vMax - vMin);
  return [vMin - pad, vMax + pad];
}

function getSpatialXRange(payload: FdmDiagnosticsPayload, zoomFocus: boolean): [number, number] {
  if (!zoomFocus || payload.kind === 'cavity') return [0, payload.lx];
  if (payload.kind === 'bfs') {
    const x1H = payload.bfsMetrics?.x1OverH ?? 4.0;
    const x3H = payload.bfsMetrics?.x3OverH ?? 0.0;
    return [0, Math.min(payload.lx, Math.max(12.0, Math.max(x1H, x3H) * 1.35))];
  }
  const xStep = payload.ffsMetrics?.xStep ?? 6.0;
  return [Math.max(0, xStep - 3.8), Math.min(payload.lx, xStep + 8.8)];
}

function drawGridAndAxes(
  ctx: CanvasRenderingContext2D,
  pal: ReturnType<typeof getFdmPalette>,
  plotX: number,
  plotY: number,
  plotW: number,
  plotH: number,
  xMin: number,
  xMax: number,
  yMin: number,
  yMax: number,
  xLabel: string,
  yLabel: string,
  xOffset = 0.0
): { toX: (x: number) => number; toY: (y: number) => number } {
  const toX = (x: number) => plotX + ((x - xMin) / Math.max(xMax - xMin, 1e-9)) * plotW;
  const toY = (y: number) => plotY + (1.0 - (y - yMin) / Math.max(yMax - yMin, 1e-9)) * plotH;

  ctx.strokeStyle = pal.grid;
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const py = plotY + (k / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(plotX, py);
    ctx.lineTo(plotX + plotW, py);
    ctx.stroke();
  }
  for (let k = 0; k <= 5; k++) {
    const px = plotX + (k / 5) * plotW;
    ctx.beginPath();
    ctx.moveTo(px, plotY);
    ctx.lineTo(px, plotY + plotH);
    ctx.stroke();
  }

  // Zero reference lines
  ctx.strokeStyle = pal.axis;
  ctx.lineWidth = 1;
  if (yMin < 0 && yMax > 0) {
    const y0 = toY(0);
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(plotX, y0);
    ctx.lineTo(plotX + plotW, y0);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (xMin - xOffset < 0 && xMax - xOffset > 0) {
    const x0 = toX(xOffset);
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, plotY);
    ctx.lineTo(x0, plotY + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.strokeStyle = pal.axis;
  ctx.strokeRect(plotX, plotY, plotW, plotH);

  // Tick labels
  ctx.fillStyle = pal.textMuted;
  ctx.font = '500 9.5px "JetBrains Mono", monospace';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const yv = yMax - (k / 4) * (yMax - yMin);
    const fmt = Math.abs(yMax - yMin) < 0.06 ? yv.toFixed(4) : Math.abs(yMax - yMin) < 0.8 ? yv.toFixed(3) : yv.toFixed(2);
    ctx.fillText(fmt, plotX - 6, plotY + (k / 4) * plotH);
  }

  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let k = 0; k <= 5; k++) {
    const xv = xMin + (k / 5) * (xMax - xMin) - xOffset;
    const fmt = Math.abs(xMax - xMin) > 80 ? Math.round(xv).toString() : xv.toFixed(1);
    ctx.fillText(fmt, plotX + (k / 5) * plotW, plotY + plotH + 6);
  }

  ctx.fillText(xLabel, plotX + plotW * 0.5, plotY + plotH + 19);

  ctx.save();
  ctx.textAlign = 'left';
  ctx.textBaseline = 'bottom';
  ctx.fillStyle = pal.text;
  ctx.font = '600 9.5px "JetBrains Mono", monospace';
  ctx.fillText(yLabel, plotX, plotY - 6);
  ctx.restore();

  return { toX, toY };
}

function drawWallSeries(
  ctx: CanvasRenderingContext2D,
  x: Float64Array,
  y: Float64Array,
  xMin: number,
  xMax: number,
  toX: (x: number) => number,
  toY: (y: number) => number,
  color: string,
  lw = 2.0,
  dash: number[] = []
): void {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = lw;
  ctx.setLineDash(dash);
  ctx.beginPath();
  let started = false;
  for (let k = 0; k < x.length; k++) {
    const xv = x[k];
    if (xv < xMin || xv > xMax) continue;
    const px = toX(xv);
    const py = toY(y[k]);
    if (!started) {
      ctx.moveTo(px, py);
      started = true;
    } else {
      ctx.lineTo(px, py);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function shadeNegativeRegion(
  ctx: CanvasRenderingContext2D,
  x: Float64Array,
  y: Float64Array,
  xMin: number,
  xMax: number,
  toX: (x: number) => number,
  toY: (y: number) => number,
  fill: string
): void {
  const y0Px = toY(0);
  ctx.save();
  ctx.fillStyle = fill;
  ctx.beginPath();
  let inNeg = false;
  let lastX = 0;

  for (let k = 0; k < x.length; k++) {
    const xv = x[k];
    if (xv < xMin || xv > xMax) continue;
    const yv = y[k];
    const px = toX(xv);
    if (yv < 0) {
      if (!inNeg) {
        ctx.moveTo(px, y0Px);
        inNeg = true;
      }
      ctx.lineTo(px, toY(yv));
      lastX = px;
    } else if (inNeg) {
      ctx.lineTo(px, y0Px);
      ctx.closePath();
      inNeg = false;
    }
  }
  if (inNeg) {
    ctx.lineTo(lastX, y0Px);
    ctx.closePath();
  }
  ctx.fill();
  ctx.restore();
}

function collectRangeInWindow(curves: Array<{ w: WallCurve | undefined; key: 'cf' | 'cp' }>, xMin: number, xMax: number): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const item of curves) {
    if (!item.w) continue;
    const xs = item.w.x;
    const ys = item.w[item.key];
    // Skip 1 edge cell next to cavity lid corners so corner singular shear doesn't flatten the whole plot
    const kStart = xs.length > 10 ? 1 : 0;
    const kEnd = xs.length > 10 ? xs.length - 2 : xs.length - 1;
    for (let k = kStart; k <= kEnd; k++) {
      if (xs[k] < xMin || xs[k] > xMax) continue;
      const v = ys[k];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  if (!Number.isFinite(lo)) return [-0.05, 0.05];
  lo = Math.min(lo, 0.0);
  hi = Math.max(hi, 0.005);
  return niceSymmetricOrRange(lo, hi);
}

function drawLegendItems(
  ctx: CanvasRenderingContext2D,
  rightX: number,
  topY: number,
  items: Array<{ label: string; color: string; dash?: number[]; dot?: boolean }>
): void {
  ctx.save();
  ctx.font = '500 9px "JetBrains Mono", monospace';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'right';
  let curX = rightX;

  for (let i = items.length - 1; i >= 0; i--) {
    const it = items[i];
    ctx.fillStyle = it.color;
    ctx.fillText(it.label, curX, topY);
    const tw = ctx.measureText(it.label).width;
    const symRight = curX - tw - 5;
    if (it.dot) {
      ctx.strokeStyle = it.color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(symRight - 4, topY, 3, 0, Math.PI * 2);
      ctx.stroke();
      curX = symRight - 14;
    } else {
      ctx.strokeStyle = it.color;
      ctx.lineWidth = 1.8;
      ctx.setLineDash(it.dash ?? []);
      ctx.beginPath();
      ctx.moveTo(symRight - 14, topY);
      ctx.lineTo(symRight, topY);
      ctx.stroke();
      ctx.setLineDash([]);
      curX = symRight - 22;
    }
  }
  ctx.restore();
}

export function drawFdmChart(
  canvas: HTMLCanvasElement,
  payload: FdmDiagnosticsPayload | null,
  opts: FdmChartOptions
): FdmChartTransform | null {
  const sized = resizeCanvasHiDPI(canvas);
  if (!sized) return null;
  const { width, height, ctx } = sized;
  const pal = getFdmPalette();

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = pal.bg;
  ctx.fillRect(0, 0, width, height);

  if (!payload) return null;

  const padL = 54;
  const padR = 18;
  const padT = 28;
  const padB = 34;
  const plotW = Math.max(60, width - padL - padR);
  const plotH = Math.max(60, height - padT - padB);
  const plotX = padL;
  const plotY = padT;

  const xStepRef = payload.kind === 'ffs' ? (payload.ffsMetrics?.xStep ?? 6.0) : 0.0;
  const xAxisTitle =
    payload.kind === 'cavity'
      ? 'x / L'
      : payload.kind === 'ffs'
        ? '(x − x_step) / H'
        : 'x / H';

  // =========================================================================
  // TAB 5: PARAMETRIC STEP-HEIGHT SWEEP (h/H in [0.15, 0.65])
  // =========================================================================
  if (opts.tab === 'sweep' && (payload.kind === 'bfs' || payload.kind === 'ffs')) {
    return drawStepSweepChart(
      ctx,
      width,
      height,
      pal,
      payload.kind,
      opts.sweepPoints ?? [],
      opts.activeSweepKey ?? null,
      opts.sweepContextLabel ?? ''
    );
  }

  // =========================================================================
  // TAB 1: SKIN FRICTION Cf(x) & SEPARATION BUBBLES
  // =========================================================================
  if (opts.tab === 'cf') {
    const [xMin, xMax] = getSpatialXRange(payload, opts.zoomFocus);
    const showNorthCf =
      payload.kind === 'cavity' || (opts.showUpperWall && payload.topBc !== 'slip');
    const curvesToMeasure: Array<{ w: WallCurve | undefined; key: 'cf' }> = [
      { w: payload.primaryWall, key: 'cf' },
      { w: payload.stepTopWall, key: 'cf' },
    ];
    if (showNorthCf) {
      curvesToMeasure.push({ w: payload.secondaryWall, key: 'cf' });
    }
    if (opts.laminarComparison) {
      curvesToMeasure.push({ w: opts.laminarComparison.primaryWall, key: 'cf' });
      curvesToMeasure.push({ w: opts.laminarComparison.stepTopWall, key: 'cf' });
    }
    const [yMin, yMax] = collectRangeInWindow(curvesToMeasure, xMin, xMax);

    const { toX, toY } = drawGridAndAxes(
      ctx,
      pal,
      plotX,
      plotY,
      plotW,
      plotH,
      xMin,
      xMax,
      yMin,
      yMax,
      xAxisTitle,
      'Skin Friction Cf = 2 τw*',
      xStepRef
    );

    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    const negFill = pal.isDark ? 'rgba(232, 141, 85, 0.20)' : 'rgba(200, 90, 43, 0.16)';
    if (payload.kind !== 'cavity') {
      shadeNegativeRegion(ctx, payload.primaryWall.x, payload.primaryWall.cf, xMin, xMax, toX, toY, negFill);
      if (payload.stepTopWall) {
        shadeNegativeRegion(ctx, payload.stepTopWall.x, payload.stepTopWall.cf, xMin, xMax, toX, toY, negFill);
      }
    } else if (payload.secondaryWall) {
      shadeNegativeRegion(ctx, payload.secondaryWall.x, payload.secondaryWall.cf, xMin, xMax, toX, toY, negFill);
    }

    // Analytical outlet asymptote on BFS & FFS (adapts automatically to h/H and slip vs wall!)
    if (payload.kind === 'bfs' || payload.kind === 'ffs') {
      const cfPois =
        payload.kind === 'bfs'
          ? (payload.bfsMetrics?.cfOutletTheory ?? 6.0 / payload.reynolds)
          : (payload.ffsMetrics?.cfOutletTheory ?? 48.0 / payload.reynolds);
      if (cfPois >= yMin && cfPois <= yMax) {
        const py = toY(cfPois);
        ctx.strokeStyle = pal.ok;
        ctx.lineWidth = 1.1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(plotX, py);
        ctx.lineTo(plotX + plotW, py);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // Optional Laminar comparison overlay
    if (opts.laminarComparison) {
      drawWallSeries(
        ctx,
        opts.laminarComparison.primaryWall.x,
        opts.laminarComparison.primaryWall.cf,
        xMin,
        xMax,
        toX,
        toY,
        pal.steel,
        1.5,
        [5, 4]
      );
      if (opts.laminarComparison.stepTopWall) {
        drawWallSeries(
          ctx,
          opts.laminarComparison.stepTopWall.x,
          opts.laminarComparison.stepTopWall.cf,
          xMin,
          xMax,
          toX,
          toY,
          pal.steel,
          1.5,
          [5, 4]
        );
      }
    }

    // Primary wall Cf(x)
    drawWallSeries(ctx, payload.primaryWall.x, payload.primaryWall.cf, xMin, xMax, toX, toY, pal.accent, 2.1);
    if (payload.stepTopWall) {
      drawWallSeries(ctx, payload.stepTopWall.x, payload.stepTopWall.cf, xMin, xMax, toX, toY, pal.cyan, 2.1);
    }
    if (showNorthCf && payload.secondaryWall) {
      drawWallSeries(
        ctx,
        payload.secondaryWall.x,
        payload.secondaryWall.cf,
        xMin,
        xMax,
        toX,
        toY,
        pal.cyan,
        1.65,
        payload.kind === 'cavity' ? [] : [4, 3]
      );
    }

    // Reattachment zero-crossing marker on BFS
    if (payload.kind === 'bfs' && payload.bfsMetrics?.x1OverH != null) {
      const xr = payload.bfsMetrics.x1OverH;
      if (xr >= xMin && xr <= xMax) {
        const px = toX(xr);
        const py = toY(0);
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.arc(px, py, 3.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Probe line
    if (opts.probeX !== null && opts.probeX >= xMin && opts.probeX <= xMax) {
      const px = toX(opts.probeX);
      ctx.strokeStyle = pal.probe;
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, plotY);
      ctx.lineTo(px, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    const poisLabel = payload.topBc === 'slip' ? 'Half-Pois.' : 'Poiseuille';
    const legend =
      payload.kind === 'cavity'
        ? [
            { label: 'Lid (y=1)', color: pal.accent },
            { label: 'Bottom (y=0)', color: pal.cyan },
          ]
        : payload.kind === 'ffs'
          ? [
              { label: 'Upstream (y=0)', color: pal.accent },
              { label: 'Step Top (y=h)', color: pal.cyan },
              ...(opts.laminarComparison ? [{ label: 'Lam Ref', color: pal.steel, dash: [5, 4] }] : []),
              { label: poisLabel, color: pal.ok, dash: [2, 3] },
            ]
          : [
              { label: 'Lower Wall', color: pal.accent },
              ...(showNorthCf ? [{ label: 'Upper Wall', color: pal.cyan, dash: [4, 3] }] : []),
              ...(opts.laminarComparison ? [{ label: 'Lam Ref', color: pal.steel, dash: [5, 4] }] : []),
              { label: poisLabel, color: pal.ok, dash: [2, 3] },
            ];
    drawLegendItems(ctx, plotX + plotW, plotY - 11, legend);

    return {
      isSpatialX: true,
      xMin,
      xMax,
      plotX,
      plotW,
      fromPxX: (px) => Math.max(xMin, Math.min(xMax, xMin + ((px - plotX) / plotW) * (xMax - xMin))),
    };
  }

  // =========================================================================
  // TAB 2: BENCHMARK VALIDATION VS. PUBLISHED LITERATURE
  // =========================================================================
  if (opts.tab === 'validation') {
    if (payload.kind === 'cavity' && payload.centerlineU && payload.centerlineV) {
      const showU = opts.cavityValAxis === 'u';
      if (showU) {
        // Vertical centerline u(y) at x = 0.5 (x-axis: u in [-0.55, 1.05], y-axis: y in [0, 1])
        const { toX, toY } = drawGridAndAxes(
          ctx,
          pal,
          plotX,
          plotY,
          plotW,
          plotH,
          -0.55,
          1.05,
          0.0,
          1.0,
          'Horizontal Velocity u(x = 0.5, y)',
          'y / L vs Ghia (1982)'
        );

        if (opts.laminarComparison?.centerlineU) {
          const lu = opts.laminarComparison.centerlineU;
          ctx.strokeStyle = pal.steel;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          for (let k = 0; k < lu.y.length; k++) {
            const px = toX(lu.u[k]);
            const py = toY(lu.y[k]);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.stroke();
          ctx.setLineDash([]);
        }

        // Simulated curve
        const cu = payload.centerlineU;
        ctx.strokeStyle = pal.accent;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let k = 0; k < cu.y.length; k++) {
          const px = toX(cu.u[k]);
          const py = toY(cu.y[k]);
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Ghia et al. (1982) points (nearest Re highlighted, or nearest bracket)
        const refRe =
          payload.cavityMetrics?.ghiaRefRe ??
          ([100, 400, 1000, 3200].reduce((a, b) =>
            Math.abs(b - payload.reynolds) < Math.abs(a - payload.reynolds) ? b : a
          ));
        const gU = GHIA_U[refRe];
        ctx.strokeStyle = pal.cyan;
        ctx.lineWidth = 1.6;
        for (let k = 0; k < GHIA_Y.length; k++) {
          ctx.beginPath();
          ctx.arc(toX(gU[k]), toY(GHIA_Y[k]), 3.3, 0, Math.PI * 2);
          ctx.stroke();
        }

        drawLegendItems(ctx, plotX + plotW, plotY - 11, [
          { label: `MAC Re=${Math.round(payload.reynolds)}`, color: pal.accent },
          { label: `Ghia Re=${refRe}`, color: pal.cyan, dot: true },
        ]);
      } else {
        // Horizontal centerline v(x) at y = 0.5
        const { toX, toY } = drawGridAndAxes(
          ctx,
          pal,
          plotX,
          plotY,
          plotW,
          plotH,
          0.0,
          1.0,
          -0.65,
          0.55,
          'x / L',
          'v(x, y = 0.5) vs Ghia (1982)'
        );
        const cv = payload.centerlineV;
        drawWallSeries(ctx, cv.x, cv.v, 0, 1, toX, toY, pal.accent, 2.2);

        const refRe =
          payload.cavityMetrics?.ghiaRefRe ??
          ([100, 400, 1000, 3200].reduce((a, b) =>
            Math.abs(b - payload.reynolds) < Math.abs(a - payload.reynolds) ? b : a
          ));
        const gV = GHIA_V[refRe];
        const typos = GHIA_V_TYPO_INDICES[refRe] ?? [];
        for (let k = 0; k < GHIA_X.length; k++) {
          ctx.strokeStyle = typos.includes(k) ? pal.textMuted : pal.cyan;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(toX(GHIA_X[k]), toY(gV[k]), 3.3, 0, Math.PI * 2);
          ctx.stroke();
        }
        drawLegendItems(ctx, plotX + plotW, plotY - 11, [
          { label: `MAC Re=${Math.round(payload.reynolds)}`, color: pal.accent },
          { label: `Ghia Re=${refRe}`, color: pal.cyan, dot: true },
        ]);
      }
      return null;
    }

    if (payload.kind === 'bfs') {
      // Recirculation length x1/h vs Reynolds: Erturk (2008) + Gartling (1990) + Turbulent plateau + Live dot
      const xMaxRe = Math.max(1000, Math.ceil(payload.reynolds / 500) * 500);
      const yMaxLen = Math.max(15.0, (payload.bfsMetrics?.x1OverStep ?? 0) * 1.18);
      const { toX, toY } = drawGridAndAxes(
        ctx,
        pal,
        plotX,
        plotY,
        plotW,
        plotH,
        0,
        xMaxRe,
        0,
        yMaxLen,
        'Reynolds Number Re',
        'Reattachment Length x₁ / h'
      );

      // Turbulent experimental reference band (~6.2 - 7.5 h, Driver & Seegmiller 1985 / Eaton & Johnston 1981)
      const yBandTop = toY(7.5);
      const yBandBot = toY(6.2);
      ctx.fillStyle = pal.isDark ? 'rgba(86, 204, 242, 0.12)' : 'rgba(2, 132, 199, 0.11)';
      ctx.fillRect(plotX, yBandTop, plotW, yBandBot - yBandTop);
      ctx.fillStyle = pal.cyan;
      ctx.font = '500 8.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'right';
      ctx.fillText('Turbulent exp. band (~6.2–7.5h)', plotX + plotW - 6, yBandTop + 9);

      // Erturk (2008) 2D laminar benchmark curve & points
      ctx.strokeStyle = pal.steel;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ERTURK_2008_BFS_POINTS.forEach((pt, idx) => {
        const px = toX(pt.re);
        const py = toY(pt.x1OverStep);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      for (const pt of ERTURK_2008_BFS_POINTS) {
        ctx.strokeStyle = pal.cyan;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(toX(pt.re), toY(pt.x1OverStep), 3.4, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Gartling (1990) Re = 800 diamond marker
      const gx = toX(800);
      const gy = toY(GARTLING_1990_RE800.x1OverStep);
      ctx.strokeStyle = pal.ok;
      ctx.lineWidth = 1.6;
      ctx.strokeRect(gx - 3.5, gy - 3.5, 7, 7);

      // Current live simulated point
      if (payload.bfsMetrics?.x1OverStep != null) {
        const lx = toX(payload.reynolds);
        const ly = toY(payload.bfsMetrics.x1OverStep);
        ctx.fillStyle = pal.accent;
        ctx.beginPath();
        ctx.arc(lx, ly, 5.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = pal.text;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }

      drawLegendItems(ctx, plotX + plotW, plotY - 11, [
        {
          label:
            payload.topBc === 'slip'
              ? `Live (slip, ER=${(payload.bfsMetrics?.expansionRatio ?? 2).toFixed(2)})`
              : `Live (ER=${(payload.bfsMetrics?.expansionRatio ?? 2).toFixed(2)})`,
          color: pal.accent,
          dot: true,
        },
        { label: 'Erturk (ER=2 wall)', color: pal.cyan, dot: true },
        { label: 'Gartling Re800', color: pal.ok, dot: true },
      ]);
      return null;
    }

    // FFS: Outlet u(y) vs Exact Contracted Poiseuille / Half-Poiseuille Parabola
    if (payload.outletProfile) {
      const op = payload.outletProfile;
      let uMax = 2.4;
      for (let k = 0; k < op.u.length; k++) uMax = Math.max(uMax, op.u[k] * 1.12, op.uAnalytical[k] * 1.12);
      const yOutLo = op.y.length > 0 ? op.y[0] : 0.5;
      const yOutHi = op.y.length > 0 ? op.y[op.y.length - 1] : 1.0;
      const profTitle =
        payload.topBc === 'slip' ? 'y / H · Contracted Half-Poiseuille' : 'y / H · Contracted Poiseuille';
      const { toX, toY } = drawGridAndAxes(
        ctx,
        pal,
        plotX,
        plotY,
        plotW,
        plotH,
        0,
        uMax,
        yOutLo,
        yOutHi,
        'Outlet Velocity u(L, y)',
        profTitle
      );

      // Analytical parabola (dashed)
      ctx.strokeStyle = pal.cyan;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let k = 0; k < op.y.length; k++) {
        const px = toX(op.uAnalytical[k]);
        const py = toY(op.y[k]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);

      // Live simulated outlet profile
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let k = 0; k < op.y.length; k++) {
        const px = toX(op.u[k]);
        const py = toY(op.y[k]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      drawLegendItems(ctx, plotX + plotW, plotY - 11, [
        { label: 'Simulated Outlet', color: pal.accent },
        {
          label: payload.topBc === 'slip' ? 'Exact Half-Poiseuille' : 'Exact Poiseuille',
          color: pal.cyan,
          dash: [5, 4],
        },
      ]);
    }
    return null;
  }

  // =========================================================================
  // TAB 3: INTERACTIVE VELOCITY PROFILE u(y) AT PROBE STATION x
  // =========================================================================
  if (opts.tab === 'profile') {
    const defaultProbe =
      payload.kind === 'cavity'
        ? 0.5
        : payload.kind === 'bfs'
          ? Math.min(payload.lx * 0.5, (payload.bfsMetrics?.x1OverH ?? 3.0) * 0.5)
          : (payload.ffsMetrics?.xStep ?? 6.0) + 0.4;
    const xProbe = opts.probeX !== null ? Math.max(0, Math.min(payload.lx, opts.probeX)) : defaultProbe;

    const sampleColumnU = (pl: FdmDiagnosticsPayload, xQ: number) => {
      const i = Math.max(0, Math.min(pl.nx - 1, Math.floor(xQ / pl.dx)));
      const nxU = pl.nx + 1;
      const alpha = Math.max(0, Math.min(1, (xQ - i * pl.dx) / pl.dx));
      let jBot = 0;
      while (jBot < pl.ny && pl.solidMask[jBot * pl.nx + i]) jBot++;
      const m = pl.ny - jBot + 2;
      const yArr = new Float64Array(m);
      const uArr = new Float64Array(m);
      yArr[0] = jBot * pl.dy;
      uArr[0] = 0.0;
      yArr[m - 1] = pl.ly;
      for (let j = jBot; j < pl.ny; j++) {
        const idx = j - jBot + 1;
        yArr[idx] = pl.yc[j];
        uArr[idx] = (1 - alpha) * pl.u[j * nxU + i] + alpha * pl.u[j * nxU + i + 1];
      }
      uArr[m - 1] =
        pl.kind === 'cavity'
          ? 1.0
          : pl.topBc === 'slip' && m >= 3
            ? uArr[m - 2]
            : 0.0;
      return { y: yArr, u: uArr, yBot: jBot * pl.dy };
    };

    const prof = sampleColumnU(payload, xProbe);
    const lamProf = opts.laminarComparison ? sampleColumnU(opts.laminarComparison, xProbe) : null;

    let uMin = -0.25;
    let uMax = payload.kind === 'ffs' ? 3.2 : 1.6;
    for (let k = 0; k < prof.u.length; k++) {
      if (prof.u[k] < uMin) uMin = prof.u[k] - 0.1;
      if (prof.u[k] > uMax) uMax = prof.u[k] + 0.15;
    }

    const xRel = payload.kind === 'ffs' ? xProbe - xStepRef : xProbe;
    const stLabel =
      payload.kind === 'cavity'
        ? `u(y) at x/L = ${xRel.toFixed(2)}`
        : payload.kind === 'ffs'
          ? `u(y) at (x−x_s)/H = ${xRel >= 0 ? '+' : ''}${xRel.toFixed(2)}`
          : `u(y) at x/H = ${xRel.toFixed(2)}`;

    const { toX, toY } = drawGridAndAxes(
      ctx,
      pal,
      plotX,
      plotY,
      plotW,
      plotH,
      uMin,
      uMax,
      0.0,
      payload.ly,
      'Horizontal Velocity u',
      stLabel
    );

    // Hatched solid step floor if xProbe sits over FFS step
    if (prof.yBot > 0.001) {
      const sy = toY(prof.yBot);
      ctx.fillStyle = pal.solidFill;
      ctx.fillRect(plotX, sy, plotW, plotY + plotH - sy);
    }

    // Shade reversed vs forward velocity envelope
    const xZero = toX(0);
    ctx.save();
    for (let k = 0; k < prof.y.length - 1; k++) {
      const y0 = toY(prof.y[k]);
      const y1 = toY(prof.y[k + 1]);
      const uMid = 0.5 * (prof.u[k] + prof.u[k + 1]);
      ctx.fillStyle =
        uMid < 0
          ? pal.isDark
            ? 'rgba(232, 141, 85, 0.22)'
            : 'rgba(200, 90, 43, 0.18)'
          : pal.isDark
            ? 'rgba(86, 204, 242, 0.13)'
            : 'rgba(62, 92, 118, 0.13)';
      ctx.beginPath();
      ctx.moveTo(xZero, y0);
      ctx.lineTo(toX(prof.u[k]), y0);
      ctx.lineTo(toX(prof.u[k + 1]), y1);
      ctx.lineTo(xZero, y1);
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    // Velocity vector arrows inside profile
    const stride = Math.max(1, Math.floor(prof.y.length / 13));
    for (let k = 1; k < prof.y.length - 1; k += stride) {
      const uVal = prof.u[k];
      const py = toY(prof.y[k]);
      const px = toX(uVal);
      if (Math.abs(px - xZero) < 4) continue;
      ctx.strokeStyle = uVal < 0 ? pal.accent : pal.steel;
      ctx.fillStyle = uVal < 0 ? pal.accent : pal.steel;
      ctx.lineWidth = 1.05;
      ctx.beginPath();
      ctx.moveTo(xZero, py);
      ctx.lineTo(px, py);
      ctx.stroke();
      const dir = px >= xZero ? 1 : -1;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px - dir * 4, py - 2.2);
      ctx.lineTo(px - dir * 4, py + 2.2);
      ctx.closePath();
      ctx.fill();
    }

    if (lamProf) {
      ctx.strokeStyle = pal.steel;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      for (let k = 0; k < lamProf.y.length; k++) {
        const px = toX(lamProf.u[k]);
        const py = toY(lamProf.y[k]);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let k = 0; k < prof.y.length; k++) {
      const px = toX(prof.u[k]);
      const py = toY(prof.y[k]);
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    if (lamProf) {
      drawLegendItems(ctx, plotX + plotW, plotY - 11, [
        { label: 'Turbulent ν_t', color: pal.accent },
        { label: 'Laminar Ref', color: pal.steel, dash: [5, 4] },
      ]);
    }
    return null;
  }

  // =========================================================================
  // TAB 4: WALL PRESSURE COEFFICIENT Cp(x)
  // =========================================================================
  const [xMin, xMax] = getSpatialXRange(payload, opts.zoomFocus);
  const cpCurves: Array<{ w: WallCurve | undefined; key: 'cp' }> = [
    { w: payload.primaryWall, key: 'cp' },
    { w: payload.stepTopWall, key: 'cp' },
  ];
  if (opts.showUpperWall || payload.kind === 'cavity') {
    cpCurves.push({ w: payload.secondaryWall, key: 'cp' });
  }
  if (opts.laminarComparison) {
    cpCurves.push({ w: opts.laminarComparison.primaryWall, key: 'cp' });
  }
  const [yMin, yMax] = collectRangeInWindow(cpCurves, xMin, xMax);

  const { toX, toY } = drawGridAndAxes(
    ctx,
    pal,
    plotX,
    plotY,
    plotW,
    plotH,
    xMin,
    xMax,
    yMin,
    yMax,
    xAxisTitle,
    'Wall Pressure Cp = 2(p − p_ref)',
    xStepRef
  );

  ctx.save();
  ctx.beginPath();
  ctx.rect(plotX, plotY, plotW, plotH);
  ctx.clip();

  if (opts.laminarComparison) {
    drawWallSeries(
      ctx,
      opts.laminarComparison.primaryWall.x,
      opts.laminarComparison.primaryWall.cp,
      xMin,
      xMax,
      toX,
      toY,
      pal.steel,
      1.5,
      [5, 4]
    );
    if (opts.laminarComparison.stepTopWall) {
      drawWallSeries(
        ctx,
        opts.laminarComparison.stepTopWall.x,
        opts.laminarComparison.stepTopWall.cp,
        xMin,
        xMax,
        toX,
        toY,
        pal.steel,
        1.5,
        [5, 4]
      );
    }
  }

  drawWallSeries(ctx, payload.primaryWall.x, payload.primaryWall.cp, xMin, xMax, toX, toY, pal.accent, 2.1);
  if (payload.stepTopWall) {
    drawWallSeries(ctx, payload.stepTopWall.x, payload.stepTopWall.cp, xMin, xMax, toX, toY, pal.cyan, 2.1);
  }
  if ((opts.showUpperWall || payload.kind === 'cavity') && payload.secondaryWall) {
    drawWallSeries(
      ctx,
      payload.secondaryWall.x,
      payload.secondaryWall.cp,
      xMin,
      xMax,
      toX,
      toY,
      pal.cyan,
      1.65,
      payload.kind === 'cavity' ? [] : [4, 3]
    );
  }

  if (opts.probeX !== null && opts.probeX >= xMin && opts.probeX <= xMax) {
    const px = toX(opts.probeX);
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(px, plotY);
    ctx.lineTo(px, plotY + plotH);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  ctx.restore();

  drawLegendItems(
    ctx,
    plotX + plotW,
    plotY - 11,
    payload.kind === 'cavity'
      ? [
          { label: 'Lid (y=1)', color: pal.accent },
          { label: 'Bottom (y=0)', color: pal.cyan },
        ]
      : payload.kind === 'ffs'
        ? [
            { label: 'Upstream (y=0)', color: pal.accent },
            { label: 'Step Top (y=h)', color: pal.cyan },
          ]
        : [
            { label: 'Lower Wall', color: pal.accent },
            ...(opts.showUpperWall ? [{ label: 'Upper Wall', color: pal.cyan, dash: [4, 3] }] : []),
          ]
  );

  return {
    isSpatialX: true,
    xMin,
    xMax,
    plotX,
    plotW,
    fromPxX: (px) => Math.max(xMin, Math.min(xMax, xMin + ((px - plotX) / plotW) * (xMax - xMin))),
  };
}

/**
 * Dual-axis parametric Step-Height Sweep renderer vs `h/H in [0.15, 0.65]`:
 *   - BFS: `x₁ / H` (left, terracotta) & `x₁ / h` (right, cyan)
 *   - FFS: `Δp` (left, terracotta), `u_max` (right, cyan) & `1.5 · CR` theory (dashed green)
 * Features dynamic anti-overlap label placement when series cross (e.g. FFS at h/H = 0.60).
 */
function drawStepSweepChart(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  pal: ReturnType<typeof getFdmPalette>,
  kind: 'bfs' | 'ffs',
  points: FdmStepSweepPoint[],
  activeCacheKey: string | null,
  contextLabel: string
): FdmChartTransform {
  const padL = 48;
  const padR = 48;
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

  let lMin = 0;
  let lMax = kind === 'bfs' ? 20 : 6.5;
  let rMin = kind === 'bfs' ? 0 : 1.0;
  let rMax = kind === 'bfs' ? 34 : 4.6;

  if (sorted.length > 0) {
    if (kind === 'bfs') {
      const valsH = sorted.map((p) => p.x1OverH).filter((v): v is number => v !== null);
      const valsh = sorted.map((p) => p.x1OverStep).filter((v): v is number => v !== null);
      if (valsH.length > 0) lMax = Math.max(5, Math.max(...valsH) * 1.18);
      if (valsh.length > 0) rMax = Math.max(10, Math.max(...valsh) * 1.18);
    } else {
      const dps = sorted.map((p) => p.pressureDrop);
      const uMaxs = sorted.map((p) => p.uMax);
      lMin = Math.min(0, Math.min(...dps) * 1.1);
      lMax = Math.max(1.2, Math.max(...dps) * 1.2);
      rMin = 1.0;
      rMax = Math.max(4.5, Math.max(...uMaxs) * 1.14);
    }
  }

  const toYL = (v: number) => plotY + (1.0 - (v - lMin) / Math.max(lMax - lMin, 1e-6)) * plotH;
  const toYR = (v: number) => plotY + (1.0 - (v - rMin) / Math.max(rMax - rMin, 1e-6)) * plotH;

  // Background grid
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

  // Dual Y-axis ticks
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

  // X-axis ticks
  ctx.fillStyle = pal.textMuted;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (const h of [0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65]) {
    ctx.fillText(h.toFixed(2), toX(h), plotY + plotH + 6);
  }
  ctx.fillText('Step Height Ratio h / H (click point to inspect)', plotX + plotW * 0.5, plotY + plotH + 20);

  // Axis headers & context subtitle
  ctx.font = '600 9px "JetBrains Mono", monospace';
  ctx.textBaseline = 'bottom';
  ctx.textAlign = 'left';
  ctx.fillStyle = pal.accent;
  ctx.fillText(kind === 'bfs' ? '● x₁ / H' : '● Δp', plotX, plotY - 6);
  ctx.textAlign = 'right';
  ctx.fillStyle = pal.cyan;
  ctx.fillText(
    kind === 'bfs' ? '● x₁ / h' : '● u_max  (--- 1.5·CR)',
    plotX + plotW,
    plotY - 6
  );

  if (contextLabel) {
    ctx.textAlign = 'center';
    ctx.fillStyle = pal.textMuted;
    ctx.font = '500 8.5px "JetBrains Mono", monospace';
    ctx.fillText(contextLabel, plotX + plotW * 0.5, plotY - 19);
  }

  // FFS theoretical peak-velocity curve: u_max = 1.5 * CR = 1.5 / (1 - h/H)
  if (kind === 'ffs') {
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();
    ctx.strokeStyle = pal.ok;
    ctx.lineWidth = 1.45;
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
      'Drag h/H or click "Run Sweep 0.20–0.60" to accumulate sweep curves.',
      plotX + plotW * 0.5,
      plotY + plotH * 0.5
    );
  } else {
    type LabelledPt = {
      x: number;
      y: number;
      py: number;
      active: boolean;
      labelY: number;
    };

    const buildSeriesPair = (): [LabelledPt[], LabelledPt[]] => {
      const leftOut: LabelledPt[] = [];
      const rightOut: LabelledPt[] = [];

      for (const p of sorted) {
        const yLVal = kind === 'bfs' ? p.x1OverH : p.pressureDrop;
        const yRVal = kind === 'bfs' ? p.x1OverStep : p.uMax;
        const active = p.cacheKey === activeCacheKey;
        const gap = active ? 13 : 10;

        if (yLVal !== null && yRVal !== null) {
          const pyL = toYL(yLVal);
          const pyR = toYR(yRVal);
          const leftIsHigher = pyL <= pyR;
          let lblYL = leftIsHigher ? pyL - gap : pyL + gap;
          let lblYR = leftIsHigher ? pyR + gap : pyR - gap;

          lblYL = Math.max(plotY + 9, Math.min(plotY + plotH - 9, lblYL));
          lblYR = Math.max(plotY + 9, Math.min(plotY + plotH - 9, lblYR));

          // Enforce minimum vertical separation of 14 px when clamped near top/bottom borders
          if (Math.abs(lblYL - lblYR) < 14) {
            const mid = 0.5 * (lblYL + lblYR);
            if (leftIsHigher) {
              lblYL = Math.max(plotY + 8, mid - 7.5);
              lblYR = Math.min(plotY + plotH - 8, lblYL + 14.5);
            } else {
              lblYR = Math.max(plotY + 8, mid - 7.5);
              lblYL = Math.min(plotY + plotH - 8, lblYR + 14.5);
            }
          }

          leftOut.push({ x: p.stepHeight, y: yLVal, py: pyL, active, labelY: lblYL });
          rightOut.push({ x: p.stepHeight, y: yRVal, py: pyR, active, labelY: lblYR });
        } else if (yLVal !== null) {
          const pyL = toYL(yLVal);
          leftOut.push({
            x: p.stepHeight,
            y: yLVal,
            py: pyL,
            active,
            labelY: Math.max(plotY + 9, pyL - gap),
          });
        } else if (yRVal !== null) {
          const pyR = toYR(yRVal);
          rightOut.push({
            x: p.stepHeight,
            y: yRVal,
            py: pyR,
            active,
            labelY: Math.max(plotY + 9, pyR - gap),
          });
        }
      }
      return [leftOut, rightOut];
    };

    const [leftPts, rightPts] = buildSeriesPair();
    const showAllLabels = sorted.length <= 7;
    const pillBg = pal.isDark ? 'rgba(13, 19, 33, 0.82)' : 'rgba(247, 243, 230, 0.86)';

    const drawCurveAndNodes = (pts: LabelledPt[], color: string) => {
      if (pts.length >= 2) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.05;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const px = toX(pt.x);
          if (idx === 0) ctx.moveTo(px, pt.py);
          else ctx.lineTo(px, pt.py);
        });
        ctx.stroke();
      }
      for (const pt of pts) {
        const px = toX(pt.x);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, pt.py, pt.active ? 5.0 : 3.4, 0, Math.PI * 2);
        ctx.fill();
        if (pt.active) {
          ctx.strokeStyle = pal.text;
          ctx.lineWidth = 1.35;
          ctx.beginPath();
          ctx.arc(px, pt.py, 7.4, 0, Math.PI * 2);
          ctx.stroke();
        }
      }
    };

    const drawSeriesLabels = (pts: LabelledPt[], color: string) => {
      ctx.font = '600 8.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      for (const pt of pts) {
        if (!showAllLabels && !pt.active) continue;
        const txt = pt.y.toFixed(2);
        const tw = ctx.measureText(txt).width;
        const lx = Math.max(plotX + tw * 0.5 + 4, Math.min(plotX + plotW - tw * 0.5 - 4, toX(pt.x)));
        ctx.fillStyle = pillBg;
        ctx.fillRect(lx - tw * 0.5 - 2.5, pt.labelY - 5.5, tw + 5, 11);
        ctx.fillStyle = color;
        ctx.fillText(txt, lx, pt.labelY);
      }
    };

    drawCurveAndNodes(leftPts, pal.accent);
    drawCurveAndNodes(rightPts, pal.cyan);
    drawSeriesLabels(leftPts, pal.accent);
    drawSeriesLabels(rightPts, pal.cyan);
  }

  return {
    isSpatialX: false,
    isStepSweepX: true,
    xMin,
    xMax,
    plotX,
    plotW,
    fromPxX: (px) => Math.max(xMin, Math.min(xMax, xMin + ((px - plotX) / plotW) * (xMax - xMin))),
  };
}
