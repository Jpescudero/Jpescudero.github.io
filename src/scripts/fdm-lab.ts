/**
 * Interactive Controller for the Unified 100% Native TypeScript 2D MAC Flow Lab
 * (Lid-Driven Cavity · Backward-Facing Step · Forward-Facing Step, with variable
 * step height `h/H in [0.15, 0.65]`, `free-slip` vs `no-slip` top BC, and live
 * accumulated `Step Sweep` trends).
 *
 * Execution & resilience strategy:
 *   - Slider drag (`input`, ~28 ms debounce): dispatches fast warm-started `mode: 'drag'`
 *     solve (`ny = 20` on steps for exact 0.05 `h/H` cell-face alignment) to `fdmWorker.ts`.
 *   - Slider release (`change`), geometry/top-BC/regime switch, or preset click:
 *     serves instantly from in-memory `fullPayloadCache` if previously solved, or dispatches
 *     benchmark-resolution `mode: 'full'` (`ny = 40`) with progressive streaming frames.
 *   - Defensive worker lifecycle (`try/catch`, `worker.onerror`, `worker.onmessageerror`,
 *     startup watchdog + one-click `Retry Solver`) guarantees the UI never stalls in `INIT…`.
 */

import {
  CASE_CONFIGS,
  FDM_PRESETS,
  evaluateDomainValidity,
  formatCaseGeometryNote,
  type FdmDiagnosticsPayload,
  type FdmStepSweepPoint,
  type FlowRegime,
  type TopBoundaryKind,
} from '@/lib/fdm';
import type { FdmWorkerRequest, FdmWorkerResponse } from '@/lib/fdm/fdmWorker.ts';
import { drawFdmChart, type FdmChartTab, type FdmChartTransform } from './fdm-charts.ts';
import {
  createParticlePool,
  drawFdmViewport,
  stepParticles,
  type FdmViewportTransform,
  type ScalarFieldMode,
} from './fdm-viewport.ts';

type ActiveCaseKind = 'cavity' | 'bfs' | 'ffs';

const DEFAULT_SWEEP_HEIGHTS = [0.2, 0.3, 0.4, 0.5, 0.6] as const;

function snapStepHeight(val: number): number {
  const clamped = Math.max(0.15, Math.min(0.65, val));
  return Math.round(clamped * 20) / 20;
}

function makeFullCacheKey(
  kind: ActiveCaseKind,
  regime: FlowRegime,
  reynolds: number,
  topBc: TopBoundaryKind,
  stepHeight: number
): string {
  if (kind === 'cavity') {
    return `cavity|${regime}|${Math.round(reynolds)}`;
  }
  return `${kind}|${regime}|${Math.round(reynolds)}|${topBc}|${stepHeight.toFixed(2)}`;
}

function extractSweepPoint(
  cacheKey: string,
  pl: FdmDiagnosticsPayload,
  topBc: TopBoundaryKind,
  requestedH: number
): FdmStepSweepPoint | null {
  if (pl.kind === 'bfs' && pl.bfsMetrics) {
    const m = pl.bfsMetrics;
    return {
      cacheKey,
      kind: 'bfs',
      reynolds: Math.round(pl.reynolds),
      regime: pl.regime,
      topBc,
      stepHeight: m.stepHeight,
      ratio: m.expansionRatio,
      x1OverH: m.x1OverH,
      x1OverStep: m.x1OverStep,
      pressureDrop: m.pressureDrop,
      uMax: m.uMax,
      xSepUpstreamOverStep: null,
      yReattachStepOverStep: null,
      xReattachTopOverStep: null,
    };
  }
  if (pl.kind === 'ffs' && pl.ffsMetrics) {
    const m = pl.ffsMetrics;
    return {
      cacheKey,
      kind: 'ffs',
      reynolds: Math.round(pl.reynolds),
      regime: pl.regime,
      topBc,
      stepHeight: m.stepHeight || requestedH,
      ratio: m.contractionRatio,
      x1OverH: null,
      x1OverStep: null,
      pressureDrop: m.pressureDrop,
      uMax: m.uMax,
      xSepUpstreamOverStep: m.xSepUpstreamOverStep,
      yReattachStepOverStep: m.yReattachStepOverStep,
      xReattachTopOverStep: m.xReattachTopOverStep,
    };
  }
  return null;
}

function initFdmLab() {
  const root = document.getElementById('fdm-sim-root');
  if (!root || root.dataset.bound === 'true') return;
  root.dataset.bound = 'true';

  const vpCanvas = document.getElementById('fdm-viewport-canvas') as HTMLCanvasElement | null;
  const chCanvas = document.getElementById('fdm-chart-canvas') as HTMLCanvasElement | null;
  if (!vpCanvas || !chCanvas) return;

  // Interactive State
  let kind: ActiveCaseKind = 'bfs';
  let regime: FlowRegime = 'laminar';
  let reynolds = 400;
  let stepHeight = 0.5;
  let topBc: TopBoundaryKind = 'wall';
  let compareLaminar = true;

  let fieldMode: ScalarFieldMode = 'speed';
  let showStreamlines = true;
  let showParticles = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let zoomFocus = true;

  let chartTab: FdmChartTab = 'cf';
  let showUpperWall = true;
  let cavityValAxis: 'u' | 'v' = 'u';
  let probeX: number | null = 2.0;
  let activePresetId: string | null = 'bfs_erturk_400';

  let payload: FdmDiagnosticsPayload | null = null;
  let laminarComparison: FdmDiagnosticsPayload | null = null;
  let vpXf: FdmViewportTransform | null = null;
  let chXf: FdmChartTransform | null = null;
  const particles = createParticlePool(135);

  // In-Memory Full Solve & Step-Sweep Caches
  const fullPayloadCache = new Map<
    string,
    { payload: FdmDiagnosticsPayload; laminarComparison: FdmDiagnosticsPayload | null }
  >();
  const sweepPointCache = new Map<string, FdmStepSweepPoint>();
  let sweepRunning = false;
  let sweepQueue: number[] = [];

  // Worker & Job Management
  let worker: Worker | null = null;
  let workerErrorMsg: string | null = null;
  let nextJobId = 1;
  let activeJobId = 0;
  let dragTimer: number | null = null;
  let watchdogTimer: number | null = null;

  // UI Element References
  const statusBadge = document.getElementById('fdm-status-badge')!;
  const regimeBadge = document.getElementById('fdm-regime-badge')!;
  const errorBar = document.getElementById('fdm-error-bar')!;
  const errorText = document.getElementById('fdm-error-text')!;
  const btnRetry = document.getElementById('fdm-btn-retry') as HTMLButtonElement;

  const timingEl = document.getElementById('fdm-timing-readout')!;
  const probeReadout = document.getElementById('fdm-probe-readout')!;
  const validityDot = document.getElementById('fdm-validity-dot')!;
  const validityText = document.getElementById('fdm-validity-text')!;
  const stepPhysicsBar = document.getElementById('fdm-step-physics-bar')!;
  const geomNoteEl = document.getElementById('fdm-geom-note')!;

  const stepControlsWrap = document.getElementById('fdm-step-controls')!;
  const stepHSlider = document.getElementById('fdm-step-h-slider') as HTMLInputElement;
  const stepHValEl = document.getElementById('fdm-step-h-val')!;
  const stepRatioValEl = document.getElementById('fdm-step-ratio-val')!;
  const topBcNoteEl = document.getElementById('fdm-topbc-note')!;

  const tabSweepBtn = document.getElementById('fdm-tab-sweep') as HTMLButtonElement;
  const sweepCountEl = document.getElementById('fdm-sweep-count')!;
  const btnRunSweep = document.getElementById('fdm-btn-run-sweep') as HTMLButtonElement;
  const btnClearSweep = document.getElementById('fdm-btn-clear-sweep') as HTMLButtonElement;

  const kpiLabels = [
    document.getElementById('fdm-kpi-label-1')!,
    document.getElementById('fdm-kpi-label-2')!,
    document.getElementById('fdm-kpi-label-3')!,
    document.getElementById('fdm-kpi-label-4')!,
    document.getElementById('fdm-kpi-label-5')!,
    document.getElementById('fdm-kpi-label-6')!,
  ];
  const kpiVals = [
    document.getElementById('fdm-kpi-val-1')!,
    document.getElementById('fdm-kpi-val-2')!,
    document.getElementById('fdm-kpi-val-3')!,
    document.getElementById('fdm-kpi-val-4')!,
    document.getElementById('fdm-kpi-val-5')!,
    document.getElementById('fdm-kpi-val-6')!,
  ];

  const reSlider = document.getElementById('fdm-re-slider') as HTMLInputElement;
  const reInput = document.getElementById('fdm-re-input') as HTMLInputElement;
  const reMinLabel = document.getElementById('fdm-re-min')!;
  const reMaxLabel = document.getElementById('fdm-re-max')!;
  const reMarksRow = document.getElementById('fdm-re-marks')!;

  const probeSlider = document.getElementById('fdm-probe-slider') as HTMLInputElement;
  const probeValEl = document.getElementById('fdm-val-probe')!;
  const diagMeshEl = document.getElementById('fdm-diag-mesh')!;
  const diagStepsEl = document.getElementById('fdm-diag-steps')!;
  const diagResEl = document.getElementById('fdm-diag-res')!;
  const diagDivEl = document.getElementById('fdm-diag-div')!;

  const btnZoom = document.getElementById('fdm-btn-zoom') as HTMLButtonElement;
  const btnStream = document.getElementById('fdm-btn-stream') as HTMLButtonElement;
  const btnParticles = document.getElementById('fdm-btn-particles') as HTMLButtonElement;
  const btnUpperWall = document.getElementById('fdm-btn-upper') as HTMLButtonElement;
  const btnCavAxis = document.getElementById('fdm-btn-cav-axis') as HTMLButtonElement;
  const btnCompare = document.getElementById('fdm-btn-compare') as HTMLButtonElement;

  const setToggleAppearance = (btn: HTMLElement, active: boolean) => {
    btn.classList.toggle('border-[var(--accent-strong)]', active);
    btn.classList.toggle('bg-[var(--accent-strong)]', active);
    btn.classList.toggle('text-[var(--accent-contrast)]', active);
    btn.classList.toggle('font-semibold', active);
    btn.classList.toggle('border-[var(--border)]', !active);
    btn.classList.toggle('text-[var(--fg-muted)]', !active);
  };

  function clearWatchdog() {
    if (watchdogTimer !== null) {
      window.clearTimeout(watchdogTimer);
      watchdogTimer = null;
    }
  }

  function showErrorState(badgeLabel: string, message: string, destroyWorker = false) {
    clearWatchdog();
    stopSweep();
    workerErrorMsg = message;
    statusBadge.textContent = badgeLabel;
    errorText.textContent = message;
    errorBar.classList.remove('hidden');
    errorBar.classList.add('flex');
    if (destroyWorker && worker) {
      worker.terminate();
      worker = null;
    }
    redrawBothCanvases();
  }

  function clearErrorState() {
    workerErrorMsg = null;
    errorBar.classList.add('hidden');
    errorBar.classList.remove('flex');
    errorText.textContent = '';
  }

  function getActiveReBounds(): [number, number] {
    const cfg = CASE_CONFIGS[kind];
    return regime === 'laminar'
      ? [cfg.laminarMinRe, cfg.laminarMaxRe]
      : [cfg.turbulentMinRe, cfg.turbulentMaxRe];
  }

  function defaultProbeForKind(k: ActiveCaseKind): number {
    if (k === 'cavity') return 0.5;
    if (k === 'bfs') return 2.5;
    return 6.4;
  }

  function getCurrentSweepGroupPoints(): FdmStepSweepPoint[] {
    if (kind === 'cavity') return [];
    const out: FdmStepSweepPoint[] = [];
    for (const pt of sweepPointCache.values()) {
      if (
        pt.kind === kind &&
        pt.regime === regime &&
        pt.reynolds === Math.round(reynolds) &&
        pt.topBc === topBc
      ) {
        out.push(pt);
      }
    }
    return out;
  }

  function rebuildReSliderAndMarks() {
    const cfg = CASE_CONFIGS[kind];
    const [minRe, maxRe] = getActiveReBounds();
    reynolds = Math.max(minRe, Math.min(maxRe, Math.round(reynolds)));

    reSlider.min = String(minRe);
    reSlider.max = String(maxRe);
    reSlider.step = maxRe >= 3000 ? '25' : '10';
    reSlider.value = String(reynolds);

    reInput.min = String(minRe);
    reInput.max = String(maxRe);
    reInput.value = String(reynolds);

    reMinLabel.textContent = `Re ${minRe}`;
    reMaxLabel.textContent = `Re ${maxRe.toLocaleString('en-US')}`;

    const marks = regime === 'laminar' ? cfg.benchmarkMarksLaminar : cfg.benchmarkMarksTurbulent;
    reMarksRow.innerHTML = '';
    for (const m of marks) {
      const b = document.createElement('button');
      b.type = 'button';
      const isCurrent = Math.abs(reynolds - m) <= 5;
      b.className = isCurrent
        ? 'border border-[var(--accent-strong)] bg-[var(--accent-strong)] px-2 py-0.5 font-mono text-[9.5px] font-semibold text-[var(--accent-contrast)] transition cursor-pointer'
        : 'border border-[var(--border)] bg-[var(--bg)] px-2 py-0.5 font-mono text-[9.5px] text-[var(--fg-muted)] hover:border-[var(--border-strong)] hover:text-[var(--fg)] transition cursor-pointer';
      b.textContent = `Re ${m}`;
      b.addEventListener('click', () => {
        stopSweep();
        reynolds = m;
        activePresetId = null;
        rebuildReSliderAndMarks();
        syncButtonsUI();
        dispatchSolve('full');
      });
      reMarksRow.appendChild(b);
    }
  }

  function syncProbeUI() {
    const lx = payload?.lx ?? (kind === 'cavity' ? 1.0 : kind === 'bfs' ? 30.0 : 20.0);
    const xStep = kind === 'ffs' ? (payload?.ffsMetrics?.xStep ?? 6.0) : 0.0;
    probeSlider.min = '0';
    probeSlider.max = lx.toFixed(2);
    probeSlider.step = (lx / 200).toFixed(4);
    const px = probeX ?? defaultProbeForKind(kind);
    probeSlider.value = px.toFixed(3);

    const rel = px - xStep;
    const label =
      kind === 'cavity'
        ? `x/L = ${rel.toFixed(2)}`
        : kind === 'ffs'
          ? `(x−x_s)/H = ${rel >= 0 ? '+' : ''}${rel.toFixed(2)}`
          : `x/H = ${rel.toFixed(2)}`;
    probeValEl.textContent = label;
    probeReadout.textContent = label;
  }

  function syncButtonsUI() {
    const isStep = kind === 'bfs' || kind === 'ffs';
    if (!isStep && chartTab === 'sweep') {
      chartTab = 'cf';
    }

    geomNoteEl.textContent = formatCaseGeometryNote(kind, stepHeight, topBc);
    stepControlsWrap.classList.toggle('hidden', !isStep);
    stepPhysicsBar.classList.toggle('hidden', !isStep);
    tabSweepBtn.classList.toggle('hidden', !isStep);

    if (isStep) {
      const ratio = 1.0 / (1.0 - stepHeight);
      const ratioSym = kind === 'bfs' ? 'ER' : 'CR';
      stepHSlider.value = stepHeight.toFixed(2);
      stepHValEl.textContent = `h/H = ${stepHeight.toFixed(2)}`;
      stepRatioValEl.textContent = `${ratioSym} = H/(H−h) = ${ratio.toFixed(2)}`;
      topBcNoteEl.textContent =
        topBc === 'slip'
          ? 'v = 0, ∂u/∂y = 0 · half-Poiseuille inlet'
          : 'u = v = 0 · full Poiseuille inlet';
    }

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-case]').forEach((btn) => {
      const active = btn.dataset.fdmCase === kind;
      setToggleAppearance(btn, active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-topbc]').forEach((btn) => {
      const active = btn.dataset.fdmTopbc === topBc;
      setToggleAppearance(btn, active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-h-mark]').forEach((btn) => {
      const hMark = Number(btn.dataset.fdmHMark);
      const active = Math.abs(hMark - stepHeight) < 0.005;
      btn.classList.toggle('font-semibold', active);
      btn.classList.toggle('text-[#c85a2b]', active);
      btn.classList.toggle('dark:text-[#e88d55]', active);
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-regime]').forEach((btn) => {
      const active = btn.dataset.fdmRegime === regime;
      setToggleAppearance(btn, active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-field]').forEach((btn) => {
      const f = btn.dataset.fdmField as ScalarFieldMode;
      setToggleAppearance(btn, f === fieldMode);
      if (f === 'nu_ratio') {
        btn.classList.toggle('opacity-45', regime === 'laminar');
      }
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-tab]').forEach((btn) => {
      const active = btn.dataset.fdmTab === chartTab;
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
      setToggleAppearance(btn, active);
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-preset]').forEach((btn) => {
      setToggleAppearance(btn, btn.dataset.fdmPreset === activePresetId);
    });

    setToggleAppearance(btnStream, showStreamlines);
    setToggleAppearance(btnParticles, showParticles);

    btnZoom.classList.toggle('hidden', kind === 'cavity');
    btnZoom.textContent = zoomFocus ? (kind === 'bfs' ? 'Full 30H' : 'Full 20H') : 'Step Focus';
    setToggleAppearance(btnZoom, !zoomFocus);

    const showUpperBtn =
      isStep &&
      ((chartTab === 'cf' && topBc !== 'slip') || chartTab === 'cp');
    btnUpperWall.classList.toggle('hidden', !showUpperBtn);
    setToggleAppearance(btnUpperWall, showUpperWall);

    const showCavAxisBtn = chartTab === 'validation' && kind === 'cavity';
    btnCavAxis.classList.toggle('hidden', !showCavAxisBtn);
    btnCavAxis.textContent = cavityValAxis === 'u' ? 'Show v(x)' : 'Show u(y)';
    setToggleAppearance(btnCavAxis, cavityValAxis === 'v');

    const showCompareBtn = regime === 'turbulent' && chartTab !== 'sweep';
    btnCompare.classList.toggle('hidden', !showCompareBtn);
    setToggleAppearance(btnCompare, compareLaminar);

    const onSweepTab = isStep && chartTab === 'sweep';
    const ptsCount = getCurrentSweepGroupPoints().length;
    sweepCountEl.textContent = `${ptsCount} pt${ptsCount === 1 ? '' : 's'}`;
    sweepCountEl.classList.toggle('hidden', !onSweepTab);
    btnRunSweep.classList.toggle('hidden', !isStep);
    btnRunSweep.textContent = sweepRunning
      ? `Stop (${sweepQueue.length + 1} left)`
      : 'Run Sweep 0.20–0.60';
    btnClearSweep.classList.toggle('hidden', !onSweepTab || ptsCount === 0);
    probeReadout.classList.toggle('hidden', onSweepTab);

    regimeBadge.textContent =
      isStep && topBc === 'slip'
        ? regime === 'laminar'
          ? 'LAMINAR · FREE-SLIP'
          : 'TURB (ν_t) · FREE-SLIP'
        : regime === 'laminar'
          ? 'LAMINAR 2D'
          : 'TURBULENT (ν_t)';
    regimeBadge.className =
      regime === 'laminar'
        ? 'border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] text-[#3e5c76] dark:text-[#748cab]'
        : 'border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] text-[#c85a2b] dark:text-[#e88d55]';

    const val = evaluateDomainValidity(kind, regime, reynolds, stepHeight, topBc);
    validityDot.className =
      val.level === 'ok'
        ? 'h-2 w-2 shrink-0 bg-[#65c18c]'
        : 'h-2 w-2 shrink-0 bg-[#e88d55]';
    validityText.textContent = val.message;
  }

  function updateTelemetryKPIs(isCachedHit = false) {
    if (!payload) return;

    diagMeshEl.textContent = `${payload.nx} × ${payload.ny}`;
    diagStepsEl.textContent = `${payload.steps}`;
    diagResEl.textContent = payload.residualLinf.toExponential(1);
    diagDivEl.textContent = payload.maxDiv.toExponential(1);
    timingEl.textContent = isCachedHit
      ? `0 ms (cached · ${payload.nx}×${payload.ny})`
      : `${Math.round(payload.wallTimeMs)} ms · ${payload.nx}×${payload.ny}`;

    if (payload.kind === 'cavity' && payload.cavityMetrics) {
      const m = payload.cavityMetrics;
      kpiLabels[0].textContent = 'Vortex Core (x, y)';
      kpiVals[0].textContent = `(${m.vortex.x.toFixed(3)}, ${m.vortex.y.toFixed(3)})`;

      kpiLabels[1].textContent = 'Streamfunction ψ_min';
      kpiVals[1].textContent = m.vortex.psiMin.toFixed(5);

      kpiLabels[2].textContent = 'Lid Cf (x = 0.5)';
      kpiVals[2].textContent = m.lidBL.cf.toFixed(4);

      kpiLabels[3].textContent = 'Bottom BL δ₉₉';
      kpiVals[3].textContent = `${m.bottomBL.delta99.toFixed(3)} L`;

      kpiLabels[4].textContent = m.ghiaRefRe ? `RMSE vs Ghia Re${m.ghiaRefRe}` : 'Ghia Benchmark';
      kpiVals[4].textContent =
        m.ghiaRmseU !== null && payload.regime === 'laminar'
          ? `${(m.ghiaRmseU * 100).toFixed(2)}% U_lid`
          : payload.regime === 'turbulent'
            ? 'Qual. ν_t'
            : 'Interp. Re';

      kpiLabels[5].textContent = 'Viscosity max(ν_eff/ν)';
      kpiVals[5].textContent = `${payload.nuRatioMax.toFixed(2)}×`;
    } else if (payload.kind === 'bfs' && payload.bfsMetrics) {
      const m = payload.bfsMetrics;
      kpiLabels[0].textContent = 'Primary Bubble x₁ / h';
      kpiVals[0].textContent = m.x1OverStep !== null ? `${m.x1OverStep.toFixed(2)} h` : '—';

      if (payload.regime === 'laminar' && m.erturkRef !== null) {
        kpiLabels[1].textContent = 'Erturk (2008) Ref';
        kpiVals[1].textContent = `${m.erturkRef.toFixed(2)} h`;
      } else {
        kpiLabels[1].textContent = 'Reattachment x₁ / H';
        kpiVals[1].textContent = m.x1OverH !== null ? `${m.x1OverH.toFixed(2)} H` : '—';
      }

      kpiLabels[2].textContent = 'Upper Bubble [x₂, x₃]/H';
      kpiVals[2].textContent =
        payload.topBc === 'slip'
          ? 'None (free-slip)'
          : m.x2OverH !== null && m.x3OverH !== null
            ? `[${m.x2OverH.toFixed(2)}, ${m.x3OverH.toFixed(2)}]`
            : 'Attached';

      kpiLabels[3].textContent = 'Mass Conservation Err';
      kpiVals[3].textContent = `${(m.massErrorRel * 100).toExponential(1)}%`;

      kpiLabels[4].textContent =
        payload.topBc === 'slip' ? 'Outlet Half-Pois RMSE' : 'Outlet Poiseuille RMSE';
      kpiVals[4].textContent = m.outletPoiseuilleRmse.toFixed(4);

      if (payload.regime === 'turbulent') {
        kpiLabels[5].textContent = 'Viscosity max(ν_eff/ν)';
        kpiVals[5].textContent = `${payload.nuRatioMax.toFixed(2)}×`;
      } else {
        kpiLabels[5].textContent = 'Pressure Drop Δp';
        kpiVals[5].textContent = m.pressureDrop.toFixed(3);
      }
    } else if (payload.kind === 'ffs' && payload.ffsMetrics) {
      const m = payload.ffsMetrics;
      kpiLabels[0].textContent = 'Upstream Sep. x_sep / h';
      kpiVals[0].textContent =
        m.xSepUpstreamOverStep !== null ? `${m.xSepUpstreamOverStep.toFixed(2)} h` : 'None (low h)';

      kpiLabels[1].textContent = 'Step-Top Bubble x_top / h';
      kpiVals[1].textContent =
        m.xReattachTopOverStep !== null ? `${m.xReattachTopOverStep.toFixed(2)} h` : 'Attached';

      kpiLabels[2].textContent = 'Δp · Peak u_max';
      kpiVals[2].textContent = `${m.pressureDrop.toFixed(2)} · ${m.uMax.toFixed(2)}`;

      kpiLabels[3].textContent = 'Mass Conservation Err';
      kpiVals[3].textContent = `${(m.massErrorRel * 100).toExponential(1)}%`;

      kpiLabels[4].textContent =
        payload.topBc === 'slip' ? 'Outlet Half-Pois RMSE' : 'Outlet Poiseuille RMSE';
      kpiVals[4].textContent = m.outletPoiseuilleRmse.toFixed(4);

      kpiLabels[5].textContent =
        payload.regime === 'turbulent' ? 'Viscosity max(ν_eff/ν)' : 'Step-Face Reatt. y / h';
      kpiVals[5].textContent =
        payload.regime === 'turbulent'
          ? `${payload.nuRatioMax.toFixed(2)}×`
          : m.yReattachStepOverStep !== null
            ? `${m.yReattachStepOverStep.toFixed(2)} h`
            : '—';
    }
  }

  function redrawBothCanvases() {
    vpXf = drawFdmViewport(vpCanvas!, payload, particles, {
      fieldMode,
      showStreamlines,
      showParticles,
      zoomFocus,
      probeX,
      errorMessage: workerErrorMsg,
    });
    const sweepPts = getCurrentSweepGroupPoints();
    const activeKey = makeFullCacheKey(kind, regime, reynolds, topBc, stepHeight);
    const bcLabel = topBc === 'slip' ? 'free-slip' : 'no-slip';
    const ctxLbl = `${sweepPts.length} pt${sweepPts.length === 1 ? '' : 's'} · Re=${Math.round(reynolds)} · ${bcLabel} · ${regime}`;
    chXf = drawFdmChart(chCanvas!, payload, {
      tab: chartTab,
      showUpperWall,
      cavityValAxis,
      zoomFocus,
      probeX,
      laminarComparison: regime === 'turbulent' && compareLaminar ? laminarComparison : null,
      sweepPoints: sweepPts,
      activeSweepKey: activeKey,
      sweepContextLabel: ctxLbl,
    });
  }

  function ensureWorker(): Worker | null {
    if (worker) return worker;
    try {
      const w = new Worker(new URL('../lib/fdm/fdmWorker.ts', import.meta.url), {
        type: 'module',
      });

      w.onmessage = (ev: MessageEvent<FdmWorkerResponse>) => {
        const msg = ev.data;
        if (!msg || msg.id < activeJobId) return;

        clearWatchdog();

        if (msg.type === 'error') {
          showErrorState('SOLVER ERROR', `Solver failure: ${msg.message}`, false);
          return;
        }

        clearErrorState();
        payload = msg.payload;
        if (probeX === null || probeX > payload.lx) {
          probeX = defaultProbeForKind(kind);
        }

        if (msg.type === 'progress') {
          statusBadge.textContent =
            msg.payload.steps === 0 ? 'COARSE INIT' : `STEP ${msg.payload.steps}`;
        } else if (msg.type === 'done') {
          laminarComparison = msg.laminarComparison ?? null;
          statusBadge.textContent = msg.payload.isPreview
            ? 'LIVE DRAG'
            : msg.payload.converged
              ? 'CONVERGED'
              : 'SETTLED';

          if (!msg.payload.isPreview) {
            const cKey = makeFullCacheKey(
              msg.payload.kind as ActiveCaseKind,
              msg.payload.regime,
              msg.payload.reynolds,
              msg.payload.topBc,
              stepHeight
            );
            if (fullPayloadCache.size >= 60 && !fullPayloadCache.has(cKey)) {
              const oldest = fullPayloadCache.keys().next().value;
              if (oldest !== undefined) fullPayloadCache.delete(oldest);
            }
            fullPayloadCache.set(cKey, {
              payload: msg.payload,
              laminarComparison: msg.laminarComparison ?? null,
            });
            const pt = extractSweepPoint(cKey, msg.payload, msg.payload.topBc, stepHeight);
            if (pt) {
              sweepPointCache.set(cKey, pt);
            }
          }
        }

        syncProbeUI();
        syncButtonsUI();
        updateTelemetryKPIs(false);
        redrawBothCanvases();

        if (msg.type === 'done' && !msg.payload.isPreview && sweepRunning) {
          window.setTimeout(() => drainSweepQueue(), 18);
        }
      };

      w.onerror = (ev: ErrorEvent) => {
        ev.preventDefault();
        const detail = ev.message
          ? `${ev.message}`
          : 'Failed to load or execute the FDM Web Worker module (check server connection and retry).';
        showErrorState('WORKER ERROR', detail, true);
      };

      w.onmessageerror = () => {
        showErrorState(
          'WORKER ERROR',
          'Failed to deserialize message from FDM Web Worker.',
          true
        );
      };

      worker = w;
      return w;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      showErrorState('WORKER ERROR', `Unable to initialize Web Worker: ${msg}`, true);
      return null;
    }
  }

  function dispatchSolve(mode: 'drag' | 'full', bypassCache = false) {
    clearErrorState();

    // Instant in-memory cache hit for previously solved full configurations
    if (mode === 'full' && !bypassCache) {
      const cKey = makeFullCacheKey(kind, regime, reynolds, topBc, stepHeight);
      const cached = fullPayloadCache.get(cKey);
      const needsMissingLam =
        regime === 'turbulent' && compareLaminar && cached?.laminarComparison === null;
      if (cached && !needsMissingLam) {
        if (activeJobId > 0 && worker) {
          worker.postMessage({ type: 'cancel', id: activeJobId } satisfies FdmWorkerRequest);
        }
        activeJobId = nextJobId++;
        clearWatchdog();
        payload = cached.payload;
        laminarComparison = cached.laminarComparison;
        if (probeX === null || probeX > payload.lx) {
          probeX = defaultProbeForKind(kind);
        }
        const pt = extractSweepPoint(cKey, payload, payload.topBc, stepHeight);
        if (pt) sweepPointCache.set(cKey, pt);

        statusBadge.textContent = 'CACHED';
        syncProbeUI();
        syncButtonsUI();
        updateTelemetryKPIs(true);
        redrawBothCanvases();

        if (sweepRunning) {
          window.setTimeout(() => drainSweepQueue(), 24);
        }
        return;
      }
    }

    const w = ensureWorker();
    if (!w) return;

    if (activeJobId > 0) {
      w.postMessage({ type: 'cancel', id: activeJobId } satisfies FdmWorkerRequest);
    }
    const id = nextJobId++;
    activeJobId = id;
    if (mode === 'full') {
      laminarComparison = null;
    }

    statusBadge.textContent = mode === 'drag' ? 'PREVIEW…' : 'SOLVING…';
    clearWatchdog();
    watchdogTimer = window.setTimeout(() => {
      if (activeJobId === id && payload === null) {
        showErrorState(
          'WORKER TIMEOUT',
          'Solver Web Worker did not respond within 10s (network or chunk load may have failed). Click Retry Solver.',
          true
        );
      }
    }, 10000);

    w.postMessage({
      type: 'solve',
      id,
      kind,
      reynolds,
      regime,
      mode,
      stepHeight,
      topBc,
      compareLaminar: regime === 'turbulent' && compareLaminar,
    } satisfies FdmWorkerRequest);
  }

  function stopSweep() {
    if (!sweepRunning && sweepQueue.length === 0) return;
    sweepRunning = false;
    sweepQueue = [];
  }

  function drainSweepQueue() {
    if (!sweepRunning) return;
    if (sweepQueue.length === 0) {
      sweepRunning = false;
      syncButtonsUI();
      redrawBothCanvases();
      return;
    }
    const nextH = sweepQueue.shift()!;
    stepHeight = snapStepHeight(nextH);
    activePresetId = null;
    syncButtonsUI();
    dispatchSolve('full');
  }

  // =========================================================================
  // UI Event Listeners
  // =========================================================================
  btnRetry.addEventListener('click', () => {
    if (worker) {
      worker.terminate();
      worker = null;
    }
    dispatchSolve('full', true);
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-case]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextKind = btn.dataset.fdmCase as ActiveCaseKind;
      if (nextKind === kind) return;
      stopSweep();
      kind = nextKind;
      const cfg = CASE_CONFIGS[kind];
      reynolds = regime === 'laminar' ? cfg.defaultLaminarRe : cfg.defaultTurbulentRe;
      probeX = defaultProbeForKind(kind);
      zoomFocus = true;
      activePresetId = null;
      rebuildReSliderAndMarks();
      syncButtonsUI();
      syncProbeUI();
      dispatchSolve('full');
    });
  });

  stepHSlider.addEventListener('input', () => {
    stopSweep();
    stepHeight = snapStepHeight(Number(stepHSlider.value));
    activePresetId = null;
    syncButtonsUI();
    if (dragTimer !== null) window.clearTimeout(dragTimer);
    dragTimer = window.setTimeout(() => {
      dispatchSolve('drag');
    }, 28);
  });

  stepHSlider.addEventListener('change', () => {
    if (dragTimer !== null) {
      window.clearTimeout(dragTimer);
      dragTimer = null;
    }
    stopSweep();
    stepHeight = snapStepHeight(Number(stepHSlider.value));
    activePresetId = null;
    syncButtonsUI();
    dispatchSolve('full');
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-h-mark]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetH = snapStepHeight(Number(btn.dataset.fdmHMark));
      if (Math.abs(targetH - stepHeight) < 1e-4) return;
      stopSweep();
      stepHeight = targetH;
      activePresetId = null;
      syncButtonsUI();
      dispatchSolve('full');
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-topbc]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextBc = btn.dataset.fdmTopbc as TopBoundaryKind;
      if (nextBc === topBc) return;
      stopSweep();
      topBc = nextBc;
      activePresetId = null;
      syncButtonsUI();
      dispatchSolve('full');
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-regime]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextReg = btn.dataset.fdmRegime as FlowRegime;
      if (nextReg === regime) return;
      stopSweep();
      regime = nextReg;
      const [minR, maxR] = getActiveReBounds();
      if (reynolds < minR || reynolds > maxR) {
        reynolds =
          regime === 'laminar'
            ? CASE_CONFIGS[kind].defaultLaminarRe
            : CASE_CONFIGS[kind].defaultTurbulentRe;
      }
      if (regime === 'laminar' && fieldMode === 'nu_ratio') {
        fieldMode = 'speed';
      }
      activePresetId = null;
      rebuildReSliderAndMarks();
      syncButtonsUI();
      dispatchSolve('full');
    });
  });

  reSlider.addEventListener('input', () => {
    stopSweep();
    reynolds = Number(reSlider.value);
    reInput.value = String(reynolds);
    activePresetId = null;
    syncButtonsUI();
    if (dragTimer !== null) window.clearTimeout(dragTimer);
    dragTimer = window.setTimeout(() => {
      dispatchSolve('drag');
    }, 28);
  });

  reSlider.addEventListener('change', () => {
    if (dragTimer !== null) {
      window.clearTimeout(dragTimer);
      dragTimer = null;
    }
    stopSweep();
    reynolds = Number(reSlider.value);
    reInput.value = String(reynolds);
    rebuildReSliderAndMarks();
    syncButtonsUI();
    dispatchSolve('full');
  });

  reInput.addEventListener('change', () => {
    stopSweep();
    const [minR, maxR] = getActiveReBounds();
    const parsed = Number(reInput.value);
    if (Number.isFinite(parsed)) {
      reynolds = Math.max(minR, Math.min(maxR, Math.round(parsed)));
    }
    activePresetId = null;
    rebuildReSliderAndMarks();
    syncButtonsUI();
    dispatchSolve('full');
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const pid = btn.dataset.fdmPreset;
      const preset = FDM_PRESETS.find((p) => p.id === pid);
      if (!preset) return;
      stopSweep();
      activePresetId = preset.id;
      kind = preset.kind as ActiveCaseKind;
      regime = preset.regime;
      reynolds = preset.reynolds;
      if (preset.stepHeight !== undefined) stepHeight = snapStepHeight(preset.stepHeight);
      if (preset.topBc !== undefined) topBc = preset.topBc;
      if (regime === 'laminar' && fieldMode === 'nu_ratio') fieldMode = 'speed';
      probeX = defaultProbeForKind(kind);
      rebuildReSliderAndMarks();
      syncButtonsUI();
      syncProbeUI();
      dispatchSolve('full');
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-field]').forEach((btn) => {
    btn.addEventListener('click', () => {
      fieldMode = btn.dataset.fdmField as ScalarFieldMode;
      syncButtonsUI();
      redrawBothCanvases();
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      chartTab = btn.dataset.fdmTab as FdmChartTab;
      syncButtonsUI();
      redrawBothCanvases();
    });
  });

  btnRunSweep.addEventListener('click', () => {
    if (kind === 'cavity') return;
    if (sweepRunning) {
      stopSweep();
      syncButtonsUI();
      return;
    }
    chartTab = 'sweep';
    sweepRunning = true;
    sweepQueue = [...DEFAULT_SWEEP_HEIGHTS];
    syncButtonsUI();
    drainSweepQueue();
  });

  btnClearSweep.addEventListener('click', () => {
    stopSweep();
    for (const [k, pt] of sweepPointCache.entries()) {
      if (
        pt.kind === kind &&
        pt.regime === regime &&
        pt.reynolds === Math.round(reynolds) &&
        pt.topBc === topBc
      ) {
        sweepPointCache.delete(k);
      }
    }
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnStream.addEventListener('click', () => {
    showStreamlines = !showStreamlines;
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnParticles.addEventListener('click', () => {
    showParticles = !showParticles;
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnZoom.addEventListener('click', () => {
    zoomFocus = !zoomFocus;
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnUpperWall.addEventListener('click', () => {
    showUpperWall = !showUpperWall;
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnCavAxis.addEventListener('click', () => {
    cavityValAxis = cavityValAxis === 'u' ? 'v' : 'u';
    syncButtonsUI();
    redrawBothCanvases();
  });

  btnCompare.addEventListener('click', () => {
    compareLaminar = !compareLaminar;
    syncButtonsUI();
    if (compareLaminar && regime === 'turbulent' && !laminarComparison) {
      dispatchSolve('full', true);
    } else {
      redrawBothCanvases();
    }
  });

  probeSlider.addEventListener('input', () => {
    probeX = Number(probeSlider.value);
    syncProbeUI();
    redrawBothCanvases();
  });

  // Pointer probe synchronization on Viewport 01 & Viewport 02 (+ click-to-jump on Step Sweep)
  const bindViewportProbe = (canvas: HTMLCanvasElement) => {
    let dragging = false;
    const updateFromEvent = (e: PointerEvent) => {
      if (!vpXf) return;
      const rect = canvas.getBoundingClientRect();
      const xVal = vpXf.fromPxX(e.clientX - rect.left);
      probeX = xVal;
      syncProbeUI();
      if (!showParticles) redrawBothCanvases();
      else {
        const sweepPts = getCurrentSweepGroupPoints();
        const activeKey = makeFullCacheKey(kind, regime, reynolds, topBc, stepHeight);
        const bcLabel = topBc === 'slip' ? 'free-slip' : 'no-slip';
        chXf = drawFdmChart(chCanvas, payload, {
          tab: chartTab,
          showUpperWall,
          cavityValAxis,
          zoomFocus,
          probeX,
          laminarComparison: regime === 'turbulent' && compareLaminar ? laminarComparison : null,
          sweepPoints: sweepPts,
          activeSweepKey: activeKey,
          sweepContextLabel: `${sweepPts.length} pt${sweepPts.length === 1 ? '' : 's'} · Re=${Math.round(reynolds)} · ${bcLabel} · ${regime}`,
        });
      }
    };

    canvas.addEventListener('pointerdown', (e) => {
      dragging = true;
      updateFromEvent(e);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (dragging || e.pointerType === 'mouse') {
        updateFromEvent(e);
      }
    });
    window.addEventListener('pointerup', () => {
      dragging = false;
    });
  };

  const bindChartInteraction = (canvas: HTMLCanvasElement) => {
    let dragging = false;
    const updateSpatialProbe = (e: PointerEvent) => {
      if (!chXf || !chXf.isSpatialX) return;
      const rect = canvas.getBoundingClientRect();
      probeX = chXf.fromPxX(e.clientX - rect.left);
      syncProbeUI();
      redrawBothCanvases();
    };

    canvas.addEventListener('pointerdown', (e) => {
      if (chXf?.isStepSweepX && (kind === 'bfs' || kind === 'ffs')) {
        const rect = canvas.getBoundingClientRect();
        const hClicked = snapStepHeight(chXf.fromPxX(e.clientX - rect.left));
        if (Math.abs(hClicked - stepHeight) > 1e-4) {
          stopSweep();
          stepHeight = hClicked;
          activePresetId = null;
          syncButtonsUI();
          dispatchSolve('full');
        }
        return;
      }
      dragging = true;
      updateSpatialProbe(e);
    });
    canvas.addEventListener('pointermove', (e) => {
      if ((dragging || e.pointerType === 'mouse') && chXf?.isSpatialX) {
        updateSpatialProbe(e);
      }
    });
    window.addEventListener('pointerup', () => {
      dragging = false;
    });
  };

  bindViewportProbe(vpCanvas);
  bindChartInteraction(chCanvas);

  // 60 FPS Live Particle Advection Loop (pauses when off-screen or particles disabled)
  let isVisible = true;
  let rafId: number | null = null;
  let lastNow = performance.now();

  const visObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  visObserver.observe(root);

  const animate = (now: number) => {
    rafId = requestAnimationFrame(animate);
    const dt = Math.min(0.05, (now - lastNow) / 1000);
    lastNow = now;
    if (!isVisible || document.hidden || !showParticles || !payload) return;
    stepParticles(particles, payload, dt, zoomFocus);
    vpXf = drawFdmViewport(vpCanvas, payload, particles, {
      fieldMode,
      showStreamlines,
      showParticles,
      zoomFocus,
      probeX,
      errorMessage: workerErrorMsg,
    });
  };
  rafId = requestAnimationFrame(animate);

  // Dark / Light theme & window resize observers
  const themeObserver = new MutationObserver(() => redrawBothCanvases());
  themeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['class'],
  });
  window.addEventListener('resize', redrawBothCanvases, { passive: true });

  document.addEventListener(
    'astro:before-swap',
    () => {
      clearWatchdog();
      if (dragTimer !== null) window.clearTimeout(dragTimer);
      if (rafId !== null) cancelAnimationFrame(rafId);
      visObserver.disconnect();
      themeObserver.disconnect();
      worker?.terminate();
      worker = null;
    },
    { once: true }
  );

  // Initial Boot
  rebuildReSliderAndMarks();
  syncButtonsUI();
  syncProbeUI();
  redrawBothCanvases();
  dispatchSolve('full');
}

document.addEventListener('astro:page-load', initFdmLab);
if (document.readyState !== 'loading') {
  initFdmLab();
}
