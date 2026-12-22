/**
 * Interactive Controller for the Live 2D Internal & Separated Flows Lab
 * (Lid-Driven Cavity · Backward-Facing Step · Forward-Facing Step).
 *
 * Execution strategy:
 *   - Slider drag (`input`, ~28 ms debounce): dispatches fast warm-started `mode: 'drag'`
 *     solve to the dedicated Web Worker (`fdmWorker.ts`) with latest-wins cancellation.
 *   - Slider release (`change`), geometry/regime switch, or preset click: dispatches
 *     benchmark-resolution `mode: 'full'` solve with live progressive `progress` frames
 *     every ~65 ms and optional Laminar reference overlay when Turbulent is active.
 */

import {
  CASE_CONFIGS,
  FDM_PRESETS,
  evaluateDomainValidity,
  type FdmDiagnosticsPayload,
  type FlowRegime,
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

  // Worker & Job Management
  let nextJobId = 1;
  let activeJobId = 0;
  let dragTimer: number | null = null;

  const worker = new Worker(new URL('../lib/fdm/fdmWorker.ts', import.meta.url), {
    type: 'module',
  });

  // UI Element References
  const statusBadge = document.getElementById('fdm-status-badge')!;
  const regimeBadge = document.getElementById('fdm-regime-badge')!;
  const timingEl = document.getElementById('fdm-timing-readout')!;
  const probeReadout = document.getElementById('fdm-probe-readout')!;
  const validityDot = document.getElementById('fdm-validity-dot')!;
  const validityText = document.getElementById('fdm-validity-text')!;
  const geomNoteEl = document.getElementById('fdm-geom-note')!;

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

  function getActiveReBounds(): [number, number] {
    const cfg = CASE_CONFIGS[kind];
    return regime === 'laminar'
      ? [cfg.laminarMinRe, cfg.laminarMaxRe]
      : [cfg.turbulentMinRe, cfg.turbulentMaxRe];
  }

  function defaultProbeForKind(k: ActiveCaseKind, _lxVal?: number): number {
    if (k === 'cavity') return 0.5;
    if (k === 'bfs') return 2.5;
    return 6.4;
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
    geomNoteEl.textContent = cfg.geometryNote;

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
    const px = probeX ?? defaultProbeForKind(kind, lx);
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
    root!.querySelectorAll<HTMLButtonElement>('[data-fdm-case]').forEach((btn) => {
      const active = btn.dataset.fdmCase === kind;
      setToggleAppearance(btn, active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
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

    const showUpperBtn = (chartTab === 'cf' || chartTab === 'cp') && kind !== 'cavity';
    btnUpperWall.classList.toggle('hidden', !showUpperBtn);
    setToggleAppearance(btnUpperWall, showUpperWall);

    const showCavAxisBtn = chartTab === 'validation' && kind === 'cavity';
    btnCavAxis.classList.toggle('hidden', !showCavAxisBtn);
    btnCavAxis.textContent = cavityValAxis === 'u' ? 'Show v(x)' : 'Show u(y)';
    setToggleAppearance(btnCavAxis, cavityValAxis === 'v');

    btnCompare.classList.toggle('hidden', regime !== 'turbulent');
    setToggleAppearance(btnCompare, compareLaminar);

    regimeBadge.textContent = regime === 'laminar' ? 'LAMINAR 2D' : 'TURBULENT (ν_t)';
    regimeBadge.className =
      regime === 'laminar'
        ? 'border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] text-[#3e5c76] dark:text-[#748cab]'
        : 'border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] text-[#c85a2b] dark:text-[#e88d55]';

    const val = evaluateDomainValidity(kind, regime, reynolds);
    validityDot.className =
      val.level === 'ok'
        ? 'h-2 w-2 shrink-0 bg-[#65c18c]'
        : 'h-2 w-2 shrink-0 bg-[#e88d55]';
    validityText.textContent = val.message;
  }

  function updateTelemetryKPIs() {
    if (!payload) return;

    diagMeshEl.textContent = `${payload.nx} × ${payload.ny}`;
    diagStepsEl.textContent = `${payload.steps}`;
    diagResEl.textContent = payload.residualLinf.toExponential(1);
    diagDivEl.textContent = payload.maxDiv.toExponential(1);
    timingEl.textContent = `${Math.round(payload.wallTimeMs)} ms · ${payload.nx}×${payload.ny}`;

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

      kpiLabels[1].textContent = payload.regime === 'laminar' ? 'Erturk (2008) Ref' : 'Turb. Exp. Ref';
      kpiVals[1].textContent =
        payload.regime === 'laminar'
          ? m.erturkRef !== null
            ? `${m.erturkRef.toFixed(2)} h`
            : 'Re > 800'
          : '6.2 – 7.5 h';

      kpiLabels[2].textContent = 'Upper Bubble [x₂, x₃]/H';
      kpiVals[2].textContent =
        m.x2OverH !== null && m.x3OverH !== null
          ? `[${m.x2OverH.toFixed(2)}, ${m.x3OverH.toFixed(2)}]`
          : 'Attached';

      kpiLabels[3].textContent = 'Mass Conservation Err';
      kpiVals[3].textContent = `${(m.massErrorRel * 100).toExponential(1)}%`;

      kpiLabels[4].textContent = 'Outlet Poiseuille RMSE';
      kpiVals[4].textContent = m.outletPoiseuilleRmse.toFixed(4);

      kpiLabels[5].textContent = 'Viscosity max(ν_eff/ν)';
      kpiVals[5].textContent = `${payload.nuRatioMax.toFixed(2)}×`;
    } else if (payload.kind === 'ffs' && payload.ffsMetrics) {
      const m = payload.ffsMetrics;
      kpiLabels[0].textContent = 'Upstream Sep. x_sep / h';
      kpiVals[0].textContent =
        m.xSepUpstreamOverStep !== null ? `${m.xSepUpstreamOverStep.toFixed(2)} h` : '—';

      kpiLabels[1].textContent = 'Step-Face Reatt. y / h';
      kpiVals[1].textContent =
        m.yReattachStepOverStep !== null ? `${m.yReattachStepOverStep.toFixed(2)} h` : '—';

      kpiLabels[2].textContent = 'Step-Top Bubble x_top / h';
      kpiVals[2].textContent =
        m.xReattachTopOverStep !== null ? `${m.xReattachTopOverStep.toFixed(2)} h` : 'Attached';

      kpiLabels[3].textContent = 'Mass Conservation Err';
      kpiVals[3].textContent = `${(m.massErrorRel * 100).toExponential(1)}%`;

      kpiLabels[4].textContent = 'Outlet Poiseuille RMSE';
      kpiVals[4].textContent = m.outletPoiseuilleRmse.toFixed(4);

      kpiLabels[5].textContent = 'Viscosity max(ν_eff/ν)';
      kpiVals[5].textContent = `${payload.nuRatioMax.toFixed(2)}×`;
    }
  }

  function redrawBothCanvases() {
    vpXf = drawFdmViewport(vpCanvas!, payload, particles, {
      fieldMode,
      showStreamlines,
      showParticles,
      zoomFocus,
      probeX,
    });
    chXf = drawFdmChart(chCanvas!, payload, {
      tab: chartTab,
      showUpperWall,
      cavityValAxis,
      zoomFocus,
      probeX,
      laminarComparison: regime === 'turbulent' && compareLaminar ? laminarComparison : null,
    });
  }

  function dispatchSolve(mode: 'drag' | 'full') {
    if (activeJobId > 0) {
      worker.postMessage({ type: 'cancel', id: activeJobId } satisfies FdmWorkerRequest);
    }
    const id = nextJobId++;
    activeJobId = id;
    if (mode === 'full') {
      laminarComparison = null;
    }

    statusBadge.textContent = mode === 'drag' ? 'PREVIEW…' : 'SOLVING…';
    worker.postMessage({
      type: 'solve',
      id,
      kind,
      reynolds,
      regime,
      mode,
      compareLaminar: regime === 'turbulent' && compareLaminar,
    } satisfies FdmWorkerRequest);
  }

  worker.onmessage = (ev: MessageEvent<FdmWorkerResponse>) => {
    const msg = ev.data;
    if (!msg || msg.id < activeJobId) return;

    if (msg.type === 'error') {
      statusBadge.textContent = 'SOLVER WARN';
      return;
    }

    payload = msg.payload;
    if (probeX === null || probeX > payload.lx) {
      probeX = defaultProbeForKind(kind, payload.lx);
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
    }

    syncProbeUI();
    updateTelemetryKPIs();
    redrawBothCanvases();
  };

  // =========================================================================
  // UI Event Listeners
  // =========================================================================
  root.querySelectorAll<HTMLButtonElement>('[data-fdm-case]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextKind = btn.dataset.fdmCase as ActiveCaseKind;
      if (nextKind === kind) return;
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

  root.querySelectorAll<HTMLButtonElement>('[data-fdm-regime]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const nextReg = btn.dataset.fdmRegime as FlowRegime;
      if (nextReg === regime) return;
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
    reynolds = Number(reSlider.value);
    reInput.value = String(reynolds);
    rebuildReSliderAndMarks();
    syncButtonsUI();
    dispatchSolve('full');
  });

  reInput.addEventListener('change', () => {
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
      activePresetId = preset.id;
      kind = preset.kind as ActiveCaseKind;
      regime = preset.regime;
      reynolds = preset.reynolds;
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
      dispatchSolve('full');
    } else {
      redrawBothCanvases();
    }
  });

  probeSlider.addEventListener('input', () => {
    probeX = Number(probeSlider.value);
    syncProbeUI();
    redrawBothCanvases();
  });

  // Pointer probe synchronization on Viewport 01 & Viewport 02
  const bindCanvasProbe = (
    canvas: HTMLCanvasElement,
    mapPxToX: (px: number) => number | null
  ) => {
    let dragging = false;
    const updateFromEvent = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      const px = e.clientX - rect.left;
      const xVal = mapPxToX(px);
      if (xVal !== null) {
        probeX = xVal;
        syncProbeUI();
        if (!showParticles) redrawBothCanvases();
        else if (chCanvas) {
          chXf = drawFdmChart(chCanvas, payload, {
            tab: chartTab,
            showUpperWall,
            cavityValAxis,
            zoomFocus,
            probeX,
            laminarComparison: regime === 'turbulent' && compareLaminar ? laminarComparison : null,
          });
        }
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

  bindCanvasProbe(vpCanvas, (px) => (vpXf ? vpXf.fromPxX(px) : null));
  bindCanvasProbe(chCanvas, (px) => (chXf && chXf.isSpatialX ? chXf.fromPxX(px) : null));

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
      if (rafId !== null) cancelAnimationFrame(rafId);
      visObserver.disconnect();
      themeObserver.disconnect();
      worker.terminate();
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
