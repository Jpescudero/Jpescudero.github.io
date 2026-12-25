/**
 * Interactive Controller for the Live Pyodide BFS / FFS Step-Height & Free-Slip Lab.
 *
 * - Lazily spawns `pyodideStepWorker.ts` only on explicit "Compute" or "Run Sweep".
 * - Caches every solved `(geometry, reynolds, stepHeight, topBc, quality)` tuple in memory.
 * - Accumulates session trend points for the active `(geometry, reynolds, topBc, quality)` group.
 * - Discards stale worker responses via monotonically increasing `requestId`.
 */

import {
  extractTrendPoint,
  makeStepCacheKey,
  type PyodideStage,
  type StepCaseEntry,
  type StepFieldVariable,
  type StepGeometry,
  type StepMeshQuality,
  type StepSolveParams,
  type StepTopBc,
  type StepTrendPoint,
  type StepWorkerRequest,
  type StepWorkerResponse,
} from '@/lib/simulations/stepSweepTypes.ts';
import {
  drawStepFieldViewport,
  drawStepTrendChart,
  drawStepWallCfChart,
} from './step-sweep-charts.ts';

const SWEEP_HEIGHTS = [0.2, 0.3, 0.4, 0.5, 0.6];

const STAGE_PROGRESS: Record<PyodideStage, number> = {
  idle: 0,
  loading_runtime: 20,
  loading_packages: 48,
  loading_solver: 72,
  solving: 88,
  ready: 100,
  cached: 100,
  error: 100,
};

function initStepSweepPyodideLab() {
  const root = document.getElementById('step-py-root');
  if (!root || root.dataset.bound === 'true') return;
  root.dataset.bound = 'true';

  const vpCanvas = document.getElementById('step-py-viewport-canvas') as HTMLCanvasElement | null;
  const trCanvas = document.getElementById('step-py-trend-canvas') as HTMLCanvasElement | null;
  if (!vpCanvas || !trCanvas) return;

  // Interactive parameters (defaults match user specification)
  let geometry: StepGeometry = 'backward_facing_step';
  let stepHeight = 0.5;
  let reynolds = 400;
  let topBc: StepTopBc = 'slip';
  let quality: StepMeshQuality = 'fast';

  let variable: StepFieldVariable = 'speed';
  let showStreamlines = true;
  let zoomFocus = true;
  let rightTab: 'trend' | 'cf' = 'trend';

  // Solver & cache state
  let worker: Worker | null = null;
  let requestCounter = 0;
  let activeRequestId = 0;
  let isBusy = false;
  let sweepQueue: number[] = [];
  let sweepActive = false;

  let pyodideReady = false;
  let pyodideVersion: string | null = null;

  const caseCache = new Map<string, { entry: StepCaseEntry; totalMs: number }>();
  const trendStore = new Map<string, StepTrendPoint>();

  let displayedEntry: StepCaseEntry | null = null;
  let displayedKey: string | null = null;
  let currentStage: PyodideStage = 'idle';

  // DOM References
  const statusBadge = document.getElementById('step-py-status-badge')!;
  const pyBadge = document.getElementById('step-py-runtime-badge')!;
  const progressBar = document.getElementById('step-py-progress-bar')!;
  const progressMsg = document.getElementById('step-py-progress-msg')!;
  const errorBar = document.getElementById('step-py-error-bar')!;
  const errorText = document.getElementById('step-py-error-text')!;

  const hSlider = document.getElementById('step-py-h-slider') as HTMLInputElement;
  const hReadout = document.getElementById('step-py-h-readout')!;
  const ratioReadout = document.getElementById('step-py-ratio-readout')!;
  const reSlider = document.getElementById('step-py-re-slider') as HTMLInputElement;
  const reReadout = document.getElementById('step-py-re-readout')!;
  const bcNote = document.getElementById('step-py-bc-note')!;
  const cacheCountEl = document.getElementById('step-py-cache-count')!;
  const timingEl = document.getElementById('step-py-timing')!;
  const dirtyHint = document.getElementById('step-py-dirty-hint')!;

  const btnCompute = document.getElementById('step-py-btn-compute') as HTMLButtonElement;
  const btnComputeLabel = document.getElementById('step-py-btn-compute-label')!;
  const btnSweep = document.getElementById('step-py-btn-sweep') as HTMLButtonElement;
  const btnClear = document.getElementById('step-py-btn-clear') as HTMLButtonElement;
  const btnStream = document.getElementById('step-py-btn-stream') as HTMLButtonElement;
  const btnZoom = document.getElementById('step-py-btn-zoom') as HTMLButtonElement;

  const kpiLabels = [
    document.getElementById('step-py-kpi-label-1')!,
    document.getElementById('step-py-kpi-label-2')!,
    document.getElementById('step-py-kpi-label-3')!,
    document.getElementById('step-py-kpi-label-4')!,
    document.getElementById('step-py-kpi-label-5')!,
    document.getElementById('step-py-kpi-label-6')!,
  ];
  const kpiVals = [
    document.getElementById('step-py-kpi-val-1')!,
    document.getElementById('step-py-kpi-val-2')!,
    document.getElementById('step-py-kpi-val-3')!,
    document.getElementById('step-py-kpi-val-4')!,
    document.getElementById('step-py-kpi-val-5')!,
    document.getElementById('step-py-kpi-val-6')!,
  ];

  const getParams = (overrideH?: number): StepSolveParams => ({
    geometry,
    reynolds,
    stepHeight: overrideH ?? stepHeight,
    topBc,
    quality,
  });

  const setToggle = (btn: HTMLElement, active: boolean) => {
    btn.classList.toggle('border-[var(--accent-strong)]', active);
    btn.classList.toggle('bg-[var(--accent-strong)]', active);
    btn.classList.toggle('text-[var(--accent-contrast)]', active);
    btn.classList.toggle('font-semibold', active);
    btn.classList.toggle('border-[var(--border)]', !active);
    btn.classList.toggle('text-[var(--fg-muted)]', !active);
  };

  function setStage(stage: PyodideStage, message: string) {
    currentStage = stage;
    const pct = STAGE_PROGRESS[stage];
    progressBar.style.width = `${pct}%`;
    progressBar.className =
      stage === 'error'
        ? 'h-full bg-[#c85a2b] transition-all duration-300 dark:bg-[#e88d55]'
        : stage === 'ready' || stage === 'cached'
          ? 'h-full bg-[#1f7a4d] transition-all duration-300 dark:bg-[#65c18c]'
          : 'h-full bg-[#3e5c76] transition-all duration-300 dark:bg-[#748cab]';
    progressMsg.textContent = message;

    const badgeText: Record<PyodideStage, string> = {
      idle: 'LAZY IDLE',
      loading_runtime: 'RUNTIME…',
      loading_packages: 'NUMPY/SCIPY…',
      loading_solver: 'MOUNTING…',
      solving: 'SOLVING…',
      ready: 'READY',
      cached: 'CACHED',
      error: 'ERROR',
    };
    statusBadge.textContent = badgeText[stage];
  }

  function showError(kind: 'cfl_divergence' | 'runtime' | 'load', msg: string) {
    errorBar.classList.remove('hidden');
    if (kind === 'cfl_divergence') {
      errorText.textContent = `CFL Divergence (FloatingPointError): ${msg} Try reducing Re or switching mesh quality.`;
    } else if (kind === 'load') {
      errorText.textContent = `Pyodide Load Error: ${msg} Check network access to cdn.jsdelivr.net and retry Compute.`;
    } else {
      errorText.textContent = `Solver Error: ${msg}`;
    }
  }

  function clearError() {
    errorBar.classList.add('hidden');
    errorText.textContent = '';
  }

  function getTrendPointsForCurrentGroup(): StepTrendPoint[] {
    const out: StepTrendPoint[] = [];
    for (const pt of trendStore.values()) {
      if (
        pt.geometry === geometry &&
        Math.round(pt.reynolds) === Math.round(reynolds) &&
        pt.topBc === topBc &&
        pt.quality === quality
      ) {
        out.push(pt);
      }
    }
    return out;
  }

  function syncControlsUI() {
    const ratio = 1.0 / (1.0 - stepHeight);
    const ratioName = geometry === 'backward_facing_step' ? 'ER' : 'CR';
    hSlider.value = stepHeight.toFixed(2);
    hReadout.textContent = `h/H = ${stepHeight.toFixed(2)}`;
    ratioReadout.textContent = `${ratioName} = H/(H−h) = ${ratio.toFixed(2)}`;

    reSlider.value = String(Math.round(reynolds));
    reReadout.textContent = `Re = ${Math.round(reynolds)}`;
    bcNote.textContent =
      topBc === 'slip'
        ? 'v=0, ∂u/∂y=0 · half-Poiseuille inlet'
        : 'u=v=0 · full Poiseuille inlet';

    root!.querySelectorAll<HTMLButtonElement>('[data-step-py-geom]').forEach((b) => {
      const active = b.dataset.stepPyGeom === geometry;
      setToggle(b, active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    root!.querySelectorAll<HTMLButtonElement>('[data-step-py-bc]').forEach((b) => {
      const active = b.dataset.stepPyBc === topBc;
      setToggle(b, active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    root!.querySelectorAll<HTMLButtonElement>('[data-step-py-quality]').forEach((b) => {
      const active = b.dataset.stepPyQuality === quality;
      setToggle(b, active);
      b.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    root!.querySelectorAll<HTMLButtonElement>('[data-step-py-var]').forEach((b) => {
      setToggle(b, b.dataset.stepPyVar === variable);
    });
    root!.querySelectorAll<HTMLButtonElement>('[data-step-py-tab]').forEach((b) => {
      const active = b.dataset.stepPyTab === rightTab;
      b.setAttribute('aria-selected', active ? 'true' : 'false');
      setToggle(b, active);
    });

    setToggle(btnStream, showStreamlines);
    btnZoom.textContent = zoomFocus ? 'Full Domain' : 'Step Focus';
    setToggle(btnZoom, !zoomFocus);

    pyBadge.textContent = pyodideReady
      ? `PYODIDE v${pyodideVersion ?? '0.27+'} · READY`
      : 'PYODIDE v0.27.7 · LAZY';
    cacheCountEl.textContent = `${caseCache.size} cached`;

    const selKey = makeStepCacheKey(getParams());
    const inCache = caseCache.has(selKey);
    btnComputeLabel.textContent = isBusy && !sweepActive
      ? 'Computing…'
      : inCache
        ? 'Show Cached'
        : 'Compute';
    btnCompute.disabled = isBusy && !sweepActive;
    btnCompute.classList.toggle('opacity-70', isBusy && !sweepActive);

    btnSweep.textContent = sweepActive
      ? `Stop Sweep (${sweepQueue.length} left)`
      : 'Run Sweep (0.20–0.60)';

    dirtyHint.textContent = inCache
      ? 'Exact configuration cached in browser memory.'
      : isBusy
        ? 'Worker solving in background…'
        : 'Parameters changed — click Compute to run Python solver.';
    dirtyHint.className = inCache
      ? 'font-mono text-[10px] text-[#1f7a4d] dark:text-[#65c18c]'
      : 'font-mono text-[10px] text-[var(--fg-muted)]';
  }

  function updateKPIs(entry: StepCaseEntry | null, totalMs?: number) {
    if (!entry) {
      kpiLabels[0].textContent = geometry === 'backward_facing_step' ? 'Reattachment x₁/H' : 'Pressure Drop Δp';
      kpiLabels[1].textContent = geometry === 'backward_facing_step' ? 'Length x₁/h' : 'Peak Velocity u_max';
      kpiLabels[2].textContent = geometry === 'backward_facing_step' ? 'Upper Bubble [x₂,x₃]/H' : 'Sep / Top Reatt (/h)';
      kpiVals.forEach((v) => (v.textContent = '—'));
      timingEl.textContent = '—';
      return;
    }

    const s = entry.scalars;
    const d = entry.diagnostics;
    const isBfs = geometry === 'backward_facing_step';

    if (isBfs) {
      kpiLabels[0].textContent = 'Reattachment x₁ / H';
      kpiVals[0].textContent = s.x1_over_H != null ? `${s.x1_over_H.toFixed(2)} H` : 'Not resolved';

      kpiLabels[1].textContent = 'Length x₁ / h';
      kpiVals[1].textContent = s.x1_over_h != null ? `${s.x1_over_h.toFixed(2)} h` : 'Not resolved';

      kpiLabels[2].textContent = 'Upper Bubble [x₂,x₃]/H';
      kpiVals[2].textContent =
        topBc === 'slip'
          ? 'None (slip top)'
          : s.x2_over_H != null && s.x3_over_H != null
            ? `[${s.x2_over_H.toFixed(2)}, ${s.x3_over_H.toFixed(2)}]`
            : 'Attached';
    } else {
      kpiLabels[0].textContent = 'Pressure Drop Δp';
      kpiVals[0].textContent = s.pressure_drop.toFixed(3);

      kpiLabels[1].textContent = 'Peak Velocity u_max';
      kpiVals[1].textContent = `${s.u_max.toFixed(3)} (th ${(1.5 * entry.ratio).toFixed(2)})`;

      kpiLabels[2].textContent = 'x_sep / x_top (/h)';
      const xsTxt = s.x_sep_upstream_over_h != null ? s.x_sep_upstream_over_h.toFixed(2) : '—';
      const xtTxt = s.x_reattach_top_over_h != null ? s.x_reattach_top_over_h.toFixed(2) : '—';
      kpiVals[2].textContent =
        s.x_sep_upstream_over_h == null && s.x_reattach_top_over_h == null
          ? 'No bubble (low h)'
          : `${xsTxt} / ${xtTxt}`;
    }

    kpiLabels[3].textContent = 'max |∇·u|';
    kpiVals[3].textContent = d.max_div.toExponential(1);

    kpiLabels[4].textContent = 'Mass Error Rel';
    kpiVals[4].textContent = s.mass_error_rel.toExponential(1);

    kpiLabels[5].textContent = 'Steps · Status';
    kpiVals[5].textContent = `${d.steps} · ${d.converged ? 'CONV' : 'MAX STEP'}`;

    const pyMs = Math.round(d.wall_time_s * 1000);
    timingEl.textContent =
      totalMs != null
        ? `Py ${pyMs} ms (total ${Math.round(totalMs)} ms) · ${entry.nx}×${entry.ny}`
        : `Py ${pyMs} ms (cached) · ${entry.nx}×${entry.ny}`;
  }

  function redraw() {
    drawStepFieldViewport(vpCanvas!, displayedEntry, {
      geometry,
      topBc,
      variable,
      showStreamlines,
      zoomFocus,
      cacheKey: displayedKey ?? 'none',
    });

    if (rightTab === 'trend') {
      const pts = getTrendPointsForCurrentGroup();
      const ctxLabel = `${pts.length} pt${pts.length === 1 ? '' : 's'} · Re=${Math.round(reynolds)} · ${topBc} · ${quality === 'fine' ? 'ny=40' : 'ny=20'}`;
      drawStepTrendChart(trCanvas!, geometry, pts, displayedKey, ctxLabel);
    } else {
      drawStepWallCfChart(trCanvas!, displayedEntry, geometry, zoomFocus);
    }
  }

  function loadCachedIfPresent(autoShowMessage = false): boolean {
    const key = makeStepCacheKey(getParams());
    const hit = caseCache.get(key);
    if (!hit) return false;
    displayedEntry = hit.entry;
    displayedKey = key;
    clearError();
    updateKPIs(hit.entry);
    if (autoShowMessage) {
      setStage('cached', `Loaded cached result instantly (${key.replaceAll('|', ' · ')}).`);
    }
    redraw();
    return true;
  }

  function ensureWorker(): Worker {
    if (worker) return worker;
    worker = new Worker(
      new URL('../lib/simulations/pyodideStepWorker.ts', import.meta.url),
      { type: 'module' }
    );
    worker.onmessage = (ev: MessageEvent<StepWorkerResponse>) => {
      const msg = ev.data;
      if (!msg) return;

      if (msg.type === 'stage') {
        if (msg.pyodideVersion) pyodideVersion = msg.pyodideVersion;
        if (msg.requestId === activeRequestId || !pyodideReady) {
          setStage(msg.stage, msg.message);
          syncControlsUI();
        }
        return;
      }

      if (msg.requestId !== activeRequestId) return;
      isBusy = false;

      if (msg.type === 'error') {
        sweepActive = false;
        sweepQueue = [];
        setStage('error', msg.errorKind === 'cfl_divergence' ? 'CFL divergence detected.' : 'Solve failed.');
        showError(msg.errorKind, msg.message);
        syncControlsUI();
        return;
      }

      pyodideReady = true;
      pyodideVersion = msg.pyodideVersion;
      clearError();

      const key = makeStepCacheKey(msg.params);
      caseCache.set(key, { entry: msg.entry, totalMs: msg.totalMs });
      trendStore.set(key, extractTrendPoint(msg.params, msg.entry));

      // Display solved entry
      geometry = msg.params.geometry;
      stepHeight = msg.params.stepHeight;
      reynolds = msg.params.reynolds;
      topBc = msg.params.topBc;
      quality = msg.params.quality;
      displayedEntry = msg.entry;
      displayedKey = key;

      updateKPIs(msg.entry, msg.totalMs);
      setStage(
        'ready',
        `Ready · ${msg.entry.nx}×${msg.entry.ny} solved in ${msg.entry.diagnostics.wall_time_s.toFixed(2)}s (${msg.entry.diagnostics.steps} steps)`
      );
      syncControlsUI();
      redraw();

      if (sweepActive) {
        drainSweepQueue();
      }
    };
    return worker;
  }

  function dispatchSolve(params: StepSolveParams) {
    const key = makeStepCacheKey(params);
    const hit = caseCache.get(key);
    if (hit) {
      trendStore.set(key, extractTrendPoint(params, hit.entry));
      displayedEntry = hit.entry;
      displayedKey = key;
      clearError();
      updateKPIs(hit.entry);
      setStage('cached', `Loaded cached result instantly (${key.replaceAll('|', ' · ')}).`);
      syncControlsUI();
      redraw();
      if (sweepActive) {
        window.setTimeout(() => drainSweepQueue(), 40);
      }
      return;
    }

    clearError();
    const w = ensureWorker();
    activeRequestId = ++requestCounter;
    isBusy = true;

    if (!pyodideReady) {
      setStage('loading_runtime', 'Initializing Pyodide Web Worker…');
    } else {
      const gLbl = params.geometry === 'backward_facing_step' ? 'BFS' : 'FFS';
      setStage('solving', `Solving ${gLbl} h/H=${params.stepHeight.toFixed(2)} · Re=${Math.round(params.reynolds)}…`);
    }
    syncControlsUI();

    w.postMessage({
      type: 'solve',
      requestId: activeRequestId,
      baseUrl: import.meta.env.BASE_URL ?? '/',
      params,
    } satisfies StepWorkerRequest);
  }

  function drainSweepQueue() {
    if (!sweepActive) return;
    if (sweepQueue.length === 0) {
      sweepActive = false;
      setStage('ready', `Sweep complete (${getTrendPointsForCurrentGroup().length} heights plotted).`);
      syncControlsUI();
      return;
    }
    const nextH = sweepQueue.shift()!;
    stepHeight = nextH;
    syncControlsUI();
    dispatchSolve(getParams(nextH));
  }

  function stopSweep() {
    sweepActive = false;
    sweepQueue = [];
    syncControlsUI();
  }

  // Event bindings
  root.querySelectorAll<HTMLButtonElement>('[data-step-py-geom]').forEach((b) => {
    b.addEventListener('click', () => {
      const next = b.dataset.stepPyGeom as StepGeometry;
      if (next === geometry) return;
      stopSweep();
      geometry = next;
      if (!loadCachedIfPresent(true)) {
        displayedEntry = null;
        displayedKey = null;
        updateKPIs(null);
        if (currentStage !== 'loading_runtime' && currentStage !== 'loading_packages') {
          setStage('idle', 'Geometry switched — click Compute to run Python solver.');
        }
      }
      syncControlsUI();
      redraw();
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-step-py-bc]').forEach((b) => {
    b.addEventListener('click', () => {
      const next = b.dataset.stepPyBc as StepTopBc;
      if (next === topBc) return;
      stopSweep();
      topBc = next;
      loadCachedIfPresent(true);
      syncControlsUI();
      redraw();
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-step-py-quality]').forEach((b) => {
    b.addEventListener('click', () => {
      const next = b.dataset.stepPyQuality as StepMeshQuality;
      if (next === quality) return;
      stopSweep();
      quality = next;
      loadCachedIfPresent(true);
      syncControlsUI();
      redraw();
    });
  });

  hSlider.addEventListener('input', () => {
    stopSweep();
    stepHeight = Number(hSlider.value);
    loadCachedIfPresent(true);
    syncControlsUI();
    redraw();
  });

  reSlider.addEventListener('input', () => {
    stopSweep();
    reynolds = Number(reSlider.value);
    loadCachedIfPresent(true);
    syncControlsUI();
    redraw();
  });

  btnCompute.addEventListener('click', () => {
    stopSweep();
    dispatchSolve(getParams());
  });

  btnSweep.addEventListener('click', () => {
    if (sweepActive) {
      stopSweep();
      return;
    }
    sweepActive = true;
    sweepQueue = [...SWEEP_HEIGHTS];
    drainSweepQueue();
  });

  btnClear.addEventListener('click', () => {
    stopSweep();
    for (const [k, pt] of trendStore.entries()) {
      if (
        pt.geometry === geometry &&
        Math.round(pt.reynolds) === Math.round(reynolds) &&
        pt.topBc === topBc &&
        pt.quality === quality
      ) {
        trendStore.delete(k);
      }
    }
    syncControlsUI();
    redraw();
  });

  root.querySelectorAll<HTMLButtonElement>('[data-step-py-var]').forEach((b) => {
    b.addEventListener('click', () => {
      variable = b.dataset.stepPyVar as StepFieldVariable;
      syncControlsUI();
      redraw();
    });
  });

  root.querySelectorAll<HTMLButtonElement>('[data-step-py-tab]').forEach((b) => {
    b.addEventListener('click', () => {
      rightTab = b.dataset.stepPyTab as 'trend' | 'cf';
      syncControlsUI();
      redraw();
    });
  });

  btnStream.addEventListener('click', () => {
    showStreamlines = !showStreamlines;
    syncControlsUI();
    redraw();
  });

  btnZoom.addEventListener('click', () => {
    zoomFocus = !zoomFocus;
    syncControlsUI();
    redraw();
  });

  // Theme & resize observers
  const themeObserver = new MutationObserver(() => redraw());
  themeObserver.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['class'],
  });
  window.addEventListener('resize', redraw, { passive: true });

  document.addEventListener(
    'astro:before-swap',
    () => {
      themeObserver.disconnect();
      worker?.terminate();
      worker = null;
    },
    { once: true }
  );

  // Initial render (zero Pyodide download until Compute is clicked!)
  syncControlsUI();
  updateKPIs(null);
  setStage('idle', 'Idle · Click "Compute" or "Run Sweep (0.20–0.60)" to lazy-load Pyodide.');
  redraw();
}

document.addEventListener('astro:page-load', initStepSweepPyodideLab);
if (document.readyState !== 'loading') {
  initStepSweepPyodideLab();
}
