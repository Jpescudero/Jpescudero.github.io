/**
 * Interactive controller for the 2D Airfoil Icing & Accretion Lab.
 *
 * Hybrid execution strategy:
 *   - While dragging sliders (`input`): sends a lightweight `n_steps = 1`
 *     preview job (reduced ray count) with a short debounce (~24 ms) so the
 *     UI stays responsive.
 *   - On release (`change`), preset click, or discrete button click: dispatches
 *     the full `n_steps` solve (default 4) to the dedicated Web Worker with
 *     latest-wins cancellation via monotonic `jobId`.
 */

import {
  DEFAULT_ICING_PARAMS,
  ICING_PRESETS,
  getAirProperties,
  naca4,
  parseSeligText,
  solvePotentialFlow,
  type IcingInputs,
  type IcingWorkerPayload,
  type RimeDensityModel,
} from '@/lib/icing';
import type { IcingWorkerRequest, IcingWorkerResponse } from '@/lib/icing/icingWorker.ts';
import { drawIcingChart, type ChartTransform, type IcingChartTab } from './icing-charts.ts';
import {
  computeStreamlines,
  drawIcingViewport,
  type ViewportTransform,
} from './icing-viewport.ts';

function initIcingLab() {
  const root = document.getElementById('icing-sim-root');
  if (!root || root.dataset.bound === 'true') return;
  root.dataset.bound = 'true';

  const vpCanvas = document.getElementById('ic-viewport-canvas') as HTMLCanvasElement | null;
  const chCanvas = document.getElementById('ic-chart-canvas') as HTMLCanvasElement | null;
  if (!vpCanvas || !chCanvas) return;

  // State
  let inputs: IcingInputs = { ...ICING_PRESETS[0].inputs };
  let customSelig: { text: string; name?: string } | undefined = undefined;
  let activePresetId: string | null = ICING_PRESETS[0].id;
  let zoomMode: 'le' | 'full' = 'le';
  let showStreamlines = true;
  let showTrajectories = true;
  let showRunback = true;
  let compareFirstStep = true;
  let chartTab: IcingChartTab = 'impingement';
  let probeSOverC: number | null = null;

  let payload: IcingWorkerPayload | null = null;
  let streamlines: Array<Array<[number, number]>> = [];
  let vpXf: ViewportTransform | null = null;
  let chXf: ChartTransform | null = null;

  // Worker setup with latest-wins monotonic ID
  let nextJobId = 1;
  let activeJobId = 0;
  let dragTimer: number | null = null;

  const worker = new Worker(new URL('../lib/icing/icingWorker.ts', import.meta.url), {
    type: 'module',
  });

  // UI refs
  const statusBadge = document.getElementById('ic-status-badge')!;
  const regimeBadge = document.getElementById('ic-regime-badge')!;
  const timingEl = document.getElementById('ic-timing-readout')!;
  const probeReadout = document.getElementById('ic-probe-readout')!;
  const validityDot = document.getElementById('ic-validity-dot')!;
  const validityText = document.getElementById('ic-validity-text')!;

  const kpiRegime = document.getElementById('ic-kpi-regime')!;
  const kpiLimits = document.getElementById('ic-kpi-limits')!;
  const kpiThick = document.getElementById('ic-kpi-thick')!;
  const kpiRho = document.getElementById('ic-kpi-rho')!;
  const kpiMass = document.getElementById('ic-kpi-mass')!;
  const kpiIps = document.getElementById('ic-kpi-ips')!;
  const kpiFlight = document.getElementById('ic-kpi-flight')!;

  const nacaInput = document.getElementById('ic-naca-input') as HTMLInputElement;
  const alphaEl = document.getElementById('ic-alpha') as HTMLInputElement;
  const chordEl = document.getElementById('ic-chord') as HTMLInputElement;
  const velEl = document.getElementById('ic-vel') as HTMLInputElement;
  const altEl = document.getElementById('ic-alt') as HTMLInputElement;
  const oatEl = document.getElementById('ic-oat') as HTMLInputElement;
  const lwcEl = document.getElementById('ic-lwc') as HTMLInputElement;
  const mvdEl = document.getElementById('ic-mvd') as HTMLInputElement;
  const timeEl = document.getElementById('ic-time') as HTMLInputElement;
  const ksEl = document.getElementById('ic-ks') as HTMLInputElement;

  const valAlpha = document.getElementById('ic-val-alpha')!;
  const valChord = document.getElementById('ic-val-chord')!;
  const valVel = document.getElementById('ic-val-vel')!;
  const valAlt = document.getElementById('ic-val-alt')!;
  const valOat = document.getElementById('ic-val-oat')!;
  const valLwc = document.getElementById('ic-val-lwc')!;
  const valMvd = document.getElementById('ic-val-mvd')!;
  const valTime = document.getElementById('ic-val-time')!;
  const valKs = document.getElementById('ic-val-ks')!;

  const btnZoom = document.getElementById('ic-btn-zoom')!;
  const btnStream = document.getElementById('ic-btn-stream')!;
  const btnTraj = document.getElementById('ic-btn-traj')!;
  const btnRunback = document.getElementById('ic-btn-runback')!;
  const btnCompare = document.getElementById('ic-btn-compare')!;
  const datPanel = document.getElementById('ic-dat-panel')!;
  const datText = document.getElementById('ic-dat-text') as HTMLTextAreaElement;
  const datError = document.getElementById('ic-dat-error')!;

  const ACTIVE_CLS = ['border-[var(--accent-strong)]', 'bg-[var(--accent-strong)]', 'text-[var(--accent-contrast)]'];
  const INACTIVE_CLS = ['border-[var(--border)]', 'bg-transparent', 'text-[var(--fg-muted)]'];

  function setToggleStyle(el: Element, active: boolean) {
    el.classList.remove(...ACTIVE_CLS, ...INACTIVE_CLS);
    el.classList.add(...(active ? ACTIVE_CLS : INACTIVE_CLS));
  }

  function syncUiFromInputs() {
    nacaInput.value = inputs.airfoil;
    alphaEl.value = String(inputs.alpha_deg);
    chordEl.value = String(inputs.chord_m);
    velEl.value = String(inputs.v_inf_m_s);
    altEl.value = String(Math.round(inputs.altitude_m / 0.3048));
    oatEl.value = String(inputs.oat_c);
    lwcEl.value = String(inputs.lwc_g_m3);
    mvdEl.value = String(inputs.mvd_um);
    timeEl.value = String(inputs.time_total_s / 60);
    ksEl.value = String(inputs.ks_m * 1000);

    valAlpha.textContent = `${inputs.alpha_deg.toFixed(1)}°`;
    valChord.textContent = `${inputs.chord_m.toFixed(3)} m`;
    valVel.textContent = `${inputs.v_inf_m_s.toFixed(0)} m/s`;
    valAlt.textContent = `${Math.round(inputs.altitude_m / 0.3048).toLocaleString('en-US')} ft`;
    valOat.textContent = `${inputs.oat_c < 0 ? '−' : ''}${Math.abs(inputs.oat_c).toFixed(1)} °C`;
    valLwc.textContent = `${inputs.lwc_g_m3.toFixed(2)} g/m³`;
    valMvd.textContent = `${inputs.mvd_um.toFixed(0)} µm`;
    valTime.textContent = `${(inputs.time_total_s / 60).toFixed(1)} min`;
    valKs.textContent = `${(inputs.ks_m * 1000).toFixed(2)} mm`;

    // Live flight numbers (Re, M, T_rec) even while dragging
    const air = getAirProperties(inputs.altitude_m, inputs.oat_c);
    const mach = inputs.v_inf_m_s / air.a_sound;
    const reC = (inputs.v_inf_m_s * inputs.chord_m) / air.nu_a;
    const tRec = air.oat_c + (Math.sqrt(air.Pr) * inputs.v_inf_m_s * inputs.v_inf_m_s) / (2 * air.cp_a);
    kpiFlight.textContent = `${(reC / 1e6).toFixed(2)}M · M${mach.toFixed(2)} · ${tRec.toFixed(1)}°C`;

    // Toggle button states
    setToggleStyle(btnZoom, zoomMode === 'full');
    btnZoom.textContent = zoomMode === 'full' ? 'LE Zoom' : 'Full Airfoil';
    setToggleStyle(btnStream, showStreamlines);
    setToggleStyle(btnTraj, showTrajectories);
    setToggleStyle(btnRunback, showRunback);
    setToggleStyle(btnCompare, compareFirstStep);
    btnCompare.classList.toggle('hidden', chartTab !== 'impingement' || inputs.n_steps <= 1);

    document.querySelectorAll<HTMLButtonElement>('[data-ic-steps]').forEach((btn) => {
      setToggleStyle(btn, Number(btn.dataset.icSteps) === inputs.n_steps);
    });
    document.querySelectorAll<HTMLButtonElement>('[data-ic-rho-model]').forEach((btn) => {
      setToggleStyle(btn, btn.dataset.icRhoModel === inputs.rime_density_model);
    });
    document.querySelectorAll<HTMLButtonElement>('[data-ic-preset]').forEach((btn) => {
      setToggleStyle(btn, btn.dataset.icPreset === activePresetId);
    });
    document.querySelectorAll<HTMLButtonElement>('[data-ic-tab]').forEach((btn) => {
      const isCur = btn.dataset.icTab === chartTab;
      btn.setAttribute('aria-selected', String(isCur));
      setToggleStyle(btn, isCur);
    });

    updateValidityBanner(mach);
  }

  function updateValidityBanner(mach: number) {
    const warnings: string[] = [];
    if (mach > 0.35) {
      warnings.push(`M = ${mach.toFixed(2)} > 0.35 (compressibility effects not modeled)`);
    }
    if (Math.abs(inputs.alpha_deg) > 8.0) {
      warnings.push(`|α| = ${Math.abs(inputs.alpha_deg).toFixed(1)}° > 8° (inviscid separation risk)`);
    }
    if (inputs.mvd_um < 15.0 || inputs.mvd_um > 40.0) {
      warnings.push(`MVD = ${inputs.mvd_um.toFixed(0)} µm outside Appendix C (15–40 µm)`);
    }
    if (
      payload &&
      payload.summary.regime === 'Glaze' &&
      payload.summary.max_thickness_mm / (inputs.chord_m * 1000) > 0.025
    ) {
      warnings.push('thick glaze horns (qualitative: real separation/beading not resolved)');
    }

    if (warnings.length > 0) {
      validityDot.style.backgroundColor = '#e88d55';
      validityText.textContent = `Model limit: ${warnings.join(' · ')}.`;
    } else {
      validityDot.style.backgroundColor = '#65c18c';
      validityText.textContent =
        'Valid domain: attached potential flow, M ≤ 0.35, |α| ≤ 8°, MVD 15–40 µm (Appendix C).';
    }
  }

  function updateStreamlinesForBase() {
    if (!showStreamlines) {
      streamlines = [];
      return;
    }
    try {
      const foil = customSelig
        ? parseSeligText(customSelig.text, inputs.chord_m, customSelig.name)
        : naca4(inputs.airfoil, 64, inputs.chord_m);
      const flow = solvePotentialFlow(foil, inputs.alpha_deg, inputs.v_inf_m_s);
      const yOffsets: number[] = [];
      const half = 0.22 * inputs.chord_m;
      const nLines = 11;
      for (let i = 0; i < nLines; i++) {
        yOffsets.push(-half + (2 * half * i) / (nLines - 1));
      }
      streamlines = computeStreamlines(
        flow,
        yOffsets,
        -0.4 * inputs.chord_m,
        1.1 * inputs.chord_m,
        0.014 * inputs.chord_m
      );
    } catch {
      streamlines = [];
    }
  }

  const formatRegime = (r: string): string => {
    if (r === 'Sin congelación') return 'No Icing';
    if (r === 'Mixto') return 'Mixed';
    return r;
  };

  function updateTelemetry(p: IcingWorkerPayload) {
    const s = p.summary;
    const regimeLabel = formatRegime(s.regime);
    regimeBadge.textContent = regimeLabel;
    kpiRegime.textContent = `${regimeLabel} (${s.n_stag.toFixed(2)})`;
    kpiLimits.textContent = `${(s.s_lower * 1000).toFixed(1)} / ${(s.s_upper * 1000).toFixed(1)}`;
    kpiThick.textContent = `${s.max_thickness_mm.toFixed(2)} mm`;
    kpiRho.textContent = `ρ_rime ${Math.round(p.rho_rime_kg_m3)} kg/m³`;
    kpiMass.textContent = `${s.total_frozen_mass_kg_m.toFixed(3)} kg/m`;
    kpiIps.textContent = `${s.p_ips_total_kw_m.toFixed(2)} kW/m`;
    timingEl.textContent = `${p.timing.t_total_ms.toFixed(0)} ms · ${p.contours.length - 1} layer${p.contours.length - 1 === 1 ? '' : 's'}`;
    updateValidityBanner(s.mach);
  }

  function renderAll() {
    vpXf = drawIcingViewport(vpCanvas!, payload, streamlines, {
      zoomMode,
      showStreamlines,
      showTrajectories,
      showRunback,
      probeSOverC,
      chordM: inputs.chord_m,
      alphaDeg: inputs.alpha_deg,
    });
    chXf = drawIcingChart(chCanvas!, payload, {
      tab: chartTab,
      compareFirstStep,
      probeSOverC,
      chordM: inputs.chord_m,
    });
    if (probeSOverC !== null && payload) {
      const d = payload.distributions;
      let best = 0;
      let bestD = Infinity;
      for (let i = 0; i < d.s.length; i++) {
        const dist = Math.abs(d.s[i] / inputs.chord_m - probeSOverC);
        if (dist < bestD) {
          bestD = dist;
          best = i;
        }
      }
      probeReadout.textContent =
        `s/c=${probeSOverC.toFixed(3)} · β=${d.beta[best].toFixed(2)} · n=${d.n_freeze[best].toFixed(2)} · e=${d.thickness_mm[best].toFixed(2)}mm`;
    } else {
      probeReadout.textContent = 's/c = —';
    }
  }

  function dispatchSolve(isLivePreview: boolean) {
    if (dragTimer !== null) {
      window.clearTimeout(dragTimer);
      dragTimer = null;
    }
    const id = ++nextJobId;
    activeJobId = id;
    statusBadge.textContent = isLivePreview ? 'PREVIEW…' : 'SOLVING…';

    const jobInputs: IcingInputs = isLivePreview
      ? {
          ...inputs,
          n_steps: 1,
          n_display_rays: 17,
          n_beta_rays: 29,
          bisect_steps: 6,
        }
      : {
          ...inputs,
          n_display_rays: DEFAULT_ICING_PARAMS.n_display_rays,
          n_beta_rays: DEFAULT_ICING_PARAMS.n_beta_rays,
          bisect_steps: DEFAULT_ICING_PARAMS.bisect_steps,
        };

    const req: IcingWorkerRequest = {
      type: 'solve',
      id,
      inputs: jobInputs,
      customSelig,
    };
    worker.postMessage(req);
  }

  function schedulePreview() {
    syncUiFromInputs();
    if (dragTimer !== null) window.clearTimeout(dragTimer);
    dragTimer = window.setTimeout(() => {
      dragTimer = null;
      dispatchSolve(true);
    }, 24);
  }

  worker.onmessage = (ev: MessageEvent<IcingWorkerResponse>) => {
    const msg = ev.data;
    if (!msg || msg.id !== activeJobId) return;
    if (msg.type === 'superseded') return;
    if (msg.type === 'error') {
      statusBadge.textContent = 'ERROR';
      validityDot.style.backgroundColor = '#ef6b6b';
      validityText.textContent = `Solver error: ${msg.message}`;
      return;
    }
    payload = msg.payload;
    statusBadge.textContent = 'READY';
    updateStreamlinesForBase();
    updateTelemetry(payload);
    renderAll();
  };

  // Bind sliders: `input` -> fast 1-step preview, `change` -> full n_steps
  const bindSlider = (el: HTMLInputElement, setter: (v: number) => void) => {
    el.addEventListener('input', () => {
      activePresetId = null;
      setter(Number(el.value));
      schedulePreview();
    });
    el.addEventListener('change', () => {
      activePresetId = null;
      setter(Number(el.value));
      syncUiFromInputs();
      dispatchSolve(false);
    });
  };

  bindSlider(alphaEl, (v) => (inputs.alpha_deg = v));
  bindSlider(chordEl, (v) => (inputs.chord_m = v));
  bindSlider(velEl, (v) => (inputs.v_inf_m_s = v));
  bindSlider(altEl, (v) => (inputs.altitude_m = v * 0.3048));
  bindSlider(oatEl, (v) => (inputs.oat_c = v));
  bindSlider(lwcEl, (v) => (inputs.lwc_g_m3 = v));
  bindSlider(mvdEl, (v) => (inputs.mvd_um = v));
  bindSlider(timeEl, (v) => (inputs.time_total_s = v * 60));
  bindSlider(ksEl, (v) => (inputs.ks_m = v / 1000));

  // NACA 4 input & quick chips
  const applyNaca = (code: string) => {
    const clean = code.trim();
    if (!/^\d{4}$/.test(clean)) return;
    customSelig = undefined;
    activePresetId = null;
    inputs.airfoil = clean;
    syncUiFromInputs();
    dispatchSolve(false);
  };
  nacaInput.addEventListener('change', () => applyNaca(nacaInput.value));
  document.querySelectorAll<HTMLButtonElement>('[data-ic-naca]').forEach((btn) => {
    btn.addEventListener('click', () => applyNaca(btn.dataset.icNaca!));
  });

  // Custom Selig .dat paste
  document.getElementById('ic-btn-dat-toggle')?.addEventListener('click', () => {
    datPanel.classList.toggle('hidden');
  });
  document.getElementById('ic-btn-dat-apply')?.addEventListener('click', () => {
    try {
      const parsed = parseSeligText(datText.value, inputs.chord_m);
      customSelig = { text: datText.value, name: parsed.name };
      activePresetId = null;
      datError.textContent = '';
      datPanel.classList.add('hidden');
      dispatchSolve(false);
    } catch (err) {
      datError.textContent = err instanceof Error ? err.message : 'Invalid .dat format.';
    }
  });

  // Presets (keep selected rime_density_model for quick Before vs After comparisons)
  document.querySelectorAll<HTMLButtonElement>('[data-ic-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const preset = ICING_PRESETS.find((p) => p.id === btn.dataset.icPreset);
      if (!preset) return;
      const currentRhoModel = inputs.rime_density_model;
      customSelig = undefined;
      inputs = { ...preset.inputs, rime_density_model: currentRhoModel };
      activePresetId = preset.id;
      syncUiFromInputs();
      dispatchSolve(false);
    });
  });

  // Discrete n_steps
  document.querySelectorAll<HTMLButtonElement>('[data-ic-steps]').forEach((btn) => {
    btn.addEventListener('click', () => {
      inputs.n_steps = Number(btn.dataset.icSteps);
      activePresetId = null;
      syncUiFromInputs();
      dispatchSolve(false);
    });
  });

  // Rime density model (v2.1 Macklin vs legacy v2.0 Fixed 500 kg/m³)
  document.querySelectorAll<HTMLButtonElement>('[data-ic-rho-model]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const model = btn.dataset.icRhoModel as RimeDensityModel;
      if (model !== 'macklin' && model !== 'fixed') return;
      if (inputs.rime_density_model === model) return;
      inputs.rime_density_model = model;
      syncUiFromInputs();
      dispatchSolve(false);
    });
  });

  // View toggles
  btnZoom.addEventListener('click', () => {
    zoomMode = zoomMode === 'le' ? 'full' : 'le';
    syncUiFromInputs();
    renderAll();
  });
  btnStream.addEventListener('click', () => {
    showStreamlines = !showStreamlines;
    updateStreamlinesForBase();
    syncUiFromInputs();
    renderAll();
  });
  btnTraj.addEventListener('click', () => {
    showTrajectories = !showTrajectories;
    syncUiFromInputs();
    renderAll();
  });
  btnRunback.addEventListener('click', () => {
    showRunback = !showRunback;
    syncUiFromInputs();
    renderAll();
  });
  btnCompare.addEventListener('click', () => {
    compareFirstStep = !compareFirstStep;
    syncUiFromInputs();
    renderAll();
  });

  // Tabs
  document.querySelectorAll<HTMLButtonElement>('[data-ic-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      chartTab = btn.dataset.icTab as IcingChartTab;
      syncUiFromInputs();
      renderAll();
    });
  });

  // Synchronized hover probes
  chCanvas.addEventListener('pointermove', (e) => {
    if (!chXf) return;
    const rect = chCanvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const sc = chXf.fromPxX(px);
    if (sc >= chXf.xMin && sc <= chXf.xMax) {
      probeSOverC = sc;
    } else {
      probeSOverC = null;
    }
    renderAll();
  });
  chCanvas.addEventListener('pointerleave', () => {
    probeSOverC = null;
    renderAll();
  });

  vpCanvas.addEventListener('pointermove', (e) => {
    if (!vpXf || !payload) return;
    const rect = vpCanvas.getBoundingClientRect();
    const [wx, wy] = vpXf.fromPx(e.clientX - rect.left, e.clientY - rect.top);
    const d = payload.distributions;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < d.x.length; i++) {
      const dist = Math.hypot(d.x[i] - wx, d.y[i] - wy);
      if (dist < bestDist) {
        bestDist = dist;
        best = i;
      }
    }
    probeSOverC = d.s[best] / inputs.chord_m;
    renderAll();
  });
  vpCanvas.addEventListener('pointerleave', () => {
    probeSOverC = null;
    renderAll();
  });

  // Re-render on resize and theme toggle
  const ro = new ResizeObserver(() => renderAll());
  ro.observe(vpCanvas);
  ro.observe(chCanvas);
  const mo = new MutationObserver(() => renderAll());
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  // Initial solve
  syncUiFromInputs();
  renderAll();
  dispatchSolve(false);
}

initIcingLab();
document.addEventListener('astro:page-load', initIcingLab);
