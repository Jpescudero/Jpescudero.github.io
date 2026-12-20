/**
 * Interactive controller for `AirfoilLab.astro`.
 * Connects the dual 3D-flip parameter deck (Card 01 Dimensionless/Geometry <->
 * Card 02 Wind Tunnel / ISA Flight), the dedicated Web Worker (`mfoil` TS port),
 * Viewport 01 (airfoil & BL canvas), and Viewport 02 (tabbed charts + polar).
 */

import gsap from 'gsap';
import {
  AIRFOIL_PRESETS,
  buildNaca4Code,
  type AirfoilSolveResult,
  type AirfoilSpec,
  type AirfoilThermalInput,
  type AirfoilThermalResult,
  type PolarPoint,
  type RepanelMode,
  type ThermalBC,
} from '@/lib/simulations/airfoil';
import type { WorkerRequest, WorkerResponse } from '@/lib/simulations/airfoil/worker';
import {
  computeISAFlightState,
  computeTunnelFlowCondition,
  getISAStandardAtAltitude,
  type AirspeedInputMode,
  type FlightConditionInput,
  type WindTunnelConditionInput,
} from '@/lib/simulations/isaAtmosphere';
import {
  chartScreenXToProbeX,
  drawAirfoilCharts,
  hitTestPolarAlpha,
  type BLSecondaryMetric,
  type ChartTab,
  type ThermalChartView,
} from './airfoil-charts';
import { drawAirfoilViewport, screenXToAirfoilX } from './airfoil-viewport';

type CardMode = 'dimensionless' | 'tunnel';
type TunnelSubMode = 'isa' | 'direct';
type GeometryMode = 'naca4' | 'naca5' | 'dat';

interface LabState {
  cardMode: CardMode;
  tunnelSubMode: TunnelSubMode;
  geomMode: GeometryMode;
  presetId: string;
  naca4: { m: number; p: number; t: number };
  naca5Code: string;
  datText: string;
  datName: string;
  repanel: RepanelMode;
  alphaDeg: number;
  reynolds: number;
  mach: number;
  ncrit: number;
  forcedTrip: boolean;
  tripUpper: number;
  tripLower: number;
  flight: FlightConditionInput;
  tunnel: WindTunnelConditionInput;
  chartTab: ChartTab;
  blMetric: BLSecondaryMetric;
  thermalView: ThermalChartView;
  blScale: number;
  thermalNormalScale: number;
  showCpVectors: boolean;
  showStreamlines: boolean;
  showThermalField: boolean;
  showInviscidCp: boolean;
  thermalEnabled: boolean;
  thermalBC: ThermalBC;
  tWallK: number;
  qWallWm2: number;
  prOverride: number | null;
  prTurb: number;
  includeRecovery: boolean;
  probeX: number;
  polarMin: number;
  polarMax: number;
  polarStep: number;
}

let cleanupFn: (() => void) | null = null;

function fmtSci(val: number): string {
  if (!Number.isFinite(val)) return '—';
  const exp = Math.floor(Math.log10(Math.max(val, 1e-12)));
  const mant = val / Math.pow(10, exp);
  const sup: Record<string, string> = {
    '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
    '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
  };
  return `${mant.toFixed(2)}×10${String(exp).split('').map((c) => sup[c] ?? c).join('')}`;
}

export function mountAirfoilLab() {
  if (cleanupFn) {
    cleanupFn();
    cleanupFn = null;
  }

  const root = document.getElementById('airfoil-sim-root');
  if (!root) return;

  const vp1Canvas = document.getElementById('af-viewport-canvas') as HTMLCanvasElement | null;
  const vp2Canvas = document.getElementById('af-chart-canvas') as HTMLCanvasElement | null;
  if (!vp1Canvas || !vp2Canvas) return;
  const vp1Ctx = vp1Canvas.getContext('2d');
  const vp2Ctx = vp2Canvas.getContext('2d');
  if (!vp1Ctx || !vp2Ctx) return;

  // Helpers to fetch elements cleanly
  const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T | null;

  const state: LabState = {
    cardMode: 'dimensionless',
    tunnelSubMode: 'direct',
    geomMode: 'naca4',
    presetId: 'naca4412',
    naca4: { m: 4, p: 4, t: 12 },
    naca5Code: '23012',
    datText: AIRFOIL_PRESETS.find((p) => p.id === 'clark_y')?.spec.type === 'dat_text'
      ? (AIRFOIL_PRESETS.find((p) => p.id === 'clark_y')!.spec as { text: string }).text
      : '',
    datName: 'Clark Y',
    repanel: 'curvature',
    alphaDeg: 3.0,
    reynolds: 3e5,
    mach: 0.107,
    ncrit: 9.0,
    forcedTrip: false,
    tripUpper: 0.15,
    tripLower: 0.25,
    flight: {
      altitudeM: 0,
      oatC: 15.0,
      speedMode: 'cas',
      casMs: 75,
      tasMs: 75,
      chordLengthM: 1.5,
    },
    tunnel: {
      velocityMs: 32,
      chordLengthM: 0.14,
      tempC: 15,
      pressurePa: 101325,
    },
    chartTab: 'cp',
    blMetric: 'delta_star',
    thermalView: 'h',
    blScale: 12,
    thermalNormalScale: 4,
    showCpVectors: false,
    showStreamlines: true,
    showThermalField: false,
    showInviscidCp: true,
    thermalEnabled: false,
    thermalBC: 'const_temp',
    tWallK: 320,
    qWallWm2: 500,
    prOverride: null,
    prTurb: 0.85,
    includeRecovery: false,
    probeX: 0.35,
    polarMin: -4,
    polarMax: 12,
    polarStep: 1.0,
  };

  let lastValidResult: AirfoilSolveResult | null = null;
  let lastThermalResult: AirfoilThermalResult | null = null;
  let lastResultConverged = true;
  let polarPoints: PolarPoint[] = [];
  let polarRunning = false;
  let activePolarId = 0;
  let solveSeq = 0;
  let latestDispatchedSolve = 0;
  let latestDispatchedThermal = 0;
  let debounceTimer: number | null = null;
  let thermalDebounceTimer: number | null = null;
  let isFlipping = false;
  let draggingVp1 = false;
  let draggingVp2 = false;
  let vp1W = 0;
  let vp1H = 0;
  let vp2W = 0;
  let vp2H = 0;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Dedicated Worker for non-blocking single solves & polar sweeps
  let worker: Worker | null = null;
  try {
    worker = new Worker(new URL('../lib/simulations/airfoil/worker.ts', import.meta.url), {
      type: 'module',
    });
  } catch (err) {
    console.error('Failed to spawn airfoil Web Worker:', err);
  }

  // Sliders log mappings for Re
  const reFromSlider = (t: number) => Math.pow(10, 4.7 + 2.3 * t); // 5e4 .. 1e7
  const sliderFromRe = (re: number) =>
    Math.max(0, Math.min(1, (Math.log10(Math.max(5e4, Math.min(1e7, re))) - 4.7) / 2.3));

  function getActiveAirfoilSpec(): AirfoilSpec {
    if (state.geomMode === 'naca4') {
      return { type: 'naca', code: buildNaca4Code(state.naca4.m, state.naca4.p, state.naca4.t) };
    }
    if (state.geomMode === 'naca5') {
      return { type: 'naca', code: state.naca5Code.trim() };
    }
    return {
      type: 'dat_text',
      name: state.datName || 'Custom Airfoil',
      format: 'auto',
      text: state.datText,
      repanel: state.repanel,
    };
  }

  function getActiveFlow(): {
    Re: number;
    Ma: number;
    qPa: number;
    chordM: number;
    Vms: number;
    tInfK: number;
    pInfPa: number;
  } {
    if (state.cardMode === 'tunnel') {
      if (state.tunnelSubMode === 'isa') {
        const fs = computeISAFlightState(state.flight);
        return {
          Re: Math.max(2e4, Math.min(2e7, fs.reynoldsL)),
          Ma: Math.min(0.65, fs.mach),
          qPa: fs.dynamicPressurePa,
          chordM: fs.chordLengthM,
          Vms: fs.airspeedMs,
          tInfK: state.flight.oatC + 273.15,
          pInfPa: fs.pressureHpa * 100,
        };
      }
      const wt = computeTunnelFlowCondition(state.tunnel);
      return {
        Re: Math.max(2e4, Math.min(2e7, wt.reynoldsC)),
        Ma: Math.min(0.65, wt.mach),
        qPa: wt.dynamicPressurePa,
        chordM: wt.chordLengthM,
        Vms: wt.velocityMs,
        tInfK: wt.tempC + 273.15,
        pInfPa: wt.pressureHpa * 100,
      };
    }
    // Card 01 defaults to reference sea-level air (T_inf = 300 K, P_inf = 101325 Pa matching thermal_bl.py)
    const a0 = 340.294;
    const rho0 = 1.225;
    const vRef = state.mach > 0.01 ? state.mach * a0 : 32;
    return {
      Re: state.reynolds,
      Ma: state.mach,
      qPa: 0.5 * rho0 * vRef * vRef,
      chordM: 1.0,
      Vms: vRef,
      tInfK: 300.0,
      pInfPa: 101325.0,
    };
  }

  function buildThermalInput(highRes: boolean): AirfoilThermalInput {
    const flow = getActiveFlow();
    return {
      chord_m: flow.chordM,
      T_inf: flow.tInfK,
      P_inf: flow.pInfPa,
      Re: flow.Re,
      thermal_bc: state.thermalBC,
      T_wall: state.tWallK,
      q_wall: state.qWallWm2,
      Pr: state.prOverride,
      Pr_t: state.prTurb,
      n_eta: highRes ? 160 : 90,
      substeps: highRes ? 2 : 1,
      include_recovery: state.includeRecovery,
    };
  }

  function renderCanvases() {
    drawAirfoilViewport(
      vp1Ctx!,
      vp1W,
      vp1H,
      lastValidResult,
      {
        blScale: state.blScale,
        showCpVectors: state.showCpVectors,
        showStreamlines: state.showStreamlines,
        showThermalField: state.thermalEnabled && state.showThermalField,
        thermalNormalScale: state.thermalNormalScale,
        thermal: state.thermalEnabled ? lastThermalResult : null,
        probeX: state.probeX,
      },
      !lastResultConverged
    );
    drawAirfoilCharts(vp2Ctx!, vp2W, vp2H, lastValidResult, {
      tab: state.chartTab,
      blMetric: state.blMetric,
      thermalView: state.thermalView,
      thermal: state.thermalEnabled ? lastThermalResult : null,
      showInviscidCp: state.showInviscidCp,
      probeX: state.probeX,
      polarPoints,
      currentAlpha: state.alphaDeg,
      currentCL: lastValidResult?.scalars.CL ?? null,
      currentCD: lastValidResult?.scalars.CD ?? null,
    });
  }

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const r1 = vp1Canvas!.getBoundingClientRect();
    vp1W = r1.width;
    vp1H = r1.height;
    vp1Canvas!.width = Math.max(1, Math.floor(vp1W * dpr));
    vp1Canvas!.height = Math.max(1, Math.floor(vp1H * dpr));
    vp1Ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    const r2 = vp2Canvas!.getBoundingClientRect();
    vp2W = r2.width;
    vp2H = r2.height;
    vp2Canvas!.width = Math.max(1, Math.floor(vp2W * dpr));
    vp2Canvas!.height = Math.max(1, Math.floor(vp2H * dpr));
    vp2Ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    renderCanvases();
  }

  function renderAlerts(res: AirfoilSolveResult) {
    const container = el('af-alerts-bar');
    if (!container) return;
    const thWarnings = state.thermalEnabled && lastThermalResult ? lastThermalResult.warnings : [];
    if (res.alerts.length === 0 && thWarnings.length === 0) {
      container.innerHTML =
        `<span class="inline-flex items-center gap-1.5 border border-[#1f7a4d]/40 bg-[#1f7a4d]/10 px-2.5 py-1 font-mono text-[10px] text-[#1f7a4d] dark:border-[#65c18c]/40 dark:bg-[#65c18c]/10 dark:text-[#65c18c]">` +
        `<span class="h-1.5 w-1.5 bg-current"></span>ATTACHED · SUBSONIC · CONVERGED</span>`;
      return;
    }

    const aeroHtml = res.alerts
      .map((a) => {
        const cls =
          a.severity === 'critical'
            ? 'border-[#b82929]/50 bg-[#b82929]/10 text-[#b82929] dark:border-[#ef6b6b]/50 dark:bg-[#ef6b6b]/10 dark:text-[#ef6b6b]'
            : a.severity === 'warning'
              ? 'border-[#c85a2b]/50 bg-[#c85a2b]/10 text-[#c85a2b] dark:border-[#e88d55]/50 dark:bg-[#e88d55]/10 dark:text-[#e88d55]'
              : 'border-[var(--border-strong)] bg-[var(--bg)] text-[var(--fg-muted)]';
        return `<span title="${a.detail.replace(/"/g, '&quot;')}" class="inline-flex items-center gap-1.5 border px-2.5 py-1 font-mono text-[10px] ${cls}"><span class="h-1.5 w-1.5 bg-current"></span><strong>${a.title}</strong></span>`;
      })
      .join('');

    const thHtml = thWarnings
      .map((w) => {
        const sideLbl = w.startsWith('upper') ? 'Thermal FLARE (Upper)' : 'Thermal FLARE (Lower)';
        return `<span title="${w.replace(/"/g, '&quot;')}" class="inline-flex items-center gap-1.5 border border-[#c85a2b]/50 bg-[#c85a2b]/10 px-2.5 py-1 font-mono text-[10px] text-[#c85a2b] dark:border-[#e88d55]/50 dark:bg-[#e88d55]/10 dark:text-[#e88d55]"><span class="h-1.5 w-1.5 bg-current"></span><strong>${sideLbl}</strong></span>`;
      })
      .join('');

    container.innerHTML = aeroHtml + thHtml;
  }

  function updateThermalTelemetry(th: AirfoilThermalResult | null) {
    const set = (id: string, text: string) => {
      const node = el(id);
      if (node) node.textContent = text;
    };
    if (!th) {
      set('af-th-out-q', '—');
      set('af-th-out-q-split', 'U: — · L: —');
      set('af-th-out-hmean', '—');
      set('af-th-out-nucmean', 'Nu_c = —');
      set('af-th-out-hstag', '—');
      set('af-th-out-nucstag', 'Nu_c,0 = —');
      set('af-th-out-twrange', '—');
      set('af-th-out-ebal', 'E_bal = —');
      return;
    }
    const sm = th.summary;
    set('af-th-out-q', `${sm.Q_total_W_per_m.toFixed(1)} W/m`);
    set('af-th-out-q-split', `U: ${sm.Q_upper_W_per_m.toFixed(1)} · L: ${sm.Q_lower_W_per_m.toFixed(1)}`);
    set('af-th-out-hmean', `${sm.h_mean_W_m2K.toFixed(2)} W/(m²·K)`);
    set('af-th-out-nucmean', `Nu_c = ${sm.Nu_c_mean.toFixed(1)}`);
    set('af-th-out-hstag', `${sm.h_stag_W_m2K.toFixed(2)} W/(m²·K)`);
    set('af-th-out-nucstag', `Nu_c,0 = ${sm.Nu_c_stag.toFixed(0)}`);
    set('af-th-out-twrange', `${sm.T_wall_min_K.toFixed(1)} – ${sm.T_wall_max_K.toFixed(1)} K`);
    if (th.include_recovery) {
      set('af-th-out-ebal', `T_aw recovery · Pr=${th.fluid.Pr.toFixed(3)}`);
    } else {
      const eMax = Math.max(sm.energy_err_upper, sm.energy_err_lower);
      set('af-th-out-ebal', `E_bal = ${Number.isFinite(eMax) ? eMax.toExponential(1) : '—'} · Pr=${th.fluid.Pr.toFixed(3)}`);
    }
    if (lastValidResult) renderAlerts(lastValidResult);
  }

  function updateTelemetry(res: AirfoilSolveResult) {
    const statusBadge = el('af-status-badge');
    if (statusBadge) {
      if (res.converged) {
        statusBadge.textContent = 'CONVERGED';
        statusBadge.className =
          'border border-[#1f7a4d]/50 bg-[#1f7a4d]/10 px-2.5 py-1 font-display text-[10px] font-medium uppercase tracking-[0.18em] text-[#1f7a4d] dark:border-[#65c18c]/50 dark:text-[#65c18c]';
      } else {
        statusBadge.textContent = 'UNCONVERGED';
        statusBadge.className =
          'border border-[#b82929]/50 bg-[#b82929]/10 px-2.5 py-1 font-display text-[10px] font-medium uppercase tracking-[0.18em] text-[#b82929] dark:border-[#ef6b6b]/50 dark:text-[#ef6b6b]';
      }
    }

    const resSpan = el('af-probe-readout');
    if (resSpan) {
      resSpan.textContent = `x/c = ${state.probeX.toFixed(2)} · ||R|| = ${
        res.residual_norm !== null ? res.residual_norm.toExponential(1) : '—'
      } (${res.iterations} it)`;
    }

    // Only overwrite scalar readouts when converged (keep last valid state visible on stall!)
    if (res.converged) {
      const s = res.scalars;
      const flow = getActiveFlow();
      const ld = s.CD > 1e-6 ? s.CL / s.CD : 0;

      const set = (id: string, text: string) => {
        const node = el(id);
        if (node) node.textContent = text;
      };

      set('af-out-cl', (s.CL >= 0 ? '+' : '−') + Math.abs(s.CL).toFixed(4));
      set('af-out-cd', s.CD.toFixed(5));
      set('af-out-cd-split', `f: ${s.CD_f.toFixed(5)} · p: ${s.CD_p.toFixed(5)}`);
      set('af-out-ld', ld.toFixed(1));
      set('af-out-cm', (s.Cm >= 0 ? '+' : '−') + Math.abs(s.Cm).toFixed(4));
      set(
        'af-out-xtr',
        `${s.x_tr_top !== null ? s.x_tr_top.toFixed(2) : '—'} / ${s.x_tr_bot !== null ? s.x_tr_bot.toFixed(2) : '—'}`
      );

      const lbl6 = el('af-lbl-6');
      const val6 = el('af-out-6');
      const sub6 = el('af-sub-6');
      if (state.cardMode === 'tunnel') {
        const liftNm = flow.qPa * flow.chordM * s.CL;
        const dragNm = flow.qPa * flow.chordM * s.CD;
        if (lbl6) lbl6.innerHTML = 'Loads <span class="normal-case">L&prime; / D&prime;</span>';
        if (val6) val6.textContent = `${liftNm.toFixed(0)} / ${dragNm.toFixed(1)}`;
        if (sub6) sub6.textContent = `N/m (q = ${(flow.qPa / 1000).toFixed(2)} kPa)`;
      } else {
        if (lbl6) lbl6.innerHTML = 'Critical <span class="normal-case">M<sub>crit</sub></span>';
        if (val6) val6.textContent = res.mach_crit !== null && res.mach_crit !== undefined ? `M ${res.mach_crit.toFixed(2)}` : '—';
        if (sub6) sub6.textContent = `Cp_min = ${res.cp_min?.toFixed(2) ?? '—'}`;
      }
    }

    renderAlerts(res);
  }

  function updateAtmosphereBanner() {
    const flow = getActiveFlow();
    const set = (id: string, text: string) => {
      const node = el(id);
      if (node) node.textContent = text;
    };

    if (state.tunnelSubMode === 'isa') {
      const fs = computeISAFlightState(state.flight);
      set('af-wt-rho', `${fs.densityKgM3.toFixed(3)} kg/m³`);
      set('af-wt-p', `${fs.pressureHpa.toFixed(1)} hPa`);
      set('af-wt-nu', `${fmtSci(fs.nuM2S)} m²/s`);
      set('af-wt-q', `${fs.dynamicPressureKpa.toFixed(2)} kPa`);
      set('af-wt-m', `M ${fs.mach.toFixed(2)}`);
      set('af-wt-re', fmtSci(flow.Re));
      const altFt = Math.round(fs.altitudeM / 0.3048);
      set('af-val-alt', `${altFt.toLocaleString('en-US')} ft · ${fs.flightLevel}`);
      set('af-val-oat', `${fs.oatC >= 0 ? '+' : '−'}${Math.abs(fs.oatC).toFixed(1)} °C`);
      set('af-val-isa-speed', `${fs.airspeedMs.toFixed(1)} m/s TAS`);
      set('af-val-isa-chord', `${fs.chordLengthM.toFixed(2)} m`);
    } else {
      const wt = computeTunnelFlowCondition(state.tunnel);
      set('af-wt-rho', `${wt.densityKgM3.toFixed(3)} kg/m³`);
      set('af-wt-p', `${wt.pressureHpa.toFixed(1)} hPa`);
      set('af-wt-nu', `${fmtSci(wt.nuM2S)} m²/s`);
      set('af-wt-q', `${wt.dynamicPressureKpa.toFixed(2)} kPa`);
      set('af-wt-m', `M ${wt.mach.toFixed(2)}`);
      set('af-wt-re', fmtSci(flow.Re));
      set('af-val-wt-v', `${wt.velocityMs.toFixed(1)} m/s`);
      set('af-val-wt-c', `${wt.chordLengthM.toFixed(2)} m`);
      set('af-val-wt-t', `${wt.tempC >= 0 ? '+' : '−'}${Math.abs(wt.tempC).toFixed(1)} °C`);
      set('af-val-wt-p', `${wt.pressureHpa.toFixed(0)} hPa`);
    }
  }

  function syncUI() {
    // Card tabs
    root!.querySelectorAll<HTMLButtonElement>('[data-af-card]').forEach((btn) => {
      const active = btn.dataset.afCard === state.cardMode;
      btn.setAttribute('aria-selected', String(active));
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });
    const flipLabel = el('af-flip-label');
    if (flipLabel) {
      flipLabel.textContent =
        state.cardMode === 'tunnel' ? 'Back to Geometry & Adim. Card' : 'Flip to Wind Tunnel / ISA Card';
    }

    // Geometry mode panels
    root!.querySelectorAll<HTMLButtonElement>('[data-af-gmode]').forEach((btn) => {
      const active = btn.dataset.afGmode === state.geomMode;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
      btn.classList.toggle('border-[var(--border)]', !active);
    });
    el('af-panel-naca4')?.classList.toggle('hidden', state.geomMode !== 'naca4');
    el('af-panel-naca5')?.classList.toggle('hidden', state.geomMode !== 'naca5');
    el('af-panel-dat')?.classList.toggle('hidden', state.geomMode !== 'dat');

    // Preset highlight
    root!.querySelectorAll<HTMLButtonElement>('[data-af-preset]').forEach((btn) => {
      const active = btn.dataset.afPreset === state.presetId;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
      btn.classList.toggle('border-[var(--border)]', !active);
    });

    // NACA 4 sliders & code
    const codeBadge = el('af-naca-badge');
    if (codeBadge) {
      codeBadge.textContent =
        state.geomMode === 'naca4'
          ? `NACA ${buildNaca4Code(state.naca4.m, state.naca4.p, state.naca4.t)}`
          : state.geomMode === 'naca5'
            ? `NACA ${state.naca5Code}`
            : state.datName || 'Custom .dat';
    }
    const setText = (id: string, txt: string) => {
      const n = el(id);
      if (n) n.textContent = txt;
    };
    const setVal = (id: string, v: string) => {
      const n = el<HTMLInputElement>(id);
      if (n && document.activeElement !== n) n.value = v;
    };

    setVal('af-slider-m', String(state.naca4.m));
    setVal('af-slider-p', String(state.naca4.p));
    setVal('af-slider-t', String(state.naca4.t));
    setText('af-val-m', `${state.naca4.m}%`);
    setText('af-val-p', `${state.naca4.p * 10}%`);
    setText('af-val-t', `${state.naca4.t}%`);

    // Repanel buttons
    root!.querySelectorAll<HTMLButtonElement>('[data-af-repanel]').forEach((btn) => {
      const active = btn.dataset.afRepanel === state.repanel;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    // Dimensionless controls
    setVal('af-slider-alpha', state.alphaDeg.toFixed(1));
    setVal('af-input-alpha', state.alphaDeg.toFixed(1));
    setVal('af-slider-re', sliderFromRe(state.reynolds).toFixed(4));
    setVal('af-slider-mach', state.mach.toFixed(2));
    setVal('af-slider-ncrit', state.ncrit.toFixed(1));
    setText('af-val-alpha', `${state.alphaDeg >= 0 ? '+' : '−'}${Math.abs(state.alphaDeg).toFixed(1)}°`);
    setText('af-val-re', fmtSci(state.reynolds));
    setText('af-val-mach', `M ${state.mach.toFixed(2)}`);
    setText('af-val-ncrit', state.ncrit.toFixed(1));

    // Transition controls
    root!.querySelectorAll<HTMLButtonElement>('[data-af-trmode]').forEach((btn) => {
      const active = (btn.dataset.afTrmode === 'forced') === state.forcedTrip;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
      btn.classList.toggle('border-[var(--border)]', !active);
    });
    el('af-forced-wrap')?.classList.toggle('hidden', !state.forcedTrip);
    el('af-free-wrap')?.classList.toggle('hidden', state.forcedTrip);
    setVal('af-slider-xtr-u', state.tripUpper.toFixed(2));
    setVal('af-slider-xtr-l', state.tripLower.toFixed(2));
    setText('af-val-xtr-u', `${state.tripUpper.toFixed(2)} c`);
    setText('af-val-xtr-l', `${state.tripLower.toFixed(2)} c`);

    // Tunnel submode
    root!.querySelectorAll<HTMLButtonElement>('[data-af-wtsub]').forEach((btn) => {
      const active = btn.dataset.afWtsub === state.tunnelSubMode;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });
    el('af-wt-direct-panel')?.classList.toggle('hidden', state.tunnelSubMode !== 'direct');
    el('af-wt-isa-panel')?.classList.toggle('hidden', state.tunnelSubMode !== 'isa');
    setVal('af-slider-wt-v', String(state.tunnel.velocityMs));
    setVal('af-slider-wt-c', state.tunnel.chordLengthM.toFixed(2));
    setVal('af-slider-wt-t', String(state.tunnel.tempC));
    setVal('af-slider-wt-p', String(Math.round(state.tunnel.pressurePa / 100)));
    setVal('af-slider-alt', String(Math.round(state.flight.altitudeM / 0.3048)));
    setVal('af-slider-oat', state.flight.oatC.toFixed(1));
    setVal('af-slider-isa-speed', String(Math.round(state.flight.speedMode === 'cas' ? state.flight.casMs : state.flight.tasMs)));
    setVal('af-slider-isa-chord', state.flight.chordLengthM.toFixed(2));
    root!.querySelectorAll<HTMLButtonElement>('[data-af-spdmode]').forEach((btn) => {
      const active = btn.dataset.afSpdmode === state.flight.speedMode;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });
    updateAtmosphereBanner();

    // Chart tabs & toggles
    root!.querySelectorAll<HTMLButtonElement>('[data-af-tab]').forEach((btn) => {
      const active = btn.dataset.afTab === state.chartTab;
      btn.setAttribute('aria-selected', String(active));
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });
    el('af-ctrl-cp-inv')?.classList.toggle('hidden', state.chartTab !== 'cp');
    el('af-ctrl-bl-metric')?.classList.toggle('hidden', state.chartTab !== 'bl');
    el('af-ctrl-thermal-view')?.classList.toggle('hidden', state.chartTab !== 'thermal');
    el('af-polar-bar')?.classList.toggle('hidden', state.chartTab !== 'polar');

    root!.querySelectorAll<HTMLButtonElement>('[data-af-blm]').forEach((btn) => {
      const active = btn.dataset.afBlm === state.blMetric;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    root!.querySelectorAll<HTMLButtonElement>('[data-af-thv]').forEach((btn) => {
      const active = btn.dataset.afThv === state.thermalView;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    // Thermal BL controls & source tag
    const thToggle = el<HTMLButtonElement>('af-btn-thermal-toggle');
    if (thToggle) {
      thToggle.setAttribute('aria-pressed', String(state.thermalEnabled));
      thToggle.textContent = state.thermalEnabled ? 'Thermal BL: ON' : 'Thermal BL: OFF';
      thToggle.classList.toggle('bg-[var(--accent-strong)]', state.thermalEnabled);
      thToggle.classList.toggle('text-[var(--accent-contrast)]', state.thermalEnabled);
      thToggle.classList.toggle('border-[var(--accent-strong)]', state.thermalEnabled);
      thToggle.classList.toggle('bg-[var(--bg-elevated)]', !state.thermalEnabled);
      thToggle.classList.toggle('text-[var(--fg)]', !state.thermalEnabled);
    }
    el('af-thermal-controls')?.classList.toggle('hidden', !state.thermalEnabled);
    el('af-thermal-kpis')?.classList.toggle('hidden', !state.thermalEnabled);
    const flow = getActiveFlow();
    setText(
      'af-thermal-src-tag',
      `c = ${flow.chordM.toFixed(2)} m · T_∞ = ${flow.tInfK.toFixed(1)} K · P_∞ = ${(flow.pInfPa / 100).toFixed(0)} hPa`
    );
    root!.querySelectorAll<HTMLButtonElement>('[data-af-thbc]').forEach((btn) => {
      const active = btn.dataset.afThbc === state.thermalBC;
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
      btn.classList.toggle('border-[var(--border)]', !active);
    });
    el('af-th-tw-wrap')?.classList.toggle('hidden', state.thermalBC !== 'const_temp');
    el('af-th-qw-wrap')?.classList.toggle('hidden', state.thermalBC !== 'const_flux');
    setVal('af-slider-tw', String(Math.round(state.tWallK)));
    setVal('af-input-tw', String(Math.round(state.tWallK)));
    setVal('af-slider-qw', String(Math.round(state.qWallWm2)));
    setVal('af-input-qw', String(Math.round(state.qWallWm2)));
    setVal('af-slider-prt', state.prTurb.toFixed(2));
    setText('af-val-prt', state.prTurb.toFixed(2));
    const chkRec = el<HTMLInputElement>('af-chk-recovery');
    if (chkRec) chkRec.checked = state.includeRecovery;

    el('af-select-blscale')?.classList.toggle('hidden', state.thermalEnabled && state.showThermalField);
    el('af-select-thscale')?.classList.toggle('hidden', !(state.thermalEnabled && state.showThermalField));

    const toggleStyle = (btnId: string, on: boolean) => {
      const btn = el<HTMLButtonElement>(btnId);
      if (!btn) return;
      btn.classList.toggle('border-[var(--accent-strong)]', on);
      btn.classList.toggle('text-[var(--fg)]', on);
      btn.classList.toggle('bg-[var(--bg-subtle)]', on);
      btn.classList.toggle('border-[var(--border)]', !on);
      btn.classList.toggle('text-[var(--fg-muted)]', !on);
    };
    toggleStyle('af-btn-thermal-overlay', state.thermalEnabled && state.showThermalField);
    toggleStyle('af-btn-cpvec', state.showCpVectors);
    toggleStyle('af-btn-stream', state.showStreamlines);
    toggleStyle('af-btn-cpinv', state.showInviscidCp);
  }

  function scheduleThermalOnly(highRes: boolean, delayMs = 0) {
    if (!state.thermalEnabled) return;
    if (thermalDebounceTimer !== null) {
      window.clearTimeout(thermalDebounceTimer);
      thermalDebounceTimer = null;
    }
    const fire = () => {
      if (!worker || !lastValidResult?.converged) return;
      const id = ++solveSeq;
      latestDispatchedThermal = id;
      const req: WorkerRequest = {
        type: 'solve_thermal',
        id,
        thermal: buildThermalInput(highRes),
      };
      worker.postMessage(req);
    };
    if (delayMs > 0) thermalDebounceTimer = window.setTimeout(fire, delayMs);
    else fire();
  }

  function scheduleSolve(highRes: boolean, delayMs = 0) {
    if (debounceTimer !== null) {
      window.clearTimeout(debounceTimer);
      debounceTimer = null;
    }
    const fire = () => {
      if (!worker) return;
      const flow = getActiveFlow();
      const id = ++solveSeq;
      latestDispatchedSolve = id;
      if (state.thermalEnabled) latestDispatchedThermal = id;
      const badge = el('af-status-badge');
      if (badge) badge.textContent = 'SOLVING…';
      const req: WorkerRequest = {
        type: 'solve',
        id,
        input: {
          airfoil: getActiveAirfoilSpec(),
          alpha_deg: state.alphaDeg,
          Re: flow.Re,
          Ma: flow.Ma,
          ncrit: state.ncrit,
          npanel: highRes ? 199 : 120,
          viscous: true,
          repanel: state.repanel,
          forced_transition: state.forcedTrip
            ? { upper: state.tripUpper, lower: state.tripLower }
            : undefined,
        },
        thermal: state.thermalEnabled ? buildThermalInput(highRes) : undefined,
      };
      worker.postMessage(req);
    };
    if (delayMs > 0) debounceTimer = window.setTimeout(fire, delayMs);
    else fire();
  }

  function startPolarSweep() {
    if (!worker || polarRunning) return;
    const flow = getActiveFlow();
    const minA = Math.max(-14, Math.min(20, state.polarMin));
    const maxA = Math.max(minA + 1, Math.min(22, state.polarMax));
    const step = Math.max(0.5, Math.min(4, state.polarStep));
    const alphas: number[] = [];
    for (let a = minA; a <= maxA + 1e-6; a += step) {
      alphas.push(Number(a.toFixed(2)));
    }
    polarPoints = [];
    polarRunning = true;
    activePolarId = ++solveSeq;

    const btn = el<HTMLButtonElement>('af-btn-polar');
    if (btn) btn.textContent = 'Cancel Polar';
    const prog = el('af-polar-progress');
    if (prog) prog.textContent = `0 / ${alphas.length}`;
    const bar = el('af-polar-fill');
    if (bar) bar.style.width = '0%';

    const req: WorkerRequest = {
      type: 'polar',
      id: activePolarId,
      input: {
        airfoil: getActiveAirfoilSpec(),
        alphas_deg: alphas,
        Re: flow.Re,
        Ma: flow.Ma,
        ncrit: state.ncrit,
        npanel: 140,
        repanel: state.repanel,
        forced_transition: state.forcedTrip
          ? { upper: state.tripUpper, lower: state.tripLower }
          : undefined,
      },
    };
    worker.postMessage(req);
    renderCanvases();
  }

  function cancelPolarSweep() {
    if (!worker || !polarRunning) return;
    worker.postMessage({ type: 'cancel', id: activePolarId } satisfies WorkerRequest);
    polarRunning = false;
    const btn = el<HTMLButtonElement>('af-btn-polar');
    if (btn) btn.textContent = 'Run Polar';
  }

  // Worker message handler
  if (worker) {
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const msg = e.data;
      if (msg.type === 'solve_done') {
        if (msg.id < latestDispatchedSolve) return; // Discard stale out-of-order solve
        const res = msg.result;
        if (res.converged) {
          lastValidResult = res;
          lastResultConverged = true;
          if (msg.thermal !== undefined && msg.id >= latestDispatchedThermal) {
            lastThermalResult = msg.thermal;
            updateThermalTelemetry(lastThermalResult);
          }
        } else {
          lastResultConverged = false;
          if (!lastValidResult && res.geometry.x.length > 0) {
            lastValidResult = res;
          }
        }
        updateTelemetry(res);
        renderCanvases();
      } else if (msg.type === 'thermal_done') {
        if (msg.id < latestDispatchedThermal) return; // Discard stale out-of-order thermal solve
        if (msg.result) {
          lastThermalResult = msg.result;
          updateThermalTelemetry(lastThermalResult);
        } else if (msg.message) {
          console.warn(msg.message);
        }
        renderCanvases();
      } else if (msg.type === 'polar_progress' && msg.id === activePolarId) {
        polarPoints.push(msg.point);
        const pct = Math.round((msg.completed / msg.total) * 100);
        const prog = el('af-polar-progress');
        if (prog) prog.textContent = `${msg.completed} / ${msg.total}`;
        const bar = el('af-polar-fill');
        if (bar) bar.style.width = `${pct}%`;
        if (state.chartTab === 'polar') renderCanvases();
      } else if (msg.type === 'polar_done' && msg.id === activePolarId) {
        polarRunning = false;
        if (!msg.cancelled) polarPoints = msg.points;
        const btn = el<HTMLButtonElement>('af-btn-polar');
        if (btn) btn.textContent = 'Run Polar';
        const convCount = polarPoints.filter((p) => p.converged).length;
        const prog = el('af-polar-progress');
        if (prog) prog.textContent = `${convCount}/${polarPoints.length} converged`;
        renderCanvases();
      } else if (msg.type === 'error') {
        if (msg.id === activePolarId) {
          polarRunning = false;
          const btn = el<HTMLButtonElement>('af-btn-polar');
          if (btn) btn.textContent = 'Run Polar';
        }
        const badge = el('af-status-badge');
        if (badge) badge.textContent = 'ERROR';
        const alerts = el('af-alerts-bar');
        if (alerts) {
          alerts.innerHTML = `<span class="inline-flex items-center gap-1.5 border border-[#b82929]/50 bg-[#b82929]/10 px-2.5 py-1 font-mono text-[10px] text-[#b82929] dark:text-[#ef6b6b]"><strong>${msg.message}</strong></span>`;
        }
      }
    };
  }

  // Animated 3D card flip between Card 01 and Card 02 (matches BoundaryLayerLab)
  function switchCard(next: CardMode) {
    if (next === state.cardMode || isFlipping) return;
    state.cardMode = next;
    const isTunnel = next === 'tunnel';
    const indicator = el('af-mode-indicator');
    const scanline = el('af-mode-scanline');
    const deckDim = el('af-deck-dim')!;
    const deckTunnel = el('af-deck-tunnel')!;
    const outDeck = isTunnel ? deckDim : deckTunnel;
    const inDeck = isTunnel ? deckTunnel : deckDim;

    if (indicator) {
      if (!reducedMotion) {
        gsap.to(indicator, { xPercent: isTunnel ? 100 : 0, duration: 0.36, ease: 'power3.inOut' });
      } else {
        gsap.set(indicator, { xPercent: isTunnel ? 100 : 0 });
      }
    }

    if (reducedMotion) {
      outDeck.classList.add('hidden');
      inDeck.classList.remove('hidden');
      syncUI();
      scheduleSolve(true);
      return;
    }

    isFlipping = true;
    const tl = gsap.timeline({ onComplete: () => { isFlipping = false; } });
    if (scanline) {
      tl.fromTo(
        scanline,
        { scaleX: 0, transformOrigin: isTunnel ? 'left center' : 'right center', opacity: 1 },
        { scaleX: 1, duration: 0.26, ease: 'power3.inOut' },
        0
      ).to(
        scanline,
        { scaleX: 0, transformOrigin: isTunnel ? 'right center' : 'left center', duration: 0.26, ease: 'power3.out' },
        0.24
      );
    }
    tl.to(outDeck, {
      opacity: 0,
      rotateX: isTunnel ? -12 : 12,
      y: -8,
      duration: 0.18,
      ease: 'power2.in',
      onComplete: () => {
        outDeck.classList.add('hidden');
        gsap.set(outDeck, { clearProps: 'transform,opacity' });
        inDeck.classList.remove('hidden');
        syncUI();
        scheduleSolve(true);
      },
    }, 0);
    tl.fromTo(
      inDeck,
      { opacity: 0, rotateX: isTunnel ? 12 : -12, y: 10 },
      { opacity: 1, rotateX: 0, y: 0, duration: 0.32, ease: 'power3.out', clearProps: 'transform,opacity' },
      0.19
    );
  }

  // Event wiring helper with automatic cleanup
  const listeners: Array<() => void> = [];
  const on = <K extends keyof HTMLElementEventMap>(
    target: EventTarget | null | undefined,
    type: K | string,
    fn: EventListenerOrEventListenerObject,
    opts?: AddEventListenerOptions
  ) => {
    if (!target) return;
    target.addEventListener(type, fn, opts);
    listeners.push(() => target.removeEventListener(type, fn, opts));
  };

  // Card switch
  root.querySelectorAll<HTMLButtonElement>('[data-af-card]').forEach((btn) => {
    on(btn, 'click', () => {
      const m = btn.dataset.afCard as CardMode;
      if (m) switchCard(m);
    });
  });
  on(el('af-btn-flip'), 'click', () => {
    switchCard(state.cardMode === 'dimensionless' ? 'tunnel' : 'dimensionless');
  });

  // Geometry mode & presets
  root.querySelectorAll<HTMLButtonElement>('[data-af-gmode]').forEach((btn) => {
    on(btn, 'click', () => {
      state.geomMode = btn.dataset.afGmode as GeometryMode;
      state.presetId = '';
      syncUI();
      scheduleSolve(true);
    });
  });
  root.querySelectorAll<HTMLButtonElement>('[data-af-preset]').forEach((btn) => {
    on(btn, 'click', () => {
      const p = AIRFOIL_PRESETS.find((x) => x.id === btn.dataset.afPreset);
      if (!p) return;
      state.presetId = p.id;
      state.alphaDeg = p.defaultAlphaDeg;
      state.reynolds = p.defaultRe;
      state.mach = p.defaultMa;
      if (p.spec.type === 'naca') {
        if (p.spec.code.length === 4) {
          state.geomMode = 'naca4';
          state.naca4 = {
            m: Number(p.spec.code[0]),
            p: Number(p.spec.code[1]),
            t: Number(p.spec.code.slice(2)),
          };
        } else {
          state.geomMode = 'naca5';
          state.naca5Code = p.spec.code;
        }
      } else if (p.spec.type === 'dat_text') {
        state.geomMode = 'dat';
        state.datName = p.spec.name ?? p.label;
        state.datText = p.spec.text;
        const ta = el<HTMLTextAreaElement>('af-dat-textarea');
        if (ta) ta.value = p.spec.text;
      }
      polarPoints = [];
      syncUI();
      scheduleSolve(true);
    });
  });

  // NACA 4 sliders
  const bindNaca4 = (id: string, key: 'm' | 'p' | 't') => {
    const s = el<HTMLInputElement>(id);
    on(s, 'input', () => {
      state.naca4[key] = Number(s!.value);
      state.presetId = '';
      syncUI();
      scheduleSolve(false, 40);
    });
    on(s, 'change', () => scheduleSolve(true));
  };
  bindNaca4('af-slider-m', 'm');
  bindNaca4('af-slider-p', 'p');
  bindNaca4('af-slider-t', 't');

  // NACA 5 input
  on(el('af-btn-naca5'), 'click', () => {
    const inp = el<HTMLInputElement>('af-input-naca5');
    if (!inp) return;
    state.naca5Code = inp.value.trim();
    state.presetId = '';
    polarPoints = [];
    syncUI();
    scheduleSolve(true);
  });

  // Custom .dat text / file upload / repanel
  root.querySelectorAll<HTMLButtonElement>('[data-af-repanel]').forEach((btn) => {
    on(btn, 'click', () => {
      state.repanel = btn.dataset.afRepanel as RepanelMode;
      syncUI();
      scheduleSolve(true);
    });
  });
  on(el('af-btn-apply-dat'), 'click', () => {
    const ta = el<HTMLTextAreaElement>('af-dat-textarea');
    if (!ta) return;
    state.datText = ta.value;
    state.datName = ta.value.trim().split(/\r?\n/)[0]?.slice(0, 28) || 'Custom .dat';
    state.geomMode = 'dat';
    state.presetId = '';
    polarPoints = [];
    syncUI();
    scheduleSolve(true);
  });
  on(el('af-dat-file'), 'change', (ev: Event) => {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    file.text().then((txt) => {
      state.datText = txt;
      state.datName = file.name.replace(/\.dat$/i, '');
      state.geomMode = 'dat';
      state.presetId = '';
      const ta = el<HTMLTextAreaElement>('af-dat-textarea');
      if (ta) ta.value = txt;
      polarPoints = [];
      syncUI();
      scheduleSolve(true);
    });
  });

  // Alpha, Re, Mach, Ncrit
  const alphaSlider = el<HTMLInputElement>('af-slider-alpha');
  const alphaInput = el<HTMLInputElement>('af-input-alpha');
  on(alphaSlider, 'input', () => {
    state.alphaDeg = Number(alphaSlider!.value);
    syncUI();
    scheduleSolve(false, 45);
  });
  on(alphaSlider, 'change', () => scheduleSolve(true));
  on(alphaInput, 'input', () => {
    const v = parseFloat(alphaInput!.value);
    if (!Number.isFinite(v)) return;
    state.alphaDeg = Math.max(-15, Math.min(24, v));
    syncUI();
    scheduleSolve(false, 90);
  });
  on(alphaInput, 'change', () => scheduleSolve(true));

  const reSlider = el<HTMLInputElement>('af-slider-re');
  on(reSlider, 'input', () => {
    state.reynolds = reFromSlider(Number(reSlider!.value));
    syncUI();
    scheduleSolve(false, 50);
  });
  on(reSlider, 'change', () => scheduleSolve(true));

  const machSlider = el<HTMLInputElement>('af-slider-mach');
  on(machSlider, 'input', () => {
    state.mach = Number(machSlider!.value);
    syncUI();
    scheduleSolve(false, 50);
  });
  on(machSlider, 'change', () => scheduleSolve(true));

  const ncritSlider = el<HTMLInputElement>('af-slider-ncrit');
  on(ncritSlider, 'input', () => {
    state.ncrit = Number(ncritSlider!.value);
    syncUI();
    scheduleSolve(false, 50);
  });
  on(ncritSlider, 'change', () => scheduleSolve(true));

  // Transition mode
  root.querySelectorAll<HTMLButtonElement>('[data-af-trmode]').forEach((btn) => {
    on(btn, 'click', () => {
      state.forcedTrip = btn.dataset.afTrmode === 'forced';
      syncUI();
      scheduleSolve(true);
    });
  });
  const bindTrip = (id: string, key: 'tripUpper' | 'tripLower') => {
    const s = el<HTMLInputElement>(id);
    on(s, 'input', () => {
      state[key] = Number(s!.value);
      syncUI();
      scheduleSolve(false, 55);
    });
    on(s, 'change', () => scheduleSolve(true));
  };
  bindTrip('af-slider-xtr-u', 'tripUpper');
  bindTrip('af-slider-xtr-l', 'tripLower');

  // Card 02: Wind Tunnel / ISA Flight
  root.querySelectorAll<HTMLButtonElement>('[data-af-wtsub]').forEach((btn) => {
    on(btn, 'click', () => {
      state.tunnelSubMode = btn.dataset.afWtsub as TunnelSubMode;
      syncUI();
      scheduleSolve(true);
    });
  });
  const bindWt = (id: string, apply: (v: number) => void) => {
    const s = el<HTMLInputElement>(id);
    on(s, 'input', () => {
      apply(Number(s!.value));
      syncUI();
      scheduleSolve(false, 60);
    });
    on(s, 'change', () => scheduleSolve(true));
  };
  bindWt('af-slider-wt-v', (v) => { state.tunnel.velocityMs = v; });
  bindWt('af-slider-wt-c', (v) => { state.tunnel.chordLengthM = v; });
  bindWt('af-slider-wt-t', (v) => { state.tunnel.tempC = v; });
  bindWt('af-slider-wt-p', (v) => { state.tunnel.pressurePa = v * 100; });

  bindWt('af-slider-alt', (v) => {
    const prevIsa = getISAStandardAtAltitude(state.flight.altitudeM).isaTempC;
    const dIsa = state.flight.oatC - prevIsa;
    const nextAltM = v * 0.3048;
    state.flight.altitudeM = nextAltM;
    const nextIsa = getISAStandardAtAltitude(nextAltM).isaTempC;
    state.flight.oatC = Math.max(-75, Math.min(45, Math.round((nextIsa + dIsa) * 2) / 2));
  });
  bindWt('af-slider-oat', (v) => { state.flight.oatC = v; });
  bindWt('af-slider-isa-speed', (v) => {
    if (state.flight.speedMode === 'cas') state.flight.casMs = v;
    else state.flight.tasMs = v;
  });
  bindWt('af-slider-isa-chord', (v) => { state.flight.chordLengthM = v; });
  on(el('af-btn-isa-reset'), 'click', () => {
    state.flight.oatC = Math.round(getISAStandardAtAltitude(state.flight.altitudeM).isaTempC * 2) / 2;
    syncUI();
    scheduleSolve(true);
  });
  root.querySelectorAll<HTMLButtonElement>('[data-af-spdmode]').forEach((btn) => {
    on(btn, 'click', () => {
      const m = btn.dataset.afSpdmode as AirspeedInputMode;
      const cur = computeISAFlightState(state.flight);
      state.flight.casMs = Math.round(cur.casMs);
      state.flight.tasMs = Math.round(cur.airspeedMs);
      state.flight.speedMode = m;
      syncUI();
      scheduleSolve(true);
    });
  });

  // Viewport overlays & tabs
  const enableThermalAndSolve = (showField = false) => {
    if (!state.thermalEnabled) {
      state.thermalEnabled = true;
      if (showField) state.showThermalField = true;
      syncUI();
      scheduleThermalOnly(true);
      return true;
    }
    return false;
  };

  on(el('af-btn-thermal-toggle'), 'click', () => {
    state.thermalEnabled = !state.thermalEnabled;
    if (state.thermalEnabled) {
      state.showThermalField = true;
      syncUI();
      scheduleThermalOnly(true);
    } else {
      syncUI();
      if (lastValidResult) renderAlerts(lastValidResult);
      renderCanvases();
    }
  });
  on(el('af-btn-thermal-overlay'), 'click', () => {
    if (enableThermalAndSolve(true)) return;
    state.showThermalField = !state.showThermalField;
    syncUI();
    renderCanvases();
  });
  on(el('af-select-thscale'), 'change', (ev: Event) => {
    state.thermalNormalScale = Number((ev.target as HTMLSelectElement).value);
    renderCanvases();
  });
  on(el('af-btn-cpvec'), 'click', () => {
    state.showCpVectors = !state.showCpVectors;
    syncUI();
    renderCanvases();
  });
  on(el('af-btn-stream'), 'click', () => {
    state.showStreamlines = !state.showStreamlines;
    syncUI();
    renderCanvases();
  });
  on(el('af-btn-cpinv'), 'click', () => {
    state.showInviscidCp = !state.showInviscidCp;
    syncUI();
    renderCanvases();
  });
  on(el('af-select-blscale'), 'change', (ev: Event) => {
    state.blScale = Number((ev.target as HTMLSelectElement).value);
    renderCanvases();
  });
  root.querySelectorAll<HTMLButtonElement>('[data-af-tab]').forEach((btn) => {
    on(btn, 'click', () => {
      state.chartTab = btn.dataset.afTab as ChartTab;
      if (state.chartTab === 'thermal' && !state.thermalEnabled) {
        state.thermalEnabled = true;
        state.showThermalField = true;
        syncUI();
        scheduleThermalOnly(true);
        renderCanvases();
        return;
      }
      syncUI();
      renderCanvases();
    });
  });
  root.querySelectorAll<HTMLButtonElement>('[data-af-blm]').forEach((btn) => {
    on(btn, 'click', () => {
      state.blMetric = btn.dataset.afBlm as BLSecondaryMetric;
      syncUI();
      renderCanvases();
    });
  });
  root.querySelectorAll<HTMLButtonElement>('[data-af-thv]').forEach((btn) => {
    on(btn, 'click', () => {
      state.thermalView = btn.dataset.afThv as ThermalChartView;
      syncUI();
      renderCanvases();
    });
  });

  // Thermal BL BC & parameter controls (cached aero: zero mfoil re-run!)
  root.querySelectorAll<HTMLButtonElement>('[data-af-thbc]').forEach((btn) => {
    on(btn, 'click', () => {
      state.thermalBC = btn.dataset.afThbc as ThermalBC;
      syncUI();
      scheduleThermalOnly(true);
    });
  });
  const twSlider = el<HTMLInputElement>('af-slider-tw');
  const twInput = el<HTMLInputElement>('af-input-tw');
  on(twSlider, 'input', () => {
    state.tWallK = Number(twSlider!.value);
    syncUI();
    scheduleThermalOnly(false, 25);
  });
  on(twSlider, 'change', () => scheduleThermalOnly(true));
  on(twInput, 'input', () => {
    const v = parseFloat(twInput!.value);
    if (!Number.isFinite(v)) return;
    state.tWallK = Math.max(200, Math.min(600, v));
    syncUI();
    scheduleThermalOnly(false, 45);
  });
  on(twInput, 'change', () => scheduleThermalOnly(true));

  const qwSlider = el<HTMLInputElement>('af-slider-qw');
  const qwInput = el<HTMLInputElement>('af-input-qw');
  on(qwSlider, 'input', () => {
    state.qWallWm2 = Number(qwSlider!.value);
    syncUI();
    scheduleThermalOnly(false, 25);
  });
  on(qwSlider, 'change', () => scheduleThermalOnly(true));
  on(qwInput, 'input', () => {
    const v = parseFloat(qwInput!.value);
    if (!Number.isFinite(v)) return;
    state.qWallWm2 = Math.max(-5000, Math.min(15000, v));
    syncUI();
    scheduleThermalOnly(false, 45);
  });
  on(qwInput, 'change', () => scheduleThermalOnly(true));

  const prInput = el<HTMLInputElement>('af-input-pr');
  on(prInput, 'input', () => {
    const raw = prInput!.value.trim();
    if (!raw) {
      state.prOverride = null;
      scheduleThermalOnly(false, 60);
      return;
    }
    const v = parseFloat(raw);
    if (Number.isFinite(v) && v >= 0.05 && v <= 20) {
      state.prOverride = v;
      scheduleThermalOnly(false, 60);
    }
  });
  on(prInput, 'change', () => scheduleThermalOnly(true));

  const prtSlider = el<HTMLInputElement>('af-slider-prt');
  on(prtSlider, 'input', () => {
    state.prTurb = Number(prtSlider!.value);
    syncUI();
    scheduleThermalOnly(false, 25);
  });
  on(prtSlider, 'change', () => scheduleThermalOnly(true));

  const recChk = el<HTMLInputElement>('af-chk-recovery');
  on(recChk, 'change', () => {
    state.includeRecovery = Boolean(recChk!.checked);
    scheduleThermalOnly(true);
  });

  // Polar sweep controls
  on(el('af-btn-polar'), 'click', () => {
    if (polarRunning) cancelPolarSweep();
    else startPolarSweep();
  });
  const bindPolar = (id: string, key: 'polarMin' | 'polarMax' | 'polarStep') => {
    const inp = el<HTMLInputElement>(id);
    on(inp, 'input', () => {
      const v = parseFloat(inp!.value);
      if (Number.isFinite(v)) state[key] = v;
    });
  };
  bindPolar('af-polar-min', 'polarMin');
  bindPolar('af-polar-max', 'polarMax');
  bindPolar('af-polar-step', 'polarStep');

  // Synchronized probe dragging across BOTH viewports (+ polar click-to-jump!)
  const updateProbe = (xFrac: number) => {
    state.probeX = xFrac;
    const resSpan = el('af-probe-readout');
    if (resSpan && lastValidResult) {
      resSpan.textContent = `x/c = ${state.probeX.toFixed(2)} · ||R|| = ${
        lastValidResult.residual_norm !== null ? lastValidResult.residual_norm.toExponential(1) : '—'
      } (${lastValidResult.iterations} it)`;
    }
    renderCanvases();
  };

  on(vp1Canvas, 'pointerdown', (e: Event) => {
    const pe = e as PointerEvent;
    draggingVp1 = true;
    const rect = vp1Canvas.getBoundingClientRect();
    updateProbe(screenXToAirfoilX(rect.width, rect.height, state.alphaDeg, pe.clientX - rect.left));
  });
  on(vp1Canvas, 'pointermove', (e: Event) => {
    const pe = e as PointerEvent;
    if (!draggingVp1 && pe.pointerType !== 'mouse') return;
    const rect = vp1Canvas.getBoundingClientRect();
    updateProbe(screenXToAirfoilX(rect.width, rect.height, state.alphaDeg, pe.clientX - rect.left));
  });
  on(vp2Canvas, 'pointerdown', (e: Event) => {
    const pe = e as PointerEvent;
    const rect = vp2Canvas.getBoundingClientRect();
    const ox = pe.clientX - rect.left;
    const oy = pe.clientY - rect.top;
    if (state.chartTab === 'polar') {
      const hitAlpha = hitTestPolarAlpha(rect.width, rect.height, polarPoints, ox, oy);
      if (hitAlpha !== null) {
        state.alphaDeg = hitAlpha;
        syncUI();
        scheduleSolve(true);
      }
      return;
    }
    draggingVp2 = true;
    updateProbe(chartScreenXToProbeX(rect.width, ox));
  });
  on(vp2Canvas, 'pointermove', (e: Event) => {
    const pe = e as PointerEvent;
    if (state.chartTab === 'polar') return;
    if (!draggingVp2 && pe.pointerType !== 'mouse') return;
    const rect = vp2Canvas.getBoundingClientRect();
    updateProbe(chartScreenXToProbeX(rect.width, pe.clientX - rect.left));
  });
  on(window, 'pointerup', () => {
    draggingVp1 = false;
    draggingVp2 = false;
  });

  // Theme & resize observers
  const themeObserver = new MutationObserver(() => renderCanvases());
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  on(window, 'resize', resizeCanvases, { passive: true });

  // Populate initial .dat textarea so switching tabs has Clark Y ready
  const initTa = el<HTMLTextAreaElement>('af-dat-textarea');
  if (initTa) initTa.value = state.datText;

  // Initial mount & solve
  syncUI();
  resizeCanvases();
  scheduleSolve(true);

  cleanupFn = () => {
    if (debounceTimer !== null) window.clearTimeout(debounceTimer);
    if (thermalDebounceTimer !== null) window.clearTimeout(thermalDebounceTimer);
    cancelPolarSweep();
    worker?.terminate();
    worker = null;
    themeObserver.disconnect();
    listeners.forEach((fn) => fn());
  };
}

document.addEventListener('astro:page-load', () => {
  mountAirfoilLab();
});
