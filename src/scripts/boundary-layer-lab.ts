import gsap from 'gsap';
import {
  solveBoundaryLayer,
  type BoundaryLayerSolution,
  type SolverInput,
  type ThermalBC,
} from '@/lib/simulations/boundaryLayerSolver';
import {
  computeISAFlightState,
  type FlightAtmosphereState,
  type FlightConditionInput,
} from '@/lib/simulations/isaAtmosphere';

type SimMode = 'dimensionless' | 'flight';

interface LabState extends SolverInput {
  mode: SimMode;
  flight: FlightConditionInput;
  probeXFrac: number;
  autoScaleY: boolean;
}

interface FlowParticle {
  x: number;
  yNorm: number;
  len: number;
  alpha: number;
}

const DIM_PRESETS: Record<string, Partial<SolverInput>> = {
  air: { prandtl: 0.71, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  metal: { prandtl: 0.03, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  water: { prandtl: 7.0, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  suction: { prandtl: 0.71, reynoldsL: 6.38e5, beta: 0, vwStar: -0.4, thermalBC: 'isothermal' },
  separation: { prandtl: 0.71, reynoldsL: 6.38e5, beta: -0.185, vwStar: 0, thermalBC: 'isothermal' },
  turbulent: { prandtl: 0.71, reynoldsL: 8.5e6, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
};

const FLIGHT_PRESETS: Record<string, FlightConditionInput> = {
  cruise: { altitudeM: 10700, airspeedMs: 230, isaDevC: 0, chordLengthM: 2.8 },
  climb: { altitudeM: 5500, airspeedMs: 150, isaDevC: 0, chordLengthM: 2.5 },
  approach: { altitudeM: 0, airspeedMs: 75, isaDevC: 0, chordLengthM: 2.5 },
  hotday: { altitudeM: 0, airspeedMs: 80, isaDevC: 20, chordLengthM: 2.0 },
  uav: { altitudeM: 1000, airspeedMs: 25, isaDevC: 0, chordLengthM: 0.4 },
};

let labCleanup: (() => void) | null = null;

function formatSci(val: number): string {
  if (val >= 1e7) return `${(val / 1e7).toFixed(2)}×10⁷`;
  if (val >= 1e6) return `${(val / 1e6).toFixed(2)}×10⁶`;
  if (val >= 1e5) return `${(val / 1e5).toFixed(2)}×10⁵`;
  if (val >= 1e4) return `${(val / 1e4).toFixed(2)}×10⁴`;
  return val.toFixed(0);
}

function formatNuSci(val: number): string {
  const exp = Math.floor(Math.log10(Math.max(val, 1e-12)));
  const mant = val / Math.pow(10, exp);
  const supMap: Record<string, string> = {
    '-': '⁻',
    '0': '⁰',
    '1': '¹',
    '2': '²',
    '3': '³',
    '4': '⁴',
    '5': '⁵',
    '6': '⁶',
    '7': '⁷',
    '8': '⁸',
    '9': '⁹',
  };
  const expStr = String(exp)
    .split('')
    .map((c) => supMap[c] ?? c)
    .join('');
  return `${mant.toFixed(2)}×10${expStr}`;
}

function formatPr(val: number): string {
  if (val < 0.1) return val.toFixed(3);
  if (val < 10) return val.toFixed(2);
  return val.toFixed(1);
}

function sampleProfile(etaArr: Float64Array, values: Float64Array, etaVal: number): number {
  const n = etaArr.length;
  if (etaVal <= 0) return values[0];
  const maxEta = etaArr[n - 1];
  if (etaVal >= maxEta) return values[n - 1];
  const idxFloat = (etaVal / maxEta) * (n - 1);
  const i0 = Math.floor(idxFloat);
  const i1 = Math.min(n - 1, i0 + 1);
  const t = idxFloat - i0;
  return values[i0] * (1 - t) + values[i1] * t;
}

function sampleAlongPlate(xFrac: Float64Array, values: Float64Array, xf: number): number {
  const n = xFrac.length;
  const clamped = Math.max(0, Math.min(1, xf));
  const idxFloat = clamped * (n - 1);
  const i0 = Math.floor(idxFloat);
  const i1 = Math.min(n - 1, i0 + 1);
  const t = idxFloat - i0;
  return values[i0] * (1 - t) + values[i1] * t;
}

function getThemePalette() {
  const isDark = document.documentElement.classList.contains('dark');
  return isDark
    ? {
        bg: '#0d1321',
        grid: 'rgba(116, 140, 171, 0.14)',
        axis: 'rgba(116, 140, 171, 0.42)',
        text: '#f0ebd8',
        textMuted: '#9eb3cb',
        plateFill: '#1d2d44',
        plateStroke: '#f0ebd8',
        hydroStroke: '#748cab',
        hydroFillTop: 'rgba(116, 140, 171, 0.04)',
        hydroFillBot: 'rgba(116, 140, 171, 0.24)',
        dispStroke: 'rgba(240, 235, 216, 0.5)',
        thermalStroke: '#e88d55',
        thermalFillTop: 'rgba(232, 141, 85, 0.03)',
        thermalFillBot: 'rgba(232, 141, 85, 0.34)',
        particle: 'rgba(240, 235, 216, 0.6)',
        probe: 'rgba(240, 235, 216, 0.72)',
        transition: '#e88d55',
      }
    : {
        bg: '#f7f3e6',
        grid: 'rgba(29, 45, 68, 0.10)',
        axis: 'rgba(29, 45, 68, 0.36)',
        text: '#0d1321',
        textMuted: '#3e5c76',
        plateFill: '#1d2d44',
        plateStroke: '#0d1321',
        hydroStroke: '#1d2d44',
        hydroFillTop: 'rgba(29, 45, 68, 0.03)',
        hydroFillBot: 'rgba(62, 92, 118, 0.20)',
        dispStroke: 'rgba(62, 92, 118, 0.65)',
        thermalStroke: '#c85a2b',
        thermalFillTop: 'rgba(200, 90, 43, 0.03)',
        thermalFillBot: 'rgba(200, 90, 43, 0.28)',
        particle: 'rgba(29, 45, 68, 0.48)',
        probe: 'rgba(13, 19, 33, 0.68)',
        transition: '#c85a2b',
      };
}

export function mountBoundaryLayerLab() {
  if (labCleanup) {
    labCleanup();
    labCleanup = null;
  }

  const root = document.getElementById('bl-simulator-root');
  if (!root) return;

  const plateCanvas = document.getElementById('bl-plate-canvas') as HTMLCanvasElement | null;
  const profileCanvas = document.getElementById('bl-profile-canvas') as HTMLCanvasElement | null;
  if (!plateCanvas || !profileCanvas) return;

  const plateCtx = plateCanvas.getContext('2d');
  const profileCtx = profileCanvas.getContext('2d');
  if (!plateCtx || !profileCtx) return;

  // Mode Switch Elements
  const modeButtons = root.querySelectorAll<HTMLButtonElement>('[data-sim-mode]');
  const modeIndicator = document.getElementById('sim-mode-indicator');
  const scanline = document.getElementById('sim-mode-scanline');
  const deckDim = document.getElementById('deck-dimensionless')!;
  const deckFlight = document.getElementById('deck-flight')!;
  const presetsDim = document.getElementById('presets-dim')!;
  const presetsFlight = document.getElementById('presets-flight')!;

  // Dimensionless Controls
  const prSlider = document.getElementById('slider-pr') as HTMLInputElement;
  const reSlider = document.getElementById('slider-re') as HTMLInputElement;
  const betaSlider = document.getElementById('slider-beta') as HTMLInputElement;
  const vwSlider = document.getElementById('slider-vw') as HTMLInputElement;
  const valPr = document.getElementById('val-pr')!;
  const valRe = document.getElementById('val-re')!;
  const valBeta = document.getElementById('val-beta')!;
  const valVw = document.getElementById('val-vw')!;

  // Real Flight (ISA) Controls
  const altSlider = document.getElementById('slider-alt') as HTMLInputElement;
  const tasSlider = document.getElementById('slider-tas') as HTMLInputElement;
  const isaDevSlider = document.getElementById('slider-isadev') as HTMLInputElement;
  const chordSlider = document.getElementById('slider-chord') as HTMLInputElement;
  const valAlt = document.getElementById('val-alt')!;
  const valTas = document.getElementById('val-tas')!;
  const valIsaDev = document.getElementById('val-isadev')!;
  const valChord = document.getElementById('val-chord')!;

  // Live ISA Readouts
  const isaOat = document.getElementById('isa-oat')!;
  const isaPressure = document.getElementById('isa-pressure')!;
  const isaRho = document.getElementById('isa-rho')!;
  const isaMach = document.getElementById('isa-mach')!;
  const isaNu = document.getElementById('isa-nu')!;
  const isaRe = document.getElementById('isa-re')!;

  // Shared Buttons & Telemetry Outputs
  const bcButtons = root.querySelectorAll<HTMLButtonElement>('[data-thermal-bc]');
  const dimPresetButtons = root.querySelectorAll<HTMLButtonElement>('[data-preset]');
  const flightPresetButtons = root.querySelectorAll<HTMLButtonElement>('[data-flight-preset]');
  const scaleToggleBtn = document.getElementById('toggle-scale-y') as HTMLButtonElement | null;

  const lblDelta99 = document.getElementById('lbl-delta99')!;
  const lblDeltaT99 = document.getElementById('lbl-deltat99')!;
  const outDelta99 = document.getElementById('out-delta99')!;
  const outDeltaT99 = document.getElementById('out-deltat99')!;
  const outRatio = document.getElementById('out-ratio')!;
  const outFpp0 = document.getElementById('out-fpp0')!;
  const outH = document.getElementById('out-h')!;
  const outCd = document.getElementById('out-cd')!;
  const outRegime = document.getElementById('out-regime')!;
  const outProbeInfo = document.getElementById('out-probe-info')!;

  const state: LabState = {
    mode: 'dimensionless',
    prandtl: 0.71,
    reynoldsL: 6.38e5,
    beta: 0.0,
    vwStar: 0.0,
    thermalBC: 'isothermal',
    plateLengthM: 1.0,
    flight: { ...FLIGHT_PRESETS.cruise },
    probeXFrac: 0.65,
    autoScaleY: false,
  };

  // Logarithmic slider mappings
  const prFromSlider = (t: number) => Math.pow(10, -2 + 4 * t);
  const sliderFromPr = (pr: number) => (Math.log10(Math.max(0.01, Math.min(100, pr))) + 2) / 4;
  const reFromSlider = (t: number) => Math.pow(10, 4 + 3.30103 * t);
  const sliderFromRe = (re: number) => (Math.log10(Math.max(1e4, Math.min(2e7, re))) - 4) / 3.30103;

  let flightState: FlightAtmosphereState = computeISAFlightState(state.flight);
  let solution: BoundaryLayerSolution = solveBoundaryLayer(state);
  let activeDimPreset = 'air';
  let activeFlightPreset = 'cruise';
  let isDraggingProbe = false;
  let rafId: number | null = null;
  let isVisible = true;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  const particles: FlowParticle[] = Array.from({ length: 95 }, (_, i) => ({
    x: -0.1 + ((i * 0.6180339) % 1.15),
    yNorm: 0.03 + ((i * 0.3719) % 0.92),
    len: 7 + (i % 5) * 2.2,
    alpha: 0.35 + (i % 4) * 0.14,
  }));

  function getActiveSolverInput(): SolverInput {
    if (state.mode === 'flight') {
      flightState = computeISAFlightState(state.flight);
      return {
        prandtl: flightState.prandtlAir,
        reynoldsL: flightState.reynoldsL,
        beta: 0.0,
        vwStar: 0.0,
        thermalBC: state.thermalBC,
        plateLengthM: flightState.chordLengthM,
      };
    }
    return {
      prandtl: state.prandtl,
      reynoldsL: state.reynoldsL,
      beta: state.beta,
      vwStar: state.vwStar,
      thermalBC: state.thermalBC,
      plateLengthM: 1.0,
    };
  }

  function syncModeButtons(animate: boolean) {
    const isFlight = state.mode === 'flight';

    modeButtons.forEach((btn) => {
      const active = btn.dataset.simMode === state.mode;
      btn.setAttribute('aria-selected', String(active));
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    if (modeIndicator) {
      if (animate && !reducedMotion) {
        gsap.to(modeIndicator, {
          xPercent: isFlight ? 100 : 0,
          duration: 0.38,
          ease: 'power3.inOut',
        });
      } else {
        gsap.set(modeIndicator, { xPercent: isFlight ? 100 : 0 });
      }
    }
  }

  function switchMode(nextMode: SimMode) {
    if (nextMode === state.mode) return;
    state.mode = nextMode;
    syncModeButtons(true);

    const incomingDeck = nextMode === 'flight' ? deckFlight : deckDim;
    const outgoingDeck = nextMode === 'flight' ? deckDim : deckFlight;
    const incomingPresets = nextMode === 'flight' ? presetsFlight : presetsDim;
    const outgoingPresets = nextMode === 'flight' ? presetsDim : presetsFlight;

    // Swap preset bars
    outgoingPresets.classList.add('hidden');
    outgoingPresets.classList.remove('flex');
    incomingPresets.classList.remove('hidden');
    incomingPresets.classList.add('flex');

    if (reducedMotion) {
      outgoingDeck.classList.add('hidden');
      incomingDeck.classList.remove('hidden');
      syncControlsFromState();
      recomputeAndUpdateUI();
      return;
    }

    // Awwwards-style scanline sweep + staggered deck reveal
    const incomingItems = incomingDeck.querySelectorAll('[data-deck-item]');
    const tl = gsap.timeline();

    if (scanline) {
      tl.fromTo(
        scanline,
        { scaleX: 0, transformOrigin: 'left center', opacity: 1 },
        { scaleX: 1, duration: 0.28, ease: 'power3.inOut' },
        0
      ).to(
        scanline,
        { scaleX: 0, transformOrigin: 'right center', duration: 0.28, ease: 'power3.out' },
        0.24
      );
    }

    tl.to(
      outgoingDeck,
      {
        opacity: 0,
        y: -8,
        duration: 0.16,
        ease: 'power2.in',
        onComplete: () => {
          outgoingDeck.classList.add('hidden');
          gsap.set(outgoingDeck, { opacity: 1, y: 0 });
          incomingDeck.classList.remove('hidden');
          syncControlsFromState();
          recomputeAndUpdateUI();
        },
      },
      0
    );

    tl.fromTo(
      incomingItems,
      { opacity: 0, y: 16 },
      {
        opacity: 1,
        y: 0,
        duration: 0.38,
        stagger: 0.035,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
      },
      0.17
    );

    tl.fromTo(
      incomingPresets,
      { opacity: 0, x: nextMode === 'flight' ? 12 : -12 },
      { opacity: 1, x: 0, duration: 0.3, ease: 'power2.out', clearProps: 'transform,opacity' },
      0.16
    );
  }

  function syncControlsFromState() {
    // Dimensionless controls
    prSlider.value = sliderFromPr(state.prandtl).toFixed(4);
    reSlider.value = sliderFromRe(state.reynoldsL).toFixed(4);
    betaSlider.value = state.beta.toFixed(3);
    vwSlider.value = state.vwStar.toFixed(3);

    valPr.textContent = formatPr(state.prandtl);
    valRe.textContent = formatSci(state.reynoldsL);
    valBeta.textContent = (state.beta >= 0 ? '+' : '') + state.beta.toFixed(3);
    valVw.textContent = (state.vwStar >= 0 ? '+' : '') + state.vwStar.toFixed(2);

    // Real Flight controls
    flightState = computeISAFlightState(state.flight);
    altSlider.value = String(state.flight.altitudeM);
    tasSlider.value = String(state.flight.airspeedMs);
    isaDevSlider.value = String(state.flight.isaDevC);
    chordSlider.value = state.flight.chordLengthM.toFixed(1);

    valAlt.textContent = `${state.flight.altitudeM.toLocaleString('en-US')} m · ${flightState.flightLevel}`;
    valTas.textContent = `${state.flight.airspeedMs.toFixed(0)} m/s · ${flightState.airspeedKt.toFixed(0)} kt`;
    valIsaDev.textContent = `ISA ${state.flight.isaDevC >= 0 ? '+' : '−'}${Math.abs(state.flight.isaDevC)} °C`;
    valChord.textContent = `${state.flight.chordLengthM.toFixed(1)} m`;

    // Live ISA Banner
    isaOat.textContent = `${flightState.oatC >= 0 ? '+' : '−'}${Math.abs(flightState.oatC).toFixed(1)} °C (${flightState.oatK.toFixed(0)} K)`;
    isaPressure.textContent = `${flightState.pressureHpa.toFixed(1)} hPa`;
    isaRho.textContent = `${flightState.densityKgM3.toFixed(3)} kg/m³`;
    isaMach.textContent = `M ${flightState.mach.toFixed(2)}`;
    isaNu.textContent = `${formatNuSci(flightState.nuM2S)} m²/s`;
    isaRe.textContent = formatSci(flightState.reynoldsL);

    // Thermal BC buttons (both decks stay synchronized)
    bcButtons.forEach((btn) => {
      const active = btn.dataset.thermalBc === state.thermalBC;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('bg-transparent', !active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
      btn.classList.toggle('border-[var(--border)]', !active);
    });

    // Presets highlight
    dimPresetButtons.forEach((btn) => {
      const active = btn.dataset.preset === activeDimPreset;
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--border)]', !active);
      btn.classList.toggle('bg-[var(--bg)]', !active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    flightPresetButtons.forEach((btn) => {
      const active = btn.dataset.flightPreset === activeFlightPreset;
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--border)]', !active);
      btn.classList.toggle('bg-[var(--bg)]', !active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    if (scaleToggleBtn) {
      scaleToggleBtn.textContent = state.autoScaleY ? 'Scale: Auto-Fit' : 'Scale: Fixed';
    }
  }

  function updateProbeLabel() {
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const d99AtProbe = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac) * 1000;
    const dT99AtProbe = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac) * 1000;
    const posStr =
      state.mode === 'flight'
        ? `x = ${(state.probeXFrac * activeL).toFixed(2)} m`
        : `x/L = ${state.probeXFrac.toFixed(2)}`;
    outProbeInfo.textContent = `${posStr} · δ₉₉ = ${d99AtProbe.toFixed(2)} mm · δₜ = ${dT99AtProbe.toFixed(2)} mm`;
  }

  function recomputeAndUpdateUI() {
    const solverInput = getActiveSolverInput();
    solution = solveBoundaryLayer(solverInput);

    const activeL = solverInput.plateLengthM ?? 1.0;
    lblDelta99.innerHTML = `&delta;<sub>99</sub> (L = ${activeL.toFixed(1)} m)`;
    lblDeltaT99.innerHTML = `&delta;<sub>T,99</sub> (L = ${activeL.toFixed(1)} m)`;

    const d99End = solution.delta99EndMm;
    const dT99End = solution.deltaT99EndMm;
    const endRatio = d99End > 1e-6 ? dT99End / d99End : solution.thetaRatio;

    outDelta99.textContent = `${d99End.toFixed(2)} mm`;
    outDeltaT99.textContent = `${dT99End.toFixed(2)} mm`;
    outRatio.textContent = `${endRatio.toFixed(2)}×`;
    outFpp0.textContent = solution.fpp0.toFixed(4);
    outH.textContent = solution.shapeFactorH.toFixed(2);
    outCd.textContent = solution.cdTotal.toFixed(5);
    outRegime.textContent = solution.regime;

    updateProbeLabel();
    drawSimilarityProfiles();
    if (reducedMotion) {
      drawFlatPlateScene(0);
    }
  }

  // Canvas sizing helpers
  let plateW = 0;
  let plateH = 0;
  let profileW = 0;
  let profileH = 0;

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const pr = plateCanvas!.getBoundingClientRect();
    plateW = pr.width;
    plateH = pr.height;
    plateCanvas!.width = Math.max(1, Math.floor(plateW * dpr));
    plateCanvas!.height = Math.max(1, Math.floor(plateH * dpr));
    plateCtx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    const sr = profileCanvas!.getBoundingClientRect();
    profileW = sr.width;
    profileH = sr.height;
    profileCanvas!.width = Math.max(1, Math.floor(profileW * dpr));
    profileCanvas!.height = Math.max(1, Math.floor(profileH * dpr));
    profileCtx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    drawSimilarityProfiles();
    drawFlatPlateScene(0);
  }

  function getYScaleMaxM(): number {
    if (state.autoScaleY) {
      return Math.max(0.008, solution.maxThicknessM * 1.24);
    }
    const baseFixedM = state.mode === 'flight' ? 0.065 : 0.028;
    return Math.max(baseFixedM, solution.maxThicknessM * 1.15);
  }

  /* =========================================================================
     Draw 1: Physical Flat-Plate Boundary Layer Viewport (60 FPS)
     ========================================================================= */
  function drawFlatPlateScene(dt: number) {
    if (!plateCtx || plateW === 0 || plateH === 0) return;
    const ctx = plateCtx;
    const pal = getThemePalette();

    ctx.clearRect(0, 0, plateW, plateH);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, plateW, plateH);

    const padL = plateW < 520 ? 54 : 78;
    const padR = 24;
    const padT = 30;
    const padB = 46;
    const plotW = Math.max(10, plateW - padL - padR);
    const plotH = Math.max(10, plateH - padT - padB);
    const plateY = padT + plotH;

    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const activeVw = state.mode === 'flight' ? 0 : state.vwStar;
    const yMaxM = getYScaleMaxM();
    const xToPx = (xf: number) => padL + xf * plotW;
    const yMToPx = (yM: number) => plateY - (yM / yMaxM) * plotH;

    // 1. Technical grid & physical axes
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    const nGridY = 4;
    for (let i = 1; i <= nGridY; i++) {
      const gy = plateY - (i / nGridY) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();

      const mmVal = ((i / nGridY) * yMaxM * 1000).toFixed(0);
      ctx.fillStyle = pal.textMuted;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(`${mmVal} mm`, padL - 10, gy);
    }

    for (let i = 0; i <= 4; i++) {
      const xf = i / 4;
      const gx = xToPx(xf);
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, plateY);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      const xLabel =
        i === 0
          ? 'x = 0'
          : state.mode === 'flight'
            ? `${(xf * activeL).toFixed(2)} m`
            : `${(xf * 100).toFixed(0)}% L`;
      ctx.fillText(xLabel, gx, plateY + 18);
    }

    // 2. Freestream entry arrows + Live Flight HUD
    ctx.strokeStyle = pal.axis;
    ctx.fillStyle = pal.axis;
    ctx.lineWidth = 1;
    const arrowRows = 5;
    for (let r = 0; r < arrowRows; r++) {
      const ay = padT + ((r + 0.5) / arrowRows) * plotH;
      const x1 = 10;
      const x2 = padL - 22;
      if (x2 > x1 + 8) {
        ctx.beginPath();
        ctx.moveTo(x1, ay);
        ctx.lineTo(x2, ay);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x2, ay);
        ctx.lineTo(x2 - 5, ay - 2.5);
        ctx.lineTo(x2 - 5, ay + 2.5);
        ctx.closePath();
        ctx.fill();
      }
    }
    ctx.fillStyle = pal.textMuted;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const freestreamHud =
      state.mode === 'flight'
        ? `U∞ ${flightState.airspeedMs.toFixed(0)} m/s · ${flightState.flightLevel} · OAT ${flightState.oatC >= 0 ? '+' : '−'}${Math.abs(flightState.oatC).toFixed(1)}°C · M ${flightState.mach.toFixed(2)}`
        : `U∞, T∞ · Re_L = ${formatSci(state.reynoldsL)} · Pr = ${formatPr(state.prandtl)}`;
    ctx.fillText(freestreamHud, 10, 8);

    // 3. Thermal BL fill
    const nX = solution.xFrac.length;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xToPx(0), plateY);
    for (let i = 0; i < nX; i++) {
      ctx.lineTo(xToPx(solution.xFrac[i]), Math.max(padT, yMToPx(solution.deltaT99M[i])));
    }
    ctx.lineTo(xToPx(1), plateY);
    ctx.closePath();
    const maxThermPx = Math.max(12, plateY - Math.max(padT, yMToPx(solution.deltaT99EndMm / 1000)));
    const thermGrad = ctx.createLinearGradient(0, plateY - maxThermPx, 0, plateY);
    thermGrad.addColorStop(0, pal.thermalFillTop);
    thermGrad.addColorStop(1, pal.thermalFillBot);
    ctx.fillStyle = thermGrad;
    ctx.fill();
    ctx.restore();

    // 4. Hydrodynamic BL fill
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xToPx(0), plateY);
    for (let i = 0; i < nX; i++) {
      ctx.lineTo(xToPx(solution.xFrac[i]), Math.max(padT, yMToPx(solution.delta99M[i])));
    }
    ctx.lineTo(xToPx(1), plateY);
    ctx.closePath();
    const maxHydroPx = Math.max(12, plateY - Math.max(padT, yMToPx(solution.delta99EndMm / 1000)));
    const hydroGrad = ctx.createLinearGradient(0, plateY - maxHydroPx, 0, plateY);
    hydroGrad.addColorStop(0, pal.hydroFillTop);
    hydroGrad.addColorStop(1, pal.hydroFillBot);
    ctx.fillStyle = hydroGrad;
    ctx.fill();
    ctx.restore();

    // 5. Velocity-accurate animated flow particles (speed visually scales with TAS in Flight mode!)
    const speedBase =
      state.mode === 'flight' ? 0.14 + (flightState.airspeedMs / 260) * 0.34 : 0.24;

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const yM = p.yNorm * yMaxM;
      let uRatio = 1.0;

      if (p.x > 0.002 && p.x <= 1.0) {
        const d99 = sampleAlongPlate(solution.xFrac, solution.delta99M, p.x);
        if (d99 > 1e-6 && yM < d99 * 1.15) {
          if (solution.hasTransition && p.x > solution.xTrFrac) {
            uRatio = Math.pow(Math.min(1, yM / d99), 1 / 7);
          } else {
            const etaLocal = (yM / d99) * solution.eta99;
            uRatio = sampleProfile(solution.eta, solution.fp, etaLocal);
          }
        }
      }

      if (dt > 0 && !reducedMotion) {
        p.x += Math.max(0.06, uRatio) * speedBase * dt;
        if (p.x > 0 && p.x < 1 && Math.abs(activeVw) > 0.02) {
          const yDelta = activeVw * 0.09 * dt * Math.exp(-p.yNorm * 2.5);
          p.yNorm = Math.max(0.02, Math.min(0.96, p.yNorm + yDelta));
        }
        if (p.x > 1.03) {
          p.x = -0.06;
          p.yNorm = 0.03 + ((i * 0.3719 + performance.now() * 0.00001) % 0.93);
        }
      }

      if (p.x >= 0 && p.x <= 1) {
        const px = xToPx(p.x);
        const py = plateY - p.yNorm * plotH;
        const streakLen = p.len * (0.28 + 0.72 * uRatio);
        ctx.strokeStyle = pal.particle;
        ctx.globalAlpha = p.alpha * (0.45 + 0.55 * uRatio);
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(px - streakLen, py);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // 6. Displacement thickness delta*(x)
    ctx.save();
    ctx.strokeStyle = pal.dispStroke;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    for (let i = 0; i < nX; i++) {
      const px = xToPx(solution.xFrac[i]);
      const py = Math.max(padT, yMToPx(solution.deltaDispM[i]));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // 7. Thermal curve delta_T,99(x)
    ctx.save();
    ctx.strokeStyle = pal.thermalStroke;
    ctx.lineWidth = 2.2;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    for (let i = 0; i < nX; i++) {
      const px = xToPx(solution.xFrac[i]);
      const py = Math.max(padT, yMToPx(solution.deltaT99M[i]));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // 8. Hydrodynamic curve delta_99(x)
    ctx.save();
    ctx.strokeStyle = pal.hydroStroke;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    for (let i = 0; i < nX; i++) {
      const px = xToPx(solution.xFrac[i]);
      const py = Math.max(padT, yMToPx(solution.delta99M[i]));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // 9. Transition marker x_tr
    if (solution.hasTransition && solution.xTrFrac > 0.02 && solution.xTrFrac < 0.98) {
      const trX = xToPx(solution.xTrFrac);
      ctx.save();
      ctx.strokeStyle = pal.transition;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(trX, padT);
      ctx.lineTo(trX, plateY);
      ctx.stroke();
      ctx.restore();

      ctx.fillStyle = pal.transition;
      ctx.font = '600 10px "Saira", sans-serif';
      ctx.textAlign = solution.xTrFrac > 0.78 ? 'right' : 'left';
      ctx.textBaseline = 'top';
      const trText =
        state.mode === 'flight'
          ? `TRANSITION x_tr = ${(solution.xTrFrac * activeL).toFixed(2)} m`
          : `TRANSITION x_tr = ${(solution.xTrFrac * 100).toFixed(0)}% L`;
      ctx.fillText(trText, trX + (solution.xTrFrac > 0.78 ? -6 : 6), padT + 4);
    }

    // 10. Interactive probe station + velocity vectors
    const probeX = xToPx(state.probeXFrac);
    const probeD99M = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac);
    const probeDT99M = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac);
    const probeD99Y = Math.max(padT, yMToPx(probeD99M));
    const probeDT99Y = Math.max(padT, yMToPx(probeDT99M));

    ctx.save();
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(probeX, padT);
    ctx.lineTo(probeX, plateY);
    ctx.stroke();
    ctx.restore();

    const vecMaxW = Math.min(48, plotW * 0.085);
    const nVecs = 9;
    const vecTopM = Math.min(yMaxM * 0.95, Math.max(probeD99M * 1.15, yMaxM * 0.25));
    ctx.strokeStyle = pal.hydroStroke;
    ctx.fillStyle = pal.hydroStroke;
    ctx.lineWidth = 1.25;

    ctx.beginPath();
    ctx.moveTo(probeX, plateY);
    for (let k = 1; k <= 24; k++) {
      const yM = (k / 24) * vecTopM;
      let uFrac = 1.0;
      if (probeD99M > 1e-6 && yM < probeD99M * 1.15) {
        if (solution.hasTransition && state.probeXFrac > solution.xTrFrac) {
          uFrac = Math.pow(Math.min(1, yM / probeD99M), 1 / 7);
        } else {
          uFrac = sampleProfile(solution.eta, solution.fp, (yM / probeD99M) * solution.eta99);
        }
      }
      ctx.lineTo(probeX + uFrac * vecMaxW, yMToPx(yM));
    }
    ctx.stroke();

    for (let k = 1; k <= nVecs; k++) {
      const yM = (k / nVecs) * vecTopM;
      let uFrac = 1.0;
      if (probeD99M > 1e-6 && yM < probeD99M * 1.15) {
        if (solution.hasTransition && state.probeXFrac > solution.xTrFrac) {
          uFrac = Math.pow(Math.min(1, yM / probeD99M), 1 / 7);
        } else {
          uFrac = sampleProfile(solution.eta, solution.fp, (yM / probeD99M) * solution.eta99);
        }
      }
      const py = yMToPx(yM);
      const len = Math.max(2, uFrac * vecMaxW);
      ctx.beginPath();
      ctx.moveTo(probeX, py);
      ctx.lineTo(probeX + len, py);
      ctx.stroke();
      if (len > 6) {
        ctx.beginPath();
        ctx.moveTo(probeX + len, py);
        ctx.lineTo(probeX + len - 4, py - 2);
        ctx.lineTo(probeX + len - 4, py + 2);
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.fillStyle = pal.hydroStroke;
    ctx.fillRect(probeX - 3.5, probeD99Y - 3.5, 7, 7);
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillRect(probeX - 3.5, probeDT99Y - 3.5, 7, 7);

    // Inline trailing-edge curve labels
    const labelX = xToPx(0.985);
    const yHydroEnd = Math.max(padT + 10, yMToPx(solution.delta99EndMm / 1000));
    let yThermEnd = Math.max(padT + 10, yMToPx(solution.deltaT99EndMm / 1000));
    if (Math.abs(yThermEnd - yHydroEnd) < 16) {
      yThermEnd = yHydroEnd + (yThermEnd >= yHydroEnd ? 15 : -15);
    }

    ctx.font = '600 11px "Saira", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = pal.hydroStroke;
    ctx.fillText(`δ₉₉ = ${solution.delta99EndMm.toFixed(1)} mm`, labelX, yHydroEnd - 8);
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillText(`δₜ = ${solution.deltaT99EndMm.toFixed(1)} mm`, labelX, yThermEnd - 8);

    // 11. Solid Flat Plate Surface + Thermal Wall Glow + Permeable Arrows
    const plateThick = 11;
    const wallGrad = ctx.createLinearGradient(padL, 0, padL + plotW, 0);
    if (state.thermalBC === 'const-flux') {
      wallGrad.addColorStop(0, 'rgba(232, 141, 85, 0.25)');
      wallGrad.addColorStop(1, pal.thermalStroke);
    } else {
      wallGrad.addColorStop(0, pal.thermalStroke);
      wallGrad.addColorStop(1, pal.thermalStroke);
    }
    ctx.fillStyle = wallGrad;
    ctx.fillRect(padL, plateY - 2, plotW, 3);

    ctx.fillStyle = pal.plateFill;
    ctx.fillRect(padL, plateY + 1, plotW, plateThick);
    ctx.strokeStyle = pal.plateStroke;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, plateY + 1);
    ctx.lineTo(padL + plotW, plateY + 1);
    ctx.stroke();

    if (Math.abs(activeVw) > 0.025) {
      const isBlowing = activeVw > 0;
      const nArrows = 11;
      const arrowLen = 7 + Math.min(11, Math.abs(activeVw) * 18);
      ctx.strokeStyle = pal.hydroStroke;
      ctx.fillStyle = pal.hydroStroke;
      ctx.lineWidth = 1.2;
      for (let a = 1; a <= nArrows; a++) {
        const ax = xToPx(a / (nArrows + 1));
        const yStart = isBlowing ? plateY + 1 : plateY - arrowLen;
        const yEnd = isBlowing ? plateY - arrowLen : plateY + 1;
        ctx.beginPath();
        ctx.moveTo(ax, yStart);
        ctx.lineTo(ax, yEnd);
        ctx.stroke();
        ctx.beginPath();
        if (isBlowing) {
          ctx.moveTo(ax, yEnd);
          ctx.lineTo(ax - 2.5, yEnd + 4.5);
          ctx.lineTo(ax + 2.5, yEnd + 4.5);
        } else {
          ctx.moveTo(ax, yEnd);
          ctx.lineTo(ax - 2.5, yEnd - 4.5);
          ctx.lineTo(ax + 2.5, yEnd - 4.5);
        }
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  /* =========================================================================
     Draw 2: Dimensionless Similarity Profiles u/Ue(eta) & theta(eta)
     ========================================================================= */
  function drawSimilarityProfiles() {
    if (!profileCtx || profileW === 0 || profileH === 0) return;
    const ctx = profileCtx;
    const pal = getThemePalette();

    ctx.clearRect(0, 0, profileW, profileH);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, profileW, profileH);

    const padL = 40;
    const padR = 16;
    const padT = 26;
    const padB = 34;
    const w = Math.max(10, profileW - padL - padR);
    const h = Math.max(10, profileH - padT - padB);

    const etaPlotMax = Math.min(
      12,
      Math.max(6.0, Math.max(solution.eta99, Math.min(solution.etaT99, 11.5)) * 1.18)
    );
    const valToX = (v: number) => padL + Math.max(0, Math.min(1, v)) * w;
    const etaToY = (e: number) => padT + h - Math.min(1, e / etaPlotMax) * h;

    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const gx = padL + (i / 4) * w;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + h);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText((i * 0.25).toFixed(2), gx, padT + h + 8);
    }

    for (let i = 0; i <= 4; i++) {
      const ev = (i / 4) * etaPlotMax;
      const gy = etaToY(ev);
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + w, gy);
      ctx.stroke();

      ctx.fillStyle = pal.textMuted;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(ev.toFixed(1), padL - 7, gy);
    }

    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + h);
    ctx.lineTo(padL + w, padT + h);
    ctx.stroke();

    ctx.fillStyle = pal.textMuted;
    ctx.font = '10px "Saira", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('η', 10, padT - 2);
    ctx.textAlign = 'right';
    ctx.fillText('u/U∞  |  θ', padL + w, padT - 18);

    if (solution.eta99 <= etaPlotMax) {
      const y99 = etaToY(solution.eta99);
      ctx.save();
      ctx.strokeStyle = pal.hydroStroke;
      ctx.globalAlpha = 0.45;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, y99);
      ctx.lineTo(padL + w, y99);
      ctx.stroke();
      ctx.restore();
    }

    if (solution.etaT99 <= etaPlotMax) {
      const yT99 = etaToY(solution.etaT99);
      ctx.save();
      ctx.strokeStyle = pal.thermalStroke;
      ctx.globalAlpha = 0.55;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, yT99);
      ctx.lineTo(padL + w, yT99);
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = pal.thermalStroke;
    ctx.lineWidth = 2.1;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    for (let i = 0; i < solution.eta.length; i++) {
      const e = solution.eta[i];
      if (e > etaPlotMax) break;
      const px = valToX(solution.theta[i]);
      const py = etaToY(e);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = pal.hydroStroke;
    ctx.lineWidth = 2.3;
    ctx.beginPath();
    for (let i = 0; i < solution.eta.length; i++) {
      const e = solution.eta[i];
      if (e > etaPlotMax) break;
      const px = valToX(solution.fp[i]);
      const py = etaToY(e);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Event bindings
  const onPrInput = () => {
    state.prandtl = prFromSlider(parseFloat(prSlider.value));
    activeDimPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onReInput = () => {
    state.reynoldsL = reFromSlider(parseFloat(reSlider.value));
    activeDimPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onBetaInput = () => {
    state.beta = parseFloat(betaSlider.value);
    activeDimPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onVwInput = () => {
    state.vwStar = parseFloat(vwSlider.value);
    activeDimPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onAltInput = () => {
    state.flight.altitudeM = parseFloat(altSlider.value);
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onTasInput = () => {
    state.flight.airspeedMs = parseFloat(tasSlider.value);
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onIsaDevInput = () => {
    state.flight.isaDevC = parseFloat(isaDevSlider.value);
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };
  const onChordInput = () => {
    state.flight.chordLengthM = parseFloat(chordSlider.value);
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const updateProbeFromPointer = (e: PointerEvent) => {
    const rect = plateCanvas.getBoundingClientRect();
    const padL = plateW < 520 ? 54 : 78;
    const padR = 24;
    const plotW = Math.max(10, rect.width - padL - padR);
    const xf = (e.clientX - rect.left - padL) / plotW;
    state.probeXFrac = Math.max(0.06, Math.min(0.96, xf));
    updateProbeLabel();
    if (reducedMotion) drawFlatPlateScene(0);
  };

  const onPlateDown = (e: PointerEvent) => {
    isDraggingProbe = true;
    updateProbeFromPointer(e);
  };
  const onPlateMove = (e: PointerEvent) => {
    if (isDraggingProbe || e.pointerType === 'mouse') {
      updateProbeFromPointer(e);
    }
  };
  const onPlateUp = () => {
    isDraggingProbe = false;
  };

  prSlider.addEventListener('input', onPrInput);
  reSlider.addEventListener('input', onReInput);
  betaSlider.addEventListener('input', onBetaInput);
  vwSlider.addEventListener('input', onVwInput);

  altSlider.addEventListener('input', onAltInput);
  tasSlider.addEventListener('input', onTasInput);
  isaDevSlider.addEventListener('input', onIsaDevInput);
  chordSlider.addEventListener('input', onChordInput);

  plateCanvas.addEventListener('pointerdown', onPlateDown);
  plateCanvas.addEventListener('pointermove', onPlateMove);
  window.addEventListener('pointerup', onPlateUp);

  const dynamicHandlers: Array<() => void> = [];

  modeButtons.forEach((btn) => {
    const handler = () => {
      const m = btn.dataset.simMode as SimMode | undefined;
      if (m) switchMode(m);
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  bcButtons.forEach((btn) => {
    const handler = () => {
      state.thermalBC = (btn.dataset.thermalBc as ThermalBC) || 'isothermal';
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  dimPresetButtons.forEach((btn) => {
    const handler = () => {
      const key = btn.dataset.preset || 'air';
      const preset = DIM_PRESETS[key];
      if (!preset) return;
      Object.assign(state, preset);
      activeDimPreset = key;
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  flightPresetButtons.forEach((btn) => {
    const handler = () => {
      const key = btn.dataset.flightPreset || 'cruise';
      const preset = FLIGHT_PRESETS[key];
      if (!preset) return;
      state.flight = { ...preset };
      activeFlightPreset = key;
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  const onScaleToggle = () => {
    state.autoScaleY = !state.autoScaleY;
    syncControlsFromState();
    drawFlatPlateScene(0);
  };
  scaleToggleBtn?.addEventListener('click', onScaleToggle);

  const themeObserver = new MutationObserver(() => {
    drawSimilarityProfiles();
    drawFlatPlateScene(0);
  });
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  const visObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  visObserver.observe(root);

  window.addEventListener('resize', resizeCanvases, { passive: true });

  syncModeButtons(false);
  syncControlsFromState();
  resizeCanvases();
  recomputeAndUpdateUI();

  let lastTs = performance.now();
  const loop = (now: number) => {
    rafId = requestAnimationFrame(loop);
    const dt = Math.min(0.05, (now - lastTs) / 1000);
    lastTs = now;
    if (!isVisible || document.hidden || reducedMotion) return;
    drawFlatPlateScene(dt);
  };
  rafId = requestAnimationFrame(loop);

  labCleanup = () => {
    if (rafId !== null) cancelAnimationFrame(rafId);
    rafId = null;
    prSlider.removeEventListener('input', onPrInput);
    reSlider.removeEventListener('input', onReInput);
    betaSlider.removeEventListener('input', onBetaInput);
    vwSlider.removeEventListener('input', onVwInput);
    altSlider.removeEventListener('input', onAltInput);
    tasSlider.removeEventListener('input', onTasInput);
    isaDevSlider.removeEventListener('input', onIsaDevInput);
    chordSlider.removeEventListener('input', onChordInput);
    plateCanvas.removeEventListener('pointerdown', onPlateDown);
    plateCanvas.removeEventListener('pointermove', onPlateMove);
    window.removeEventListener('pointerup', onPlateUp);
    scaleToggleBtn?.removeEventListener('click', onScaleToggle);
    dynamicHandlers.forEach((fn) => fn());
    themeObserver.disconnect();
    visObserver.disconnect();
    window.removeEventListener('resize', resizeCanvases);
  };
}

document.addEventListener('astro:page-load', () => {
  mountBoundaryLayerLab();
});
