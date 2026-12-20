import gsap from 'gsap';
import {
  solveBoundaryLayer,
  type BoundaryLayerSolution,
  type SolverInput,
  type ThermalBC,
} from '@/lib/simulations/boundaryLayerSolver';
import {
  computeISAFlightState,
  getISAStandardAtAltitude,
  getMaxIncompressibleSpeeds,
  type AirspeedInputMode,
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
  approach: { altitudeM: 0, oatC: 15.0, speedMode: 'cas', casMs: 75, tasMs: 75, chordLengthM: 2.5 },
  hotday: { altitudeM: 0, oatC: 35.0, speedMode: 'cas', casMs: 75, tasMs: 78, chordLengthM: 2.0 },
  climb: { altitudeM: 3000, oatC: -4.5, speedMode: 'cas', casMs: 75, tasMs: 88, chordLengthM: 2.5 },
  cruise: { altitudeM: 4500, oatC: -14.2, speedMode: 'cas', casMs: 75, tasMs: 95, chordLengthM: 2.8 },
  highalt: { altitudeM: 6000, oatC: -24.0, speedMode: 'cas', casMs: 68, tasMs: 93, chordLengthM: 3.2 },
  uav: { altitudeM: 1000, oatC: 8.5, speedMode: 'tas', casMs: 27, tasMs: 28, chordLengthM: 0.4 },
};

let labCleanup: (() => void) | null = null;

function formatSci(val: number): string {
  if (val >= 1e8) return `${(val / 1e8).toFixed(2)}×10⁸`;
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

function formatSignedTemp(val: number, digits = 1): string {
  const sign = val >= 0 ? '+' : '−';
  return `${sign}${Math.abs(val).toFixed(digits)} °C`;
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

/** Find similarity coordinate eta/etaT99 where theta(eta) drops below target in [0, 1]. */
function findThetaIsoFrac(solution: BoundaryLayerSolution, level: number): number {
  if (level >= 1) return 0;
  if (level <= 0.01) return 1;
  const { eta, theta, etaT99 } = solution;
  if (etaT99 <= 1e-6) return 0.5;
  for (let i = 1; i < eta.length; i++) {
    if (theta[i] <= level) {
      const denom = theta[i] - theta[i - 1];
      const t = Math.abs(denom) > 1e-12 ? (level - theta[i - 1]) / denom : 0;
      const etaLvl = eta[i - 1] + Math.max(0, Math.min(1, t)) * (eta[i] - eta[i - 1]);
      return Math.max(0, Math.min(1, etaLvl / etaT99));
    }
  }
  return Math.max(0, Math.min(1, 1 - level));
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
        hydroFillBot: 'rgba(116, 140, 171, 0.28)',
        dispStroke: 'rgba(240, 235, 216, 0.55)',
        thermalStroke: '#e88d55',
        thermalHot: 'rgba(232, 141, 85, 0.52)',
        thermalMid: 'rgba(232, 141, 85, 0.20)',
        thermalTop: 'rgba(232, 141, 85, 0.02)',
        thermalIso: 'rgba(240, 235, 216, 0.28)',
        particleHydro: 'rgba(240, 235, 216, 0.62)',
        particleThermCool: 'rgba(158, 179, 203, 0.35)',
        particleThermHot: 'rgba(232, 141, 85, 0.85)',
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
        hydroFillBot: 'rgba(62, 92, 118, 0.24)',
        dispStroke: 'rgba(62, 92, 118, 0.70)',
        thermalStroke: '#c85a2b',
        thermalHot: 'rgba(200, 90, 43, 0.44)',
        thermalMid: 'rgba(200, 90, 43, 0.16)',
        thermalTop: 'rgba(200, 90, 43, 0.02)',
        thermalIso: 'rgba(160, 62, 22, 0.30)',
        particleHydro: 'rgba(29, 45, 68, 0.50)',
        particleThermCool: 'rgba(62, 92, 118, 0.28)',
        particleThermHot: 'rgba(200, 90, 43, 0.82)',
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

  const hydroCanvas = document.getElementById('bl-hydro-canvas') as HTMLCanvasElement | null;
  const thermalCanvas = document.getElementById('bl-thermal-canvas') as HTMLCanvasElement | null;
  if (!hydroCanvas || !thermalCanvas) return;

  const hydroCtx = hydroCanvas.getContext('2d');
  const thermalCtx = thermalCanvas.getContext('2d');
  if (!hydroCtx || !thermalCtx) return;

  // Mode / Card Switch Elements
  const modeButtons = root.querySelectorAll<HTMLButtonElement>('[data-sim-mode]');
  const modeIndicator = document.getElementById('sim-mode-indicator');
  const btnFlipCard = document.getElementById('btn-flip-card') as HTMLButtonElement | null;
  const flipCtaLabel = document.getElementById('flip-cta-label');
  const scanline = document.getElementById('sim-mode-scanline');
  const deckDim = document.getElementById('deck-dimensionless')!;
  const deckFlight = document.getElementById('deck-flight')!;

  // Card 01: Dimensionless Controls
  const prSlider = document.getElementById('slider-pr') as HTMLInputElement;
  const reSlider = document.getElementById('slider-re') as HTMLInputElement;
  const betaSlider = document.getElementById('slider-beta') as HTMLInputElement;
  const vwSlider = document.getElementById('slider-vw') as HTMLInputElement;
  const valPr = document.getElementById('val-pr')!;
  const valRe = document.getElementById('val-re')!;
  const valBeta = document.getElementById('val-beta')!;
  const valVw = document.getElementById('val-vw')!;

  // Card 02: Real Aircraft & ISA Controls
  const altSlider = document.getElementById('slider-alt') as HTMLInputElement;
  const oatSlider = document.getElementById('slider-oat') as HTMLInputElement;
  const speedSlider = document.getElementById('slider-speed') as HTMLInputElement;
  const chordSlider = document.getElementById('slider-chord') as HTMLInputElement;
  const btnResetIsaTemp = document.getElementById('btn-reset-isa-temp') as HTMLButtonElement | null;
  const speedModeButtons = root.querySelectorAll<HTMLButtonElement>('[data-speed-mode]');

  const valAlt = document.getElementById('val-alt')!;
  const subAltIsa = document.getElementById('sub-alt-isa')!;
  const valOat = document.getElementById('val-oat')!;
  const valIsaDev = document.getElementById('val-isadev')!;
  const lblSpeedSlider = document.getElementById('lbl-speed-slider')!;
  const valSpeedPrimary = document.getElementById('val-speed-primary')!;
  const valSpeedDerived = document.getElementById('val-speed-derived')!;
  const valChord = document.getElementById('val-chord')!;
  const valQcMini = document.getElementById('val-qc-mini')!;

  // Live ISA Telemetry Banner Readouts
  const isaPressure = document.getElementById('isa-pressure')!;
  const isaPratio = document.getElementById('isa-pratio')!;
  const isaRho = document.getElementById('isa-rho')!;
  const isaSigma = document.getElementById('isa-sigma')!;
  const isaTas = document.getElementById('isa-tas')!;
  const isaCasSub = document.getElementById('isa-cas-sub')!;
  const isaMach = document.getElementById('isa-mach')!;
  const isaSound = document.getElementById('isa-sound')!;
  const isaNu = document.getElementById('isa-nu')!;
  const isaPrAir = document.getElementById('isa-pr-air')!;
  const isaRe = document.getElementById('isa-re')!;
  const isaTaw = document.getElementById('isa-taw')!;

  // Shared Buttons & Viewport Readouts
  const bcButtons = root.querySelectorAll<HTMLButtonElement>('[data-thermal-bc]');
  const dimPresetButtons = root.querySelectorAll<HTMLButtonElement>('[data-preset]');
  const flightPresetButtons = root.querySelectorAll<HTMLButtonElement>('[data-flight-preset]');
  const scaleToggleBtn = document.getElementById('toggle-scale-y') as HTMLButtonElement | null;
  const outRegime = document.getElementById('out-regime')!;
  const outProbeHydro = document.getElementById('out-probe-hydro')!;
  const outProbeThermal = document.getElementById('out-probe-thermal')!;
  const outThermalBcTag = document.getElementById('out-thermal-bc-tag')!;

  // Adaptive Bottom Strip (6 cells)
  const lblOut1 = document.getElementById('lbl-out-1')!;
  const lblOut2 = document.getElementById('lbl-out-2')!;
  const lblOut3 = document.getElementById('lbl-out-3')!;
  const lblOut4 = document.getElementById('lbl-out-4')!;
  const lblOut5 = document.getElementById('lbl-out-5')!;
  const lblOut6 = document.getElementById('lbl-out-6')!;
  const outVal1 = document.getElementById('out-val-1')!;
  const outVal2 = document.getElementById('out-val-2')!;
  const outVal3 = document.getElementById('out-val-3')!;
  const outVal4 = document.getElementById('out-val-4')!;
  const outVal5 = document.getElementById('out-val-5')!;
  const outVal6 = document.getElementById('out-val-6')!;

  const ctrlTwWrap = document.getElementById('ctrl-tw-wrap');
  const ctrlQwWrap = document.getElementById('ctrl-qw-wrap');
  const twSlider = document.getElementById('slider-tw') as HTMLInputElement | null;
  const qwSlider = document.getElementById('slider-qw') as HTMLInputElement | null;
  const twInput = document.getElementById('input-tw') as HTMLInputElement | null;
  const qwInput = document.getElementById('input-qw') as HTMLInputElement | null;
  const valTinf = document.getElementById('val-tinf');
  const valTwmax = document.getElementById('val-twmax');

  let wallTempC = 80;
  let wallFluxWm2 = 1500;

  const state: LabState = {
    mode: 'dimensionless',
    prandtl: 0.71,
    reynoldsL: 6.38e5,
    beta: 0.0,
    vwStar: 0.0,
    thermalBC: 'isothermal',
    plateLengthM: 1.0,
    flight: { ...FLIGHT_PRESETS.approach },
    probeXFrac: 0.65,
    autoScaleY: false,
  };

  // Logarithmic slider mappings (Card 01)
  const prFromSlider = (t: number) => Math.pow(10, -2 + 4 * t);
  const sliderFromPr = (pr: number) => (Math.log10(Math.max(0.01, Math.min(100, pr))) + 2) / 4;
  const reFromSlider = (t: number) => Math.pow(10, 4 + 3.30103 * t);
  const sliderFromRe = (re: number) => (Math.log10(Math.max(1e4, Math.min(2e7, re))) - 4) / 3.30103;

  let flightState: FlightAtmosphereState = computeISAFlightState(state.flight);
  let solution: BoundaryLayerSolution = solveBoundaryLayer(state);
  let activeDimPreset = 'air';
  let activeFlightPreset = 'approach';
  let isDraggingProbe = false;
  let isFlipping = false;
  let rafId: number | null = null;
  let isVisible = true;
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Separate particle streams for hydrodynamic & thermal viewports
  const hydroParticles: FlowParticle[] = Array.from({ length: 78 }, (_, i) => ({
    x: -0.08 + ((i * 0.6180339) % 1.12),
    yNorm: 0.03 + ((i * 0.3719) % 0.92),
    len: 7 + (i % 5) * 2.0,
    alpha: 0.36 + (i % 4) * 0.14,
  }));

  const thermalParticles: FlowParticle[] = Array.from({ length: 64 }, (_, i) => ({
    x: -0.06 + ((i * 0.51731) % 1.1),
    yNorm: 0.03 + ((i * 0.4317) % 0.92),
    len: 6 + (i % 4) * 1.8,
    alpha: 0.35 + (i % 4) * 0.14,
  }));

  /** Clamp current flight speeds to the incompressible limit (Mach <= 0.30). */
  function clampFlightToIncompressible() {
    const { maxTasMs, maxCasMs } = getMaxIncompressibleSpeeds(
      state.flight.altitudeM,
      state.flight.oatC,
      0.3
    );
    const maxTas = Math.max(15, Math.floor(maxTasMs));
    const maxCas = Math.max(15, Math.floor(maxCasMs));
    state.flight.tasMs = Math.max(15, Math.min(maxTas, state.flight.tasMs));
    state.flight.casMs = Math.max(15, Math.min(maxCas, state.flight.casMs));
    return { maxTas, maxCas };
  }

  function getActiveSolverInput(): SolverInput {
    if (state.mode === 'flight') {
      clampFlightToIncompressible();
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

  function getThermalTemps() {
    const tInfC = state.mode === 'flight' ? flightState.oatC : 20.0;
    const kAir =
      state.mode === 'flight'
        ? 0.0241 * Math.pow((flightState.oatC + 273.15) / 273.15, 0.81)
        : 0.0257;
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const activeReL = state.mode === 'flight' ? flightState.reynoldsL : state.reynoldsL;

    if (state.thermalBC === 'isothermal') {
      const tMax = wallTempC;
      return {
        tInfC,
        tWallMaxC: tMax,
        deltaTMax: tMax - tInfC,
        tWallAt: (_xf: number) => wallTempC,
      };
    }
    const nuL = Math.max(1e-3, solution.nusseltCoeff * Math.sqrt(Math.max(1, activeReL)));
    const deltaTMax = (wallFluxWm2 * activeL) / (kAir * nuL);
    const tMax = tInfC + deltaTMax;
    return {
      tInfC,
      tWallMaxC: tMax,
      deltaTMax,
      tWallAt: (xf: number) => tInfC + deltaTMax * Math.sqrt(Math.max(0.01, xf)),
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

    if (flipCtaLabel) {
      flipCtaLabel.textContent = isFlight
        ? 'Back to Dimensionless Card'
        : 'Flip to Real Aircraft & ISA Card';
    }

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
    if (nextMode === state.mode || isFlipping) return;
    state.mode = nextMode;
    syncModeButtons(true);

    const incomingDeck = nextMode === 'flight' ? deckFlight : deckDim;
    const outgoingDeck = nextMode === 'flight' ? deckDim : deckFlight;

    if (reducedMotion) {
      outgoingDeck.classList.add('hidden');
      incomingDeck.classList.remove('hidden');
      syncControlsFromState();
      recomputeAndUpdateUI();
      return;
    }

    isFlipping = true;
    const incomingItems = incomingDeck.querySelectorAll('[data-deck-item]');
    const tl = gsap.timeline({
      onComplete: () => {
        isFlipping = false;
      },
    });

    // Metallic scanline sweep
    if (scanline) {
      tl.fromTo(
        scanline,
        { scaleX: 0, transformOrigin: nextMode === 'flight' ? 'left center' : 'right center', opacity: 1 },
        { scaleX: 1, duration: 0.28, ease: 'power3.inOut' },
        0
      ).to(
        scanline,
        { scaleX: 0, transformOrigin: nextMode === 'flight' ? 'right center' : 'left center', duration: 0.28, ease: 'power3.out' },
        0.26
      );
    }

    // 3D Perspective Card Flip Out -> Swap -> Flip In
    tl.to(
      outgoingDeck,
      {
        opacity: 0,
        rotateX: nextMode === 'flight' ? -14 : 14,
        y: -10,
        scale: 0.985,
        duration: 0.2,
        ease: 'power2.in',
        transformOrigin: 'center top',
        onComplete: () => {
          outgoingDeck.classList.add('hidden');
          gsap.set(outgoingDeck, { clearProps: 'transform,opacity' });
          incomingDeck.classList.remove('hidden');
          syncControlsFromState();
          recomputeAndUpdateUI();
        },
      },
      0
    );

    tl.fromTo(
      incomingDeck,
      {
        opacity: 0,
        rotateX: nextMode === 'flight' ? 14 : -14,
        y: 12,
        scale: 0.985,
        transformOrigin: 'center top',
      },
      {
        opacity: 1,
        rotateX: 0,
        y: 0,
        scale: 1,
        duration: 0.36,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
      },
      0.21
    );

    tl.fromTo(
      incomingItems,
      { opacity: 0, y: 12 },
      {
        opacity: 1,
        y: 0,
        duration: 0.32,
        stagger: 0.025,
        ease: 'power3.out',
        clearProps: 'transform,opacity',
      },
      0.24
    );
  }

  function syncControlsFromState() {
    // Card 01: Dimensionless controls
    prSlider.value = sliderFromPr(state.prandtl).toFixed(4);
    reSlider.value = sliderFromRe(state.reynoldsL).toFixed(4);
    betaSlider.value = state.beta.toFixed(3);
    vwSlider.value = state.vwStar.toFixed(3);

    valPr.textContent = formatPr(state.prandtl);
    valRe.textContent = formatSci(state.reynoldsL);
    valBeta.textContent = (state.beta >= 0 ? '+' : '') + state.beta.toFixed(3);
    valVw.textContent = (state.vwStar >= 0 ? '+' : '') + state.vwStar.toFixed(2);

    // Card 02: Real Flight & ISA Atmosphere controls (capped at Mach <= 0.30)
    const { maxTas, maxCas } = clampFlightToIncompressible();
    flightState = computeISAFlightState(state.flight);
    const altFt = Math.round(state.flight.altitudeM / 0.3048);
    altSlider.value = String(altFt);
    oatSlider.value = state.flight.oatC.toFixed(1);
    chordSlider.value = state.flight.chordLengthM.toFixed(1);

    // Configure Airspeed slider bounds for IAS(P) vs TAS (exact M <= 0.30 cap)
    const isCas = state.flight.speedMode === 'cas';
    speedSlider.min = '15';
    speedSlider.max = String(isCas ? maxCas : maxTas);
    speedSlider.value = String(Math.round(isCas ? state.flight.casMs : state.flight.tasMs));

    lblSpeedSlider.textContent = isCas ? 'Pitot IAS' : 'True Airspeed';
    if (isCas) {
      valSpeedPrimary.textContent = `${flightState.casMs.toFixed(0)} m/s IAS`;
      valSpeedDerived.textContent = `→ ${flightState.airspeedMs.toFixed(1)} m/s TAS`;
    } else {
      valSpeedPrimary.textContent = `${flightState.airspeedMs.toFixed(0)} m/s TAS`;
      valSpeedDerived.textContent = `→ ${flightState.casMs.toFixed(1)} m/s IAS`;
    }

    const altFtDisplay = Math.round(state.flight.altitudeM / 0.3048);
    valAlt.textContent = `${altFtDisplay.toLocaleString('en-US')} ft · ${flightState.flightLevel}`;
    subAltIsa.textContent = `ISA: ${formatSignedTemp(flightState.isaTempC, 1)}`;
    valOat.textContent = formatSignedTemp(flightState.oatC, 1);
    valIsaDev.textContent = `ΔISA ${formatSignedTemp(flightState.isaDevC, 1)}`;
    valChord.textContent = `${state.flight.chordLengthM.toFixed(1)} m`;
    valQcMini.textContent = `${flightState.impactPressureKpa.toFixed(2)} kPa`;

    // Live ISA Banner
    isaPressure.textContent = `${flightState.pressureHpa.toFixed(1)} hPa`;
    isaPratio.textContent = `${flightState.pressureRatio.toFixed(3)} P₀ · ${(flightState.pressurePa / 1000).toFixed(1)} kPa`;
    isaRho.textContent = `${flightState.densityKgM3.toFixed(3)} kg/m³`;
    isaSigma.textContent = `σ = ${flightState.densityRatio.toFixed(3)} ρ₀`;
    isaTas.textContent = `${flightState.airspeedMs.toFixed(1)} m/s`;
    isaCasSub.textContent = `IAS ${flightState.casMs.toFixed(0)} m/s · ${flightState.airspeedKt.toFixed(0)} kt`;
    isaMach.textContent = `M ${flightState.mach.toFixed(2)}`;
    isaSound.textContent = `a = ${flightState.speedOfSoundMs.toFixed(1)} m/s`;
    isaNu.textContent = `${formatNuSci(flightState.nuM2S)} m²/s`;
    isaPrAir.textContent = `Pr = ${flightState.prandtlAir.toFixed(3)} (air)`;
    isaRe.textContent = formatSci(flightState.reynoldsL);
    isaTaw.textContent = `T_aw = ${formatSignedTemp(flightState.recoveryTempC, 1)}`;

    // Airspeed sub-mode buttons [IAS(P) | TAS]
    speedModeButtons.forEach((btn) => {
      const active = btn.dataset.speedMode === state.flight.speedMode;
      btn.setAttribute('aria-pressed', String(active));
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    // Thermal BC buttons (synced on both cards)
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

    outThermalBcTag.innerHTML = state.thermalBC === 'const-flux' ? 'q<sub>w</sub> Const' : 'T<sub>w</sub> Const';
    syncThermalTempReadouts();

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
      scaleToggleBtn.textContent = state.autoScaleY ? 'Scale: Auto-Fit (Synced)' : 'Scale: Fixed (Synced)';
    }
  }

  function syncThermalTempReadouts() {
    const isConstFlux = state.thermalBC === 'const-flux';
    ctrlTwWrap?.classList.toggle('hidden', isConstFlux);
    ctrlQwWrap?.classList.toggle('hidden', !isConstFlux);
    if (twSlider) twSlider.value = String(Math.max(-60, Math.min(250, wallTempC)));
    if (qwSlider) qwSlider.value = String(Math.max(100, Math.min(10000, wallFluxWm2)));
    if (twInput && document.activeElement !== twInput) twInput.value = String(Math.round(wallTempC));
    if (qwInput && document.activeElement !== qwInput) qwInput.value = String(Math.round(wallFluxWm2));
    const temps = getThermalTemps();
    if (valTinf) valTinf.textContent = `${temps.tInfC.toFixed(1)} °C`;
    if (valTwmax) valTwmax.textContent = `${temps.tWallMaxC.toFixed(1)} °C`;
  }

  /** Compute local skin-friction coefficient C_f(x) at probe station for real shear stress tau_w [Pa]. */
  function computeProbeWallShearPa(): number {
    const xf = Math.max(0.02, state.probeXFrac);
    const reX = Math.max(1e3, flightState.reynoldsL * xf);
    let cfLocal: number;
    if (solution.hasTransition && xf > solution.xTrFrac) {
      // Schlichting local turbulent skin friction: C_f(x) = (2 log10(Re_x) - 0.65)^(-2.3)
      const denom = Math.max(2.0, 2.0 * Math.log10(reX) - 0.65);
      cfLocal = Math.pow(denom, -2.3);
    } else {
      cfLocal = solution.cfSqrtRex / Math.sqrt(reX);
    }
    return flightState.dynamicPressurePa * cfLocal;
  }

  function updateProbeLabels() {
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const d99AtProbe = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac) * 1000;
    const dT99AtProbe = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac) * 1000;
    const temps = getThermalTemps();
    const twLocalC = temps.tWallAt(state.probeXFrac);

    if (state.mode === 'flight') {
      const xM = state.probeXFrac * activeL;
      outProbeHydro.textContent = `x = ${xM.toFixed(2)} m · δ₉₉ = ${d99AtProbe.toFixed(1)} mm`;
      outProbeThermal.textContent = `x = ${xM.toFixed(2)} m · δₜ = ${dT99AtProbe.toFixed(1)} mm · T_w = ${twLocalC.toFixed(1)} °C`;
      // Also refresh probe-dependent shear stress cell in Real Flight mode
      outVal6.textContent = `${computeProbeWallShearPa().toFixed(2)} Pa`;
    } else {
      outProbeHydro.textContent = `x/L = ${state.probeXFrac.toFixed(2)} · δ₉₉ = ${d99AtProbe.toFixed(2)} mm`;
      outProbeThermal.textContent = `x/L = ${state.probeXFrac.toFixed(2)} · δₜ = ${dT99AtProbe.toFixed(2)} mm · T_w = ${twLocalC.toFixed(1)} °C`;
    }
  }

  function recomputeAndUpdateUI() {
    const solverInput = getActiveSolverInput();
    solution = solveBoundaryLayer(solverInput);

    const activeL = solverInput.plateLengthM ?? 1.0;
    const d99End = solution.delta99EndMm;
    const dT99End = solution.deltaT99EndMm;
    const endRatio = d99End > 1e-6 ? dT99End / d99End : solution.thetaRatio;

    lblOut1.innerHTML = `<span class="normal-case">&delta;<sub>99</sub> (L = ${activeL.toFixed(1)} m)</span>`;
    lblOut2.innerHTML = `<span class="normal-case">&delta;<sub>T,99</sub> (L = ${activeL.toFixed(1)} m)</span>`;
    outVal1.textContent = `${d99End.toFixed(2)} mm`;
    outVal2.textContent = `${dT99End.toFixed(2)} mm`;

    if (state.mode === 'flight') {
      const dragForcePerM = flightState.dynamicPressurePa * activeL * solution.cdTotal;
      const tauWProbePa = computeProbeWallShearPa();

      lblOut3.innerHTML = 'True Airspeed <span class="normal-case">U<sub>&infin;</sub></span>';
      outVal3.textContent = `${flightState.airspeedMs.toFixed(1)} m/s`;

      lblOut4.innerHTML = 'Dynamic Press. <span class="normal-case">q</span>';
      outVal4.textContent = `${flightState.dynamicPressureKpa.toFixed(2)} kPa`;

      lblOut5.innerHTML = 'Friction Drag <span class="normal-case">D&prime;</span>';
      outVal5.textContent = `${dragForcePerM.toFixed(1)} N/m`;

      lblOut6.innerHTML = 'Wall Shear <span class="normal-case">&tau;<sub>w</sub></span>';
      outVal6.textContent = `${tauWProbePa.toFixed(2)} Pa`;
    } else {
      lblOut3.innerHTML = 'Ratio <span class="normal-case">&delta;<sub>T</sub> / &delta;</span>';
      outVal3.textContent = `${endRatio.toFixed(2)}×`;

      lblOut4.innerHTML = 'Wall Shear <span class="normal-case">f&apos;&apos;(0)</span>';
      outVal4.textContent = solution.fpp0.toFixed(4);

      lblOut5.innerHTML = 'Shape Factor <span class="normal-case">H</span>';
      outVal5.textContent = solution.shapeFactorH.toFixed(2);

      lblOut6.innerHTML = 'Two-Sided <span class="normal-case">C<sub>d</sub></span>';
      outVal6.textContent = solution.cdTotal.toFixed(5);
    }

    outRegime.textContent = solution.regime;
    syncThermalTempReadouts();
    updateProbeLabels();

    if (reducedMotion) {
      drawHydroScene(0);
      drawThermalScene(0);
    }
  }

  // Canvas sizing helpers
  let hydroW = 0;
  let hydroH = 0;
  let thermalW = 0;
  let thermalH = 0;

  function resizeCanvases() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const hr = hydroCanvas!.getBoundingClientRect();
    hydroW = hr.width;
    hydroH = hr.height;
    hydroCanvas!.width = Math.max(1, Math.floor(hydroW * dpr));
    hydroCanvas!.height = Math.max(1, Math.floor(hydroH * dpr));
    hydroCtx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    const tr = thermalCanvas!.getBoundingClientRect();
    thermalW = tr.width;
    thermalH = tr.height;
    thermalCanvas!.width = Math.max(1, Math.floor(thermalW * dpr));
    thermalCanvas!.height = Math.max(1, Math.floor(thermalH * dpr));
    thermalCtx!.setTransform(dpr, 0, 0, dpr, 0, 0);

    drawHydroScene(0);
    drawThermalScene(0);
  }

  /** Both viewports share the EXACT same vertical physical scale [m] for 1:1 visual comparison. */
  function getSharedYScaleMaxM(): number {
    if (state.autoScaleY) {
      return Math.max(0.008, solution.maxThicknessM * 1.24);
    }
    const baseFixedM = state.mode === 'flight' ? 0.065 : 0.028;
    return Math.max(baseFixedM, solution.maxThicknessM * 1.15);
  }

  function getPlotGeom(w: number, h: number) {
    const padL = w < 440 ? 48 : 64;
    const padR = 20;
    const padT = 28;
    const padB = 42;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const plateY = padT + plotH;
    return { padL, padR, padT, padB, plotW, plotH, plateY };
  }

  function drawCommonGridAndAxes(
    ctx: CanvasRenderingContext2D,
    w: number,
    h: number,
    yMaxM: number,
    pal: ReturnType<typeof getThemePalette>
  ) {
    const { padL, padT, plotW, plotH, plateY } = getPlotGeom(w, h);
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const xToPx = (xf: number) => padL + xf * plotW;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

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
      ctx.fillText(`${mmVal} mm`, padL - 8, gy);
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
      ctx.textAlign = i === 0 ? 'left' : i === 4 ? 'right' : 'center';
      ctx.textBaseline = 'top';
      const xLabel =
        i === 0
          ? 'x = 0'
          : state.mode === 'flight'
            ? `${(xf * activeL).toFixed(2)} m`
            : `${(xf * 100).toFixed(0)}% L`;
      ctx.fillText(xLabel, gx, plateY + 16);
    }
  }

  /* =========================================================================
     VIEWPORT 1 (LEFT): Hydrodynamic / Velocity Boundary Layer (60 FPS)
     ========================================================================= */
  function drawHydroScene(dt: number) {
    if (!hydroCtx || hydroW === 0 || hydroH === 0) return;
    const ctx = hydroCtx;
    const pal = getThemePalette();
    const yMaxM = getSharedYScaleMaxM();

    drawCommonGridAndAxes(ctx, hydroW, hydroH, yMaxM, pal);

    const { padL, padT, plotW, plotH, plateY } = getPlotGeom(hydroW, hydroH);
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const activeVw = state.mode === 'flight' ? 0 : state.vwStar;
    const xToPx = (xf: number) => padL + xf * plotW;
    const yMToPx = (yM: number) => plateY - (yM / yMaxM) * plotH;

    // 1. Freestream arrows + HUD
    ctx.strokeStyle = pal.axis;
    ctx.fillStyle = pal.axis;
    ctx.lineWidth = 1;
    const arrowRows = 4;
    for (let r = 0; r < arrowRows; r++) {
      const ay = padT + ((r + 0.5) / arrowRows) * plotH;
      const x1 = 8;
      const x2 = padL - 18;
      if (x2 > x1 + 8) {
        ctx.beginPath();
        ctx.moveTo(x1, ay);
        ctx.lineTo(x2, ay);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x2, ay);
        ctx.lineTo(x2 - 4.5, ay - 2.3);
        ctx.lineTo(x2 - 4.5, ay + 2.3);
        ctx.closePath();
        ctx.fill();
      }
    }

    ctx.fillStyle = pal.textMuted;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const hydroHud =
      state.mode === 'flight'
        ? `U∞ = ${flightState.airspeedMs.toFixed(1)} m/s · ${flightState.flightLevel} · P = ${flightState.pressureHpa.toFixed(0)} hPa`
        : `Re_L = ${formatSci(state.reynoldsL)} · β = ${(state.beta >= 0 ? '+' : '') + state.beta.toFixed(2)} · vw* = ${state.vwStar.toFixed(2)}`;
    ctx.fillText(hydroHud, 10, 7);

    // 2. Hydrodynamic BL fill (clean — NO thermal overlap!)
    const nX = solution.xFrac.length;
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

    // 3. Animated velocity particles
    const speedBase =
      state.mode === 'flight' ? 0.14 + (Math.min(280, flightState.airspeedMs) / 280) * 0.36 : 0.24;

    for (let i = 0; i < hydroParticles.length; i++) {
      const p = hydroParticles[i];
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
          p.x = -0.05;
          p.yNorm = 0.03 + ((i * 0.3719 + performance.now() * 0.00001) % 0.93);
        }
      }

      if (p.x >= 0 && p.x <= 1) {
        const px = xToPx(p.x);
        const py = plateY - p.yNorm * plotH;
        const streakLen = p.len * (0.28 + 0.72 * uRatio);
        ctx.strokeStyle = pal.particleHydro;
        ctx.globalAlpha = p.alpha * (0.45 + 0.55 * uRatio);
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(px - streakLen, py);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // 4. Displacement thickness delta*(x)
    ctx.save();
    ctx.strokeStyle = pal.dispStroke;
    ctx.lineWidth = 1.1;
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

    // 5. Hydrodynamic edge curve delta_99(x)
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

    // 6. Transition marker x_tr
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
      ctx.font = '600 9.5px "Saira", sans-serif';
      ctx.textAlign = solution.xTrFrac > 0.72 ? 'right' : 'left';
      ctx.textBaseline = 'top';
      const trText =
        state.mode === 'flight'
          ? `x_tr = ${(solution.xTrFrac * activeL).toFixed(2)} m`
          : `x_tr = ${(solution.xTrFrac * 100).toFixed(0)}% L`;
      ctx.fillText(trText, trX + (solution.xTrFrac > 0.72 ? -5 : 5), padT + 4);
    }

    // 7. Synchronized probe + local velocity vectors u(y)
    const probeX = xToPx(state.probeXFrac);
    const probeD99M = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac);
    const probeD99Y = Math.max(padT, yMToPx(probeD99M));

    ctx.save();
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(probeX, padT);
    ctx.lineTo(probeX, plateY);
    ctx.stroke();
    ctx.restore();

    const vecMaxW = Math.min(44, plotW * 0.11);
    const nVecs = 8;
    const vecTopM = Math.min(yMaxM * 0.95, Math.max(probeD99M * 1.15, yMaxM * 0.28));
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
        ctx.lineTo(probeX + len - 3.8, py - 1.9);
        ctx.lineTo(probeX + len - 3.8, py + 1.9);
        ctx.closePath();
        ctx.fill();
      }
    }

    // Probe marker square
    ctx.fillStyle = pal.hydroStroke;
    ctx.fillRect(probeX - 3.5, probeD99Y - 3.5, 7, 7);

    // Trailing-edge callout
    const labelX = xToPx(0.985);
    const yHydroEnd = Math.max(padT + 12, yMToPx(solution.delta99EndMm / 1000));
    ctx.font = '600 10.5px "Saira", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = pal.hydroStroke;
    ctx.fillText(`δ₉₉ = ${solution.delta99EndMm.toFixed(1)} mm`, labelX, yHydroEnd - 9);

    // 8. Solid Flat Plate + Porous Suction/Blowing Arrows
    const plateThick = 10;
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
      const nArrows = 9;
      const arrowLen = 7 + Math.min(11, Math.abs(activeVw) * 17);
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
          ctx.lineTo(ax - 2.4, yEnd + 4.2);
          ctx.lineTo(ax + 2.4, yEnd + 4.2);
        } else {
          ctx.moveTo(ax, yEnd);
          ctx.lineTo(ax - 2.4, yEnd - 4.2);
          ctx.lineTo(ax + 2.4, yEnd - 4.2);
        }
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  /* =========================================================================
     VIEWPORT 2 (RIGHT): Thermal Boundary Layer & Heat Plume (60 FPS)
     ========================================================================= */
  function drawThermalScene(dt: number) {
    if (!thermalCtx || thermalW === 0 || thermalH === 0) return;
    const ctx = thermalCtx;
    const pal = getThemePalette();
    const yMaxM = getSharedYScaleMaxM();

    drawCommonGridAndAxes(ctx, thermalW, thermalH, yMaxM, pal);

    const { padL, padT, plotW, plotH, plateY } = getPlotGeom(thermalW, thermalH);
    const activeL = state.mode === 'flight' ? flightState.chordLengthM : 1.0;
    const xToPx = (xf: number) => padL + xf * plotW;
    const yMToPx = (yM: number) => plateY - (yM / yMaxM) * plotH;

    // 1. Thermal HUD
    ctx.fillStyle = pal.textMuted;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const thermalHud =
      state.mode === 'flight'
        ? `OAT = ${formatSignedTemp(flightState.oatC, 1)} · T_aw = ${formatSignedTemp(flightState.recoveryTempC, 1)} · Pr = ${flightState.prandtlAir.toFixed(3)}`
        : `Pr = ${formatPr(state.prandtl)} · δ_T/δ = ${solution.thetaRatio.toFixed(2)}× · Nu_x/√Re_x = ${solution.nusseltCoeff.toFixed(3)}`;
    ctx.fillText(thermalHud, 10, 7);

    // 2. 2D Thermal Field — Smooth Isotherm Bands (both outside in freestream T_inf and inside delta_T,99)
    const temps = getThermalTemps();
    const nX = solution.xFrac.length;
    const isCooling = temps.deltaTMax < -0.1;

    const tempToRgba = (colorPos: number, alpha: number): string => {
      const t = Math.max(0, Math.min(1, colorPos));
      // 5-stop thermal palette: Deep Blue (cold) -> Cyan -> Amber -> Orange -> Crimson (hot)
      const stops: [number, number, number][] = [
        [37, 99, 235],
        [6, 182, 212],
        [245, 158, 11],
        [234, 88, 12],
        [220, 38, 38],
      ];
      const scaled = t * (stops.length - 1);
      const i0 = Math.min(stops.length - 2, Math.floor(scaled));
      const f = scaled - i0;
      const r = Math.round(stops[i0][0] + (stops[i0 + 1][0] - stops[i0][0]) * f);
      const g = Math.round(stops[i0][1] + (stops[i0 + 1][1] - stops[i0][1]) * f);
      const b = Math.round(stops[i0][2] + (stops[i0 + 1][2] - stops[i0][2]) * f);
      return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
    };

    const mapNormTempToColorPos = (normT: number) =>
      isCooling ? 0.78 * (1 - normT) : normT;

    /** Exact physical height y [m] of isotherm level (T - T_inf)/(T_w,max - T_inf) = lvl at station i. */
    const yIsoAt = (i: number, lvl: number): number => {
      const xf = solution.xFrac[i];
      const dT99 = solution.deltaT99M[i];
      if (dT99 <= 1e-7) return 0;
      const wallAmp = state.thermalBC === 'const-flux' ? Math.sqrt(Math.max(1e-4, xf)) : 1.0;
      const thetaReq = lvl / wallAmp;
      if (thetaReq >= 1.0) return 0;
      if (thetaReq <= 0.01) return dT99;
      if (solution.hasTransition && xf > solution.xTrFrac) {
        return dT99 * Math.pow(Math.max(0, 1 - thetaReq), 7);
      }
      return dT99 * findThetaIsoFrac(solution, thetaReq);
    };

    // Ambient freestream zone outside thermal boundary layer (T = T_inf)
    ctx.save();
    ctx.fillStyle = tempToRgba(mapNormTempToColorPos(0), 0.14);
    ctx.fillRect(padL, padT, plotW, plotH);

    // Smooth filled isotherm bands inside thermal BL (outermost to innermost)
    const bandLevels = [0.01, 0.08, 0.18, 0.30, 0.44, 0.58, 0.72, 0.86];
    for (let b = 0; b < bandLevels.length; b++) {
      const lvl = bandLevels[b];
      const nextLvl = b < bandLevels.length - 1 ? bandLevels[b + 1] : 1.0;
      const midLvl = 0.5 * (lvl + nextLvl);
      ctx.beginPath();
      ctx.moveTo(xToPx(solution.xFrac[0]), plateY);
      for (let i = 0; i < nX; i++) {
        ctx.lineTo(xToPx(solution.xFrac[i]), Math.max(padT, yMToPx(yIsoAt(i, lvl))));
      }
      ctx.lineTo(xToPx(solution.xFrac[nX - 1]), plateY);
      ctx.closePath();
      ctx.fillStyle = tempToRgba(mapNormTempToColorPos(midLvl), 0.22 + 0.42 * midLvl);
      ctx.fill();
    }
    ctx.restore();

    // Subtle ambient freestream temperature tag (top-left inside plot area)
    ctx.save();
    ctx.fillStyle = pal.textMuted;
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText(`T∞ = ${temps.tInfC.toFixed(1)}°C (freestream)`, padL + 8, padT + 6);
    ctx.restore();

    // 3. Crisp Isotherm Contour Lines (25%, 50%, 75% of ΔT_max) with non-overlapping °C labels
    const isoLevels = [0.25, 0.5, 0.75];
    ctx.save();
    ctx.strokeStyle = pal.thermalIso;
    ctx.lineWidth = 1.0;
    ctx.setLineDash([3, 3]);
    let lastLabelY = -999;
    for (const lvl of isoLevels) {
      ctx.beginPath();
      for (let i = 0; i < nX; i++) {
        const px = xToPx(solution.xFrac[i]);
        const py = Math.max(padT, yMToPx(yIsoAt(i, lvl)));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      const endY = Math.max(padT + 12, yMToPx(yIsoAt(nX - 1, lvl)));
      if (Math.abs(endY - lastLabelY) >= 11 && plateY - endY >= 7) {
        const isoTempC = temps.tInfC + lvl * temps.deltaTMax;
        ctx.fillStyle = pal.text;
        ctx.font = '8.5px "JetBrains Mono", monospace';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'bottom';
        ctx.fillText(`${isoTempC.toFixed(0)}°C`, xToPx(0.985), endY - 1.5);
        lastLabelY = endY;
      }
    }
    ctx.restore();

    // Compact Temperature Colorbar (top-right inside plot area)
    ctx.save();
    const cbW = 92;
    const cbH = 7;
    const cbX = padL + plotW - cbW - 8;
    const cbY = padT + 6;
    ctx.fillStyle = pal.bg;
    ctx.globalAlpha = 0.78;
    ctx.fillRect(cbX - 5, cbY - 3, cbW + 10, cbH + 17);
    ctx.globalAlpha = 1.0;
    const cbGrad = ctx.createLinearGradient(cbX, 0, cbX + cbW, 0);
    for (const stop of [0, 0.25, 0.5, 0.75, 1]) {
      cbGrad.addColorStop(stop, tempToRgba(mapNormTempToColorPos(stop), 0.92));
    }
    ctx.fillStyle = cbGrad;
    ctx.fillRect(cbX, cbY, cbW, cbH);
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 0.8;
    ctx.strokeRect(cbX, cbY, cbW, cbH);
    ctx.fillStyle = pal.textMuted;
    ctx.font = '8.5px "JetBrains Mono", monospace';
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText(`${temps.tInfC.toFixed(0)}°C`, cbX, cbY + cbH + 2);
    ctx.textAlign = 'right';
    ctx.fillText(`${temps.tWallMaxC.toFixed(0)}°C`, cbX + cbW, cbY + cbH + 2);
    ctx.restore();

    // 4. Thermal convection tracer streaks (warm inside thermal plume, muted outside)
    const speedBase =
      state.mode === 'flight' ? 0.14 + (Math.min(280, flightState.airspeedMs) / 280) * 0.36 : 0.24;

    for (let i = 0; i < thermalParticles.length; i++) {
      const p = thermalParticles[i];
      const yM = p.yNorm * yMaxM;
      let uRatio = 1.0;
      let thetaLocal = 0.0;

      if (p.x > 0.002 && p.x <= 1.0) {
        const d99 = sampleAlongPlate(solution.xFrac, solution.delta99M, p.x);
        const dT99 = sampleAlongPlate(solution.xFrac, solution.deltaT99M, p.x);
        if (d99 > 1e-6 && yM < d99 * 1.15) {
          if (solution.hasTransition && p.x > solution.xTrFrac) {
            uRatio = Math.pow(Math.min(1, yM / d99), 1 / 7);
          } else {
            uRatio = sampleProfile(solution.eta, solution.fp, (yM / d99) * solution.eta99);
          }
        }
        if (dT99 > 1e-6 && yM < dT99) {
          if (solution.hasTransition && p.x > solution.xTrFrac) {
            thetaLocal = Math.max(0, 1 - Math.pow(yM / dT99, 1 / 7));
          } else {
            thetaLocal = sampleProfile(solution.eta, solution.theta, (yM / dT99) * solution.etaT99);
          }
        }
      }

      if (dt > 0 && !reducedMotion) {
        p.x += Math.max(0.06, uRatio) * speedBase * dt;
        if (p.x > 1.03) {
          p.x = -0.05;
          p.yNorm = 0.03 + ((i * 0.4317 + performance.now() * 0.00001) % 0.93);
        }
      }

      if (p.x >= 0 && p.x <= 1) {
        const px = xToPx(p.x);
        const py = plateY - p.yNorm * plotH;
        const streakLen = p.len * (0.3 + 0.7 * uRatio);
        ctx.strokeStyle = thetaLocal > 0.08 ? pal.particleThermHot : pal.particleThermCool;
        ctx.globalAlpha = thetaLocal > 0.08 ? 0.35 + 0.6 * thetaLocal : p.alpha * 0.55;
        ctx.lineWidth = thetaLocal > 0.08 ? 1.4 : 1.0;
        ctx.beginPath();
        ctx.moveTo(px - streakLen, py);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // 5. Thermal edge curve delta_T,99(x)
    ctx.save();
    ctx.strokeStyle = pal.thermalStroke;
    ctx.lineWidth = 2.4;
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

    // 6. Transition marker x_tr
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
      ctx.font = '600 9.5px "Saira", sans-serif';
      ctx.textAlign = solution.xTrFrac > 0.72 ? 'right' : 'left';
      ctx.textBaseline = 'top';
      const trText =
        state.mode === 'flight'
          ? `x_tr = ${(solution.xTrFrac * activeL).toFixed(2)} m`
          : `x_tr = ${(solution.xTrFrac * 100).toFixed(0)}% L`;
      ctx.fillText(trText, trX + (solution.xTrFrac > 0.72 ? -5 : 5), padT + 4);
    }

    // 7. Synchronized probe + local temperature excess profile theta(y)
    const probeX = xToPx(state.probeXFrac);
    const probeDT99M = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac);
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

    const profMaxW = Math.min(44, plotW * 0.11);
    const nBars = 8;
    const profTopM = Math.min(yMaxM * 0.95, Math.max(probeDT99M * 1.15, yMaxM * 0.28));
    // Wall excess amplitude scales as sqrt(x/L) under constant heat flux
    const wallAmp = state.thermalBC === 'const-flux' ? Math.sqrt(Math.max(0.15, state.probeXFrac)) : 1.0;

    ctx.strokeStyle = pal.thermalStroke;
    ctx.fillStyle = pal.thermalStroke;
    ctx.lineWidth = 1.3;

    ctx.beginPath();
    ctx.moveTo(probeX + wallAmp * profMaxW, plateY);
    for (let k = 1; k <= 24; k++) {
      const yM = (k / 24) * profTopM;
      let th = 0.0;
      if (probeDT99M > 1e-6 && yM < probeDT99M * 1.1) {
        if (solution.hasTransition && state.probeXFrac > solution.xTrFrac) {
          th = Math.max(0, 1 - Math.pow(Math.min(1, yM / probeDT99M), 1 / 7));
        } else {
          th = sampleProfile(solution.eta, solution.theta, (yM / probeDT99M) * solution.etaT99);
        }
      }
      ctx.lineTo(probeX + th * wallAmp * profMaxW, yMToPx(yM));
    }
    ctx.stroke();

    for (let k = 0; k < nBars; k++) {
      const yM = ((k + 0.35) / nBars) * profTopM;
      let th = 0.0;
      if (probeDT99M > 1e-6 && yM < probeDT99M * 1.1) {
        if (solution.hasTransition && state.probeXFrac > solution.xTrFrac) {
          th = Math.max(0, 1 - Math.pow(Math.min(1, yM / probeDT99M), 1 / 7));
        } else {
          th = sampleProfile(solution.eta, solution.theta, (yM / probeDT99M) * solution.etaT99);
        }
      }
      const len = th * wallAmp * profMaxW;
      if (len > 1.5) {
        const py = yMToPx(yM);
        ctx.globalAlpha = 0.35 + 0.65 * th;
        ctx.beginPath();
        ctx.moveTo(probeX, py);
        ctx.lineTo(probeX + len, py);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Probe marker square on delta_T,99
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillRect(probeX - 3.5, probeDT99Y - 3.5, 7, 7);

    // Trailing-edge callout
    const labelX = xToPx(0.985);
    const yThermEnd = Math.max(padT + 12, yMToPx(solution.deltaT99EndMm / 1000));
    ctx.font = '600 10.5px "Saira", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillText(`δₜ = ${solution.deltaT99EndMm.toFixed(1)} mm`, labelX, yThermEnd - 9);

    // 8. Heated Flat Plate Surface
    const plateThick = 10;
    const wallGrad = ctx.createLinearGradient(padL, 0, padL + plotW, 0);
    if (state.thermalBC === 'const-flux') {
      wallGrad.addColorStop(0, 'rgba(232, 141, 85, 0.25)');
      wallGrad.addColorStop(1, pal.thermalStroke);
    } else {
      wallGrad.addColorStop(0, pal.thermalStroke);
      wallGrad.addColorStop(1, pal.thermalStroke);
    }
    ctx.fillStyle = wallGrad;
    ctx.fillRect(padL, plateY - 2.5, plotW, 3.5);

    ctx.fillStyle = pal.plateFill;
    ctx.fillRect(padL, plateY + 1, plotW, plateThick);
    ctx.strokeStyle = pal.plateStroke;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, plateY + 1);
    ctx.lineTo(padL + plotW, plateY + 1);
    ctx.stroke();
  }

  // =========================================================================
  // Event Bindings — Card 01 (Dimensionless)
  // =========================================================================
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

  // =========================================================================
  // Event Bindings — Card 02 (Real Aircraft & ISA Atmosphere Mini-Simulator)
  // =========================================================================
  const onAltInput = () => {
    // Preserve the user's current ΔISA offset smoothly when changing altitude!
    const prevIsa = getISAStandardAtAltitude(state.flight.altitudeM).isaTempC;
    const currentDeltaIsa = state.flight.oatC - prevIsa;
    const nextAlt = parseFloat(altSlider.value) * 0.3048;
    const nextIsa = getISAStandardAtAltitude(nextAlt).isaTempC;

    state.flight.altitudeM = nextAlt;
    state.flight.oatC = Math.max(-75, Math.min(45, Math.round((nextIsa + currentDeltaIsa) * 2) / 2));
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onOatInput = () => {
    state.flight.oatC = parseFloat(oatSlider.value);
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onResetIsaTemp = () => {
    const std = getISAStandardAtAltitude(state.flight.altitudeM).isaTempC;
    state.flight.oatC = Math.round(std * 2) / 2;
    activeFlightPreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onSpeedInput = () => {
    const v = parseFloat(speedSlider.value);
    if (state.flight.speedMode === 'cas') {
      state.flight.casMs = v;
      // Keep tasMs mirrored to computed TAS for seamless mode switching
      const next = computeISAFlightState(state.flight);
      state.flight.tasMs = next.airspeedMs;
    } else {
      state.flight.tasMs = v;
      const next = computeISAFlightState(state.flight);
      state.flight.casMs = next.casMs;
    }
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

  // Synchronized interactive probe across BOTH canvases
  const updateProbeFromPointer = (canvas: HTMLCanvasElement, e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    const { padL, plotW } = getPlotGeom(rect.width, rect.height);
    const xf = (e.clientX - rect.left - padL) / plotW;
    state.probeXFrac = Math.max(0.06, Math.min(0.96, xf));
    updateProbeLabels();
    if (reducedMotion) {
      drawHydroScene(0);
      drawThermalScene(0);
    }
  };

  const onHydroDown = (e: PointerEvent) => {
    isDraggingProbe = true;
    updateProbeFromPointer(hydroCanvas, e);
  };
  const onHydroMove = (e: PointerEvent) => {
    if (isDraggingProbe || e.pointerType === 'mouse') {
      updateProbeFromPointer(hydroCanvas, e);
    }
  };
  const onThermalDown = (e: PointerEvent) => {
    isDraggingProbe = true;
    updateProbeFromPointer(thermalCanvas, e);
  };
  const onThermalMove = (e: PointerEvent) => {
    if (isDraggingProbe || e.pointerType === 'mouse') {
      updateProbeFromPointer(thermalCanvas, e);
    }
  };
  const onPointerUp = () => {
    isDraggingProbe = false;
  };

  prSlider.addEventListener('input', onPrInput);
  reSlider.addEventListener('input', onReInput);
  betaSlider.addEventListener('input', onBetaInput);
  vwSlider.addEventListener('input', onVwInput);

  altSlider.addEventListener('input', onAltInput);
  oatSlider.addEventListener('input', onOatInput);
  speedSlider.addEventListener('input', onSpeedInput);
  chordSlider.addEventListener('input', onChordInput);
  btnResetIsaTemp?.addEventListener('click', onResetIsaTemp);

  hydroCanvas.addEventListener('pointerdown', onHydroDown);
  hydroCanvas.addEventListener('pointermove', onHydroMove);
  thermalCanvas.addEventListener('pointerdown', onThermalDown);
  thermalCanvas.addEventListener('pointermove', onThermalMove);
  window.addEventListener('pointerup', onPointerUp);

  const dynamicHandlers: Array<() => void> = [];

  modeButtons.forEach((btn) => {
    const handler = () => {
      const m = btn.dataset.simMode as SimMode | undefined;
      if (m) switchMode(m);
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  const onFlipClick = () => {
    switchMode(state.mode === 'dimensionless' ? 'flight' : 'dimensionless');
  };
  btnFlipCard?.addEventListener('click', onFlipClick);

  speedModeButtons.forEach((btn) => {
    const handler = () => {
      const nextSpeedMode = btn.dataset.speedMode as AirspeedInputMode | undefined;
      if (!nextSpeedMode || nextSpeedMode === state.flight.speedMode) return;
      // Sync current live CAS & TAS before switching so there is zero jump!
      const cur = computeISAFlightState(state.flight);
      state.flight.casMs = Math.round(cur.casMs);
      state.flight.tasMs = Math.round(cur.airspeedMs);
      state.flight.speedMode = nextSpeedMode;
      clampFlightToIncompressible();
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    dynamicHandlers.push(() => btn.removeEventListener('click', handler));
  });

  if (twSlider) {
    const onTwSliderInput = () => {
      wallTempC = parseFloat(twSlider.value);
      syncThermalTempReadouts();
      updateProbeLabels();
      drawThermalScene(0);
    };
    twSlider.addEventListener('input', onTwSliderInput);
    dynamicHandlers.push(() => twSlider.removeEventListener('input', onTwSliderInput));
  }

  if (twInput) {
    const onTwNumberInput = () => {
      const parsed = parseFloat(twInput.value);
      if (Number.isNaN(parsed)) return;
      wallTempC = Math.max(-60, Math.min(500, parsed));
      syncThermalTempReadouts();
      updateProbeLabels();
      drawThermalScene(0);
    };
    twInput.addEventListener('input', onTwNumberInput);
    dynamicHandlers.push(() => twInput.removeEventListener('input', onTwNumberInput));
  }

  if (qwSlider) {
    const onQwSliderInput = () => {
      wallFluxWm2 = parseFloat(qwSlider.value);
      syncThermalTempReadouts();
      updateProbeLabels();
      drawThermalScene(0);
    };
    qwSlider.addEventListener('input', onQwSliderInput);
    dynamicHandlers.push(() => qwSlider.removeEventListener('input', onQwSliderInput));
  }

  if (qwInput) {
    const onQwNumberInput = () => {
      const parsed = parseFloat(qwInput.value);
      if (Number.isNaN(parsed)) return;
      wallFluxWm2 = Math.max(10, Math.min(50000, parsed));
      syncThermalTempReadouts();
      updateProbeLabels();
      drawThermalScene(0);
    };
    qwInput.addEventListener('input', onQwNumberInput);
    dynamicHandlers.push(() => qwInput.removeEventListener('input', onQwNumberInput));
  }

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
    drawHydroScene(0);
    drawThermalScene(0);
  };
  scaleToggleBtn?.addEventListener('click', onScaleToggle);

  const themeObserver = new MutationObserver(() => {
    drawHydroScene(0);
    drawThermalScene(0);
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
    drawHydroScene(dt);
    drawThermalScene(dt);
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
    oatSlider.removeEventListener('input', onOatInput);
    speedSlider.removeEventListener('input', onSpeedInput);
    chordSlider.removeEventListener('input', onChordInput);
    btnResetIsaTemp?.removeEventListener('click', onResetIsaTemp);
    btnFlipCard?.removeEventListener('click', onFlipClick);
    hydroCanvas.removeEventListener('pointerdown', onHydroDown);
    hydroCanvas.removeEventListener('pointermove', onHydroMove);
    thermalCanvas.removeEventListener('pointerdown', onThermalDown);
    thermalCanvas.removeEventListener('pointermove', onThermalMove);
    window.removeEventListener('pointerup', onPointerUp);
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
