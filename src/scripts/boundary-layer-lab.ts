import {
  solveBoundaryLayer,
  type BoundaryLayerSolution,
  type SolverInput,
  type ThermalBC,
} from '@/lib/simulations/boundaryLayerSolver';

interface LabState extends SolverInput {
  probeXFrac: number;
  autoScaleY: boolean;
}

interface FlowParticle {
  x: number; // 0..1 normalized plate domain (-0.12 to 1.04)
  yNorm: number; // 0..1 normalized height in canvas plot area
  len: number;
  alpha: number;
}

const PRESETS: Record<string, Partial<LabState>> = {
  air: { prandtl: 0.71, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  metal: { prandtl: 0.03, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  water: { prandtl: 7.0, reynoldsL: 6.38e5, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
  suction: { prandtl: 0.71, reynoldsL: 6.38e5, beta: 0, vwStar: -0.4, thermalBC: 'isothermal' },
  separation: { prandtl: 0.71, reynoldsL: 6.38e5, beta: -0.185, vwStar: 0, thermalBC: 'isothermal' },
  turbulent: { prandtl: 0.71, reynoldsL: 8.5e6, beta: 0, vwStar: 0, thermalBC: 'isothermal' },
};

let labCleanup: (() => void) | null = null;

function formatSci(val: number): string {
  if (val >= 1e6) return `${(val / 1e6).toFixed(2)}×10⁶`;
  if (val >= 1e5) return `${(val / 1e5).toFixed(2)}×10⁵`;
  if (val >= 1e4) return `${(val / 1e4).toFixed(2)}×10⁴`;
  return val.toFixed(0);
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
        surface: '#141f33',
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
        surface: '#f0ebd8',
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

  // Controls
  const prSlider = document.getElementById('slider-pr') as HTMLInputElement;
  const reSlider = document.getElementById('slider-re') as HTMLInputElement;
  const betaSlider = document.getElementById('slider-beta') as HTMLInputElement;
  const vwSlider = document.getElementById('slider-vw') as HTMLInputElement;
  const bcButtons = root.querySelectorAll<HTMLButtonElement>('[data-thermal-bc]');
  const presetButtons = root.querySelectorAll<HTMLButtonElement>('[data-preset]');
  const scaleToggleBtn = document.getElementById('toggle-scale-y') as HTMLButtonElement | null;

  // Value readouts
  const valPr = document.getElementById('val-pr')!;
  const valRe = document.getElementById('val-re')!;
  const valBeta = document.getElementById('val-beta')!;
  const valVw = document.getElementById('val-vw')!;

  // Telemetry readouts
  const outDelta99 = document.getElementById('out-delta99')!;
  const outDeltaT99 = document.getElementById('out-deltat99')!;
  const outRatio = document.getElementById('out-ratio')!;
  const outFpp0 = document.getElementById('out-fpp0')!;
  const outH = document.getElementById('out-h')!;
  const outCd = document.getElementById('out-cd')!;
  const outRegime = document.getElementById('out-regime')!;
  const outProbeInfo = document.getElementById('out-probe-info')!;

  const state: LabState = {
    prandtl: 0.71,
    reynoldsL: 6.38e5,
    beta: 0.0,
    vwStar: 0.0,
    thermalBC: 'isothermal',
    plateLengthM: 1.0,
    probeXFrac: 0.65,
    autoScaleY: false,
  };

  // Logarithmic slider mappings
  const prFromSlider = (t: number) => Math.pow(10, -2 + 4 * t); // 0.01 .. 100
  const sliderFromPr = (pr: number) => (Math.log10(Math.max(0.01, Math.min(100, pr))) + 2) / 4;

  const reFromSlider = (t: number) => Math.pow(10, 4 + 3.30103 * t); // 1e4 .. 2e7
  const sliderFromRe = (re: number) => (Math.log10(Math.max(1e4, Math.min(2e7, re))) - 4) / 3.30103;

  let solution: BoundaryLayerSolution = solveBoundaryLayer(state);
  let activePreset = 'air';
  let isDraggingProbe = false;
  let rafId: number | null = null;
  let isVisible = true;
  let reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Flow tracer particles
  const particles: FlowParticle[] = Array.from({ length: 95 }, (_, i) => ({
    x: -0.1 + ((i * 0.6180339) % 1.15),
    yNorm: 0.03 + ((i * 0.3719) % 0.92),
    len: 7 + (i % 5) * 2.2,
    alpha: 0.35 + (i % 4) * 0.14,
  }));

  function syncControlsFromState() {
    prSlider.value = sliderFromPr(state.prandtl).toFixed(4);
    reSlider.value = sliderFromRe(state.reynoldsL).toFixed(4);
    betaSlider.value = state.beta.toFixed(3);
    vwSlider.value = state.vwStar.toFixed(3);

    valPr.textContent = formatPr(state.prandtl);
    valRe.textContent = formatSci(state.reynoldsL);
    valBeta.textContent = (state.beta >= 0 ? '+' : '') + state.beta.toFixed(3);
    valVw.textContent = (state.vwStar >= 0 ? '+' : '') + state.vwStar.toFixed(2);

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

    presetButtons.forEach((btn) => {
      const active = btn.dataset.preset === activePreset;
      btn.classList.toggle('border-[var(--accent-strong)]', active);
      btn.classList.toggle('bg-[var(--accent-strong)]', active);
      btn.classList.toggle('text-[var(--accent-contrast)]', active);
      btn.classList.toggle('border-[var(--border)]', !active);
      btn.classList.toggle('bg-[var(--bg)]', !active);
      btn.classList.toggle('text-[var(--fg-muted)]', !active);
    });

    if (scaleToggleBtn) {
      scaleToggleBtn.textContent = state.autoScaleY ? 'Scale: Auto-Fit' : 'Scale: Fixed (28 mm)';
    }
  }

  function recomputeAndUpdateUI() {
    solution = solveBoundaryLayer(state);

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

    const d99AtProbe = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac) * 1000;
    const dT99AtProbe = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac) * 1000;
    outProbeInfo.textContent = `x/L = ${state.probeXFrac.toFixed(2)} · δ₉₉ = ${d99AtProbe.toFixed(2)} mm · δₜ = ${dT99AtProbe.toFixed(2)} mm`;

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
    // Fixed reference scale (28 mm) so slider changes visibly grow/shrink delta & delta_T;
    // gently expands only if thickness exceeds 25 mm (e.g. liquid metal Pr = 0.01)
    return Math.max(0.028, solution.maxThicknessM * 1.15);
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

    // Layout margins inside plate canvas
    const padL = plateW < 520 ? 52 : 76;
    const padR = 24;
    const padT = 28;
    const padB = 46;
    const plotW = Math.max(10, plateW - padL - padR);
    const plotH = Math.max(10, plateH - padT - padB);
    const plateY = padT + plotH;

    const yMaxM = getYScaleMaxM();
    const xToPx = (xf: number) => padL + xf * plotW;
    const yMToPx = (yM: number) => plateY - (yM / yMaxM) * plotH;

    // 1. Subtle technical background grid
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
      ctx.fillText(i === 0 ? 'x = 0' : `${(xf * 100).toFixed(0)}% L`, gx, plateY + 18);
    }

    // 2. Freestream entry arrows on the left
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
    ctx.font = '10px "Saira", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('U∞, T∞', 10, padT - 18);

    // 3. Thermal Boundary Layer filled region (delta_T,99)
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

    // 4. Hydrodynamic Boundary Layer filled region (delta_99)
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

    // 5. Animated Velocity-Accurate Flow Tracer Particles
    const speedBase = 0.24; // plate lengths per second in freestream
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const yM = p.yNorm * yMaxM;
      let uRatio = 1.0;

      if (p.x > 0.002 && p.x <= 1.0) {
        const d99 = sampleAlongPlate(solution.xFrac, solution.delta99M, p.x);
        if (d99 > 1e-6 && yM < d99 * 1.15) {
          if (solution.hasTransition && p.x > solution.xTrFrac) {
            // Turbulent 1/7 power-law profile inside turbulent zone
            uRatio = Math.pow(Math.min(1, yM / d99), 1 / 7);
          } else {
            const etaLocal = (yM / d99) * solution.eta99;
            uRatio = sampleProfile(solution.eta, solution.fp, etaLocal);
          }
        }
      }

      if (dt > 0 && !reducedMotion) {
        p.x += Math.max(0.06, uRatio) * speedBase * dt;
        // Subtle vertical wall-normal drift when suction/blowing is active
        if (p.x > 0 && p.x < 1 && Math.abs(state.vwStar) > 0.02) {
          const yDelta = state.vwStar * 0.09 * dt * Math.exp(-p.yNorm * 2.5);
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

    // 6. Displacement Thickness delta*(x) subtle dotted line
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

    // 7. Thermal Boundary Layer Curve delta_T,99(x) (crisp dashed warm amber)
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

    // 8. Hydrodynamic Boundary Layer Curve delta_99(x) (crisp solid steel/horizon)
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

    // 9. Laminar -> Turbulent Transition Marker (if Re_L > Re_x,tr)
    if (solution.hasTransition && solution.xTrFrac > 0.03 && solution.xTrFrac < 0.98) {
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
      ctx.fillText(
        `TRANSITION x_tr = ${(solution.xTrFrac * 100).toFixed(0)}% L`,
        trX + (solution.xTrFrac > 0.78 ? -6 : 6),
        padT + 4
      );
    }

    // 10. Interactive Probe Station Cross-Section + Live Velocity Profile Arrows u(y)
    const probeX = xToPx(state.probeXFrac);
    const probeD99M = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac);
    const probeDT99M = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac);
    const probeD99Y = Math.max(padT, yMToPx(probeD99M));
    const probeDT99Y = Math.max(padT, yMToPx(probeDT99M));

    // Probe vertical guideline
    ctx.save();
    ctx.strokeStyle = pal.probe;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 3]);
    ctx.beginPath();
    ctx.moveTo(probeX, padT);
    ctx.lineTo(probeX, plateY);
    ctx.stroke();
    ctx.restore();

    // Draw local velocity vectors u(y) extending right from probe line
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

    // Highlight squares at probe intersections on delta_99 and delta_T,99
    ctx.fillStyle = pal.hydroStroke;
    ctx.fillRect(probeX - 3.5, probeD99Y - 3.5, 7, 7);
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillRect(probeX - 3.5, probeDT99Y - 3.5, 7, 7);

    // Inline curve labels near trailing edge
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

    // 11. Solid Flat Plate Surface + Thermal Wall Glow + Permeable Suction/Blowing Arrows
    const plateThick = 11;
    // Wall thermal surface bar (uniform for isothermal, growing hotter downstream for constant flux!)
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

    // Plate body with diagonal hatching
    ctx.fillStyle = pal.plateFill;
    ctx.fillRect(padL, plateY + 1, plotW, plateThick);
    ctx.strokeStyle = pal.plateStroke;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, plateY + 1);
    ctx.lineTo(padL + plotW, plateY + 1);
    ctx.stroke();

    // Suction / Blowing permeable wall arrows
    if (Math.abs(state.vwStar) > 0.025) {
      const isBlowing = state.vwStar > 0;
      const nArrows = 11;
      const arrowLen = 7 + Math.min(11, Math.abs(state.vwStar) * 18);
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

    const etaPlotMax = Math.min(12, Math.max(6.0, Math.max(solution.eta99, Math.min(solution.etaT99, 11.5)) * 1.18));
    const valToX = (v: number) => padL + Math.max(0, Math.min(1, v)) * w;
    const etaToY = (e: number) => padT + h - Math.min(1, e / etaPlotMax) * h;

    // Grid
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

    const etaTicks = 4;
    for (let i = 0; i <= etaTicks; i++) {
      const ev = (i / etaTicks) * etaPlotMax;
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

    // Axes
    ctx.strokeStyle = pal.axis;
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + h);
    ctx.lineTo(padL + w, padT + h);
    ctx.stroke();

    // Axis title
    ctx.fillStyle = pal.textMuted;
    ctx.font = '10px "Saira", sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('η', 10, padT - 2);
    ctx.textAlign = 'right';
    ctx.fillText('u/U∞  |  θ', padL + w, padT - 18);

    // Horizontal threshold markers for eta99 and etaT99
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

    // Thermal profile theta(eta)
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

    // Velocity profile f'(eta) = u / Ue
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
    activePreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onReInput = () => {
    state.reynoldsL = reFromSlider(parseFloat(reSlider.value));
    activePreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onBetaInput = () => {
    state.beta = parseFloat(betaSlider.value);
    activePreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const onVwInput = () => {
    state.vwStar = parseFloat(vwSlider.value);
    activePreset = '';
    syncControlsFromState();
    recomputeAndUpdateUI();
  };

  const updateProbeFromPointer = (e: PointerEvent) => {
    const rect = plateCanvas.getBoundingClientRect();
    const padL = plateW < 520 ? 52 : 76;
    const padR = 24;
    const plotW = Math.max(10, rect.width - padL - padR);
    const xf = (e.clientX - rect.left - padL) / plotW;
    state.probeXFrac = Math.max(0.06, Math.min(0.96, xf));
    const d99AtProbe = sampleAlongPlate(solution.xFrac, solution.delta99M, state.probeXFrac) * 1000;
    const dT99AtProbe = sampleAlongPlate(solution.xFrac, solution.deltaT99M, state.probeXFrac) * 1000;
    outProbeInfo.textContent = `x/L = ${state.probeXFrac.toFixed(2)} · δ₉₉ = ${d99AtProbe.toFixed(2)} mm · δₜ = ${dT99AtProbe.toFixed(2)} mm`;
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

  plateCanvas.addEventListener('pointerdown', onPlateDown);
  plateCanvas.addEventListener('pointermove', onPlateMove);
  window.addEventListener('pointerup', onPlateUp);

  const bcHandlers: Array<() => void> = [];
  bcButtons.forEach((btn) => {
    const handler = () => {
      state.thermalBC = (btn.dataset.thermalBc as ThermalBC) || 'isothermal';
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    bcHandlers.push(() => btn.removeEventListener('click', handler));
  });

  const presetHandlers: Array<() => void> = [];
  presetButtons.forEach((btn) => {
    const handler = () => {
      const key = btn.dataset.preset || 'air';
      const preset = PRESETS[key];
      if (!preset) return;
      Object.assign(state, preset);
      activePreset = key;
      syncControlsFromState();
      recomputeAndUpdateUI();
    };
    btn.addEventListener('click', handler);
    presetHandlers.push(() => btn.removeEventListener('click', handler));
  });

  const onScaleToggle = () => {
    state.autoScaleY = !state.autoScaleY;
    syncControlsFromState();
    drawFlatPlateScene(0);
  };
  scaleToggleBtn?.addEventListener('click', onScaleToggle);

  // Re-render similarity profiles cleanly when Light/Dark theme toggles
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
    plateCanvas.removeEventListener('pointerdown', onPlateDown);
    plateCanvas.removeEventListener('pointermove', onPlateMove);
    window.removeEventListener('pointerup', onPlateUp);
    scaleToggleBtn?.removeEventListener('click', onScaleToggle);
    bcHandlers.forEach((fn) => fn());
    presetHandlers.forEach((fn) => fn());
    themeObserver.disconnect();
    visObserver.disconnect();
    window.removeEventListener('resize', resizeCanvases);
  };
}

document.addEventListener('astro:page-load', () => {
  mountBoundaryLayerLab();
});
