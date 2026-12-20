/**
 * Live 60 FPS miniature boundary-layer fluid animation rendered directly inside
 * the Flat-Plate ProjectCard media panel (replaces the static cover image).
 */

interface CardParticle {
  x: number;
  yNorm: number;
  len: number;
  alpha: number;
}

const cleanups: Array<() => void> = [];

function getCardPalette() {
  const isDark = document.documentElement.classList.contains('dark');
  return isDark
    ? {
        bg: '#0d1321',
        grid: 'rgba(116, 140, 171, 0.11)',
        hydroStroke: '#748cab',
        hydroFillBot: 'rgba(116, 140, 171, 0.25)',
        hydroFillTop: 'rgba(116, 140, 171, 0.03)',
        thermalStroke: '#e88d55',
        thermalFillBot: 'rgba(232, 141, 85, 0.30)',
        thermalFillTop: 'rgba(232, 141, 85, 0.02)',
        plateFill: '#1d2d44',
        plateStroke: '#f0ebd8',
        particle: 'rgba(240, 235, 216, 0.65)',
        label: '#9eb3cb',
      }
    : {
        bg: '#f7f3e6',
        grid: 'rgba(29, 45, 68, 0.09)',
        hydroStroke: '#1d2d44',
        hydroFillBot: 'rgba(62, 92, 118, 0.20)',
        hydroFillTop: 'rgba(29, 45, 68, 0.02)',
        thermalStroke: '#c85a2b',
        thermalFillBot: 'rgba(200, 90, 43, 0.24)',
        thermalFillTop: 'rgba(200, 90, 43, 0.02)',
        plateFill: '#1d2d44',
        plateStroke: '#0d1321',
        particle: 'rgba(29, 45, 68, 0.55)',
        label: '#3e5c76',
      };
}

function mountCanvasPreview(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let w = 0;
  let h = 0;
  let isVisible = true;
  let hovered = false;
  let rafId: number | null = null;
  let phase = 0;

  const particles: CardParticle[] = Array.from({ length: 78 }, (_, i) => ({
    x: -0.08 + ((i * 0.6180339) % 1.12),
    yNorm: 0.04 + ((i * 0.4173) % 0.9),
    len: 7 + (i % 4) * 2.5,
    alpha: 0.32 + (i % 4) * 0.16,
  }));

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    w = rect.width;
    h = rect.height;
    canvas.width = Math.max(1, Math.floor(w * dpr));
    canvas.height = Math.max(1, Math.floor(h * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };

  resize();

  const onEnter = () => {
    hovered = true;
  };
  const onLeave = () => {
    hovered = false;
  };

  const parentCard = canvas.closest('[data-project-card]') || canvas;
  parentCard.addEventListener('pointerenter', onEnter);
  parentCard.addEventListener('pointerleave', onLeave);
  window.addEventListener('resize', resize, { passive: true });

  const visObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  visObserver.observe(canvas);

  const draw = (dt: number) => {
    if (w === 0 || h === 0) return;
    const pal = getCardPalette();

    if (!reducedMotion) {
      phase += dt * (hovered ? 0.9 : 0.45);
    }

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    const padL = 22;
    const padR = 18;
    const padT = 46;
    const padB = 34;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);
    const plateY = padT + plotH;

    // Subtle engineering grid
    ctx.strokeStyle = pal.grid;
    ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) {
      const gy = plateY - (i / 4) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + plotW, gy);
      ctx.stroke();
    }
    for (let i = 1; i <= 4; i++) {
      const gx = padL + (i / 5) * plotW;
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, plateY);
      ctx.stroke();
    }

    // Gentle breathing thermal/hydrodynamic thickness sweep
    const hydroScale = 0.42 + 0.04 * Math.sin(phase * 0.7);
    const thermRatio = 1.15 + 0.32 * Math.sin(phase * 0.55 - 0.5);
    const thermScale = hydroScale * thermRatio;

    const deltaHydroAt = (xf: number) => hydroScale * plotH * Math.sqrt(Math.max(0, xf));
    const deltaThermAt = (xf: number) => Math.min(plotH * 0.92, thermScale * plotH * Math.sqrt(Math.max(0, xf)));

    const steps = 64;

    // Thermal BL fill
    ctx.beginPath();
    ctx.moveTo(padL, plateY);
    for (let i = 0; i <= steps; i++) {
      const xf = i / steps;
      ctx.lineTo(padL + xf * plotW, plateY - deltaThermAt(xf));
    }
    ctx.lineTo(padL + plotW, plateY);
    ctx.closePath();
    const tGrad = ctx.createLinearGradient(0, plateY - deltaThermAt(1), 0, plateY);
    tGrad.addColorStop(0, pal.thermalFillTop);
    tGrad.addColorStop(1, pal.thermalFillBot);
    ctx.fillStyle = tGrad;
    ctx.fill();

    // Hydrodynamic BL fill
    ctx.beginPath();
    ctx.moveTo(padL, plateY);
    for (let i = 0; i <= steps; i++) {
      const xf = i / steps;
      ctx.lineTo(padL + xf * plotW, plateY - deltaHydroAt(xf));
    }
    ctx.lineTo(padL + plotW, plateY);
    ctx.closePath();
    const hGrad = ctx.createLinearGradient(0, plateY - deltaHydroAt(1), 0, plateY);
    hGrad.addColorStop(0, pal.hydroFillTop);
    hGrad.addColorStop(1, pal.hydroFillBot);
    ctx.fillStyle = hGrad;
    ctx.fill();

    // Animated fluid particles slowing physically inside delta(x)
    const speedBase = hovered ? 0.34 : 0.24;
    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      const pyFromPlate = p.yNorm * plotH;
      let uRatio = 1.0;

      if (p.x > 0.005 && p.x <= 1.0) {
        const dH = deltaHydroAt(p.x);
        if (dH > 1 && pyFromPlate < dH) {
          // Smooth Blasius-like velocity profile u/Ue ~ sin(pi/2 * y/delta)
          uRatio = Math.sin((Math.PI * 0.5 * pyFromPlate) / dH);
        }
      }

      if (dt > 0 && !reducedMotion) {
        p.x += Math.max(0.08, uRatio) * speedBase * dt;
        if (p.x > 1.04) {
          p.x = -0.05;
          p.yNorm = 0.04 + ((i * 0.4173 + phase * 0.03) % 0.9);
        }
      }

      if (p.x >= 0 && p.x <= 1) {
        const px = padL + p.x * plotW;
        const py = plateY - pyFromPlate;
        const streak = p.len * (0.28 + 0.72 * uRatio);
        ctx.strokeStyle = pal.particle;
        ctx.globalAlpha = p.alpha * (0.4 + 0.6 * uRatio);
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.moveTo(px - streak, py);
        ctx.lineTo(px, py);
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Thermal curve delta_T(x)
    ctx.save();
    ctx.strokeStyle = pal.thermalStroke;
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const xf = i / steps;
      const px = padL + xf * plotW;
      const py = plateY - deltaThermAt(xf);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // Hydrodynamic curve delta(x)
    ctx.save();
    ctx.strokeStyle = pal.hydroStroke;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const xf = i / steps;
      const px = padL + xf * plotW;
      const py = plateY - deltaHydroAt(xf);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    // Mini velocity profile arrows at x = 0.66 L
    const probeXf = 0.66;
    const probeX = padL + probeXf * plotW;
    const dProbe = deltaHydroAt(probeXf);
    const maxArrow = Math.min(34, plotW * 0.09);

    ctx.strokeStyle = pal.hydroStroke;
    ctx.fillStyle = pal.hydroStroke;
    ctx.lineWidth = 1.1;
    for (let k = 1; k <= 6; k++) {
      const frac = k / 6;
      const py = plateY - frac * dProbe;
      const len = Math.sin(Math.PI * 0.5 * frac) * maxArrow;
      ctx.beginPath();
      ctx.moveTo(probeX, py);
      ctx.lineTo(probeX + len, py);
      ctx.stroke();
      if (len > 5) {
        ctx.beginPath();
        ctx.moveTo(probeX + len, py);
        ctx.lineTo(probeX + len - 3.5, py - 1.8);
        ctx.lineTo(probeX + len - 3.5, py + 1.8);
        ctx.closePath();
        ctx.fill();
      }
    }

    // Inline curve labels near right edge
    ctx.font = '600 10px "Saira", sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const yH = plateY - deltaHydroAt(0.96);
    let yT = plateY - deltaThermAt(0.96);
    if (Math.abs(yT - yH) < 13) yT = yH - 14;
    ctx.fillStyle = pal.hydroStroke;
    ctx.fillText('δ(x)', padL + plotW - 4, yH - 8);
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillText('δₜ(x)', padL + plotW - 4, yT - 8);

    // Solid heated flat plate wall
    ctx.fillStyle = pal.thermalStroke;
    ctx.fillRect(padL, plateY - 1.5, plotW, 2.5);
    ctx.fillStyle = pal.plateFill;
    ctx.fillRect(padL, plateY + 1, plotW, 8);
    ctx.strokeStyle = pal.plateStroke;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, plateY + 1);
    ctx.lineTo(padL + plotW, plateY + 1);
    ctx.stroke();
  };

  let last = performance.now();
  draw(0);

  if (!reducedMotion) {
    const tick = (now: number) => {
      rafId = requestAnimationFrame(tick);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      if (!isVisible || document.hidden) return;
      draw(dt);
    };
    rafId = requestAnimationFrame(tick);
  }

  const themeObserver = new MutationObserver(() => draw(0));
  themeObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  cleanups.push(() => {
    if (rafId !== null) cancelAnimationFrame(rafId);
    parentCard.removeEventListener('pointerenter', onEnter);
    parentCard.removeEventListener('pointerleave', onLeave);
    window.removeEventListener('resize', resize);
    visObserver.disconnect();
    themeObserver.disconnect();
  });
}

function initCardFlowPreviews() {
  while (cleanups.length) {
    cleanups.pop()?.();
  }
  document.querySelectorAll<HTMLCanvasElement>('canvas[data-flow-preview="flat-plate"]').forEach((c) => {
    mountCanvasPreview(c);
  });
}

document.addEventListener('astro:page-load', () => {
  initCardFlowPreviews();
});
