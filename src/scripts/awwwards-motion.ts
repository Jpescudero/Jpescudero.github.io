import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

gsap.registerPlugin(ScrollTrigger);

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)';
const FINE_POINTER_QUERY = '(hover: hover) and (pointer: fine)';

const prefersReducedMotion = () => window.matchMedia(REDUCED_MOTION_QUERY).matches;
const hasFinePointer = () => window.matchMedia(FINE_POINTER_QUERY).matches;

let cursorInitialized = false;
let aeroRafId: number | null = null;
let aeroCleanup: (() => void) | null = null;
let pageCleanups: Array<() => void> = [];

/* =========================================================================
   1. Persistent Square Reticle Cursor (Desktop Fine Pointer Only)
   ========================================================================= */
function initSquareCursor() {
  if (cursorInitialized) return;
  if (!hasFinePointer() || prefersReducedMotion()) return;

  const frame = document.getElementById('sq-cursor-frame');
  const core = document.getElementById('sq-cursor-core');
  const labelEl = document.getElementById('sq-cursor-label');
  if (!frame || !core || !labelEl) return;

  cursorInitialized = true;
  document.documentElement.classList.add('has-custom-cursor');

  let targetX = window.innerWidth / 2;
  let targetY = window.innerHeight / 2;
  let frameX = targetX;
  let frameY = targetY;
  let coreX = targetX;
  let coreY = targetY;
  let visible = false;

  const interactiveSelector = 'a, button, [role="button"], [data-cursor], summary, input, textarea, select';

  const setHoverState = (target: EventTarget | null) => {
    if (!(target instanceof Element)) {
      frame.classList.remove('is-hover', 'is-card', 'has-label');
      core.classList.remove('is-hover');
      return;
    }

    const customEl = target.closest('[data-cursor], [data-cursor-label]');
    const interactiveEl = target.closest(interactiveSelector);

    if (customEl || interactiveEl) {
      const el = customEl || interactiveEl;
      const mode = el?.getAttribute('data-cursor') || 'hover';
      const label = el?.getAttribute('data-cursor-label') || '';

      frame.classList.toggle('is-card', mode === 'card');
      frame.classList.toggle('is-hover', mode !== 'card');
      core.classList.add('is-hover');

      if (label) {
        labelEl.textContent = label;
        frame.classList.add('has-label');
      } else {
        frame.classList.remove('has-label');
      }
    } else {
      frame.classList.remove('is-hover', 'is-card', 'has-label');
      core.classList.remove('is-hover');
    }
  };

  window.addEventListener(
    'pointermove',
    (e) => {
      if (e.pointerType !== 'mouse' && e.pointerType !== 'pen') return;
      targetX = e.clientX;
      targetY = e.clientY;
      if (!visible) {
        visible = true;
        frameX = targetX;
        frameY = targetY;
        coreX = targetX;
        coreY = targetY;
        frame.classList.add('is-visible');
        core.classList.add('is-visible');
      }
      setHoverState(e.target);
    },
    { passive: true }
  );

  document.addEventListener('pointerdown', () => {
    frame.classList.add('is-pressed');
  });

  document.addEventListener('pointerup', () => {
    frame.classList.remove('is-pressed');
  });

  document.documentElement.addEventListener('mouseleave', () => {
    visible = false;
    frame.classList.remove('is-visible', 'is-hover', 'is-card', 'has-label', 'is-pressed');
    core.classList.remove('is-visible', 'is-hover');
  });

  const tick = () => {
    frameX += (targetX - frameX) * 0.16;
    frameY += (targetY - frameY) * 0.16;
    coreX += (targetX - coreX) * 0.62;
    coreY += (targetY - coreY) * 0.62;

    const fw = frame.offsetWidth || 22;
    const fh = frame.offsetHeight || 22;
    const cw = core.offsetWidth || 5;
    const ch = core.offsetHeight || 5;

    frame.style.transform = `translate3d(${frameX - fw / 2}px, ${frameY - fh / 2}px, 0)`;
    core.style.transform = `translate3d(${coreX - cw / 2}px, ${coreY - ch / 2}px, 0)`;

    requestAnimationFrame(tick);
  };

  requestAnimationFrame(tick);
}

/* =========================================================================
   2. Scroll Progress Hairline
   ========================================================================= */
function initScrollProgress() {
  const bar = document.getElementById('scroll-progress-bar');
  if (!bar) return;

  const update = () => {
    const docHeight = document.documentElement.scrollHeight - window.innerHeight;
    const progress = docHeight > 0 ? Math.min(1, Math.max(0, window.scrollY / docHeight)) : 0;
    bar.style.transform = `scaleX(${progress})`;
  };

  update();
  window.addEventListener('scroll', update, { passive: true });
  window.addEventListener('resize', update, { passive: true });
  pageCleanups.push(() => {
    window.removeEventListener('scroll', update);
    window.removeEventListener('resize', update);
  });
}

/* =========================================================================
   3. Telemetry Text Decode / Scramble Micro-Animation
   ========================================================================= */
const SCRAMBLE_GLYPHS = '01/—+·ABCDEFGHJKLMNPQRSTUVWXYZ';

function runScramble(el: HTMLElement, durationMs = 520) {
  const original = el.dataset.scrambleText || el.textContent || '';
  if (!el.dataset.scrambleText) {
    el.dataset.scrambleText = original;
  }
  if (prefersReducedMotion() || !original.trim()) return;

  const start = performance.now();
  const chars = original.split('');

  const step = (now: number) => {
    const progress = Math.min(1, (now - start) / durationMs);
    const resolvedCount = Math.floor(progress * chars.length);

    let out = '';
    for (let i = 0; i < chars.length; i++) {
      if (chars[i] === ' ' || chars[i] === '·' || i < resolvedCount) {
        out += chars[i];
      } else {
        out += SCRAMBLE_GLYPHS[(i + Math.floor(now / 36)) % SCRAMBLE_GLYPHS.length];
      }
    }
    el.textContent = out;

    if (progress < 1) {
      requestAnimationFrame(step);
    } else {
      el.textContent = original;
    }
  };

  requestAnimationFrame(step);
}

/* =========================================================================
   4. Magnetic Pull & Card Spotlight Tracking
   ========================================================================= */
function initInteractiveSurfaceEffects() {
  if (!hasFinePointer() || prefersReducedMotion()) return;

  // Magnetic elements (focal CTAs & controls)
  document.querySelectorAll<HTMLElement>('[data-magnetic]').forEach((el) => {
    const strength = Number(el.dataset.magneticStrength || '0.22');
    const xTo = gsap.quickTo(el, 'x', { duration: 0.45, ease: 'power3.out' });
    const yTo = gsap.quickTo(el, 'y', { duration: 0.45, ease: 'power3.out' });

    const onMove = (e: PointerEvent) => {
      const rect = el.getBoundingClientRect();
      const dx = (e.clientX - rect.left - rect.width / 2) * strength;
      const dy = (e.clientY - rect.top - rect.height / 2) * strength;
      xTo(Math.max(-14, Math.min(14, dx)));
      yTo(Math.max(-10, Math.min(10, dy)));
    };

    const onLeave = () => {
      gsap.to(el, { x: 0, y: 0, duration: 0.6, ease: 'elastic.out(1, 0.45)' });
    };

    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerleave', onLeave);
    pageCleanups.push(() => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerleave', onLeave);
    });
  });

  // Radial cursor spotlight inside editorial cards
  document.querySelectorAll<HTMLElement>('.editorial-card').forEach((card) => {
    const onMove = (e: PointerEvent) => {
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--mx', `${e.clientX - rect.left}px`);
      card.style.setProperty('--my', `${e.clientY - rect.top}px`);
    };

    card.addEventListener('pointermove', onMove, { passive: true });
    pageCleanups.push(() => card.removeEventListener('pointermove', onMove));
  });

  // Hover scramble on tagged labels
  document.querySelectorAll<HTMLElement>('[data-scramble-hover]').forEach((el) => {
    const onEnter = () => runScramble(el, 380);
    el.addEventListener('pointerenter', onEnter);
    pageCleanups.push(() => el.removeEventListener('pointerenter', onEnter));
  });
}

/* =========================================================================
   5. GSAP + ScrollTrigger Page Choreography
   ========================================================================= */
function initPageChoreography() {
  ScrollTrigger.getAll().forEach((t) => t.kill());

  if (prefersReducedMotion()) return;

  // Immediate hero masked line reveals
  const heroLines = gsap.utils.toArray<HTMLElement>('[data-hero-line]');
  if (heroLines.length) {
    gsap.from(heroLines, {
      yPercent: 112,
      opacity: 0,
      duration: 0.9,
      stagger: 0.09,
      ease: 'power4.out',
      clearProps: 'transform,opacity',
    });
  }

  // Hero fade/rise items
  const heroFade = gsap.utils.toArray<HTMLElement>('[data-hero-fade]');
  if (heroFade.length) {
    gsap.from(heroFade, {
      y: 18,
      opacity: 0,
      duration: 0.75,
      stagger: 0.08,
      delay: 0.22,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
    });
  }

  // Hero telemetry scramble on entrance
  document.querySelectorAll<HTMLElement>('[data-scramble-init]').forEach((el, idx) => {
    window.setTimeout(() => runScramble(el, 560), 160 + idx * 110);
  });

  // Architectural hairline draw-ins
  gsap.utils.toArray<HTMLElement>('[data-draw-line]').forEach((line) => {
    gsap.from(line, {
      scaleX: 0,
      transformOrigin: 'left center',
      duration: 0.95,
      ease: 'expo.out',
      clearProps: 'transform',
      scrollTrigger: {
        trigger: line,
        start: 'top 92%',
        once: true,
      },
    });
  });

  // Scroll-triggered staggered section reveals
  gsap.utils.toArray<HTMLElement>('[data-reveal-group]').forEach((group) => {
    const items = group.querySelectorAll<HTMLElement>('[data-reveal-item]');
    if (!items.length) return;

    gsap.from(items, {
      y: 26,
      opacity: 0,
      duration: 0.72,
      stagger: 0.1,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
      scrollTrigger: {
        trigger: group,
        start: 'top 94%',
        once: true,
      },
    });
  });

  // Standalone scroll reveals
  gsap.utils.toArray<HTMLElement>('[data-reveal]').forEach((el) => {
    gsap.from(el, {
      y: 22,
      opacity: 0,
      duration: 0.7,
      ease: 'power3.out',
      clearProps: 'transform,opacity',
      scrollTrigger: {
        trigger: el,
        start: 'top 90%',
        once: true,
      },
    });
  });
}

/* =========================================================================
   6. Interactive Potential-Flow Aerodynamic Streamline Canvas (Hero)
   ========================================================================= */
function initAeroCanvas() {
  if (aeroCleanup) {
    aeroCleanup();
    aeroCleanup = null;
  }

  const canvas = document.getElementById('aero-canvas') as HTMLCanvasElement | null;
  if (!canvas || prefersReducedMotion()) return;

  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  let width = 0;
  let height = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);
  let isVisible = true;
  let time = 0;

  const pointer = {
    x: -999,
    y: -999,
    smoothX: -999,
    smoothY: -999,
    active: false,
  };

  const resize = () => {
    const rect = canvas.getBoundingClientRect();
    width = rect.width;
    height = rect.height;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.floor(width * dpr));
    canvas.height = Math.max(1, Math.floor(height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };

  resize();

  const onMove = (e: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    pointer.x = e.clientX - rect.left;
    pointer.y = e.clientY - rect.top;
    pointer.active = pointer.x >= 0 && pointer.x <= width && pointer.y >= 0 && pointer.y <= height;
    if (pointer.smoothX < -500) {
      pointer.smoothX = pointer.x;
      pointer.smoothY = pointer.y;
    }
  };

  const onLeave = () => {
    pointer.active = false;
  };

  window.addEventListener('resize', resize, { passive: true });
  window.addEventListener('pointermove', onMove, { passive: true });
  document.documentElement.addEventListener('mouseleave', onLeave);

  const observer = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  observer.observe(canvas);

  const draw = () => {
    aeroRafId = requestAnimationFrame(draw);
    if (!isVisible || document.hidden || width === 0 || height === 0) return;

    time += 0.012;

    if (pointer.active) {
      pointer.smoothX += (pointer.x - pointer.smoothX) * 0.08;
      pointer.smoothY += (pointer.y - pointer.smoothY) * 0.08;
    } else {
      // Gentle autonomous aerodynamic probe oscillation when cursor is idle
      const autoX = width * 0.72 + Math.cos(time * 0.45) * 48;
      const autoY = height * 0.48 + Math.sin(time * 0.65) * 28;
      pointer.smoothX += (autoX - pointer.smoothX) * 0.03;
      pointer.smoothY += (autoY - pointer.smoothY) * 0.03;
    }

    const isDark = document.documentElement.classList.contains('dark');
    const lineColor = isDark ? 'rgba(116, 140, 171, 0.22)' : 'rgba(29, 45, 68, 0.14)';
    const accentColor = isDark ? 'rgba(240, 235, 216, 0.42)' : 'rgba(62, 92, 118, 0.38)';

    ctx.clearRect(0, 0, width, height);

    const rows = width < 640 ? 9 : 14;
    const cols = width < 640 ? 28 : 54;
    const radius = 58; // virtual airfoil/cylinder potential-flow deflection radius

    for (let r = 0; r < rows; r++) {
      const baseY = ((r + 0.5) / rows) * height;
      ctx.beginPath();
      ctx.lineWidth = r % 3 === 0 ? 1.15 : 0.75;
      ctx.strokeStyle = r % 4 === 1 ? accentColor : lineColor;

      for (let c = 0; c <= cols; c++) {
        const x = (c / cols) * width;
        const dx = x - pointer.smoothX;
        const dy = baseY - pointer.smoothY;
        const distSq = dx * dx + dy * dy + 1600;

        // Potential-flow streamline deflection around moving stagnation point + gentle traveling wave
        const deflection = (dy * (radius * radius)) / distSq;
        const wave = Math.sin(x * 0.008 - time * 1.3 + r * 0.55) * 3.2;
        const y = baseY + deflection * 0.85 + wave;

        if (c === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      // Traveling flow tracer square along selected streamlines
      if (r % 2 === 0) {
        const tracerPhase = ((time * 0.14 + r * 0.23) % 1) * width;
        const dx = tracerPhase - pointer.smoothX;
        const dy = baseY - pointer.smoothY;
        const distSq = dx * dx + dy * dy + 1600;
        const deflection = (dy * (radius * radius)) / distSq;
        const wave = Math.sin(tracerPhase * 0.008 - time * 1.3 + r * 0.55) * 3.2;
        const ty = baseY + deflection * 0.85 + wave;

        ctx.fillStyle = accentColor;
        ctx.fillRect(tracerPhase - 1.5, ty - 1.5, 3, 3);
      }
    }
  };

  aeroRafId = requestAnimationFrame(draw);

  aeroCleanup = () => {
    if (aeroRafId !== null) cancelAnimationFrame(aeroRafId);
    aeroRafId = null;
    observer.disconnect();
    window.removeEventListener('resize', resize);
    window.removeEventListener('pointermove', onMove);
    document.documentElement.removeEventListener('mouseleave', onLeave);
  };
}

/* =========================================================================
   7. Page Lifecycle & Astro ClientRouter Transition Curtain
   ========================================================================= */
function cleanupPage() {
  pageCleanups.forEach((fn) => fn());
  pageCleanups = [];
  if (aeroCleanup) {
    aeroCleanup();
    aeroCleanup = null;
  }
}

function mountAll() {
  cleanupPage();
  initSquareCursor();
  initScrollProgress();
  initInteractiveSurfaceEffects();
  initPageChoreography();
  initAeroCanvas();
}

// Keep theme + custom-cursor class intact across Astro ClientRouter swaps
document.addEventListener('astro:before-swap', (event: any) => {
  const newDoc = event.newDocument as Document | undefined;
  if (!newDoc) return;
  const isDark = document.documentElement.classList.contains('dark');
  newDoc.documentElement.classList.toggle('dark', isDark);
  if (cursorInitialized) {
    newDoc.documentElement.classList.add('has-custom-cursor');
  }
});

// Subtle architectural curtain sweep on navigation
document.addEventListener('astro:before-preparation', () => {
  if (prefersReducedMotion()) return;
  const curtain = document.getElementById('page-transition-curtain');
  if (!curtain) return;
  gsap.killTweensOf(curtain);
  gsap.set(curtain, { transformOrigin: 'bottom center' });
  gsap.to(curtain, { scaleY: 1, duration: 0.26, ease: 'power3.inOut' });
});

document.addEventListener('astro:after-swap', () => {
  const curtain = document.getElementById('page-transition-curtain');
  if (!curtain) return;
  if (prefersReducedMotion()) {
    gsap.set(curtain, { scaleY: 0 });
    return;
  }
  gsap.set(curtain, { transformOrigin: 'top center' });
  gsap.to(curtain, { scaleY: 0, duration: 0.42, delay: 0.04, ease: 'expo.out' });
});

document.addEventListener('astro:page-load', () => {
  mountAll();
});
