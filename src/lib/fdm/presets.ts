/**
 * Geometry configurations, validated Reynolds ranges, benchmark presets,
 * and domain-of-validity notices for the Live 2D MAC Flow Simulator.
 */

import type { CaseKind, FlowRegime, TopBoundaryKind } from './types.ts';

export interface CasePreset {
  id: string;
  label: string;
  kind: CaseKind;
  reynolds: number;
  regime: FlowRegime;
  badge: string;
  stepHeight?: number;
  topBc?: TopBoundaryKind;
}

export interface CaseRangeConfig {
  kind: CaseKind;
  title: string;
  shortLabel: string;
  geometryNote: string;
  laminarMinRe: number;
  laminarMaxRe: number;
  turbulentMinRe: number;
  turbulentMaxRe: number;
  defaultLaminarRe: number;
  defaultTurbulentRe: number;
  benchmarkMarksLaminar: readonly number[];
  benchmarkMarksTurbulent: readonly number[];
}

export const CASE_CONFIGS: Record<'cavity' | 'bfs' | 'ffs', CaseRangeConfig> = {
  cavity: {
    kind: 'cavity',
    title: 'Lid-Driven Cavity (1 × 1)',
    shortLabel: 'Cavity',
    geometryNote: 'Square [0, 1]² · Moving top lid U_lid = 1',
    laminarMinRe: 50,
    laminarMaxRe: 3200,
    turbulentMinRe: 400,
    turbulentMaxRe: 10000,
    defaultLaminarRe: 400,
    defaultTurbulentRe: 3200,
    benchmarkMarksLaminar: [100, 400, 1000, 3200],
    benchmarkMarksTurbulent: [1000, 3200, 5000, 10000],
  },
  bfs: {
    kind: 'bfs',
    title: 'Backward-Facing Step (ER = 2.0)',
    shortLabel: 'Backward Step',
    geometryNote: 'H = 1.0, step h = 0.5 (ER = 2.0) · Poiseuille inlet',
    laminarMinRe: 50,
    laminarMaxRe: 1000,
    turbulentMinRe: 400,
    turbulentMaxRe: 10000,
    defaultLaminarRe: 400,
    defaultTurbulentRe: 5000,
    benchmarkMarksLaminar: [100, 200, 400, 800],
    benchmarkMarksTurbulent: [800, 2500, 5000, 10000],
  },
  ffs: {
    kind: 'ffs',
    title: 'Forward-Facing Step (CR = 2.0)',
    shortLabel: 'Forward Step',
    geometryNote: 'H = 1.0, step h = 0.5 at x = 6H (CR = 2.0)',
    laminarMinRe: 50,
    laminarMaxRe: 600,
    turbulentMinRe: 300,
    turbulentMaxRe: 5000,
    defaultLaminarRe: 200,
    defaultTurbulentRe: 2000,
    benchmarkMarksLaminar: [100, 200, 400],
    benchmarkMarksTurbulent: [400, 1000, 2000, 5000],
  },
};

export const FDM_PRESETS: readonly CasePreset[] = [
  {
    id: 'cav_ghia_100',
    label: 'Cavity Re 100 (Ghia)',
    kind: 'cavity',
    reynolds: 100,
    regime: 'laminar',
    badge: 'Ghia 1982',
  },
  {
    id: 'cav_ghia_400',
    label: 'Cavity Re 400 (Ghia)',
    kind: 'cavity',
    reynolds: 400,
    regime: 'laminar',
    badge: 'Ghia 1982',
  },
  {
    id: 'cav_ghia_1000',
    label: 'Cavity Re 1000 (Ghia)',
    kind: 'cavity',
    reynolds: 1000,
    regime: 'laminar',
    badge: 'Ghia 1982',
  },
  {
    id: 'bfs_erturk_400',
    label: 'BFS Re 400 (Erturk)',
    kind: 'bfs',
    reynolds: 400,
    regime: 'laminar',
    badge: 'Erturk 2008',
    stepHeight: 0.5,
    topBc: 'wall',
  },
  {
    id: 'bfs_gartling_800',
    label: 'BFS Re 800 (Gartling)',
    kind: 'bfs',
    reynolds: 800,
    regime: 'laminar',
    badge: 'Gartling 1990',
    stepHeight: 0.5,
    topBc: 'wall',
  },
  {
    id: 'bfs_slip_400',
    label: 'BFS Re 400 (Free-Slip)',
    kind: 'bfs',
    reynolds: 400,
    regime: 'laminar',
    badge: 'Symmetry 2H',
    stepHeight: 0.5,
    topBc: 'slip',
  },
  {
    id: 'bfs_turb_5000',
    label: 'BFS Turb Re 5000',
    kind: 'bfs',
    reynolds: 5000,
    regime: 'turbulent',
    badge: 'ν_t Prandtl',
    stepHeight: 0.5,
    topBc: 'wall',
  },
  {
    id: 'ffs_lam_400',
    label: 'FFS Re 400 (Dual Bubble)',
    kind: 'ffs',
    reynolds: 400,
    regime: 'laminar',
    badge: 'Dual Bubble',
    stepHeight: 0.5,
    topBc: 'wall',
  },
];

export function formatCaseGeometryNote(
  kind: 'cavity' | 'bfs' | 'ffs',
  stepHeight = 0.5,
  topBc: TopBoundaryKind = 'wall'
): string {
  if (kind === 'cavity') return CASE_CONFIGS.cavity.geometryNote;
  const ratio = 1.0 / (1.0 - stepHeight);
  const bcTag = topBc === 'slip' ? 'Free-slip · half-Poiseuille' : 'No-slip · Poiseuille';
  if (kind === 'bfs') {
    return `h/H = ${stepHeight.toFixed(2)} (ER = ${ratio.toFixed(2)}) · ${bcTag}`;
  }
  return `h/H = ${stepHeight.toFixed(2)} at x = 6H (CR = ${ratio.toFixed(2)}) · ${bcTag}`;
}

export interface ValidityStatus {
  level: 'ok' | 'warn';
  message: string;
}

export function evaluateDomainValidity(
  kind: CaseKind,
  regime: FlowRegime,
  reynolds: number,
  stepHeight = 0.5,
  topBc: TopBoundaryKind = 'wall'
): ValidityStatus {
  const ratio = 1.0 / (1.0 - stepHeight);

  if (regime === 'turbulent') {
    if (reynolds < 1200) {
      return {
        level: 'warn',
        message:
          `Low-Re algebraic ν_t mode (Re = ${Math.round(reynolds)}): real flow is predominantly laminar/transitional here; Prandtl mixing-length adds extra damping.`,
      };
    }
    return {
      level: 'warn',
      message:
        `2D Algebraic Eddy-Viscosity mode (Prandtl κ = 0.41 + Van Driest A⁺ = 26${topBc === 'slip' ? ', symmetry top plane' : ''}): captures mean profile flattening, higher Cf, and shorter turbulent separation bubbles qualitatively (not a 3D RANS/LES solve).`,
    };
  }

  // Laminar regime
  if (kind === 'cavity') {
    if (reynolds <= 2000) {
      return {
        level: 'ok',
        message:
          'Validated 2D laminar domain: steady MAC projection benchmarked directly against Ghia, Ghia & Shin (1982) at Re = 100, 400, 1000.',
      };
    }
    return {
      level: 'warn',
      message:
        `High-Re 2D laminar cavity (Re = ${Math.round(reynolds)}): 2D steady benchmark matches Ghia (1982) at Re = 3200, though physical cavities develop 3D Taylor–Görtler instabilities.`,
    };
  }

  if (kind === 'bfs') {
    if (topBc === 'slip') {
      if (reynolds <= 650) {
        return {
          level: 'ok',
          message:
            `2D laminar Free-Slip BFS (h/H = ${stepHeight.toFixed(2)}, ER = ${ratio.toFixed(2)}): top symmetry plane (v = 0, ∂u/∂y = 0) with half-Poiseuille inlet representing half of a symmetric 2H sudden expansion.`,
        };
      }
      return {
        level: 'warn',
        message:
          `High-Re Free-Slip BFS (Re = ${Math.round(reynolds)}, ER = ${ratio.toFixed(2)}): primary recirculation bubble approaches the 30H outlet at large h/H—compare against No-slip wall or Turbulent (ν_t).`,
      };
    }

    const isEr2 = Math.abs(stepHeight - 0.5) < 0.01;
    if (reynolds <= 400) {
      return {
        level: 'ok',
        message: isEr2
          ? 'Validated 2D laminar BFS domain (ER = 2.0): primary reattachment x₁/h and Poiseuille recovery match Erturk (2008) & Armaly et al. (1983).'
          : `2D laminar BFS (h/H = ${stepHeight.toFixed(2)}, ER = ${ratio.toFixed(2)}): exact MAC mass conservation and downstream plane Poiseuille recovery.`,
      };
    }
    if (reynolds <= 850) {
      return {
        level: 'ok',
        message: isEr2
          ? '2D laminar benchmark (ER = 2.0): matches Gartling (1990) & Erturk (2008) dual-bubble steady solution (note: Armaly et al. 1983 report 3D side-wall effects in experiments above Re ≈ 400).'
          : `2D laminar BFS (h/H = ${stepHeight.toFixed(2)}, ER = ${ratio.toFixed(2)}): steady dual-wall separated regime (3D side-wall effects appear experimentally above Re ≈ 400).`,
      };
    }
    return {
      level: 'warn',
      message:
        `High-Re 2D laminar BFS (Re = ${Math.round(reynolds)} > 800): separation bubbles exceed physical 3D transition limits—switch to Turbulent (ν_t) to inspect shear-layer reattachment shortening.`,
    };
  }

  // FFS
  if (reynolds <= 450) {
    return {
      level: 'ok',
      message:
        topBc === 'slip'
          ? `2D laminar Free-Slip FFS (h/H = ${stepHeight.toFixed(2)}, CR = ${ratio.toFixed(2)}): symmetry ceiling with half-Poiseuille inlet (u_max → 1.5·CR = ${(1.5 * ratio).toFixed(2)}); corner bubbles may vanish at h/H ≤ 0.30.`
          : `Validated 2D laminar FFS domain (h/H = ${stepHeight.toFixed(2)}, CR = ${ratio.toFixed(2)}): resolves upstream corner & step-top bubbles with exact mass conservation and contracted Poiseuille recovery.`,
    };
  }
  return {
    level: 'warn',
    message:
      `Elevated-Re 2D laminar FFS (Re = ${Math.round(reynolds)}, CR = ${ratio.toFixed(2)}): sharp step corner shear layer transitions to 3D unsteadiness physically—compare against Turbulent (ν_t).`,
  };
}
