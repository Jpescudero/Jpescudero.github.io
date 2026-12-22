/**
 * Verified published benchmark tables for 2D MAC flow validation:
 *  - Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411 (Lid-Driven Cavity)
 *  - Erturk (2008), Comput. Fluids 37(6), 633-655 (Backward-Facing Step ER = 2.0)
 *  - Gartling (1990), Int. J. Numer. Meth. Fluids 11, 953-967 (BFS Re = 800)
 *  - Dean (1978), J. Fluids Eng. 100, 215-223 (Turbulent Plane Channel Cf)
 *  - Driver & Seegmiller (1985) / Kim, Kline & Johnston (1980) qualitative turbulent BFS note
 */

export const GHIA_Y = new Float64Array([
  0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5, 0.6172,
  0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0,
]);

export const GHIA_U: Record<number, Float64Array> = {
  100: new Float64Array([
    0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.1015, -0.15662, -0.2109,
    -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.0,
  ]),
  400: new Float64Array([
    0.0, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726, -0.17119,
    -0.11477, 0.02135, 0.16256, 0.29093, 0.55892, 0.61756, 0.68439, 0.75837, 1.0,
  ]),
  1000: new Float64Array([
    0.0, -0.18109, -0.20196, -0.2222, -0.2973, -0.38289, -0.27805, -0.10648,
    -0.0608, 0.05702, 0.18719, 0.33304, 0.46604, 0.51117, 0.57492, 0.65928, 1.0,
  ]),
  3200: new Float64Array([
    0.0, -0.32407, -0.35344, -0.37827, -0.41933, -0.34323, -0.24427, -0.086636,
    -0.04272, 0.07156, 0.19791, 0.34682, 0.46101, 0.46547, 0.48296, 0.53236, 1.0,
  ]),
};

export const GHIA_X = new Float64Array([
  0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5, 0.8047,
  0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0,
]);

export const GHIA_V: Record<number, Float64Array> = {
  100: new Float64Array([
    0.0, 0.09233, 0.10091, 0.1089, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454,
    -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.0,
  ]),
  400: new Float64Array([
    0.0, 0.1836, 0.19713, 0.2092, 0.22965, 0.28124, 0.30203, 0.30174, 0.05186,
    -0.38598, -0.44993, -0.23827 /* known typo in Ghia Table II */, -0.22847,
    -0.19254, -0.15663, -0.12146, 0.0,
  ]),
  1000: new Float64Array([
    0.0, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075, 0.32235, 0.02526,
    -0.31966, -0.42665, -0.5155, -0.39188, -0.33714, -0.27669, -0.21388, 0.0,
  ]),
  3200: new Float64Array([
    0.0, 0.3956, 0.40917, 0.41906, 0.42768, 0.37119, 0.2903, 0.28188, 0.00999,
    -0.31184, -0.37401, -0.44307, -0.54053, -0.52357, -0.47425, -0.39017, 0.0,
  ]),
};

export const GHIA_V_TYPO_INDICES: Record<number, readonly number[]> = {
  400: [11], // x = 0.9063 printed as -0.23827 in original 1982 table
};

export const GHIA_PRIMARY_VORTEX: Record<number, { x: number; y: number; psiMin: number }> = {
  100: { x: 0.6172, y: 0.7344, psiMin: -0.103423 },
  400: { x: 0.5547, y: 0.6055, psiMin: -0.113909 },
  1000: { x: 0.5313, y: 0.5625, psiMin: -0.117929 },
  3200: { x: 0.5165, y: 0.5469, psiMin: -0.120377 },
};

export const ERTURK_2008_BFS_POINTS: ReadonlyArray<{ re: number; x1OverStep: number }> = [
  { re: 100, x1OverStep: 2.922 },
  { re: 200, x1OverStep: 4.982 },
  { re: 300, x1OverStep: 6.751 },
  { re: 400, x1OverStep: 8.237 },
  { re: 600, x1OverStep: 10.349 },
  { re: 800, x1OverStep: 11.834 },
];

export const ERTURK_2008_X1_OVER_H_STEP: Record<number, number> = {
  100: 2.922,
  200: 4.982,
  300: 6.751,
  400: 8.237,
  600: 10.349,
  800: 11.834,
};

export const GARTLING_1990_RE800 = {
  x1OverH: 6.1,
  x1OverStep: 12.2,
  x2OverH: 4.85,
  x2OverStep: 9.7,
  x3OverH: 10.48,
  x3OverStep: 20.96,
} as const;

/** Linearly interpolate Erturk (2008) laminar x1/h reference within [100, 800]. */
export function interpolateErturkX1OverStep(re: number): number | null {
  if (re < 80 || re > 850) return null;
  const pts = ERTURK_2008_BFS_POINTS;
  if (re <= pts[0].re) return pts[0].x1OverStep * (re / pts[0].re);
  if (re >= pts[pts.length - 1].re) return pts[pts.length - 1].x1OverStep;
  for (let k = 0; k < pts.length - 1; k++) {
    if (re >= pts[k].re && re <= pts[k + 1].re) {
      const t = (re - pts[k].re) / (pts[k + 1].re - pts[k].re);
      return pts[k].x1OverStep + t * (pts[k + 1].x1OverStep - pts[k].x1OverStep);
    }
  }
  return null;
}

/** Nearest Ghia (1982) benchmark Reynolds number if close enough for direct overlay. */
export function nearestGhiaRe(re: number): number | null {
  const keys = [100, 400, 1000, 3200];
  let best: number | null = null;
  let bestRel = Infinity;
  for (const k of keys) {
    const rel = Math.abs(re - k) / k;
    if (rel < bestRel) {
      bestRel = rel;
      best = k;
    }
  }
  return bestRel <= 0.06 ? best : null;
}
