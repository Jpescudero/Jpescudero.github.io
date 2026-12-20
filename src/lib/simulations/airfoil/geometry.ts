/**
 * Airfoil geometry generation, Selig/Lednicer `.dat` parsing & validation,
 * chord normalization, trailing-edge analysis, and spline/cosine repaneling.
 *
 * Mirrors `mfoil.py` (`naca_points`, `set_coords`, `spline2d`, `spline_curvature`,
 * `space_geom`, `TE_info`) and `airfoil_io.py` (`parse_airfoil_dat_text`).
 */

import {
  buildNotAKnotCubicSpline,
  evalCubicSpline,
  evalCubicSplineArray,
  evalCubicSplineDerivArray,
  linspace,
  norm2,
  type CubicSpline1D,
} from './math.ts';
import type { AirfoilSpec, RepanelMode } from './types.ts';

export interface Point2DSet {
  /** Number of points N */
  n: number;
  /** x coordinates (length N) */
  x: Float64Array;
  /** y coordinates (length N) */
  y: Float64Array;
}

export interface Spline2D {
  X: CubicSpline1D;
  Y: CubicSpline1D;
}

export interface PanelGeometry {
  N: number;
  x: Float64Array;
  y: Float64Array;
  s: Float64Array;
  tx: Float64Array;
  ty: Float64Array;
}

export interface TEInfo {
  tx: number;
  ty: number;
  hTE: number;
  dtdx: number;
  tcp: number;
  tdp: number;
}

export interface ParsedAirfoilGeometry {
  name: string;
  format: 'naca' | 'selig' | 'lednicer' | 'coordinates';
  points: Point2DSet;
  chord: number;
  warnings: string[];
}

// 5-point Gauss-Legendre quadrature on [0, 1] (matches mfoil.py quadseg())
const QUAD_X = [
  0.046910077030668,
  0.230765344947158,
  0.5,
  0.769234655052842,
  0.953089922969332,
];
const QUAD_W = [
  0.118463442528095,
  0.239314335249683,
  0.284444444444444,
  0.239314335249683,
  0.118463442528095,
];

/**
 * Geometric point spacing on [0, L] with initial step `dx0` (exact port of `space_geom`).
 */
export function spaceGeom(dx0: number, L: number, Np: number): Float64Array {
  if (Np <= 1) throw new Error('Need at least two points for geometric spacing.');
  const N = Np - 1;
  const d = L / dx0;
  const a = (N * (N - 1) * (N - 2)) / 6;
  const b = (N * (N - 1)) / 2;
  const c = N - d;
  const disc = Math.max(b * b - 4 * a * c, 0);
  let r = 1 + (-b + Math.sqrt(disc)) / (2 * a);

  for (let k = 0; k < 12; k++) {
    const rN = Math.pow(r, N);
    const R = rN - 1 - d * (r - 1);
    const Rr = N * Math.pow(r, N - 1) - d;
    if (!Number.isFinite(Rr) || Math.abs(Rr) < 1e-18) break;
    const dr = -R / Rr;
    if (Math.abs(dr) < 1e-6) break;
    r -= R / Rr;
  }

  const x = new Float64Array(Np);
  let acc = 0;
  let step = dx0;
  for (let i = 0; i < N; i++) {
    acc += step;
    x[i + 1] = acc;
    step *= r;
  }
  return x;
}

/**
 * Compute trailing-edge bisector, gap, slope, and panel projections (`TE_info`).
 */
export function computeTEInfo(x: Float64Array, y: Float64Array, N: number): TEInfo {
  let t1x = x[0] - x[1];
  let t1y = y[0] - y[1];
  const n1 = Math.hypot(t1x, t1y) || 1;
  t1x /= n1;
  t1y /= n1;

  let t2x = x[N - 1] - x[N - 2];
  let t2y = y[N - 1] - y[N - 2];
  const n2 = Math.hypot(t2x, t2y) || 1;
  t2x /= n2;
  t2y /= n2;

  let tx = 0.5 * (t1x + t2x);
  let ty = 0.5 * (t1y + t2y);
  const nt = Math.hypot(tx, ty) || 1;
  tx /= nt;
  ty /= nt;

  const sx = x[N - 1] - x[0];
  const sy = y[N - 1] - y[0];
  const hTE = -sx * ty + sy * tx;
  const dtdx = t1x * t2y - t2x * t1y;
  const sp = Math.hypot(sx, sy);
  const px = sp > 1e-15 ? sx / sp : -ty;
  const py = sp > 1e-15 ? sy / sp : tx;
  const tcp = Math.abs(tx * py - ty * px);
  const tdp = tx * px + ty * py;

  return { tx, ty, hTE, dtdx, tcp, tdp };
}

/**
 * Enforce clockwise ordering around the airfoil (lower TE -> LE -> upper TE,
 * matching `mfoil.py` `set_coords`: signed shoelace sum A >= 0).
 */
export function ensureCWOrdering(pts: Point2DSet): Point2DSet {
  const { n, x, y } = pts;
  let A = 0;
  for (let i = 0; i < n; i++) {
    const prev = i === 0 ? n - 1 : i - 1;
    A += (x[i] - x[prev]) * (y[i] + y[prev]);
  }
  if (A < 0) {
    const rx = new Float64Array(n);
    const ry = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      rx[i] = x[n - 1 - i];
      ry[i] = y[n - 1 - i];
    }
    return { n, x: rx, y: ry };
  }
  return pts;
}

/**
 * Remove consecutive duplicate coordinates (within `tol`) while keeping endpoints.
 */
function deduplicatePoints(xs: number[], ys: number[], tol = 1e-9): Point2DSet {
  const ox: number[] = [];
  const oy: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i];
    const y = ys[i];
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error(`Invalid non-finite coordinate at index ${i}.`);
    }
    if (ox.length === 0 || Math.hypot(x - ox[ox.length - 1], y - oy[oy.length - 1]) > tol) {
      ox.push(x);
      oy.push(y);
    }
  }
  return { n: ox.length, x: Float64Array.from(ox), y: Float64Array.from(oy) };
}

/**
 * Quick geometric sanity validation for uploaded `.dat` airfoils.
 */
function validateAirfoilCoords(pts: Point2DSet, normalizeChord: boolean): {
  points: Point2DSet;
  chord: number;
  warnings: string[];
} {
  const warnings: string[] = [];
  if (pts.n < 10) {
    throw new Error(`Too few airfoil coordinates (${pts.n}); minimum 10 points required.`);
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < pts.n; i++) {
    if (pts.x[i] < minX) minX = pts.x[i];
    if (pts.x[i] > maxX) maxX = pts.x[i];
    if (pts.y[i] < minY) minY = pts.y[i];
    if (pts.y[i] > maxY) maxY = pts.y[i];
  }

  const rawChord = maxX - minX;
  const rawHeight = maxY - minY;
  if (!Number.isFinite(rawChord) || rawChord < 1e-6) {
    throw new Error('Degenerate airfoil geometry: zero chord length.');
  }
  if (rawHeight / rawChord < 0.005) {
    throw new Error(
      `Degenerate airfoil geometry: thickness/chord (${((rawHeight / rawChord) * 100).toFixed(2)}%) is too thin for panel method stability.`
    );
  }

  let x = pts.x;
  let y = pts.y;
  let chord = rawChord;
  if (normalizeChord && (Math.abs(minX) > 1e-4 || Math.abs(rawChord - 1.0) > 1e-4)) {
    x = new Float64Array(pts.n);
    y = new Float64Array(pts.n);
    for (let i = 0; i < pts.n; i++) {
      x[i] = (pts.x[i] - minX) / rawChord;
      y[i] = pts.y[i] / rawChord;
    }
    chord = 1.0;
    warnings.push(
      `Normalized chord from [ ${minX.toFixed(3)}, ${maxX.toFixed(3)} ] (c = ${rawChord.toFixed(3)}) to [0, 1].`
    );
  }

  // Signed enclosed area check (catches collapsed / inverted-figure-8 loops)
  let signedArea2 = 0;
  for (let i = 0; i < pts.n; i++) {
    const j = (i + 1) % pts.n;
    signedArea2 += x[i] * y[j] - x[j] * y[i];
  }
  const areaNorm = 0.5 * Math.abs(signedArea2) / (chord * chord);
  if (areaNorm < 0.002) {
    throw new Error(
      `Degenerate airfoil contour: enclosed area (${areaNorm.toExponential(2)} c²) is nearly zero.`
    );
  }

  // Check leading/trailing edge self-intersection (coarse segment test, skipping neighbors)
  let intersections = 0;
  const orient = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number) =>
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
  const maxCheck = Math.min(pts.n - 1, 260);
  if (pts.n <= 260) {
    for (let i = 0; i < maxCheck - 1; i++) {
      const ax = x[i], ay = y[i], bx = x[i + 1], by = y[i + 1];
      for (let j = i + 2; j < maxCheck - 1; j++) {
        if (i === 0 && j === maxCheck - 2) continue;
        const cx = x[j], cy = y[j], dx = x[j + 1], dy = y[j + 1];
        const o1 = orient(ax, ay, bx, by, cx, cy);
        const o2 = orient(ax, ay, bx, by, dx, dy);
        const o3 = orient(cx, cy, dx, dy, ax, ay);
        const o4 = orient(cx, cy, dx, dy, bx, by);
        if (o1 * o2 < 0 && o3 * o4 < 0) {
          intersections++;
        }
      }
    }
  }
  if (intersections > 0) {
    throw new Error(
      `Self-intersecting airfoil contour detected (${intersections} crossing segment pair${intersections > 1 ? 's' : ''}).`
    );
  }

  const ordered = ensureCWOrdering({ n: pts.n, x, y });
  if (pts.n < 35) {
    warnings.push(`Sparse input (${pts.n} points); spline repaneling will upsample the contour.`);
  }

  return { points: ordered, chord, warnings };
}

/**
 * Parse numeric coordinate pair from a line of `.dat` text.
 */
function parsePair(line: string): [number, number] | null {
  const parts = line.trim().split(/[\s,;]+/);
  if (parts.length < 2) return null;
  const x = Number(parts[0]);
  const y = Number(parts[1]);
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return [x, y];
}

/**
 * Parse airfoil coordinates from Selig or Lednicer `.dat` text.
 * Matches `airfoil_io.py:parse_airfoil_dat_text` and adds degeneracy checks.
 */
export function parseAirfoilDatText(
  text: string,
  defaultName = 'Custom Airfoil',
  normalizeChord = true
): ParsedAirfoilGeometry {
  if (!text || !text.trim()) {
    throw new Error('Empty .dat input.');
  }

  const rawLines = text.split(/\r?\n/).map((l) => l.trim());
  let idx = 0;
  while (idx < rawLines.length && rawLines[idx].length === 0) idx++;

  let name = defaultName;
  if (idx < rawLines.length && parsePair(rawLines[idx]) === null) {
    name = rawLines[idx];
    idx++;
  }

  const blocks: Array<Array<[number, number]>> = [];
  let current: Array<[number, number]> = [];
  for (let i = idx; i < rawLines.length; i++) {
    const line = rawLines[i];
    if (line.length === 0) {
      if (current.length > 0) {
        blocks.push(current);
        current = [];
      }
      continue;
    }
    if (line.startsWith('#') || line.startsWith('//')) continue;
    const pair = parsePair(line);
    if (pair === null) continue;
    current.push(pair);
  }
  if (current.length > 0) blocks.push(current);

  if (blocks.length === 0) {
    throw new Error('No numeric airfoil coordinates found in .dat input.');
  }

  const isCountLine = (pt: [number, number]) =>
    pt[0] >= 5 &&
    pt[1] >= 5 &&
    Math.abs(pt[0] - Math.round(pt[0])) < 1e-6 &&
    Math.abs(pt[1] - Math.round(pt[1])) < 1e-6;

  let detectedLednicerCount = false;
  if (blocks.length >= 2) {
    const first = blocks[0];
    if (first.length === 1 && isCountLine(first[0])) {
      blocks.shift();
      detectedLednicerCount = true;
    } else if (first.length > 1 && isCountLine(first[0])) {
      first.shift();
      detectedLednicerCount = true;
    }
  }

  if (blocks.length === 2) {
    const upper = blocks[0];
    const lower = blocks[1];
    const looksLednicer =
      upper.length >= 5 &&
      lower.length >= 5 &&
      upper[0][0] < 0.25 &&
      upper[upper.length - 1][0] > 0.75 &&
      lower[0][0] < 0.25 &&
      lower[lower.length - 1][0] > 0.75;

    if (looksLednicer || detectedLednicerCount) {
      const upperRev = [...upper].reverse();
      const leDist = Math.hypot(
        upperRev[upperRev.length - 1][0] - lower[0][0],
        upperRev[upperRev.length - 1][1] - lower[0][1]
      );
      const combined = leDist < 1e-9 ? [...upperRev, ...lower.slice(1)] : [...upperRev, ...lower];
      const dedup = deduplicatePoints(
        combined.map((p) => p[0]),
        combined.map((p) => p[1])
      );
      const validated = validateAirfoilCoords(dedup, normalizeChord);
      return {
        name,
        format: 'lednicer',
        points: validated.points,
        chord: validated.chord,
        warnings: validated.warnings,
      };
    }
  }

  // Default Selig continuous loop: upper TE -> LE -> lower TE
  const flat: Array<[number, number]> = [];
  for (const blk of blocks) {
    for (const pt of blk) flat.push(pt);
  }
  const dedup = deduplicatePoints(
    flat.map((p) => p[0]),
    flat.map((p) => p[1])
  );
  const validated = validateAirfoilCoords(dedup, normalizeChord);
  return {
    name,
    format: 'selig',
    points: validated.points,
    chord: validated.chord,
    warnings: validated.warnings,
  };
}

/**
 * Generate analytical NACA 4-digit or 5-digit coordinates (`naca_points` in `mfoil.py`).
 * Coordinates are returned in CW ordering (lower TE -> LE -> upper TE).
 */
export function generateNacaPoints(digitsRaw: string): ParsedAirfoilGeometry {
  const digits = digitsRaw.trim();
  if (!/^\d{4,5}$/.test(digits)) {
    throw new Error(`Unsupported NACA code '${digits}'; expected 4 or 5 digits.`);
  }

  const N = 100;
  const te = 1.5;
  const x = new Float64Array(N + 1);
  const c = new Float64Array(N + 1);
  const t = new Float64Array(N + 1);

  const tmax = Number(digits.slice(-2)) * 0.01;
  if (tmax < 0.01 || tmax > 0.40) {
    throw new Error(`NACA thickness (${(tmax * 100).toFixed(0)}%) must be between 01% and 40%.`);
  }

  for (let i = 0; i <= N; i++) {
    const f = i / N;
    const omf = 1 - f;
    const xi = 1 - (te + 1) * f * Math.pow(omf, te) - Math.pow(omf, te + 1);
    x[i] = xi;
    const yt =
      0.2969 * Math.sqrt(Math.max(0, xi)) -
      0.126 * xi -
      0.3516 * xi * xi +
      0.2843 * xi * xi * xi -
      0.1015 * xi * xi * xi * xi;
    t[i] = (yt * tmax) / 0.2;
  }

  if (digits.length === 4) {
    const m = Number(digits[0]) * 0.01;
    const p = Number(digits[1]) * 0.1;
    if (m > 0 && (p <= 0 || p >= 1)) {
      throw new Error(`Invalid NACA 4-digit camber position p=${digits[1]} (must be 1..9 when m > 0).`);
    }
    for (let i = 0; i <= N; i++) {
      const xi = x[i];
      if (m === 0) {
        c[i] = 0;
      } else if (xi < p) {
        c[i] = (m / (p * p)) * (2 * p * xi - xi * xi);
      } else {
        c[i] = (m / ((1 - p) * (1 - p))) * (1 - 2 * p + 2 * p * xi - xi * xi);
      }
    }
  } else {
    const n = Number(digits[1]);
    if (digits[0] !== '2' || digits[2] !== '0' || n <= 0 || n >= 6) {
      throw new Error('5-digit NACA must begin with 2X0, where X is 1–5 (e.g. 23012).');
    }
    const mv = [0.058, 0.126, 0.2025, 0.29, 0.391];
    const cv = [361.4, 51.64, 15.957, 6.643, 3.23];
    const m = mv[n - 1];
    const cc = cv[n - 1];
    for (let i = 0; i <= N; i++) {
      const xi = x[i];
      if (xi <= m) {
        c[i] = (cc / 6.0) * (xi * xi * xi - 3 * m * xi * xi + m * m * (3 - m) * xi);
      } else {
        c[i] = (cc / 6.0) * m * m * m * (1 - xi);
      }
    }
  }

  const total = 2 * N + 1;
  const xs = new Float64Array(total);
  const ys = new Float64Array(total);

  for (let i = 0; i <= N; i++) {
    const src = N - i;
    xs[i] = x[src];
    ys[i] = c[src] - t[src];
  }
  for (let i = 1; i <= N; i++) {
    xs[N + i] = x[i];
    ys[N + i] = c[i] + t[i];
  }

  return {
    name: `NACA ${digits}`,
    format: 'naca',
    points: { n: total, x: xs, y: ys },
    chord: 1.0,
    warnings: [],
  };
}

/**
 * Helper to build a NACA 4-digit code string from parametric sliders.
 */
export function buildNaca4Code(camberPct: number, camberPosTenths: number, thicknessPct: number): string {
  const m = Math.max(0, Math.min(9, Math.round(camberPct)));
  const p = m === 0 ? 0 : Math.max(1, Math.min(9, Math.round(camberPosTenths)));
  const tt = Math.max(4, Math.min(30, Math.round(thicknessPct)));
  return `${m}${p}${String(tt).padStart(2, '0')}`;
}

/**
 * Resolve any `AirfoilSpec` into validated CW-ordered geometry coordinates.
 */
export function resolveAirfoilGeometry(spec: AirfoilSpec): ParsedAirfoilGeometry {
  if (spec.type === 'naca') {
    return generateNacaPoints(spec.code);
  }
  if (spec.type === 'dat_text') {
    return parseAirfoilDatText(spec.text, spec.name ?? 'Custom Airfoil', true);
  }
  if (spec.type === 'coordinates') {
    if (!Array.isArray(spec.x) || !Array.isArray(spec.y) || spec.x.length !== spec.y.length) {
      throw new Error('Inline coordinates must be equal-length arrays x and y.');
    }
    const dedup = deduplicatePoints(spec.x, spec.y);
    const validated = validateAirfoilCoords(dedup, true);
    return {
      name: spec.name ?? 'Custom Airfoil',
      format: 'coordinates',
      points: validated.points,
      chord: validated.chord,
      warnings: validated.warnings,
    };
  }
  throw new Error('Unsupported airfoil specification.');
}

/**
 * 2D arc-length-parameterized not-a-knot cubic spline (`spline2d` in `mfoil.py`).
 */
export function spline2D(pts: Point2DSet): { sp: Spline2D; sEnd: number } {
  const N = pts.n;
  const S = new Float64Array(N);
  const Snew = new Float64Array(N);

  for (let i = 1; i < N; i++) {
    S[i] = S[i - 1] + norm2([pts.x[i] - pts.x[i - 1], pts.y[i] - pts.y[i - 1]]);
  }

  let PPX = buildNotAKnotCubicSpline(S, pts.x);
  let PPY = buildNotAKnotCubicSpline(S, pts.y);

  // Re-integrate true arc length via 10 Gauss-Legendre passes (exact match to mfoil.py)
  for (let ipass = 0; ipass < 10; ipass++) {
    Snew[0] = S[0];
    for (let i = 0; i < N - 1; i++) {
      const ds = S[i + 1] - S[i];
      let sint = 0;
      for (let q = 0; q < QUAD_X.length; q++) {
        const st = QUAD_X[q] * ds;
        const xs = 3 * PPX.c0[i] * st * st + 2 * PPX.c1[i] * st + PPX.c2[i];
        const ys = 3 * PPY.c0[i] * st * st + 2 * PPY.c1[i] * st + PPY.c2[i];
        sint += QUAD_W[q] * Math.hypot(xs, ys);
      }
      Snew[i + 1] = Snew[i] + sint * ds;
    }
    S.set(Snew);
    PPX = buildNotAKnotCubicSpline(S, pts.x);
    PPY = buildNotAKnotCubicSpline(S, pts.y);
  }

  return { sp: { X: PPX, Y: PPY }, sEnd: S[N - 1] };
}

/**
 * Curvature-based (mfoil default) or cosine-bunched spline repaneling (`make_panels` / `spline_curvature`).
 */
export function makeAirfoilPanels(
  pts: Point2DSet,
  npanel: number,
  mode: RepanelMode = 'curvature'
): PanelGeometry {
  const N = npanel + 1;
  let minX = Infinity;
  let maxX = -Infinity;
  for (let i = 0; i < pts.n; i++) {
    if (pts.x[i] < minX) minX = pts.x[i];
    if (pts.x[i] > maxX) maxX = pts.x[i];
  }
  const chord = maxX - minX || 1;

  const { sp, sEnd } = spline2D(pts);
  const nfine = 501;
  const sfine = linspace(0, sEnd, nfine);
  const xfine = evalCubicSplineArray(sp.X, sfine);
  const yfine = evalCubicSplineArray(sp.Y, sfine);
  const { sp: spFine } = spline2D({ n: nfine, x: xfine, y: yfine });

  const sKnots = spFine.X.x;
  let sTarget: Float64Array;

  if (mode === 'cosine') {
    // Cosine distribution in arc length on lower (0 -> sLE) and upper (sLE -> sEnd)
    let leIdx = 0;
    let leX = xfine[0];
    for (let i = 1; i < nfine; i++) {
      if (xfine[i] < leX) {
        leX = xfine[i];
        leIdx = i;
      }
    }
    const sLE = sKnots[leIdx];
    const sTotal = sKnots[nfine - 1];
    const nLow = Math.floor(N / 2);
    const nUp = N - 1 - nLow;
    sTarget = new Float64Array(N);
    for (let i = 0; i <= nLow; i++) {
      const beta = (Math.PI * i) / nLow;
      const frac = 0.5 * (1 - Math.cos(beta));
      sTarget[i] = frac * sLE;
    }
    for (let i = 1; i <= nUp; i++) {
      const beta = (Math.PI * i) / nUp;
      const frac = 0.5 * (1 - Math.cos(beta));
      sTarget[nLow + i] = sLE + frac * (sTotal - sLE);
    }
    // Slight TE monotonicity guard
    for (let i = 1; i < N; i++) {
      if (sTarget[i] <= sTarget[i - 1]) {
        sTarget[i] = sTarget[i - 1] + 1e-8;
      }
    }
  } else {
    // Exact curvature-based spacing from mfoil.py (Ufac = 2, TEfac = 0.1)
    const Ufac = 2.0;
    const TEfac = 0.1;
    const sk = new Float64Array(nfine);
    for (let i = 0; i < nfine - 1; i++) {
      const ds = sKnots[i + 1] - sKnots[i];
      let curv = 0;
      for (let q = 0; q < QUAD_X.length; q++) {
        const st = QUAD_X[q] * ds;
        const xss = 6.0 * spFine.X.c0[i] * st + 2.0 * spFine.X.c1[i];
        const yss = 6.0 * spFine.Y.c0[i] * st + 2.0 * spFine.Y.c1[i];
        curv += QUAD_W[q] * Math.hypot(xss, yss);
      }
      let skint = 0.01 * Ufac + 0.5 * curv * ds;
      const xx = (0.5 * (xfine[i] + xfine[i + 1]) - minX) / chord;
      skint += TEfac * 0.5 * Math.exp(-100.0 * (1.0 - xx));
      sk[i + 1] = sk[i] + skint;
    }

    let skSum = 0;
    for (let i = 0; i < nfine; i++) skSum += sk[i];
    const offset = (2.0 * skSum) / nfine;
    for (let i = 0; i < nfine; i++) sk[i] += offset;

    const skl = linspace(sk[0], sk[nfine - 1], N);
    const invSpline = buildNotAKnotCubicSpline(sk, sKnots);
    sTarget = new Float64Array(N);
    const sMin = sKnots[0];
    const sMax = sKnots[nfine - 1];
    for (let i = 0; i < N; i++) {
      const v = evalCubicSpline(invSpline, skl[i]);
      sTarget[i] = Math.max(sMin, Math.min(sMax, v));
    }
  }

  return {
    N,
    x: evalCubicSplineArray(spFine.X, sTarget),
    y: evalCubicSplineArray(spFine.Y, sTarget),
    s: sTarget,
    tx: evalCubicSplineDerivArray(spFine.X, sTarget),
    ty: evalCubicSplineDerivArray(spFine.Y, sTarget),
  };
}
