/**
 * Deterministic geometric hygiene pipeline for multi-step ice accretion contours:
 *   1. Normalized bisector extrusion along outward normals.
 *   2. Selective synchronous Jacobi Laplacian smoothing on iced nodes + transition.
 *   3. O(N^2) self-intersection detection and deterministic loop clipping.
 *   4. Adaptive arc-length repaneling with neighbor-ratio limiting.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/geometry_cleanup.py
 */

import type {
  CleanupResult,
  ContourIntersection,
  ContourValidationResult,
} from './types.ts';

function signedArea(x: Float64Array, y: Float64Array): number {
  const n = x.length;
  if (n < 3) return 0.0;
  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    const j = i + 1 < n ? i + 1 : 0;
    sum += x[i] * y[j] - x[j] * y[i];
  }
  return 0.5 * sum;
}

function chordScale(x: Float64Array, y: Float64Array): number {
  const n = x.length;
  if (n === 0) return 1.0;
  let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
  for (let i = 0; i < n; i++) {
    if (x[i] < xMin) xMin = x[i];
    if (x[i] > xMax) xMax = x[i];
    if (y[i] < yMin) yMin = y[i];
    if (y[i] > yMax) yMax = y[i];
  }
  return Math.max(xMax - xMin, yMax - yMin, 1e-12);
}

function isClosedContour(x: Float64Array, y: Float64Array, tolRatio = 1e-9): boolean {
  const n = x.length;
  if (n < 2) return false;
  const scale = chordScale(x, y);
  return Math.hypot(x[n - 1] - x[0], y[n - 1] - y[0]) <= tolRatio * scale;
}

function reverseCopy(arr: Float64Array): Float64Array {
  const n = arr.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = arr[n - 1 - i];
  return out;
}

function deduplicateConsecutive(
  x: Float64Array,
  y: Float64Array,
  tol: number
): { x: Float64Array; y: Float64Array } {
  const n = x.length;
  if (n <= 2) return { x: x.slice(), y: y.slice() };
  const xs: number[] = [x[0]];
  const ys: number[] = [y[0]];
  for (let i = 1; i < n - 1; i++) {
    if (Math.hypot(x[i] - xs[xs.length - 1], y[i] - ys[ys.length - 1]) > tol) {
      xs.push(x[i]);
      ys.push(y[i]);
    }
  }
  const endX = x[n - 1];
  const endY = y[n - 1];
  if (xs.length >= 2 && Math.hypot(endX - xs[xs.length - 1], endY - ys[ys.length - 1]) <= tol) {
    xs[xs.length - 1] = endX;
    ys[ys.length - 1] = endY;
  } else {
    xs.push(endX);
    ys.push(endY);
  }
  return { x: Float64Array.from(xs), y: Float64Array.from(ys) };
}

function segmentIntersection(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  dx: number,
  dy: number,
  eps = 1e-9
): [number, number] | null {
  const rx = bx - ax;
  const ry = by - ay;
  const sx = dx - cx;
  const sy = dy - cy;
  const lenR = Math.hypot(rx, ry);
  const lenS = Math.hypot(sx, sy);
  if (lenR <= 1e-18 || lenS <= 1e-18) return null;

  const denom = rx * sy - ry * sx;
  const scale = lenR * lenS;
  const qpx = cx - ax;
  const qpy = cy - ay;

  if (Math.abs(denom) <= 1e-12 * scale) {
    const crossQp = qpx * ry - qpy * rx;
    if (Math.abs(crossQp) > 1e-10 * scale) return null;
    const invR2 = 1.0 / (lenR * lenR);
    const tc = (qpx * rx + qpy * ry) * invR2;
    const td = ((dx - ax) * rx + (dy - ay) * ry) * invR2;
    const lo = Math.max(0.0, Math.min(tc, td));
    const hi = Math.min(1.0, Math.max(tc, td));
    if (hi >= lo - eps) {
      const tMid = Math.min(Math.max(0.5 * (lo + hi), 0.0), 1.0);
      return [ax + tMid * rx, ay + tMid * ry];
    }
    return null;
  }

  const t = (qpx * sy - qpy * sx) / denom;
  const u = (qpx * ry - qpy * rx) / denom;
  if (t >= -eps && t <= 1.0 + eps && u >= -eps && u <= 1.0 + eps) {
    const tc = t < 0.0 ? 0.0 : t > 1.0 ? 1.0 : t;
    return [ax + tc * rx, ay + tc * ry];
  }
  return null;
}

/** Detect all intersections between non-adjacent segments in O(N^2). */
export function findSelfIntersections(
  x: Float64Array,
  y: Float64Array,
  eps = 1e-9
): ContourIntersection[] {
  const n = x.length;
  const m = n - 1;
  if (m < 3) return [];

  const closed = isClosedContour(x, y);
  const hits: ContourIntersection[] = [];
  for (let i = 0; i < m; i++) {
    const ax = x[i], ay = y[i];
    const bx = x[i + 1], by = y[i + 1];
    for (let j = i + 2; j < m; j++) {
      if (closed && i === 0 && j === m - 1) continue;
      const pt = segmentIntersection(ax, ay, bx, by, x[j], y[j], x[j + 1], y[j + 1], eps);
      if (pt !== null) {
        hits.push({ i, j, x: pt[0], y: pt[1] });
      }
    }
  }
  return hits;
}

/** Validate contour finiteness, orientation, segment lengths, and self-intersections. */
export function validateContour(
  x: Float64Array,
  y: Float64Array,
  minSegmentLen?: number,
  expectedOrientation: 'cw' | 'ccw' | null = 'cw',
  epsIntersect = 1e-9
): ContourValidationResult {
  const issues: string[] = [];
  if (x.length !== y.length) {
    return {
      is_valid: false,
      n_nodes: x.length,
      n_segments: 0,
      signed_area: 0.0,
      orientation: 'degenerate',
      n_self_intersections: 0,
      intersections: [],
      min_segment_length: 0.0,
      max_segment_length: 0.0,
      n_degenerate_segments: 0,
      has_nan_or_inf: false,
      max_neighbor_ratio: Infinity,
      issues: ['Las coordenadas x e y deben tener igual longitud.'],
    };
  }

  const n = x.length;
  const m = Math.max(0, n - 1);
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(x[i]) || !Number.isFinite(y[i])) {
      issues.push('Se han detectado valores NaN o inf en el contorno.');
      return {
        is_valid: false,
        n_nodes: n,
        n_segments: m,
        signed_area: NaN,
        orientation: 'degenerate',
        n_self_intersections: 0,
        intersections: [],
        min_segment_length: NaN,
        max_segment_length: NaN,
        n_degenerate_segments: m,
        has_nan_or_inf: true,
        max_neighbor_ratio: Infinity,
        issues,
      };
    }
  }

  if (n < 4) issues.push(`Se requieren al menos 4 nodos (recibidos: ${n}).`);

  const scale = chordScale(x, y);
  const minLenThr = minSegmentLen !== undefined ? minSegmentLen : 1e-9 * scale;
  let nDeg = 0;
  let minDs = m > 0 ? Infinity : 0.0;
  let maxDs = 0.0;
  const ds = new Float64Array(m);
  let allPos = true;

  for (let i = 0; i < m; i++) {
    const dsi = Math.hypot(x[i + 1] - x[i], y[i + 1] - y[i]);
    ds[i] = dsi;
    if (dsi <= minLenThr) nDeg++;
    if (dsi < minDs) minDs = dsi;
    if (dsi > maxDs) maxDs = dsi;
    if (dsi <= 0.0) allPos = false;
  }
  if (nDeg > 0) {
    issues.push(`Se han detectado ${nDeg} segmentos degenerados (ds <= ${minLenThr.toExponential(3)} m).`);
  }

  let maxRatio = Infinity;
  if (m >= 2 && allPos) {
    maxRatio = 0.0;
    for (let i = 0; i < m - 1; i++) {
      const r = Math.max(ds[i + 1] / ds[i], ds[i] / ds[i + 1]);
      if (r > maxRatio) maxRatio = r;
    }
  }

  const area = signedArea(x, y);
  const areaTol = 1e-12 * scale * scale;
  let orientation: 'cw' | 'ccw' | 'degenerate';
  if (Math.abs(area) <= areaTol) {
    orientation = 'degenerate';
    issues.push(`Área nula o degenerada (signed_area = ${area.toExponential(3)} m²).`);
  } else if (area < 0.0) {
    orientation = 'cw';
  } else {
    orientation = 'ccw';
  }

  if (expectedOrientation !== null && orientation !== expectedOrientation) {
    issues.push(`Orientación inconsistente: obtenida '${orientation}', esperada '${expectedOrientation}'.`);
  }

  const hits = findSelfIntersections(x, y, epsIntersect);
  if (hits.length > 0) {
    issues.push(`Se han detectado ${hits.length} auto-intersecciones.`);
  }

  return {
    is_valid: issues.length === 0,
    n_nodes: n,
    n_segments: m,
    signed_area: area,
    orientation,
    n_self_intersections: hits.length,
    intersections: hits,
    min_segment_length: minDs,
    max_segment_length: maxDs,
    n_degenerate_segments: nDeg,
    has_nan_or_inf: false,
    max_neighbor_ratio: maxRatio,
    issues,
  };
}

/** Step 1: displace each node along the normalized bisector of adjacent outward normals. */
export function extrudeAlongBisector(
  x: Float64Array,
  y: Float64Array,
  dePanel: Float64Array,
  maxThicknessRatio = 0.15
): { x: Float64Array; y: Float64Array; deNode: Float64Array } {
  const n = x.length;
  const m = n - 1;
  if (m < 3) throw new Error('El contorno debe tener al menos 3 paneles.');
  if (dePanel.length !== m) {
    throw new Error(`de_panel debe tener longitud ${m} (recibida: ${dePanel.length}).`);
  }

  let xMin = Infinity, xMax = -Infinity;
  for (let i = 0; i < n; i++) {
    if (x[i] < xMin) xMin = x[i];
    if (x[i] > xMax) xMax = x[i];
  }
  const chordEst = Math.max(xMax - xMin, 1e-12);
  const maxE = maxThicknessRatio * chordEst;

  const ep = new Float64Array(m);
  const ds = new Float64Array(m);
  const tx = new Float64Array(m);
  const ty = new Float64Array(m);
  const nx = new Float64Array(m);
  const ny = new Float64Array(m);
  for (let j = 0; j < m; j++) {
    ep[j] = Math.min(Math.max(dePanel[j], 0.0), maxE);
    const dx = x[j + 1] - x[j];
    const dy = y[j + 1] - y[j];
    const dsi = Math.hypot(dx, dy);
    ds[j] = dsi;
    const inv = 1.0 / Math.max(dsi, 1e-15);
    tx[j] = dx * inv;
    ty[j] = dy * inv;
    nx[j] = -ty[j];
    ny[j] = tx[j];
  }

  const deNode = new Float64Array(n);
  const wNode = new Float64Array(n);
  for (let j = 0; j < m; j++) {
    const wj = ds[j];
    deNode[j] += ep[j] * wj;
    deNode[j + 1] += ep[j] * wj;
    wNode[j] += wj;
    wNode[j + 1] += wj;
  }
  for (let i = 0; i < n; i++) {
    deNode[i] /= Math.max(wNode[i], 1e-15);
  }
  if (ep[0] <= 0.0) deNode[0] = 0.0;
  if (ep[m - 1] <= 0.0) deNode[n - 1] = 0.0;

  const bnx = new Float64Array(n);
  const bny = new Float64Array(n);
  for (let i = 1; i < n - 1; i++) {
    const bx = nx[i - 1] + nx[i];
    const by = ny[i - 1] + ny[i];
    const blen = Math.hypot(bx, by);
    if (blen > 1e-12) {
      bnx[i] = bx / blen;
      bny[i] = by / blen;
    } else {
      bnx[i] = tx[i - 1];
      bny[i] = ty[i - 1];
    }
  }

  if (isClosedContour(x, y)) {
    const bx = nx[m - 1] + nx[0];
    const by = ny[m - 1] + ny[0];
    const blen = Math.hypot(bx, by);
    const teNx = blen > 1e-12 ? bx / blen : tx[m - 1];
    const teNy = blen > 1e-12 ? by / blen : ty[m - 1];
    bnx[0] = teNx;
    bny[0] = teNy;
    bnx[n - 1] = teNx;
    bny[n - 1] = teNy;
    if (ep[0] > 0.0 || ep[m - 1] > 0.0) {
      const deTe = (ep[0] * ds[0] + ep[m - 1] * ds[m - 1]) / Math.max(ds[0] + ds[m - 1], 1e-15);
      deNode[0] = deTe;
      deNode[n - 1] = deTe;
    }
  } else {
    bnx[0] = nx[0];
    bny[0] = ny[0];
    bnx[n - 1] = nx[m - 1];
    bny[n - 1] = ny[m - 1];
  }

  const xOut = new Float64Array(n);
  const yOut = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    xOut[i] = x[i] + deNode[i] * bnx[i];
    yOut[i] = y[i] + deNode[i] * bny[i];
  }
  return { x: xOut, y: yOut, deNode };
}

/** Step 2: synchronous Jacobi Laplacian smooth on iced nodes + transition. */
export function selectiveLaplacianSmooth(
  x: Float64Array,
  y: Float64Array,
  deNode: Float64Array,
  smoothPasses = 2,
  smoothWeight = 0.3,
  transitionNeighbors = 2,
  iceEpsRatio = 1e-8
): { x: Float64Array; y: Float64Array } {
  const xs = x.slice();
  const ys = y.slice();
  const n = xs.length;
  if (smoothPasses <= 0 || smoothWeight <= 0.0 || n < 5) {
    return { x: xs, y: ys };
  }

  const scale = chordScale(xs, ys);
  const thr = iceEpsRatio * scale;
  let active = new Uint8Array(n);
  let anyActive = false;
  for (let i = 0; i < n; i++) {
    if (deNode[i] > thr) {
      active[i] = 1;
      anyActive = true;
    }
  }
  if (!anyActive) return { x: xs, y: ys };

  const dilPasses = Math.max(0, Math.floor(transitionNeighbors));
  for (let d = 0; d < dilPasses; d++) {
    const dil = active.slice();
    for (let i = 1; i < n - 1; i++) {
      if (active[i - 1] === 1 || active[i] === 1 || active[i + 1] === 1) {
        dil[i] = 1;
      }
    }
    active = dil;
  }
  active[0] = 0;
  active[n - 1] = 0;

  const w = Math.min(Math.max(smoothWeight, 0.0), 0.5);
  const nextX = xs.slice();
  const nextY = ys.slice();
  const passes = Math.floor(smoothPasses);
  for (let p = 0; p < passes; p++) {
    for (let i = 1; i < n - 1; i++) {
      if (active[i] === 1) {
        const avgX = 0.5 * (xs[i - 1] + xs[i + 1]);
        const avgY = 0.5 * (ys[i - 1] + ys[i + 1]);
        nextX[i] = xs[i] + w * (avgX - xs[i]);
        nextY[i] = ys[i] + w * (avgY - ys[i]);
      } else {
        nextX[i] = xs[i];
        nextY[i] = ys[i];
      }
    }
    xs.set(nextX);
    ys.set(nextY);
  }
  return { x: xs, y: ys };
}

function applyLoopClip(
  x: Float64Array,
  y: Float64Array,
  i: number,
  j: number,
  ix: number,
  iy: number,
  dupTol: number
): { x: Float64Array; y: Float64Array } {
  const nLeft = i + 1;
  const nRight = x.length - (j + 1);
  const keepPt =
    Math.hypot(ix - x[i], iy - y[i]) > dupTol &&
    Math.hypot(ix - x[j + 1], iy - y[j + 1]) > dupTol;
  const nNew = nLeft + nRight + (keepPt ? 1 : 0);
  const newX = new Float64Array(nNew);
  const newY = new Float64Array(nNew);
  newX.set(x.subarray(0, nLeft), 0);
  newY.set(y.subarray(0, nLeft), 0);
  let offset = nLeft;
  if (keepPt) {
    newX[offset] = ix;
    newY[offset] = iy;
    offset++;
  }
  newX.set(x.subarray(j + 1), offset);
  newY.set(y.subarray(j + 1), offset);
  return deduplicateConsecutive(newX, newY, dupTol);
}

/** Step 3: iteratively clip self-intersection loops and bowties. */
export function clipSelfIntersections(
  x: Float64Array,
  y: Float64Array,
  maxIters?: number,
  epsIntersect = 1e-9,
  dupTolRatio = 1e-10
): { x: Float64Array; y: Float64Array; nClips: number } {
  const scale = chordScale(x, y);
  const dupTol = dupTolRatio * scale;
  let { x: xc, y: yc } = deduplicateConsecutive(x, y, dupTol);
  if (xc.length < 4) return { x: xc, y: yc, nClips: 0 };

  const limit = maxIters !== undefined ? maxIters : Math.max(16, 2 * xc.length);
  let nClips = 0;

  for (let iter = 0; iter < limit; iter++) {
    const hits = findSelfIntersections(xc, yc, epsIntersect);
    if (hits.length === 0) break;

    let bestSpan = -1;
    let bestCand: { x: Float64Array; y: Float64Array } | null = null;
    let fbSpan = Infinity;
    let fbCand: { x: Float64Array; y: Float64Array } | null = null;

    for (const h of hits) {
      const cand = applyLoopClip(xc, yc, h.i, h.j, h.x, h.y, dupTol);
      if (cand.x.length < 4) continue;

      const loopLen = 1 + (h.j - h.i);
      const loopX = new Float64Array(loopLen);
      const loopY = new Float64Array(loopLen);
      loopX[0] = h.x;
      loopY[0] = h.y;
      loopX.set(xc.subarray(h.i + 1, h.j + 1), 1);
      loopY.set(yc.subarray(h.i + 1, h.j + 1), 1);

      const areaKept = Math.abs(signedArea(cand.x, cand.y));
      const areaLoop = Math.abs(signedArea(loopX, loopY));
      const span = h.j - h.i;

      if (areaKept >= areaLoop) {
        if (bestCand === null || span > bestSpan) {
          bestSpan = span;
          bestCand = cand;
        }
      } else if (fbCand === null || span < fbSpan) {
        fbSpan = span;
        fbCand = cand;
      }
    }

    const chosen = bestCand ?? fbCand;
    if (!chosen) break;
    xc = chosen.x;
    yc = chosen.y;
    nClips++;
  }

  if (signedArea(xc, yc) > 0.0) {
    xc = reverseCopy(xc);
    yc = reverseCopy(yc);
  }
  return { x: xc, y: yc, nClips };
}

function interpArray(xq: Float64Array, xs: Float64Array, ys: Float64Array): Float64Array {
  const nq = xq.length;
  const n = xs.length;
  const out = new Float64Array(nq);
  let idx = 0;
  for (let i = 0; i < nq; i++) {
    const q = xq[i];
    if (q <= xs[0]) {
      out[i] = ys[0];
    } else if (q >= xs[n - 1]) {
      out[i] = ys[n - 1];
    } else {
      while (idx < n - 2 && xs[idx + 1] < q) idx++;
      const dx = xs[idx + 1] - xs[idx];
      const t = dx !== 0.0 ? (q - xs[idx]) / dx : 0.0;
      out[i] = ys[idx] + t * (ys[idx + 1] - ys[idx]);
    }
  }
  return out;
}

/** Step 4: adaptive arc-length repaneling with neighbor-ratio limiting. */
export function repanelByArclength(
  x: Float64Array,
  y: Float64Array,
  nPanels?: number,
  iceNodeMask?: Uint8Array | null,
  leClusterFactor = 0.22,
  teClusterFactor = 0.65,
  maxNeighborRatio = 1.25,
  nGrid = 601
): { x: Float64Array; y: Float64Array } {
  const scale = chordScale(x, y);
  const { x: xa, y: ya } = deduplicateConsecutive(x, y, 1e-11 * scale);
  const nIn = xa.length;
  if (nIn < 4) return { x: xa.slice(), y: ya.slice() };

  const mTarget = nPanels !== undefined ? Math.floor(nPanels) : nIn - 1;
  if (mTarget < 3) throw new Error('n_panels debe ser al menos 3.');

  const s = new Float64Array(nIn);
  for (let i = 0; i < nIn - 1; i++) {
    s[i + 1] = s[i] + Math.hypot(xa[i + 1] - xa[i], ya[i + 1] - ya[i]);
  }
  const length = s[nIn - 1];
  if (length <= 1e-12) return { x: xa.slice(), y: ya.slice() };

  let ng = nGrid % 2 === 1 ? nGrid : nGrid + 1;
  if (ng < 2 * mTarget + 1) ng = 2 * mTarget + 1;
  const sGrid = new Float64Array(ng);
  const dGrid = length / (ng - 1);
  for (let i = 0; i < ng; i++) sGrid[i] = (length * i) / (ng - 1);

  const xGrid = interpArray(sGrid, s, xa);
  let xMin = Infinity, xMax = -Infinity;
  for (let i = 0; i < nIn; i++) {
    if (xa[i] < xMin) xMin = xa[i];
    if (xa[i] > xMax) xMax = xa[i];
  }
  const xSpan = Math.max(xMax - xMin, 1e-12);

  let iceGrid: Float64Array;
  if (iceNodeMask && iceNodeMask.length === nIn) {
    const iceVals = new Float64Array(nIn);
    for (let i = 0; i < nIn; i++) iceVals[i] = iceNodeMask[i] ? 1.0 : 0.0;
    iceGrid = interpArray(sGrid, s, iceVals);
  } else {
    iceGrid = new Float64Array(ng);
  }

  const hMean = length / mTarget;
  const leFac = Math.min(Math.max(leClusterFactor, 0.12), 1.0);
  const teFac = Math.min(Math.max(teClusterFactor, 0.25), 1.0);
  const h = new Float64Array(ng);

  for (let i = 0; i < ng; i++) {
    const uGrid = sGrid[i] / length;
    const xNorm = (xGrid[i] - xMin) / xSpan;
    const leDip = Math.exp(-((xNorm / 0.14) ** 2));
    const teDist = Math.min(uGrid, 1.0 - uGrid);
    const teDip = Math.exp(-((teDist / 0.09) ** 2));
    const ig = Math.min(Math.max(iceGrid[i], 0.0), 1.0);
    const refine = Math.max(
      (1.0 - leFac) * leDip,
      (1.0 - teFac) * teDip,
      (1.0 - leFac) * ig
    );
    h[i] = Math.min(Math.max(hMean * (1.0 - refine), 0.14 * hMean), 2.2 * hMean);
  }

  const hMinCap = 0.16 * hMean;
  const hMaxCap = 1.9 * hMean;
  const alphaG = Math.max(maxNeighborRatio - 1.0, 0.05);
  const maxStep = alphaG * dGrid;

  for (let iter = 0; iter < 4; iter++) {
    let estPanels = 0.0;
    for (let i = 0; i < ng - 1; i++) {
      estPanels += 0.5 * (1.0 / h[i] + 1.0 / h[i + 1]) * dGrid;
    }
    if (estPanels > 1e-12) {
      const f = estPanels / mTarget;
      for (let i = 0; i < ng; i++) h[i] *= f;
    }
    for (let i = 0; i < ng; i++) {
      if (h[i] < hMinCap) h[i] = hMinCap;
      else if (h[i] > hMaxCap) h[i] = hMaxCap;
    }
    for (let k = 1; k < ng; k++) {
      const lim = h[k - 1] + maxStep;
      if (h[k] > lim) h[k] = lim;
    }
    for (let k = ng - 2; k >= 0; k--) {
      const lim = h[k + 1] + maxStep;
      if (h[k] > lim) h[k] = lim;
    }
  }

  const cumW = new Float64Array(ng);
  for (let i = 0; i < ng - 1; i++) {
    cumW[i + 1] = cumW[i] + 0.5 * (1.0 / h[i] + 1.0 / h[i + 1]) * dGrid;
  }
  const totalW = cumW[ng - 1];

  const wTargets = new Float64Array(mTarget + 1);
  for (let i = 0; i <= mTarget; i++) {
    wTargets[i] = (totalW * i) / mTarget;
  }
  if (mTarget % 2 === 0) {
    wTargets[mTarget >> 1] = 0.5 * totalW;
  }

  const sNew = interpArray(wTargets, cumW, sGrid);
  sNew[0] = 0.0;
  sNew[mTarget] = length;

  const xNew = interpArray(sNew, s, xa);
  const yNew = interpArray(sNew, s, ya);
  xNew[0] = xa[0];
  yNew[0] = ya[0];
  xNew[mTarget] = xa[nIn - 1];
  yNew[mTarget] = ya[nIn - 1];
  return { x: xNew, y: yNew };
}

/** Execute the complete 4-stage deterministic geometric hygiene pipeline. */
export function cleanupIceContour(
  x: Float64Array,
  y: Float64Array,
  dePanel?: Float64Array | null,
  nPanels?: number,
  smoothPasses = 2,
  smoothWeight = 0.3,
  transitionNeighbors = 2,
  maxThicknessRatio = 0.15,
  leClusterFactor = 0.22,
  teClusterFactor = 0.65,
  maxNeighborRatio = 1.25,
  epsIntersect = 1e-9
): CleanupResult {
  const n = x.length;
  const m = n - 1;
  if (m < 3 || x.length !== y.length) {
    throw new Error('Se requiere un contorno 1D válido con al menos 4 nodos.');
  }

  let xa: Float64Array;
  let ya: Float64Array;
  let ep: Float64Array;
  if (signedArea(x, y) > 0.0) {
    xa = reverseCopy(x);
    ya = reverseCopy(y);
    ep = dePanel ? reverseCopy(dePanel) : new Float64Array(m);
  } else {
    xa = x.slice();
    ya = y.slice();
    ep = dePanel ? dePanel.slice() : new Float64Array(m);
  }

  // 1. Bisector extrusion
  const ext = extrudeAlongBisector(xa, ya, ep, maxThicknessRatio);
  const nHitsExt = findSelfIntersections(ext.x, ext.y, epsIntersect).length;

  // 2. Selective Jacobi Laplacian smooth
  const sm = selectiveLaplacianSmooth(
    ext.x,
    ext.y,
    ext.deNode,
    smoothPasses,
    smoothWeight,
    transitionNeighbors
  );
  const nHitsSm = findSelfIntersections(sm.x, sm.y, epsIntersect).length;

  // 3. O(N^2) loop clipping
  const clipped = clipSelfIntersections(sm.x, sm.y, undefined, epsIntersect);
  let xClip = clipped.x;
  let yClip = clipped.y;
  let nClips = clipped.nClips;

  // Peak/horn ice mask (prevents diluting LE density across thin downstream runback films)
  let iceMask: Uint8Array | null = null;
  let maxDe = 0.0;
  for (let i = 0; i < ext.deNode.length; i++) {
    if (ext.deNode[i] > maxDe) maxDe = ext.deNode[i];
  }
  if (xClip.length === n && maxDe > 0.0) {
    const scale = chordScale(xClip, yClip);
    const deThr = Math.max(1e-5 * scale, 0.55 * maxDe);
    iceMask = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      iceMask[i] = ext.deNode[i] >= deThr ? 1 : 0;
    }
  }

  // 4. Adaptive arc-length repaneling
  const mOut = nPanels !== undefined ? Math.floor(nPanels) : m;
  let rep = repanelByArclength(
    xClip,
    yClip,
    mOut,
    iceMask,
    leClusterFactor,
    teClusterFactor,
    maxNeighborRatio
  );

  let val = validateContour(rep.x, rep.y, undefined, 'cw', epsIntersect);
  const nHitsRp = val.n_self_intersections;
  if (nHitsRp > 0) {
    const clipped2 = clipSelfIntersections(rep.x, rep.y, undefined, epsIntersect);
    nClips += clipped2.nClips;
    rep = repanelByArclength(
      clipped2.x,
      clipped2.y,
      mOut,
      null,
      leClusterFactor,
      teClusterFactor,
      maxNeighborRatio
    );
    val = validateContour(rep.x, rep.y, undefined, 'cw', epsIntersect);
  }

  return {
    x: rep.x,
    y: rep.y,
    x_extruded: ext.x,
    y_extruded: ext.y,
    x_smoothed: sm.x,
    y_smoothed: sm.y,
    x_clipped: xClip,
    y_clipped: yClip,
    de_node_m: ext.deNode,
    n_loops_clipped: nClips,
    n_intersections_after_extrude: nHitsExt,
    n_intersections_after_smooth: nHitsSm,
    n_intersections_after_repanel: nHitsRp,
    validation: val,
  };
}
