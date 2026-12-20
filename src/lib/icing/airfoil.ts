/**
 * Airfoil geometry generation (NACA 4-digit cosine-spaced + Selig `.dat` parser).
 *
 * Orientation convention (CW, compatible with XFOIL / mfoil):
 *   - Lower TE (node 0) -> LE -> Upper TE (node N-1).
 *   - Unit tangent `t` points forward on lower surface, backward on upper surface.
 *   - Outward unit normal is always `n = (-ty, tx)`.
 *
 * Reference: Jpescudero/ice-simulator/src/icing/airfoil.py
 */

import type { AirfoilGeometry } from './types.ts';

function signedArea(x: Float64Array, y: Float64Array): number {
  const n = x.length;
  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    const j = i + 1 < n ? i + 1 : 0;
    sum += x[i] * y[j] - x[j] * y[i];
  }
  return 0.5 * sum;
}

function ensureClockwise(
  x: Float64Array,
  y: Float64Array
): { x: Float64Array; y: Float64Array } {
  const n = x.length;
  if (signedArea(x, y) > 0.0) {
    const xr = new Float64Array(n);
    const yr = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xr[i] = x[n - 1 - i];
      yr[i] = y[n - 1 - i];
    }
    return { x: xr, y: yr };
  }
  return { x: x.slice(), y: y.slice() };
}

function findLeIndex(x: Float64Array, y: Float64Array, chord: number): number {
  const n = x.length;
  let xMin = Infinity;
  for (let i = 0; i < n; i++) {
    if (x[i] < xMin) xMin = x[i];
  }
  const tol = 1e-12 * Math.max(chord, 1e-12);
  let bestIdx = 0;
  let bestAbsY = Infinity;
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (x[i] <= xMin + tol) {
      count++;
      const ay = Math.abs(y[i]);
      if (ay < bestAbsY) {
        bestAbsY = ay;
        bestIdx = i;
      }
    }
  }
  return count > 0 ? bestIdx : 0;
}

/**
 * Least-squares quadratic fit x = a*y^2 + b*y + c near the leading edge
 * (replaces `np.polyfit(y_fit, x_fit, 2)` for arbitrary `.dat` airfoils).
 */
function estimateLeRadius(x: Float64Array, y: Float64Array, chord: number): number {
  const n = x.length;
  const iLe = findLeIndex(x, y, chord);
  const start = Math.max(0, iLe - 3);
  const end = Math.min(n, iLe + 4);
  const count = end - start;
  if (count < 3) return 0.015 * chord;

  const y0 = y[iLe];
  const x0 = x[iLe];
  let yMin = Infinity;
  let yMax = -Infinity;

  // Normal equations sums for basis [y^2, y, 1]
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  let sx0 = 0, sx1 = 0, sx2 = 0;
  for (let i = start; i < end; i++) {
    const yf = y[i] - y0;
    const xf = x[i] - x0;
    if (yf < yMin) yMin = yf;
    if (yf > yMax) yMax = yf;
    const y2 = yf * yf;
    s0 += 1;
    s1 += yf;
    s2 += y2;
    s3 += y2 * yf;
    s4 += y2 * y2;
    sx0 += xf;
    sx1 += xf * yf;
    sx2 += xf * y2;
  }

  if (yMax - yMin < 1e-9) return 0.015 * chord;

  // 3x3 Gaussian elimination with partial pivoting
  const A = [
    [s4, s3, s2, sx2],
    [s3, s2, s1, sx1],
    [s2, s1, s0, sx0],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    }
    if (Math.abs(A[piv][col]) < 1e-24) return 0.015 * chord;
    if (piv !== col) {
      const tmp = A[col];
      A[col] = A[piv];
      A[piv] = tmp;
    }
    const diag = A[col][col];
    for (let r = col + 1; r < 3; r++) {
      const f = A[r][col] / diag;
      for (let k = col; k < 4; k++) A[r][k] -= f * A[col][k];
    }
  }
  const c2 = A[2][3] / A[2][2];
  const c1 = (A[1][3] - A[1][2] * c2) / A[1][1];
  const a = (A[0][3] - A[0][1] * c1 - A[0][2] * c2) / A[0][0];
  if (!Number.isFinite(a) || a <= 1e-9) return 0.015 * chord;
  return 1.0 / (2.0 * a);
}

/** Build an `AirfoilGeometry` from ordered coordinates (any orientation). */
export function buildAirfoilGeometry(
  x: Float64Array,
  y: Float64Array,
  name: string,
  chord = 1.0,
  r_le_override?: number
): AirfoilGeometry {
  if (chord <= 0.0) {
    throw new Error('La cuerda debe ser estrictamente positiva.');
  }
  if (x.length < 10 || x.length !== y.length) {
    throw new Error('Se requieren al menos 10 nodos con igual longitud en x e y.');
  }

  const { x: xcw, y: ycw } = ensureClockwise(x, y);
  const n = xcw.length;
  const m = n - 1;

  const s = new Float64Array(n);
  const x_mid = new Float64Array(m);
  const y_mid = new Float64Array(m);
  const s_mid = new Float64Array(m);
  const ds = new Float64Array(m);
  const tx = new Float64Array(m);
  const ty = new Float64Array(m);
  const nx = new Float64Array(m);
  const ny = new Float64Array(m);

  s[0] = 0.0;
  const minDs = 1e-12 * chord;
  for (let i = 0; i < m; i++) {
    const dx = xcw[i + 1] - xcw[i];
    const dy = ycw[i + 1] - ycw[i];
    const dsi = Math.hypot(dx, dy);
    if (dsi <= minDs) {
      throw new Error('Se han detectado paneles de longitud nula o nodos duplicados consecutivos.');
    }
    ds[i] = dsi;
    s[i + 1] = s[i] + dsi;
    x_mid[i] = 0.5 * (xcw[i] + xcw[i + 1]);
    y_mid[i] = 0.5 * (ycw[i] + ycw[i + 1]);
    s_mid[i] = 0.5 * (s[i] + s[i + 1]);
    const inv = 1.0 / dsi;
    tx[i] = dx * inv;
    ty[i] = dy * inv;
    nx[i] = -ty[i];
    ny[i] = tx[i];
  }

  const iLe = findLeIndex(xcw, ycw, chord);
  const s_le = s[iLe];
  const r_le = r_le_override !== undefined ? r_le_override : estimateLeRadius(xcw, ycw, chord);

  return {
    name,
    chord,
    x: xcw,
    y: ycw,
    s,
    x_mid,
    y_mid,
    s_mid,
    ds,
    tx,
    ty,
    nx,
    ny,
    r_le,
    s_le,
    n_nodes: n,
    n_panels: m,
  };
}

/** Generate analytical NACA 4-digit airfoil with cosine spacing (exact LE node). */
export function naca4(
  code = '0012',
  n_panels = 100,
  chord = 1.0,
  closed_te = true
): AirfoilGeometry {
  const codeClean = code.trim();
  if (!/^\d{4}$/.test(codeClean)) {
    throw new Error(`Código NACA 4 dígitos inválido: '${code}'. Ejemplo válido: '0012' o '4412'.`);
  }
  if (n_panels < 20) {
    throw new Error('n_panels debe ser al menos 20.');
  }

  const nEven = n_panels % 2 === 0 ? n_panels : n_panels + 1;
  const half = nEven >> 1;

  const m = Number(codeClean[0]) / 100.0;
  const p = Number(codeClean[1]) / 10.0;
  const t = Number(codeClean.slice(2)) / 100.0;
  if (t <= 0.0 || t > 0.4) {
    throw new Error(`Espesor NACA fuera de rango razonable: ${(t * 100).toFixed(0)}%.`);
  }
  if (m > 0.0 && (p <= 0.0 || p >= 1.0)) {
    throw new Error('Para perfiles con curvatura (m > 0), la posición p debe estar entre 1 y 9.');
  }

  const a4 = closed_te ? -0.1036 : -0.1015;
  const count = half + 1;
  const xu = new Float64Array(count);
  const yu = new Float64Array(count);
  const xl = new Float64Array(count);
  const yl = new Float64Array(count);

  for (let i = 0; i < count; i++) {
    const theta = (Math.PI * i) / half;
    const xc = 0.5 * (1.0 - Math.cos(theta));
    const xc2 = xc * xc;
    const xc3 = xc2 * xc;
    const xc4 = xc3 * xc;
    const yt =
      5.0 *
      t *
      (0.2969 * Math.sqrt(Math.max(xc, 0.0)) -
        0.126 * xc -
        0.3516 * xc2 +
        0.2843 * xc3 +
        a4 * xc4);

    let yc = 0.0;
    let dycDx = 0.0;
    if (m !== 0.0) {
      if (xc < p) {
        yc = (m / (p * p)) * (2.0 * p * xc - xc2);
        dycDx = ((2.0 * m) / (p * p)) * (p - xc);
      } else {
        const om = 1.0 - p;
        yc = (m / (om * om)) * (1.0 - 2.0 * p + 2.0 * p * xc - xc2);
        dycDx = ((2.0 * m) / (om * om)) * (p - xc);
      }
    }

    const ang = Math.atan(dycDx);
    const sinA = Math.sin(ang);
    const cosA = Math.cos(ang);

    xu[i] = xc - yt * sinA;
    yu[i] = yc + yt * cosA;
    xl[i] = xc + yt * sinA;
    yl[i] = yc - yt * cosA;

    if (i === 0) {
      xu[0] = 0.0;
      xl[0] = 0.0;
      if (m === 0.0) {
        yu[0] = 0.0;
        yl[0] = 0.0;
      }
    } else if (i === half && closed_te) {
      yu[half] = yc;
      yl[half] = yc;
    }
  }

  // CW order: lower TE -> LE -> upper TE
  const totalNodes = 2 * half + 1;
  const xAll = new Float64Array(totalNodes);
  const yAll = new Float64Array(totalNodes);
  for (let i = 0; i <= half; i++) {
    xAll[i] = xl[half - i] * chord;
    yAll[i] = yl[half - i] * chord;
  }
  for (let i = 1; i <= half; i++) {
    xAll[half + i] = xu[i] * chord;
    yAll[half + i] = yu[i] * chord;
  }

  const rLeExact = 1.1019 * (t * t) * chord;
  return buildAirfoilGeometry(xAll, yAll, `NACA ${codeClean}`, chord, rLeExact);
}

/** Parse Selig-format `.dat` text (continuous loop TE upper -> LE -> TE lower). */
export function parseSeligText(
  text: string,
  chord = 1.0,
  name = 'Custom Airfoil'
): AirfoilGeometry {
  const lines = text
    .split(/\r?\n/)
    .map((ln) => ln.trim())
    .filter((ln) => ln.length > 0 && !ln.startsWith('#') && !ln.startsWith('//'));
  if (lines.length === 0) {
    throw new Error('El archivo .dat está vacío.');
  }

  let headerName = name;
  let start = 0;
  const firstParts = lines[0].split(/[\s,;]+/);
  if (
    firstParts.length < 2 ||
    !Number.isFinite(Number(firstParts[0])) ||
    !Number.isFinite(Number(firstParts[1]))
  ) {
    headerName = lines[0];
    start = 1;
  }

  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = start; i < lines.length; i++) {
    const parts = lines[i].split(/[\s,;]+/);
    if (parts.length < 2) continue;
    const xi = Number(parts[0]);
    const yi = Number(parts[1]);
    if (!Number.isFinite(xi) || !Number.isFinite(yi)) continue;
    if (
      xs.length === 0 ||
      Math.hypot(xi - xs[xs.length - 1], yi - ys[ys.length - 1]) > 1e-10
    ) {
      xs.push(xi);
      ys.push(yi);
    }
  }

  if (xs.length < 10) {
    throw new Error(`Se encontraron muy pocos puntos (${xs.length}) en el formato Selig.`);
  }

  let xMin = Infinity;
  let xMax = -Infinity;
  for (let i = 0; i < xs.length; i++) {
    if (xs[i] < xMin) xMin = xs[i];
    if (xs[i] > xMax) xMax = xs[i];
  }
  const rawChord = xMax - xMin;
  if (rawChord <= 1e-9) {
    throw new Error('Geometría degenerada: cuerda nula.');
  }

  const xNorm = new Float64Array(xs.length);
  const yNorm = new Float64Array(ys.length);
  const scale = chord / rawChord;
  for (let i = 0; i < xs.length; i++) {
    xNorm[i] = (xs[i] - xMin) * scale;
    yNorm[i] = ys[i] * scale;
  }
  return buildAirfoilGeometry(xNorm, yNorm, headerName, chord);
}
