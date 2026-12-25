/**
 * Dedicated ES-Module Web Worker for executing the pure NumPy/SciPy solver
 * `fdm_flow` (from `Jpescudero/Lid-Driven-Cavity`) directly in the browser via
 * Pyodide >= 0.27 (NumPy 2.x + SciPy).
 *
 * Lifecycle (lazy-loaded on first `solve` message):
 *   loading_runtime -> loading_packages -> loading_solver -> solving -> result
 */

import type {
  StepGeometry,
  StepSweepBundle,
  StepWorkerRequest,
  StepWorkerResponse,
} from './stepSweepTypes.ts';

const PYODIDE_VERSION = '0.27.7';
const PYODIDE_INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

const FDM_FLOW_FILES = [
  '__init__.py',
  'grid.py',
  'cases.py',
  'solver.py',
  'boundary_layer.py',
  'turbulence.py',
  'sweeps.py',
] as const;

const PYTHON_BRIDGE_SOURCE = `
import json
from fdm_flow import (
    SolverConfig,
    make_backward_facing_step_case,
    make_forward_facing_step_case,
    recommended_step_dt,
    solve_flow,
)
from fdm_flow.boundary_layer import extract_bfs_metrics, extract_ffs_metrics
from fdm_flow.sweeps import StepSweepEntry, build_step_sweep_bundle

def run_live_step(geometry: str, reynolds: float, step_height: float,
                  top_bc: str = "slip", quality: str = "fast") -> str:
    if quality == "fine":
        ny, bfs_nx, ffs_nx, tol, max_steps = 40, 240, 200, 1e-5, 16000
    else:
        # With ny=20 (dy=0.05), any h/H multiple of 0.05 snaps cleanly to the MAC grid.
        ny, bfs_nx, ffs_nx, tol, max_steps = 20, 100, 100, 1e-4, 6000

    if geometry == "backward_facing_step":
        case = make_backward_facing_step_case(
            reynolds=reynolds,
            nx=bfs_nx,
            ny=ny,
            step_height=step_height,
            downstream_length=24.0 if quality == "fast" else 30.0,
            top_bc=top_bc,  # "slip" activates inlet_profile="half_poiseuille" automatically
        )
        extractor = extract_bfs_metrics
    else:
        case = make_forward_facing_step_case(
            reynolds=reynolds,
            nx=ffs_nx,
            ny=ny,
            step_height=step_height,
            upstream_length=5.0 if quality == "fast" else 6.0,
            downstream_length=12.0 if quality == "fast" else 14.0,
            top_bc=top_bc,
        )
        extractor = extract_ffs_metrics

    dt = recommended_step_dt(case, cfl=0.30, dt_cap=0.02)
    res = solve_flow(
        case,
        SolverConfig(
            advection="quick",
            dt=dt,
            theta=0.5,
            max_steps=max_steps,
            tol=tol,
            check_every=100,
            min_steps=300,
        ),
    )
    entry = StepSweepEntry(
        geometry=geometry,
        step_height_requested=step_height,
        result=res,
        metrics=extractor(res),
    )
    bundle = build_step_sweep_bundle(
        [entry] if geometry == "backward_facing_step" else [],
        [entry] if geometry == "forward_facing_step" else [],
        include_fields=True,
        stride_x=1,
        round_digits=4,
    )
    return json.dumps(bundle)

def _run_live_step_safe(geometry: str, reynolds: float, step_height: float,
                        top_bc: str = "slip", quality: str = "fast") -> str:
    try:
        payload = run_live_step(geometry, reynolds, step_height, top_bc, quality)
        return json.dumps({"ok": True, "payload": payload})
    except FloatingPointError as exc:
        return json.dumps({"ok": False, "error_kind": "cfl_divergence", "error": str(exc)})
    except Exception as exc:
        return json.dumps({"ok": False, "error_kind": "runtime", "error": f"{type(exc).__name__}: {exc}"})
`;

interface PyodideFS {
  mkdirTree(path: string): void;
  writeFile(path: string, data: string, opts?: { encoding: string }): void;
}

interface PyodideModule {
  loadPyodide(options: { indexURL: string }): Promise<PyodideInstance>;
}

interface PyodideInstance {
  version: string;
  FS: PyodideFS;
  loadPackage(names: string[]): Promise<unknown>;
  runPythonAsync(code: string): Promise<unknown>;
  globals: {
    set(name: string, value: unknown): void;
    delete(name: string): void;
  };
}

let pyodideInstance: PyodideInstance | null = null;
let initPromise: Promise<PyodideInstance> | null = null;
let latestRequestId = 0;

function post(msg: StepWorkerResponse): void {
  self.postMessage(msg);
}

async function ensurePyodide(baseUrl: string): Promise<PyodideInstance> {
  if (pyodideInstance) return pyodideInstance;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    post({
      type: 'stage',
      requestId: latestRequestId,
      stage: 'loading_runtime',
      message: `Loading Pyodide v${PYODIDE_VERSION} runtime…`,
    });

    const pyodideModuleUrl = `${PYODIDE_INDEX_URL}pyodide.mjs`;
    const pyodideMod = (await import(/* @vite-ignore */ pyodideModuleUrl)) as PyodideModule;
    const py = await pyodideMod.loadPyodide({ indexURL: PYODIDE_INDEX_URL });

    post({
      type: 'stage',
      requestId: latestRequestId,
      stage: 'loading_packages',
      message: 'Loading NumPy 2.x & SciPy (WASM)…',
      pyodideVersion: py.version,
    });
    await py.loadPackage(['numpy', 'scipy']);

    post({
      type: 'stage',
      requestId: latestRequestId,
      stage: 'loading_solver',
      message: 'Mounting fdm_flow solver modules…',
      pyodideVersion: py.version,
    });

    const normalizedBase = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
    py.FS.mkdirTree('/fdm_flow');

    const fetched = await Promise.all(
      FDM_FLOW_FILES.map(async (filename) => {
        const res = await fetch(`${normalizedBase}py/fdm_flow/${filename}`);
        if (!res.ok) {
          throw new Error(`Failed to fetch /py/fdm_flow/${filename} (HTTP ${res.status})`);
        }
        const source = await res.text();
        return { filename, source };
      })
    );

    for (const { filename, source } of fetched) {
      py.FS.writeFile(`/fdm_flow/${filename}`, source, { encoding: 'utf8' });
    }

    await py.runPythonAsync(`
import sys
if "/" not in sys.path:
    sys.path.insert(0, "/")
import fdm_flow
${PYTHON_BRIDGE_SOURCE}
`);

    pyodideInstance = py;
    return py;
  })();

  try {
    return await initPromise;
  } catch (err) {
    // Allow clean retry on transient network errors
    initPromise = null;
    pyodideInstance = null;
    throw err;
  }
}

self.onmessage = async (event: MessageEvent<StepWorkerRequest>) => {
  const req = event.data;
  if (!req || req.type !== 'solve') return;

  const { requestId, baseUrl, params } = req;
  if (requestId > latestRequestId) latestRequestId = requestId;

  const t0 = performance.now();

  let py: PyodideInstance;
  try {
    py = await ensurePyodide(baseUrl);
  } catch (err) {
    if (requestId !== latestRequestId) return;
    post({
      type: 'error',
      requestId,
      errorKind: 'load',
      message: err instanceof Error ? err.message : String(err),
    });
    return;
  }

  // Drop obsolete queued solves before spending CPU time on them
  if (requestId !== latestRequestId) return;

  const meshLabel = params.quality === 'fine' ? 'ny=40' : 'ny=20';
  const geomShort = params.geometry === 'backward_facing_step' ? 'BFS' : 'FFS';
  post({
    type: 'stage',
    requestId,
    stage: 'solving',
    message: `Solving ${geomShort} h/H=${params.stepHeight.toFixed(2)} · Re=${Math.round(params.reynolds)} (${params.topBc}, ${meshLabel})…`,
    pyodideVersion: py.version,
  });

  try {
    py.globals.set('_step_geom', params.geometry);
    py.globals.set('_step_re', Number(params.reynolds));
    py.globals.set('_step_h', Number(params.stepHeight));
    py.globals.set('_step_bc', params.topBc);
    py.globals.set('_step_q', params.quality);

    const rawEnvelope = String(
      await py.runPythonAsync(
        '_run_live_step_safe(_step_geom, _step_re, _step_h, _step_bc, _step_q)'
      )
    );

    if (requestId !== latestRequestId) return;

    const env = JSON.parse(rawEnvelope) as
      | { ok: true; payload: string }
      | { ok: false; error_kind: 'cfl_divergence' | 'runtime'; error: string };

    if (!env.ok) {
      post({
        type: 'error',
        requestId,
        errorKind: env.error_kind,
        message: env.error,
      });
      return;
    }

    const bundle = JSON.parse(env.payload) as StepSweepBundle;
    const list = bundle.cases[params.geometry as StepGeometry];
    const entry = list?.[0];
    if (!entry) {
      post({
        type: 'error',
        requestId,
        errorKind: 'runtime',
        message: `Solver returned empty bundle for ${params.geometry}.`,
      });
      return;
    }

    post({
      type: 'result',
      requestId,
      bundle,
      entry,
      params,
      totalMs: performance.now() - t0,
      pyodideVersion: py.version,
    });
  } catch (err) {
    if (requestId !== latestRequestId) return;
    const message = err instanceof Error ? err.message : String(err);
    const isCfl = message.includes('FloatingPointError');
    post({
      type: 'error',
      requestId,
      errorKind: isCfl ? 'cfl_divergence' : 'runtime',
      message,
    });
  }
};
