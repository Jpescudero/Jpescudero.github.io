/// <reference lib="webworker" />
/**
 * Dedicated Web Worker for Live 2D MAC Navier-Stokes Simulation:
 *   - Latest-wins cancellation via monotonic `jobId`
 *   - Warm-start state caching across Reynolds & Laminar/Turbulent slider drags
 *   - Progressive live streaming (`progress` frames every ~55 ms, starting with ~25 ms coarse preview)
 *   - Optional companion Laminar reference solve when `compareLaminar === true` in Turbulent mode
 */

import { buildDiagnosticsPayload } from './boundaryLayer.ts';
import {
  makeBackwardFacingStepCase,
  makeCavityCase,
  makeForwardFacingStepCase,
} from './cases.ts';
import { interpolateStateToCase, solveFlow } from './solver.ts';
import { makeOptimalTurbulentClosure } from './turbulence.ts';
import type {
  AdvectionScheme,
  CaseSpec,
  FdmDiagnosticsPayload,
  FlowRegime,
  FlowState,
  MACGrid,
  TopBoundaryKind,
} from './types.ts';

export interface FdmSolveRequest {
  type: 'solve';
  id: number;
  kind: 'cavity' | 'bfs' | 'ffs';
  reynolds: number;
  regime: FlowRegime;
  mode: 'drag' | 'full';
  stepHeight?: number;
  topBc?: TopBoundaryKind;
  compareLaminar?: boolean;
}

export interface FdmCancelRequest {
  type: 'cancel';
  id: number;
}

export type FdmWorkerRequest = FdmSolveRequest | FdmCancelRequest;

export type FdmWorkerResponse =
  | {
      type: 'progress';
      id: number;
      payload: FdmDiagnosticsPayload;
    }
  | {
      type: 'done';
      id: number;
      payload: FdmDiagnosticsPayload;
      laminarComparison?: FdmDiagnosticsPayload | null;
    }
  | {
      type: 'error';
      id: number;
      message: string;
    };

let latestRequestedId = 0;
const cancelledIds = new Set<number>();

// Per-geometry warm-start cache (`cavity`, `bfs`, `ffs`)
interface CachedSolution {
  grid: MACGrid;
  reynolds: number;
  regime: FlowRegime;
  state: FlowState;
}
const stateCache = new Map<string, CachedSolution>();
const laminarDiagCache = new Map<string, FdmDiagnosticsPayload>();

function makeWarmCacheKey(
  kind: 'cavity' | 'bfs' | 'ffs',
  topBc: TopBoundaryKind,
  stepHeight: number
): string {
  if (kind === 'cavity') return 'cavity';
  return `${kind}:${topBc}:${stepHeight.toFixed(3)}`;
}

function buildCaseAndConfig(
  kind: 'cavity' | 'bfs' | 'ffs',
  reynolds: number,
  regime: FlowRegime,
  mode: 'drag' | 'full',
  stepHeight = 0.5,
  topBc: TopBoundaryKind = 'wall'
): {
  cs: CaseSpec;
  advection: AdvectionScheme;
  cfl?: number;
  dt?: number;
  tol: number;
  maxSteps: number;
  warmKey: string;
} {
  if (kind === 'cavity') {
    const nx = mode === 'drag' ? 40 : 64;
    const cs = makeCavityCase(reynolds, nx);
    const advection: AdvectionScheme =
      regime === 'laminar' && reynolds <= 500 ? 'central' : 'quick';
    return {
      cs,
      advection,
      cfl: 0.72,
      tol: mode === 'drag' ? 2.5e-4 : 3.5e-5,
      maxSteps: mode === 'drag' ? 2200 : 7500,
      warmKey: 'cavity',
    };
  }

  const clampedH = Math.max(0.1, Math.min(0.75, stepHeight));

  if (kind === 'bfs') {
    // ny = 20 (dy = 0.05) in drag and ny = 40 (dy = 0.025) in full align every 0.05 h/H step exactly to MAC cell faces!
    const nx = mode === 'drag' ? 120 : 240;
    const ny = mode === 'drag' ? 20 : 40;
    const cs = makeBackwardFacingStepCase(reynolds, {
      nx,
      ny,
      stepHeight: clampedH,
      downstreamLength: 30.0,
      topBc,
    });
    const hActual = cs.metadata.stepHeight ?? clampedH;
    const longBubble = topBc === 'slip' && hActual >= 0.55;
    return {
      cs,
      advection: 'quick',
      dt: mode === 'drag' ? 0.055 : 0.032,
      tol:
        mode === 'drag'
          ? 4e-4
          : reynolds >= 650 && regime === 'laminar'
            ? 1.5e-4
            : 4e-5,
      maxSteps: mode === 'drag' ? 2200 : longBubble ? 11000 : 8500,
      warmKey: makeWarmCacheKey('bfs', topBc, hActual),
    };
  }

  // FFS (L_up = 6, L_down = 14, variable CR = H / (H - h)): scale dt inversely with CR (u_peak ~ 1.5 * CR * U_mean)
  const nx = mode === 'drag' ? 100 : 200;
  const ny = mode === 'drag' ? 20 : 40;
  const cs = makeForwardFacingStepCase(reynolds, {
    nx,
    ny,
    stepHeight: clampedH,
    upstreamLength: 6.0,
    downstreamLength: 14.0,
    topBc,
  });
  const hActual = cs.metadata.stepHeight ?? clampedH;
  const cr = cs.metadata.contractionRatio ?? 1.0 / (1.0 - hActual);
  const dtBase = mode === 'drag' ? 0.02 : 0.011;
  const dtCap = mode === 'drag' ? 0.028 : 0.016;
  const dtScaled = Math.min(dtCap, dtBase * (2.0 / cr));

  return {
    cs,
    advection: 'quick',
    dt: dtScaled,
    tol: mode === 'drag' ? 4e-4 : 4e-5,
    maxSteps: mode === 'drag' ? 2000 : cr >= 2.4 ? 8500 : 6500,
    warmKey: makeWarmCacheKey('ffs', topBc, hActual),
  };
}

function getWarmInitialState(
  warmKey: string,
  targetGrid: MACGrid,
  targetRe: number
): FlowState | null {
  const prev = stateCache.get(warmKey);
  if (!prev) return null;
  // Use warm start when Reynolds jump is within a reasonable factor (avoids slow un-spinning on huge jumps like 8000 -> 100)
  const ratio = Math.max(targetRe / prev.reynolds, prev.reynolds / targetRe);
  if (ratio > 4.5) return null;
  return interpolateStateToCase(prev.state, prev.grid, targetGrid);
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = (event: MessageEvent<FdmWorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'cancel') {
    cancelledIds.add(msg.id);
    return;
  }

  if (msg.type === 'solve') {
    latestRequestedId = Math.max(latestRequestedId, msg.id);
    const isCancelled = () => cancelledIds.has(msg.id) || msg.id < latestRequestedId;
    if (isCancelled()) return;

    try {
      const reqStepH = msg.stepHeight ?? 0.5;
      const reqTopBc: TopBoundaryKind = msg.topBc ?? 'wall';
      const { cs, advection, cfl, dt, tol, maxSteps, warmKey } = buildCaseAndConfig(
        msg.kind,
        msg.reynolds,
        msg.regime,
        msg.mode,
        reqStepH,
        reqTopBc
      );

      const turb =
        msg.regime === 'turbulent' ? makeOptimalTurbulentClosure(msg.kind, reqTopBc) : null;
      const closureLabel = turb ? turb.label : 'Laminar (Exact Navier–Stokes)';
      const warmState = getWarmInitialState(warmKey, cs.grid, msg.reynolds);

      const res = solveFlow(
        cs,
        {
          advection,
          cfl,
          dt,
          tol,
          maxSteps,
          useCoarseInit: warmState === null,
          eddyViscosity: turb ? turb.fn : null,
          progressIntervalMs: 65,
          onProgress: (snap) => {
            if (isCancelled()) return false;
            const snapDiag = buildDiagnosticsPayload(
              {
                caseSpec: cs,
                u: snap.u,
                v: snap.v,
                p: snap.p,
                nuEff: snap.nuEff,
                converged: false,
                steps: snap.steps,
                timeReached: 0,
                dt: dt ?? 0.01,
                residualL2: snap.residualLinf,
                residualLinf: snap.residualLinf,
                maxDiv: snap.maxDiv,
                peCellMax: 0,
                cflMax: 0,
                wallTimeMs: snap.elapsedMs,
              },
              msg.regime,
              closureLabel,
              true
            );
            const resp: FdmWorkerResponse = { type: 'progress', id: msg.id, payload: snapDiag };
            ctx.postMessage(resp);
            return true;
          },
        },
        warmState
      );

      if (isCancelled()) return;

      // Save warm-start state keyed by geometry + topBc + snapped stepHeight
      if (stateCache.size >= 36 && !stateCache.has(warmKey)) {
        const oldestKey = stateCache.keys().next().value;
        if (oldestKey !== undefined) stateCache.delete(oldestKey);
      }
      stateCache.set(warmKey, {
        grid: cs.grid,
        reynolds: msg.reynolds,
        regime: msg.regime,
        state: {
          nx: cs.grid.nx,
          ny: cs.grid.ny,
          u: new Float64Array(res.u),
          v: new Float64Array(res.v),
          p: new Float64Array(res.p),
        },
      });

      const payload = buildDiagnosticsPayload(res, msg.regime, closureLabel, msg.mode === 'drag');
      const lamKey = `${warmKey}:${Math.round(msg.reynolds)}:${cs.grid.nx}x${cs.grid.ny}`;
      if (msg.regime === 'laminar' && msg.mode === 'full') {
        if (laminarDiagCache.size > 16) laminarDiagCache.clear();
        laminarDiagCache.set(lamKey, payload);
      }

      // Optional companion laminar solve when comparing Laminar vs Turbulent on 'full' release
      let laminarComparison: FdmDiagnosticsPayload | null = null;
      const maxSafeLaminarRe = msg.kind === 'cavity' ? 3200 : msg.kind === 'bfs' ? 1200 : 800;
      if (
        msg.compareLaminar &&
        msg.regime === 'turbulent' &&
        msg.mode === 'full' &&
        msg.reynolds <= maxSafeLaminarRe
      ) {
        const cachedLam = laminarDiagCache.get(lamKey);
        if (cachedLam) {
          laminarComparison = cachedLam;
        } else if (!isCancelled()) {
          const lamCfg = buildCaseAndConfig(
            msg.kind,
            msg.reynolds,
            'laminar',
            'full',
            reqStepH,
            reqTopBc
          );
          const lamRes = solveFlow(lamCfg.cs, {
            advection: lamCfg.advection,
            cfl: lamCfg.cfl,
            dt: lamCfg.dt,
            tol: Math.max(lamCfg.tol, 1e-4),
            maxSteps: 5000,
            useCoarseInit: true,
            eddyViscosity: null,
            onProgress: () => !isCancelled(),
          });
          if (!isCancelled()) {
            laminarComparison = buildDiagnosticsPayload(
              lamRes,
              'laminar',
              'Laminar Reference',
              false
            );
            laminarDiagCache.set(lamKey, laminarComparison);
          }
        }
      }

      if (isCancelled()) return;
      const doneMsg: FdmWorkerResponse = {
        type: 'done',
        id: msg.id,
        payload,
        laminarComparison,
      };
      ctx.postMessage(doneMsg);
    } catch (err) {
      if (isCancelled()) return;
      const message = err instanceof Error ? err.message : String(err);
      ctx.postMessage({ type: 'error', id: msg.id, message } satisfies FdmWorkerResponse);
    }
  }
};
