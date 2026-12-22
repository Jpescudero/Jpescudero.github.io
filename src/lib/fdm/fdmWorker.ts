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
  CaseKind,
  CaseSpec,
  FdmDiagnosticsPayload,
  FlowRegime,
  FlowState,
  MACGrid,
} from './types.ts';

export interface FdmSolveRequest {
  type: 'solve';
  id: number;
  kind: 'cavity' | 'bfs' | 'ffs';
  reynolds: number;
  regime: FlowRegime;
  mode: 'drag' | 'full';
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

function buildCaseAndConfig(
  kind: 'cavity' | 'bfs' | 'ffs',
  reynolds: number,
  regime: FlowRegime,
  mode: 'drag' | 'full'
): {
  cs: CaseSpec;
  advection: AdvectionScheme;
  cfl?: number;
  dt?: number;
  tol: number;
  maxSteps: number;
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
    };
  }

  if (kind === 'bfs') {
    // Fixed L = 30.0 on full mesh resolves both Erturk Re=100..800 and Gartling Re=800 upper bubble
    const nx = mode === 'drag' ? 144 : 240;
    const ny = mode === 'drag' ? 24 : 40;
    const cs = makeBackwardFacingStepCase(reynolds, {
      nx,
      ny,
      downstreamLength: 30.0,
    });
    return {
      cs,
      advection: 'quick',
      dt: mode === 'drag' ? 0.048 : 0.032,
      tol: mode === 'drag' ? 4e-4 : reynolds >= 650 && regime === 'laminar' ? 1.5e-4 : 5e-5,
      maxSteps: mode === 'drag' ? 2000 : 7500,
    };
  }

  // FFS (CR = 2.0, L_up = 6, L_down = 14)
  const nx = mode === 'drag' ? 120 : 200;
  const ny = mode === 'drag' ? 24 : 40;
  const cs = makeForwardFacingStepCase(reynolds, {
    nx,
    ny,
    upstreamLength: 6.0,
    downstreamLength: 14.0,
  });
  return {
    cs,
    advection: 'quick',
    dt: mode === 'drag' ? 0.018 : 0.011,
    tol: mode === 'drag' ? 4e-4 : 5e-5,
    maxSteps: mode === 'drag' ? 1800 : 6500,
  };
}

function getWarmInitialState(kind: CaseKind, targetGrid: MACGrid, targetRe: number): FlowState | null {
  const prev = stateCache.get(kind);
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
      const { cs, advection, cfl, dt, tol, maxSteps } = buildCaseAndConfig(
        msg.kind,
        msg.reynolds,
        msg.regime,
        msg.mode
      );

      const turb = msg.regime === 'turbulent' ? makeOptimalTurbulentClosure(msg.kind) : null;
      const closureLabel = turb ? turb.label : 'Laminar (Exact Navier–Stokes)';
      const warmState = getWarmInitialState(msg.kind, cs.grid, msg.reynolds);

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

      // Save warm-start state
      stateCache.set(msg.kind, {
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
      const lamKey = `${msg.kind}:${Math.round(msg.reynolds)}:${cs.grid.nx}x${cs.grid.ny}`;
      if (msg.regime === 'laminar' && msg.mode === 'full') {
        if (laminarDiagCache.size > 12) laminarDiagCache.clear();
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
          const lamCfg = buildCaseAndConfig(msg.kind, msg.reynolds, 'laminar', 'full');
          const lamRes = solveFlow(lamCfg.cs, {
            advection: lamCfg.advection,
            cfl: lamCfg.cfl,
            dt: lamCfg.dt,
            tol: Math.max(lamCfg.tol, 1e-4),
            maxSteps: 4500,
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
