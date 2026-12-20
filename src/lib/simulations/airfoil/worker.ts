/// <reference lib="webworker" />
/**
 * Dedicated Web Worker for non-blocking single-point airfoil solves and
 * cancellable two-branch polar sweeps (`solvePolar`).
 *
 * Message protocol:
 *   Incoming:
 *     { type: 'solve', id: number, input: AirfoilSolveInput }
 *     { type: 'polar', id: number, input: PolarSweepRequest }
 *     { type: 'cancel', id: number }
 *   Outgoing:
 *     { type: 'solve_done', id: number, result: AirfoilSolveResult }
 *     { type: 'polar_progress', id: number, completed: number, total: number, point: PolarPoint }
 *     { type: 'polar_done', id: number, points: PolarPoint[], cancelled: boolean }
 *     { type: 'error', id: number, message: string }
 */

import { solveAirfoil, solvePolar } from './solver.ts';
import type {
  AirfoilSolveInput,
  AirfoilSolveResult,
  PolarPoint,
  PolarSweepRequest,
} from './types.ts';

export type WorkerRequest =
  | { type: 'solve'; id: number; input: AirfoilSolveInput }
  | { type: 'polar'; id: number; input: PolarSweepRequest }
  | { type: 'cancel'; id: number };

export type WorkerResponse =
  | { type: 'solve_done'; id: number; result: AirfoilSolveResult }
  | { type: 'polar_progress'; id: number; completed: number; total: number; point: PolarPoint }
  | { type: 'polar_done'; id: number; points: PolarPoint[]; cancelled: boolean }
  | { type: 'error'; id: number; message: string };

let cancelledIds = new Set<number>();

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'cancel') {
    cancelledIds.add(msg.id);
    return;
  }

  if (msg.type === 'solve') {
    try {
      const result = solveAirfoil(msg.input);
      const out: WorkerResponse = { type: 'solve_done', id: msg.id, result };
      ctx.postMessage(out);
    } catch (err) {
      const out: WorkerResponse = {
        type: 'error',
        id: msg.id,
        message: err instanceof Error ? err.message : 'Solver error in worker.',
      };
      ctx.postMessage(out);
    }
    return;
  }

  if (msg.type === 'polar') {
    cancelledIds.delete(msg.id);
    try {
      const points = solvePolar(
        msg.input,
        (completed, total, point) => {
          if (cancelledIds.has(msg.id)) return;
          const prog: WorkerResponse = {
            type: 'polar_progress',
            id: msg.id,
            completed,
            total,
            point,
          };
          ctx.postMessage(prog);
        },
        () => cancelledIds.has(msg.id)
      );
      const cancelled = cancelledIds.has(msg.id);
      cancelledIds.delete(msg.id);
      const done: WorkerResponse = { type: 'polar_done', id: msg.id, points, cancelled };
      ctx.postMessage(done);
    } catch (err) {
      cancelledIds.delete(msg.id);
      const out: WorkerResponse = {
        type: 'error',
        id: msg.id,
        message: err instanceof Error ? err.message : 'Polar sweep failed in worker.',
      };
      ctx.postMessage(out);
    }
  }
};
