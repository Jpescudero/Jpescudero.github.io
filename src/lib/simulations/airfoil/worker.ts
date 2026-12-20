/// <reference lib="webworker" />
/**
 * Dedicated Web Worker for non-blocking single-point airfoil solves,
 * cached one-way coupled thermal boundary-layer solves, and cancellable
 * two-branch polar sweeps (`solvePolar`).
 *
 * Message protocol:
 *   Incoming:
 *     { type: 'solve', id: number, input: AirfoilSolveInput, thermal?: AirfoilThermalInput }
 *     { type: 'solve_thermal', id: number, thermal: AirfoilThermalInput }
 *     { type: 'polar', id: number, input: PolarSweepRequest }
 *     { type: 'cancel', id: number }
 *   Outgoing:
 *     { type: 'solve_done', id: number, result: AirfoilSolveResult, thermal?: AirfoilThermalResult | null }
 *     { type: 'thermal_done', id: number, result: AirfoilThermalResult | null, message?: string }
 *     { type: 'polar_progress', id: number, completed: number, total: number, point: PolarPoint }
 *     { type: 'polar_done', id: number, points: PolarPoint[], cancelled: boolean }
 *     { type: 'error', id: number, message: string }
 */

import { solveAirfoil, solvePolar } from './solver.ts';
import {
  solveAirfoilThermalBL,
  type AirfoilThermalInput,
  type AirfoilThermalResult,
  type ThermalSurfaceResult,
} from './thermal.ts';
import type {
  AirfoilSolveInput,
  AirfoilSolveResult,
  PolarPoint,
  PolarSweepRequest,
} from './types.ts';

export type WorkerRequest =
  | { type: 'solve'; id: number; input: AirfoilSolveInput; thermal?: AirfoilThermalInput }
  | { type: 'solve_thermal'; id: number; thermal: AirfoilThermalInput }
  | { type: 'polar'; id: number; input: PolarSweepRequest }
  | { type: 'cancel'; id: number };

export type WorkerResponse =
  | { type: 'solve_done'; id: number; result: AirfoilSolveResult; thermal?: AirfoilThermalResult | null }
  | { type: 'thermal_done'; id: number; result: AirfoilThermalResult | null; message?: string }
  | { type: 'polar_progress'; id: number; completed: number; total: number; point: PolarPoint }
  | { type: 'polar_done'; id: number; points: PolarPoint[]; cancelled: boolean }
  | { type: 'error'; id: number; message: string };

const cancelledIds = new Set<number>();
let cachedAeroResult: AirfoilSolveResult | null = null;

function collectThermalBuffers(res: AirfoilThermalResult | null | undefined): Transferable[] {
  if (!res) return [];
  const seen = new Set<ArrayBufferLike>();
  const addSurf = (sd: ThermalSurfaceResult) => {
    const arrs: Array<Float64Array | Uint8Array> = [
      sd.s, sd.s_over_c, sd.x, sd.x_over_c, sd.y, sd.Ue, sd.Cf, sd.Hk,
      sd.turb, sd.separated_mask, sd.T_wall, sd.T_edge, sd.q_wall, sd.h,
      sd.Nu_s, sd.Nu_c, sd.Re_s, sd.St, sd.delta99, sd.delta_T, sd.delta2,
      sd.n, sd.u, sd.T, sd.X, sd.Y,
    ];
    for (const a of arrs) {
      if (a.buffer && a.buffer.byteLength > 0) seen.add(a.buffer);
    }
  };
  addSurf(res.surfaces.upper);
  addSurf(res.surfaces.lower);
  return Array.from(seen) as Transferable[];
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

ctx.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'cancel') {
    cancelledIds.add(msg.id);
    return;
  }

  if (msg.type === 'solve_thermal') {
    try {
      if (!cachedAeroResult || !cachedAeroResult.converged) {
        const out: WorkerResponse = {
          type: 'thermal_done',
          id: msg.id,
          result: null,
          message: 'No converged aerodynamic solution cached for thermal BL.',
        };
        ctx.postMessage(out);
        return;
      }
      const thermalRes = solveAirfoilThermalBL(cachedAeroResult, msg.thermal);
      const out: WorkerResponse = { type: 'thermal_done', id: msg.id, result: thermalRes };
      ctx.postMessage(out, collectThermalBuffers(thermalRes));
    } catch (err) {
      const out: WorkerResponse = {
        type: 'thermal_done',
        id: msg.id,
        result: null,
        message: err instanceof Error ? err.message : 'Thermal BL solver error in worker.',
      };
      ctx.postMessage(out);
    }
    return;
  }

  if (msg.type === 'solve') {
    try {
      const result = solveAirfoil(msg.input);
      let thermalRes: AirfoilThermalResult | null | undefined = undefined;
      if (result.converged) {
        cachedAeroResult = result;
        if (msg.thermal) {
          try {
            thermalRes = solveAirfoilThermalBL(result, msg.thermal);
          } catch (thErr) {
            console.warn('Thermal BL solve skipped:', thErr);
            thermalRes = null;
          }
        }
      } else if (msg.thermal) {
        thermalRes = null;
      }
      const out: WorkerResponse = { type: 'solve_done', id: msg.id, result, thermal: thermalRes };
      const transfers = collectThermalBuffers(thermalRes);
      if (transfers.length > 0) ctx.postMessage(out, transfers);
      else ctx.postMessage(out);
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
