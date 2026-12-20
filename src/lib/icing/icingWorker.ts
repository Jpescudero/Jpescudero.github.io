/// <reference lib="webworker" />
/**
 * Dedicated Web Worker for non-blocking multi-step 2D airfoil icing solves.
 *
 * Cancellation / latest-wins semantics:
 *   - Incoming requests carry a monotonic `id: number`.
 *   - The worker tracks `latestId` so superseded requests are skipped or their
 *     results discarded instead of piling up a backlog while dragging sliders.
 *   - Transferable `ArrayBuffer`s are passed to `postMessage` for zero-copy
 *     transfer of `Float64Array` / `Uint8Array` payloads back to the UI thread.
 */

import { parseSeligText } from './airfoil.ts';
import { packIcingPayload, runIcingFromInputs } from './multistep.ts';
import type { IcingInputs, IcingWorkerPayload } from './types.ts';

export type IcingWorkerRequest =
  | {
      type: 'solve';
      id: number;
      inputs: IcingInputs;
      customSelig?: { text: string; name?: string };
    }
  | {
      type: 'cancel';
      id: number;
    };

export type IcingWorkerResponse =
  | { type: 'done'; id: number; payload: IcingWorkerPayload }
  | { type: 'superseded'; id: number }
  | { type: 'error'; id: number; message: string };

function collectTransferables(payload: IcingWorkerPayload): Transferable[] {
  const seen = new Set<ArrayBufferLike>();
  const add = (arr: Float64Array | Uint8Array | null | undefined) => {
    if (arr && arr.buffer && arr.buffer.byteLength > 0) {
      seen.add(arr.buffer);
    }
  };

  const d = payload.distributions;
  add(d.s);
  add(d.x);
  add(d.y);
  add(d.ue);
  add(d.cp);
  add(d.beta);
  add(d.hc);
  add(d.n_freeze);
  add(d.thickness_mm);
  add(d.q_ips_kw_m2);

  if (payload.first_step_distributions) {
    const f = payload.first_step_distributions;
    add(f.s);
    add(f.beta);
    add(f.n_freeze);
    add(f.thickness_mm);
    add(f.hc);
    add(f.q_ips_kw_m2);
  }

  for (const c of payload.contours) {
    add(c.x);
    add(c.y);
  }
  for (const tr of payload.trajectories) {
    add(tr.xs);
    add(tr.ys);
  }
  if (payload.limit_upper_traj) {
    add(payload.limit_upper_traj.xs);
    add(payload.limit_upper_traj.ys);
  }
  if (payload.limit_lower_traj) {
    add(payload.limit_lower_traj.xs);
    add(payload.limit_lower_traj.ys);
  }
  add(payload.m_runback);
  add(payload.h_c_smooth);
  add(payload.turb_mask);

  return Array.from(seen) as Transferable[];
}

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let latestId = -1;
const cancelledIds = new Set<number>();

ctx.onmessage = (event: MessageEvent<IcingWorkerRequest>) => {
  const msg = event.data;
  if (!msg) return;

  if (msg.type === 'cancel') {
    cancelledIds.add(msg.id);
    if (msg.id > latestId) latestId = msg.id;
    return;
  }

  if (msg.type === 'solve') {
    // Discard stale jobs immediately before running the solver
    if (msg.id < latestId || cancelledIds.has(msg.id)) {
      cancelledIds.delete(msg.id);
      const out: IcingWorkerResponse = { type: 'superseded', id: msg.id };
      ctx.postMessage(out);
      return;
    }

    latestId = msg.id;

    try {
      const customFoil = msg.customSelig
        ? parseSeligText(msg.customSelig.text, msg.inputs.chord_m, msg.customSelig.name)
        : undefined;
      const ms = runIcingFromInputs(msg.inputs, customFoil);

      if (msg.id < latestId || cancelledIds.has(msg.id)) {
        cancelledIds.delete(msg.id);
        const out: IcingWorkerResponse = { type: 'superseded', id: msg.id };
        ctx.postMessage(out);
        return;
      }

      const payload = packIcingPayload(ms);
      const transfers = collectTransferables(payload);
      const out: IcingWorkerResponse = { type: 'done', id: msg.id, payload };
      ctx.postMessage(out, transfers);
    } catch (err) {
      const out: IcingWorkerResponse = {
        type: 'error',
        id: msg.id,
        message: err instanceof Error ? err.message : 'Error en el solver de engelamiento.',
      };
      ctx.postMessage(out);
    }
  }
};
