// A backend, framework and task with no device, for tests of the checkpoint
// loop (docs/app/driver.js) that are about its control flow and not about
// the kernels.

/**
 * A backend whose archive gains a niche at each submission, and never ends.
 * submits counts the batches submitted.
 * @param {any} task
 */
export function growingBackend(task) {
  let submits = 0;
  const stats = () => ({ nKeys: 2 + submits, gain: submits, best: -10 + submits * 0.01, eliteRange: 1,
    moves: new BigInt64Array(4) });
  return /** @type {any} */ ({
    task,
    get submits() { return submits; },
    readStats: async () => stats(),
    readKeys: async (/** @type {number} */ since) => Int32Array.from({ length: 2 + submits - since }, (_, k) => since + k),
    readElites: async () => ({ ij: Int32Array.from({ length: 2 * (2 + submits) }, (_, k) => k),
      logl: Float64Array.from({ length: 2 + submits }, (_, k) => -10 - k) }),
    readMap: async () => null,
    submitBatch: async () => { submits++; },
    finalize: async () => ({ elites: [], dropped: 0, capacity: 100 }),
    hostRngState: () => ({}),
  });
}

/** The constants of a framework that the checkpoint loop reads. */
export const FAKE_FW = { constants: { landscape_levels: [0, 0.5, 1], landscape_peaks: 1,
  halt_qd_guard_doublings: 2, halt_qd_guard_variations: 2000 } };

/** A task of 5 checkpoints of 64 variations, with no halt. */
export const FAKE_TASK = { params: { halt_rule: "qd_score", qd_tau: 0.25, rate_window: 10, logl_floor: null,
  logl_margin: null, logl_margin_coeff: 5 }, n_sites: 100, per_checkpoint: 64, n_checkpoints: 5,
  asks_for_a_halt: false };
