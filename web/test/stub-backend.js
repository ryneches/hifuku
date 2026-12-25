// A backend, framework and task with no device, for tests of the checkpoint
// loop (docs/app/driver.js) and of the leg runner (docs/app/runner.js) that
// are about their control flow and not about the kernels.
import { SavedStateRefused } from "../../docs/app/backend.js";
import { DeviceLost } from "../../docs/app/gpu/pairs.js";

/**
 * What a step of the stub opener does: give its value, reject with an
 * error, reject with a device loss, reject with a refusal of the saved
 * state, or wait until the test settles it (held).
 * @typedef {"resolve"|"reject"|"lost"|"refuse"|"hold"} StepMode
 */

/**
 * An opener of stub backends, as the leg runner takes it.  open(task, null)
 * opens a growingBackend for the task, and open(task, saved) reopens one.
 * The field of how for each step (open, reopen and save) tells what the
 * step does.  A held step waits in held until the test calls give or fail.
 * Each backend that opens goes in opened, and each backend that is
 * released goes in released.  When fault.release is true, a release
 * throws after it writes the backend in released.
 */
export function stubOpener() {
  /** @type {{open: StepMode, reopen: StepMode, save: StepMode}} */
  const how = { open: "resolve", reopen: "resolve", save: "resolve" };
  const fault = { release: false };
  /** @type {any[]} */
  const opened = [];
  /** @type {any[]} */
  const released = [];
  /** @type {{give(): void, fail(error: unknown): void}[]} */
  const held = [];
  /**
   * Do a step in its mode.
   * @template T
   * @param {"open"|"reopen"|"save"} step @param {T} value
   * @returns {Promise<T>}
   */
  const settle = (step, value) => {
    const mode = how[step];
    if (mode === "reject") return Promise.reject(new Error(`the ${step} failed`));
    if (mode === "lost") return Promise.reject(new DeviceLost({ reason: "destroyed" }));
    if (mode === "refuse") return Promise.reject(new SavedStateRefused("another walker count"));
    if (mode === "hold") {
      return new Promise((resolve, reject) => { held.push({ give: () => resolve(value), fail: reject }); });
    }
    return Promise.resolve(value);
  };
  return {
    how, fault, opened, released, held,
    /** @param {any} task @param {any} saved */
    async open(task, saved) {
      const b = growingBackend(task);
      b.saveState = () => settle("save", { header: {} });
      b.release = () => {
        released.push(b);
        if (fault.release) throw new Error("the release failed");
      };
      await settle(saved === null ? "open" : "reopen", b);
      opened.push(b);
      return b;
    },
  };
}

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
