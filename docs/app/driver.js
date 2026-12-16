// The checkpoint loop of a survey.
// Mirrors hifuku.driver.run_survey for a survey that starts from its seed,
// with the live view in place of a monitor, a pause, and no resume from a file.

import { SYSTEM_CLOCK } from "./clock.js";
import { landscapeRow } from "./landscape.js";
import { qdDecision, qdRow } from "./halt.js";
import { minOf } from "./numeric.js";

/** @typedef {import("./clock.js").Clock} Clock */

/**
 * What the driver hands the view at each checkpoint.
 * @typedef {{index: number, iters: number, nFilled: number, best: number, beta: number|null,
 *   map: {r0: number, c0: number, rows: number, cols: number, values: Float64Array}|null,
 *   final: boolean}} Checkpoint
 */

/**
 * The outcome of a survey.
 * @typedef {{stopReason: "halted"|"budget"|"stopped"|"device-lost"|"no-keys"|"paused",
 *   halted: boolean, haltIter: number, history: number[][], landscape: (number|null)[][],
 *   qd: number[][], moves: number[][], checkpointSeconds: number[], wallSeconds: number, pausedSeconds: number,
 *   elites: {i: number, j: number, logl: number, z: number|null, lam: number[]|null, newick: string|null}[],
 *   dropped: number|null, capacity: number|null, hostRng: object, lostMessage: string|null}} SurveyResult
 */

/**
 * How long an operation's error waits for the device to report its loss.  A
 * pending read can reject before device.lost resolves, so an error is a loss
 * when the report comes within this time.
 */
const LOSS_REPORT_MS = 1000;

/**
 * The trailing-window coverage and precision rates of the history row, as
 * driver.windowed_rates.
 * @param {number[]} cpNew
 * @param {number[]} cpGain
 * @param {number} eliteRange
 * @param {number} window
 * @param {number} nFilled
 */
function windowedRates(cpNew, cpGain, eliteRange, window, nFilled) {
  if (cpNew.length < window || nFilled === 0) return [NaN, NaN];
  const denom = window * nFilled;
  const add = (/** @type {number} */ s, /** @type {number} */ x) => s + x;
  return [cpNew.slice(-window).reduce(add, 0) / denom,
          cpGain.slice(-window).reduce(add, 0) / (denom * eliteRange)];
}

/**
 * A pause that the page controls.  request asks the driver to pause before
 * its next submission; resume lets it go on.
 * @returns {{requested: boolean, request(): void, resume(): void, waitForResume(): Promise<void>}}
 */
export function createPause() {
  /** @type {(() => void)|null} */
  let release = null;
  return {
    requested: false,
    request() { this.requested = true; },
    resume() {
      this.requested = false;
      release?.();
      release = null;
    },
    /** Wait for the resume; a resume that came first ends the wait at once. */
    waitForResume() {
      if (!this.requested) return Promise.resolve();
      return new Promise((resolve) => { release = () => resolve(undefined); });
    },
  };
}

/**
 * Run a survey from its seed until the halt rule stops it, the budget ends,
 * the signal aborts it, or the device is lost.  When pause asks for it, the
 * run pauses before its next submission, gives onPause the survey so far,
 * and goes on at the resume.  The task is the backend's, sized to its
 * walker count.
 * @param {import("./backend.js").Backend} b
 * @param {any} framework
 * clock gives the time in milliseconds (now) and a promise that resolves
 * after a number of milliseconds (after); a test passes its own, so that
 * what the run records of time does not depend on the machine.
 * @param {{onCheckpoint?: (cp: Checkpoint) => void|Promise<void>,
 *   onPause?: (result: SurveyResult) => void|Promise<void>,
 *   pause?: ReturnType<typeof createPause>, signal?: AbortSignal, lost?: Promise<string>,
 *   clock?: Clock}} [options]
 * @returns {Promise<SurveyResult>}
 */
export async function runSurvey(b, framework,
                                { onCheckpoint, onPause, pause, signal, lost, clock = SYSTEM_CLOCK } = {}) {
  const task = b.task;
  const p = task.params;
  const C = framework.constants;
  if (p.halt_rule !== "qd_score") throw new Error(`the halt rule ${p.halt_rule} is not supported here`);
  const started = clock.now();
  /** The milliseconds spent paused, which wall_seconds leaves out. */
  let pausedMs = 0;
  /** @type {string|null} */
  let lostMessage = null;
  lost?.then((m) => { lostMessage = m; });

  /** The gate floor, as driver._floor. @param {number} best */
  const floorOf = (best) => {
    if (p.logl_floor !== null && p.logl_floor !== undefined) return p.logl_floor;
    if (p.logl_margin !== null && p.logl_margin !== undefined) return best - p.logl_margin;
    if (p.logl_margin_coeff !== null && p.logl_margin_coeff !== undefined) {
      return best - p.logl_margin_coeff * Math.sqrt(Math.max(task.n_sites, 1));
    }
    return -Infinity;
  };

  /** The elites and the floor of a landscape row, as driver._elites. @param {number} floor */
  const elitesAt = async (floor) => {
    const { ij, logl } = await b.readElites();
    if (!Number.isFinite(floor)) floor = logl.length ? minOf(logl) : 0;
    return { ij, logl, floor };
  };

  /** @type {number[][]} */
  const history = [];
  /** @type {(number|null)[][]} */
  const landscape = [];
  /** @type {[number, number, number][]} */
  const qd = [];
  /** @type {number[][]} */
  const moves = [];
  /** @type {number[]} */
  const checkpointSeconds = [];
  let halted = false;
  let haltIter = -1;
  /** @type {SurveyResult["stopReason"]} */
  let stopReason = "budget";
  let last = { ij: new Int32Array(0), logl: new Float64Array(0), floor: 0 };

  /**
   * The survey as it stands.  The rows are copied, so a survey that the page
   * keeps at a pause does not change when the run goes on.
   * @param {SurveyResult["stopReason"]} reason
   * @param {{elites: SurveyResult["elites"], dropped: number|null, capacity: number|null}} done
   * @returns {SurveyResult}
   */
  const resultOf = (reason, done) => ({ stopReason: reason, halted, haltIter,
    history: history.map((r) => [...r]), landscape: landscape.map((r) => [...r]),
    qd: qd.map((r) => [...r]), moves: moves.map((r) => [...r]),
    checkpointSeconds: [...checkpointSeconds],
    wallSeconds: (clock.now() - started - pausedMs) / 1000, pausedSeconds: pausedMs / 1000,
    elites: done.elites,
    dropped: done.dropped, capacity: done.capacity, hostRng: b.hostRngState(), lostMessage });

  try {
    let stats = await b.readStats();
    let keys = await b.readKeys(0);
    history.push([0, stats.nKeys, stats.best, NaN, NaN]);
    last = await elitesAt(floorOf(stats.best));
    landscape.push(landscapeRow(last.ij, last.logl, last.floor, C));
    qd.push(qdRow(last.logl, []));
    moves.push(new Array(stats.moves.length).fill(0));
    /** @type {number[]} */
    const cpNew = [];
    /** @type {number[]} */
    const cpGain = [];
    let total = 0;
    let nCopied = stats.nKeys;
    let prevKeys = stats.nKeys;
    let prevGain = stats.gain;
    let prevMoves = stats.moves;

    const submit = async (/** @type {number} */ floor) => {
      const begun = clock.now();
      await b.submitBatch(keys, task.per_checkpoint, floor);
      return (clock.now() - begun) / 1000;
    };

    if (keys.length === 0) {
      stopReason = "no-keys";
    } else {
      let seconds = await submit(floorOf(stats.best));
      for (let cp = 0; cp < task.n_checkpoints; cp++) {
        // Every read of the checkpoint comes first, and its rows are pushed
        // together after them, so a device lost during a read leaves the
        // rows of every earlier checkpoint whole and of equal length.
        stats = await b.readStats();
        const elites = await elitesAt(floorOf(stats.best));
        const fresh = stats.nKeys > nCopied ? await b.readKeys(nCopied) : null;
        const map = onCheckpoint ? await b.readMap() : null;

        total += task.per_checkpoint;
        last = elites;
        checkpointSeconds.push(seconds);
        cpNew.push(stats.nKeys - prevKeys);
        cpGain.push(stats.gain - prevGain);
        prevKeys = stats.nKeys;
        prevGain = stats.gain;
        moves.push(Array.from(stats.moves, (m, k) => Number(m - prevMoves[k])));
        prevMoves = stats.moves;
        const [coverage, precision] = windowedRates(cpNew, cpGain, stats.eliteRange || 1,
          p.rate_window, stats.nKeys);
        history.push([total, stats.nKeys, stats.best, coverage, precision]);
        qd.push(qdRow(last.logl, qd));
        landscape.push(landscapeRow(last.ij, last.logl, last.floor, C));
        const { halts, beta } = qdDecision(history.slice(-qd.length).map((r) => r[0]), qd,
          p.qd_tau, C.halt_qd_guard_doublings, C.halt_qd_guard_variations);
        const halting = task.asks_for_a_halt && halts;
        if (halting) {
          halted = true;
          haltIter = total;
        }
        if (fresh) {
          keys = Int32Array.from([...keys, ...fresh]);
          nCopied = stats.nKeys;
        }
        const more = cp + 1 < task.n_checkpoints && !halting && keys.length > 0;
        if (onCheckpoint) {
          await onCheckpoint({ index: cp + 1, iters: total, nFilled: stats.nKeys, best: stats.best,
            beta, map, final: !more || Boolean(signal?.aborted) });
        }
        if (lostMessage !== null) throw new Error(lostMessage);
        if (halting) {
          stopReason = "halted";
          break;
        }
        if (signal?.aborted) {
          stopReason = "stopped";
          break;
        }
        if (!more) break;
        if (pause?.requested) {
          // The device is idle here: the next batch is not yet submitted.  A
          // pause reads and draws nothing that the run uses, so the run that
          // goes on after it is the run with no pause.  The time from here
          // to the resume, the read of the paused survey included, is paused
          // time, which wall_seconds leaves out.
          let since = clock.now();
          if (onPause) {
            const done = await b.finalize();
            pausedMs += clock.now() - since;
            since = clock.now();
            await onPause(resultOf("paused", done));
          }
          /** @type {Promise<unknown>} */
          const never = new Promise(() => {});
          await Promise.race([pause.waitForResume(), lost ?? never]);
          pausedMs += clock.now() - since;
          if (lostMessage !== null) throw new Error(lostMessage);
          if (signal?.aborted) {
            stopReason = "stopped";
            break;
          }
        }
        seconds = await submit(floorOf(stats.best));
      }
    }
  } catch (error) {
    // A device that is lost makes its pending reads fail, before or after it
    // reports the loss.  An error is a loss when the report comes in time.
    if (lost && lostMessage === null) {
      const reported = await Promise.race([lost,
        clock.after(LOSS_REPORT_MS).then(() => null)]);
      if (reported !== null) lostMessage = /** @type {string} */ (reported);
    }
    if (lostMessage === null) throw error;
    stopReason = "device-lost";
  }

  /** @type {SurveyResult["elites"]} */
  let elites;
  let dropped = null;
  let capacity = null;
  if (stopReason === "device-lost") {
    // The device is gone, so the elites of the last checkpoint stand, without
    // their trees.
    elites = Array.from(last.logl, (logl, k) =>
      ({ i: last.ij[2 * k], j: last.ij[2 * k + 1], logl, z: null, lam: null, newick: null }));
  } else {
    const done = await b.finalize();
    elites = done.elites;
    dropped = done.dropped;
    capacity = done.capacity;
  }
  return resultOf(stopReason, { elites, dropped, capacity });
}
