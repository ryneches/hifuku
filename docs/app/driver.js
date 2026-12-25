// The checkpoint loop of a survey.
// Mirrors hifuku.driver.run_survey for a survey that starts from its seed,
// with the live view in place of a monitor, a pause, and no resume from a file.
// A survey runs in legs: the page may change the budget and the halt's tau
// during a pause, and may carry a finished survey on with the same backend.
// The budget and tau set how long the survey runs, and the survey records
// their effect (the variations made, and beta at each checkpoint).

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
 * How long a leg of a survey runs: its budget, as the variations of the
 * whole survey; the tau of the QD-score halt rule; and whether the rule may
 * halt it.  The page may change them while the run is paused, and a change
 * starts a new leg.
 * @typedef {{budget: number, tau: number, halt: boolean}} RunSettings
 */

/**
 * A leg of a survey: the variations made before it, its settings, and how
 * it ended (null while it goes on).
 * @typedef {{from: number, budget: number, tau: number, halt: boolean,
 *   to: number|null, ended: string|null}} Leg
 */

/**
 * The outcome of a survey.  carry is the loop's state, from which a further
 * leg goes on with the same backend (runSurvey's from).
 * @typedef {{stopReason: "halted"|"budget"|"stopped"|"device-lost"|"no-keys"|"paused",
 *   halted: boolean, haltIter: number, history: number[][], landscape: (number|null)[][],
 *   qd: number[][], moves: number[][], checkpointSeconds: number[], wallSeconds: number, pausedSeconds: number,
 *   elites: {i: number, j: number, logl: number, z: number|null, lam: number[]|null, newick: string|null}[],
 *   dropped: number|null, capacity: number|null, hostRng: object, lostMessage: string|null,
 *   legs: Leg[], carry: any}} SurveyResult
 */

/**
 * How long an operation's error waits for the device to report its loss.  A
 * pending read can reject before device.lost resolves, so an error is a loss
 * when the report comes within this time.
 */
export const LOSS_REPORT_MS = 1000;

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
 * its next submission; resume lets it go on.  leave asks the driver to end
 * the run at its next checkpoint boundary, with the survey kept so that it
 * can go on later; a leave during a pause ends the wait at once.
 * @returns {{requested: boolean, leaving: boolean, request(): void, resume(): void, leave(): void,
 *   waitForResume(): Promise<void>}}
 */
export function createPause() {
  /** @type {(() => void)|null} */
  let release = null;
  return {
    requested: false,
    leaving: false,
    request() { this.requested = true; },
    resume() {
      this.requested = false;
      release?.();
      release = null;
    },
    leave() {
      this.leaving = true;
      release?.();
      release = null;
    },
    /** Wait for the resume; a resume or a leave that came first ends the wait at once. */
    waitForResume() {
      if (!this.requested || this.leaving) return Promise.resolve();
      return new Promise((resolve) => { release = () => resolve(undefined); });
    },
  };
}

/**
 * Run a survey from its seed until the halt rule stops it, the budget ends,
 * the signal aborts it, or the device is lost.  When pause asks for it, the
 * run pauses before its next submission, gives onPause the survey so far,
 * and goes on at the resume.  When pause asks for a leave, the run ends at
 * its next checkpoint boundary, before a pause or after the wait for the
 * resume, with the stop reason "paused": it does not call onPause, its
 * last leg stays open, and its carry goes on from that boundary.  The task
 * is the backend's, sized to its walker count.
 * @param {import("./backend.js").Backend} b
 * @param {any} framework
 * clock gives the time in milliseconds (now) and a promise that resolves
 * after a number of milliseconds (after); a test passes its own, so that
 * what the run records of time does not depend on the machine.
 * settings are the run's settings, read at each checkpoint; by default the
 * task's: its budget, its tau, and its halt.  from is the carry of
 * a finished or left survey of the same backend, which this run carries
 * on.  A run whose from has an open last leg goes on in that leg, unless
 * the settings changed, which end it and start a new one.
 * @param {{onCheckpoint?: (cp: Checkpoint) => void|Promise<void>,
 *   onPause?: (result: SurveyResult) => void|Promise<void>,
 *   pause?: ReturnType<typeof createPause>, signal?: AbortSignal, lost?: Promise<string>,
 *   clock?: Clock, settings?: RunSettings, from?: any}} [options]
 * @returns {Promise<SurveyResult>}
 */
export async function runSurvey(b, framework,
                                { onCheckpoint, onPause, pause, signal, lost, clock = SYSTEM_CLOCK,
                                  settings, from } = {}) {
  const task = b.task;
  const p = task.params;
  const C = framework.constants;
  if (p.halt_rule !== "qd_score") throw new Error(`the halt rule ${p.halt_rule} is not supported here`);
  /** By default the task's: its checkpoints of its budget, its tau and its halt. @type {RunSettings} */
  const run = settings ?? { budget: task.n_checkpoints * task.per_checkpoint, tau: p.qd_tau,
                            halt: task.asks_for_a_halt };
  /**
   * The variations at which the budget ends: whole checkpoints, at least
   * one, as driver.run_survey counts them (n_iters // per_checkpoint).
   */
  const limit = () => Math.max(1, Math.floor(run.budget / task.per_checkpoint)) * task.per_checkpoint;
  const started = clock.now() - (from ? from.elapsedMs : 0);
  /** The milliseconds spent paused, which wall_seconds leaves out. */
  let pausedMs = from ? from.pausedMs : 0;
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

  // The rows of the survey, carried on from a finished survey or begun here.
  /** @type {number[][]} */
  const history = from ? from.history.map((/** @type {number[]} */ r) => [...r]) : [];
  /** @type {(number|null)[][]} */
  const landscape = from ? from.landscape.map((/** @type {number[]} */ r) => [...r]) : [];
  /** @type {[number, number, number][]} */
  const qd = from ? from.qd.map((/** @type {[number, number, number]} */ r) => [...r]) : [];
  /** @type {number[][]} */
  const moves = from ? from.moves.map((/** @type {number[]} */ r) => [...r]) : [];
  /** @type {number[]} */
  const checkpointSeconds = from ? [...from.checkpointSeconds] : [];
  /** @type {Leg[]} */
  const legs = from ? from.legs.map((/** @type {Leg} */ l) => ({ ...l })) : [];
  let halted = false;
  let haltIter = -1;
  /** @type {SurveyResult["stopReason"]} */
  let stopReason = "budget";
  let last = from ? from.last : { ij: new Int32Array(0), logl: new Float64Array(0), floor: 0 };
  /**
   * The loop's own bookkeeping: the rate rule's window, the variations made,
   * the parents' keys and how many of them are read, and the counters at
   * the last checkpoint.
   * @type {{cpNew: number[], cpGain: number[], total: number, keys: Int32Array, nCopied: number,
   *   prevKeys: number, prevGain: number, prevMoves: ArrayLike<number|bigint>, stats: any}|null}
   */
  let loop = from ? { ...from.loop, cpNew: [...from.loop.cpNew], cpGain: [...from.loop.cpGain] } : null;
  /** Start a leg with the settings of now, at the variations made so far. @param {number} at */
  const startLeg = (at) => legs.push({ from: at, budget: run.budget, tau: run.tau, halt: run.halt, to: null, ended: null });
  /** End the leg that goes on. @param {number} at @param {string} why */
  const endLeg = (at, why) => {
    const leg = legs.at(-1);
    if (leg && leg.ended === null) Object.assign(leg, { to: at, ended: why });
  };
  /** Whether the settings differ from those of the leg that goes on. */
  const changed = () => {
    const leg = legs.at(-1);
    return !leg || leg.budget !== run.budget || leg.tau !== run.tau || leg.halt !== run.halt;
  };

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
    dropped: done.dropped, capacity: done.capacity, hostRng: b.hostRngState(), lostMessage,
    legs: legs.map((l) => ({ ...l })),
    carry: loop && { history, landscape, qd, moves, checkpointSeconds, legs: legs.map((l) => ({ ...l })), last,
                     loop: { ...loop, cpNew: [...loop.cpNew], cpGain: [...loop.cpGain] },
                     elapsedMs: clock.now() - started, pausedMs } });

  try {
    if (!loop) {
      const stats = await b.readStats();
      const keys = await b.readKeys(0);
      history.push([0, stats.nKeys, stats.best, NaN, NaN]);
      last = await elitesAt(floorOf(stats.best));
      landscape.push(landscapeRow(last.ij, last.logl, last.floor, C));
      qd.push(qdRow(last.logl, []));
      moves.push(new Array(stats.moves.length).fill(0));
      loop = { cpNew: [], cpGain: [], total: 0, keys, nCopied: stats.nKeys,
               prevKeys: stats.nKeys, prevGain: stats.gain, prevMoves: stats.moves, stats };
    }
    const s = loop;
    // A left survey goes on in its open leg when the settings are the same.
    if (legs.at(-1)?.ended !== null || changed()) {
      endLeg(s.total, "changed");
      startLeg(s.total);
    }

    const submit = async (/** @type {number} */ floor) => {
      const begun = clock.now();
      await b.submitBatch(s.keys, task.per_checkpoint, floor);
      return (clock.now() - begun) / 1000;
    };

    if (s.keys.length === 0) {
      stopReason = "no-keys";
    } else if (s.total >= limit()) {
      // A survey carried on to a budget it has already reached runs nothing.
      stopReason = "budget";
    } else {
      let seconds = await submit(floorOf(s.stats.best));
      for (;;) {
        // Every read of the checkpoint comes first, and its rows are pushed
        // together after them, so a device lost during a read leaves the
        // rows of every earlier checkpoint whole and of equal length.
        const stats = await b.readStats();
        const elites = await elitesAt(floorOf(stats.best));
        const fresh = stats.nKeys > s.nCopied ? await b.readKeys(s.nCopied) : null;
        const map = onCheckpoint ? await b.readMap() : null;

        s.stats = stats;
        s.total += task.per_checkpoint;
        last = elites;
        checkpointSeconds.push(seconds);
        s.cpNew.push(stats.nKeys - s.prevKeys);
        s.cpGain.push(stats.gain - s.prevGain);
        s.prevKeys = stats.nKeys;
        s.prevGain = stats.gain;
        const before = s.prevMoves;
        moves.push(Array.from(stats.moves, (m, k) => Number(m - /** @type {any} */ (before[k]))));
        s.prevMoves = stats.moves;
        const [coverage, precision] = windowedRates(s.cpNew, s.cpGain, stats.eliteRange || 1,
          p.rate_window, stats.nKeys);
        history.push([s.total, stats.nKeys, stats.best, coverage, precision]);
        qd.push(qdRow(last.logl, qd));
        landscape.push(landscapeRow(last.ij, last.logl, last.floor, C));
        const { halts, beta } = qdDecision(history.slice(-qd.length).map((r) => r[0]), qd,
          run.tau, C.halt_qd_guard_doublings, C.halt_qd_guard_variations);
        const halting = run.halt && halts;
        if (halting) {
          halted = true;
          haltIter = s.total;
        }
        if (fresh) {
          s.keys = Int32Array.from([...s.keys, ...fresh]);
          s.nCopied = stats.nKeys;
        }
        const more = s.total < limit() && !halting && s.keys.length > 0;
        if (onCheckpoint) {
          await onCheckpoint({ index: history.length - 1, iters: s.total, nFilled: stats.nKeys, best: stats.best,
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
        if (pause?.leaving) {
          stopReason = "paused";
          break;
        }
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
            // A leave that came during the read ends the run, with no pause.
            if (pause.leaving) {
              stopReason = "paused";
              break;
            }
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
          // A left run keeps its leg open, so the run that carries it on
          // compares the settings with the leg's.
          if (pause.leaving) {
            stopReason = "paused";
            break;
          }
          // Settings changed during the pause start a new leg; a budget the
          // survey has already reached ends it.
          if (changed()) {
            endLeg(s.total, "changed");
            startLeg(s.total);
          }
          if (s.total >= limit()) break;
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
    const since = clock.now();
    const done = await b.finalize();
    // The read of a left survey is paused time, as the read at a pause is,
    // so the survey carried on later has the wall time of one that never
    // stopped.
    if (stopReason === "paused") pausedMs += clock.now() - since;
    elites = done.elites;
    dropped = done.dropped;
    capacity = done.capacity;
  }
  // A left run keeps its leg open: the run that carries it on goes on in it.
  if (stopReason !== "paused") endLeg(loop?.total ?? 0, stopReason);
  // A survey whose device is lost cannot be carried on.
  if (stopReason === "device-lost") loop = null;
  return resultOf(stopReason, { elites, dropped, capacity });
}
