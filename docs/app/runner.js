// The leg runner of the application page.  It runs the effects of the legs
// of a survey: it opens a backend, runs a leg on it with the checkpoint loop
// (driver.js), asks for a pause, resumes, leaves, saves the device state and
// releases the backend.  It sends the result of each step to the page as an
// event with the id of the leg of the effect that started the step.  The page
// statechart (lifecycle.js) drops an event of a leg that is not the live leg.
// It also runs the walker probe of the gene shown after a chart search: the
// probe times survey passes on the device, as an open does.
import { SavedStateRefused } from "./backend.js";
import { createPause } from "./driver.js";

/** @typedef {import("./lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("./lifecycle.js").Effect} Effect */
/** @typedef {import("./driver.js").SurveyResult} SurveyResult */
/** @typedef {import("./backend.js").Backend} Backend */
/** @typedef {import("./backend.js").SavedState} SavedState */
/** @typedef {(event: PageEvent) => void} Dispatch */
/**
 * The outcome of a leg: its task and its result.  After a save, saved is
 * the saved device state, or null when the survey cannot go on.
 * @typedef {{task: any, result: SurveyResult, saved?: SavedState|null}} Outcome
 */
/**
 * A leg that runs, as the view sees it at a checkpoint: its id, its
 * backend, whether it is still the live leg, and whether a leave is asked
 * for.
 * @typedef {{leg: number, backend: Backend, live(): boolean, leaving(): boolean}} LegView
 */
/**
 * A result of a leg for the view.  opened: the backend opened.  paused:
 * the leg paused.  ended: the leg ended, but not at a leave that the page
 * saves.  failed: the open, the run or the save failed.
 * @typedef {{kind: "opened", from: "seed"|"saved", backend: Backend}
 *   | {kind: "paused", task: any, result: SurveyResult} | {kind: "ended", task: any, result: SurveyResult}
 *   | {kind: "failed", step: "open"|"run"|"save", from?: "seed"|"saved", error: unknown}} LegResult
 */
/**
 * What the leg runner uses.  open opens a backend for a task, or reopens
 * one from a saved state when saved is not null, for the leg of the open
 * effect.  task gives the task of an
 * open: a new task for an open from the seed, or the task of the kept
 * survey.  kept gives the result and the saved state of the kept survey
 * shown, or null.  settings are the run settings, which the driver reads
 * at each checkpoint.  lost resolves when the device is lost.
 * onCheckpoint draws a checkpoint, and it gives true when the checkpoint
 * read the elites.  onResult gives a result to the view.  The runner calls
 * them only for the live leg.  probe measures the walker count of the gene
 * of an address on the device (the walker probe), and tells whether a
 * measurement that the page kept gave it, and whether the run settings
 * state it (then it is not measured).
 * @typedef {{open(task: any, saved: SavedState|null, leg: number): Promise<Backend>,
 *   runSurvey: typeof import("./driver.js").runSurvey, framework(): any,
 *   task(from: "seed"|"saved"): any, kept(): {result: SurveyResult, saved: SavedState}|null,
 *   settings?: import("./driver.js").RunSettings, lost?: Promise<string>,
 *   probe?(address: import("./store.js").Address): Promise<{walkers: number, cached: boolean, stated?: boolean}>,
 *   onCheckpoint(cp: import("./driver.js").Checkpoint, leg: LegView): boolean|Promise<boolean>,
 *   onResult(result: LegResult): void}} RunnerDeps
 */

/**
 * Whether a survey can go on from its result: it has a carry, and it
 * stopped at a checkpoint boundary, at its halt or at its budget.
 * @param {SurveyResult} result
 */
const resumable = (result) => result.carry !== null &&
  (result.stopReason === "paused" || result.stopReason === "halted" || result.stopReason === "budget");

/**
 * The event of the end of a leg, from its result.
 * @param {number} leg @param {SurveyResult} result
 * @returns {PageEvent}
 */
function legEnded(leg, result) {
  const why = result.stopReason;
  return { type: "LEG_ENDED", leg, carried: result.carry !== null && (why === "halted" || why === "budget"),
    resumable: resumable(result), why: why === "paused" || why === "halted" || why === "budget" ? why : "other" };
}

/**
 * A promise that settles when the promise settles, and never rejects.  The
 * runner of the effect that made the promise gives its error to the page.
 * @param {Promise<void>|null} promise
 */
const settled = (promise) => promise?.then(() => {}, () => {});

/**
 * Make the leg runner.  It holds the backend, the pause and the abort
 * control of the leg that runs, and the outcome of the last leg.  Each
 * open, leg and save ends in its result event one time, also when the
 * device is lost, and also when the view or a release of a backend throws.
 * The runner sends the event after the error, and then gives the error to
 * the page.  A release aborts the leg that runs, and the next open waits
 * until that leg has ended and its backend is released.  A backend that
 * opens for a leg that is no longer live is released at once, and the open
 * sends OPEN_FAILED.
 * @param {RunnerDeps} deps
 */
export function createRunner(deps) {
  /** @type {Backend|null} */
  let backend = null;
  /** @type {ReturnType<typeof createPause>|null} */
  let pause = null;
  /** @type {AbortController|null} */
  let control = null;
  /**
   * The leg of the last open or run, until a release or a save.  It is a
   * copy of the live leg of the page state, which the runner reads with no
   * dispatch.  It can lag the page state by one dispatch.
   * @type {number|null}
   */
  let live = null;
  /** The leg that runs on the driver, until it ends.  @type {Promise<void>|null} */
  let running = null;
  /** The last release, until the leg that it ends has ended.  @type {Promise<void>|null} */
  let releasing = null;
  /** @type {Outcome|null} */
  let outcome = null;
  /** The outcome of the last save, until takeLeft takes it.  @type {Outcome|null} */
  let left = null;
  /** The message of the device loss, or null.  @type {string|null} */
  let lostMessage = null;
  /** The opens and saves that wait, each with its reject on a device loss.  @type {Set<(message: string) => void>} */
  const waiting = new Set();
  deps.lost?.then((message) => {
    lostMessage = message;
    for (const lose of waiting) lose(message);
    waiting.clear();
  });

  /**
   * A promise that rejects when the device is lost first.  The wait ends
   * when the promise settles.
   * @template T
   * @param {Promise<T>} promise
   * @returns {Promise<T>}
   */
  function untilLost(promise) {
    if (!deps.lost) return promise;
    return new Promise((resolve, reject) => {
      /** @param {string} message */
      const lose = (message) => reject(new Error(`the GPU was lost (${message})`));
      if (lostMessage !== null) {
        lose(lostMessage);
        return;
      }
      waiting.add(lose);
      promise.then(resolve, reject).finally(() => waiting.delete(lose));
    });
  }

  /**
   * Open a backend for a leg, from the seed or from the saved state of the
   * kept survey shown.  It sends OPENED, OPEN_REFUSED when the device
   * refuses the saved state, or OPEN_FAILED.
   * @param {Extract<Effect, {kind: "open"}>} effect @param {Dispatch} dispatch
   */
  async function open({ leg, from }, dispatch) {
    live = leg;
    outcome = null;
    left = null;
    await settled(releasing);
    /** @type {PageEvent} */
    let event = { type: "OPEN_FAILED", leg };
    try {
      /** @type {Promise<Backend>|null} */
      let opening = null;
      /** @type {{result: SurveyResult, saved: SavedState}|null} */
      let kept = null;
      /** @type {Backend} */
      let b;
      try {
        kept = from === "saved" ? deps.kept() : null;
        if (from === "saved" && kept === null) throw new Error("the survey has no saved state to open");
        opening = deps.open(await deps.task(from), kept ? kept.saved : null, leg);
        b = await untilLost(opening);
      } catch (error) {
        // A backend that opens after the device is lost is not kept.
        opening?.then((late) => late.release(), () => {});
        if (live === leg && error instanceof SavedStateRefused) {
          event = { type: "OPEN_REFUSED", leg, reason: error.reason };
          return;
        }
        if (live === leg) deps.onResult({ kind: "failed", step: "open", from, error });
        return;
      }
      if (live !== leg) {
        b.release();
        return;
      }
      backend = b;
      // A reopened survey goes on from the result that the page kept.
      if (kept) outcome = { task: b.task, result: kept.result };
      // The backend is held, so the leg goes on also when the view throws.
      event = { type: "OPENED", leg };
      deps.onResult({ kind: "opened", from, backend: b });
    } finally {
      dispatch(event);
    }
  }

  /**
   * Run the walker probe of the gene of an address, after its chart
   * search.  It sends PROBED, or PROBE_FAILED with the reason when the
   * probe fails, throws, or does not settle before the device is lost.
   * @param {Extract<Effect, {kind: "probe"}>} effect @param {Dispatch} dispatch
   */
  async function probe({ address }, dispatch) {
    /** @type {PageEvent} */
    let event = { type: "PROBE_FAILED", address, reason: "the walker probe did not end" };
    try {
      if (!deps.probe) throw new Error("the page has no walker probe");
      const { walkers, cached, stated = false } = await untilLost(deps.probe(address));
      event = { type: "PROBED", address, walkers, cached, stated };
    } catch (error) {
      event = { type: "PROBE_FAILED", address, reason: error instanceof Error ? error.message : String(error) };
    } finally {
      dispatch(event);
    }
  }

  /**
   * Run a leg on the backend: a new survey from its seed, or the survey
   * carried on from the outcome of the last leg.  It sends CHECKPOINT at
   * each checkpoint that reads the elites, PAUSED at each pause, and then
   * LEG_ENDED or LEG_FAILED.
   * @param {Extract<Effect, {kind: "run"}>} effect @param {Dispatch} dispatch
   */
  function run({ leg, from }, dispatch) {
    live = leg;
    const b = backend;
    const carry = from === "carry" ? outcome?.result.carry ?? null : null;
    outcome = null;
    left = null;
    const thisPause = createPause();
    const thisControl = new AbortController();
    pause = thisPause;
    control = thisControl;
    const isLive = () => live === leg;
    running = (async () => {
      /** @type {PageEvent} */
      let event = { type: "LEG_FAILED", leg };
      try {
        /** @type {SurveyResult} */
        let result;
        try {
          if (!b) throw new Error("no backend holds the survey");
          if (from === "carry" && carry === null) throw new Error("the survey has no state to go on from");
          /** @type {LegView} */
          const view = { leg, backend: b, live: isLive, leaving: () => thisPause.leaving };
          result = await deps.runSurvey(b, deps.framework(), {
            signal: thisControl.signal, lost: deps.lost, pause: thisPause, settings: deps.settings, from: carry,
            onCheckpoint: async (cp) => {
              if (!isLive()) return;
              if (await deps.onCheckpoint(cp, view) && isLive()) dispatch({ type: "CHECKPOINT", leg });
            },
            onPause: (r) => {
              // A leave ends the leg with no pause.
              if (!isLive() || thisPause.leaving) return;
              outcome = { task: b.task, result: r };
              // An error of the view goes to the console, and the leg
              // stays at its pause.
              try {
                deps.onResult({ kind: "paused", task: b.task, result: r });
              } catch (error) {
                console.error("The view could not show the pause:", error);
              }
              dispatch({ type: "PAUSED", leg });
            },
          });
        } catch (error) {
          if (isLive()) deps.onResult({ kind: "failed", step: "run", error });
          return;
        }
        event = legEnded(leg, result);
        if (isLive()) {
          outcome = { task: b.task, result };
          // The save of a left survey that can go on gives its result.
          if (!(thisPause.leaving && resumable(result))) deps.onResult({ kind: "ended", task: b.task, result });
        }
      } finally {
        try {
          dispatch(event);
        } finally {
          // A leg that has ended takes no pause, resume or leave.
          if (pause === thisPause) {
            pause = null;
            control = null;
          }
        }
      }
    })();
    return running;
  }

  /**
   * Save the device state of the left or finished survey when it can go
   * on, and release its backend.  It waits until the leg has ended.  It
   * sends SAVED, or SAVE_FAILED when the save fails.
   * @param {Extract<Effect, {kind: "saveAndRelease"}>} effect @param {Dispatch} dispatch
   */
  async function saveAndRelease({ leg }, dispatch) {
    await settled(running);
    const b = backend;
    const got = outcome;
    backend = null;
    live = null;
    /** @type {PageEvent} */
    let event = { type: "SAVE_FAILED", leg };
    try {
      /** @type {SavedState|null} */
      let saved = null;
      try {
        if (b && got && resumable(got.result)) saved = await untilLost(b.saveState());
      } catch (error) {
        deps.onResult({ kind: "failed", step: "save", error });
        return;
      }
      if (got) outcome = left = { ...got, saved };
      event = { type: "SAVED", leg, saved: saved !== null };
    } finally {
      try {
        b?.release();
      } finally {
        // The runner of the keep effect of SAVED reads the outcome during
        // this dispatch.  The save runs after an await, so no other
        // dispatch is under way, and the keep runs before the dispatch
        // returns.
        dispatch(event);
        if (event.type === "SAVED" && outcome === left) outcome = null;
      }
    }
  }

  /**
   * Release the backend.  A leg that runs or waits at a pause is aborted,
   * and the backend is released after the leg has ended.  The outcome of
   * the leg stays until then, because the keep effect that follows a
   * release in the same transition reads it.
   */
  function release() {
    live = null;
    const b = backend;
    const ending = running;
    const ended = outcome;
    backend = null;
    control?.abort();
    pause?.resume();
    control = null;
    pause = null;
    releasing = (async () => {
      await settled(ending);
      try {
        b?.release();
      } finally {
        if (outcome === ended) outcome = null;
      }
    })();
    return releasing;
  }

  return {
    open, run, saveAndRelease, release, probe,
    /** Ask the leg that runs for a pause at its next checkpoint. */
    askPause: () => { pause?.request(); },
    /** Resume the leg that waits at a pause. */
    resume: () => { pause?.resume(); },
    /** Ask the leg that runs to end at its next checkpoint boundary. */
    leave: () => { pause?.leave(); },
    /** The backend of the live survey, or null. */
    get backend() { return backend; },
    /** The outcome of the last leg, or null while a leg runs or after it failed. */
    get outcome() { return outcome; },
    /**
     * The outcome of the last save, or null.  The next call gives null
     * until another save.
     * @returns {Outcome|null}
     */
    takeLeft() {
      const taken = left;
      left = null;
      return taken;
    },
  };
}
