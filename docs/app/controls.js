// The states of a run on the application page, and the controls of each.
// The page draws its buttons from controlsFor and moves between states with
// nextState, so the rules are in one place and can be tested alone.

/**
 * finished: the run stopped at its halt or its budget, and Continue carries
 * it on.  ended: the run cannot be carried on (it failed, or the device was
 * lost), and only a new run can follow.  saving: the reader chose another
 * gene or chart during the run or its pause, and the page saves the
 * survey, at the next checkpoint of a run that goes on.  readonly: a kept
 * survey whose saved state this device cannot continue bit for bit.  The
 * reader can view it, download it and start it again, but not resume it.
 * opening: the page opens a backend for a leg, from the seed or from a
 * saved state.
 * @typedef {"ready"|"opening"|"running"|"stopping"|"saving"|"paused"|"finished"|"ended"|"readonly"} RunState
 */
/** @typedef {"primary"|"restart"|"paused"|"finished"|"ended"|"select"|"leave"} RunEvent */
/**
 * @typedef {{primary: {label: string, enabled: boolean, animated: boolean},
 *   restart: boolean, download: boolean, selectors: boolean}} Controls
 */

/** @type {Record<RunState, Controls>} */
const CONTROLS = {
  ready: { primary: { label: "Illuminate", enabled: true, animated: false },
    restart: false, download: false, selectors: true },
  // No control works until the backend opens.
  opening: { primary: { label: "Opening...", enabled: false, animated: true },
    restart: false, download: false, selectors: false },
  // A new selection during a run saves the survey at the next checkpoint.
  running: { primary: { label: "Stop", enabled: true, animated: true },
    restart: false, download: false, selectors: true },
  // A press of Stop asks for a pause, which comes at the next checkpoint.
  stopping: { primary: { label: "Stopping...", enabled: false, animated: true },
    restart: false, download: false, selectors: true },
  // The selectors are disabled until the save, so a second selection
  // cannot come before it.
  saving: { primary: { label: "Saving...", enabled: false, animated: true },
    restart: false, download: false, selectors: false },
  paused: { primary: { label: "Resume", enabled: true, animated: false },
    restart: true, download: true, selectors: true },
  finished: { primary: { label: "Continue", enabled: true, animated: false },
    restart: true, download: true, selectors: true },
  ended: { primary: { label: "Restart", enabled: true, animated: false },
    restart: false, download: true, selectors: true },
  // Resume shows, disabled, so that the reader sees that the survey stops here.
  readonly: { primary: { label: "Resume", enabled: false, animated: false },
    restart: true, download: true, selectors: true },
};

/** @type {Record<RunState, Partial<Record<RunEvent, RunState>>>} */
const NEXT = {
  ready: { primary: "running", select: "ready" },
  // The page statechart (lifecycle.js) holds the moves out of opening.
  opening: {},
  running: { primary: "stopping", leave: "saving", finished: "finished", ended: "ended" },
  stopping: { paused: "paused", leave: "saving", finished: "finished", ended: "ended" },
  // The survey is saved and the new selection is shown; a survey that
  // fails before the save ends.
  saving: { select: "ready", ended: "ended" },
  // A run can end during a pause, when the device is lost.
  paused: { primary: "running", restart: "running", select: "ready", leave: "saving", finished: "finished",
    ended: "ended" },
  // Continue carries the run on; Restart begins it again.
  finished: { primary: "running", restart: "running", select: "ready" },
  ended: { primary: "running", select: "ready" },
  readonly: { restart: "running", select: "ready" },
};

/** The legal moves of each run state, for the tests of the page statechart. */
export { NEXT as RUN_MOVES };

/**
 * The controls of a state: the primary button's label, whether it is
 * enabled and animated, and which other controls are shown or enabled.
 * @param {RunState} state
 * @returns {Controls}
 */
export function controlsFor(state) {
  return structuredClone(CONTROLS[state]);
}

/**
 * The state after an event.  An event that the state does not take throws.
 * @param {RunState} state
 * @param {RunEvent} event
 * @returns {RunState}
 */
export function nextState(state, event) {
  const next = NEXT[state][event];
  if (next === undefined) throw new Error(`a run that is ${state} does not take the event ${event}`);
  return next;
}

/**
 * The state in which a kept survey opens when the reader goes to its
 * address: the state in which the survey was kept.  The page goes to an
 * address from "ready" only, so any other state throws.
 * @param {RunState} state
 * @param {"paused"|"finished"|"ended"|"readonly"} kept
 * @returns {RunState}
 */
export function openKept(state, kept) {
  if (state !== "ready") throw new Error(`a kept survey opens only from ready, and this run is ${state}`);
  return kept;
}

/**
 * The settings of the leg that Continue starts, by why the run stopped, so
 * that one press carries the run on.  A run that halted goes on with the
 * halt off: the survey has met the halt rule, and would meet it again at
 * the next checkpoint.  A run whose budget is used gets a larger one, the
 * variations made plus raise, and the next raise is twice as large, so
 * that each Continue in a row goes further.  The halt is otherwise kept as
 * it is, so a run that never halted can halt in the new leg.  A budget the
 * reader raised beyond the variations made is run to as it is.
 * @param {"halted"|"budget"|string} stopReason
 * @param {number} done  the variations made
 * @param {import("./driver.js").RunSettings} settings
 * @param {number} perCheckpoint
 * @param {number} raise  the raise of a budget, this time
 * @returns {{settings: import("./driver.js").RunSettings, raise: number}}
 */
export function continueSettings(stopReason, done, settings, perCheckpoint, raise) {
  const limit = Math.max(1, Math.floor(settings.budget / perCheckpoint)) * perCheckpoint;
  const halt = stopReason === "halted" ? false : settings.halt;
  if (done < limit) return { settings: { ...settings, halt }, raise };
  return { settings: { ...settings, budget: done + raise, halt }, raise: 2 * raise };
}
