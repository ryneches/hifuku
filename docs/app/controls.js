// The states of a run on the application page, and the controls of each.
// The page draws its buttons from controlsFor and moves between states with
// nextState, so the rules are in one place and can be tested alone.

/** @typedef {"ready"|"running"|"stopping"|"paused"|"finished"} RunState */
/** @typedef {"primary"|"restart"|"paused"|"finished"|"select"} RunEvent */
/**
 * @typedef {{primary: {label: string, enabled: boolean, animated: boolean},
 *   restart: boolean, download: boolean, selectors: boolean}} Controls
 */

/** @type {Record<RunState, Controls>} */
const CONTROLS = {
  ready: { primary: { label: "Illuminate", enabled: true, animated: false },
    restart: false, download: false, selectors: true },
  running: { primary: { label: "Stop", enabled: true, animated: true },
    restart: false, download: false, selectors: false },
  // A press of Stop asks for a pause, which comes at the next checkpoint.
  stopping: { primary: { label: "Stopping...", enabled: false, animated: true },
    restart: false, download: false, selectors: false },
  paused: { primary: { label: "Resume", enabled: true, animated: false },
    restart: true, download: true, selectors: true },
  finished: { primary: { label: "Restart", enabled: true, animated: false },
    restart: false, download: true, selectors: true },
};

/** @type {Record<RunState, Partial<Record<RunEvent, RunState>>>} */
const NEXT = {
  ready: { primary: "running", select: "ready" },
  running: { primary: "stopping", finished: "finished" },
  stopping: { paused: "paused", finished: "finished" },
  // A run can end during a pause, when the device is lost.
  paused: { primary: "running", restart: "running", select: "ready", finished: "finished" },
  finished: { primary: "running", select: "ready" },
};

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
