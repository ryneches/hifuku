// The survey lifecycle of the application page, as a statechart with no DOM
// and no GPU code.  transition gives the next page state and the effects of
// an event.  The effects are plain data: the effect runners do the
// asynchronous work, and they send the result events back to the page.
import { controlsFor } from "./controls.js";

/** @typedef {import("./store.js").Address} Address */
/**
 * The phase of the survey shown.  none: the address has no survey, and
 * Illuminate starts one.  A live survey has a backend: opening (the
 * backend opens for a leg), running, stopping (a pause is asked for),
 * paused, finished (at its halt or its budget), leaving (the leg ends at
 * its next checkpoint boundary) and saving (the page saves the device
 * state and releases the backend).  A kept survey has no backend:
 * keptPaused and keptFinished have a saved state on the host, readonly
 * has a saved state that this device cannot restore, and ended has no
 * saved state.
 * @typedef {"none"|"opening"|"running"|"stopping"|"paused"|"finished"|"leaving"|"saving"|"keptPaused"|"keptFinished"|"readonly"|"ended"} SurveyPhase
 */
/** @typedef {"none"|"keptPaused"|"keptFinished"|"readonly"|"ended"} ShownPhase */
/**
 * The state of the page, in three regions: the device, the data and the
 * survey, with the spanning tree of the elites in the survey region.
 * shown is the address shown.  target is the address that the page goes
 * to, or null.  leg is the id of the live leg, or of the last leg when no
 * leg is live.  stop is where the leg of the survey shown stopped, when the
 * survey can go on from there: at a pause, or at its halt or budget
 * (finished).  It is null when the survey cannot go on, or when it runs.
 * entry is the kind of the store entry at the address shown: none, the
 * live entry of the leg, a kept entry that the page shows, or ended.  An
 * ended entry is the entry of a leg that ended or failed on the page, and
 * that the store keeps.  A new survey from the seed replaces an ended entry
 * with a new entry, as at an address with no survey.  A new survey from the
 * seed on a kept entry goes on in that entry when its backend opens.
 * tree is asked after the page asks for a tree.  Then a request can be
 * under way, but the tree region (tree.js) makes no request in some cases,
 * for example when the survey has too few elites.  prep is the preparation
 * of the last chart search (Prep), or null before the first.
 * @typedef {{device: "ok"|"lost", data: "empty"|"building"|"held", shown: Address|null,
 *   target: Address|null, survey: SurveyPhase, leg: number, tree: "none"|"asked"|"drawn"|"stopped",
 *   stop: "paused"|"finished"|null, entry: "none"|"live"|"kept"|"ended", prep: Prep|null}} PageState
 */
/**
 * A step of the preparation of a data set and metric: read the data files,
 * make the anchor tree of each gene, measure the anchor pairs, place the
 * genes on the candidate charts, and measure the walker count of the gene
 * shown on this GPU (the walker probe).
 * @typedef {"data"|"trees"|"pairs"|"placement"|"probe"} PrepStep
 */
/**
 * The preparation of a chart search, which the view reads from the page
 * state.  Each build of a base framework starts a new preparation.  When
 * the store holds the base framework already, no chart search runs: BUILT
 * then has searched false, and the page holds no preparation (null), so no
 * walker probe runs.  steps are the steps that run, in their order.
 * fallback is true when the quartet chart search found no usable chart, and
 * the steps run again under the branch score.  probe is the phase of the
 * walker probe of the gene shown: waiting (the chart search is under way),
 * running, done, failed, or skipped (the chart search or the show failed,
 * so the probe does not run).  walkers, cached and stated are the result of
 * a probe that is done: the walker count, whether a measurement that the
 * page kept gave it with no timed pass, and whether the run settings state
 * it, in which case it is not a measurement.  reason tells why a probe
 * failed, or why the chart search or the show failed when the failure
 * gives a reason.  While the probe runs, the page takes no action of the
 * reader.
 * @typedef {{steps: PrepStep[], fallback: boolean, probe: "waiting"|"running"|"done"|"failed"|"skipped",
 *   walkers: number|null, cached: boolean, stated: boolean, reason: string|null}} Prep
 */
/** @typedef {{name: string, bytes: Uint8Array}[]} DataFiles */
/**
 * An event of the reader or of an effect runner.  Each event of a leg has
 * the id of that leg.  SHOWN comes from the show runner, with the phase of
 * the survey that it shows at the address, and SHOW_FAILED when it cannot
 * show the address.  DATA_OPENED comes from the
 * load runner when the load ends, with the address of the data set that
 * the page goes to.  Its address is null when the page does not go to an
 * address, for example when the data set is open already.  BUILT has
 * searched true when a chart search made the base framework, and false
 * when the store held it already.  BUILD_FAILED has noChart true when the
 * chart search found no usable chart.  BUILD_FAILED and SHOW_FAILED have
 * the reason of the failure when the go gives one.  PROBED comes from the
 * probe runner with the walker count of the address, cached true when a
 * measurement that the page kept gave it, and stated true when the run
 * settings state it.
 * PROBE_FAILED comes when the probe fails, with the reason.
 * @typedef {{type: "PRIMARY"} | {type: "RESTART"} | {type: "SELECT", address: Address}
 *   | {type: "OPEN_DATA", files: DataFiles, key: string|null} | {type: "DATA_OPENED", address: Address|null}
 *   | {type: "STOP_TREE"} | {type: "OPENED", leg: number} | {type: "OPEN_FAILED", leg: number}
 *   | {type: "OPEN_REFUSED", leg: number, reason: string} | {type: "CHECKPOINT", leg: number}
 *   | {type: "PAUSED", leg: number}
 *   | {type: "LEG_ENDED", leg: number, carried: boolean, resumable: boolean,
 *       why: "paused"|"halted"|"budget"|"other"}
 *   | {type: "LEG_FAILED", leg: number} | {type: "SAVED", leg: number, saved: boolean}
 *   | {type: "SAVE_FAILED", leg: number} | {type: "BUILT", address: Address, searched: boolean}
 *   | {type: "BUILD_FAILED", noChart?: boolean, reason?: string}
 *   | {type: "SHOWN", address: Address, phase: ShownPhase} | {type: "SHOW_FAILED", reason?: string}
 *   | {type: "TREE", leg: number}
 *   | {type: "PROBED", address: Address, walkers: number, cached: boolean, stated?: boolean}
 *   | {type: "PROBE_FAILED", address: Address, reason: string}
 *   | {type: "DEVICE_LOST"}} PageEvent
 */
/**
 * An effect that the page runs after a transition.  goLive puts the live
 * entry of the leg in the store at the address.  When onKept is true, the
 * leg goes on in the kept entry at the address: as a Restart of it when
 * restart is true, else from its saved state.  When onKept is false, a new
 * entry replaces the entry at the address.  keepFailed keeps the live
 * survey at the address as failed.  keepReadonly keeps the kept entry at
 * the address read-only, with the reason.  The runners use the address of
 * the effect, not the address shown, because the page can go to another
 * address before an effect runs.  notice tells the reader that the page
 * did not take an action of the reader, because the page is busy.  why is
 * the reason: a survey opens, a survey saves, a chart search or a go to an
 * address is under way, or the page reads data files.  askTree asks for the
 * spanning tree of the elites of the leg: at a checkpoint, or at a stop (a
 * pause or the end of the leg).  probe measures the walker count of the
 * gene of the address on this GPU, after the chart search and the show of
 * the address.  probing in the reason of a notice means that the walker
 * probe runs.
 * @typedef {{kind: "open", leg: number, from: "seed"|"saved"} | {kind: "run", leg: number, from: "seed"|"carry"}
 *   | {kind: "askPause"} | {kind: "resume"} | {kind: "leave"} | {kind: "saveAndRelease", leg: number}
 *   | {kind: "release"} | {kind: "keep", address: Address, leg: number, phase: "keptPaused"|"keptFinished"|"ended"}
 *   | {kind: "keepFailed", address: Address, leg: number}
 *   | {kind: "keepReadonly", address: Address, leg: number, reason: string}
 *   | {kind: "goLive", address: Address, leg: number, restart: boolean, onKept: boolean}
 *   | {kind: "build", address: Address} | {kind: "show", address: Address} | {kind: "restore", address: Address}
 *   | {kind: "askTree", leg: number, at: "checkpoint"|"stop"} | {kind: "stopTree"}
 *   | {kind: "loadData", files: DataFiles, key: string|null}
 *   | {kind: "notice", event: "PRIMARY"|"RESTART"|"SELECT"|"OPEN_DATA", why: BusyReason}
 *   | {kind: "probe", address: Address}
 * } Effect
 */
/** @typedef {"opening"|"saving"|"searching"|"loading"|"probing"} BusyReason */
/** @typedef {{state: PageState, effects: Effect[]}} Step */
/**
 * A move of a phase on one event type.  It gives null when a guard refuses
 * the event.
 * @template {PageEvent["type"]} T
 * @typedef {(state: PageState, event: Extract<PageEvent, {type: T}>) => Step|null} Move
 */
/** @typedef {{[T in PageEvent["type"]]?: Move<T>}} Moves */

/** The phases that have a backend, or that open one. */
const LIVE = new Set(["opening", "running", "stopping", "paused", "finished", "leaving", "saving"]);
/**
 * The events of the reader that a transient state drops.  The Stop of the
 * tree is not one of them: the page takes it in each state that asks for a
 * tree.
 */
const READER = new Set(["PRIMARY", "RESTART", "SELECT", "OPEN_DATA"]);
/** The events of a leg, which have its id. */
const OF_LEG = new Set(["OPENED", "OPEN_FAILED", "OPEN_REFUSED", "CHECKPOINT", "PAUSED", "LEG_ENDED", "LEG_FAILED",
  "SAVED", "SAVE_FAILED", "TREE"]);

/** @type {Record<SurveyPhase, import("./controls.js").RunState>} */
const RUN_STATE = { none: "ready", opening: "opening", running: "running", stopping: "stopping", paused: "paused",
  finished: "finished", leaving: "saving", saving: "saving", keptPaused: "paused", keptFinished: "finished",
  readonly: "readonly", ended: "ended" };

/**
 * The steps of the preparation of a chart search, in their order.
 * @type {readonly PrepStep[]}
 */
export const PREP_STEPS = Object.freeze(["data", "trees", "pairs", "placement", "probe"]);

/** The reason of a walker probe whose result is for an address that is not the address shown. */
export const PROBE_ADDRESS_CHANGED = "the address shown changed during the walker probe";

/**
 * The state of the page before it holds data.
 * @returns {PageState}
 */
export function initialState() {
  return { device: "ok", data: "empty", shown: null, target: null, survey: "none", leg: 0, tree: "none", stop: null,
    entry: "none", prep: null };
}

/**
 * Whether the walker probe of a chart search runs.
 * @param {PageState} state
 */
const probing = (state) => state.prep?.probe === "running";

/**
 * Whether the survey shown has a backend, or opens one.
 * @param {PageState} state
 */
export function isLive(state) {
  return LIVE.has(state.survey);
}

/**
 * The run state that the controls show for the page state.  A live survey
 * and a kept survey that are paused both show as paused.  The same is true
 * for finished.  A leave and a save both show as saving.
 * @param {PageState} state
 * @returns {import("./controls.js").RunState}
 */
export function runState(state) {
  return RUN_STATE[state.survey];
}

/**
 * The controls of the page state, as controlsFor gives them, with
 * restartEnabled.  restart tells if Restart shows, and restartEnabled tells
 * if it is enabled.  While the page loads or builds data, goes to an
 * address or runs the walker probe, the primary button, Restart, the
 * download and the selectors are disabled.  Restart still shows, so the
 * other buttons do not move.  After
 * a device loss, the primary button is disabled and Restart does not show.
 * Thus each control that is enabled has a move in the page state.
 * @param {PageState} state
 * @returns {import("./controls.js").Controls & {restartEnabled: boolean}}
 */
export function controlsOf(state) {
  const c = { ...controlsFor(runState(state)), restartEnabled: true };
  if (state.data === "building" || state.target !== null || probing(state)) {
    c.primary.enabled = false;
    c.restartEnabled = false;
    c.download = false;
    c.selectors = false;
  }
  if (state.device === "lost") {
    c.primary.enabled = false;
    c.restart = false;
  }
  c.restartEnabled = c.restartEnabled && c.restart;
  return c;
}

/**
 * The next page state and its effects, for an event.  An event of a leg
 * that is not the live leg changes nothing.  A transient state (opening,
 * leaving, saving, a load or a build of data, a go to an address, or the
 * walker probe) drops the events of the reader, but a leave takes a new
 * address.  Each event that a transient
 * state drops gives a notice for the reader.  A lost device drops a press
 * of the primary button and of Restart with no notice, because these
 * buttons are off.  An event that the state does not take gives the same
 * state and no effects.
 * @param {PageState} state
 * @param {PageEvent} event
 * @returns {Step}
 */
export function transition(state, event) {
  const unchanged = { state, effects: [] };
  if ("leg" in event && OF_LEG.has(event.type) && event.leg !== state.leg) return unchanged;
  if (dropped(state, event)) {
    if (state.device === "lost" && (event.type === "PRIMARY" || event.type === "RESTART")) return unchanged;
    const type = /** @type {"PRIMARY"|"RESTART"|"SELECT"|"OPEN_DATA"} */ (event.type);
    return { state, effects: [{ kind: "notice", event: type, why: busyReason(state) }] };
  }
  const move = /** @type {Move<any>|undefined} */ (PHASES[state.survey][event.type] ?? ANY[event.type]);
  return move?.(state, event) ?? unchanged;
}

/**
 * Whether the state drops an event of the reader.
 * @param {PageState} state @param {PageEvent} event
 */
function dropped(state, event) {
  if (!READER.has(event.type)) return false;
  if (state.device === "lost" && (event.type === "PRIMARY" || event.type === "RESTART")) return true;
  if (state.survey === "leaving") return event.type !== "SELECT";
  return state.survey === "opening" || state.survey === "saving" || state.data === "building" ||
    state.target !== null || probing(state);
}

/**
 * Why a transient state is busy.  An open or a save of the survey comes
 * first.  A load of data has no target, and a build or a go has one.  The
 * walker probe runs after the go.
 * @param {PageState} state
 * @returns {BusyReason}
 */
function busyReason(state) {
  if (state.survey === "opening") return "opening";
  if (state.survey === "leaving" || state.survey === "saving") return "saving";
  if (probing(state)) return "probing";
  return state.data === "building" && state.target === null ? "loading" : "searching";
}

/**
 * A step to the state with the change applied, and the effects.
 * @param {PageState} state @param {Partial<PageState>} change @param {Effect[]} effects
 * @returns {Step}
 */
const to = (state, change, effects = []) => ({ state: { ...state, ...change }, effects });

/**
 * The effects that stop the tree when a tree is asked for: the quartet pair
 * distances stop.
 * @param {PageState} state
 * @returns {Effect[]}
 */
const stopTree = (state) => (state.tree === "asked" ? [{ kind: "stopTree" }] : []);

/** The address shown, in a state that has one. @param {PageState} state */
const shownOf = (state) => /** @type {Address} */ (state.shown);

/**
 * Go to an address from a state with no live leg.  An address with the
 * data set and the metric of the address shown is shown at once.
 * Another address first builds its data, which starts a new preparation.
 * The effects come after the effects already given.
 * @param {PageState} state @param {Address} address @param {Effect[]} [before]
 * @returns {Step}
 */
function goTo(state, address, before = []) {
  const effects = [...before, ...stopTree(state)];
  const tree = state.tree === "asked" ? "stopped" : state.tree;
  const held = state.data === "held" && state.shown !== null && state.shown.dataset === address.dataset &&
    state.shown.metric === address.metric;
  if (held) return to(state, { target: address, tree }, [...effects, { kind: "show", address }]);
  return to(state, { target: address, data: "building", tree, prep: newPrep() },
    [...effects, { kind: "build", address }]);
}

/**
 * The preparation of a chart search that starts.
 * @returns {Prep}
 */
const newPrep = () => ({ steps: [...PREP_STEPS], fallback: false, probe: "waiting", walkers: null, cached: false,
  stated: false, reason: null });

/**
 * Whether two addresses are the same.
 * @param {Address|null} a @param {Address} b
 */
const same = (a, b) => a !== null && a.dataset === b.dataset && a.metric === b.metric && a.gene === b.gene &&
  a.chart === b.chart;

/**
 * A move on a selection of an address.
 * @typedef {(state: PageState, event: {address: Address}) => Step|null} ToAddress
 */

/** @type {ToAddress} */
const select = (state, event) => (state.target === null ? goTo(state, event.address) : null);

/** @type {ToAddress} */
const leave = (state, event) => to(state, { survey: "leaving", target: event.address,
  tree: state.tree === "asked" ? "stopped" : state.tree }, [...stopTree(state), { kind: "leave" }]);

/**
 * Open a backend for a new leg from the seed.  A live leg ends first, and
 * its backend is released.  A new survey, or a new leg in place of a live
 * or an ended one, goes in the store at once as a new entry.  A kept survey
 * that the page shows stays in the store as it is until the backend opens,
 * so a failed open does not delete it.
 * @param {PageState} state
 * @returns {Step}
 */
function fromSeed(state) {
  const leg = state.leg + 1;
  /** @type {Effect[]} */
  const release = LIVE.has(state.survey) ? [{ kind: "release" }] : [];
  /** @type {Effect[]} */
  const live = state.entry === "kept" ? []
    : [{ kind: "goLive", address: shownOf(state), leg, restart: true, onKept: false }];
  return to(state, { survey: "opening", leg, tree: "none", stop: null, entry: live.length ? "live" : state.entry },
    [...stopTree(state), ...release, ...live, { kind: "open", leg, from: "seed" }]);
}

/** @type {Move<"PRIMARY">} */
const illuminate = (state) => (state.shown === null ? null : fromSeed(state));

/** @type {Move<"PRIMARY">} */
const reopen = (state) => {
  const leg = state.leg + 1;
  return to(state, { survey: "opening", leg, tree: "none" },
    [...stopTree(state), { kind: "open", leg, from: "saved" }]);
};

/** @type {Move<"CHECKPOINT">} */
const checkpoint = (state, event) => to(state, { tree: "asked" },
  [{ kind: "askTree", leg: event.leg, at: "checkpoint" }]);

/**
 * The end of a leg that is not left.  A leg that can be carried on is
 * finished, and its backend stays.  Another leg ends: its backend is
 * released, and the survey is kept ended.
 * @type {Move<"LEG_ENDED">}
 */
const legEnded = (state, event) => {
  /** @type {Effect[]} */
  const ask = [{ kind: "askTree", leg: event.leg, at: "stop" }];
  if (event.carried) return to(state, { survey: "finished", stop: "finished", tree: "asked" }, ask);
  return to(state, { survey: "ended", stop: null, tree: "asked", entry: "ended" },
    [...ask, { kind: "release" }, { kind: "keep", address: shownOf(state), leg: event.leg, phase: "ended" }]);
};

/**
 * The failure of a live leg: its backend is released, and the survey is
 * kept as failed.
 * @param {PageState} state @param {{leg: number}} event
 * @returns {Step}
 */
const legFailed = (state, event) => to(state, { survey: "ended", stop: null, entry: "ended" },
  [{ kind: "release" }, { kind: "keepFailed", address: shownOf(state), leg: event.leg }]);

/**
 * A step, and then the go to the target, when there is one.
 * @param {Step} step
 * @returns {Step}
 */
const thenGo = (step) => (step.state.target === null ? step : goTo(step.state, step.state.target, step.effects));

/** @type {Record<SurveyPhase, Moves>} */
const PHASES = {
  none: { PRIMARY: illuminate, SELECT: select },
  opening: {
    // A kept survey goes live in the store only when its backend opens.
    OPENED: (state, event) => to(state, { survey: "running", stop: null, entry: "live" }, [
      ...(state.entry === "live" ? []
        : [{ kind: /** @type {const} */ ("goLive"), address: shownOf(state), leg: event.leg,
          restart: state.stop === null, onKept: true }]),
      { kind: "run", leg: event.leg, from: state.stop === null ? "seed" : "carry" }]),
    // A reopen that fails goes back to the kept phase, with the store
    // entry as it was, so the reader can try again.  An open from the seed
    // that fails ends the survey, and a live entry is kept as failed.  A
    // kept entry stays as it was.
    OPEN_FAILED: (state, event) => (state.stop !== null
      ? to(state, { survey: state.stop === "paused" ? "keptPaused" : "keptFinished" })
      : state.entry === "live"
        ? to(state, { survey: "ended", entry: "ended" }, [{ kind: "keepFailed", address: shownOf(state), leg: event.leg }])
        : to(state, { survey: "ended" })),
    OPEN_REFUSED: (state, event) => to(state, { survey: "readonly", stop: null, entry: "kept" },
      [{ kind: "keepReadonly", address: shownOf(state), leg: event.leg, reason: event.reason }]),
  },
  running: {
    PRIMARY: (state) => to(state, { survey: "stopping" }, [{ kind: "askPause" }]),
    SELECT: leave, CHECKPOINT: checkpoint, LEG_ENDED: legEnded, LEG_FAILED: legFailed,
  },
  stopping: {
    PAUSED: (state, event) => to(state, { survey: "paused", stop: "paused", tree: "asked" },
      [{ kind: "askTree", leg: event.leg, at: "stop" }]),
    SELECT: leave, CHECKPOINT: checkpoint, LEG_ENDED: legEnded, LEG_FAILED: legFailed,
  },
  paused: {
    PRIMARY: (state) => to(state, { survey: "running", stop: null, tree: "none" },
      [...stopTree(state), { kind: "resume" }]),
    RESTART: fromSeed, SELECT: leave, LEG_ENDED: legEnded, LEG_FAILED: legFailed,
  },
  finished: {
    // Continue runs a new leg on the backend that the survey holds.
    PRIMARY: (state) => {
      const leg = state.leg + 1;
      return to(state, { survey: "running", leg, stop: null, tree: "none" },
        [...stopTree(state), { kind: "run", leg, from: "carry" }]);
    },
    RESTART: fromSeed,
    SELECT: (state, event) => to(state, { survey: "saving", target: event.address,
      tree: state.tree === "asked" ? "stopped" : state.tree },
    [...stopTree(state), { kind: "saveAndRelease", leg: state.leg }]),
  },
  leaving: {
    SELECT: (state, event) => to(state, { target: event.address }),
    CHECKPOINT: checkpoint,
    // A leg that can go on stopped at a pause, its halt or its budget.  The
    // guard on why keeps stop null if the two fields disagree.
    // A leg that cannot go on has no saved state, and the page keeps the
    // result of its end, so the page asks for the tree of that result.
    LEG_ENDED: (state, event) => to(state, { survey: "saving",
      stop: !event.resumable || event.why === "other" ? null : event.why === "paused" ? "paused" : "finished",
      ...(event.resumable ? {} : { tree: /** @type {const} */ ("asked") }) },
    [...(event.resumable ? [] : [{ kind: /** @type {const} */ ("askTree"), leg: event.leg, at: /** @type {const} */ ("stop") }]),
      { kind: "saveAndRelease", leg: event.leg }]),
    LEG_FAILED: (state, event) => thenGo(legFailed(state, event)),
  },
  saving: {
    SAVED: (state, event) => {
      /** @type {"keptPaused"|"keptFinished"|"ended"} */
      const phase = !event.saved || state.stop === null ? "ended" : state.stop === "paused" ? "keptPaused"
        : "keptFinished";
      return thenGo(to(state, { survey: phase, stop: phase === "ended" ? null : state.stop, entry: "kept" },
        [{ kind: "keep", address: shownOf(state), leg: event.leg, phase }]));
    },
    SAVE_FAILED: (state, event) => thenGo(to(state, { survey: "ended", stop: null, entry: "kept" },
      [{ kind: "keepFailed", address: shownOf(state), leg: event.leg }])),
  },
  keptPaused: { PRIMARY: reopen, RESTART: fromSeed, SELECT: select },
  keptFinished: { PRIMARY: reopen, RESTART: fromSeed, SELECT: select },
  readonly: { RESTART: fromSeed, SELECT: select },
  ended: { PRIMARY: illuminate, SELECT: select },
};

/**
 * The end of a load of data files.  The data region goes back to its state
 * before the load.  When the load gives an address, the page then takes it
 * as a selection of that address.
 * @type {Move<"DATA_OPENED">}
 */
const dataOpened = (state, event) => {
  if (state.data !== "building" || state.target !== null) return null;
  const loaded = to(state, { data: state.shown === null ? "empty" : "held" });
  if (event.address === null) return loaded;
  const move = /** @type {ToAddress|undefined} */ (PHASES[state.survey].SELECT);
  return move?.(loaded.state, { address: event.address }) ?? loaded;
};

/**
 * The end of a go that failed in its build or its show.  The data region
 * goes back to its state before the go, and the address shown before
 * shows again.  The page shows its survey again from the store, so an
 * ended entry is then a kept entry that the page shows.  The walker probe
 * of a failed chart search does not run, and its preparation keeps the
 * reason of the failure, when the go gives one.
 * @param {PageState} state @param {string} [reason]
 * @returns {Step}
 */
const goBack = (state, reason) => to(state, { data: state.shown === null ? "empty" : "held", target: null,
  entry: state.entry === "ended" ? "kept" : state.entry,
  prep: state.prep?.probe === "waiting" ? { ...state.prep, probe: "skipped", reason: reason ?? null } : state.prep },
state.shown === null ? [] : [{ kind: "restore", address: state.shown }]);

/**
 * The end of a build that failed.  When the quartet chart search finds no
 * usable chart for a data set that the page does not show, the page goes
 * to the data set under the branch score in its place.  Thus an example
 * that the quartet metric cannot chart still opens.  The preparation then
 * marks that its steps run again, and its walker probe waits for the
 * chart search under the branch score.  Another failed build
 * ends the go (goBack).  On the data set shown, goBack shows the address
 * shown again, which is under the branch score.
 * @type {Move<"BUILD_FAILED">}
 */
const buildFailed = (state, event) => {
  const target = state.target;
  if (state.data !== "building" || target === null) return null;
  if (event.noChart && target.metric === "quartet" && state.shown?.dataset !== target.dataset) {
    /** @type {Address} */
    const address = { dataset: target.dataset, metric: "branch_score", gene: "", chart: "" };
    return to(state, { target: address, prep: { ...newPrep(), fallback: true } }, [{ kind: "build", address }]);
  }
  return goBack(state, event.reason);
};

/**
 * The show of an address at the end of a go.  After a chart search, the
 * show starts the walker probe of the gene shown.
 * @type {Move<"SHOWN">}
 */
const shown = (state, event) => {
  if (state.target === null || state.data !== "held" || LIVE.has(state.survey) ||
    event.address.dataset !== state.target.dataset || event.address.metric !== state.target.metric) return null;
  /** @type {Partial<PageState>} */
  const change = { shown: event.address, target: null, survey: event.phase, stop: STOP_OF[event.phase],
    tree: "none", entry: event.phase === "none" ? "none" : "kept" };
  if (state.prep?.probe !== "waiting") return to(state, change);
  return to(state, { ...change, prep: { ...state.prep, probe: "running" } },
    [{ kind: "probe", address: event.address }]);
};

/**
 * The end of the walker probe of the address shown.  A result with no
 * probe under way changes nothing.  A result of another address ends the
 * probe as failed, so that the page does not stay busy.
 * @param {PageState} state @param {Address} address @param {Partial<Prep>} result
 * @returns {Step|null}
 */
const probed = (state, address, result) => (state.prep?.probe !== "running" ? null
  : to(state, { prep: { ...state.prep,
    ...(same(state.shown, address) ? result : { probe: "failed", reason: PROBE_ADDRESS_CHANGED }) } }));

/** @type {Record<ShownPhase, PageState["stop"]>} */
const STOP_OF = { none: null, keptPaused: "paused", keptFinished: "finished", readonly: null, ended: null };

/** The moves that do not depend on the phase. @type {Moves} */
const ANY = {
  DEVICE_LOST: (state) => (state.device === "lost" ? null : to(state, { device: "lost" })),
  // A load holds the data region until DATA_OPENED.  A build has a target,
  // and a load has none.
  OPEN_DATA: (state, event) => to(state, { data: "building" },
    [{ kind: "loadData", files: event.files, key: event.key }]),
  DATA_OPENED: dataOpened,
  // A go to a data set and metric whose base framework the store holds
  // runs no chart search, so the page holds no preparation for it.
  BUILT: (state, event) => (state.data !== "building" || state.target === null ? null
    : to(state, { data: "held", target: event.address, ...(event.searched ? {} : { prep: null }) },
      [{ kind: "show", address: event.address }])),
  BUILD_FAILED: buildFailed,
  // The address of a show can differ from the target in its gene and
  // chart, because the page makes the target whole, but not in its data set
  // or metric.
  SHOWN: shown,
  PROBED: (state, event) => probed(state, event.address,
    { probe: "done", walkers: event.walkers, cached: event.cached, stated: event.stated ?? false }),
  PROBE_FAILED: (state, event) => probed(state, event.address, { probe: "failed", reason: event.reason }),
  SHOW_FAILED: (state, event) => (state.target === null || state.data !== "held" || LIVE.has(state.survey) ? null
    : goBack(state, event.reason)),
  // The tree worker answers in the order of the requests, so each reply of
  // the live leg is the newest.
  TREE: (state) => (state.tree === "asked" || state.tree === "drawn" ? to(state, { tree: "drawn" }) : null),
  STOP_TREE: (state) => (state.tree === "asked" ? to(state, { tree: "stopped" }, [{ kind: "stopTree" }]) : null),
};
