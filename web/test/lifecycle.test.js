import { describe, expect, test } from "vitest";
import { RUN_MOVES } from "../../docs/app/controls.js";
import { controlsOf, initialState, runState, transition } from "../../docs/app/lifecycle.js";

/** @typedef {import("../../docs/app/lifecycle.js").PageState} PageState */
/** @typedef {import("../../docs/app/lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("../../docs/app/lifecycle.js").Effect} Effect */
/** @typedef {import("../../docs/app/lifecycle.js").SurveyPhase} SurveyPhase */
/** @typedef {import("../../docs/app/controls.js").RunState} RunState */
/** @typedef {import("../../docs/app/controls.js").RunEvent} RunEvent */

/** The address shown. @type {import("../../docs/app/store.js").Address} */
const A = { dataset: "d1", metric: "branch_score", gene: "g1", chart: "a+b+c" };
/** Another gene of the same data set and metric. @type {import("../../docs/app/store.js").Address} */
const B = { dataset: "d1", metric: "branch_score", gene: "g2", chart: "" };
/** An address of another data set. @type {import("../../docs/app/store.js").Address} */
const C = { dataset: "d2", metric: "branch_score", gene: "", chart: "" };

const LEG = 3;
/** The phases with a live store entry. @type {SurveyPhase[]} */
const LIVE = ["opening", "running", "stopping", "paused", "finished", "leaving", "saving"];
/** @type {Partial<Record<SurveyPhase, "paused"|"finished">>} */
const STOP = { paused: "paused", keptPaused: "paused", finished: "finished", keptFinished: "finished",
  saving: "paused" };

/**
 * A page state in a phase, at address A with its data held.  A leave or a
 * save goes to B.
 * @param {SurveyPhase} survey @param {Partial<PageState>} [rest]
 * @returns {PageState}
 */
function at(survey, rest = {}) {
  const entry = survey === "none" ? "none" : LIVE.includes(survey) ? "live" : "kept";
  return { device: "ok", data: "held", shown: A, target: survey === "leaving" || survey === "saving" ? B : null,
    survey, leg: LEG, tree: "none", stop: STOP[survey] ?? null, entry, ...rest };
}

/**
 * Send the events in order, and give the last state and all the effects.
 * @param {PageState} state @param {PageEvent[]} events
 */
function play(state, events) {
  /** @type {Effect[]} */
  const effects = [];
  for (const event of events) {
    const step = transition(state, event);
    state = step.state;
    effects.push(...step.effects);
  }
  return { state, effects };
}

/** @type {PageEvent} */ const PRIMARY = { type: "PRIMARY" };
/** @type {PageEvent} */ const RESTART = { type: "RESTART" };
/** @type {PageEvent} */ const SELECT_B = { type: "SELECT", address: B };
/** @type {PageEvent} */ const SHOWN_NONE = { type: "SHOWN", address: B, phase: "none" };
/** @type {PageEvent} */ const PAUSED = { type: "PAUSED", leg: LEG };
/** @type {PageEvent} */ const SAVED = { type: "SAVED", leg: LEG, saved: true };
/** @type {PageEvent} */ const SAVE_FAILED = { type: "SAVE_FAILED", leg: LEG };
/** @type {PageEvent} */ const LEG_FAILED = { type: "LEG_FAILED", leg: LEG };
/** @type {PageEvent} */
const LEFT = { type: "LEG_ENDED", leg: LEG, carried: false, resumable: true, why: "paused" };
/** @type {PageEvent} */
const FINISH = { type: "LEG_ENDED", leg: LEG, carried: true, resumable: true, why: "halted" };
/** @type {PageEvent} */
const END = { type: "LEG_ENDED", leg: LEG, carried: false, resumable: false, why: "other" };

/**
 * Each move of the run table, as the events that make it in each phase
 * where the page makes it today.  A move of the table that ends after an
 * asynchronous step (a save, a show) is a sequence of events.  A kept
 * survey has nothing to save, so a leave applies only to a live one.
 * @type {Record<string, [SurveyPhase, PageEvent[]][]>}
 */
const MOVE_EVENTS = {
  "ready.primary": [["none", [PRIMARY]]],
  "ready.select": [["none", [SELECT_B, SHOWN_NONE]]],
  "running.primary": [["running", [PRIMARY]]],
  "running.leave": [["running", [SELECT_B]]],
  "running.finished": [["running", [FINISH]]],
  "running.ended": [["running", [END]], ["running", [LEG_FAILED]]],
  "stopping.paused": [["stopping", [PAUSED]]],
  "stopping.leave": [["stopping", [SELECT_B]]],
  "stopping.finished": [["stopping", [FINISH]]],
  "stopping.ended": [["stopping", [END]], ["stopping", [LEG_FAILED]]],
  "saving.select": [["leaving", [LEFT, SAVED, SHOWN_NONE]], ["saving", [SAVED, SHOWN_NONE]]],
  "saving.ended": [["leaving", [LEG_FAILED]], ["saving", [SAVE_FAILED]]],
  "paused.primary": [["paused", [PRIMARY]], ["keptPaused", [PRIMARY]]],
  "paused.restart": [["paused", [RESTART]], ["keptPaused", [RESTART]]],
  "paused.select": [["paused", [SELECT_B, LEFT, SAVED, SHOWN_NONE]], ["keptPaused", [SELECT_B, SHOWN_NONE]]],
  "paused.leave": [["paused", [SELECT_B]]],
  "paused.finished": [["paused", [FINISH]]],
  "paused.ended": [["paused", [END]], ["paused", [LEG_FAILED]]],
  "finished.primary": [["finished", [PRIMARY]], ["keptFinished", [PRIMARY]]],
  "finished.restart": [["finished", [RESTART]], ["keptFinished", [RESTART]]],
  "finished.select": [["finished", [SELECT_B, SAVED, SHOWN_NONE]], ["keptFinished", [SELECT_B, SHOWN_NONE]]],
  "ended.primary": [["ended", [PRIMARY]]],
  "ended.select": [["ended", [SELECT_B, SHOWN_NONE]]],
  "readonly.restart": [["readonly", [RESTART]]],
  "readonly.select": [["readonly", [SELECT_B, SHOWN_NONE]]],
};

/** The title of the CHANGES.md entry for the run state that shows while a backend opens. */
const OPENING_LABEL = "Opening... shows while a survey opens on the device";

/**
 * The moves that the machine changes on purpose, by phase and run event:
 * the run state that the machine gives, and the CHANGES.md entry that
 * records the change.
 * @type {Record<string, {to: RunState, change: string}>}
 */
const CHANGED = {
  "none.primary": { to: "opening", change: OPENING_LABEL },
  "paused.restart": { to: "opening", change: OPENING_LABEL },
  "keptPaused.primary": { to: "opening", change: OPENING_LABEL },
  "keptPaused.restart": { to: "opening", change: OPENING_LABEL },
  "finished.restart": { to: "opening", change: OPENING_LABEL },
  "keptFinished.primary": { to: "opening", change: OPENING_LABEL },
  "keptFinished.restart": { to: "opening", change: OPENING_LABEL },
  "ended.primary": { to: "opening", change: OPENING_LABEL },
  "readonly.restart": { to: "opening", change: OPENING_LABEL },
};

/** Each move of the run table as [state, event, next]. */
const moves = /** @type {[RunState, RunEvent, RunState][]} */ (Object.entries(RUN_MOVES).flatMap(([s, m]) =>
  Object.entries(m).map(([e, next]) => [s, e, next])));

describe("the run table", () => {
  test("every move of the run table has a transition that reaches the same run state", () => {
    expect(Object.keys(MOVE_EVENTS).sort()).toEqual(moves.map(([s, e]) => `${s}.${e}`).sort());
    const used = new Set();
    for (const [s, e, next] of moves) {
      for (const [phase, events] of MOVE_EVENTS[`${s}.${e}`]) {
        const start = at(phase);
        expect(runState(start), `${phase} shows as ${s}`).toBe(s);
        const changed = CHANGED[`${phase}.${e}`];
        if (changed) used.add(`${phase}.${e}`);
        expect(runState(play(start, events).state), `${phase} + ${e}`).toBe(changed ? changed.to : next);
        // A changed move still reaches the run state of the table when the backend opens.
        if (changed) {
          const opened = play(start, [...events, { type: "OPENED", leg: LEG + 1 }]).state;
          expect(runState(opened), `${phase} + ${e}, opened`).toBe(next);
        }
      }
    }
    expect([...used].sort()).toEqual(Object.keys(CHANGED).sort());
  });
});

describe("the leg rule", () => {
  /** For each leg-scoped event, a state that takes it. @type {[PageState, Extract<PageEvent, {leg: number}>][]} */
  const cases = [
    [at("opening"), { type: "OPENED", leg: LEG }],
    [at("opening"), { type: "OPEN_FAILED", leg: LEG }],
    [at("opening"), { type: "OPEN_REFUSED", leg: LEG, reason: "another walker count" }],
    [at("running"), { type: "CHECKPOINT", leg: LEG }],
    [at("stopping"), PAUSED],
    [at("running"), FINISH],
    [at("running"), LEG_FAILED],
    [at("saving"), SAVED],
    [at("saving"), SAVE_FAILED],
    [at("running", { tree: "asked" }), { type: "TREE", leg: LEG }],
  ];

  test("a leg-scoped event of another leg changes nothing", () => {
    for (const [state, event] of cases) {
      // The event of the live leg is taken.
      expect(transition(state, event).state, event.type).not.toEqual(state);
      const stale = transition(state, { ...event, leg: state.leg - 1 });
      expect(stale.state, event.type).toBe(state);
      expect(stale.effects, event.type).toEqual([]);
    }
  });
});

describe("events of the reader", () => {
  /** @type {PageEvent[]} */
  const reader = [PRIMARY, RESTART, { type: "SELECT", address: C }, { type: "OPEN_DATA", files: [], key: null },
    { type: "STOP_TREE" }];
  /**
   * Each transient state, with the reason that its notice gives.
   * @type {[string, PageState, "opening"|"saving"|"searching"|"loading"][]}
   */
  const transient = [
    ["opening", at("opening", { tree: "asked" }), "opening"],
    ["leaving", at("leaving", { tree: "asked" }), "saving"],
    ["saving", at("saving", { tree: "asked" }), "saving"],
    ["building", at("keptPaused", { data: "building", target: C, tree: "asked" }), "searching"],
    ["showing", at("keptPaused", { target: B, tree: "asked" }), "searching"],
    ["loading", at("keptPaused", { data: "building", tree: "asked" }), "loading"],
  ];

  test("every reader event in a transient state is dropped with a notice of its reason, except SELECT in leaving", () => {
    for (const [name, state, why] of transient) {
      for (const event of reader) {
        const step = transition(state, event);
        if (name === "leaving" && event.type === "SELECT") {
          expect(step.state.target).toEqual(C);
          continue;
        }
        // The Stop of a tree that is asked for works in each state.
        if (event.type === "STOP_TREE") {
          expect(step.state, name).toEqual({ ...state, tree: "stopped" });
          expect(step.effects, name).toEqual([{ kind: "stopTree" }]);
          continue;
        }
        // The page tells the reader that it did not take the action.
        expect(step.state, `${name} + ${event.type}`).toBe(state);
        expect(step.effects, `${name} + ${event.type}`).toEqual([{ kind: "notice", event: event.type, why }]);
      }
    }
  });

  test("a second SELECT in leaving replaces the target", () => {
    const first = play(at("running"), [SELECT_B]);
    expect(first.state.survey).toBe("leaving");
    expect(first.effects).toEqual([{ kind: "leave" }]);
    const second = transition(first.state, { type: "SELECT", address: C });
    expect(second.state.target).toEqual(C);
    expect(second.effects).toEqual([]);
    // The save ends, and the page goes to the last address.
    const { state, effects } = play(second.state, [LEFT, SAVED]);
    expect(effects).toEqual([{ kind: "saveAndRelease", leg: LEG },
      { kind: "keep", address: A, leg: LEG, phase: "keptPaused" }, { kind: "build", address: C }]);
    expect(state.data).toBe("building");
  });

  test("a load of files carries its files and key to the effect", () => {
    const files = [{ name: "a.fasta", bytes: new Uint8Array(1) }];
    const step = transition(at("none"), { type: "OPEN_DATA", files, key: "primates" });
    expect(step.effects).toEqual([{ kind: "loadData", files, key: "primates" }]);
    expect(step.state.data).toBe("building");
  });

  test("a press during a load is dropped, and the end of the load goes to its address", () => {
    const loading = transition(at("keptPaused"), { type: "OPEN_DATA", files: [], key: null }).state;
    expect(transition(loading, PRIMARY).state).toBe(loading);
    // A load that gives an address goes there.
    const went = transition(loading, { type: "DATA_OPENED", address: C });
    expect(went.state).toMatchObject({ data: "building", target: C });
    expect(went.effects).toEqual([{ kind: "build", address: C }]);
    // A load of the data set that is open goes nowhere, and the controls work again.
    const stayed = transition(loading, { type: "DATA_OPENED", address: null });
    expect(stayed.state).toEqual(at("keptPaused"));
    expect(stayed.effects).toEqual([]);
    // A load during a run leaves the run at the end of the load.
    const live = play(at("running"), [{ type: "OPEN_DATA", files: [], key: null },
      { type: "DATA_OPENED", address: C }]);
    expect(live.state).toMatchObject({ survey: "leaving", target: C, data: "held" });
  });

  test("a lost device takes no press of the primary button or of Restart, and a kept survey still shows", () => {
    const lost = play(at("keptPaused"), [{ type: "DEVICE_LOST" }]).state;
    expect(lost.device).toBe("lost");
    // The buttons are off, so the page gives no notice.
    expect(transition(lost, PRIMARY)).toEqual({ state: lost, effects: [] });
    expect(transition(lost, RESTART)).toEqual({ state: lost, effects: [] });
    expect(transition(lost, SELECT_B).effects).toEqual([{ kind: "show", address: B }]);
  });
});

describe("the races of a leave", () => {
  test("a Stop and then a leave during the finish of a leg saves the survey", () => {
    const { state, effects } = play(initialState(), [
      { type: "OPEN_DATA", files: [], key: null }, { type: "DATA_OPENED", address: A }, { type: "BUILT", address: A },
      { type: "SHOWN", address: A, phase: "none" },
      PRIMARY, { type: "OPENED", leg: 1 }, PRIMARY, SELECT_B,
      { type: "LEG_ENDED", leg: 1, carried: true, resumable: true, why: "budget" }]);
    expect(state.survey).toBe("saving");
    expect(effects).toEqual([{ kind: "loadData", files: [], key: null }, { kind: "build", address: A },
      { kind: "show", address: A }, { kind: "goLive", address: A, leg: 1, restart: true, onKept: false },
      { kind: "open", leg: 1, from: "seed" }, { kind: "run", leg: 1, from: "seed" }, { kind: "askPause" },
      { kind: "leave" }, { kind: "saveAndRelease", leg: 1 }]);
    expect(runState(state)).toBe("saving");
  });

  test("a save keeps the survey at the old address, and then the page goes to the target", () => {
    const same = play(at("saving"), [SAVED]);
    expect(same.effects).toEqual([{ kind: "keep", address: A, leg: LEG, phase: "keptPaused" },
      { kind: "show", address: B }]);
    expect(same.state.survey).toBe("keptPaused");
    const other = play(at("saving", { target: C }), [SAVED]);
    expect(other.effects).toEqual([{ kind: "keep", address: A, leg: LEG, phase: "keptPaused" },
      { kind: "build", address: C }]);
    expect(other.state.data).toBe("building");
    // The show of the target ends the go.
    const shown = play(same.state, [SHOWN_NONE]).state;
    expect(shown).toMatchObject({ shown: B, target: null, survey: "none" });
  });

  test("a SELECT during a save is dropped", () => {
    const state = at("saving");
    expect(transition(state, { type: "SELECT", address: C })).toEqual({ state,
      effects: [{ kind: "notice", event: "SELECT", why: "saving" }] });
  });

  test("a kept survey reopens, and goes live only when the backend opens", () => {
    const opening = transition(at("keptPaused"), PRIMARY);
    expect(opening.state.survey).toBe("opening");
    expect(opening.effects).toEqual([{ kind: "open", leg: LEG + 1, from: "saved" }]);
    const opened = transition(opening.state, { type: "OPENED", leg: LEG + 1 });
    expect(opened.state.survey).toBe("running");
    expect(opened.effects).toEqual([{ kind: "goLive", address: A, leg: LEG + 1, restart: false, onKept: true },
      { kind: "run", leg: LEG + 1, from: "carry" }]);
  });

  test("a refused reopen gives a read-only survey, and its store entry keeps its session", () => {
    const opening = transition(at("keptPaused"), PRIMARY).state;
    const refused = transition(opening, { type: "OPEN_REFUSED", leg: LEG + 1, reason: "another pool capacity" });
    expect(refused.state.survey).toBe("readonly");
    // The entry is kept read-only with the reason.  No effect changes its session.
    expect(refused.effects).toEqual([{ kind: "keepReadonly", address: A, leg: LEG + 1,
      reason: "another pool capacity" }]);
  });

  test("a refused open leaves a kept entry at the address shown", () => {
    const refused = transition(at("opening", { stop: "paused" }),
      { type: "OPEN_REFUSED", leg: LEG, reason: "another walker count" });
    expect(refused.state.entry).toBe("kept");
  });

  test("a failed build during a go shows the old address again", () => {
    const building = play(at("saving", { target: C }), [SAVED]).state;
    const failed = transition(building, { type: "BUILD_FAILED" });
    expect(failed.effects).toEqual([{ kind: "restore", address: A }]);
    expect(failed.state).toMatchObject({ target: null, data: "held", shown: A, survey: "keptPaused" });
  });

  test("a quartet chart search with no usable chart opens the data set under the branch score", () => {
    const Q = { ...C, metric: /** @type {const} */ ("quartet") };
    const fallback = { ...C, metric: /** @type {const} */ ("branch_score") };
    // A first load, with no address shown, and a load from another data set.
    for (const before of [initialState(), at("keptPaused")]) {
      const building = transition(before, { type: "SELECT", address: Q }).state;
      const step = transition(building, { type: "BUILD_FAILED", noChart: true });
      expect(step.effects).toEqual([{ kind: "build", address: fallback }]);
      expect(step.state).toMatchObject({ data: "building", target: fallback, shown: before.shown });
      const shown = play(step.state, [{ type: "BUILT", address: fallback },
        { type: "SHOWN", address: { ...fallback, gene: "g1", chart: "a+b+c" }, phase: "none" }]).state;
      expect(shown).toMatchObject({ data: "held", target: null, shown: { dataset: "d2", metric: "branch_score" } });
    }
    // Another failure of a quartet build, and a failure of a branch-score
    // build, end the go.
    const quartet = transition(initialState(), { type: "SELECT", address: Q }).state;
    expect(transition(quartet, { type: "BUILD_FAILED" }).state).toMatchObject({ data: "empty", target: null });
    const branch = transition(initialState(), { type: "SELECT", address: C }).state;
    expect(transition(branch, { type: "BUILD_FAILED", noChart: true }).state)
      .toMatchObject({ data: "empty", target: null });
    // The quartet metric on the data set shown goes back to the address shown.
    const here = transition(at("none"), { type: "SELECT", address: { ...A, metric: "quartet" } }).state;
    expect(transition(here, { type: "BUILD_FAILED", noChart: true }).effects)
      .toEqual([{ kind: "restore", address: A }]);
  });

  test("a failed show during a go shows the old address again", () => {
    // The show of an address whose data the page holds.
    const held = play(at("keptPaused"), [SELECT_B, { type: "SHOW_FAILED" }]);
    expect(held.effects).toEqual([{ kind: "show", address: B }, { kind: "restore", address: A }]);
    expect(held.state).toEqual(at("keptPaused"));
    // The show that follows a build.
    const built = play(at("keptPaused"), [{ type: "SELECT", address: C }, { type: "BUILT", address: C },
      { type: "SHOW_FAILED" }]);
    expect(built.effects).toEqual([{ kind: "build", address: C }, { kind: "show", address: C },
      { kind: "restore", address: A }]);
    expect(built.state).toEqual(at("keptPaused"));
  });

  test("a device lost during a save ends the survey", () => {
    const { state, effects } = play(at("saving"), [{ type: "DEVICE_LOST" }, SAVE_FAILED]);
    expect(state.survey).toBe("ended");
    expect(state.device).toBe("lost");
    expect(effects).toEqual([{ kind: "keepFailed", address: A, leg: LEG }, { kind: "show", address: B }]);
  });

  test("a device lost during a leave keeps the survey ended and goes to the target", () => {
    const { state, effects } = play(at("leaving"), [{ type: "DEVICE_LOST" }, END,
      { type: "SAVED", leg: LEG, saved: false }]);
    expect(state).toMatchObject({ device: "lost", survey: "ended", stop: null, entry: "kept", target: B });
    expect(effects).toEqual([{ kind: "askTree", leg: LEG, at: "stop" }, { kind: "saveAndRelease", leg: LEG },
      { kind: "keep", address: A, leg: LEG, phase: "ended" }, { kind: "stopTree" }, { kind: "show", address: B }]);
    // The page shows the target, and Illuminate stays off.
    const shown = transition(state, SHOWN_NONE).state;
    expect(shown).toMatchObject({ shown: B, survey: "none", target: null });
    expect(controlsOf(shown).primary.enabled).toBe(false);
  });
});

describe("the ends of a leg", () => {
  test("a failed reopen goes back to the kept phase, and the reader can try again", () => {
    for (const kept of /** @type {const} */ (["keptPaused", "keptFinished"])) {
      const opening = transition(at(kept), PRIMARY).state;
      const failed = transition(opening, { type: "OPEN_FAILED", leg: LEG + 1 });
      expect(failed.state).toEqual(at(kept, { leg: LEG + 1 }));
      expect(failed.effects).toEqual([]);
      expect(transition(failed.state, PRIMARY).effects).toEqual([{ kind: "open", leg: LEG + 2, from: "saved" }]);
    }
  });

  test("a new survey goes in the store when it starts, and a failed open keeps it ended", () => {
    const opening = transition(at("none"), PRIMARY);
    expect(opening.effects).toEqual([{ kind: "goLive", address: A, leg: LEG + 1, restart: true, onKept: false },
      { kind: "open", leg: LEG + 1, from: "seed" }]);
    const failed = transition(opening.state, { type: "OPEN_FAILED", leg: LEG + 1 });
    expect(failed.state).toMatchObject({ survey: "ended", entry: "ended" });
    expect(failed.effects).toEqual([{ kind: "keepFailed", address: A, leg: LEG + 1 }]);
    // An open that does not fail puts no second entry in the store.
    expect(transition(opening.state, { type: "OPENED", leg: LEG + 1 }).effects)
      .toEqual([{ kind: "run", leg: LEG + 1, from: "seed" }]);
  });

  test("a Restart of a live survey puts the new leg in the store when it starts", () => {
    expect(transition(at("paused"), RESTART).effects).toEqual([{ kind: "release" },
      { kind: "goLive", address: A, leg: LEG + 1, restart: true, onKept: false },
      { kind: "open", leg: LEG + 1, from: "seed" }]);
  });

  test("a new survey on a leg that ended or failed on the page is a new entry from the press", () => {
    for (const end of [END, LEG_FAILED]) {
      const ended = play(at("running"), [end]).state;
      expect(ended.entry).toBe("ended");
      const opening = transition(ended, PRIMARY);
      expect(opening.state.entry).toBe("live");
      // The end of a leg asks for its tree, so the press stops it first.
      expect(opening.effects.filter((e) => e.kind !== "stopTree")).toEqual([
        { kind: "goLive", address: A, leg: LEG + 1, restart: true, onKept: false },
        { kind: "open", leg: LEG + 1, from: "seed" }]);
      // A failed open keeps the new entry as failed.
      expect(transition(opening.state, { type: "OPEN_FAILED", leg: LEG + 1 }).effects)
        .toEqual([{ kind: "keepFailed", address: A, leg: LEG + 1 }]);
    }
  });

  test("an address whose kept survey the page refuses is a new entry from the press", () => {
    // The page shows the address with no survey (SHOWN none).
    const shown = play(at("keptPaused"), [SELECT_B, SHOWN_NONE]).state;
    expect(transition(shown, PRIMARY).effects).toEqual([
      { kind: "goLive", address: B, leg: LEG + 1, restart: true, onKept: false },
      { kind: "open", leg: LEG + 1, from: "seed" }]);
  });

  test("a failed go after a leg ended on the page shows that survey again as a kept survey", () => {
    const ended = play(at("running"), [END]).state;
    const back = play(ended, [{ type: "SELECT", address: C }, { type: "BUILD_FAILED" }]).state;
    expect(back.entry).toBe("kept");
    expect(transition(back, PRIMARY).effects).toEqual([{ kind: "open", leg: LEG + 1, from: "seed" }]);
  });

  test("a failed Restart of a kept survey ends the survey shown, and the kept entry stays as it was", () => {
    const opening = transition(at("keptPaused"), RESTART);
    expect(opening.effects).toEqual([{ kind: "open", leg: LEG + 1, from: "seed" }]);
    const failed = transition(opening.state, { type: "OPEN_FAILED", leg: LEG + 1 });
    expect(failed.state.survey).toBe("ended");
    expect(failed.effects).toEqual([]);
    // When the backend opens, the kept entry is replaced by the new survey.
    expect(transition(opening.state, { type: "OPENED", leg: LEG + 1 }).effects).toEqual([
      { kind: "goLive", address: A, leg: LEG + 1, restart: true, onKept: true },
      { kind: "run", leg: LEG + 1, from: "seed" }]);
  });

  test("a failed leg releases its backend and is kept failed at once", () => {
    const { state, effects } = play(at("running"), [LEG_FAILED]);
    expect(state).toMatchObject({ survey: "ended", entry: "ended" });
    expect(effects).toEqual([{ kind: "release" }, { kind: "keepFailed", address: A, leg: LEG }]);
  });

  test("each tree of the live leg is taken, so the newest tree draws", () => {
    const asked = play(at("running"), [{ type: "CHECKPOINT", leg: LEG }, { type: "CHECKPOINT", leg: LEG }]).state;
    const first = transition(asked, { type: "TREE", leg: LEG });
    expect(first.state.tree).toBe("drawn");
    const second = transition(first.state, { type: "TREE", leg: LEG });
    expect(second.state).not.toBe(first.state);
    expect(second.state.tree).toBe("drawn");
    expect(transition(first.state, { type: "TREE", leg: LEG - 1 }).state).toBe(first.state);
  });

  test("a leg that ends and cannot go on releases its backend and is kept ended at once", () => {
    const { state, effects } = play(at("running"), [END]);
    expect(state.survey).toBe("ended");
    expect(effects).toEqual([{ kind: "askTree", leg: LEG, at: "stop" }, { kind: "release" },
      { kind: "keep", address: A, leg: LEG, phase: "ended" }]);
  });

  test("a left leg that ends and cannot go on asks for the tree of its end, and a resumable one does not", () => {
    const ended = play(at("leaving"), [END]);
    expect(ended.state).toMatchObject({ survey: "saving", tree: "asked", stop: null });
    expect(ended.effects).toEqual([{ kind: "askTree", leg: LEG, at: "stop" },
      { kind: "saveAndRelease", leg: LEG }]);
    const left = play(at("leaving"), [LEFT]);
    expect(left.state).toMatchObject({ survey: "saving", tree: "none", stop: "paused" });
    expect(left.effects).toEqual([{ kind: "saveAndRelease", leg: LEG }]);
  });
});

describe("the controls", () => {
  test("a survey that opens shows Opening..., with every control off", () => {
    expect(controlsOf(at("opening"))).toEqual({ primary: { label: "Opening...", enabled: false, animated: true },
      restart: false, restartEnabled: false, download: false, selectors: false });
  });

  test("a load, a build or a show disables the controls, and Restart still shows", () => {
    expect(controlsOf(at("keptPaused")).restartEnabled).toBe(true);
    for (const state of [at("keptPaused", { data: "building", target: C }), at("keptPaused", { target: B }),
      at("keptPaused", { data: "building" })]) {
      expect(controlsOf(state)).toEqual({ primary: { label: "Resume", enabled: false, animated: false },
        restart: true, restartEnabled: false, download: false, selectors: false });
    }
  });

  test("a lost device turns off the primary button and Restart, and the selectors stay on", () => {
    const c = controlsOf(at("keptPaused", { device: "lost" }));
    expect(c.primary.enabled).toBe(false);
    expect(c.restart).toBe(false);
    expect(c.restartEnabled).toBe(false);
    expect(c.selectors).toBe(true);
    expect(c.download).toBe(true);
  });
});
