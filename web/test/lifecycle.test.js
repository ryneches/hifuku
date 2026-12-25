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
  return { device: "ok", data: "held", shown: A, target: survey === "leaving" || survey === "saving" ? B : null,
    survey, leg: LEG, tree: "none", stop: STOP[survey] ?? null, ...rest };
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
  /** @type {[string, PageState][]} */
  const transient = [
    ["opening", at("opening", { tree: "asked" })],
    ["leaving", at("leaving", { tree: "asked" })],
    ["saving", at("saving", { tree: "asked" })],
    ["building", at("keptPaused", { data: "building", target: C, tree: "asked" })],
    ["showing", at("keptPaused", { target: B, tree: "asked" })],
    ["loading", at("keptPaused", { data: "building", tree: "asked" })],
  ];

  test("every reader event in a transient state is dropped, except SELECT in leaving", () => {
    for (const [name, state] of transient) {
      for (const event of reader) {
        const step = transition(state, event);
        if (name === "leaving" && event.type === "SELECT") {
          expect(step.state.target).toEqual(C);
          continue;
        }
        expect(step.state, `${name} + ${event.type}`).toBe(state);
        expect(step.effects, `${name} + ${event.type}`).toEqual([]);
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
    expect(effects.at(-1)).toEqual({ kind: "build", address: C });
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
    expect(transition(lost, PRIMARY).state).toBe(lost);
    expect(transition(lost, RESTART).state).toBe(lost);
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
    expect(effects.at(-1)).toEqual({ kind: "saveAndRelease", leg: 1 });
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
    expect(transition(state, { type: "SELECT", address: C })).toEqual({ state, effects: [] });
  });

  test("a kept survey reopens, and goes live only when the backend opens", () => {
    const opening = transition(at("keptPaused"), PRIMARY);
    expect(opening.state.survey).toBe("opening");
    expect(opening.effects).toEqual([{ kind: "open", leg: LEG + 1, from: "saved" }]);
    const opened = transition(opening.state, { type: "OPENED", leg: LEG + 1 });
    expect(opened.state.survey).toBe("running");
    expect(opened.effects).toEqual([{ kind: "goLive", address: A, leg: LEG + 1, restart: false },
      { kind: "run", leg: LEG + 1, from: "carry" }]);
  });

  test("a refused reopen gives a read-only survey, and its store entry keeps its session", () => {
    const opening = transition(at("keptPaused"), PRIMARY).state;
    const refused = transition(opening, { type: "OPEN_REFUSED", leg: LEG + 1, reason: "another pool capacity" });
    expect(refused.state.survey).toBe("readonly");
    expect(refused.effects.filter((e) => e.kind === "goLive" || e.kind === "keep" || e.kind === "keepFailed"))
      .toEqual([]);
  });

  test("a failed build during a go shows the old address again", () => {
    const building = play(at("saving", { target: C }), [SAVED]).state;
    const failed = transition(building, { type: "BUILD_FAILED" });
    expect(failed.effects).toEqual([{ kind: "restore", address: A }]);
    expect(failed.state).toMatchObject({ target: null, data: "held", shown: A, survey: "keptPaused" });
  });

  test("a device lost during a save ends the survey", () => {
    const { state, effects } = play(at("saving"), [{ type: "DEVICE_LOST" }, SAVE_FAILED]);
    expect(state.survey).toBe("ended");
    expect(state.device).toBe("lost");
    expect(effects[0]).toEqual({ kind: "keepFailed", address: A, leg: LEG });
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

  test("a failed open from the seed ends the survey, and a kept entry stays as it was", () => {
    for (const start of [at("none"), at("keptPaused")]) {
      const opening = transition(start, start.survey === "none" ? PRIMARY : RESTART).state;
      const failed = transition(opening, { type: "OPEN_FAILED", leg: LEG + 1 });
      expect(failed.state.survey).toBe("ended");
      // keepFailed changes only an entry that is live, so a kept entry stays.
      expect(failed.effects).toEqual([{ kind: "keepFailed", address: A, leg: LEG + 1 }]);
    }
  });

  test("a leg that ends and cannot go on releases its backend and is kept ended at once", () => {
    const { state, effects } = play(at("running"), [END]);
    expect(state.survey).toBe("ended");
    expect(effects).toEqual([{ kind: "askTree", leg: LEG }, { kind: "release" },
      { kind: "keep", address: A, leg: LEG, phase: "ended" }]);
  });
});

describe("the controls", () => {
  test("a survey that opens shows Opening..., with every control off", () => {
    expect(controlsOf(at("opening"))).toEqual({ primary: { label: "Opening...", enabled: false, animated: true },
      restart: false, download: false, selectors: false });
  });

  test("a load, a build or a show turns off the primary button, Restart and the selectors", () => {
    for (const state of [at("keptPaused", { data: "building", target: C }), at("keptPaused", { target: B }),
      at("keptPaused", { data: "building" })]) {
      const c = controlsOf(state);
      expect(c.primary).toEqual({ label: "Resume", enabled: false, animated: false });
      expect(c.restart).toBe(false);
      expect(c.selectors).toBe(false);
    }
  });

  test("a lost device turns off the primary button and Restart, and the selectors stay on", () => {
    const c = controlsOf(at("keptPaused", { device: "lost" }));
    expect(c.primary.enabled).toBe(false);
    expect(c.restart).toBe(false);
    expect(c.selectors).toBe(true);
    expect(c.download).toBe(true);
  });
});
