// The leg runner (docs/app/runner.js), driven by the page statechart through
// the dispatch of the page, with stub backends and no device.
import { afterEach, describe, expect, test, vi } from "vitest";
import { runSurvey } from "../../docs/app/driver.js";
import { createPage } from "../../docs/app/page.js";
import { createRunner } from "../../docs/app/runner.js";
import { Session } from "../../docs/app/session.js";
import { liveEntry, SurveyStore } from "../../docs/app/store.js";
import { fakeClock } from "./fake-clock.js";
import { FAKE_FW, FAKE_TASK, stubOpener } from "./stub-backend.js";

/** @typedef {import("../../docs/app/lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("../../docs/app/lifecycle.js").ShownPhase} ShownPhase */
/** @typedef {{readonly state: import("../../docs/app/lifecycle.js").PageState, dispatch(e: PageEvent): void}} Page */

/** @type {import("../../docs/app/store.js").Address} */
const A = { dataset: "d1", metric: "branch_score", gene: "g1", chart: "a+b+c" };
/** @type {import("../../docs/app/store.js").Address} */
const B = { dataset: "d1", metric: "branch_score", gene: "g2", chart: "a+b+c" };

/** The kinds of effect that the leg runner does not run.  Their runners do nothing here. */
const OTHERS = ["keep", "keepFailed", "keepReadonly", "goLive", "build", "show", "restore", "askTree", "stopTree",
  "loadData", "notice"];

/**
 * Wait until a check holds, one task at a time.
 * @param {() => boolean} check
 */
async function until(check) {
  for (let k = 0; k < 2000; k++) {
    if (check()) return;
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  throw new Error("the check did not hold in time");
}

/**
 * A page whose leg effects go to a leg runner with a stub opener.  events
 * holds each event that the runner sends, and results each result that it
 * gives the view.  onCheckpoint runs at each checkpoint, with the page.
 * A run that carries a survey on fails when failCarry is true, and each
 * run fails while fail.run is true, which starts as failRun.  lost
 * resolves when the device is lost.  The view throws after it records a
 * result whose kind is in throwOn.
 * With a store, the runners of goLive and keepFailed change its entries as
 * the page does, and each new entry has a framework of its own.  With
 * probe, the walker probe of the address shown, the probe effect goes to
 * the runner; without it, the probe effect does nothing, and showA sends
 * the probe's result.
 * @param {{onCheckpoint?: (cp: any, page: Page) => void, failCarry?: boolean, failRun?: boolean,
 *   kept?: any, lost?: Promise<string>, store?: SurveyStore, throwOn?: string[],
 *   probe?: import("../../docs/app/runner.js").RunnerDeps["probe"]}} [options]
 */
function setup({ onCheckpoint, failCarry = false, failRun = false, kept = null, lost, store, throwOn = [],
  probe } = {}) {
  const opener = stubOpener();
  /** @type {any[]} */
  const events = [];
  /** @type {any[]} */
  const results = [];
  const fail = { run: failRun };
  const legs = createRunner({
    open: (task, saved) => opener.open(task, saved),
    runSurvey: (b, fw, options) => (fail.run || (failCarry && options?.from)
      ? Promise.reject(new Error("the run failed")) : runSurvey(b, fw, { ...options, clock: fakeClock() })),
    framework: () => FAKE_FW,
    task: () => FAKE_TASK,
    kept: () => kept,
    lost,
    probe,
    onCheckpoint: (cp) => {
      onCheckpoint?.(cp, page);
      return true;
    },
    onResult: (result) => {
      results.push(result);
      if (throwOn.includes(result.kind)) throw new Error(`the view failed on ${result.kind}`);
    },
  });
  let made = 0;
  /** The runners of the store entries, as the page has them.  @type {Record<string, (effect: any) => void>} */
  const entries = store ? {
    goLive: (/** @type {any} */ effect) => {
      made += 1;
      store.put(liveEntry(effect, store.get(effect.address), { address: effect.address,
        framework: { framework_digest: `f${made}` }, session: new Session(), runSettings: { budget: 1, tau: 0.5,
          halt: false }, raise: 1 }));
    },
    keepFailed: (/** @type {any} */ effect) => {
      const live = store.get(effect.address);
      if (live?.state === "running") store.put({ ...live, result: null, saved: null, state: "ended" });
    },
  } : {};
  /**
   * The runner of a leg effect, with each event that it sends written in events.
   * @param {(effect: any, dispatch: (e: PageEvent) => void) => any} run
   */
  const recorded = (run) => (/** @type {any} */ effect, /** @type {(e: PageEvent) => void} */ dispatch) =>
    run(effect, (e) => { events.push(e); dispatch(e); });
  const runners = /** @type {import("../../docs/app/page.js").Runners} */ ({
    ...Object.fromEntries(OTHERS.map((kind) => [kind, () => {}])),
    ...entries,
    ...Object.fromEntries(["open", "run", "askPause", "resume", "leave", "saveAndRelease", "release"].map((kind) =>
      [kind, recorded(/** @type {any} */ (legs)[kind])])),
    probe: probe ? recorded(legs.probe) : () => {},
  });
  /** @type {Page} */
  const page = createPage(runners, () => {});
  return { opener, events, results, legs, page, fail };
}

/**
 * Send the events of a load of data that shows address A with its data
 * held, and a survey in a phase.  The walker probe of the load then runs.
 * @param {Page} page @param {ShownPhase} [phase]
 */
function loadA(page, phase = "none") {
  page.dispatch({ type: "OPEN_DATA", files: [], key: null });
  page.dispatch({ type: "DATA_OPENED", address: A });
  page.dispatch({ type: "BUILT", address: A, searched: true });
  page.dispatch({ type: "SHOWN", address: A, phase });
}

/**
 * Send the events that show address A with its data held, and a survey in
 * a phase, with the result of the walker probe of the load.
 * @param {Page} page @param {ShownPhase} [phase]
 */
function showA(page, phase = "none") {
  loadA(page, phase);
  page.dispatch({ type: "PROBED", address: A, walkers: 64, cached: false });
}

/** Each event as its type and its leg. @param {any[]} events */
const named = (events) => events.map((e) => `${e.type}:${e.leg}`);

describe("the leg runner", () => {
  afterEach(() => { vi.restoreAllMocks(); });

  test("a leg opens, runs to its pause and resumes, and each event carries its leg", async () => {
    let stopped = false;
    const { events, results, page } = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 2 && !stopped) {
        stopped = true;
        page.dispatch({ type: "PRIMARY" });
      }
    } });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "paused");
    expect(results.map((r) => r.kind)).toEqual(["opened", "paused"]);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "finished");
    const first = named(events);
    expect(first[0]).toBe("OPENED:1");
    expect(first).toContain("PAUSED:1");
    expect(first.at(-1)).toBe("LEG_ENDED:1");
    expect(first.every((e) => e.endsWith(":1"))).toBe(true);
    // Continue runs a new leg on the backend that the survey holds.
    page.dispatch({ type: "PRIMARY" });
    await until(() => events.length > first.length && events.at(-1).type === "LEG_ENDED");
    expect(named(events.slice(first.length)).every((e) => e.endsWith(":2"))).toBe(true);
    expect(page.state.leg).toBe(2);
  });

  test("a leave ends the leg at the next boundary and saveAndRelease gives SAVED with the saved state", async () => {
    const { opener, events, legs, page } = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 2) page.dispatch({ type: "SELECT", address: B });
    } });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "keptPaused");
    expect(events.find((e) => e.type === "LEG_ENDED")).toMatchObject({ leg: 1, resumable: true, why: "paused" });
    expect(events.at(-1)).toEqual({ type: "SAVED", leg: 1, saved: true });
    // The keep runner read the outcome during the dispatch of SAVED.  The
    // go then takes it as the survey left.
    expect(legs.outcome).toBe(null);
    const left = legs.takeLeft();
    expect(left?.saved).toEqual({ header: {} });
    expect(left?.result.history.length).toBe(3);
    expect(legs.takeLeft()).toBe(null);
    expect(opener.released).toEqual(opener.opened);
    expect(legs.backend).toBe(null);
  });

  test("a backend that opens for a leg that is no longer live is released and not kept", async () => {
    const { opener, legs } = setup();
    /** @type {PageEvent[]} */
    const events = [];
    const dispatch = (/** @type {PageEvent} */ e) => { events.push(e); };
    opener.how.open = "hold";
    const late = legs.open({ kind: "open", leg: 1, from: "seed" }, dispatch);
    await until(() => opener.held.length === 1);
    opener.how.open = "resolve";
    await legs.open({ kind: "open", leg: 2, from: "seed" }, dispatch);
    const live = legs.backend;
    opener.held[0].give();
    await late;
    expect(opener.opened.length).toBe(2);
    expect(opener.released).toEqual([opener.opened[1]]);
    expect(legs.backend).toBe(live);
    expect(events).toEqual([{ type: "OPENED", leg: 2 }, { type: "OPEN_FAILED", leg: 1 }]);
  });

  test("a save that fails with a device loss gives SAVE_FAILED", async () => {
    const { opener, events, results, legs, page } = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 2) page.dispatch({ type: "SELECT", address: B });
    } });
    opener.how.save = "lost";
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "ended");
    expect(events.at(-1)).toEqual({ type: "SAVE_FAILED", leg: 1 });
    expect(results.at(-1)).toMatchObject({ kind: "failed", step: "save" });
    expect(opener.released).toEqual(opener.opened);
    expect(legs.backend).toBe(null);
  });

  test("a result of an old leg that comes after a new leg starts is dropped by the page statechart", async () => {
    // Each leg pauses at its first checkpoint.
    const { events, page } = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 1) page.dispatch({ type: "PRIMARY" });
    } });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "paused");
    // Restart releases the paused leg, whose driver then ends, and opens a new leg.
    page.dispatch({ type: "RESTART" });
    await until(() => page.state.survey === "paused" && page.state.leg === 2);
    const old = events.find((e) => e.type === "LEG_ENDED");
    expect(old).toMatchObject({ leg: 1, carried: false });
    // The page statechart would end the running survey on this event of
    // its own leg.
    const before = page.state;
    page.dispatch(old);
    expect(page.state).toBe(before);
  });

  test("a carried run that fails gives LEG_FAILED", async () => {
    const { events, results, page } = setup({ failCarry: true });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "finished");
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "ended");
    expect(events.at(-1)).toEqual({ type: "LEG_FAILED", leg: 2 });
    expect(results.at(-1)).toMatchObject({ kind: "failed", step: "run" });
  });

  test("a reopen that the device refuses gives OPEN_REFUSED with the reason", async () => {
    const { opener, events, page } = setup({ kept: { result: { carry: {} }, saved: { header: {} } } });
    opener.how.reopen = "refuse";
    showA(page, "keptPaused");
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "readonly");
    expect(events).toEqual([{ type: "OPEN_REFUSED", leg: 1, reason: "another walker count" }]);
  });

  test("an open that does not settle after a device loss gives OPEN_FAILED", async () => {
    /** @type {(message: string) => void} */
    let lose = () => {};
    const { opener, events, results, page } = setup({ lost: new Promise((resolve) => { lose = resolve; }) });
    opener.how.open = "hold";
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => opener.held.length === 1);
    lose("destroyed");
    await until(() => page.state.survey === "ended");
    expect(events).toEqual([{ type: "OPEN_FAILED", leg: 1 }]);
    expect(results.at(-1)).toMatchObject({ kind: "failed", step: "open" });
    expect(String(results.at(-1).error)).toContain("the GPU was lost (destroyed)");
  });

  test("a save that does not settle after a device loss gives SAVE_FAILED", async () => {
    /** @type {(message: string) => void} */
    let lose = () => {};
    const { opener, events, legs, page } = setup({ lost: new Promise((resolve) => { lose = resolve; }),
      onCheckpoint: (cp, page) => {
        if (cp.index === 2) page.dispatch({ type: "SELECT", address: B });
      } });
    opener.how.save = "hold";
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => opener.held.length === 1);
    lose("destroyed");
    await until(() => events.at(-1)?.type === "SAVE_FAILED");
    expect(events.at(-1)).toEqual({ type: "SAVE_FAILED", leg: 1 });
    expect(opener.released).toEqual(opener.opened);
    expect(legs.backend).toBe(null);
  });

  test("a leg that ends takes no pause, and its released outcome is cleared", async () => {
    const { legs, page } = setup({ failRun: true });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "ended");
    await until(() => legs.outcome === null);
    // A pause asked of a leg that has ended changes nothing.
    legs.askPause();
    legs.resume();
    legs.leave();
    expect(page.state.survey).toBe("ended");
  });

  test("a view that throws on a result does not stop OPENED or LEG_ENDED", async () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => {});
    const { events, page } = setup({ throwOn: ["opened", "ended"] });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "finished");
    const sent = named(events);
    expect(sent[0]).toBe("OPENED:1");
    expect(sent.at(-1)).toBe("LEG_ENDED:1");
    expect(sent.filter((e) => e === "OPENED:1" || e === "LEG_ENDED:1")).toHaveLength(2);
    // The page writes each error of a runner to the console.
    expect(errors).toHaveBeenCalledTimes(2);
  });

  test("a view that throws on a failure does not stop OPEN_FAILED, LEG_FAILED or SAVE_FAILED", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const open = setup({ throwOn: ["failed"] });
    open.opener.how.open = "reject";
    showA(open.page);
    open.page.dispatch({ type: "PRIMARY" });
    await until(() => open.page.state.survey === "ended");
    expect(open.events).toEqual([{ type: "OPEN_FAILED", leg: 1 }]);
    const run = setup({ throwOn: ["failed"], failRun: true });
    showA(run.page);
    run.page.dispatch({ type: "PRIMARY" });
    await until(() => run.page.state.survey === "ended");
    expect(named(run.events)).toEqual(["OPENED:1", "LEG_FAILED:1"]);
    const save = setup({ throwOn: ["failed"], onCheckpoint: (cp, page) => {
      if (cp.index === 2) page.dispatch({ type: "SELECT", address: B });
    } });
    save.opener.how.save = "reject";
    showA(save.page);
    save.page.dispatch({ type: "PRIMARY" });
    await until(() => save.page.state.survey === "ended");
    expect(save.events.filter((e) => e.type === "SAVE_FAILED")).toEqual([{ type: "SAVE_FAILED", leg: 1 }]);
    expect(save.events.at(-1)).toEqual({ type: "SAVE_FAILED", leg: 1 });
  });

  test("a backend release that throws does not stop SAVED or the next open", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const left = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 2) page.dispatch({ type: "SELECT", address: B });
    } });
    left.opener.fault.release = true;
    showA(left.page);
    left.page.dispatch({ type: "PRIMARY" });
    await until(() => left.page.state.survey === "keptPaused");
    expect(left.events.at(-1)).toEqual({ type: "SAVED", leg: 1, saved: true });
    expect(left.opener.released).toEqual(left.opener.opened);
    // A Restart releases the paused leg, and the release throws.  The new
    // leg opens all the same.
    const restarted = setup({ onCheckpoint: (cp, page) => {
      if (cp.index === 1) page.dispatch({ type: "PRIMARY" });
    } });
    showA(restarted.page);
    restarted.page.dispatch({ type: "PRIMARY" });
    await until(() => restarted.page.state.survey === "paused");
    restarted.opener.fault.release = true;
    restarted.page.dispatch({ type: "RESTART" });
    await until(() => restarted.page.state.survey === "paused" && restarted.page.state.leg === 2);
    expect(named(restarted.events)).toContain("OPENED:2");
    expect(restarted.opener.released).toEqual([restarted.opener.opened[0]]);
  });

  test("a new survey on a leg that ended on the page is a new running entry while it opens", async () => {
    const store = new SurveyStore();
    const { opener, page, fail } = setup({ failRun: true, store });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    await until(() => page.state.survey === "ended");
    expect(store.get(A)).toMatchObject({ frameworkDigest: "f1", state: "ended" });
    // Illuminate again: the open waits, and the Surveys tool lists a new
    // running survey with a new framework.
    fail.run = false;
    opener.how.open = "hold";
    page.dispatch({ type: "PRIMARY" });
    await until(() => opener.held.length === 1);
    expect(page.state.survey).toBe("opening");
    expect(store.get(A)).toMatchObject({ frameworkDigest: "f2", state: "running", result: null, task: null });
    // A failed open keeps the new survey as failed.
    opener.held[0].fail(new Error("the open failed"));
    await until(() => page.state.survey === "ended");
    expect(store.get(A)).toMatchObject({ frameworkDigest: "f2", state: "ended" });
  });
});

describe("the walker probe runner", () => {
  test("a probe of the gene shown gives PROBED with its walker count and whether it was cached", async () => {
    /** @type {import("../../docs/app/store.js").Address[]} */
    const probed = [];
    const { events, page } = setup({ probe: async (address) => {
      probed.push(address);
      return { walkers: 128, cached: true };
    } });
    loadA(page);
    await until(() => page.state.prep?.probe === "done");
    expect(probed).toEqual([A]);
    expect(events).toEqual([{ type: "PROBED", address: A, walkers: 128, cached: true, stated: false }]);
    expect(page.state.prep).toMatchObject({ walkers: 128, cached: true });
  });

  test("a probe failure gives PROBE_FAILED with the reason and leaves the page usable", async () => {
    for (const probe of [async () => { throw new Error("no buffers"); }, () => { throw new Error("no buffers"); }]) {
      const { events, page } = setup({ probe: /** @type {any} */ (probe) });
      loadA(page);
      await until(() => page.state.prep?.probe === "failed");
      expect(events).toEqual([{ type: "PROBE_FAILED", address: A, reason: "no buffers" }]);
      page.dispatch({ type: "PRIMARY" });
      await until(() => page.state.survey === "running" || page.state.survey === "finished");
    }
  });

  test("the probe runner sends its result event after a device loss", async () => {
    /** @type {(message: string) => void} */
    let lose = () => {};
    let started = false;
    const { events, page } = setup({ lost: new Promise((resolve) => { lose = resolve; }),
      probe: () => {
        started = true;
        return new Promise(() => {});
      } });
    loadA(page);
    await until(() => started);
    lose("destroyed");
    await until(() => page.state.prep?.probe === "failed");
    expect(events).toEqual([{ type: "PROBE_FAILED", address: A, reason: "the GPU was lost (destroyed)" }]);
  });
});
