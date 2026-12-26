import { afterEach, describe, expect, test, vi } from "vitest";
import { createPage } from "../../docs/app/page.js";

/** @typedef {import("../../docs/app/lifecycle.js").PageState} PageState */
/** @typedef {import("../../docs/app/lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("../../docs/app/lifecycle.js").Effect} Effect */
/** @typedef {import("../../docs/app/page.js").Runners} Runners */

/** @type {import("../../docs/app/store.js").Address} */
const A = { dataset: "d1", metric: "branch_score", gene: "g1", chart: "a+b+c" };

/** The kinds of effect, each with a runner in the page. @type {Effect["kind"][]} */
const KINDS = ["open", "run", "askPause", "resume", "leave", "saveAndRelease", "release", "keep", "keepFailed",
  "keepReadonly", "goLive", "build", "show", "restore", "askTree", "stopTree", "loadData", "notice", "probe"];

/**
 * Runners that write each effect that they get in a log, with the survey
 * phase of the page when the runner is called.  A runner in the overrides
 * runs after the log is written.
 * @param {() => PageState} stateOf
 * @param {Partial<Record<Effect["kind"], (effect: any, dispatch: (e: PageEvent) => void) => any>>} [overrides]
 */
function recorder(stateOf, overrides = {}) {
  /** @type {string[]} */
  const log = [];
  const runners = /** @type {Runners} */ (Object.fromEntries(KINDS.map((kind) => [kind,
    (/** @type {Effect} */ effect, /** @type {(e: PageEvent) => void} */ dispatch) => {
      log.push(`${effect.kind} in ${stateOf().survey}`);
      return overrides[kind]?.(effect, dispatch);
    }])));
  return { log, runners };
}

/**
 * Send the events that take a new page to address A, with its data held,
 * the walker probe of the chart search done, and no survey.
 * @param {{dispatch(e: PageEvent): void}} page
 */
function showA(page) {
  page.dispatch({ type: "OPEN_DATA", files: [], key: null });
  page.dispatch({ type: "DATA_OPENED", address: A });
  page.dispatch({ type: "BUILT", address: A, searched: true });
  page.dispatch({ type: "SHOWN", address: A, phase: "none" });
  page.dispatch({ type: "PROBED", address: A, walkers: 64, cached: true });
}

afterEach(() => { vi.restoreAllMocks(); });

describe("the dispatch of the page", () => {
  test("an event dispatched by a runner waits until the current event ends, and runs in order", () => {
    /** @type {{state: PageState}} */
    let page;
    const { log, runners } = recorder(() => page.state, {
      goLive: (/** @type {any} */ effect, /** @type {(e: PageEvent) => void} */ dispatch) => {
        dispatch({ type: "OPENED", leg: effect.leg });
        dispatch({ type: "LEG_FAILED", leg: effect.leg });
      },
    });
    page = createPage(runners, () => {});
    const p = /** @type {ReturnType<typeof createPage>} */ (page);
    showA(p);
    log.length = 0;
    p.dispatch({ type: "PRIMARY" });
    // The open runs before OPENED, and the run of OPENED runs before
    // LEG_FAILED.  Each runner sees the state after its own event.
    expect(log).toEqual(["goLive in opening", "open in opening", "run in running", "release in ended",
      "keepFailed in ended"]);
    expect(p.state.survey).toBe("ended");
  });

  test("draw runs once after the queue is empty", () => {
    /** @type {PageState[]} */
    const drawn = [];
    const { runners } = recorder(() => page.state, {
      goLive: (/** @type {any} */ effect, /** @type {(e: PageEvent) => void} */ dispatch) =>
        dispatch({ type: "OPENED", leg: effect.leg }),
    });
    const page = createPage(runners, (state) => drawn.push(state));
    showA(page);
    drawn.length = 0;
    page.dispatch({ type: "PRIMARY" });
    expect(drawn.length).toBe(1);
    expect(drawn[0].survey).toBe("running");
  });

  test("a runner that rejects is logged and dispatches nothing", async () => {
    const error = new Error("the device did not answer");
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    const { log, runners } = recorder(() => page.state, { open: () => Promise.reject(error) });
    let draws = 0;
    const page = createPage(runners, () => { draws += 1; });
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    const after = { state: page.state, draws, log: [...log] };
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(logged).toHaveBeenCalledWith(expect.any(String), error);
    expect(page.state).toBe(after.state);
    expect(page.state.survey).toBe("opening");
    expect(draws).toBe(after.draws);
    expect(log).toEqual(after.log);
  });

  test("a runner that throws is logged, and the other runners of the event still run", () => {
    const error = new Error("no backend");
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    const { log, runners } = recorder(() => page.state, { goLive: () => { throw error; } });
    const page = createPage(runners, () => {});
    showA(page);
    log.length = 0;
    page.dispatch({ type: "PRIMARY" });
    expect(logged).toHaveBeenCalledWith(expect.any(String), error);
    expect(log).toEqual(["goLive in opening", "open in opening"]);
    expect(page.state.survey).toBe("opening");
  });

  test("an event whose transition throws is logged and dropped, and the queue goes on", () => {
    const logged = vi.spyOn(console, "error").mockImplementation(() => {});
    const { runners } = recorder(() => page.state, {
      goLive: (/** @type {any} */ effect, /** @type {(e: PageEvent) => void} */ dispatch) => {
        // An event that is not an object makes the transition throw.
        dispatch(/** @type {any} */ (null));
        dispatch({ type: "OPENED", leg: effect.leg });
      },
    });
    let draws = 0;
    const page = createPage(runners, () => { draws += 1; });
    showA(page);
    draws = 0;
    page.dispatch({ type: "PRIMARY" });
    expect(logged).toHaveBeenCalledWith(expect.any(String), expect.any(TypeError));
    expect(page.state.survey).toBe("running");
    expect(draws).toBe(1);
  });

  test("an event that the state drops gives its notice to the runner of notices", () => {
    /** @type {any[]} */
    const notices = [];
    const { runners } = recorder(() => page.state, { notice: (/** @type {any} */ effect) => notices.push(effect) });
    const page = createPage(runners, () => {});
    showA(page);
    page.dispatch({ type: "PRIMARY" });
    page.dispatch({ type: "OPEN_DATA", files: [], key: "synthetic_2d" });
    expect(notices).toEqual([{ kind: "notice", event: "OPEN_DATA", why: "opening" }]);
    expect(page.state.survey).toBe("opening");
  });
});
