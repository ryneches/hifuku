// The spanning-tree region of the application page (docs/app/tree.js), with a
// fake worker, a fake chart model and fake diagnostics, a real survey store
// and no device.
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { MST_STOPPED } from "../../docs/app/diagnostics.js";
import { initialState, transition } from "../../docs/app/lifecycle.js";
import { Session } from "../../docs/app/session.js";
import { SurveyStore } from "../../docs/app/store.js";
import { createTree } from "../../docs/app/tree.js";

/** @typedef {import("../../docs/app/store.js").Address} Address */
/** @typedef {import("../../docs/app/store.js").SurveyEntry} SurveyEntry */
/** @typedef {import("../../docs/app/lifecycle.js").PageState} PageState */

/** @type {Address} */
const A = { dataset: "d1", metric: "branch_score", gene: "g1", chart: "a+b+c" };
/** @type {Address} */
const B = { ...A, gene: "g2" };
/** The places of three elites. */
const PLACES = new Map([["0,0", [0.1, 0.1]], ["0,1", [0.2, 0.3]], ["1,0", [0.4, 0.1]]]);

/** A worker that records its messages and answers when the test says so. */
function fakeWorker() {
  return {
    /** @type {any[]} */
    posted: [],
    terminated: false,
    /** @type {((event: {data: any}) => void)|null} */
    onmessage: null,
    /** @type {((event: {message: string}) => void)|null} */
    onerror: null,
    /** @param {any} message */
    postMessage(message) { this.posted.push(message); },
    terminate() { this.terminated = true; },
    /** @param {any} data */
    reply(data) { this.onmessage?.({ data }); },
  };
}

/**
 * A kept entry at an address, made by a leg, with a chart view.
 * @param {Address} address @param {number} leg @param {Partial<SurveyEntry>} [extra]
 * @returns {SurveyEntry}
 */
const keptAt = (address, leg, extra = {}) => ({
  address, frameworkDigest: "f", framework: { framework_digest: "f" }, task: null, result: null,
  session: new Session(), view: { cells: new Int32Array(0), values: new Float32Array(0), places: new Float32Array(0),
    lastPlaces: new Map(), links: new Int32Array([9, 9]), mst: { factor: 1.5, elites: 2, iters: 10, leftOut: 0 } },
  saved: null, state: "paused", readOnly: null, runSettings: { budget: 1, tau: 0.5, halt: false }, raise: 1,
  seedUsed: null, fit: null, leg, ...extra,
});

/**
 * The tree region on a page state that the test sets.  The workers are made
 * in order.  The pair distances wait until the test settles them.
 * @param {{metric?: string}} [options]
 */
function setup({ metric = "branch_score" } = {}) {
  const store = new SurveyStore();
  /** @type {ReturnType<typeof fakeWorker>[]} */
  const workers = [];
  /** @type {any[]} */
  const events = [];
  /** @type {Record<string, any>} */
  const model = { links: new Int32Array(0), geometry: { vertices: [[0, 0], [1, 0], [0, 1]] } };
  /** @type {{shown: string[], stop: (() => void)|null}} */
  const lines = { shown: [], stop: null };
  /** @type {{signal: AbortSignal|null, settle: ((d2: Float64Array) => void)|null}} */
  const pairs = { signal: null, settle: null };
  /** @type {{state: PageState}} */
  const page = { state: { ...initialState(), data: "held", shown: A, survey: "running", leg: 1, entry: "live" } };
  const tree = createTree({
    worker: () => {
      const w = fakeWorker();
      workers.push(w);
      return w;
    },
    pairSquaredDistances: (_columns, _quartet, { signal }) => new Promise((resolve) => {
      pairs.signal = signal;
      pairs.settle = resolve;
    }),
    chart: { get: (name) => model[name], set: (name, value) => { model[name] = value; } },
    diagnostics: {
      setMst: (factor, elites) => { lines.shown.push(`${factor}, ${elites} elites`); },
      setMstNote: (text) => { lines.shown.push(text); },
      offerMstStop: (stop) => { lines.stop = stop; },
    },
    store,
    page: () => ({ get state() { return page.state; }, dispatch: (event) => { events.push(event); } }),
    framework: () => ({ metric, metric_w: 0.5 }),
    quartet: () => ({ quartet: {}, globalIndex: {}, vertices: [] }),
    elites: (at) => ({ iters: at === "checkpoint" ? 100 : 200, treeOf: (key) => `(${key});` }),
    lost: () => {},
  });
  tree.place(PLACES);
  return { tree, store, workers, events, model, lines, pairs, page };
}

describe("the spanning-tree region", () => {
  beforeEach(() => { vi.spyOn(console, "log").mockImplementation(() => {}); });
  afterEach(() => { vi.restoreAllMocks(); });

  test("a request made while the worker is busy waits, and a newer one replaces it", () => {
    const { tree, workers, events, model, lines } = setup();
    for (let k = 0; k < 3; k++) tree.runners.askTree({ kind: "askTree", leg: 1, at: "checkpoint" }, () => {});
    expect(workers).toHaveLength(1);
    const [worker] = workers;
    // The second request waited, and the third replaced it.
    expect(worker.posted.map((m) => m.id)).toEqual([1]);
    worker.reply({ id: 1, links: new Int32Array([0, 1, 1, 2]), extension: 1.25, elites: 3 });
    expect(model.links).toEqual(new Int32Array([0, 1, 1, 2]));
    expect(events).toEqual([{ type: "TREE", leg: 1 }]);
    expect(worker.posted.map((m) => m.id)).toEqual([1, 3]);
    worker.reply({ id: 3, links: new Int32Array([0, 2, 2, 1]), extension: 1.5, elites: 3 });
    expect(model.links).toEqual(new Int32Array([0, 2, 2, 1]));
    expect(lines.shown.at(-1)).toBe("1.5, 3 elites");
  });

  test("a late tree for a kept leg updates its entry and does not draw", () => {
    const { tree, store, workers, events, model, lines, page } = setup();
    tree.runners.askTree({ kind: "askTree", leg: 1, at: "stop" }, () => {});
    // The reader left the survey: it is saved and kept at A, and the page
    // goes to B.
    store.put(keptAt(A, 1));
    page.state = { ...page.state, survey: "keptPaused", entry: "kept", target: B };
    const links = new Int32Array([0, 1, 1, 2]);
    workers[0].reply({ id: 1, links, extension: 1.25, elites: 3 });
    const view = /** @type {NonNullable<SurveyEntry["view"]>} */ (store.get(A)?.view);
    expect(view.links).toBe(links);
    expect(view.mst).toEqual({ factor: 1.25, elites: 3, iters: 200, leftOut: 0 });
    expect(model.links).toEqual(new Int32Array(0));
    expect(lines.shown).toEqual([]);
    expect(events).toEqual([]);
  });

  test("a late tree for a leg whose entry was replaced changes nothing", () => {
    const { tree, store, workers, events, model, lines, page } = setup();
    tree.runners.askTree({ kind: "askTree", leg: 1, at: "stop" }, () => {});
    // A later leg made the entry at A, and the page shows B.
    const entry = keptAt(A, 2);
    store.put(entry);
    page.state = { ...page.state, survey: "none", entry: "none", shown: B, leg: 2 };
    workers[0].reply({ id: 1, links: new Int32Array([0, 1, 1, 2]), extension: 1.25, elites: 3 });
    expect(store.get(A)).toBe(entry);
    expect(model.links).toEqual(new Int32Array(0));
    expect(lines.shown).toEqual([]);
    expect(events).toEqual([]);
  });

  test("a tree of the same leg at another address does not draw, and goes in the kept entry", () => {
    const { tree, store, workers, events, model, lines, page } = setup();
    tree.runners.askTree({ kind: "askTree", leg: 1, at: "stop" }, () => {});
    // The survey is kept at A, and the page shows B with no go under way.
    // The leg of the page state is still the leg of the request.
    store.put(keptAt(A, 1));
    page.state = { ...page.state, survey: "none", entry: "none", shown: B, target: null };
    const links = new Int32Array([0, 1, 1, 2]);
    workers[0].reply({ id: 1, links, extension: 1.25, elites: 3 });
    expect(store.get(A)?.view?.links).toBe(links);
    expect(model.links).toEqual(new Int32Array(0));
    expect(lines.shown).toEqual([]);
    expect(events).toEqual([]);
  });

  test("a left leg that ends and cannot go on gets the tree of its end in its kept entry", () => {
    const { tree, store, workers, model, page } = setup();
    /** @param {import("../../docs/app/lifecycle.js").PageEvent} event */
    const take = (event) => {
      const step = transition(page.state, event);
      page.state = step.state;
      for (const effect of step.effects) if (effect.kind === "askTree") tree.runners.askTree(effect, () => {});
      return step.effects;
    };
    // The reader leaves the survey at A for B, and the leg ends with no
    // state to go on from.
    page.state = { ...page.state, survey: "leaving", target: B };
    take({ type: "LEG_ENDED", leg: 1, carried: false, resumable: false, why: "other" });
    expect(workers[0].posted).toHaveLength(1);
    // The save keeps the survey ended at A, and the page goes to B.
    store.put(keptAt(A, 1, { state: "ended" }));
    take({ type: "SAVED", leg: 1, saved: false });
    expect(page.state).toMatchObject({ survey: "ended", target: B });
    const links = new Int32Array([0, 1, 1, 2]);
    workers[0].reply({ id: 1, links, extension: 1.25, elites: 3 });
    expect(store.get(A)?.view).toMatchObject({ links, mst: { factor: 1.25, elites: 3, iters: 200, leftOut: 0 } });
    expect(model.links).toEqual(new Int32Array(0));
  });

  test("after a Resume, the tree of the pause does not draw, and the next pause finds the tree again", async () => {
    const { tree, workers, events, model, lines, pairs, page } = setup({ metric: "quartet" });
    const inputs = { elites: [{ key: "0,0" }, { key: "0,1" }, { key: "1,0" }], columns: { top: [] },
      xy: new Float32Array(6), leftOut: 0 };
    /** Find the tree of a pause up to the post to the tree worker, and give the tree worker. */
    const pause = async () => {
      page.state = { ...page.state, survey: "paused", tree: "asked" };
      tree.runners.askTree({ kind: "askTree", leg: 1, at: "stop" }, () => {});
      pairs.signal = null;
      workers.at(-1)?.reply({ inputs });
      await vi.waitFor(() => expect(pairs.signal).not.toBeNull());
      pairs.settle?.(new Float64Array(3));
      await vi.waitFor(() => expect(workers.some((w) => w.posted.some((m) => m.d2))).toBe(true));
      return /** @type {ReturnType<typeof fakeWorker>} */ (workers.find((w) => w.posted.some((m) => m.d2)));
    };
    const mst = await pause();
    // Resume keeps the leg.  The tree of the pause comes after it.
    page.state = { ...page.state, survey: "running", tree: "none" };
    tree.goOn();
    mst.reply({ id: mst.posted[0].id, links: new Int32Array([0, 1, 1, 2]), extension: 1.25, elites: 3 });
    expect(model.links).toEqual(new Int32Array(0));
    expect(lines.shown.at(-1)).toMatch(/next pause/);
    expect(events).toEqual([]);
    // The next pause reads the columns and finds the pair distances again.
    const count = workers.length;
    await pause();
    expect(workers.length).toBe(count + 1);
    const next = mst.posted.at(-1);
    mst.reply({ id: next.id, links: new Int32Array([0, 2, 2, 1]), extension: 1.5, elites: 3 });
    expect(model.links).toEqual(new Int32Array([0, 2, 2, 1]));
    expect(events).toEqual([{ type: "TREE", leg: 1 }]);
  });

  test("a quartet leg that ends while the page leaves its survey starts no pair distances", () => {
    const { tree, store, workers, lines, pairs, page } = setup({ metric: "quartet" });
    page.state = { ...page.state, survey: "leaving", target: B };
    const step = transition(page.state, { type: "LEG_ENDED", leg: 1, carried: false, resumable: false, why: "other" });
    page.state = step.state;
    for (const effect of step.effects) if (effect.kind === "askTree") tree.runners.askTree(effect, () => {});
    expect(workers).toHaveLength(0);
    expect(pairs.signal).toBeNull();
    expect(lines.stop).toBeNull();
    expect(lines.shown.at(-1)).toBe(MST_STOPPED);
    // The keep of the save reads the line of the tree.
    expect(tree.line).toEqual({ note: MST_STOPPED });
    store.put(keptAt(A, 1, { state: "ended" }));
    tree.runners.stopTree({ kind: "stopTree" }, () => {});
    expect(store.get(A)?.view?.mst).toEqual({ factor: 1.5, elites: 2, iters: 10, leftOut: 0 });
  });

  test("a paused quartet survey left during its pair distances keeps the stopped line", async () => {
    const { tree, store, workers, lines, pairs, page } = setup({ metric: "quartet" });
    /** @param {import("../../docs/app/lifecycle.js").PageEvent} event */
    const take = (event) => {
      const step = transition(page.state, event);
      page.state = step.state;
      for (const effect of step.effects) {
        if (effect.kind === "askTree") tree.runners.askTree(effect, () => {});
        if (effect.kind === "stopTree") tree.runners.stopTree(effect, () => {});
      }
    };
    page.state = { ...page.state, survey: "stopping" };
    take({ type: "PAUSED", leg: 1 });
    expect(page.state).toMatchObject({ survey: "paused", tree: "asked" });
    workers[0].reply({ inputs: { elites: [{ key: "0,0" }, { key: "0,1" }, { key: "1,0" }], columns: { top: [] },
      xy: new Float32Array(6), leftOut: 0 } });
    await vi.waitFor(() => expect(pairs.signal).not.toBeNull());
    // The reader leaves the paused survey during the pair distances.
    take({ type: "SELECT", address: B });
    expect(page.state).toMatchObject({ survey: "leaving", tree: "stopped" });
    expect(pairs.signal?.aborted).toBe(true);
    expect(tree.line).toEqual({ note: MST_STOPPED });
    // The leg ends at its pause, and the save keeps the survey paused with
    // the line of the tree that the view holds.
    take({ type: "LEG_ENDED", leg: 1, carried: false, resumable: true, why: "paused" });
    take({ type: "SAVED", leg: 1, saved: true });
    expect(page.state).toMatchObject({ survey: "keptPaused", target: B });
    const kept = keptAt(A, 1);
    store.put({ ...kept, view: { ...(/** @type {NonNullable<SurveyEntry["view"]>} */ (kept.view)), mst: tree.line } });
    // Pair distances that end after the stop ask the worker for no tree, and
    // the kept line stays.
    pairs.settle?.(new Float64Array(3));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(workers).toHaveLength(1);
    expect(store.get(A)?.view?.mst).toEqual({ note: MST_STOPPED });
    expect(lines.stop).toBeNull();
  });

  test("a tree that draws sends TREE also when the chart throws", () => {
    const { tree, workers, events, model } = setup();
    tree.runners.askTree({ kind: "askTree", leg: 1, at: "checkpoint" }, () => {});
    Object.defineProperty(model, "links", { set: () => { throw new Error("the chart failed"); } });
    expect(() => workers[0].reply({ id: 1, links: new Int32Array([0, 1, 1, 2]), extension: 1.25, elites: 3 }))
      .toThrow("the chart failed");
    expect(events).toEqual([{ type: "TREE", leg: 1 }]);
  });

  test("stopTree stops the quartet pairs and the line reads stopped", async () => {
    const { tree, store, workers, lines, pairs, page } = setup({ metric: "quartet" });
    // The leg ended and cannot go on: the survey shows ended, and the store
    // keeps it.
    page.state = { ...page.state, survey: "ended", entry: "ended", tree: "asked" };
    store.put(keptAt(A, 1, { state: "ended" }));
    tree.runners.askTree({ kind: "askTree", leg: 1, at: "stop" }, () => {});
    expect(lines.stop).not.toBeNull();
    const [columns] = workers;
    columns.reply({ inputs: { elites: [{ key: "0,0" }, { key: "0,1" }, { key: "1,0" }], columns: { top: [] },
      xy: new Float32Array(6), leftOut: 0 } });
    await vi.waitFor(() => expect(pairs.signal).not.toBeNull());
    // The reader leaves the survey during the pair distances.
    page.state = { ...page.state, target: B };
    tree.runners.stopTree({ kind: "stopTree" }, () => {});
    expect(pairs.signal?.aborted).toBe(true);
    expect(lines.shown.at(-1)).toBe(MST_STOPPED);
    expect(lines.stop).toBeNull();
    expect(store.get(A)?.view?.mst).toEqual({ note: MST_STOPPED });
    // Pair distances that end after the stop ask the worker for no tree.
    pairs.settle?.(new Float64Array(3));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(workers).toHaveLength(1);
  });
});
