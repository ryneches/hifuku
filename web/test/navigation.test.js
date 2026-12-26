// @vitest-environment happy-dom
// The navigation runners of the application page (docs/app/navigation.js),
// driven by the page statechart through the dispatch of the page, with a real
// survey store, a stub chart search, a fake view and no device.  Some tests
// take files through the real intake of the page (loading.js).
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { NoUsableChartError } from "../../docs/app/charts.js";
import { createExampleReader } from "../../docs/app/examples.js";
import { buildAside as realBuildAside, createLoading } from "../../docs/app/loading.js";
import { PREP_STEPS } from "../../docs/app/lifecycle.js";
import { createNavigation } from "../../docs/app/navigation.js";
import { createPage } from "../../docs/app/page.js";
import { createPrepare } from "../../docs/app/prepare.js";
import { createSettings } from "../../docs/app/settings.js";
import { Session } from "../../docs/app/session.js";
import { datasetId, SurveyStore } from "../../docs/app/store.js";

/** @typedef {import("../../docs/app/store.js").Address} Address */
/** @typedef {import("../../docs/app/store.js").SurveyEntry} SurveyEntry */
/** @typedef {import("../../docs/app/lifecycle.js").PageEvent} PageEvent */

const U = new TextEncoder();
/** @param {string} name @param {string} text */
const file = (name, text) => ({ name, bytes: U.encode(text) });
/** The files of two data sets. */
const X = [file("g1.fasta", ">a\nAC\n"), file("g2.fasta", ">a\nGT\n")];
const Y = [file("g1.fasta", ">a\nAA\n"), file("g2.fasta", ">a\nTT\n")];

/** The one chart of the stub base frameworks. */
const CHART = { index: 0, anchors: ["a", "b", "c"], label: "a+b+c", genes: ["g1", "g2"] };
/**
 * A base framework with the fields that the navigation reads, and one chart
 * that both genes can use.
 * @param {string} digest @param {string} metric
 */
const baseOf = (digest, metric) => ({
  framework_digest: digest, metric, constants: { b_frac_threshold: 0, anchor_q_min: 0 }, chart: CHART,
  charts: [CHART],
  pool: { labels: ["g1", "g2"], taxa: ["a", "b", "c", "d"], failed: [], warnings: [], chosen: [CHART],
    table: { genes: ["g1", "g2"], labels: ["a", "b", "c"], triples: [[0, 1, 2]], fit: [[0], [0]], Q: [1],
      B: [[1, 1, 1], [1, 1, 1], [1, 1, 1]], floor: null } },
});

/** The header of a saved state, as this device makes it. */
const HEADER = { format: "f", version: 1, adapter: "gpu", arithmetic: "a", walkers: 4, capacity: 8,
  taskDigest: "t", frameworkDigest: "x" };

/** The error of a chart search that finds no usable chart (charts.js, selectCharts). */
const NO_CHART = "no triple of these anchors makes a usable chart: none has triangle quality at least 0.5 with every "
  + "pair above its quality floor";

/**
 * The folder of the examples that the export writes, as a path: the URL
 * class of happy-dom is not the one that node:fs takes.
 */
const EXAMPLES = join(dirname(fileURLToPath(import.meta.url)), "../../docs/app/data/examples");
/** A read of the files of the examples from the disk. @param {string} path */
const fromDisk = async (path) => new Uint8Array(readFileSync(join(EXAMPLES, path)));
/** The manifest of the examples. */
const MANIFEST = JSON.parse(readFileSync(join(EXAMPLES, "index.json"), "utf8"));
/** The files of an example as a reader who drops its study folder gives them. @param {string} key */
const droppedFiles = (key) => MANIFEST.examples[key].files.map((/** @type {string} */ name) =>
  ({ name, bytes: new Uint8Array(readFileSync(join(EXAMPLES, key, name))) }));
/** The example dep of a page with no examples. @type {(key: string) => Promise<any>} */
const NO_EXAMPLES = async () => { throw new Error("no examples here"); };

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
 * A page whose navigation effects go to the navigation runners, with a real
 * store.  The stub chart search counts its builds and the charts that it
 * makes, and fails for the quartet metric when failQuartet is true.  The
 * fake view records what it shows.  The other runners record the effects
 * that they get.  An open sends OPENED, or OPEN_FAILED when opens.fail is
 * true, or waits while opens.hold is true.  A chart waits while
 * charting.hold is true.  headerHere gives the header of
 * this device, with another adapter when device.other is true.  The quartet
 * build finds no usable chart when noQuartetChart is true.  example is the
 * example dep, and buildAside, when given, is the chart search in place of
 * the stub.  When intake is true, files go through the real intake of the
 * page (loading.js, takeFiles), whose readout is the element readout, and
 * announced records what a screen reader hears at once.
 * @param {{failQuartet?: boolean, noQuartetChart?: boolean, example?: (key: string) => Promise<any>,
 *   buildAside?: import("../../docs/app/navigation.js").NavigationDeps["buildAside"], intake?: boolean,
 *   prepare?: ReturnType<typeof createPrepare>|null}} [options]
 *   prepare, when given, is a preparation popup that the view feeds and
 *   that reads the page state after each dispatch, as the page wires it.
 */
function setup({ failQuartet = false, noQuartetChart = false, example = NO_EXAMPLES, buildAside = undefined,
  intake = false, prepare = null } = {}) {
  /** The notices of the page state, by the event dropped and the reason. @type {string[]} */
  const notices = [];
  const store = new SurveyStore();
  // The page's readout, which the view and the intake share.
  const readout = document.createElement("p");
  /** @type {string[]} */
  const announced = [];
  /** @type {string[]} */
  const builds = [];
  let charts = 0;
  /** @type {Record<string, any[]>} */
  const ran = { open: [], run: [], askTree: [], leave: [], saveAndRelease: [], probe: [] };
  const opens = { fail: false, hold: false };
  /** While hold is true, each chart waits in held until the test gives it its framework. */
  /** @type {{hold: boolean, held: ((framework: any) => void)[]}} */
  const charting = { hold: false, held: [] };
  const device = { other: false };
  /** @type {{outcome: any, left: any}} */
  const legs = { outcome: null, left: null };
  const view = {
    /** @type {string[]} */
    readouts: [],
    /** @type {{entry: SurveyEntry, kind: string}[]} */
    kept: [],
    /** @type {any} */
    framework: null,
    /** @type {import("../../docs/app/store.js").Metric} */
    selected: "branch_score",
    /** @type {Address|null} */
    filled: null,
    /** @param {any} _base @param {Address} address */
    fillSelectors(_base, address) { view.filled = address; },
    /** @param {any} framework */
    async showFramework(framework) { view.framework = framework; },
    /** @param {SurveyEntry} entry @param {string} kind */
    async showKept(entry, kind) {
      view.framework = entry.framework;
      view.kept.push({ entry, kind });
      view.readout(`kept ${kind}`);
    },
    /** Whether a screen reader heard the last readout at once. */
    urgent: false,
    /** @param {string} text @param {boolean} [urgent] */
    readout(text, urgent = false) {
      view.readouts.push(text);
      view.urgent = urgent;
      readout.textContent = text;
    },
    said: () => view.readouts.at(-1) ?? "",
    /** @param {import("../../docs/app/store.js").Metric} [value] */
    metric(value) {
      if (value) view.selected = value;
      return view.selected;
    },
    memory() {}, opened() {}, keepOutput() {}, freshSurvey() {}, copySession() {},
    survey: () => ({ framework: view.framework, task: null, session: new Session(), view: null,
      runSettings: { budget: 1, tau: 0.5, halt: false }, raise: 1, seedUsed: null, fit: null }),
    // The preparation popup, which records each chart search that it opens
    // for, with its note, and passes them on to prepare.
    prep: {
      /** @type {(string|null)[]} */
      opened: [],
      /** @param {string|null} note */
      open(note) {
        view.prep.opened.push(note);
        prepare?.open(PREP_STEPS, note);
      },
      /** @param {import("../../docs/app/charts.js").StepEvent} event */
      step(event) { prepare?.step(event); },
    },
  };
  const nav = createNavigation({
    store,
    buildAside: (files, defaults, progress, metric) => {
      builds.push(metric);
      if (buildAside) return buildAside(files, defaults, progress, metric);
      if (failQuartet && metric === "quartet") return Promise.reject(new Error("the quartet build failed"));
      if (noQuartetChart && metric === "quartet") return Promise.reject(new NoUsableChartError(NO_CHART));
      return Promise.resolve(baseOf(`base-${files[0].bytes.join("")}-${metric}`, metric));
    },
    withChart: (base) => {
      charts += 1;
      if (charting.hold) return new Promise((resolve) => { charting.held.push(resolve); });
      return Promise.resolve(base);
    },
    defaults: async () => ({}),
    example,
    takeFiles: (files, given) => (loading ? loading.takeFiles(files, given)
      : nav.loadFiles(files, given?.key ?? null, given?.name)),
    legs: {
      get outcome() { return legs.outcome; },
      takeLeft() {
        const left = legs.left;
        legs.left = null;
        return left;
      },
    },
    page: () => page,
    headerHere: () => (device.other ? { ...HEADER, adapter: "another gpu" } : HEADER),
    view,
  });
  /** @param {string} kind */
  const record = (kind) => (/** @type {any} */ effect) => { ran[kind].push(effect); };
  const page = createPage({
    ...nav.runners,
    open: (effect, dispatch) => {
      ran.open.push(effect);
      if (opens.hold) return;
      dispatch(opens.fail ? { type: "OPEN_FAILED", leg: effect.leg } : { type: "OPENED", leg: effect.leg });
    },
    // The walker probe of the gene shown finds its measurement at once.
    probe: (effect, dispatch) => {
      ran.probe.push(effect);
      dispatch({ type: "PROBED", address: effect.address, walkers: 64, cached: true });
    },
    run: record("run"), askTree: record("askTree"), leave: record("leave"),
    saveAndRelease: record("saveAndRelease"),
    askPause: () => {}, resume: () => {}, release: () => {}, stopTree: () => {},
    notice: (effect) => { notices.push(`${effect.event}:${effect.why}`); },
  }, (state) => {
    nav.drawn(state);
    prepare?.track(state.prep);
  });
  /** The layers of the chart model of the intake. @type {Record<string, any>} */
  const model = { layers: [] };
  const loading = intake ? createLoading({ root: document.createElement("div"), page: () => page,
    nav: () => nav, readout, announce: { urgent: (text) => { announced.push(text); } },
    chart: { get: (name) => model[name], set: (name, value) => { model[name] = value; }, on: () => {} },
    framework: () => null, gene: document.createElement("select"), showMenu: () => {}, store }) : null;
  /**
   * Open data files, and wait until the page has gone to their data set.
   * @param {{name: string, bytes: Uint8Array}[]} files
   */
  const open = async (files) => {
    page.dispatch({ type: "OPEN_DATA", files, key: null });
    await until(() => page.state.data !== "building" && page.state.target === null);
  };
  /**
   * Go to an address, and wait until the go has ended.
   * @param {Address} address
   */
  const go = async (address) => {
    page.dispatch({ type: "SELECT", address });
    await until(() => page.state.target === null);
  };
  return { store, builds, counts: { get charts() { return charts; } }, ran, opens, charting, device, legs, view, nav,
    page, open, go, loading, readout, announced, notices };
}

/**
 * A kept survey at an address, paused with a saved state.
 * @param {Address} address @param {any} framework @param {Partial<SurveyEntry>} [extra]
 * @returns {SurveyEntry}
 */
const keptAt = (address, framework, extra = {}) => ({
  address, frameworkDigest: framework.framework_digest, framework, task: { task_digest: "t" },
  result: /** @type {any} */ ({ stopReason: "paused", elites: [], history: [[0], [10]], carry: {} }),
  session: new Session(), view: null, saved: /** @type {any} */ ({ header: HEADER }), state: "paused",
  readOnly: null, runSettings: { budget: 10, tau: 0.5, halt: false }, raise: 1, seedUsed: 7, fit: null, leg: 1,
  ...extra,
});

describe("the navigation runners", () => {
  // The chart search writes a line to the console for each build.
  beforeEach(() => { vi.spyOn(console, "log").mockImplementation(() => {}); });
  afterEach(() => { vi.restoreAllMocks(); });

  test("the page start runs no walker probe and no chart search", async () => {
    const { builds, ran, counts, page, nav, open } = setup();
    // The page draws its first state, and nothing runs until data loads.
    page.dispatch({ type: "STOP_TREE" });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect({ builds: builds.length, charts: counts.charts, probes: ran.probe.length, opens: ran.open.length })
      .toEqual({ builds: 0, charts: 0, probes: 0, opens: 0 });
    await open(X);
    expect(builds.length).toBe(1);
    expect(ran.probe.length).toBe(1);
    expect(ran.open).toEqual([]);
    expect(nav.shown).not.toBeNull();
  });

  test("a fresh chart search ends with a walker probe for the gene shown, and a show of a held address runs none",
    async () => {
      const { ran, nav, page, open, go } = setup();
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      expect(ran.probe).toEqual([{ kind: "probe", address: A }]);
      expect(page.state.prep).toMatchObject({ probe: "done", walkers: 64, cached: true });
      await go({ ...A, gene: "g2" });
      expect(ran.probe.length).toBe(1);
      await go({ ...A, metric: "quartet" });
      expect(ran.probe).toEqual([{ kind: "probe", address: A }, { kind: "probe", address: nav.shown }]);
      expect(nav.shown?.metric).toBe("quartet");
    });

  test("opening the data set shown opens no popup", async () => {
    const { builds, ran, view, page, open } = setup();
    await open(X);
    expect(view.prep.opened).toEqual([null]);
    // The data set shown, opened again: no chart search and no popup.
    await open(X);
    expect(builds).toEqual(["branch_score"]);
    expect(view.prep.opened).toEqual([null]);
    // A data set that the store holds, opened again while another shows:
    // its framework is built already, so no chart search runs, and the page
    // starts no preparation and no walker probe.
    await open(Y);
    expect(view.prep.opened).toEqual([null, null]);
    expect(ran.probe.length).toBe(2);
    await open(X);
    expect(builds).toEqual(["branch_score", "branch_score"]);
    expect(view.prep.opened).toEqual([null, null]);
    expect(ran.probe.length).toBe(2);
    expect(page.state).toMatchObject({ data: "held", target: null, prep: null });
  });

  test("a second load while the popup runs gives the busy notice and no second dialog", async () => {
    document.body.replaceChildren();
    const root = document.createElement("div");
    document.body.append(root);
    const prepare = createPrepare(root, { settings: createSettings(null), keptItems: () => ["settings"],
      palette: () => "#000" });
    /** The chart search, held until the test lets it end. @type {(() => void)[]} */
    const held = [];
    const s = setup({ prepare, buildAside: (files, _defaults, _progress, metric) => new Promise((resolve) => {
      held.push(() => resolve(baseOf(`base-${files[0].bytes.join("")}-${metric}`, metric)));
    }) });
    s.page.dispatch({ type: "OPEN_DATA", files: X, key: null });
    await until(() => held.length === 1);
    const dialog = /** @type {HTMLDialogElement} */ (root.querySelector("dialog.prep"));
    expect(dialog.open).toBe(true);
    s.page.dispatch({ type: "OPEN_DATA", files: Y, key: null });
    expect(s.notices).toEqual(["OPEN_DATA:searching"]);
    held[0]();
    await until(() => s.page.state.target === null && s.page.state.prep?.probe === "done");
    expect(s.builds).toEqual(["branch_score"]);
    expect(s.view.prep.opened).toEqual([null]);
    expect(root.querySelectorAll("dialog").length).toBe(1);
    expect(dialog.querySelector('[data-step="probe"]')?.getAttribute("data-status")).toBe("done");
  });

  test("a failed chart search marks the popup's step failed with the readout's reason", async () => {
    const root = document.createElement("div");
    root.className = "hifuku-app";
    document.body.append(root);
    const prepare = createPrepare(root, { settings: createSettings(null), keptItems: () => ["settings"],
      palette: () => "#000" });
    const { view, page } = setup({ failQuartet: true, prepare });
    view.selected = "quartet";
    page.dispatch({ type: "OPEN_DATA", files: X, key: null });
    await until(() => page.state.data !== "building");
    expect(view.prep.opened).toEqual([null]);
    expect(page.state.prep).toMatchObject({ probe: "skipped",
      reason: "The chart search failed: the quartet build failed" });
    const dialog = /** @type {HTMLDialogElement} */ (root.querySelector("dialog.prep"));
    expect(dialog.querySelector('[data-step="data"] .prep-result')?.textContent)
      .toBe("The chart search failed: the quartet build failed");
    expect(dialog.open).toBe(true);
    expect(page.state).toMatchObject({ data: "empty", target: null });
  });

  test("a fallback onto a branch-score framework that the store holds closes the popup", async () => {
    const root = document.createElement("div");
    root.className = "hifuku-app";
    document.body.append(root);
    const prepare = createPrepare(root, { settings: createSettings(null), keptItems: () => ["settings"],
      palette: () => "#000" });
    const s = setup({ noQuartetChart: true, prepare });
    await s.open(X);
    const held = /** @type {string} */ (s.nav.shown?.dataset);
    await s.open(Y);
    expect(s.builds).toEqual(["branch_score", "branch_score"]);
    const dialog = /** @type {HTMLDialogElement} */ (root.querySelector("dialog.prep"));
    // A go to X under the quartet metric finds no usable chart.  The store
    // holds the branch-score base of X, so no second chart search runs.
    s.page.dispatch({ type: "SELECT", address: { dataset: held, metric: "quartet", gene: "", chart: "" } });
    await until(() => s.page.state.target === null);
    expect(s.builds).toEqual(["branch_score", "branch_score", "quartet"]);
    expect(s.view.prep.opened).toEqual([null, null, null]);
    expect(s.nav.shown).toMatchObject({ dataset: held, metric: "branch_score" });
    expect(s.page.state.prep).toBeNull();
    expect(dialog.open).toBe(false);
  });

  test("a return to a kept survey builds nothing, opens nothing and asks for no tree", async () => {
    const { store, builds, counts, ran, view, nav, page, open, go } = setup();
    await open(X);
    const A = /** @type {Address} */ (nav.shown);
    const B = { ...A, gene: "g2" };
    const base = store.builtFramework(A.dataset, A.metric);
    const entry = keptAt(B, base);
    store.put(entry);
    const before = { builds: builds.length, charts: counts.charts };
    await go(B);
    expect(page.state).toMatchObject({ shown: B, survey: "keptPaused", entry: "kept", data: "held" });
    expect(builds.length).toBe(before.builds);
    expect(counts.charts).toBe(before.charts);
    expect(ran.open).toEqual([]);
    expect(ran.askTree).toEqual([]);
    expect(view.kept).toEqual([{ entry, kind: "paused" }]);
    expect(store.get(B)).toBe(entry);
  });

  test("a kept survey whose base digest differs shows the address as new, with the refusal in the readout",
    async () => {
      const { store, counts, view, nav, page, open, go } = setup();
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      const B = { ...A, gene: "g2" };
      const base = store.builtFramework(A.dataset, A.metric);
      const entry = keptAt(B, { framework_digest: "another base" });
      store.put(entry);
      const charts = counts.charts;
      await go(B);
      expect(page.state).toMatchObject({ shown: B, survey: "none", entry: "none" });
      expect(view.kept).toEqual([]);
      // The address shows on a chart that is made again.
      expect(counts.charts).toBe(charts + 1);
      expect(view.framework).toBe(base);
      expect(view.said()).toBe(`This survey was made on the base framework digest another base, and this address `
        + `has the base framework digest ${base.framework_digest}. The page shows this address with no survey. `
        + "Illuminate starts one.");
      expect(store.get(B)).toBe(entry);
    });

  test("a kept survey whose saved state this device refuses opens read-only and the store keeps the reason",
    async () => {
      const { store, device, view, nav, page, open, go } = setup();
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      const B = { ...A, gene: "g2" };
      store.put(keptAt(B, store.builtFramework(A.dataset, A.metric)));
      device.other = true;
      await go(B);
      const reason = /** @type {SurveyEntry} */ (store.get(B)).readOnly;
      expect(reason).toMatch(/^This survey was saved on another GPU \(gpu\)\. This page runs on another gpu\./);
      expect(store.get(B)).toMatchObject({ state: "readonly", leg: 1 });
      expect(page.state).toMatchObject({ shown: B, survey: "readonly", entry: "kept" });
      expect(view.kept.map((k) => k.kind)).toEqual(["readonly"]);
      expect(view.kept[0].entry.readOnly).toBe(reason);
    });

  test("a failed build restores the address shown before, with its kept survey, and says the run was saved and "
    + "paused", async () => {
    const { store, builds, legs, view, nav, page, open } = setup({ failQuartet: true });
    await open(X);
    const A = /** @type {Address} */ (nav.shown);
    page.dispatch({ type: "PRIMARY" });
    expect(page.state).toMatchObject({ survey: "running", leg: 1 });
    expect(store.get(A)).toMatchObject({ state: "running", leg: 1 });
    // A selection of the quartet metric leaves the survey.  It ends at its
    // pause, and the page saves it.
    page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
    expect(page.state.survey).toBe("leaving");
    const result = { stopReason: "paused", elites: [], history: [[0], [10]], carry: {} };
    legs.outcome = legs.left = { task: { task_digest: "t" }, result, saved: { header: HEADER } };
    page.dispatch({ type: "LEG_ENDED", leg: 1, carried: false, resumable: true, why: "paused" });
    page.dispatch({ type: "SAVED", leg: 1, saved: true });
    await until(() => page.state.target === null && view.kept.length > 0);
    expect(builds).toEqual(["branch_score", "quartet"]);
    expect(page.state).toMatchObject({ shown: A, survey: "keptPaused", entry: "kept", data: "held" });
    expect(store.get(A)).toMatchObject({ state: "paused", result, leg: 1 });
    expect(view.kept.map((k) => [k.entry.address, k.kind])).toEqual([[A, "paused"]]);
    expect(view.selected).toBe("branch_score");
    expect(view.filled).toEqual(A);
    expect(view.said()).toBe("The chart search failed: the quartet build failed The survey was saved and paused. "
      + "Resume goes on with it.");
    expect(view.urgent).toBe(true);
  });

  test("the readout of a failed go names the phase in which the page kept the survey left", async () => {
    /** @type {[string, any, any, "paused"|"halted"|"other", string][]} */
    const cases = [
      ["finished", "halted", { header: HEADER }, "halted",
        "The survey was saved and finished. Continue goes on with it."],
      ["ended", "other", null, "other", "The survey was kept as ended. Restart begins it again."],
    ];
    for (const [phase, stopReason, saved, why, sentence] of cases) {
      const { legs, view, nav, page, open } = setup({ failQuartet: true });
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      page.dispatch({ type: "PRIMARY" });
      page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
      const result = { stopReason, elites: [], history: [[0], [10]], carry: saved ? {} : null };
      legs.outcome = legs.left = { task: { task_digest: "t" }, result, saved };
      page.dispatch({ type: "LEG_ENDED", leg: 1, carried: false, resumable: saved !== null, why });
      page.dispatch({ type: "SAVED", leg: 1, saved: saved !== null });
      await until(() => page.state.target === null && view.kept.length > 0);
      expect(view.kept.map((k) => k.kind)).toEqual([phase]);
      expect(view.said()).toBe(`The chart search failed: the quartet build failed ${sentence}`);
    }
  });

  test("a failed build from an address with no kept survey shows the chart of that address again", async () => {
    const { store, counts, view, nav, page, open } = setup({ failQuartet: true });
    await open(X);
    const A = /** @type {Address} */ (nav.shown);
    const base = store.builtFramework(A.dataset, A.metric);
    // The view shows another framework, as after a show that failed late.
    view.framework = { framework_digest: "another chart" };
    const charts = counts.charts;
    page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
    await until(() => page.state.target === null && view.framework === base);
    expect(page.state).toMatchObject({ shown: A, survey: "none", entry: "none", data: "held" });
    expect(counts.charts).toBe(charts + 1);
    expect(view.kept).toEqual([]);
    expect(view.said()).toBe("The chart search failed: the quartet build failed");
    expect(view.urgent).toBe(true);
  });

  test("a selection made while the address shown before shows again waits until that show ends", async () => {
    const { charting, view, nav, page, open } = setup({ failQuartet: true });
    await open(X);
    const A = /** @type {Address} */ (nav.shown);
    const B = { ...A, gene: "g2" };
    // The go fails, and the chart of the address shown before waits.
    charting.hold = true;
    page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
    await until(() => charting.held.length === 1);
    expect(page.state.target).toBe(null);
    // The selectors are on again, and the reader chooses another gene.
    charting.hold = false;
    page.dispatch({ type: "SELECT", address: B });
    await new Promise((resolve) => setTimeout(resolve, 0));
    const before = { framework_digest: "the chart of the address shown before" };
    charting.held[0](before);
    await until(() => page.state.target === null && page.state.shown?.gene === "g2");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(view.filled).toEqual(B);
    expect(view.framework).not.toBe(before);
    expect(nav.shown).toEqual(B);
  });

  test("a failed build from an address whose kept survey the address refuses shows the address with no survey",
    async () => {
      const { store, view, nav, page, open, go } = setup({ failQuartet: true });
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      const B = { ...A, gene: "g2" };
      const base = store.builtFramework(A.dataset, A.metric);
      store.put(keptAt(B, { framework_digest: "another base" }));
      await go(B);
      expect(page.state).toMatchObject({ shown: B, survey: "none" });
      view.framework = null;
      page.dispatch({ type: "SELECT", address: { ...B, metric: "quartet" } });
      await until(() => page.state.target === null && view.framework !== null);
      expect(page.state).toMatchObject({ shown: B, survey: "none", entry: "none" });
      expect(view.kept).toEqual([]);
      expect(view.framework).toBe(base);
    });

  test("a Restart of a survey saved by a leave whose go failed keeps the saved entry until the new leg opens",
    async () => {
      const { store, legs, opens, view, nav, page, open } = setup({ failQuartet: true });
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      page.dispatch({ type: "PRIMARY" });
      page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
      const result = { stopReason: "paused", elites: [], history: [[0], [10]], carry: {} };
      legs.outcome = legs.left = { task: { task_digest: "t" }, result, saved: { header: HEADER } };
      page.dispatch({ type: "LEG_ENDED", leg: 1, carried: false, resumable: true, why: "paused" });
      page.dispatch({ type: "SAVED", leg: 1, saved: true });
      await until(() => page.state.target === null && view.kept.length > 0);
      const saved = store.get(A);
      // While the new leg opens, the store keeps the saved survey.
      opens.hold = true;
      page.dispatch({ type: "RESTART" });
      expect(page.state).toMatchObject({ survey: "opening", leg: 2 });
      expect(store.get(A)).toBe(saved);
      // An open that fails leaves the saved survey in the store.
      page.dispatch({ type: "OPEN_FAILED", leg: 2 });
      expect(page.state.survey).toBe("ended");
      expect(store.get(A)).toBe(saved);
      // An open that succeeds makes it the live entry of the new leg.
      opens.hold = false;
      page.dispatch({ type: "PRIMARY" });
      expect(page.state).toMatchObject({ survey: "running", leg: 3 });
      expect(store.get(A)).toMatchObject({ state: "running", result: null, saved: null, leg: 3 });
    });

  test("Illuminate on an ended survey that shows again after a failed go keeps the ended entry until the new leg "
    + "opens", async () => {
    const { store, legs, opens, view, nav, page, open } = setup({ failQuartet: true });
    await open(X);
    const A = /** @type {Address} */ (nav.shown);
    page.dispatch({ type: "PRIMARY" });
    page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
    // The leg ends with no state to go on from, so the page keeps it ended.
    const result = { stopReason: "other", elites: [], history: [[0], [10]], carry: null };
    legs.outcome = legs.left = { task: { task_digest: "t" }, result, saved: null };
    page.dispatch({ type: "LEG_ENDED", leg: 1, carried: false, resumable: false, why: "other" });
    page.dispatch({ type: "SAVED", leg: 1, saved: false });
    await until(() => page.state.target === null && view.kept.length > 0);
    expect(page.state).toMatchObject({ shown: A, survey: "ended", entry: "kept" });
    const ended = store.get(A);
    expect(ended).toMatchObject({ state: "ended", result, leg: 1 });
    opens.hold = true;
    page.dispatch({ type: "PRIMARY" });
    expect(page.state).toMatchObject({ survey: "opening", leg: 2 });
    expect(store.get(A)).toBe(ended);
    page.dispatch({ type: "OPENED", leg: 2 });
    expect(store.get(A)).toMatchObject({ state: "running", result: null, leg: 2 });
  });

  test("a go on the first load that fails after it changed the address holds no address, and the same files "
    + "open again", async () => {
    const { view, nav, page, open } = setup();
    const fill = view.fillSelectors;
    view.fillSelectors = () => { throw new Error("the Gene list failed"); };
    await open(X);
    expect(page.state).toMatchObject({ shown: null, target: null, data: "empty" });
    expect([nav.shown, nav.dataset, nav.built]).toEqual([null, null, null]);
    expect(view.said()).toBe("The page could not do that: the Gene list failed");
    view.fillSelectors = fill;
    await open(X);
    expect(page.state.shown).not.toBe(null);
    expect(nav.shown).toEqual(page.state.shown);
    expect(view.filled).toEqual(page.state.shown);
  });

  test("a go that fails with an error of the view shows the address shown before again, with its kept survey",
    async () => {
      const { store, view, nav, page, open } = setup();
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      const B = { ...A, gene: "g2" };
      const entry = keptAt(A, store.builtFramework(A.dataset, A.metric));
      store.put(entry);
      const fill = view.fillSelectors;
      view.fillSelectors = (base, address) => {
        if (address.gene === "g2") throw new Error("the Gene list failed");
        fill(base, address);
      };
      page.dispatch({ type: "SELECT", address: B });
      await until(() => page.state.target === null && view.kept.length > 0);
      expect(page.state).toMatchObject({ shown: A, target: null, data: "held" });
      expect(nav.shown).toBe(A);
      expect(view.filled).toEqual(A);
      expect(view.kept).toEqual([{ entry, kind: "paused" }]);
      expect(view.said()).toBe("The page could not do that: the Gene list failed");
    });

  test("the same files opened again go to the kept data set with no build", async () => {
    const { builds, view, nav, page, open } = setup();
    await open(X);
    const first = /** @type {Address} */ (nav.shown);
    await open(Y);
    expect(nav.shown?.dataset).not.toBe(first.dataset);
    expect(builds).toEqual(["branch_score", "branch_score"]);
    await open(X);
    expect(builds).toEqual(["branch_score", "branch_score"]);
    expect(nav.shown).toEqual(first);
    expect(page.state).toMatchObject({ shown: first, survey: "none", data: "held" });
    expect(view.said()).toMatch(/^Your alignments \(2 genes, 4 taxa\): the page holds these alignments already, and shows them with no new chart search\. /);
  });

  test("a load of data files that fails ends the load, and the readout gives the error", async () => {
    const { builds, view, page } = setup();
    page.dispatch({ type: "OPEN_DATA", files: [], key: null });
    expect(page.state.data).toBe("building");
    await until(() => page.state.data !== "building");
    expect(page.state).toMatchObject({ data: "empty", shown: null, target: null });
    expect(builds).toEqual([]);
    expect(view.said()).toBe("The page could not do that: a data set needs at least one alignment file");
  });

  /**
   * Open an example, and wait until the load has ended.
   * @param {ReturnType<typeof setup>} s @param {string} key
   */
  const openExample = async ({ page }, key) => {
    page.dispatch({ type: "OPEN_DATA", files: [], key });
    await until(() => page.state.data !== "building" && page.state.target === null);
  };

  test("an example opens through the same intake as a drop of its files, with the same dataset id", async () => {
    const s = setup({ example: createExampleReader(fromDisk).example, intake: true });
    const name = MANIFEST.examples.synthetic_2d.name;
    // A reader's data set is open first.  The example does not join it.
    await s.open(X);
    await openExample(s, "synthetic_2d");
    const files = droppedFiles("synthetic_2d");
    expect(s.nav.dataset).toMatchObject({ id: await datasetId(files), key: "synthetic_2d", name });
    expect(s.nav.dataset?.files.map((f) => f.name)).toEqual(MANIFEST.examples.synthetic_2d.files);
    expect(s.page.state).toMatchObject({ data: "held", survey: "none" });
    // The intake writes the readout and announces it, as for a drop.
    expect(s.readout.textContent).toMatch(new RegExp(`^${name.replace(/[()]/g, "\\$&")}: `));
    expect(s.announced.at(-1)).toBe(s.readout.textContent);
    // A drop of the study folder, with a file that is not an alignment, is
    // the same data set, which is open.
    const dropped = files.map((/** @type {{name: string, bytes: Uint8Array}} */ f) =>
      new File([/** @type {BlobPart} */ (f.bytes)], f.name));
    await s.loading?.openFiles([...dropped, new File(["Notes on the study.\n"], "README.txt")]);
    await until(() => s.page.state.data !== "building" && s.page.state.target === null);
    expect(s.builds).toEqual(["branch_score", "branch_score"]);
    expect(s.store.datasets()).toHaveLength(2);
    expect(s.readout.textContent).toMatch(new RegExp(`^${name.replace(/[()]/g, "\\$&")}: the page holds these `
      + "alignments already, and they are open\\. README\\.txt was not loaded, as "));
    expect(s.announced.at(-1)).toBe(s.readout.textContent);
  });

  test("a failed example fetch says so and leaves the data region empty", async () => {
    // A file of the example, and then the manifest, that the server does not give.
    for (const [fails, said] of /** @type {[RegExp, RegExp][]} */ ([
      [/\.fasta$/, /^The page could not open the example: it could not fetch synthetic_2d\/\S+\.fasta \(HTTP 404\)$/],
      [/^index\.json$/, /^The page could not open the example: it could not fetch index\.json \(HTTP 500\)$/]])) {
      /** @param {string} path */
      const read = async (path) => {
        if (fails.test(path)) throw new Error(`it could not fetch ${path} (HTTP ${path.endsWith(".json") ? 500 : 404})`);
        return fromDisk(path);
      };
      const s = setup({ example: createExampleReader(read).example, intake: true });
      await openExample(s, "synthetic_2d");
      expect(s.page.state).toMatchObject({ data: "empty", shown: null, target: null });
      expect(s.builds).toEqual([]);
      expect(s.view.said()).toMatch(said);
      expect(s.view.urgent).toBe(true);
    }
  });

  test("a stored session under an old example id opens without an error", async () => {
    const s = setup({ example: createExampleReader(fromDisk).example, intake: true });
    // A data set that an example had under an earlier export, with a survey.
    const old = { id: "an earlier id", key: "ncldv_markers_quartet", name: "An earlier example", files: X };
    s.store.addDataset(old);
    const address = { dataset: old.id, metric: /** @type {const} */ ("quartet"), gene: "g1", chart: "a+b+c" };
    const entry = keptAt(address, { framework_digest: "an earlier base" });
    s.store.put(entry);
    await openExample(s, "synthetic_2d");
    expect(s.page.state).toMatchObject({ data: "held", target: null, survey: "none" });
    expect(s.nav.dataset?.key).toBe("synthetic_2d");
    expect(s.view.readouts.filter((r) => /could not|failed/.test(r))).toEqual([]);
    expect(s.store.groups().map((g) => [g.dataset.key, g.entries])).toEqual([["ncldv_markers_quartet", [entry]],
      ["synthetic_2d", []]]);
  });

  test("a quartet chart search with no usable chart opens the data set under the branch score", async () => {
    const s = setup({ noQuartetChart: true, example: createExampleReader(fromDisk).example, intake: true });
    s.view.selected = "quartet";
    await openExample(s, "synthetic_2d");
    expect(s.builds).toEqual(["quartet", "branch_score"]);
    expect(s.page.state).toMatchObject({ data: "held", target: null, survey: "none",
      shown: { metric: "branch_score" } });
    expect(s.view.filled?.metric).toBe("branch_score");
    // The walker probe runs once, after the chart search under the branch score.
    expect(s.ran.probe).toEqual([{ kind: "probe", address: s.nav.shown }]);
    expect(s.page.state.prep).toMatchObject({ fallback: true, probe: "done" });
    // The popup opens for the quartet search, and again, with the note, for
    // the search under the branch score.
    expect(s.view.prep.opened).toEqual([null,
      expect.stringMatching(/^The quartet metric makes no usable chart of these alignments \(.*\), so the page shows them with the branch score\.$/)]);
    expect(s.view.said()).toMatch(new RegExp(`^${MANIFEST.examples.synthetic_2d.name.replace(/[()]/g, "\\$&")}: `
      + "chart selection chose .* The quartet metric makes no usable chart of these alignments \\(no triple of these "
      + "anchors makes a usable chart: .*\\), so the page shows them with the branch score\\.$"));
    expect(s.readout.textContent).toBe(s.view.said());
  });

  test("the quartet metric on a data set shown with no usable quartet chart stays on the branch score, and says so",
    async () => {
      const { builds, view, nav, page, open } = setup({ noQuartetChart: true });
      await open(X);
      const A = /** @type {Address} */ (nav.shown);
      page.dispatch({ type: "SELECT", address: { ...A, metric: "quartet" } });
      await until(() => page.state.target === null && /stays/.test(view.said()));
      expect(builds).toEqual(["branch_score", "quartet"]);
      expect(page.state).toMatchObject({ shown: A, data: "held", survey: "none" });
      expect(view.selected).toBe("branch_score");
      expect(view.said()).toBe(`The chart search failed: ${NO_CHART}. The page stays on the branch score.`);
      expect(view.urgent).toBe(true);
    });

  test("a quartet build with no worker gives the refusal readout", async () => {
    expect(typeof globalThis.Worker).toBe("undefined");
    const s = setup({ buildAside: realBuildAside });
    s.view.selected = "quartet";
    await s.open(X);
    expect(s.builds).toEqual(["quartet"]);
    expect(s.page.state).toMatchObject({ data: "empty", shown: null, target: null });
    expect(s.view.said()).toBe("The chart search failed: The quartet chart search needs a Web Worker, which this "
      + "browser could not start.");
  });
});
