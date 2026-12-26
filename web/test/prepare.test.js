// @vitest-environment happy-dom
// The preparation popup of the application page (docs/app/prepare.js): the
// steps of a chart search and the walker probe, the failure of a step, the
// keep choice that closes the popup, and Escape before the end.
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { PREP_STEPS } from "../../docs/app/lifecycle.js";
import { createPrepare, PREP_CLOSE_MS, PREP_STOPPED_TEXT } from "../../docs/app/prepare.js";
import { createSettings } from "../../docs/app/settings.js";

/** @typedef {import("../../docs/app/lifecycle.js").Prep} Prep */
/** The steps that a popup takes. @typedef {{step(event: import("../../docs/app/charts.js").StepEvent): void, track(prep: Prep|null): void}} Popup */

/** A Storage in memory, with the keys it holds. */
const memoryStorage = () => {
  const items = new Map();
  return /** @type {Storage & {keys(): string[]}} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, String(v)); },
    removeItem: (/** @type {string} */ k) => { items.delete(k); },
    keys: () => [...items.keys()],
  }));
};

/**
 * The preparation of the page state at a phase of its walker probe.
 * @param {Prep["probe"]} probe @param {Partial<Prep>} [rest]
 * @returns {Prep}
 */
const prepAt = (probe, rest = {}) => ({ steps: [...PREP_STEPS], fallback: false, probe, walkers: null, cached: false,
  stated: false, reason: null, ...rest });

/**
 * A popup on a page, with a settings store on memory storage.  When
 * granted is true, the reader agreed on an earlier visit.
 * @param {{granted?: boolean}} [options]
 */
function setup({ granted = false } = {}) {
  document.body.replaceChildren();
  const root = document.createElement("div");
  root.className = "hifuku-app";
  document.body.append(root);
  const storage = memoryStorage();
  if (granted) storage.setItem("hifuku.consent", "granted");
  const settings = createSettings(storage);
  const prepare = createPrepare(root, { settings, keptItems: () => ["GPU measurements", "settings"],
    palette: () => "#000" });
  const dialog = /** @type {HTMLDialogElement} */ (root.querySelector("dialog.prep"));
  /** The status and the result line of each step. */
  const steps = () => Object.fromEntries(Array.from(dialog.querySelectorAll(".prep-step"), (li) =>
    [/** @type {HTMLElement} */ (li).dataset.step,
      `${/** @type {HTMLElement} */ (li).dataset.status}: ${li.querySelector(".prep-result")?.textContent ?? ""}`]));
  /** The buttons that show in the popup's actions. */
  const buttons = () => Array.from(dialog.querySelectorAll(".dialog-actions button"))
    .filter((b) => !(/** @type {HTMLButtonElement} */ (b).hidden)).map((b) => b.textContent);
  /** @param {string} name */
  const press = (name) => /** @type {HTMLButtonElement} */ (Array.from(dialog.querySelectorAll("button"))
    .find((b) => b.textContent === name && !b.hidden)).click();
  return { root, storage, settings, prepare, dialog, steps, buttons, press };
}

/**
 * Send the steps of a chart search of three genes, one of which has no
 * tree, through to the charts chosen.
 * @param {Popup} prepare
 */
function search(prepare) {
  prepare.step({ kind: "data", files: 4, genes: 4 });
  ["g1", "g2", "g3"].forEach((label, index) => prepare.step({ kind: "tree", index, label, newick: "(a:1,b:1,c:1);" }));
  prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 12 });
  prepare.step({ kind: "pair", i: 0, j: 1, quality: 0.9 });
  prepare.step({ kind: "pair", i: 0, j: 2, quality: 0.8 });
  prepare.step({ kind: "pair", i: 1, j: 2, quality: 0.7 });
  prepare.step({ kind: "triple", column: 0, anchors: [0, 1, 2], quality: 0.6 });
  prepare.step({ kind: "chosen", columns: [0] });
}

/**
 * Send the page state's preparation through the walker probe to its result.
 * @param {Popup} prepare @param {Partial<Prep>} [result]
 */
function probe(prepare, result = { walkers: 64, cached: false }) {
  prepare.track(prepAt("waiting"));
  prepare.track(prepAt("running"));
  prepare.track(prepAt("done", result));
}

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

describe("the steps of the popup", () => {
  test("the steps go from waiting to running to done in order, with their result lines", () => {
    const { prepare, dialog, steps } = setup();
    prepare.open(PREP_STEPS);
    expect(dialog.open).toBe(true);
    expect(steps()).toEqual({ data: "running: ", trees: "waiting: ", pairs: "waiting: ", placement: "waiting: ",
      probe: "waiting: " });
    prepare.step({ kind: "data", files: 4, genes: 4 });
    expect(steps()).toMatchObject({ data: "done: 4 files, 4 genes", trees: "running: 0 of 4" });
    prepare.step({ kind: "tree", index: 0, label: "g1", newick: "(a:1,b:1,c:1);" });
    expect(steps().trees).toBe("running: 1 of 4");
    prepare.step({ kind: "tree", index: 1, label: "g2", newick: "(a:1,b:1,c:1);" });
    prepare.step({ kind: "tree", index: 2, label: "g3", newick: "(a:1,b:1,c:1);" });
    prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 12 });
    expect(steps()).toMatchObject({ data: "done: 4 files, 4 genes, 12 taxa", trees: "done: 3 trees",
      pairs: "running: 0 of 3" });
    prepare.step({ kind: "pair", i: 0, j: 1, quality: 0.9 });
    expect(steps().pairs).toBe("running: 1 of 3");
    prepare.step({ kind: "pair", i: 0, j: 2, quality: 0.8 });
    prepare.step({ kind: "pair", i: 1, j: 2, quality: 0.7 });
    prepare.step({ kind: "triple", column: 0, anchors: [0, 1, 2], quality: 0.6 });
    expect(steps()).toMatchObject({ pairs: "done: 3 pairs", placement: "running: 1 of 1" });
    prepare.step({ kind: "chosen", columns: [0] });
    expect(steps()).toMatchObject({ placement: "done: 1 chart chosen of 1", probe: "waiting: " });
    prepare.track(prepAt("running"));
    expect(steps().probe).toBe("running: measuring the walker count");
    prepare.track(prepAt("done", { walkers: 64, cached: false }));
    expect(steps().probe).toBe("done: 64 walkers measured");
  });

  test("a walker count kept from an earlier visit is checked off with no special text", () => {
    const { prepare, steps } = setup();
    prepare.open(PREP_STEPS);
    search(prepare);
    probe(prepare, { walkers: 128, cached: true });
    expect(steps().probe).toBe("done: 128 walkers");
  });

  test("a walker count that the run settings state reads as done with that count, not as a measurement", () => {
    const { prepare, steps } = setup();
    prepare.open(PREP_STEPS);
    search(prepare);
    probe(prepare, { walkers: 32, cached: false, stated: true });
    expect(steps().probe).toBe("done: 32 walkers, as the run settings state");
  });

  test("a failed step shows its reason and a Close button", () => {
    // A chart search that fails in its pairs, as a worker error does.
    const failing = setup();
    failing.prepare.open(PREP_STEPS);
    failing.prepare.step({ kind: "data", files: 3, genes: 3 });
    failing.prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 5 });
    failing.prepare.end({ failed: "The chart search failed: the worker stopped" });
    expect(failing.steps()).toMatchObject({ pairs: "failed: The chart search failed: the worker stopped",
      placement: "waiting: ", probe: "waiting: " });
    expect(failing.buttons()).toEqual(["Close"]);
    vi.advanceTimersByTime(10 * PREP_CLOSE_MS);
    expect(failing.dialog.open).toBe(true);
    // Later progress of the failed search changes nothing.
    failing.prepare.step({ kind: "pair", i: 0, j: 1, quality: 1 });
    expect(failing.steps().pairs).toBe("failed: The chart search failed: the worker stopped");
    failing.press("Close");
    expect(failing.dialog.open).toBe(false);
    // A walker probe that fails.
    const gpu = setup();
    gpu.prepare.open(PREP_STEPS);
    search(gpu.prepare);
    gpu.prepare.track(prepAt("running"));
    gpu.prepare.track(prepAt("failed", { reason: "the GPU was lost" }));
    expect(gpu.steps().probe).toBe("failed: the GPU was lost");
    expect(gpu.buttons()).toEqual(["Close"]);
    expect(gpu.settings.consent()).toBe("unknown");
  });
});

describe("the keep choice", () => {
  test("Keep grants consent and closes; Don't keep declines and closes", () => {
    const keep = setup();
    keep.prepare.open(PREP_STEPS);
    search(keep.prepare);
    keep.settings.set("hifuku.chartView", "contour");
    expect(keep.buttons()).toEqual([]);
    probe(keep.prepare);
    const area = /** @type {HTMLElement} */ (keep.dialog.querySelector(".prep-keep"));
    expect(area.hidden).toBe(false);
    expect(area.querySelector("p")?.textContent).toBe("Keep these results in this browser?");
    expect(Array.from(area.querySelectorAll("li"), (li) => li.textContent)).toEqual(["GPU measurements", "settings"]);
    expect(keep.buttons()).toEqual(["Keep", "Don't keep"]);
    expect(keep.storage.keys()).toEqual([]);
    keep.press("Keep");
    expect(keep.settings.consent()).toBe("granted");
    expect(keep.storage.keys().sort()).toEqual(["hifuku.chartView", "hifuku.consent"]);
    expect(keep.dialog.open).toBe(false);
    const decline = setup();
    decline.prepare.open(PREP_STEPS);
    search(decline.prepare);
    probe(decline.prepare);
    decline.press("Don't keep");
    expect(decline.settings.consent()).toBe("declined");
    expect(decline.storage.keys()).toEqual([]);
    expect(decline.dialog.open).toBe(false);
  });

  test("with consent granted earlier the popup closes by itself after the last step", () => {
    const { prepare, dialog, buttons } = setup({ granted: true });
    prepare.open(PREP_STEPS);
    search(prepare);
    probe(prepare);
    expect(buttons()).toEqual([]);
    expect(/** @type {HTMLElement} */ (dialog.querySelector(".prep-keep")).hidden).toBe(true);
    expect(dialog.open).toBe(true);
    vi.advanceTimersByTime(PREP_CLOSE_MS);
    expect(dialog.open).toBe(false);
  });

  test("with consent declined in this visit the popup closes by itself and writes nothing", () => {
    const { prepare, dialog, settings, storage } = setup();
    prepare.open(PREP_STEPS);
    search(prepare);
    probe(prepare);
    /** @type {HTMLButtonElement} */ (Array.from(dialog.querySelectorAll("button"))
      .find((b) => b.textContent === "Don't keep")).click();
    settings.set("hifuku.treeLabels", "true");
    // The next chart search of the visit asks nothing.
    prepare.open(PREP_STEPS);
    search(prepare);
    probe(prepare);
    expect(/** @type {HTMLElement} */ (dialog.querySelector(".prep-keep")).hidden).toBe(true);
    vi.advanceTimersByTime(PREP_CLOSE_MS);
    expect(dialog.open).toBe(false);
    expect(storage.keys()).toEqual([]);
  });

  test("Escape before the end hides the popup and the work goes on", () => {
    const { prepare, dialog, steps, settings, storage, root } = setup();
    prepare.open(PREP_STEPS);
    prepare.step({ kind: "data", files: 3, genes: 3 });
    dialog.dispatchEvent(new Event("cancel", { cancelable: true }));
    expect(dialog.open).toBe(false);
    // The steps go on while the popup is hidden, and its end asks nothing
    // and writes nothing.
    ["g1", "g2", "g3"].forEach((label, index) => prepare.step({ kind: "tree", index, label, newick: "(a:1,b:1,c:1);" }));
    prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 12 });
    expect(steps().trees).toBe("done: 3 trees");
    prepare.step({ kind: "triple", column: 0, anchors: [0, 1, 2], quality: 0.6 });
    prepare.step({ kind: "chosen", columns: [0] });
    probe(prepare);
    vi.advanceTimersByTime(10 * PREP_CLOSE_MS);
    expect(dialog.open).toBe(false);
    expect(settings.consent()).toBe("unknown");
    expect(storage.keys()).toEqual([]);
    // The next time the popup shows, it asks the keep choice at its end, in
    // the same dialog.
    prepare.open(PREP_STEPS);
    expect(dialog.open).toBe(true);
    search(prepare);
    probe(prepare);
    expect(/** @type {HTMLElement} */ (dialog.querySelector(".prep-keep")).hidden).toBe(false);
    expect(root.querySelectorAll("dialog.prep").length).toBe(1);
  });
});

describe("the steps that run again", () => {
  test("the fallback note shows in the pairs step and the steps restart in the same dialog", () => {
    const { prepare, dialog, steps, root } = setup();
    prepare.open(PREP_STEPS);
    prepare.step({ kind: "data", files: 3, genes: 3 });
    prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 5 });
    // The quartet chart search finds no usable chart, and the page searches
    // again under the branch score.
    const note = "The quartet metric makes no usable chart of these alignments, so the page shows them with the "
      + "branch score.";
    prepare.open(PREP_STEPS, note);
    expect(root.querySelectorAll("dialog").length).toBe(1);
    expect(dialog.open).toBe(true);
    expect(steps()).toEqual({ data: "running: ", trees: "waiting: ", pairs: "waiting: ", placement: "waiting: ",
      probe: "waiting: " });
    expect(dialog.querySelector('[data-step="pairs"] .prep-note')?.textContent).toBe(note);
    search(prepare);
    probe(prepare);
    expect(steps().probe).toBe("done: 64 walkers measured");
    // A search with no fallback shows no note.
    prepare.open(PREP_STEPS);
    expect(dialog.querySelector(".prep-note")).toBeNull();
  });

  test("a failed chart search in the page state marks the step that runs with its reason", () => {
    const { prepare, steps, buttons } = setup();
    prepare.open(PREP_STEPS);
    prepare.step({ kind: "data", files: 3, genes: 3 });
    prepare.step({ kind: "pool", labels: ["g1", "g2", "g3"], taxa: 5 });
    prepare.track(prepAt("skipped", { reason: "The chart search failed: the worker stopped" }));
    expect(steps()).toMatchObject({ pairs: "failed: The chart search failed: the worker stopped",
      probe: "waiting: " });
    expect(buttons()).toEqual(["Close"]);
  });

  test("a show that fails after the chart search gives its reason in a line of its own", () => {
    const { prepare, dialog, steps, buttons } = setup();
    prepare.open(PREP_STEPS);
    search(prepare);
    prepare.track(prepAt("skipped", { reason: "The page could not show the chart" }));
    // No step runs, so the reason is not on the step of the walker probe.
    expect(steps()).toMatchObject({ placement: "done: 1 chart chosen of 1", probe: "waiting: " });
    const line = /** @type {HTMLElement} */ (dialog.querySelector(".prep-failure"));
    expect(line.hidden).toBe(false);
    expect(line.textContent).toBe("The page could not show the chart");
    expect(buttons()).toEqual(["Close"]);
    // A failure with no reason gives a line that points to the readout.
    const bare = setup();
    bare.prepare.open(PREP_STEPS);
    search(bare.prepare);
    bare.prepare.track(prepAt("skipped"));
    expect(bare.dialog.querySelector(".prep-failure")?.textContent).toBe(PREP_STOPPED_TEXT);
    expect(bare.buttons()).toEqual(["Close"]);
    // The next chart search starts with no failure line.
    bare.prepare.open(PREP_STEPS);
    expect(/** @type {HTMLElement} */ (bare.dialog.querySelector(".prep-failure")).hidden).toBe(true);
  });

  test("a page state that holds no preparation while the steps run closes the popup", () => {
    // The page goes to a branch-score framework that the store holds after a
    // quartet search with no usable chart, so no chart search runs.
    const { prepare, dialog, steps } = setup();
    prepare.open(PREP_STEPS);
    prepare.step({ kind: "data", files: 3, genes: 3 });
    prepare.track(prepAt("waiting"));
    prepare.track(null);
    expect(dialog.open).toBe(false);
    // The steps that come late change nothing.
    prepare.track(prepAt("done", { walkers: 64 }));
    expect(steps().probe).toBe("waiting: ");
    expect(dialog.open).toBe(false);
  });

  test("a preparation that the popup did not open for changes nothing", () => {
    const { prepare, dialog, steps } = setup();
    prepare.track(prepAt("running"));
    prepare.track(prepAt("done", { walkers: 64 }));
    prepare.end({ failed: "late" });
    expect(dialog.open).toBe(false);
    expect(steps()).toEqual({});
  });
});
