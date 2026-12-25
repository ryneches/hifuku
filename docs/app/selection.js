// The selection of a niche or a pin on the application page, and the trees
// that the tree widget asks for.  A hover shows a niche's trace and tree.  A
// click selects the niche, and the trace and the tree follow it until the
// selection is cleared.  A click on a pin selects its tree.  The tree of a
// niche comes from the session of the survey shown, or from the GPU during
// a run.  The trace's playhead sets the tree of its niche at its checkpoint.
// The selection reads the page state, and holds no lifecycle state.
import { pinKey, pinOfKey } from "./layers.js";
import { addressKey } from "./store.js";
import { caption } from "./surveyview.js";

/** @typedef {import("./store.js").Address} Address */
/** A model of a widget. @typedef {{get(name: string): any, set(name: string, value: any): void,
 *   on(name: string, listener: () => void): void, receive(message: any): void}} Model */
/**
 * What the selection uses.  chart, trace and tree are the models of the
 * widgets.  link is the channel of the widgets' group, and pins are the
 * labels beside the trace and tree headings.  layout reveals a selection
 * and holds the canvas area.  root is the page.  loading names the pins
 * and gives their trees.  session gives the session of the survey shown.
 * legs, nav and page give the leg runner, the navigation and the page
 * state.
 * @typedef {{chart: Model, trace: Model, tree: Model,
 *   link: {publish(event: any): void, subscribe(listener: (event: any) => void): void},
 *   pins: HTMLElement[], layout: {reveal(): void, canvasArea: HTMLElement}, root: HTMLElement,
 *   loading: {pinName(id: string, index: number): string,
 *     pinEntry(id: string, index: number): {newick: string, caption: string}},
 *   session(): import("./session.js").Session,
 *   legs(): {readonly backend: {readTree(i: number, j: number): Promise<string|null>}|null},
 *   nav(): {readonly shown: Address|null},
 *   page(): {readonly state: import("./lifecycle.js").PageState}}} SelectionDeps
 */

/**
 * Make the selection, and the answers to the tree widget.
 * @param {SelectionDeps} deps
 */
export function createSelection(deps) {
  const { chart: chartModel, trace: traceModel, tree: treeModel, link } = deps;
  /** The niche of the last playhead, whose tree returns to the latest when the playhead goes. */
  let playKey = /** @type {string|null} */ (null);
  /** @type {string|null} */
  let selectedKey = null;
  const clearSelection = () => { if (selectedKey !== null) link.publish({ kind: "select", key: null }); };

  // A click on a pin selects its tree, which the tree tool then shows.
  chartModel.on("change:pin", () => {
    const pin = chartModel.get("pin");
    if (pin) link.publish({ kind: "select", key: pinKey(pin.layer, pin.index) });
    else if (pinOfKey(selectedKey)) clearSelection();
  });
  /** The name of a selection: a niche, or a pin. @param {string} key */
  const selectionName = (key) => {
    const pin = pinOfKey(key);
    return pin ? deps.loading.pinName(pin.layer, pin.index) : `Niche (${key.replace(",", ", ")})`;
  };
  link.subscribe((event) => {
    if (event.kind !== "select") return;
    selectedKey = event.key;
    // A selection of anything but a pin clears the chart's pin.
    if (!pinOfKey(event.key) && chartModel.get("pin")) chartModel.set("pin", null);
    for (const pin of deps.pins) pin.textContent = event.key === null ? "" : selectionName(event.key);
    // A selected niche raises the sheet, showing its trace and its tree.
    if (event.key !== null) deps.layout.reveal();
  });
  // Escape clears the selection anywhere on the page but in a text field.
  document.addEventListener("keydown", (e) => {
    const target = /** @type {HTMLElement} */ (e.target);
    if (e.key === "Escape" && !["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) clearSelection();
  });
  // A click on the canvas area, outside the chart, also clears the selection.
  deps.layout.canvasArea.addEventListener("click", (e) => {
    if (e.target !== deps.root.querySelector("canvas.simplex")) clearSelection();
  });

  /**
   * The survey that the view shows, as the leg of the page state and the
   * address that the navigation shows.  A read of a tree that ends after
   * either changed is not of the survey that the view shows.  A selection
   * changes the address before the view draws the new address.
   */
  const surveyKey = () => {
    const shown = deps.nav().shown;
    return `${deps.page().state.leg} ${shown ? addressKey(shown) : ""}`;
  };

  // The tree widget asks for a tree that it does not have.  A finished or
  // paused run keeps its elites' trees; during a run, the tree is read from
  // the GPU.
  /**
   * The tree widget's entry for a niche: its tree at the trace's playhead
   * when the playhead is on the niche, else its latest tree.  The latest
   * tree is the finished run's, else the one kept at the last checkpoint,
   * else one read from the GPU.
   * @param {string} key
   * @returns {Promise<{newick: string, caption: string}>}
   */
  async function entryFor(key) {
    const pin = pinOfKey(key);
    if (pin) return deps.loading.pinEntry(pin.layer, pin.index);
    const session = deps.session();
    const [i, j] = key.split(",").map(Number);
    const trace = session.traceOf(key);
    const head = traceModel.get("playhead");
    if (head && head.key === key) {
      const newick = session.treeAt(key, head.x);
      const k = trace?.iters.indexOf(head.x) ?? -1;
      const logl = k >= 0 ? trace?.logl[k] : undefined;
      return newick ? { newick, caption: caption(`${head.x.toLocaleString()} variations`, logl) }
        : { newick: "", caption: `The tree of niche (${i}, ${j}) at ${head.x.toLocaleString()} variations is not available.` };
    }
    const logl = trace?.logl.at(-1);
    try {
      const backend = deps.legs().backend;
      const newick = session.treeOf(key) ?? session.history.get(key)?.newick.at(-1)
        ?? (backend && deps.page().state.device === "ok" ? await backend.readTree(i, j) : null);
      return newick ? { newick, caption: caption("Latest", logl) }
        : { newick: "", caption: `The tree of niche (${i}, ${j}) is not available.` };
    } catch (error) {
      return { newick: "", caption: `The tree of niche (${i}, ${j}) could not be read: ` +
        `${error instanceof Error ? error.message : String(error)}` };
    }
  }

  treeModel.on("change:requested", async () => {
    const key = treeModel.get("requested");
    if (key === null) return;
    const asked = surveyKey();
    const entry = await entryFor(key);
    // A read that ends after the survey shown changed is the last survey's.
    // The request clears, so that the widget can ask for the key again.
    if (asked !== surveyKey()) {
      if (treeModel.get("requested") === key) treeModel.set("requested", null);
      return;
    }
    treeModel.set("trees", { ...treeModel.get("trees"), [key]: entry });
    // A cleared request lets the widget ask for the same key again.
    treeModel.set("requested", null);
  });

  // The trace's playhead sets the tree: the tree of the playhead's niche at
  // its checkpoint, and the latest tree again when the playhead returns to
  // the latest point.
  traceModel.on("change:playhead", async () => {
    const head = traceModel.get("playhead");
    const key = head?.key ?? playKey;
    playKey = head?.key ?? null;
    // The chart's color scale marks the niche's value at the playhead.
    const trace = head ? deps.session().traceOf(head.key) : undefined;
    const at = head && trace ? trace.iters.indexOf(head.x) : -1;
    chartModel.set("mark", head && trace && at >= 0 ? { key: head.key, value: trace.logl[at] } : null);
    if (key === null || key === undefined) return;
    const asked = surveyKey();
    const entry = await entryFor(key);
    if (asked !== surveyKey()) return;
    treeModel.receive({ kind: "tree", key, entry });
  });

  return {
    /** Clear the selection of a niche or a pin. */
    clear: clearSelection,
    /** Forget the niche of the last playhead, so that no tree returns to it. */
    forgetPlayhead() { playKey = null; },
  };
}
