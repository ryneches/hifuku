// The preparation popup of the application page.  When a chart search runs
// for a data set and metric, the popup shows the work before any survey: the
// data read, the anchor tree of each gene, the anchor pairs, the placement
// of the genes on the candidate charts, and the walker probe of the gene
// shown on this GPU.  Each step is waiting, running, done or failed, with a
// short result line, and a schematic figure (prepfigure.js) draws the trees,
// the pairs and the triples as they come.  When the steps end, the popup
// asks whether to keep the results in this browser, which closes it.
//
// The popup is a view.  The navigation (navigation.js) opens it when a chart
// search starts and gives it the search's steps.  The page gives it the
// preparation of the page state (lifecycle.js) after each dispatch, which
// holds the walker probe.  The popup decides no move of the lifecycle.
import { dialog } from "./layout.js";
import { createPrepFigure } from "./prepfigure.js";

/** @typedef {import("./lifecycle.js").Prep} Prep */
/** @typedef {import("./lifecycle.js").PrepStep} PrepStep */
/** @typedef {import("./charts.js").StepEvent} StepEvent */
/** @typedef {"waiting"|"running"|"done"|"failed"} StepStatus */
/**
 * What the popup uses.  settings is the settings store, whose consent the
 * keep choice gives.  keptItems names what the browser would keep.  palette
 * gives the color of a quality t in [0, 1] on the chart's sequential scale.
 * @typedef {{settings: {consent(): string, grant(): void, decline(): void}, keptItems(): string[],
 *   palette: (t: number) => string}} PrepareDeps
 */

/** The time from the last step to the close of a popup that asks nothing, in milliseconds. */
export const PREP_CLOSE_MS = 1500;

/** The failure line of a chart search or a show that failed with no reason. */
export const PREP_STOPPED_TEXT = "The preparation stopped. The readout tells why.";

/** The name of each step in the popup. @type {Record<PrepStep, string>} */
const STEP_NAMES = { data: "Data", trees: "Anchor trees", pairs: "Anchor pairs", placement: "Placement",
  probe: "GPU probe" };

/**
 * Make an element.
 * @param {string} tag
 * @param {Record<string, string>} [attrs]
 * @param {(Node|string)[]} [children]
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/**
 * A count of things, with the noun singular for one.
 * @param {number} n @param {string} noun @param {string} [plural]
 */
const counted = (n, noun, plural = `${noun}s`) => `${n.toLocaleString()} ${n === 1 ? noun : plural}`;

/**
 * The result line of a walker probe that is done.  A count that a kept
 * measurement gave has no special text, and a count that the run settings
 * state is not a measurement.
 * @param {Prep} prep
 */
function probeResult(prep) {
  const walkers = counted(prep.walkers ?? 0, "walker");
  if (prep.stated) return `${walkers}, as the run settings state`;
  return prep.cached ? walkers : `${walkers} measured`;
}

/**
 * Make the popup in the page.  open starts the steps of a chart search in
 * the one dialog of the popup, with a note in the anchor-pairs step, as for
 * the search under the branch score after a quartet search with no usable
 * chart.  step takes a step of the search.  track takes the preparation of
 * the page state.  end ends the steps, failed with a reason or done.  close
 * closes the popup.
 * @param {HTMLElement} root
 * @param {PrepareDeps} deps
 */
export function createPrepare(root, deps) {
  const { settings } = deps;
  const canvas = /** @type {HTMLCanvasElement} */ (el("canvas", { class: "prep-figure", "aria-hidden": "true" }));
  const figure = createPrepFigure(canvas, { palette: deps.palette });
  const list = el("ol", { class: "prep-steps" });
  // The reason of a failure when no step runs, as when the show fails
  // after the chart search.
  const failure = el("p", { class: "prep-failure", role: "alert", hidden: "" });
  const question = el("p", {}, ["Keep these results in this browser?"]);
  const items = el("ul", { class: "prep-kept" });
  const keepArea = el("div", { class: "prep-keep", hidden: "" }, [question, items,
    el("p", { class: "dialog-note" }, ["The page keeps nothing unless you agree. Settings can change it later."])]);
  // Not md-button--primary, which marks the page's one primary button.
  const keep = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button dialog-primary",
    hidden: "" }, ["Keep"]));
  const dontKeep = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button", hidden: "" },
    ["Don't keep"]));
  const closeButton = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button",
    hidden: "" }, ["Close"]));
  const box = dialog(root, "prep", "Preparing the data",
    [el("div", { class: "prep-body" }, [el("div", { class: "prep-figure-box" }, [canvas]), list]), failure,
      keepArea],
    [keep, dontKeep, closeButton]);

  /**
   * The steps of the chart search that the popup shows, or null before the
   * first.  ended is true once the steps are done or one failed; after it
   * the popup takes no more steps.
   * @type {{rows: Map<PrepStep, {li: HTMLElement, result: HTMLElement}>, ended: boolean,
   *   files: number, genes: number, trees: number, pairs: number, pairsDone: number, triples: number,
   *   triplesDone: number}|null}
   */
  let run = null;
  /** The timer of a close by itself. @type {ReturnType<typeof setTimeout>|undefined} */
  let timer;
  /** The last preparation of the page state that the popup took. @type {Prep|null} */
  let tracked = null;

  /** Hide the buttons and the keep area. */
  const clearActions = () => {
    keepArea.hidden = true;
    keep.hidden = dontKeep.hidden = closeButton.hidden = true;
  };

  const close = () => {
    clearTimeout(timer);
    if (box.open) box.close();
  };

  /**
   * Set the status of a step, and its result line when one is given.
   * @param {PrepStep} step @param {StepStatus} status @param {string} [result]
   */
  const mark = (step, status, result) => {
    const row = run?.rows.get(step);
    if (!row) return;
    row.li.dataset.status = status;
    if (result !== undefined) row.result.textContent = result;
  };
  /** The status of a step. @param {PrepStep} step */
  const statusOf = (step) => run?.rows.get(step)?.li.dataset.status;

  keep.addEventListener("click", () => { settings.grant(); close(); });
  dontKeep.addEventListener("click", () => { settings.decline(); close(); });
  closeButton.addEventListener("click", close);
  // Escape hides the popup.  The work goes on, and the keep choice waits
  // until the popup shows again.
  box.addEventListener("cancel", (event) => {
    event.preventDefault();
    close();
  });
  if (typeof ResizeObserver !== "undefined") new ResizeObserver(() => figure.resize()).observe(canvas);

  /**
   * End the steps.  A failure marks its step with the reason: the step
   * given, or else the step that runs.  When no step runs, the reason shows
   * in a line of its own.  A failure shows Close.  Steps that are all done
   * ask whether to keep the results while the popup shows and the reader
   * has not answered in this visit; else the popup closes by itself after
   * PREP_CLOSE_MS.
   * @param {{failed?: string, step?: PrepStep}} outcome
   */
  function end(outcome) {
    if (!run || run.ended) return;
    run.ended = true;
    if (outcome.failed !== undefined) {
      const step = outcome.step ?? [...run.rows.keys()].find((s) => statusOf(s) === "running");
      if (step) mark(step, "failed", outcome.failed);
      else {
        failure.textContent = outcome.failed;
        failure.hidden = false;
      }
      clearActions();
      closeButton.hidden = false;
      return;
    }
    if (!box.open) return;
    if (settings.consent() === "unknown") {
      items.replaceChildren(...deps.keptItems().map((item) => el("li", {}, [item])));
      keepArea.hidden = false;
      keep.hidden = dontKeep.hidden = false;
      // On a short screen the body scrolls: show the question with its buttons.
      keepArea.scrollIntoView?.({ block: "nearest" });
      return;
    }
    timer = setTimeout(close, PREP_CLOSE_MS);
  }

  return {
    /** The dialog of the popup. */
    element: box,
    /**
     * Start the steps of a chart search, in the dialog shown or in the one
     * that shows again.
     * @param {readonly PrepStep[]} steps @param {string|null} [note]
     */
    open(steps, note = null) {
      clearTimeout(timer);
      clearActions();
      failure.hidden = true;
      failure.textContent = "";
      run = { rows: new Map(), ended: false, files: 0, genes: 0, trees: 0, pairs: 0, pairsDone: 0, triples: 0,
        triplesDone: 0 };
      tracked = null;
      list.replaceChildren(...steps.map((step) => {
        const result = el("span", { class: "prep-result" });
        const li = el("li", { class: "prep-step", "data-step": step, "data-status": "waiting" },
          [el("span", { class: "prep-mark", "aria-hidden": "true" }), el("span", { class: "prep-name" },
            [STEP_NAMES[step]]), result]);
        if (step === "pairs" && note !== null) li.append(el("p", { class: "prep-note" }, [note]));
        /** @type {NonNullable<typeof run>} */ (run).rows.set(step, { li, result });
        return li;
      }));
      mark(steps[0], "running");
      figure.reset(0);
      if (!box.open) box.showModal();
      figure.resize();
    },
    /** Take a step of the chart search. @param {StepEvent} event */
    step(event) {
      if (!run || run.ended) return;
      switch (event.kind) {
        case "data":
          run.files = event.files;
          run.genes = event.genes;
          mark("data", "done", `${counted(event.files, "file")}, ${counted(event.genes, "gene")}`);
          mark("trees", "running", `0 of ${event.genes.toLocaleString()}`);
          figure.reset(event.genes);
          break;
        case "tree":
          run.trees += 1;
          mark("trees", "running", `${run.trees.toLocaleString()} of ${run.genes.toLocaleString()}`);
          figure.tree(event);
          break;
        case "pool": {
          // A pool opens each chart search, and the quartet search after
          // unplaced genes opens a second one with fewer genes.
          const n = event.labels.length;
          run.pairs = (n * (n - 1)) / 2;
          run.pairsDone = 0;
          run.triples = n < 3 ? 0 : (n * (n - 1) * (n - 2)) / 6;
          run.triplesDone = 0;
          mark("data", "done", `${counted(run.files, "file")}, ${counted(run.genes, "gene")}, `
            + counted(event.taxa, "taxon", "taxa"));
          if (statusOf("trees") !== "done") mark("trees", "done", counted(run.trees, "tree"));
          mark("pairs", "running", `0 of ${run.pairs.toLocaleString()}`);
          mark("placement", "waiting", "");
          figure.pool(event);
          break;
        }
        case "pair":
          run.pairsDone += 1;
          mark("pairs", "running", `${run.pairsDone.toLocaleString()} of ${run.pairs.toLocaleString()}`);
          figure.pair(event);
          break;
        case "triple":
          if (statusOf("pairs") !== "done") mark("pairs", "done", counted(run.pairs, "pair"));
          run.triplesDone += 1;
          mark("placement", "running", `${run.triplesDone.toLocaleString()} of ${run.triples.toLocaleString()}`);
          figure.triple(event);
          break;
        case "chosen":
          mark("placement", "done", `${counted(event.columns.length, "chart")} chosen of `
            + run.triples.toLocaleString());
          figure.chosen(event);
          break;
      }
    },
    /**
     * Take the preparation of the page state: the phase and the result of
     * the walker probe.  A probe that is done ends the steps, and one that
     * failed ends them with its reason.  A skipped probe, after a chart
     * search or a show that failed, ends them with the reason of that
     * failure, or with PREP_STOPPED_TEXT.  A page state that holds no
     * preparation while the steps run, as after a go that ran no chart
     * search, ends them and closes the popup.
     * @param {Prep|null} prep
     */
    track(prep) {
      if (!run || run.ended || prep === tracked) return;
      tracked = prep;
      if (prep === null) {
        run.ended = true;
        close();
      } else if (prep.probe === "running") mark("probe", "running", "measuring the walker count");
      else if (prep.probe === "done") {
        mark("probe", "done", probeResult(prep));
        end({});
      } else if (prep.probe === "failed") end({ failed: prep.reason ?? "the walker probe failed", step: "probe" });
      else if (prep.probe === "skipped") end({ failed: prep.reason ?? PREP_STOPPED_TEXT });
    },
    end,
    close,
  };
}
