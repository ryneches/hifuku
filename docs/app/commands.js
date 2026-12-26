// The commands of the application page: the selectors of a survey's address
// (the Metric, the Gene and the Chart), the primary button, Restart, and
// Download with the menu of every kept survey's downloads.  The commands
// draw from the page state (controlsOf) and send the reader's events to it.
// They hold no lifecycle state.
import { controlsOf, runState } from "./lifecycle.js";
import { chartChoices } from "./build.js";
import { downloadName, elitesNewick } from "./format.js";
import { addressKey, datasetKeyOf, DEFAULT_METRIC, METRIC_LABELS } from "./store.js";
import { createDownloadsMenu, downloadsView, isRefused } from "./surveys.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Metric} Metric */
/**
 * What the commands use.  page gives the page state and its dispatch.  nav
 * gives the data set and the address shown, and the base framework built.
 * store holds the kept surveys.  shown gives the framework and the session
 * of the survey shown.  progress is the progress bar, which moves while a
 * survey runs.  run is the run settings (runpanel.js).  showSurveys draws
 * the Surveys tool.
 * @typedef {{page(): {readonly state: import("./lifecycle.js").PageState,
 *     dispatch(event: import("./lifecycle.js").PageEvent): void},
 *   nav(): {readonly dataset: import("./store.js").Dataset|null, readonly shown: Address|null, readonly built: any},
 *   store: import("./store.js").SurveyStore,
 *   shown(): {framework: any, session: import("./session.js").Session},
 *   progress: HTMLElement,
 *   run: {toggle: HTMLButtonElement, lock(live: boolean): void, draw(): void},
 *   showSurveys(): void}} CommandsDeps
 */

/** The value of the Chart list's last entry, which shows every chart. */
const MORE_CHARTS = "more";
/** The number of charts the Chart list shows before "More…". */
const CHART_LIST = 20;
/** A press of the primary button this soon after the last one is ignored. */
const SETTLE_MS = 500;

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
 * Save text as a file.
 * @param {string} text @param {string} type  the media type @param {string} name  the file name
 */
function saveFile(text, type, name) {
  const href = URL.createObjectURL(new Blob([text], { type }));
  el("a", { href, download: name }).click();
  // Safari reads the file after the click returns, so the link outlives it.
  setTimeout(() => URL.revokeObjectURL(href), 60000);
}

/**
 * Make the commands and their listeners.
 * @param {CommandsDeps} deps
 */
export function createCommands(deps) {
  const { store, progress } = deps;
  /** The tree metric of the charts and the surveys, the first part of a survey's address. */
  const metric = /** @type {HTMLSelectElement} */ (el("select", {},
    Object.entries(METRIC_LABELS).map(([value, label]) => el("option", { value }, [label]))));
  metric.value = DEFAULT_METRIC;
  const gene = /** @type {HTMLSelectElement} */ (el("select"));
  /** The charts for the gene, best first (build.js, chartChoices). */
  const chart = /** @type {HTMLSelectElement} */ (el("select", { class: "chart-select" }));
  const go = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button md-button--primary", type: "button" }, ["Illuminate"]));
  const restart = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", hidden: "" }, ["Restart"]));
  const save = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "", "aria-label": "Download JSON",
      title: "Download the survey as JSON" }, ["Download"]));
  // The ▾ of the download split button opens the menu of every survey that
  // the store keeps, each with its JSON and its elites' trees.
  const downloads = createDownloadsMenu({ view: () => downloadsView(store),
    onDownload: (address, kind) => downloadKept(address, kind) });
  /** When the primary button was last pressed, so that a double click is one press. */
  let pressedAt = -Infinity;

  /**
   * The parts of the names of an address's downloads: the key of its data
   * set (datasetKeyOf), its metric, its gene and its chart.
   * @param {Address} address
   */
  function nameParts(address) {
    const d = /** @type {import("./store.js").Dataset} */ (store.dataset(address.dataset));
    return { dataset: datasetKeyOf(d), metric: address.metric, gene: address.gene, chart: address.chart };
  }

  /**
   * Save the download of a survey at its address: its JSON, or the trees of
   * its elites as a Newick file with one tree on each line.  The name of a
   * paused survey ends with -paused.  The survey shown is paused when the
   * page is paused.  A kept survey is paused when the store keeps it so.
   * A survey with no download, or with no tree for the Newick file, saves
   * nothing.
   * @param {Address} address  the address of the survey
   * @param {"json"|"newick"} kind
   */
  function downloadKept(address, kind) {
    const entry = store.get(address);
    const output = /** @type {{elites: {newick: string|null}[]}|null|undefined} */ (entry?.session.output);
    if (!entry || !output) return;
    const shown = deps.nav().shown;
    const here = shown !== null && addressKey(address) === addressKey(shown);
    if (kind === "newick" && isRefused(store, entry)) return;
    const run = runState(deps.page().state);
    const paused = here ? run === "paused" || run === "saving" : entry.state === "paused";
    if (kind === "json") {
      saveFile(JSON.stringify(output), "application/json", downloadName(nameParts(address), "json", paused));
      return;
    }
    const text = elitesNewick(output.elites);
    if (text) saveFile(text, "text/plain", downloadName(nameParts(address), "nwk", paused));
  }

  /**
   * Fill the Gene list and the Chart list from a base framework, and select
   * the gene and the chart of an address.  Each gene that the framework
   * could not use shows greyed, with why.
   * @param {any} base @param {Address} address
   */
  function fillSelectors(base, address) {
    gene.replaceChildren(
      ...base.pool.labels.map((/** @type {string} */ g) => el("option", { value: g }, [g])),
      ...base.pool.failed.map((/** @type {any} */ f) =>
        el("option", { value: "", disabled: "", title: f.reason }, [`${f.label} (not usable: ${f.reason})`])));
    gene.value = address.gene;
    metric.value = address.metric;
    fillCharts(base, false, address.chart);
  }
  /**
   * The Chart list for the gene: the best CHART_LIST charts, then "More…",
   * or every chart.  The chosen chart is selected, and the list holds every
   * chart when the chosen chart is not among the best; with no chosen chart,
   * the first, the recommended chart, is selected.
   * @param {any} base @param {boolean} all @param {string|null} chosen  anchors joined with "+"
   */
  function fillCharts(base, all, chosen) {
    const choices = chartChoices(base, gene.value);
    const at = choices.findIndex((c) => c.anchors.join("+") === chosen);
    const listed = all || at >= CHART_LIST ? choices : choices.slice(0, CHART_LIST);
    chart.replaceChildren(...listed.map((c) => el("option", { value: c.anchors.join("+") },
      [c.recommended ? `${c.label} (recommended)` : c.label])));
    if (listed.length < choices.length) {
      chart.append(el("option", { value: MORE_CHARTS }, [`More… (${choices.length - listed.length} more)`]));
    }
    chart.value = at >= 0 ? /** @type {string} */ (chosen) : listed[0].anchors.join("+");
  }
  /**
   * The address that the selectors and the data set shown name, or null
   * while no data set is shown.  While the Chart list shows "More…", the
   * chart is the one shown.
   * @returns {Address|null}
   */
  function currentAddress() {
    const nav = deps.nav();
    const dataset = nav.dataset;
    if (!dataset) return null;
    return { dataset: dataset.id, metric: /** @type {Metric} */ (metric.value), gene: gene.value,
             chart: chart.value === MORE_CHARTS ? nav.shown?.chart ?? "" : chart.value };
  }

  /**
   * Draw the controls of the page state, and the Surveys tool.  While a
   * survey opens or saves, or the page reads data or goes to an address,
   * the page state disables the controls (controlsOf).
   */
  function apply() {
    deps.showSurveys();
    const state = deps.page().state;
    const { framework, session } = deps.shown();
    const c = controlsOf(state);
    go.textContent = c.primary.label;
    go.disabled = !c.primary.enabled;
    go.classList.toggle("running", c.primary.animated);
    progress.classList.toggle("running", c.primary.animated);
    restart.hidden = !c.restart;
    restart.disabled = !c.restartEnabled;
    save.disabled = !c.download || !session.output;
    // The downloads menu opens while a survey in the store has a download,
    // and no survey opens or saves, and the page reads no data and goes to
    // no address.
    const { survey, data, target } = state;
    const transient = survey === "opening" || survey === "leaving" || survey === "saving" || data === "building" ||
      target !== null;
    downloads.toggle.disabled = transient || !store.entries().some((e) => e.session.output);
    if (downloads.toggle.disabled) downloads.close();
    gene.disabled = chart.disabled = !c.selectors || !framework;
    // The metric can be chosen before data is loaded, for the data set that opens next.
    metric.disabled = !c.selectors;
    // Nothing runs until there is data.
    if (!framework) go.disabled = true;
    // The run settings show at any time, and change while no run is going.
    deps.run.toggle.disabled = !framework;
    // The run settings change only while no leg runs, opens or saves, and
    // the page loads no data and goes to no address.
    const run = runState(state);
    deps.run.lock(run === "opening" || run === "running" || run === "stopping" || run === "saving" ||
      state.data === "building" || state.target !== null);
    deps.run.draw();
  }

  go.addEventListener("click", () => {
    // The second click of a double click is not a second press.
    const now = performance.now();
    if (now - pressedAt < SETTLE_MS) return;
    pressedAt = now;
    deps.page().dispatch({ type: "PRIMARY" });
  });
  restart.addEventListener("click", () => deps.page().dispatch({ type: "RESTART" }));
  // The selectors are the address of a survey (navigation.js).  A new metric keeps
  // the gene and the chart where it can; a new gene shows its recommended
  // chart; a new chart keeps the gene.  A run that goes on is saved at its
  // next checkpoint before the change.  With no data, a new metric is the
  // one that the next data set opens under.
  metric.addEventListener("change", () => {
    const address = currentAddress();
    if (address) deps.page().dispatch({ type: "SELECT", address });
  });
  gene.addEventListener("change", () => {
    const address = currentAddress();
    if (address) deps.page().dispatch({ type: "SELECT", address: { ...address, chart: "" } });
  });
  chart.addEventListener("change", () => {
    if (chart.value === MORE_CHARTS) {
      fillCharts(deps.nav().built, true, deps.nav().shown?.chart ?? null);
      return;
    }
    const address = currentAddress();
    if (address) deps.page().dispatch({ type: "SELECT", address });
  });
  save.addEventListener("click", () => {
    const shown = deps.nav().shown;
    const { session } = deps.shown();
    if (session.output && shown) {
      saveFile(JSON.stringify(session.output), "application/json",
        downloadName(nameParts(shown), "json", runState(deps.page().state) === "paused"));
    }
  });

  return {
    metric, gene, chart, go, restart, save, downloads,
    apply, fillSelectors, nameParts, downloadKept,
    /** Take the next press of the primary button as a new press, however soon it comes. */
    newPress() { pressedAt = -Infinity; },
  };
}
