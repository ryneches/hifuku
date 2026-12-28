// The Hifuku application page: open alignments or an example, choose a
// metric, a gene and a chart, illuminate it live on the chart, pause and
// resume it, and download the survey.  The metric, the gene and the chart
// are the address of a survey on the data set shown: a survey that the
// reader leaves is kept, and shows again at its address.
//
// This module opens the device, makes the parts of the page and wires them
// together.  The page state and its dispatch are in page.js, and the
// statechart in lifecycle.js.  The effects run in runner.js (the legs),
// navigation.js (the addresses and the store) and tree.js (the spanning
// tree).  The views are layout.js, commands.js, runpanel.js, loading.js,
// surveyview.js, selection.js, the settings tool (settings.js), surveys.js,
// diagnostics.js and the preparation popup (prepare.js).  web/README.md
// describes the regions of the page
// state, the leg rule and the runner of each effect.

import { adapterIdentity, Backend, fitWalkerCount, SAVED_STATE_FORMAT, SAVED_STATE_VERSION } from "./backend.js";
import { createAnnouncer } from "./announce.js";
import { createCommands } from "./commands.js";
import { PREP_STEPS, runState } from "./lifecycle.js";
import { COMPACT_QUERY, createLayout, createDialogs, VIEW_KEY, WIDE_QUERY } from "./layout.js";
import { buildAside, createLoading } from "./loading.js";
import { createPage } from "./page.js";
import { createNavigation } from "./navigation.js";
import { createPrepare } from "./prepare.js";
import { createRunner } from "./runner.js";
import { createRunPanel, RUN_KEY } from "./runpanel.js";
import { createSelection } from "./selection.js";
import { createSurveyView } from "./surveyview.js";
import { createTree } from "./tree.js";
import { createDiagnostics, createMemoryView, probeMessage } from "./diagnostics.js";
import { createTools, ICONS } from "./tools.js";
import { runSurvey } from "./driver.js";
import { createExampleReader, exampleList, fetchReader } from "./examples.js";
import { fetchJson } from "./format.js";
import { completeTask, makeTask, placementOfGene, prepareFramework } from "./inputs.js";
import { pairSquaredDistances } from "./gpu/pairs.js";
import { withChart } from "./build.js";
import { createSettings, createSettingsTool } from "./settings.js";
import { addressKey, SurveyStore } from "./store.js";
import { createSurveysTool, createSurveysView, SurveySizes } from "./surveys.js";
import { chooseArithmetic, GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { createModel, mount } from "./widgets/host.js";
import { channel } from "./widgets/link.js";
import simplex, { sequentialColor } from "./widgets/simplex/simplex.js";
import trace from "./widgets/trace/trace.js";
import tree from "./widgets/tree/tree.js";

const data = (/** @type {string} */ path) => new URL(`./data/${path}`, import.meta.url).href;

/** What the browser keeps when the reader agrees, as the preparation popup lists it. */
const KEPT_ITEMS = ["GPU measurements", "settings"];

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

async function main() {
  const root = /** @type {HTMLElement} */ (document.getElementById("app"));
  const status = el("p", { class: "status" }, ["Looking for a WebGPU device..."]);
  root.append(status);
  // The reader of the examples reads their manifest one time.  The read
  // starts while the device opens, and the page does not wait for it.
  // Without the manifest the page shows no examples.
  const examples = createExampleReader(fetchReader(data("examples/")));
  const exampleItems = examples.manifest().then(exampleList, (error) => {
    console.warn("The page shows no examples, as it could not read their manifest:", error);
    return [];
  });

  /** @type {Awaited<ReturnType<typeof openDevice>>} */
  let opened;
  /** @type {Awaited<ReturnType<typeof chooseArithmetic>>} */
  let arithmetic;
  try {
    opened = await openDevice({ allowSoftware: new URLSearchParams(location.search).has("software") });
    const probe = await fetch(data("probe.json"));
    if (!probe.ok) {
      throw new Error("this copy of the site was built without the page's data. " +
        "Run python scripts/web_export.py, then build the site again");
    }
    arithmetic = await chooseArithmetic(opened.device, await probe.json());
  } catch (error) {
    status.textContent = error instanceof GpuUnavailable ? error.message
      : `The page could not start: ${error instanceof Error ? error.message : String(error)}`;
    status.classList.add("error");
    // The help note, hidden while the page starts, tells a reader what the
    // page would do.
    document.querySelector(".hifuku-help")?.classList.add("hifuku-shown");
    return;
  }
  const adapter = [opened.adapterInfo.vendor, opened.adapterInfo.device || opened.adapterInfo.description]
    .filter(Boolean).join(" ");
  status.textContent = `Running on ${adapter || "this GPU"}, float-float arithmetic ${arithmetic.name}.`;
  status.remove();

  const readout = el("p", { class: "readout" }, ["Open alignments, or choose an example."]);
  const bar = el("div", { class: "bar" });
  const progress = el("div", { class: "progress", role: "progressbar", "aria-label": "Survey progress",
    "aria-valuemin": "0", "aria-valuemax": "1", "aria-valuenow": "0" }, [bar]);
  // What a screen reader hears: progress at most once in ten seconds of
  // wall-clock time, and a pause, an end or an error at once.
  const spoken = el("p", { class: "visually-hidden", "aria-live": "polite", "aria-atomic": "true" });
  const announce = createAnnouncer(spoken);
  const chartBox = el("div", { class: "chart" });
  const traceBox = el("div", { class: "trace-panel" });
  const treeBox = el("div", { class: "tree-panel" });
  const labelsBox = /** @type {HTMLInputElement} */ (el("input", { type: "checkbox" }));
  const labelsToggle = el("label", { class: "toggle" }, [labelsBox, " Labels"]);
  /** The gene on the chart, in the corner of the canvas. */
  const genePin = el("span", { class: "gene-pin" });
  const diagnostics = createDiagnostics();
  diagnostics.setDevice(opened.adapterInfo, arithmetic.name, opened.limits);
  // The settings the page saves for the next visit, with the reader's
  // consent, which the preparation popup asks for.  Until the reader
  // agrees, settings last for the visit.
  /** Set by the settings tool below, once it exists. */
  let showSettings = () => {};
  const settings = createSettings((() => { try { return globalThis.localStorage ?? null; } catch { return null; } })(), {
    onChange: () => showSettings(),
  });

  // The three widgets share one group, so a hover or a click on the chart
  // reaches the trace and the tree in the page.  The views feed their models.
  const GROUP = "hifuku-app";
  const chartModel = createModel({ geometry: null, cells: new Int32Array(0),
    values: new Float32Array(0), places: new Float32Array(0), selected: null, scale: "log-likelihood",
    mark: null, links: new Int32Array(0), links_label: "Minimum spanning tree", links_shown: false,
    group: GROUP });
  // The tree's labels and the length of its transitions are settings.
  const LABELS_KEY = "hifuku.treeLabels", DURATION_KEY = "hifuku.treeDuration";
  const savedDuration = Number(settings.get(DURATION_KEY));
  const treeModel = createModel({ trees: {}, requested: null, labels: settings.get(LABELS_KEY) === "true",
    ...(Number.isFinite(savedDuration) && savedDuration > 0 ? { duration: savedDuration } : {}), group: GROUP });
  labelsBox.checked = treeModel.get("labels");
  // A replay on the trace steps as fast as the tree moves from one tree to
  // the next.
  const traceModel = createModel({ series: {}, fallback: null, compact: true, playhead: null,
    step: treeModel.get("duration") ?? 600, labels: { x: "variations", y: "log-likelihood" },
    empty: "Hover over a niche to see how its best log-likelihood rose.", group: GROUP });
  // A drag on the tree changes the length at each move; the setting is
  // saved once the drag has been still for SAVE_DELAY_MS.
  const SAVE_DELAY_MS = 500;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let durationSave;
  treeModel.on("change:duration", () => {
    traceModel.set("step", treeModel.get("duration"));
    clearTimeout(durationSave);
    durationSave = setTimeout(() => settings.set(DURATION_KEY, String(treeModel.get("duration"))), SAVE_DELAY_MS);
  });

  /** The data sets of the session, their charts for each metric, and the surveys made on them. */
  const store = new SurveyStore();
  /** defaults.json, read when the reader first gives alignments. @type {Promise<any>|null} */
  let defaults = null;
  const defaultsFile = () => (defaults ??= fetchJson(data("defaults.json")));
  // The run settings (runpanel.js).  A survey that opens, runs, saves, or
  // can go on shows its own settings.
  const runPanel = createRunPanel({ root, settings, seed: () => view.seed,
    running: () => !["ready", "ended", "readonly"].includes(runState(page.state)),
    onOpen: () => commands.downloads.close() }, () => view.framework);
  // The selectors of the address, the primary button, Restart and Download
  // (commands.js).
  const commands = createCommands({ page: () => page, nav: () => nav, store, shown: () => view, progress,
    run: runPanel, showSurveys: () => showSurveys() });
  // The help dialog, and the welcome's text for the empty state (layout.js).
  const dialogs = createDialogs(root);
  // The file intake, and the layers of trees that files add (loading.js).
  const loading = createLoading({ root, page: () => page, nav: () => nav, readout, announce, chart: chartModel,
    framework: () => view.framework, gene: commands.gene, showMenu: (show) => layout.showMenu(show), store,
    welcome: dialogs.welcome });
  const settingsBox = el("div", { class: "settings" });
  // The Surveys tool lists the surveys that the store keeps (surveys.js).
  // A press on a row goes to its survey, as the selectors do.
  const surveysTool = createSurveysTool({
    onGo: (address) => {
      const shown = nav.shown;
      if (!shown || addressKey(address) !== addressKey(shown)) page.dispatch({ type: "SELECT", address });
    },
    onDownload: (address, kind) => commands.downloadKept(address, kind),
    onLayer: (address) => loading.layerOfKept(address),
  });
  // The open tools are a setting, saved through the settings store.  The
  // settings tool is never one of them: it shows alone, over the others
  // (layout.js, setOverlay).
  const side = el("div", { class: "side", role: "region", "aria-label": "Tools" });
  const rail = el("nav", { class: "rail", "aria-label": "Tools" });
  const tools = createTools(rail, side, [
    { id: "trace", title: "Trace", icon: ICONS.trace, body: traceBox },
    { id: "tree", title: "Tree", icon: ICONS.tree, body: treeBox, extra: [labelsToggle], grow: true },
    { id: "surveys", title: "Surveys", icon: ICONS.surveys, body: surveysTool.element },
    { id: "diagnostics", title: "Diagnostics", icon: ICONS.diagnostics, body: diagnostics.element },
    { id: "settings", title: "Settings", icon: ICONS.settings, body: settingsBox },
  ], { defaults: ["trace", "tree"], storage: settings.storage,
       onPress: (id) => layout.onRail(id), onChange: (open) => layout.onTools(open),
       onAlone: (id) => layout.onAlone(id) });
  const surveysPanel = /** @type {HTMLElement} */ (side.querySelector("#panel-surveys"));
  const diagnosticsPanel = /** @type {HTMLElement} */ (side.querySelector("#panel-diagnostics"));
  // The preparation popup of a chart search, which asks to keep results in
  // this browser (prepare.js).
  const prepare = createPrepare(root, { settings, keptItems: () => KEPT_ITEMS, palette: sequentialColor });
  const layout = createLayout(root, tools, { chart: chartModel, settings }, {
    rail, side, wide: window.matchMedia(WIDE_QUERY), compact: window.matchMedia(COMPACT_QUERY),
    metric: commands.metric, gene: commands.gene, chart: commands.chart, go: commands.go,
    runToggle: runPanel.toggle, runPanel: runPanel.element, restart: commands.restart, save: commands.save,
    downloads: commands.downloads, progress, readout, status, spoken, genePin, chartBox,
    canvas: [loading.emptyState, loading.fileInput], menuData: loading.menuItems, traceBox, help: dialogs.help });
  // The example buttons show when the manifest arrives, in the menu that
  // the layout made.
  void exampleItems.then(loading.setExamples);

  await mount(simplex, chartBox, chartModel);
  layout.fitChart();
  layout.setView(settings.get(VIEW_KEY) ?? "cells");
  await mount(trace, traceBox, traceModel);
  await mount(tree, treeBox, treeModel);
  labelsBox.addEventListener("change", () => {
    treeModel.set("labels", labelsBox.checked);
    settings.set(LABELS_KEY, String(labelsBox.checked));
  });
  showSettings = createSettingsTool(settingsBox, settings, { chart: chartModel, tree: treeModel, labels: labelsBox,
    setView: layout.setView, openTools: () => tools.openIds(), run: runPanel,
    keys: { view: VIEW_KEY, labels: LABELS_KEY, duration: DURATION_KEY, run: RUN_KEY } });
  layout.applyLayout();

  // The selection of a niche or a pin, and the trees that the tree widget
  // asks for (selection.js).
  const selection = createSelection({ chart: chartModel, trace: traceModel, tree: treeModel,
    link: channel(GROUP), pins: [tools.pin("trace"), tools.pin("tree")], layout, root, loading,
    session: () => view.session, legs: () => legs, nav: () => nav, page: () => page });
  // The view of the survey shown (surveyview.js).
  const view = createSurveyView({ chart: chartModel, trace: traceModel, tree: treeModel, diagnostics,
    selection: () => selection, readout, announce,
    progress, bar, genePin, pickerLabel: layout.pickerLabel, commands, run: runPanel, legs: () => legs,
    nav: () => nav, page: () => page, spanning: () => spanning, loading,
    kernels: () => Kernels.load(data(`kernels-${arithmetic.name}.json`)),
    engine: { engine: "wgsl-browser", adapter, arithmetic: arithmetic.name },
    showMemory: () => void showMemory(), showSurveys: () => showSurveys() });

  /**
   * The leg runner: it holds the backend of the live survey, the pause and
   * the outcome of the last leg (runner.js).
   */
  const legs = createRunner({
    open: (task, saved, leg) => openBackend(task, saved, leg),
    runSurvey,
    framework: () => view.framework,
    task: (from) => view.taskOf(from),
    kept: () => {
      const shown = nav.shown;
      const entry = shown ? store.get(shown) : undefined;
      return entry?.saved && entry.result && entry.readOnly === null ? { result: entry.result, saved: entry.saved }
        : null;
    },
    settings: runPanel.settings,
    lost: opened.lost,
    probe: (address) => probeGene(address),
    onCheckpoint: (cp, leg) => view.drawCheckpoint(cp, leg),
    onResult: (result) => view.showLegResult(result),
  });

  // The Surveys tool (surveys.js) and the memory figures of the Diagnostics
  // tool (diagnostics.js), which share the sizes of the surveys.
  const surveySizes = new SurveySizes();
  const showSurveys = createSurveysView({ tool: surveysTool, panel: surveysPanel, store, sizes: surveySizes,
    page: () => page, nav: () => nav, legs: () => legs });
  const showMemory = createMemoryView({ diagnostics, panel: diagnosticsPanel, store, sizes: surveySizes,
    nav: () => nav, legs: () => legs });

  /**
   * The spanning-tree region (tree.js): the minimum spanning tree of the
   * elites, which the page statechart asks for and stops.
   */
  const spanning = createTree({
    worker: () => /** @type {any} */ (new Worker(new URL("./bundles/mst-worker.js", import.meta.url),
      { type: "module" })),
    pairSquaredDistances: (columns, quartet, options) =>
      pairSquaredDistances(opened.device, /** @type {Kernels} */ (view.kernels), columns, quartet, options),
    chart: chartModel, diagnostics, store, page: () => page, framework: () => view.framework,
    quartet: () => {
      const framework = view.framework;
      return { quartet: framework.quartet, globalIndex: prepareFramework(framework).globalIndex,
        vertices: /** @type {import("./inputs.js").GenePlacement} */ (placementOfGene(framework, commands.gene.value))
          .vertices };
    },
    elites: (at) => view.elites(at),
    lost: (message) => {
      readout.textContent = `${message}. The survey is kept, and Download saves it as JSON. ` +
        "Reload the page to start again.";
      announce.urgent(readout.textContent);
    },
  });

  /**
   * The navigation: it goes to an address, shows the survey kept there,
   * keeps a survey in the store and loads data files (navigation.js).
   */
  const nav = createNavigation({
    store, buildAside, withChart, defaults: defaultsFile,
    example: examples.example,
    takeFiles: (files, example) => loading.takeFiles(files, example), legs, page: () => page, headerHere,
    view: {
      fillSelectors: commands.fillSelectors, showFramework: view.showFramework, showKept: view.showKept,
      readout: (text, urgent = false) => {
        readout.textContent = text;
        if (urgent) announce.urgent(text);
      },
      said: () => readout.textContent ?? "",
      metric: (value) => {
        if (value) commands.metric.value = value;
        return /** @type {import("./store.js").Metric} */ (commands.metric.value);
      },
      memory: () => void showMemory(),
      opened: () => root.classList.remove("empty"),
      keepOutput: view.keepOutput,
      survey: view.survey,
      freshSurvey: view.selectGene,
      copySession: view.copySession,
      prep: { open: (note) => prepare.open(PREP_STEPS, note), step: prepare.step },
    },
  });

  /**
   * The runners of the effects of the page state.  The leg runner (legs)
   * runs the effects of a leg, after the page draws the start of each.  The
   * navigation runs the effects that move the page between addresses and
   * keep surveys in the store.  The spanning-tree region asks for the tree
   * of the elites and stops it.  The other runners do their work with the
   * functions of this page.
   * @type {import("./page.js").Runners}
   */
  const runners = {
    ...nav.runners,
    ...spanning.runners,
    // A new survey from the seed gets a new view one time.  The goLive
    // runner of the press makes it when the survey goes in the store at
    // once.  A Restart of a kept survey goes in the store when its backend
    // opens, so the open makes the view.
    open: (effect, dispatch) => {
      if (effect.from === "seed" && page.state.entry === "kept") view.selectGene();
      return legs.open(effect, dispatch);
    },
    run: (effect, dispatch) => {
      if (effect.from === "carry") view.goOn();
      view.startLeg();
      return legs.run(effect, dispatch);
    },
    askPause: legs.askPause,
    resume: () => {
      view.resumeView();
      legs.resume();
    },
    leave: () => {
      readout.textContent = "Saving the survey at the next checkpoint...";
      legs.leave();
    },
    saveAndRelease: legs.saveAndRelease,
    release: legs.release,
    probe: legs.probe,
    notice: (effect) => view.notice(effect),
  };
  const page = createPage(runners, (state) => {
    commands.apply();
    nav.drawn(state);
    prepare.track(state.prep);
  });
  opened.lost.then(() => page.dispatch({ type: "DEVICE_LOST" }));

  /**
   * Open a backend on the device for a task, or reopen one from the saved
   * device state of the kept survey shown, so that Resume or Continue
   * carries it on.  A backend that opens with another walker count or pool
   * capacity, as when the pool is halved for lack of memory, refuses the
   * saved state (SavedStateRefused).  A probe of a new backend that times
   * walker counts gives its steps in the readout while its leg is the leg
   * of the page state; a result from the cache gives none.
   * @param {any} task @param {import("./backend.js").SavedState|null} saved
   * @param {number} leg  the leg of the open
   * @returns {Promise<Backend>}
   */
  function openBackend(task, saved, leg) {
    diagnostics.setState("opening the survey");
    readout.textContent = "Opening the survey...";
    const options = { adapterInfo: opened.adapterInfo, storage: settings.storage };
    const kernels = /** @type {Kernels} */ (view.kernels);
    if (saved) {
      return Backend.reopen(opened.device, kernels, arithmetic, view.framework, task, saved, options);
    }
    return Backend.open(opened.device, kernels, arithmetic, view.framework, task,
      { ...options, report: (event) => {
        // The preparation popup reports the walker probe.  An open finds its
        // result in the cache and says nothing of it; it reports only a
        // probe that times walker counts, as for a gene whose size no
        // measurement covers.
        if (event.kind !== "timing") return;
        const message = probeMessage(event);
        if (message === null || page.state.leg !== leg) return;
        readout.textContent = message;
        diagnostics.setState(message);
      } });
  }

  /**
   * The walker probe of the gene of an address, after its chart search: on
   * the framework shown, for the task that Illuminate makes with the run
   * settings (makeTask), so that the first Illuminate of the gene finds the
   * result and probes no more.  The result goes through the settings store,
   * which holds it for the visit and writes it to the browser's storage
   * only with the reader's consent.  The readout gives the steps of the
   * probe, and then its text from before the probe again.  After a failure,
   * the readout also says that Illuminate measures again.  stated is true
   * when the run settings state the walker count, which is then not
   * measured.
   * @param {import("./store.js").Address} address
   * @returns {Promise<{walkers: number, cached: boolean, stated: boolean}>}
   */
  async function probeGene(address) {
    const before = readout.textContent ?? "";
    /** The last text that the probe wrote in the readout. */
    let said = before;
    /** @type {string|null} */
    let failure = null;
    try {
      const framework = view.framework;
      const kernels = view.kernels;
      if (!framework || !kernels) throw new Error("the page shows no chart");
      const task = completeTask(framework, await makeTask(framework, address.gene, runPanel.requestedNow()));
      const { walkers, cached, fit } = await fitWalkerCount(opened.device, kernels, arithmetic, framework, task,
        { adapterInfo: opened.adapterInfo, storage: settings.storage, report: (event) => {
          const message = probeMessage(event);
          // A notice of the page in the readout stays.
          if (message === null || readout.textContent !== said) return;
          readout.textContent = said = message;
        } });
      return { walkers, cached, stated: fit.source === "stated" };
    } catch (error) {
      failure = error instanceof Error ? error.message : String(error);
      throw error;
    } finally {
      if (readout.textContent === said) {
        readout.textContent = failure === null ? before
          : `${before} The GPU probe failed (${failure}); Illuminate measures the walker count again.`;
      }
    }
  }

  /**
   * The header of a saved state that this device makes for a kept survey.
   * The walker count and the pool's capacity are those of the saved state:
   * they are known only when a backend opens, and reopen compares them then.
   * @param {import("./store.js").SurveyEntry} entry
   * @param {import("./backend.js").SavedState} saved
   * @returns {import("./backend.js").SavedStateHeader}
   */
  function headerHere(entry, saved) {
    return { format: SAVED_STATE_FORMAT, version: SAVED_STATE_VERSION,
      adapter: adapterIdentity(opened.device, opened.adapterInfo), arithmetic: arithmetic.name,
      walkers: saved.header.walkers, capacity: saved.header.capacity,
      taskDigest: entry.task?.task_digest, frameworkDigest: entry.framework.framework_digest };
  }

  // The page opens empty: the reader opens alignments or chooses an example.
  root.classList.add("empty");
  commands.apply();
}

main();
