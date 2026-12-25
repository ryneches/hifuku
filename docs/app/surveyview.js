// The view of the survey shown on the application page: the framework on
// its chart, the session of the survey, the chart's cells and places, the
// trace and the tree of a niche, the progress, and the readout of each
// checkpoint, pause and end.  It draws what the leg runner (runner.js) and
// the navigation (navigation.js) give it, and the selection of a niche or a
// pin.  It reads the page state, and holds no lifecycle state.
import { continueSettings } from "./controls.js";
import { checkpointsOf } from "./address.js";
import { downloadStem, surveyJson } from "./format.js";
import { makeTask, parseTask, placementOfGene, prepareFramework } from "./inputs.js";
import { pinKey, pinOfKey } from "./layers.js";
import { readCheckpoint, Session } from "./session.js";
import { addressKey, METRIC_LABELS } from "./store.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").SurveyEntry} SurveyEntry */
/** A model of a widget. @typedef {{get(name: string): any, set(name: string, value: any): void,
 *   on(name: string, listener: () => void): void, receive(message: any): void}} Model */
/**
 * What the view uses.  chart, trace and tree are the models of the
 * widgets.  diagnostics is the Diagnostics tool.  link is the channel of the
 * widgets' group, and pins are the labels beside the trace and tree
 * headings.  layout reveals a selection and holds the canvas area.  root is
 * the page.  readout, announce, progress, bar, genePin and pickerLabel are
 * the page's lines and labels.  commands are the commands of the page
 * (commands.js), and run the run settings (runpanel.js).  legs, nav, page
 * and spanning give the leg runner, the navigation, the page state and the
 * spanning-tree region.  loading holds the layers of trees.  kernels loads
 * the kernels of the device.  engine names the engine, the adapter and the
 * arithmetic of the surveys.  showMemory draws the memory figures, and
 * showSurveys draws the Surveys tool.
 * @typedef {{chart: Model, trace: Model, tree: Model,
 *   diagnostics: ReturnType<typeof import("./diagnostics.js").createDiagnostics>,
 *   link: {publish(event: any): void, subscribe(listener: (event: any) => void): void},
 *   pins: HTMLElement[], layout: {reveal(): void, canvasArea: HTMLElement}, root: HTMLElement,
 *   readout: HTMLElement, announce: {urgent(text: string): void, progress(text: string): void},
 *   progress: HTMLElement, bar: HTMLElement, genePin: HTMLElement, pickerLabel: HTMLElement,
 *   commands: {gene: HTMLSelectElement, nameParts(address: Address): any, apply(): void, newPress(): void},
 *   run: ReturnType<typeof import("./runpanel.js").createRunPanel>,
 *   legs(): ReturnType<typeof import("./runner.js").createRunner>,
 *   nav(): {readonly shown: Address|null},
 *   page(): {readonly state: import("./lifecycle.js").PageState},
 *   spanning(): ReturnType<typeof import("./tree.js").createTree>,
 *   loading: {showLayers(): void, pinName(id: string, index: number): string,
 *     pinEntry(id: string, index: number): {newick: string, caption: string}},
 *   kernels(): Promise<import("./gpu/kernels.js").Kernels>,
 *   engine: {engine: string, adapter: string, arithmetic: string},
 *   showMemory(): void, showSurveys(): void}} SurveyViewDeps
 */

/** The size of a log-likelihood from which the page shows it as a whole number. */
const LOGL_WHOLE = 100;

/**
 * A log-likelihood as text, with a true minus sign: a whole number when its
 * size is LOGL_WHOLE or more, where the decimals tell a reader little, else
 * to two decimals.
 * @param {number} v
 */
export const loglText = (v) =>
  (Math.abs(v) >= LOGL_WHOLE ? Math.round(v).toFixed(0) : v.toFixed(2)).replace("-", "−");

/**
 * The tree's caption: when the tree is from, and its log-likelihood.  The
 * headings of the trace and the tree name the niche.
 * @param {string} when  "Latest", or the variations of a checkpoint
 * @param {number|undefined} logl
 */
function caption(when, logl) {
  return logl === undefined ? when : `${when} · log-likelihood ${loglText(logl)}`;
}

/**
 * Make the view of the survey shown.
 * @param {SurveyViewDeps} deps
 */
export function createSurveyView(deps) {
  const { chart: chartModel, trace: traceModel, tree: treeModel, diagnostics, link, readout, announce, progress,
    bar, commands, run } = deps;
  const { gene } = commands;
  const runSettings = run.settings;
  /** @type {any} */
  let framework = null;
  /** @type {import("./gpu/kernels.js").Kernels|null} */
  let kernels = null;
  /** What the page keeps of the survey shown.  A new address gets a new one. */
  let session = new Session();
  /** The task of framework.json (makeTask) that the survey shown was made from, or null. @type {any} */
  let exportedTask = null;
  /** The run parameters of the last open from the seed, whose seed the survey uses once it opens. @type {any} */
  let askedTask = null;
  /**
   * The walker fit of the survey shown, as diagnostics.setFit takes it, or null.
   * @type {{fit: any, grid: {n_side: number}, cell: number}|null}
   */
  let fitShown = null;
  /** The raise of the budget at the next Continue after the budget (continueSettings). */
  let raise = 0;
  /** The seed of the survey that runs, or of the last one. @type {number|null} */
  let seedUsed = null;
  /**
   * The throughput clock of the leg that runs: the time of the last
   * checkpoint or resume, the variations at the last checkpoint, and the
   * seconds of the run.
   */
  const throughput = { clock: 0, lastIters: 0, runSeconds: 0 };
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
  const surveyKey = () => `${deps.page().state.leg} ${deps.nav().shown ? addressKey(/** @type {Address} */ (deps.nav().shown)) : ""}`;

  /**
   * Keep a survey (at a pause or at the end): its download, the traces with
   * titles, and the elites' trees.  The page statechart then asks for the
   * spanning tree of these elites (askTree).
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   */
  function keep(task, result) {
    keepOutput(task, result);
    showTraces(result.elites);
  }

  /**
   * Keep a survey's download and its elites' trees in the session.  A
   * quartet survey's JSON holds the placement of its gene.  The JSON holds
   * the id of the data set of the address shown, where the survey was made.
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   */
  function keepOutput(task, result) {
    session.finish(result.elites, surveyJson(framework, task, result, deps.engine,
      framework.metric === "quartet" ? placementOfGene(framework, task.gene) : null, deps.nav().shown?.dataset ?? null));
  }

  /**
   * Show the traces of the session and the trees of a survey's elites.
   * @param {import("./driver.js").SurveyResult["elites"]} elites
   */
  function showTraces(elites) {
    traceModel.set("series", Object.fromEntries([...session.traces].map(([key, t]) =>
      [key, { x: t.iters, y: t.logl, title: `Niche (${key.replace(",", ", ")})` }])));
    treeModel.set("trees", Object.fromEntries(elites.filter((e) => e.newick).map((e) =>
      [`${e.i},${e.j}`, { newick: /** @type {string} */ (e.newick), caption: caption("Latest", e.logl) }])));
  }

  /**
   * Show a framework on one of its charts.
   * @param {any} shown
   */
  async function showFramework(shown) {
    framework = shown;
    // A gene's task is made when its survey starts (launch); the chart needs
    // only the gene's niche side (selectGene).
    // One set of kernels serves every framework.
    kernels ??= await deps.kernels();
    chartModel.set("support", framework.constants.wendland_support_factor);
    // The layers' trees have their places on this framework's chart.
    deps.loading.showLayers();
    selectGene();
  }

  function selectGene() {
    // The gene with the framework's run parameters: what the chart's grid
    // follows (parseTask), before its task is made.
    const task = { gene: gene.value, inputs: { requested: framework.requested } };
    deps.genePin.textContent = task.gene;
    // A tree saved from the tree tool is named by the data set, the metric,
    // the gene, the chart and the niche.
    const shown = deps.nav().shown;
    if (shown) treeModel.set("download", downloadStem(commands.nameParts(shown)));
    deps.pickerLabel.textContent = `${shown ? METRIC_LABELS[shown.metric] : ""} · ${task.gene} · ${framework.chart.label}`;
    // A new address or run starts a new survey: nothing of the last survey's
    // traces, trees or download may be shown or saved as this one's.  The
    // last survey's session stays with its entry in the store.  The page
    // state releases the backend of a live survey before (release).
    session = new Session();
    exportedTask = null;
    fitShown = null;
    diagnostics.clearFit();
    clearSelection();
    bar.style.width = "0";
    // The run's checkpoints follow the walker count this device holds, which
    // is known once the backend is open (start).
    progress.setAttribute("aria-valuemax", "1");
    progress.setAttribute("aria-valuenow", "0");
    // The niche side, settled from the chart and the gene when the task asks
    // for it (parseTask), so the chart is drawn on the survey's grid.
    chartModel.set("geometry", { vertices: prepareFramework(framework).chart.vertices,
      origin: task.inputs.requested.origin, cell: parseTask(framework, task).cell,
      labels: framework.chart.anchors });
    chartModel.set("places", new Float32Array(0));
    chartModel.set("cells", new Int32Array(0));
    chartModel.set("values", new Float32Array(0));
    deps.spanning().clear();
    playKey = null;
    traceModel.set("playhead", null);
    traceModel.set("series", {});
    treeModel.set("trees", {});
    treeModel.set("requested", null);
    commands.apply();
  }

  /**
   * The chart view now: the filled cells, their values and places, the
   * places of the last checkpoint, and the minimum spanning tree drawn with
   * its line in the diagnostics.
   * @returns {NonNullable<SurveyEntry["view"]>}
   */
  const viewNow = () => ({ cells: chartModel.get("cells"), values: chartModel.get("values"),
    places: chartModel.get("places"), lastPlaces: deps.spanning().places, links: chartModel.get("links"),
    mst: deps.spanning().line });

  /**
   * Draw a kept survey of a kind as it was left: its framework, its
   * session, its chart view with its minimum spanning tree, its traces, the
   * trees of its elites and its walker fit, with the readout of its kind.  A
   * survey whose leg failed has no result, and shows its chart and traces
   * only.  The navigation (navigation.js) finds the kind.
   * @param {SurveyEntry} entry
   * @param {import("./navigation.js").KeptKind} kind
   */
  async function showKept(entry, kind) {
    await showFramework(entry.framework);
    const result = entry.result;
    session = entry.session;
    exportedTask = entry.task;
    fitShown = entry.fit;
    Object.assign(runSettings, entry.runSettings);
    raise = entry.raise;
    seedUsed = entry.seedUsed;
    if (entry.view) {
      chartModel.set("places", entry.view.places);
      chartModel.set("cells", entry.view.cells);
      chartModel.set("values", entry.view.values);
      chartModel.set("links", entry.view.links);
      deps.spanning().place(entry.view.lastPlaces);
      deps.spanning().show(entry.view.mst);
    }
    if (fitShown) diagnostics.setFit(fitShown.fit, fitShown.grid, fitShown.cell);
    showTraces(result?.elites ?? []);
    if (!result) {
      commands.apply();
      diagnostics.setState("failed");
      readout.textContent = "This survey failed and cannot go on. Its chart and traces show as it last ran. " +
        "Restart begins it again.";
      return;
    }
    const { index, of } = checkpointsOf(result, runSettings.budget);
    bar.style.width = `${Math.min(100, (100 * index) / of)}%`;
    progress.setAttribute("aria-valuemax", String(of));
    progress.setAttribute("aria-valuenow", String(index));
    commands.apply();
    const elites = `${result.elites.length} elites`;
    if (kind === "readonly") {
      diagnostics.setState("read-only");
      readout.textContent = `Read-only at checkpoint ${index} of ${of}, ${elites}. ${entry.readOnly} ` +
        "Restart begins it again on this device.";
      announce.urgent(readout.textContent);
    } else if (kind === "paused") {
      diagnostics.setState("paused");
      readout.textContent = `Paused at checkpoint ${index} of ${of}, ${elites}. Resume goes on with the survey, ` +
        "with the budget and tau of the run settings; Restart begins it again.";
    } else if (kind === "finished") {
      diagnostics.setState(result.stopReason === "halted" ? "the halt rule stopped the survey" : "budget used");
      readout.textContent = `${result.stopReason === "halted" ? "The halt rule stopped the survey"
        : "The survey used its whole budget"} at checkpoint ${index}, ${elites}. Continue runs it on.`;
    } else {
      diagnostics.setState("ended");
      readout.textContent = `This survey ended at checkpoint ${index} (${result.stopReason}), ${elites}, ` +
        "and cannot go on. Restart begins it again.";
    }
  }

  /**
   * The task of an open of the leg runner.  An open from the seed makes a
   * new task with the run settings (makeTask).  A reopen uses the task of
   * the kept survey shown.
   * @param {"seed"|"saved"} from
   */
  async function taskOf(from) {
    if (from === "saved") return exportedTask;
    const asked = run.requestedNow();
    const exported = await makeTask(framework, gene.value, asked);
    exportedTask = exported;
    askedTask = asked;
    diagnostics.clearFit();
    deps.spanning().show({ note: "none" });
    return exported;
  }

  /**
   * Show that the survey failed.
   * @param {unknown} error
   */
  function showFailure(error) {
    readout.textContent = `The survey failed: ${error instanceof Error ? error.message : String(error)}`;
    diagnostics.setState("failed");
    announce.urgent(readout.textContent);
  }

  /**
   * The checkpoints of the budget of a task, which a pause or Continue can
   * change.
   * @param {any} task  the task sized to the walker count of the device
   */
  const ofBudget = (task) => Math.max(1, Math.floor(runSettings.budget / task.per_checkpoint));

  /**
   * Draw the carry of a survey on a new leg (Resume of a kept paused
   * survey, or Continue).  The trees and the download of the pause or the
   * end are not those of the leg that goes on.  Continue sets the settings
   * of the next leg by why the survey stopped (continueSettings).
   */
  function goOn() {
    const legs = deps.legs();
    const result = legs.outcome?.result;
    const task = legs.backend?.task;
    if (result && task && result.stopReason !== "paused") {
      const done = result.history.at(-1)?.[0] ?? 0;
      const next = continueSettings(result.stopReason, done, runSettings, task.per_checkpoint, raise);
      Object.assign(runSettings, next.settings);
      raise = next.raise;
      run.draw();
    }
    session.trees = new Map();
    session.output = null;
    deps.spanning().goOn();
    if (result?.stopReason === "paused") readout.textContent = "Resuming...";
  }

  /**
   * Draw the start of a leg: the checkpoints of its budget and the running
   * state.  The throughput clock starts again.
   */
  function startLeg() {
    const task = deps.legs().backend?.task;
    if (task) progress.setAttribute("aria-valuemax", String(ofBudget(task)));
    diagnostics.setState("running");
    Object.assign(throughput, { clock: performance.now(), lastIters: 0, runSeconds: 0 });
  }

  /**
   * Draw the resume of the paused survey whose backend the page holds.  The
   * trees and the download of the pause are not those of the run that goes
   * on.  The throughput clock starts again from the resume.
   */
  function resumeView() {
    session.trees = new Map();
    session.output = null;
    deps.spanning().goOn();
    readout.textContent = "Resuming...";
    throughput.clock = performance.now();
    diagnostics.setState("running");
  }

  /**
   * Draw a result of the leg runner.  An open from the seed gives the run
   * settings of its task, its seed and its walker fit.  A pause or an end
   * keeps the survey (keep) and gives the reason in the readout.  A failed
   * reopen gives its error in the readout, and the kept survey stays as it
   * was.  Another failure shows the survey as failed.
   * @param {import("./runner.js").LegResult} result
   */
  function showLegResult(result) {
    if (result.kind === "opened") {
      if (result.from === "seed") {
        const b = result.backend;
        const t = b.task;
        raise = t.params.n_iters;
        seedUsed = askedTask?.seed ?? null;
        run.fill(t);
        if (b.fit) {
          fitShown = { fit: b.fit, grid: t.grid, cell: t.inputs.requested.cell };
          diagnostics.setFit(fitShown.fit, fitShown.grid, fitShown.cell);
        }
      }
      // The backend now holds the device memory of this survey.
      deps.showMemory();
    } else if (result.kind === "paused") {
      const r = result.result;
      keep(result.task, r);
      deps.showMemory();
      diagnostics.setState("paused");
      readout.textContent = `Paused at checkpoint ${r.history.length - 1} of ${ofBudget(result.task)}. ` +
        "Resume goes on with the survey, with the budget and tau of the run settings; " +
        "Restart begins it again.";
      announce.urgent(readout.textContent);
      // The run has paused, so the next press is a new one, however soon it
      // comes: it resumes the run.
      commands.newPress();
    } else if (result.kind === "ended") {
      const r = result.result;
      const reason = { halted: "The halt rule stopped the survey.", budget: "The survey used its whole budget.",
        stopped: "Stopped.", paused: "Paused.",
        "device-lost": `The GPU was lost (${r.lostMessage}). Reload the page to start again.`,
        "no-keys": "The seed tree did not land on the chart." }[r.stopReason];
      // A survey that stopped at its halt or its budget can be carried on.
      const carried = r.carry !== null && (r.stopReason === "halted" || r.stopReason === "budget");
      const next = !carried ? ""
        : r.stopReason === "halted" ? " Continue runs it on to its budget, with the halt off."
          : " Continue raises its budget and runs on.";
      readout.textContent += ` ${reason} ${r.elites.length} elites in ${r.wallSeconds.toFixed(1)} s.${next}`;
      diagnostics.setState(reason.replace(/\.$/, "").toLowerCase());
      announce.urgent(`${reason} ${r.elites.length} elites.`);
      keep(result.task, r);
      deps.showMemory();
    } else if (result.step === "open" && result.from === "saved") {
      const error = result.error;
      readout.textContent = `The page could not do that: ${error instanceof Error ? error.message : String(error)}`;
    } else {
      showFailure(result.error);
    }
  }

  /**
   * Draw a checkpoint of the live leg: the places of the elites, the
   * filled niches and their trees, the throughput, the progress and the
   * readout.  The device reads come before the next submission, which the
   * driver holds until this returns.  It gives true when the checkpoint
   * read the elites.  After a read, a leg that is no longer live draws
   * nothing.
   * @param {import("./driver.js").Checkpoint} cp
   * @param {import("./runner.js").LegView} leg
   * @returns {Promise<boolean>}
   */
  async function drawCheckpoint(cp, leg) {
    const b = leg.backend;
    // The task sized to the walker count this device holds.
    const task = b.task;
    // Each elite's place, for the contour view.
    const places = cp.map ? await b.readPlaces() : null;
    if (!leg.live()) return false;
    // The filled niches, and the trees of the niches whose elite changed,
    // for the trace's playhead, read at the same point.
    const mapped = cp.map ? await readCheckpoint(session, cp.map, task.grid.n_off, (keys) => b.readTrees(keys)) : null;
    if (!leg.live()) return false;
    const now = performance.now();
    const seconds = (now - throughput.clock) / 1000;
    throughput.clock = now;
    throughput.runSeconds += seconds;
    diagnostics.setThroughput((cp.iters - throughput.lastIters) / seconds, cp.iters / throughput.runSeconds,
      cp.nFilled);
    throughput.lastIters = cp.iters;
    if (mapped) {
      const { cells, values, byKey } = mapped;
      // The place of each cell's elite, in the order of the cells.
      const placed = new Float32Array(cells.length).fill(NaN);
      /** The place of each filled niche's elite, for the spanning tree.  @type {Map<string, number[]>} */
      const elitePlaces = new Map();
      for (let k = 0; k < cells.length / 2; k++) {
        const key = `${cells[2 * k]},${cells[2 * k + 1]}`;
        const lam = places?.get(key);
        if (lam) {
          placed[2 * k] = lam[0]; placed[2 * k + 1] = lam[1];
          elitePlaces.set(key, [lam[0], lam[1]]);
        }
      }
      deps.spanning().place(elitePlaces);
      chartModel.set("places", placed);
      chartModel.set("cells", cells);
      chartModel.set("values", values);
      // The page statechart asks for the spanning tree of these elites at
      // CHECKPOINT (askTree).
      session.recordRead(cp.iters, mapped);
      traceModel.receive({ kind: "extend",
        points: [...byKey].map(([key, v]) => [key, cp.iters, v]) });
      // The survey's row gives its elite count at this checkpoint.
      deps.showSurveys();
      // A tree read during the run is the elite of an earlier checkpoint, so
      // the tree widget asks again for the one it shows.
      treeModel.set("trees", {});
    }
    const of = ofBudget(task);
    bar.style.width = `${Math.min(100, (100 * cp.index) / of)}%`;
    progress.setAttribute("aria-valuemax", String(of));
    progress.setAttribute("aria-valuenow", String(cp.index));
    // A run that waits for its leave keeps the message of the save.
    if (!leg.leaving()) {
      readout.textContent = `Checkpoint ${cp.index} of ${of}: ` +
        `${cp.iters.toLocaleString()} variations, ${cp.nFilled} niches, ` +
        `best log-likelihood ${loglText(cp.best)}` +
        (cp.beta === null ? "" : `, growth exponent ${cp.beta.toFixed(3)}`) + ".";
    }
    announce.progress(`Checkpoint ${cp.index} of ${of}, ${cp.nFilled} niches, ` +
      `best log-likelihood ${loglText(cp.best)}.`);
    return mapped !== null;
  }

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
    const trace = head ? session.traceOf(head.key) : undefined;
    const at = head && trace ? trace.iters.indexOf(head.x) : -1;
    chartModel.set("mark", head && trace && at >= 0 ? { key: head.key, value: trace.logl[at] } : null);
    if (key === null || key === undefined) return;
    const asked = surveyKey();
    const entry = await entryFor(key);
    if (asked !== surveyKey()) return;
    treeModel.receive({ kind: "tree", key, entry });
  });

  return {
    /** The framework shown, or null. */
    get framework() { return framework; },
    /** The kernels of the device, once a framework shows. */
    get kernels() { return kernels; },
    /** The session of the survey shown. */
    get session() { return session; },
    /** The seed of the survey that runs, or of the last one. */
    get seed() { return seedUsed; },
    /** The survey shown, as the navigation keeps it (navigation.js, ShownSurvey). */
    survey: () => ({ framework, task: exportedTask, session, view: viewNow(), runSettings, raise, seedUsed,
      fit: fitShown }),
    /** Put a copy of the session shown in its place. */
    copySession: () => { session = session.copy(); },
    /**
     * The variation count and the tree of a niche's elite, for the spanning
     * tree.  At a checkpoint, the trees of the niches as the run read them.
     * At a pause or the end of a leg, the trees of the elites that the page
     * keeps (keep), at the variations of the leg's last checkpoint.
     * @param {"checkpoint"|"stop"} at
     * @returns {{iters: number, treeOf: (key: string) => string|undefined}}
     */
    elites: (at) => (at === "checkpoint"
      ? { iters: throughput.lastIters, treeOf: (key) => session.history.get(key)?.newick.at(-1) }
      : { iters: deps.legs().outcome?.result.history.at(-1)?.[0] ?? 0, treeOf: (key) => session.trees.get(key) }),
    showFramework, showKept, selectGene, keepOutput, taskOf, goOn, startLeg, resumeView, showLegResult,
    drawCheckpoint,
  };
}
