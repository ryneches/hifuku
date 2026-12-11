// The Hifuku application page: choose an example and a gene, illuminate it
// live on its chart, pause and resume it, and download the survey.

import { Backend } from "./backend.js";
import { createAnnouncer } from "./announce.js";
import { controlsFor, nextState } from "./controls.js";
import { createDiagnostics, probeMessage } from "./diagnostics.js";
import { createTools, ICONS } from "./tools.js";
import { createPause, runSurvey } from "./driver.js";
import { loadFramework, surveyJson } from "./format.js";
import { Session } from "./session.js";
import { chooseArithmetic, GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { createModel, mount } from "./widgets/host.js";
import { channel } from "./widgets/link.js";
import simplex from "./widgets/simplex/simplex.js";
import trace from "./widgets/trace/trace.js";
import tree from "./widgets/tree/tree.js";

const EXAMPLES = {
  synthetic_2d: "Three simulated genes (8 taxa)",
  ncldv_markers: "Ten Nucleocytoviricota marker genes (49 taxa)",
};
const data = (/** @type {string} */ path) => new URL(`./data/${path}`, import.meta.url).href;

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
 * The text of the page's help note, taken out of the note, for the help
 * tool; the note itself is removed.  Null when the page has none.
 * @returns {HTMLElement|null}
 */
function helpText() {
  const note = document.querySelector(".hifuku-help");
  if (!note) return null;
  const body = el("div", { class: "help-text" });
  body.append(...Array.from(note.children).filter((c) => !c.classList.contains("admonition-title")));
  note.remove();
  return body;
}

async function main() {
  const root = /** @type {HTMLElement} */ (document.getElementById("app"));
  const status = el("p", { class: "status" }, ["Looking for a WebGPU device..."]);
  root.append(status);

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
    return;
  }
  const adapter = [opened.adapterInfo.vendor, opened.adapterInfo.device || opened.adapterInfo.description]
    .filter(Boolean).join(" ");
  status.textContent = `Running on ${adapter || "this GPU"}, float-float arithmetic ${arithmetic.name}.`;
  status.remove();

  const example = /** @type {HTMLSelectElement} */ (el("select", {},
    Object.entries(EXAMPLES).map(([k, v]) => el("option", { value: k }, [v]))));
  const gene = /** @type {HTMLSelectElement} */ (el("select"));
  const go = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button md-button--primary", type: "button" }, ["Illuminate"]));
  const restart = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", hidden: "" }, ["Restart"]));
  const save = /** @type {HTMLButtonElement} */ (el("button",
    { class: "md-button", type: "button", disabled: "" }, ["Download JSON"]));
  const readout = el("p", { class: "readout" }, ["Choose an example and a gene."]);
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
  // The page as an application: the commands along the top, the chart as
  // the canvas, the tools in a column at its right with the rail that opens
  // them, and the readout along the bottom.
  const canvasArea = el("div", { class: "canvas" }, [genePin, chartBox]);
  const side = el("div", { class: "side", "aria-label": "Tools" });
  const rail = el("nav", { class: "rail", "aria-label": "Tools" });
  root.append(
    el("div", { class: "controls" }, [el("label", {}, ["Example ", example]),
      el("label", {}, ["Gene ", gene]), el("div", { class: "actions" }, [go, restart, save])]),
    progress,
    el("div", { class: "workspace" }, [canvasArea, side, rail]),
    el("div", { class: "statusbar" }, [readout, status]),
    spoken);
  root.classList.add("started");
  // On a wide screen the readout is one line, cut short when it is long; its
  // title holds the whole text.
  new MutationObserver(() => { readout.title = readout.textContent ?? ""; })
    .observe(readout, { childList: true, characterData: true, subtree: true });
  // The narrow layout: a scrolling page, with the tools in a bottom sheet.
  // The width is Material's breakpoint for its sidebars, as in app.css.
  const narrow = window.matchMedia("(max-width: 59.9375em)");
  const help = helpText();
  /** Set by the bottom sheet below, once it exists. */
  let onTools = (/** @type {Set<string>} */ _open) => {};
  let onRail = (/** @type {string} */ _id) => false;
  const tools = createTools(rail, side, [
    { id: "trace", title: "Trace", icon: ICONS.trace, body: traceBox },
    { id: "tree", title: "Tree", icon: ICONS.tree, body: treeBox, extra: [labelsToggle], grow: true },
    { id: "diagnostics", title: "Diagnostics", icon: ICONS.diagnostics, body: diagnostics.element },
    ...(help ? [{ id: "help", title: "Help", icon: ICONS.help, body: help }] : []),
  ], { defaults: ["trace", "tree", "help"], onChange: (open) => onTools(open), onPress: (id) => onRail(id) });

  // On a wide screen the application fills the window below the site's
  // header, and the page does not scroll.  The chart is as large as its
  // area allows, keeping its shape.
  const fitWindow = () => {
    root.style.setProperty("--app-top", `${Math.round(root.getBoundingClientRect().top + window.scrollY)}px`);
  };
  fitWindow();
  window.addEventListener("resize", fitWindow);
  const fitChart = () => {
    const canvas = /** @type {HTMLCanvasElement|null} */ (chartBox.querySelector("canvas.simplex"));
    if (!canvas) return;
    const { width, height } = canvasArea.getBoundingClientRect();
    const shape = canvas.width / canvas.height;
    const size = narrow.matches ? width : Math.min(width, height * shape);
    canvas.style.maxWidth = "none";
    canvas.style.width = `${Math.max(120, Math.floor(size))}px`;
  };
  new ResizeObserver(fitChart).observe(canvasArea);

  // The three widgets share one group, so a hover or a click on the chart
  // reaches the trace and the tree in the page.  This code feeds their models.
  const GROUP = "hifuku-app";
  const chartModel = createModel({ geometry: null, cells: new Int32Array(0),
    values: new Float32Array(0), selected: null, group: GROUP });
  const traceModel = createModel({ series: {}, fallback: null, compact: true,
    labels: { x: "variations", y: "log-likelihood" },
    empty: "Hover over a niche to see how its best log-likelihood rose.", group: GROUP });
  const treeModel = createModel({ trees: {}, requested: null, labels: false, group: GROUP });
  await mount(simplex, chartBox, chartModel);
  fitChart();
  await mount(trace, traceBox, traceModel);
  await mount(tree, treeBox, treeModel);
  labelsBox.addEventListener("change", () => treeModel.set("labels", labelsBox.checked));

  // A hover shows a niche's trace and tree; a click selects the niche, and
  // the trace and tree follow it until the selection is cleared.  On a
  // narrow screen the tools are in a bottom sheet, which shows the
  // selection: a tap selects and opens it, and closing it clears the
  // selection.  A button of the rail opens the sheet too.
  const close = el("button", { class: "md-button sheet-close", type: "button",
    "aria-label": "Close the tools" }, ["Close"]);
  // On a narrow screen the sheet is a dialog that does not block the page.
  // The roles are set only there, so a wide layout has no stray dialog.
  const sheetRoles = () => {
    if (narrow.matches) {
      side.setAttribute("role", "dialog");
      side.setAttribute("aria-modal", "false");
    } else {
      for (const name of ["role", "aria-modal"]) side.removeAttribute(name);
    }
  };
  sheetRoles();
  narrow.addEventListener("change", sheetRoles);
  side.prepend(el("div", { class: "sheet-head" }, [el("span", { class: "grip" }), close]));
  const link = channel(GROUP);
  /** The labels beside the trace and tree headings that name the selected niche. */
  const pins = [tools.pin("trace"), tools.pin("tree")];
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
  /**
   * Open the sheet below the chart: the sheet takes the height that the chart
   * leaves when it sits just below the page header, and the page scrolls the
   * chart there if the sheet would cover part of it.
   */
  const openSheet = () => {
    const margin = parseFloat(getComputedStyle(chartBox).scrollMarginTop) || 0;
    side.style.setProperty("--chart-room", `${Math.ceil(chartBox.getBoundingClientRect().height + margin)}px`);
    side.classList.add("open");
    const chartAt = chartBox.getBoundingClientRect();
    if (chartAt.top < margin || chartAt.bottom > window.innerHeight - side.offsetHeight) {
      chartBox.scrollIntoView({ block: "start", behavior: reduceMotion.matches ? "auto" : "smooth" });
    }
  };
  /** @type {string|null} */
  let selectedKey = null;
  const clearSelection = () => { if (selectedKey !== null) link.publish({ kind: "select", key: null }); };
  link.subscribe((event) => {
    if (event.kind !== "select") return;
    selectedKey = event.key;
    for (const pin of pins) pin.textContent = event.key === null ? "" : `Niche (${event.key.replace(",", ", ")})`;
    if (event.key === null) side.classList.remove("open");
    else if (narrow.matches) openSheet();
  });
  const closeSheet = () => {
    side.classList.remove("open");
    clearSelection();
  };
  close.addEventListener("click", closeSheet);
  // On a narrow screen a tool opened from the rail shows in the sheet.  With
  // the sheet closed, a press of the rail opens the sheet with that tool in
  // it, whether or not the tool was open.
  onTools = (open) => {
    if (!narrow.matches) return;
    if (open.size > 0) openSheet();
    else closeSheet();
  };
  onRail = (id) => {
    if (!narrow.matches || side.classList.contains("open")) return false;
    if (tools.isOpen(id)) openSheet();
    else tools.open(id);
    return true;
  };
  let touchY = 0;
  let atTop = true;
  side.addEventListener("touchstart", (e) => {
    touchY = e.touches[0].clientY;
    atTop = side.scrollTop === 0;
  }, { passive: true });
  side.addEventListener("touchend", (e) => {
    // A downward swipe that starts at the top of the sheet closes it; one that
    // starts lower scrolls the sheet back up.
    if (atTop && e.changedTouches[0].clientY - touchY > 60) closeSheet();
  });
  narrow.addEventListener("change", () => {
    if (!narrow.matches) side.classList.remove("open");
    fitWindow();
    fitChart();
  });
  // Escape clears the selection anywhere on the page but in a text field.
  document.addEventListener("keydown", (e) => {
    const target = /** @type {HTMLElement} */ (e.target);
    if (e.key === "Escape" && !["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) clearSelection();
  });
  // A click on the canvas area, outside the chart, also clears the selection.
  canvasArea.addEventListener("click", (e) => { if (e.target !== root.querySelector("canvas.simplex")) clearSelection(); });

  /** @type {any} */
  let framework = null;
  /** @type {Kernels|null} */
  let kernels = null;
  /** @type {Backend|null} */
  let backend = null;
  const session = new Session();
  /** @type {AbortController|null} */
  let control = null;
  let pause = createPause();
  /** The run that is going or paused, until it ends. @type {Promise<void>|null} */
  let current = null;
  let deviceLost = false;
  /** Advanced by each new gene or run, so a late result can tell it is stale. */
  let generation = 0;
  /** Restart the throughput clock of the run that goes on after a pause. */
  let restartClock = () => {};
  /** @type {import("./controls.js").RunState} */
  let state = "ready";
  /** True while an action is under way: a discard, a load, or a start. */
  let busy = false;
  /** When the primary button was last pressed, so that a double click is one press. */
  let pressedAt = -Infinity;
  /** A press of the primary button this soon after the last one is ignored. */
  const SETTLE_MS = 500;

  /** Draw the controls of the state.  While an action is under way, none is enabled. */
  function apply() {
    const c = controlsFor(state);
    go.textContent = c.primary.label;
    go.disabled = !c.primary.enabled || deviceLost || busy;
    go.classList.toggle("running", c.primary.animated);
    progress.classList.toggle("running", c.primary.animated);
    restart.hidden = !c.restart || deviceLost;
    restart.disabled = busy;
    save.disabled = !c.download || !session.output || busy;
    example.disabled = gene.disabled = !c.selectors || busy;
  }
  /** @param {import("./controls.js").RunEvent} event */
  function move(event) {
    state = nextState(state, event);
    apply();
  }

  /**
   * Do one action of the user, with every control disabled until it ends.
   * A click that comes while an action is under way is ignored, and an error
   * goes to the readout.
   * @param {() => Promise<void>|void} action
   */
  async function act(action) {
    if (busy) return;
    busy = true;
    apply();
    try {
      await action();
    } catch (error) {
      readout.textContent = `The page could not do that: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      busy = false;
      apply();
    }
  }
  opened.lost.then(() => { deviceLost = true; apply(); });

  /**
   * The filled niches of a checkpoint map, as the simplex widget's fields,
   * and each niche's value by key.
   * @param {{r0: number, c0: number, rows: number, cols: number, values: Float64Array}} map
   * @param {number} nOff
   */
  function cellsOf(map, nOff) {
    /** @type {number[]} */
    const ij = [];
    /** @type {Map<string, number>} */
    const byKey = new Map();
    for (let r = 0; r < map.rows; r++) {
      for (let c = 0; c < map.cols; c++) {
        const v = map.values[r * map.cols + c];
        if (Number.isNaN(v)) continue;
        const i = map.r0 + r - nOff, j = map.c0 + c - nOff;
        ij.push(i, j);
        byKey.set(`${i},${j}`, v);
      }
    }
    return { cells: Int32Array.from(ij), values: Float32Array.from(byKey.values()), byKey };
  }

  /** @param {number} i @param {number} j @param {number|undefined} logl */
  function caption(i, j, logl) {
    return `The elite of niche (${i}, ${j})` +
      (logl === undefined ? "." : `, log-likelihood ${logl.toFixed(2)}.`);
  }

  /**
   * Keep a survey (at a pause or at the end): its download, the traces with
   * titles, and the elites' trees.
   * @param {any} task
   * @param {import("./driver.js").SurveyResult} result
   */
  function keep(task, result) {
    session.finish(result.elites, surveyJson(framework, task, result,
      { engine: "wgsl-browser", adapter, arithmetic: arithmetic.name }));
    traceModel.set("series", Object.fromEntries([...session.traces].map(([key, t]) =>
      [key, { x: t.iters, y: t.logl, title: `Niche (${key.replace(",", ", ")})` }])));
    treeModel.set("trees", Object.fromEntries(result.elites.filter((e) => e.newick).map((e) =>
      [`${e.i},${e.j}`, { newick: /** @type {string} */ (e.newick), caption: caption(e.i, e.j, e.logl) }])));
  }

  async function loadExample() {
    readout.textContent = "Loading...";
    framework = await loadFramework(data(`examples/${example.value}/framework.json`));
    kernels = await Kernels.load(data(`examples/${example.value}/kernels-${arithmetic.name}.json`));
    const assigned = new Set(framework.chart.genes);
    gene.replaceChildren(...framework.tasks.map((/** @type {any} */ t) =>
      el("option", { value: t.gene }, [assigned.has(t.gene) ? `${t.gene} (assigned)` : t.gene])));
    selectGene();
    readout.textContent = `Chart of ${framework.chart.anchors.join(", ")}. ` +
      "Genes marked assigned are the ones this chart suits best; any gene can be illuminated on it.";
  }

  function selectGene() {
    const task = framework.tasks.find((/** @type {any} */ t) => t.gene === gene.value);
    genePin.textContent = task.gene;
    // A new gene or example starts a new run: nothing of the last run's
    // traces, trees or survey may be shown or saved as this one's.
    generation += 1;
    backend?.release();
    backend = null;
    session.reset();
    clearSelection();
    bar.style.width = "0";
    // The run's checkpoints follow the walker count this device holds, which
    // is known once the backend is open (start).
    progress.setAttribute("aria-valuemax", "1");
    progress.setAttribute("aria-valuenow", "0");
    chartModel.set("geometry", { vertices: framework.chart.vertices,
      origin: task.inputs.requested.origin, cell: task.inputs.requested.cell,
      labels: framework.chart.anchors });
    chartModel.set("cells", new Int32Array(0));
    chartModel.set("values", new Float32Array(0));
    traceModel.set("series", {});
    treeModel.set("trees", {});
    treeModel.set("requested", null);
    apply();
  }

  /**
   * End a run that is going or paused, and wait until it has ended, so that
   * its backend can be released.  Its result is then ignored.
   */
  async function discard() {
    if (!current) return;
    generation += 1;
    control?.abort();
    pause.resume();
    await current.catch(() => {});
    current = null;
  }

  /**
   * Start a new run of the selected gene from its seed.  It returns when the
   * run has started; current holds the run until it ends.
   * @param {"primary"|"restart"} event
   */
  async function start(event) {
    await discard();
    selectGene();
    move(event);
    const exported = framework.tasks.find((/** @type {any} */ t) => t.gene === gene.value);
    const asked = generation;
    pause = createPause();
    control = new AbortController();
    const signal = control.signal;
    const thisPause = pause;
    current = (async () => {
      try {
        diagnostics.clearFit();
        diagnostics.setState("opening the survey");
        readout.textContent = "Opening the survey...";
        backend = await Backend.open(opened.device, /** @type {Kernels} */ (kernels), arithmetic, framework, exported,
          { adapterInfo: opened.adapterInfo, report: (event) => {
            const message = probeMessage(event);
            if (message === null || asked !== generation) return;
            readout.textContent = message;
            diagnostics.setState(message);
          } });
        // The task sized to the walker count this device holds.
        const task = backend.task;
        progress.setAttribute("aria-valuemax", String(task.n_checkpoints));
        if (backend.fit) {
          diagnostics.setFit(backend.fit, backend.deviceBytes(), task.grid, task.inputs.requested.cell);
        }
        diagnostics.setState("running");
        // The throughput counts the time between checkpoints while the run
        // goes on; a pause restarts the clock.
        let clock = performance.now();
        let lastIters = 0;
        let runSeconds = 0;
        restartClock = () => { clock = performance.now(); diagnostics.setState("running"); };
        const result = await runSurvey(backend, framework, {
          signal, lost: opened.lost, pause: thisPause,
          onCheckpoint: (cp) => {
            if (asked !== generation) return;
            const now = performance.now();
            const seconds = (now - clock) / 1000;
            clock = now;
            runSeconds += seconds;
            diagnostics.setThroughput((cp.iters - lastIters) / seconds, cp.iters / runSeconds, cp.nFilled);
            lastIters = cp.iters;
            if (cp.map) {
              const { cells, values, byKey } = cellsOf(cp.map, task.grid.n_off);
              chartModel.set("cells", cells);
              chartModel.set("values", values);
              session.recordCheckpoint(cp.iters, byKey);
              traceModel.receive({ kind: "extend",
                points: [...byKey].map(([key, v]) => [key, cp.iters, v]) });
              // A tree read during the run is the elite of an earlier
              // checkpoint, so the tree widget asks again for the one it shows.
              treeModel.set("trees", {});
            }
            bar.style.width = `${(100 * cp.index) / task.n_checkpoints}%`;
            progress.setAttribute("aria-valuenow", String(cp.index));
            readout.textContent = `Checkpoint ${cp.index} of ${task.n_checkpoints}: ` +
              `${cp.iters.toLocaleString()} variations, ${cp.nFilled} niches, ` +
              `best log-likelihood ${cp.best.toFixed(2)}` +
              (cp.beta === null ? "" : `, growth exponent ${cp.beta.toFixed(3)}`) + ".";
            announce.progress(`Checkpoint ${cp.index} of ${task.n_checkpoints}, ${cp.nFilled} niches, ` +
              `best log-likelihood ${cp.best.toFixed(1)}.`);
          },
          onPause: (r) => {
            if (asked !== generation) return;
            keep(task, r);
            diagnostics.setState("paused");
            readout.textContent = `Paused at checkpoint ${r.history.length - 1} of ${task.n_checkpoints}. ` +
              "Resume goes on with the survey; Restart begins it again.";
            announce.urgent(readout.textContent);
            move("paused");
            // The run has paused, so the next press is a new one, however
            // soon it comes: it resumes the run.
            pressedAt = -Infinity;
          },
        });
        if (asked !== generation) return;
        const reason = { halted: "The halt rule stopped the survey.", budget: "The survey used its whole budget.",
          stopped: "Stopped.", paused: "Paused.",
          "device-lost": `The GPU was lost (${result.lostMessage}). Reload the page to start again.`,
          "no-keys": "The seed tree did not land on the chart." }[result.stopReason];
        readout.textContent += ` ${reason} ${result.elites.length} elites in ${result.wallSeconds.toFixed(1)} s.`;
        diagnostics.setState(reason.replace(/\.$/, "").toLowerCase());
        announce.urgent(`${reason} ${result.elites.length} elites.`);
        keep(task, result);
        move("finished");
      } catch (error) {
        if (asked !== generation) return;
        readout.textContent = `The survey failed: ${error instanceof Error ? error.message : String(error)}`;
        diagnostics.setState("failed");
        announce.urgent(readout.textContent);
        move("finished");
      }
    })();
  }

  // The tree widget asks for a tree that it does not have.  A finished or
  // paused run keeps its elites' trees; during a run, the tree is read from
  // the GPU.
  treeModel.on("change:requested", async () => {
    const key = treeModel.get("requested");
    if (key === null) return;
    const [i, j] = key.split(",").map(Number);
    const logl = session.traceOf(key)?.logl.at(-1);
    const asked = generation;
    /** @type {{newick: string, caption: string}} */
    let entry;
    try {
      const newick = session.treeOf(key) ?? (backend && !deviceLost ? await backend.readTree(i, j) : null);
      entry = newick ? { newick, caption: caption(i, j, logl) }
        : { newick: "", caption: `The tree of niche (${i}, ${j}) is not available.` };
    } catch (error) {
      entry = { newick: "", caption: `The tree of niche (${i}, ${j}) could not be read: ` +
        `${error instanceof Error ? error.message : String(error)}` };
    }
    // A read that ends after the gene or the run changed is the last run's.
    if (asked !== generation) return;
    treeModel.set("trees", { ...treeModel.get("trees"), [key]: entry });
    // A cleared request lets the widget ask for the same key again.
    treeModel.set("requested", null);
  });

  go.addEventListener("click", () => {
    // The second click of a double click is not a second press.
    const now = performance.now();
    if (now - pressedAt < SETTLE_MS) return;
    pressedAt = now;
    act(async () => {
      if (state === "ready" || state === "finished") {
        await start("primary");
      } else if (state === "running") {
        pause.request();
        move("primary");
      } else if (state === "paused") {
        // The trees and the survey kept at the pause are not those of the
        // run that goes on.
        session.trees = new Map();
        session.output = null;
        move("primary");
        readout.textContent = "Resuming...";
        restartClock();
        pause.resume();
      }
    });
  });
  restart.addEventListener("click", () => act(() => start("restart")));
  const load = () => loadExample().catch((error) => {
    readout.textContent = `The example could not be loaded: ${error instanceof Error ? error.message : String(error)}`;
  });
  example.addEventListener("change", () => act(async () => {
    await discard();
    move("select");
    await load();
  }));
  gene.addEventListener("change", () => act(async () => {
    await discard();
    move("select");
    selectGene();
  }));
  save.addEventListener("click", () => {
    if (!session.output) return;
    const blob = new Blob([JSON.stringify(session.output)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    const suffix = state === "paused" ? "-paused" : "";
    el("a", { href, download: `${example.value}-${gene.value}${suffix}.json` }).click();
    // Safari reads the file after the click returns, so the link outlives it.
    setTimeout(() => URL.revokeObjectURL(href), 60000);
  });
  await act(load);
}

main();
