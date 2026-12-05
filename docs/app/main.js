// The Hifuku application page: choose an example and a gene, illuminate it
// live on its chart, and download the survey.

import { Backend } from "./backend.js";
import { runSurvey } from "./driver.js";
import { loadFramework, surveyJson } from "./format.js";
import { Session } from "./session.js";
import { chooseArithmetic, GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { createModel, mount } from "./widgets/host.js";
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
    arithmetic = await chooseArithmetic(opened.device, await (await fetch(data("probe.json"))).json());
  } catch (error) {
    status.textContent = error instanceof GpuUnavailable ? error.message
      : `WebGPU could not start: ${error instanceof Error ? error.message : String(error)}`;
    status.classList.add("error");
    return;
  }
  const adapter = [opened.adapterInfo.vendor, opened.adapterInfo.device || opened.adapterInfo.description]
    .filter(Boolean).join(" ");
  status.textContent = `Running on ${adapter || "this GPU"}, float-float arithmetic ${arithmetic.name}.`;

  const example = /** @type {HTMLSelectElement} */ (el("select", {},
    Object.entries(EXAMPLES).map(([k, v]) => el("option", { value: k }, [v]))));
  const gene = /** @type {HTMLSelectElement} */ (el("select"));
  const go = /** @type {HTMLButtonElement} */ (el("button", {}, ["Illuminate"]));
  const stop = /** @type {HTMLButtonElement} */ (el("button", { disabled: "" }, ["Stop"]));
  const save = /** @type {HTMLButtonElement} */ (el("button", { disabled: "" }, ["Download JSON"]));
  const readout = el("p", { class: "readout" }, ["Choose an example and a gene."]);
  const chartBox = el("div", { class: "chart" });
  const traceBox = el("div", { class: "trace-panel" });
  const treeBox = el("div", { class: "tree-panel" });
  root.append(
    el("div", { class: "controls" }, [el("label", {}, ["Example ", example]),
      el("label", {}, ["Gene ", gene]), go, stop, save]),
    readout,
    el("div", { class: "panels" }, [chartBox, traceBox, treeBox]));

  // The three widgets share one group, so a hover or a click on the chart
  // reaches the trace and the tree in the page.  This code feeds their models.
  const GROUP = "hifuku-app";
  const chartModel = createModel({ geometry: null, cells: new Int32Array(0),
    values: new Float32Array(0), selected: null, group: GROUP });
  const traceModel = createModel({ series: {}, fallback: null,
    labels: { x: "variations", y: "log-likelihood" },
    empty: "Hover over a niche to see how its best log-likelihood rose.", group: GROUP });
  const treeModel = createModel({ trees: {}, requested: null, group: GROUP });
  await mount(simplex, chartBox, chartModel);
  await mount(trace, traceBox, traceModel);
  await mount(tree, treeBox, treeModel);

  /** @type {any} */
  let framework = null;
  /** @type {Kernels|null} */
  let kernels = null;
  /** @type {Backend|null} */
  let backend = null;
  const session = new Session();
  /** @type {AbortController|null} */
  let control = null;
  let deviceLost = false;
  /** Advanced by each new gene or run, so a late tree read can tell it is stale. */
  let generation = 0;
  opened.lost.then(() => { deviceLost = true; go.disabled = true; });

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
    // A new gene or example starts a new run: nothing of the last run's
    // traces, trees or survey may be shown or saved as this one's.
    generation += 1;
    backend?.release();
    backend = null;
    session.reset();
    save.disabled = true;
    chartModel.set("geometry", { vertices: framework.chart.vertices, origin: task.params.origin,
      cell: task.params.cell, labels: framework.chart.anchors });
    chartModel.set("cells", new Int32Array(0));
    chartModel.set("values", new Float32Array(0));
    traceModel.set("series", {});
    treeModel.set("trees", {});
    treeModel.set("requested", null);
  }

  async function illuminate() {
    const task = framework.tasks.find((/** @type {any} */ t) => t.gene === gene.value);
    go.disabled = true;
    stop.disabled = false;
    example.disabled = gene.disabled = true;
    selectGene();
    control = new AbortController();
    try {
      backend = await Backend.open(opened.device, /** @type {Kernels} */ (kernels), arithmetic, framework, task);
      const result = await runSurvey(backend, framework, task, {
        signal: control.signal, lost: opened.lost,
        onCheckpoint: (cp) => {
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
          readout.textContent = `Checkpoint ${cp.index} of ${task.n_checkpoints}: ` +
            `${cp.iters.toLocaleString()} variations, ${cp.nFilled} niches, ` +
            `best log-likelihood ${cp.best.toFixed(2)}` +
            (cp.beta === null ? "" : `, growth exponent ${cp.beta.toFixed(3)}`) + ".";
        },
      });
      const reason = { halted: "The halt rule stopped the survey.", budget: "The survey used its whole budget.",
        stopped: "Stopped.", paused: "Paused.",
        "device-lost": `The GPU was lost (${result.lostMessage}). Reload the page to start again.`,
        "no-keys": "The seed tree did not land on the chart." }[result.stopReason];
      readout.textContent += ` ${reason} ${result.elites.length} elites in ${result.wallSeconds.toFixed(1)} s.`;
      session.finish(result.elites, surveyJson(framework, task, result,
        { engine: "wgsl-browser", adapter, arithmetic: arithmetic.name }));
      traceModel.set("series", Object.fromEntries([...session.traces].map(([key, t]) =>
        [key, { x: t.iters, y: t.logl, title: `Niche (${key.replace(",", ", ")})` }])));
      treeModel.set("trees", Object.fromEntries(result.elites.filter((e) => e.newick).map((e) =>
        [`${e.i},${e.j}`, { newick: /** @type {string} */ (e.newick), caption: caption(e.i, e.j, e.logl) }])));
      save.disabled = false;
    } catch (error) {
      readout.textContent = `The survey failed: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      go.disabled = deviceLost;
      stop.disabled = true;
      example.disabled = gene.disabled = false;
    }
  }

  /** @param {number} i @param {number} j @param {number|undefined} logl */
  function caption(i, j, logl) {
    return `The elite of niche (${i}, ${j})` +
      (logl === undefined ? "." : `, log-likelihood ${logl.toFixed(2)}.`);
  }

  // The tree widget asks for a tree that it does not have.  A finished run
  // keeps its elites' trees; during a run, the tree is read from the GPU.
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
  const load = () => loadExample().catch((error) => {
    readout.textContent = `The example could not be loaded: ${error instanceof Error ? error.message : String(error)}`;
  });
  example.addEventListener("change", load);
  gene.addEventListener("change", selectGene);
  go.addEventListener("click", illuminate);
  stop.addEventListener("click", () => control?.abort());
  save.addEventListener("click", () => {
    if (!session.output) return;
    const blob = new Blob([JSON.stringify(session.output)], { type: "application/json" });
    const href = URL.createObjectURL(blob);
    el("a", { href, download: `${example.value}-${gene.value}.json` }).click();
    // Safari reads the file after the click returns, so the link outlives it.
    setTimeout(() => URL.revokeObjectURL(href), 60000);
  });
  await load();
}

main();
