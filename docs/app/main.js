// The Hifuku application page: choose an example and a gene, illuminate it
// live on its chart, and download the survey.

import { Backend } from "./backend.js";
import { runSurvey } from "./driver.js";
import { loadFramework, surveyJson } from "./format.js";
import { chooseArithmetic, GpuUnavailable, openDevice } from "./gpu/device.js";
import { Kernels } from "./gpu/kernels.js";
import { ChartView } from "./view/chart.js";
import { Trace } from "./view/trace.js";
import { drawTree } from "./view/tree.js";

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
  /** @type {{name: string, needsRuntime: boolean}} */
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
  const canvas = /** @type {HTMLCanvasElement} */ (el("canvas", { width: "720", height: "620" }));
  const traceBox = el("div", { class: "trace" });
  const treeSvg = /** @type {SVGSVGElement} */ (/** @type {unknown} */ (
    document.createElementNS("http://www.w3.org/2000/svg", "svg")));
  treeSvg.setAttribute("class", "tree");
  const treeNote = el("p", { class: "note" }, ["Click a niche to see its tree."]);
  root.append(
    el("div", { class: "controls" }, [el("label", {}, ["Example ", example]),
      el("label", {}, ["Gene ", gene]), go, stop, save]),
    readout,
    el("div", { class: "panels" }, [canvas,
      el("div", { class: "side" }, [traceBox, treeNote, treeSvg])]));

  const trace = new Trace(traceBox);
  /** @type {any} */
  let framework = null;
  /** @type {Kernels|null} */
  let kernels = null;
  /** @type {ChartView|null} */
  let view = null;
  /** @type {Backend|null} */
  let backend = null;
  /** @type {Map<string, {iters: number[], logl: number[]}>} */
  let traces = new Map();
  /** @type {Map<string, string>} */
  let trees = new Map();
  /** @type {object|null} */
  let output = null;
  /** @type {AbortController|null} */
  let control = null;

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
    view = new ChartView(canvas, framework, task);
    view.draw();
    trace.show(null);
    treeSvg.replaceChildren();
  }

  async function illuminate() {
    const task = framework.tasks.find((/** @type {any} */ t) => t.gene === gene.value);
    backend?.release();
    traces = new Map();
    trees = new Map();
    output = null;
    save.disabled = true;
    go.disabled = true;
    stop.disabled = false;
    example.disabled = gene.disabled = true;
    selectGene();
    const chart = /** @type {ChartView} */ (view);
    control = new AbortController();
    try {
      backend = await Backend.open(opened.device, /** @type {Kernels} */ (kernels), arithmetic, framework, task);
      const result = await runSurvey(backend, framework, task, {
        signal: control.signal, lost: opened.lost,
        onCheckpoint: (cp) => {
          if (cp.map) chart.update(cp.map);
          for (const [key, v] of chart.values) {
            const t = traces.get(key) ?? { iters: [], logl: [] };
            t.iters.push(cp.iters);
            t.logl.push(v);
            traces.set(key, t);
          }
          readout.textContent = `Checkpoint ${cp.index} of ${task.n_checkpoints}: ` +
            `${cp.iters.toLocaleString()} variations, ${cp.nFilled} niches, ` +
            `best log-likelihood ${cp.best.toFixed(2)}` +
            (cp.beta === null ? "" : `, growth exponent ${cp.beta.toFixed(3)}`) + ".";
        },
      });
      for (const e of result.elites) if (e.newick) trees.set(`${e.i},${e.j}`, e.newick);
      const reason = { halted: "The halt rule stopped the survey.", budget: "The survey used its whole budget.",
        stopped: "Stopped.", "device-lost": `The GPU was lost: ${result.lostMessage}.`,
        "no-keys": "The seed tree did not land on the chart." }[result.stopReason];
      readout.textContent += ` ${reason} ${result.elites.length} elites in ${result.wallSeconds.toFixed(1)} s.`;
      output = surveyJson(framework, task, result,
        { engine: "wgsl-browser", adapter, arithmetic: arithmetic.name });
      save.disabled = false;
    } catch (error) {
      readout.textContent = `The survey failed: ${error instanceof Error ? error.message : String(error)}`;
    } finally {
      go.disabled = false;
      stop.disabled = true;
      example.disabled = gene.disabled = false;
    }
  }

  canvas.addEventListener("mousemove", (event) => {
    if (!view) return;
    const r = canvas.getBoundingClientRect();
    const [i, j] = view.nicheAt(event.clientX - r.left, event.clientY - r.top);
    const t = traces.get(`${i},${j}`);
    view.hover = view.valueAt(i, j) === undefined ? null : [i, j];
    view.draw();
    trace.show(t ? { title: `Niche (${i}, ${j})`, iters: t.iters, logl: t.logl } : null);
  });
  canvas.addEventListener("click", async (event) => {
    if (!view) return;
    const r = canvas.getBoundingClientRect();
    const [i, j] = view.nicheAt(event.clientX - r.left, event.clientY - r.top);
    const newick = trees.get(`${i},${j}`) ?? (backend ? await backend.readTree(i, j) : null);
    if (newick) {
      treeNote.textContent = `The elite of niche (${i}, ${j}), log-likelihood ${view.valueAt(i, j)?.toFixed(2)}.`;
      drawTree(treeSvg, newick);
    }
  });
  example.addEventListener("change", loadExample);
  gene.addEventListener("change", selectGene);
  go.addEventListener("click", illuminate);
  stop.addEventListener("click", () => control?.abort());
  save.addEventListener("click", () => {
    if (!output) return;
    const blob = new Blob([JSON.stringify(output)], { type: "application/json" });
    const a = el("a", { href: URL.createObjectURL(blob), download: `${example.value}-${gene.value}.json` });
    a.click();
    URL.revokeObjectURL(a.getAttribute("href") ?? "");
  });
  await loadExample();
}

main();
