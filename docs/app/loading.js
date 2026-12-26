// The file intake of the application page, and the layers that files add.
// The reader opens files with a button, drops them anywhere on the page, or
// chooses an example.  Alignments make the framework, or add genes to the
// one loaded.  Newick files become layers of pins on the chart.  The intake
// reads the files and sends the load to the page state (OPEN_DATA).  The
// navigation (navigation.js) runs the load.  A drop of Newick files alone
// does not change the survey, so the intake adds its layers at once.
import { buildFramework, stemOf } from "./build.js";
import { NoUsableChartError } from "./charts.js";
import { alignmentFiles } from "./files.js";
import { elitesNewick } from "./format.js";
import { placementOfGene, prepareFramework } from "./inputs.js";
import { layerFromText, looksLikeNewick, placeLayer } from "./layers.js";
import { addressLabel, isRefused } from "./surveys.js";
import { FRAME_PIN } from "./widgets/simplex/simplex.js";
import { writeNewick } from "@hifuku/phylo/newick.js";

/** @typedef {import("./layers.js").LayerSource} LayerSource */
/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Metric} Metric */
/** @typedef {import("./store.js").NamedBytes} NamedBytes */
/**
 * What the intake uses.  root is the page, on which the reader drops files.
 * page gives the page state and its dispatch.  nav gives the data set shown
 * and loads data files.  readout and announce tell the reader the result.
 * chart is the model of the chart widget, which shows the layers.
 * framework gives the framework shown.  gene is the Gene list.  showMenu
 * shows or hides the page's menu.  store holds the kept surveys.  welcome,
 * when given, is the title and the text of the page's welcome note, which
 * the empty state shows above its caption.
 * @typedef {{root: HTMLElement, welcome?: {title: string, body: HTMLElement}|null,
 *   page(): {dispatch(event: import("./lifecycle.js").PageEvent): void},
 *   nav(): {readonly dataset: import("./store.js").Dataset|null,
 *     loadFiles(files: NamedBytes[], key: string|null, name?: string): Promise<void>},
 *   readout: HTMLElement, announce: {urgent(text: string): void},
 *   chart: {get(name: string): any, set(name: string, value: any): void, on(name: string, listener: () => void): void},
 *   framework(): any, gene: HTMLSelectElement, showMenu(show: boolean): void,
 *   store: import("./store.js").SurveyStore}} LoadingDeps
 */

/**
 * Whether a file holds Newick trees, from its first 4096 bytes.
 * @param {NamedBytes} file
 */
const isNewick = (file) => looksLikeNewick(new TextDecoder().decode(file.bytes.subarray(0, 4096)));

/** Why the page refuses a quartet chart search when it cannot start a worker. */
const QUARTET_NEEDS_WORKER = "The quartet chart search needs a Web Worker, which this browser could not start.";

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
 * Build a framework in a Web Worker (build-worker.js, bundled by make
 * bundle), so that the page goes on drawing and answering while the trees
 * and the charts are made.  Where a worker cannot start or its script
 * cannot load, a branch-score framework is built on this thread, and a
 * quartet framework is refused, as its chart search would stop the page
 * for many seconds.  When no triple makes a usable chart, the build
 * rejects with a NoUsableChartError (charts.js), in the worker and on this
 * thread.
 * @param {NamedBytes[]} files @param {any} defaults
 * @param {(text: string) => void} progress
 * @param {Metric} metric
 * @param {(event: import("./charts.js").StepEvent) => void} [onStep]  given each structured
 *   step of the build, from the worker or from this thread
 * @returns {Promise<any>}
 */
export function buildAside(files, defaults, progress, metric, onStep = () => {}) {
  const here = () => (metric === "quartet" ? Promise.reject(new Error(QUARTET_NEEDS_WORKER))
    : buildFramework(files, defaults, { progress, metric, onStep }));
  /** @type {Worker} */
  let worker;
  try {
    worker = new Worker(new URL("./bundles/build-worker.js", import.meta.url), { type: "module" });
  } catch {
    return here();
  }
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.progress !== undefined) {
        progress(data.progress);
        return;
      }
      if (data.step !== undefined) {
        onStep(data.step);
        return;
      }
      worker.terminate();
      if (data.error !== undefined) reject(data.noChart ? new NoUsableChartError(data.error) : new Error(data.error));
      else resolve(data.framework);
    };
    // The worker's script did not load or run: build here instead, or
    // refuse a quartet build.
    worker.onerror = (event) => {
      event.preventDefault();
      worker.terminate();
      console.warn(metric === "quartet" ? "The framework build's worker failed; the quartet chart search needs it:"
        : "The framework build's worker failed; building on the page's thread:", event.message);
      here().then(resolve, reject);
    };
    worker.postMessage({ files, defaults, metric });
  });
}

/**
 * Make the file intake: the empty state with the welcome, its Open button and examples,
 * the menu's items that open data, the hidden file field, and the drop on
 * the page.  It also holds the layers of trees that files add.
 * @param {LoadingDeps} deps
 */
export function createLoading(deps) {
  const { root, readout, announce, chart, gene } = deps;
  // Alignments come from files the reader opens or drops, or from an example.
  const fileInput = /** @type {HTMLInputElement} */ (el("input", { type: "file", multiple: "", hidden: "",
    accept: ".fasta,.fas,.fa,.faa,.fna,.ffn,.aln,.afa,.zip,.tar,.gz,.tgz,.txt" }));
  // Not md-button--primary, which marks the page's one primary button.
  const emptyOpen = el("button", { type: "button", class: "md-button empty-open" },
    ["Open alignments…"]);
  const emptyExamplesList = el("div", { class: "empty-examples", role: "menu", id: "hifuku-empty-examples" });
  const emptyExamples = el("button", { type: "button", class: "md-button", "aria-haspopup": "menu",
    "aria-expanded": "false", "aria-controls": "hifuku-empty-examples" }, ["Examples ▾"]);
  // The Examples button shows when the page has the examples (setExamples).
  const emptyMenu = el("div", { class: "empty-menu", hidden: "" }, [emptyExamples, emptyExamplesList]);
  // The welcome's title and its few steps, as the first thing a reader sees.
  const welcome = deps.welcome
    ? [el("p", { class: "empty-title" }, [deps.welcome.title]), el("div", { class: "empty-welcome" }, [deps.welcome.body])]
    : [];
  /** What the chart area shows while no data is loaded. */
  const emptyState = el("div", { class: "empty-state" }, [
    ...welcome,
    el("p", { class: "empty-caption" }, ["Drop FASTA alignments, or a ZIP or TAR archive of them, anywhere on the page"]),
    el("div", { class: "empty-actions" }, [emptyOpen, emptyMenu]),
  ]);
  // In every layout, once data is loaded: open other alignments, or an example.
  const menuOpen = el("button", { type: "button", role: "menuitem", class: "menu-data" }, ["Open alignments…"]);
  /**
   * A button for each example, which loads it.  The page gets the files of
   * an example when the load runs.
   * @param {{key: string, name: string}[]} examples @param {string} cls
   */
  const exampleButtons = (examples, cls) => examples.map(({ key, name }) => {
    const button = el("button", { type: "button", role: "menuitem", class: cls, "data-example": key }, [name]);
    button.addEventListener("click", () => {
      deps.showMenu(false);
      showEmptyExamples(false);
      deps.page().dispatch({ type: "OPEN_DATA", files: [], key });
    });
    return button;
  });
  /**
   * Show a button for each example: in the empty state's list, and in the
   * menu after Open alignments.  With no examples, the Examples button does
   * not show.
   * @param {{key: string, name: string}[]} examples
   */
  const setExamples = (examples) => {
    emptyExamplesList.replaceChildren(...exampleButtons(examples, "empty-example"));
    for (const old of Array.from(menuOpen.parentElement?.querySelectorAll("[data-example]") ?? [])) old.remove();
    menuOpen.after(...exampleButtons(examples, "menu-data"));
    emptyMenu.hidden = examples.length === 0;
  };
  /** Show or hide the empty state's list of examples. @param {boolean} show */
  const showEmptyExamples = (show) => {
    emptyState.classList.toggle("listing", show);
    emptyExamples.setAttribute("aria-expanded", String(show));
  };
  emptyExamples.addEventListener("click", (e) => { e.stopPropagation(); showEmptyExamples(!emptyState.classList.contains("listing")); });
  document.addEventListener("click", () => showEmptyExamples(false));
  for (const open of [emptyOpen, menuOpen]) open.addEventListener("click", () => { deps.showMenu(false); fileInput.click(); });

  // Files dropped anywhere on the application, or opened with the button:
  // alignments make the framework, or add genes to the one loaded; Newick
  // files become layers of pins.
  root.addEventListener("dragover", (e) => {
    if (!e.dataTransfer?.types.includes("Files")) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    root.classList.add("dropping");
  });
  root.addEventListener("dragleave", (e) => {
    if (!root.contains(/** @type {Node|null} */ (e.relatedTarget))) root.classList.remove("dropping");
  });
  root.addEventListener("drop", (e) => {
    root.classList.remove("dropping");
    const files = Array.from(e.dataTransfer?.files ?? []);
    if (!files.length) return;
    e.preventDefault();
    void openFiles(files);
  });
  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files ?? []);
    fileInput.value = "";
    if (files.length) void openFiles(files);
  });

  /**
   * Read the files that a reader gave.  When the files are all Newick
   * files, add their layers at once.  Layers do not change the survey, so
   * the page takes them also while it is busy.  Send other files to the
   * page as a load of data files.  A file that cannot be read gives the
   * error in the readout.
   * @param {File[]} files
   */
  async function openFiles(files) {
    try {
      const read = await Promise.all(files.map(async (file) =>
        ({ name: file.name, bytes: new Uint8Array(await file.arrayBuffer()) })));
      if (read.every(isNewick)) takeLayers(read);
      else deps.page().dispatch({ type: "OPEN_DATA", files: read, key: null });
    } catch (error) {
      readout.textContent = `The page could not do that: ${error instanceof Error ? error.message : String(error)}`;
    }
  }

  // The layers of trees that the reader drops on the chart (layers.js), in
  // the order they came, each placed on the chart of the framework shown.
  // On a quartet chart, the trees are placed with the placement of the gene
  // shown, as its walkers are.
  /** @type {LayerSource[]} */
  let layers = [];
  /** The reason each tree of a layer has no place, by the layer's id. @type {Map<string, Map<number, string>>} */
  const unplaced = new Map();
  /** Place every layer on the framework's chart, and give the layers to the chart. */
  const showLayers = () => {
    const framework = deps.framework();
    const prepared = framework
      ? { ...prepareFramework(framework),
          quartet: (framework.metric === "quartet" ? placementOfGene(framework, gene.value) : null) ?? undefined }
      : null;
    unplaced.clear();
    chart.set("layers", layers.map((layer) => {
      const { points, missing } = prepared ? placeLayer(layer, prepared)
        : { points: new Float64Array(2 * layer.trees.length).fill(NaN), missing: new Map() };
      unplaced.set(layer.id, missing);
      return { id: layer.id, label: layer.label, color: layer.color, mode: layer.mode, points };
    }));
  };
  // A layer's button in the chart cycles its mode; the layers keep it.
  chart.on("change:layers", () => {
    const modes = new Map(/** @type {any[]} */ (chart.get("layers")).map((l) => [l.id, l.mode]));
    for (const layer of layers) layer.mode = modes.get(layer.id) ?? layer.mode;
  });
  /**
   * The name of a pin: its layer and its rank in the layer's file.
   * @param {string} id @param {number} index
   */
  const pinName = (id, index) => {
    if (id === FRAME_PIN) {
      const name = deps.framework()?.chart.anchors[index];
      return name ? `Anchor ${name}, its neighbor-joining tree` : "An anchor of no chart";
    }
    const layer = layers.find((l) => l.id === id);
    return layer ? `${layer.label}, tree ${index + 1} of ${layer.trees.length}` : id;
  };
  /**
   * The tree widget's entry for a pin: the tree's Newick text, and a caption
   * of its name and, for a tree with no place on this chart, the reason.
   * @param {string} id @param {number} index
   * @returns {{newick: string, caption: string}}
   */
  const pinEntry = (id, index) => {
    if (id === FRAME_PIN) {
      const framework = deps.framework();
      const anchor = framework ? prepareFramework(framework).anchors[index] : undefined;
      return { newick: anchor ? writeNewick(anchor) : "", caption: pinName(id, index) };
    }
    const tree = layers.find((l) => l.id === id)?.trees[index];
    if (!tree) return { newick: "", caption: `${pinName(id, index)} is no longer loaded.` };
    const why = unplaced.get(id)?.get(index);
    return { newick: tree.tree ? tree.text : "",
      caption: why ? `${pinName(id, index)}: no place on this chart, as ${why}.` : pinName(id, index) };
  };

  /**
   * Take the files a reader gave, or the files of an example.  Alignments,
   * in the files and in any archive among them, make a data set with the
   * genes already loaded, a file of a gene's name taking the place of the
   * old one.  The data set that was shown stays in the store.  The files of
   * an example go through the same steps, with one difference: they make a
   * data set alone.
   * @param {NamedBytes[]} files
   * @param {{key: string, name: string}|null} [example]  the key and the name of an example
   */
  async function takeFiles(files, example = null) {
    const notes = [];
    const rest = files.filter((f) => !isNewick(f));
    if (rest.length) {
      const { alignments, skipped } = await alignmentFiles(rest);
      for (const s of skipped) notes.push(`${s.name} was not loaded, as ${s.reason}.`);
      if (alignments.length) {
        const nav = deps.nav();
        // The genes loaded, then the new files, each gene once.  An example
        // is a whole data set, so its files do not join the genes loaded.
        const byLabel = new Map((example ? [] : nav.dataset?.files ?? []).map((f) => [stemOf(f.name), f]));
        for (const f of alignments) byLabel.set(stemOf(f.name), f);
        await nav.loadFiles([...byLabel.values()], example?.key ?? null, example?.name);
        notes.unshift(readout.textContent ?? "");
      }
    }
    takeLayers(files, notes);
  }

  /**
   * Add a layer for each Newick file of the files, and give the notes and
   * the note of each layer in the readout.
   * @param {NamedBytes[]} files @param {string[]} [notes]
   */
  function takeLayers(files, notes = []) {
    for (const { name, bytes } of files.filter(isNewick)) notes.push(addLayer(name, new TextDecoder().decode(bytes)));
    readout.textContent = notes.join(" ");
    announce.urgent(readout.textContent);
  }

  /**
   * Add a layer of the Newick trees in a text, placed on the chart shown.
   * It gives the readout's note of the layer: its count of trees, and the
   * first tree with no place on this chart and why.
   * @param {string} name  the layer's name
   * @param {string} text  one or more Newick trees
   * @returns {string}
   */
  function addLayer(name, text) {
    const layer = layerFromText(name, text, new Set(layers.map((l) => l.id)));
    layers = [...layers, layer];
    showLayers();
    const missing = unplaced.get(layer.id) ?? new Map();
    const n = layer.trees.length;
    const [first] = missing;
    return `${layer.label}: ${n === 1 ? "1 tree" : `${n.toLocaleString()} trees`}` + (first
      ? `, of which ${missing.size.toLocaleString()} ${missing.size === 1 ? "has" : "have"} no place on this ` +
        `chart (tree ${first[0] + 1}, as ${first[1]}${missing.size > 1 ? ", and others" : ""}).` : ".");
  }

  /**
   * Add the trees of the elites of the survey kept at an address as a layer
   * on the chart shown.  The readout gives the layer's note, which names a
   * tree with no place on this chart and why.
   * @param {Address} address
   */
  function layerOfKept(address) {
    const entry = deps.store.get(address);
    const output = /** @type {{elites: {newick: string|null}[]}|null|undefined} */ (entry?.session.output);
    if (!entry || !output || isRefused(deps.store, entry)) return;
    readout.textContent = addLayer(`${addressLabel(address)} elites`, elitesNewick(output.elites));
    announce.urgent(readout.textContent);
  }

  return {
    takeFiles, openFiles, addLayer, showLayers, pinName, pinEntry, layerOfKept, setExamples,
    /** The hidden file field, which the Open buttons open. */
    fileInput,
    /** What the chart area shows while no data is loaded. */
    emptyState,
    /**
     * The menu's items that open data: Open alignments.  setExamples puts
     * the examples after it, when the menu holds it.
     */
    menuItems: [menuOpen],
  };
}
