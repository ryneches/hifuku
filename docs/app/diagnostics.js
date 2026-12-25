// The diagnostics panel of the application page: the device, how the walker
// count was chosen, what the survey holds on the device, the niche grid and
// the throughput.  The text of each line is made by the functions below, so
// that the tests can check it without a page.

/**
 * A byte count in binary units.
 * @param {number} bytes
 */
export function formatBytes(bytes) {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let value = bytes;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return unit === 0 ? `${bytes} B` : `${value.toFixed(value < 10 ? 2 : 1)} ${units[unit]}`;
}

/**
 * A rate in variations per second, rounded to three significant figures.
 * @param {number} rate
 */
export function formatRate(rate) {
  if (!Number.isFinite(rate) || rate <= 0) return "none";
  return `${Number(rate.toPrecision(3)).toLocaleString("en-US")} variations/s`;
}

/**
 * The line of the minimum spanning tree: the extension factor, the elites
 * and the variations, and for the quartet metric the count of taxa that the
 * cloud sample left out because not every elite holds them.
 * @param {number} factor @param {number} elites @param {number} iters
 * @param {number} [leftOut]  the taxa that the quartet sample left out
 */
export function mstText(factor, elites, iters, leftOut = 0) {
  if (!Number.isFinite(factor)) return "none";
  const left = leftOut > 0
    ? `; the quartet sample left out ${leftOut} ${leftOut === 1 ? "taxon" : "taxa"} that not every elite holds` : "";
  return `${factor.toFixed(2)}, ${elites.toLocaleString("en-US")} elites at ${iters.toLocaleString("en-US")} variations${left}`;
}

/** The line of the minimum spanning tree when a stop ended the quartet distances. */
export const MST_STOPPED = "none: the tree was stopped, and the next pause finds it again";

/** The line of the minimum spanning tree of a quartet survey that goes on. */
export const MST_NEXT_PAUSE = "none until the next pause, which finds the tree of the quartet distances";

/**
 * The line of the minimum spanning tree while the device finds the quartet
 * distances of the elites' pairs.
 * @param {number} done @param {number} total  the pairs done, and all pairs
 */
export function pairProgressText(done, total) {
  return `finding the quartet distances: ${done.toLocaleString("en-US")} of ${total.toLocaleString("en-US")} pairs`;
}

/**
 * What the readout says while a survey opens, for one event of the fit.
 * @param {import("./gpu/probe.js").ProbeEvent | {kind: "bound", walkers: number}} event
 * @returns {string|null}  null for an event that changes nothing on screen
 */
export function probeMessage(event) {
  if (event.kind === "bound") {
    return `This GPU holds up to ${event.walkers} walkers for this gene.`;
  }
  if (event.kind === "timing") {
    return `Measuring this GPU's throughput: timing ${event.walkers} walkers ` +
      `(${event.index} of ${event.of}). Genes of a similar size will reuse the measurement.`;
  }
  if (event.kind === "cached") {
    return event.how === "measured"
      ? `Using the measured walker count for this GPU: ${event.walkers} walkers.`
      : `Using a walker count estimated from earlier measurements on this GPU: ${event.walkers} walkers.`;
  }
  return null;
}

/**
 * How the walker count was chosen, in words.
 * @param {{source: string, walkers: number, bound: number|null, probeSeconds: number,
 *   from?: {size: number, walkers: number}[]}} fit
 */
export function describeFit(fit) {
  const of = fit.bound === null ? "" : ` of a bound of ${fit.bound}`;
  const sources = (fit.from ?? []).map((p) => `${p.walkers} at ${formatBytes(p.size)} a walker`).join(" and ");
  if (fit.source === "stated") return `${fit.walkers}, as the task states`;
  if (fit.source === "cache") return `${fit.walkers}${of}, from an earlier measurement on this GPU`;
  if (fit.source === "interpolated") return `${fit.walkers}${of}, interpolated between ${sources}`;
  if (fit.source === "scaled") return `${fit.walkers}${of}, scaled from ${sources}`;
  if (fit.source === "probe") {
    return `${fit.walkers}${of}, measured in ${fit.probeSeconds.toFixed(1)} s`;
  }
  return `${fit.walkers}, the device's bound`;
}

/**
 * The rows of the probe's table: each walker count, its rate, and whether
 * it is the one chosen, ascending.
 * @param {Record<string, number>} rates
 * @param {number} chosen
 */
export function rateRows(rates, chosen) {
  return Object.entries(rates)
    .map(([m, rate]) => ({ walkers: Number(m), rate, chosen: Number(m) === chosen }))
    .sort((a, b) => a.walkers - b.walkers);
}

/**
 * The bytes that the page's own files take, by class, from the resource
 * entries of the browser.  A file whose decoded size is 0 is one that the
 * browser did not report (a file of another origin sends no size), and it
 * is counted apart.
 * @param {{name: string, decodedBodySize: number}[]} entries
 */
export function pageBytes(entries) {
  const sums = { scripts: 0, kernels: 0, data: 0, other: 0, total: 0, unreported: 0 };
  for (const { name, decodedBodySize: size } of entries) {
    if (size === 0) { sums.unreported += 1; continue; }
    const cls = /\/kernels-[^/]*\.json(\?|$)/.test(name) ? "kernels"
      : name.includes("/data/") ? "data"
        : /\.m?js(\?|$)/.test(name) ? "scripts" : "other";
    sums[cls] += size;
    sums.total += size;
  }
  return sums;
}

/**
 * The browser's own figure for the memory that the page uses: the whole
 * page when the browser allows it (a cross-origin isolated page), else the
 * JavaScript heap, else nothing.
 * @param {any} [perf]
 * @param {boolean} [isolated]
 * @returns {Promise<{bytes: number, source: string}|null>}
 */
export async function browserHeap(perf = performance, isolated = globalThis.crossOriginIsolated) {
  if (isolated && typeof perf.measureUserAgentSpecificMemory === "function") {
    try {
      return { bytes: (await perf.measureUserAgentSpecificMemory()).bytes, source: "measureUserAgentSpecificMemory" };
    } catch {
      // The browser refuses or fails the measurement; the heap figure is next.
    }
  }
  if (perf.memory) return { bytes: perf.memory.usedJSHeapSize, source: "performance.memory" };
  return null;
}

/**
 * A byte count, or "none" for a count that is 0 or not known.
 * @param {number|null} bytes
 */
const bytesOrNone = (bytes) => (bytes ? formatBytes(bytes) : "none");

/**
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
 * The panel's content, whose fields the page fills as the device opens, a
 * survey is fitted and each checkpoint arrives.  The page shows it as a
 * tool (tools.js).
 */
export function createDiagnostics() {
  /** @type {Record<string, HTMLElement>} */
  const value = {};
  const names = [["device", "GPU"], ["arithmetic", "Arithmetic"], ["limit", "Largest buffer"],
    ["state", "Status"], ["walkers", "Walkers"], ["pool", "Elite pool"],
    ["grid", "Niche grid"], ["throughput", "Throughput"], ["mst", "MST extension"]];
  // The line of the tree holds its text and a Stop button, which shows only
  // while the GPU finds the quartet distances (offerMstStop).
  const mstStop = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: "md-button mst-stop",
    hidden: "" }, ["Stop"]));
  /** @type {(() => void)|null} */
  let onMstStop = null;
  mstStop.addEventListener("click", () => onMstStop?.());
  const rows = names.map(([key, label]) => {
    value[key] = key === "mst" ? el("span", {}, ["none"]) : el("dd", {}, ["none"]);
    const dd = key === "mst" ? el("dd", {}, [value[key], " ", mstStop]) : value[key];
    return [el("dt", {}, [label]), dd];
  }).flat();
  const rates = el("table", { class: "rates", hidden: "" });
  const memoryNames = [["page", "Page and code"], ["input", "Input data"], ["output", "Survey output"],
    ["memoryTotal", "Total"], ["memory", "Device (this survey)"], ["heap", "Browser heap"]];
  const memoryRows = memoryNames.map(([key, label]) => {
    value[key] = el("dd", {}, ["none"]);
    return [el("dt", {}, [label]), value[key]];
  }).flat();
  const memorySection = el("section", { class: "memory" }, [
    el("h3", {}, ["Memory"]),
    el("p", {}, ["The page's own accounting of the data it holds. The browser heap is the browser's own figure."]),
    el("dl", {}, memoryRows)]);
  const panel = el("div", { class: "diagnostics" }, [el("dl", {}, rows), rates, memorySection]);
  /** @param {string} key @param {string} text */
  const set = (key, text) => { value[key].textContent = text; };

  return {
    element: panel,
    /**
     * @param {{vendor?: string, architecture?: string, device?: string, description?: string}} info
     * @param {string} arithmetic
     * @param {GPUSupportedLimits} limits
     */
    setDevice(info, arithmetic, limits) {
      const name = [info.vendor, info.architecture, info.device || info.description].filter(Boolean).join(" ");
      set("device", name || "not named by the browser");
      set("arithmetic", `float-float, ${arithmetic}`);
      set("limit", formatBytes(Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize)));
      set("state", "ready");
    },
    /** @param {string} text */
    setState(text) { set("state", text); },
    /**
     * The fit of a survey that has opened.
     * @param {NonNullable<import("./backend.js").Backend["fit"]>} fit
     * @param {{n_side: number}} grid
     * @param {number} cell
     */
    setFit(fit, grid, cell) {
      set("walkers", describeFit(fit));
      set("pool", `${fit.capacity.toLocaleString("en-US")} trees`);
      set("grid", `${grid.n_side} × ${grid.n_side} niches, cell ${Number(cell.toPrecision(3))}`);
      set("throughput", "none yet");
      const table = rateRows(fit.rates, fit.walkers);
      rates.hidden = table.length === 0;
      rates.replaceChildren(
        el("caption", {}, [fit.source === "cache" ? "Probe, from the cache" : "Probe"]),
        el("tr", {}, [el("th", {}, ["Walkers"]), el("th", {}, ["Variations/s"])]),
        ...table.map((r) => el("tr", r.chosen ? { class: "chosen" } : {},
          [el("td", {}, [String(r.walkers)]), el("td", {}, [formatRate(r.rate).replace(" variations/s", "")])])));
    },
    /**
     * The minimum spanning tree extension factor of the chart (Smith 2022):
     * the length on the chart of the minimum spanning tree of the elites'
     * tree distances, over the chart's own minimum.  1 when the chart keeps
     * the tree; larger as the chart separates elites that are near in tree
     * space.
     * @param {number} factor @param {number} elites @param {number} iters
     * @param {number} [leftOut]  the taxa that the quartet sample left out
     */
    setMst(factor, elites, iters, leftOut = 0) { set("mst", mstText(factor, elites, iters, leftOut)); },
    /**
     * A line in place of the extension factor: the progress of the quartet
     * distances, or why the page has no tree.
     * @param {string} text
     */
    setMstNote(text) { set("mst", text); },
    /**
     * Show the Stop button of the tree's line, which calls stop when
     * pressed, or hide it (null).
     * @param {(() => void)|null} stop
     */
    offerMstStop(stop) {
      onMstStop = stop;
      mstStop.hidden = stop === null;
    },
    /**
     * The memory section: what the page's files take, the input and the
     * output of the store, the device memory of the survey shown, and the
     * browser's own figure.
     * @param {{page: ReturnType<typeof pageBytes>, input: number, output: number, device: number|null,
     *   heap: {bytes: number, source: string}|null}} m
     */
    setMemory({ page, input, output, device, heap }) {
      const files = page.unreported === 0 ? ""
        : `, ${page.unreported} ${page.unreported === 1 ? "file did not report its size" : "files did not report their size"}`;
      set("page", `${bytesOrNone(page.total)}${files}`);
      set("input", bytesOrNone(input));
      set("output", bytesOrNone(output));
      set("memoryTotal", bytesOrNone(input + output));
      set("memory", device === null ? "not open on the device" : bytesOrNone(device));
      set("heap", heap ? `${formatBytes(heap.bytes)} (${heap.source})` : "not reported by this browser");
    },
    /** Forget the last survey's fit. */
    clearFit() {
      for (const key of ["walkers", "pool", "grid", "throughput", "mst"]) set(key, "none");
      rates.hidden = true;
      rates.replaceChildren();
    },
    /**
     * @param {number} lastRate  variations per second over the last checkpoint
     * @param {number} meanRate  variations per second since the start
     * @param {number} filled
     */
    setThroughput(lastRate, meanRate, filled) {
      set("throughput", `${formatRate(lastRate)} now, ${formatRate(meanRate)} on average`);
      const grid = value.grid.textContent?.replace(/;.*$/, "") ?? "";
      set("grid", `${grid}; ${filled.toLocaleString("en-US")} filled`);
    },
  };
}

/**
 * Fill the memory section of the Diagnostics tool.  The returned function
 * fills it with the page's files, the input and the output of the store
 * (from the sizes kept for the Surveys tool), the device memory of the
 * survey that has a backend, and the browser's own figure.  The page calls
 * it when a data set loads, at each change of address, when a survey opens
 * on the device, and at a pause and at the end of a run.  It also runs when
 * the tool opens.  It does not run at a checkpoint.
 *
 * The browser's figure can take seconds.  The other figures are read after
 * it, and only the latest call writes, so an earlier call never overwrites
 * the figures of a later one.
 *
 * diagnostics is the Diagnostics tool, and panel its panel.  store holds the
 * kept surveys, and sizes keeps their sizes.  nav gives the address shown.
 * legs gives the backend of the live survey (runner.js).
 * @param {{diagnostics: ReturnType<typeof createDiagnostics>, panel: HTMLElement,
 *   store: import("./store.js").SurveyStore, sizes: import("./surveys.js").SurveySizes,
 *   nav(): {readonly shown: import("./store.js").Address|null},
 *   legs(): {readonly backend: {deviceBytes(): any}|null}}} parts
 * @returns {() => Promise<void>}
 */
export function createMemoryView({ diagnostics, panel, store, sizes, nav, legs }) {
  /** The count of calls, so that only the latest writes. */
  let calls = 0;
  const show = async () => {
    calls += 1;
    const call = calls;
    const heap = await browserHeap();
    if (call !== calls) return;
    const shown = nav().shown;
    const entry = shown ? store.get(shown) : null;
    const { input, output } = sizes.split(store, entry?.state === "running" ? entry : null);
    diagnostics.setMemory({
      page: pageBytes(/** @type {PerformanceResourceTiming[]} */ (performance.getEntriesByType("resource"))),
      input, output, device: legs().backend?.deviceBytes() ?? null, heap });
  };
  new ResizeObserver(() => {
    if (panel.getClientRects().length > 0) void show();
  }).observe(panel);
  return show;
}
