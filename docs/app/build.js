// A framework built in the page from a reader's alignment files, as
// `hifuku charts` and then `hifuku framework build` build one with their
// default settings: each file's stem labels its alignment; the taxon table
// follows the labels in sorted order; the model follows the sequence type of
// the first alignment ("auto"); the charts are those chart selection
// chooses, in the order assign_genes gives them.  The result has the form of
// an example's framework.json, with every chart in `charts` and the chart
// shown in `chart`.
import { readAlignment } from "@hifuku/phylo/alignment.js";
import { resolveModel } from "@hifuku/phylo/models.js";
import { pyCompare } from "@hifuku/phylo/nj.js";
import { writeNewick } from "@hifuku/phylo/newick.js";
import { chartGeometry } from "./chart.js";
import { assignGenes, chartTable, selectCharts } from "./charts.js";
import { frameworkDigest, sha256Hex } from "./digest.js";
import { frameworkTaxa, geneTree } from "./inputs.js";

/**
 * A file's stem, as Python's Path(name).stem: the last part of its path,
 * without the last suffix.  A name whose only dot is its first character
 * keeps it.
 * @param {string} name
 */
export function stemOf(name) {
  const base = name.replace(/^.*[\\/]/, "");
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

/** Let the page draw between the long steps. */
const breath = () => new Promise((resolve) => setTimeout(resolve, 0));

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/** @typedef {{name: string, bytes: Uint8Array}} NamedBytes */
/** @typedef {{index: number, anchors: string[], label: string, genes: string[]}} Chart */

/**
 * What a built framework keeps for choosing a chart and for adding files,
 * beside the fields of framework.json: the files it was built from; the
 * genes that could not be used, with the reason; each gene's tree, Newick
 * text and SHA-256; the chart table; the charts that the selection chose;
 * and the metric and its constants.
 * @typedef {{files: NamedBytes[], failed: {label: string, reason: string}[], labels: string[],
 *   trees: Map<string, Tree>, newick: Map<string, string>, taxa: string[], table: any,
 *   chosen: Chart[], metric: any, check: any}} Pool
 */

/** @param {unknown} error */
const reasonOf = (error) => (error instanceof Error ? error.message : String(error));

/**
 * Build a framework from alignment files.  A file that cannot be read as
 * an alignment, or whose alignment gives no tree, is left out, and is
 * listed in pool.failed with the reason; the framework is built from the
 * rest, as `hifuku charts` would build it from the rest alone.
 * @param {NamedBytes[]} files
 * @param {any} defaults  defaults.json
 * @param {{progress?: (text: string) => void}} [options]
 * @returns {Promise<any>}
 */
export async function buildFramework(files, defaults, { progress = () => {} } = {}) {
  /** @type {Map<string, Uint8Array>} */
  const bytes = new Map();
  for (const f of files) {
    const label = stemOf(f.name);
    if (!label) throw new Error(`the file ${f.name} has no name to label its alignment with`);
    if (bytes.has(label)) throw new Error(`two files would both be labeled ${label}; rename one`);
    bytes.set(label, f.bytes);
  }
  /** @type {{label: string, reason: string}[]} */
  const failed = [];
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
  /** @type {Record<string, string>} */
  const texts = {};
  for (const label of [...bytes.keys()].sort(pyCompare)) {
    try {
      texts[label] = decoder.decode(bytes.get(label));
    } catch {
      failed.push({ label, reason: "it is not UTF-8 text" });
    }
  }
  const settings = defaults.settings;
  const constants = { ...defaults.constants, min_occupancy: settings.min_occupancy };
  /** @type {Map<string, Tree>} */
  const trees = new Map();
  /** @type {"DNA"|"AA"|null} */
  let seqType = null;
  const labelsRead = Object.keys(texts);
  for (const [k, label] of labelsRead.entries()) {
    progress(`Building the tree of ${label} (${k + 1} of ${labelsRead.length})...`);
    await breath();
    try {
      seqType ??= readAlignment(texts[label]).seqType;
      trees.set(label, geneTree({ alignments: texts, constants }, label));
    } catch (error) {
      failed.push({ label, reason: reasonOf(error) });
    }
  }
  const labels = [...trees.keys()];
  if (labels.length < 3) {
    const why = failed.length ? ` (${failed.map((f) => `${f.label}: ${f.reason}`).join("; ")})` : "";
    throw new Error(`a framework needs at least 3 alignments, and ${labels.length === 1 ? "1 was" : `${labels.length} were`} usable${why}`);
  }
  /** @type {Record<string, string>} */
  const alignments = Object.fromEntries(labels.map((label) => [label, texts[label]]));
  const framework = {
    schema: 1, dataset: null,
    model: resolveModel(settings.model, /** @type {"DNA"|"AA"} */ (seqType)).label, metric_w: settings.w,
    alignments, constants, layout: defaults.layout, requested: defaults.requested,
  };
  const c = constants;
  progress("Choosing the charts...");
  await breath();
  const taxa = frameworkTaxa(framework);
  const metric = { w: framework.metric_w, snap: c.anchor_snap, minShared: c.metric_min_shared_taxa,
                   globalIndex: new Map(taxa.map((t, i) => [t, i])) };
  const numerics = { maxSweeps: c.jacobi_max_sweeps, smacofIters: c.smacof_iters, smacofTol: c.smacof_tol };
  const table = chartTable(labels.map((label) => /** @type {Tree} */ (trees.get(label))), labels, metric, numerics);
  const { rows } = selectCharts(table, { tol: c.selection_tol, qMin: c.anchor_q_min,
                                         bFracMin: c.b_frac_threshold, ...numerics });
  const { anchors, genes } = assignGenes(table, rows);
  /** @type {Chart[]} */
  const chosen = anchors.map((/** @type {string[]} */ a, i) => ({ index: i, anchors: a, label: a.join("+"), genes: genes[i] }));
  progress("Taking the digests...");
  /** @type {Record<string, string>} */
  const sha256 = {};
  for (const label of labels) sha256[label] = await sha256Hex(/** @type {Uint8Array} */ (bytes.get(label)));
  /** @type {Pool} */
  const pool = {
    files, failed, labels, trees, taxa, table, chosen, metric,
    newick: new Map(labels.map((label) => [label, writeNewick(/** @type {Tree} */ (trees.get(label)))])),
    check: { ...metric, bFracMin: c.b_frac_threshold, qMin: c.anchor_q_min, maxSweeps: c.jacobi_max_sweeps },
  };
  const built = { ...framework, sha256, pool, charts: chosen, chart: chosen[0] };
  return { ...built, framework_digest: await digestOf(built, chosen) };
}

/**
 * The framework digest of a built framework with the given charts.
 * @param {any} framework @param {Chart[]} charts
 */
async function digestOf(framework, charts) {
  /** @type {Pool} */
  const pool = framework.pool;
  return frameworkDigest({
    scheme: framework.constants.digest_scheme, taxa: pool.taxa,
    alignments: pool.labels.map((label) => /** @type {[string, string, string]} */ (
      [label, framework.sha256[label], /** @type {string} */ (pool.newick.get(label))])),
    charts: charts.map((ch) => {
      const g = chartGeometry(ch.anchors.map((label) => /** @type {Tree} */ (pool.trees.get(label))), pool.check);
      return /** @type {[string[], number[][], number[][], number[][]]} */ ([ch.anchors, g.vertices, g.dist, g.qual]);
    }),
    model: framework.model, w: framework.metric_w,
  });
}

/**
 * The charts a gene can be surveyed on, best first: every chart of the
 * chart table that passes the checks of AnchorTriangle.from_anchors, by the
 * gene's misfit on it, with the chart the selection assigns the gene to
 * first and marked recommended.  A chart that the selection chose for other
 * genes is marked chosen.
 * @param {any} framework  a framework that buildFramework built
 * @param {string} gene
 * @returns {{anchors: string[], label: string, misfit: number, recommended: boolean, chosen: boolean}[]}
 */
export function chartChoices(framework, gene) {
  /** @type {Pool} */
  const pool = framework.pool;
  const { table } = pool;
  const g = table.genes.indexOf(gene);
  const c = framework.constants;
  const key = (/** @type {string[]} */ a) => [...a].sort(pyCompare).join("\0");
  const chosen = new Map(pool.chosen.map((ch) => [key(ch.anchors), ch]));
  const choices = table.triples.flatMap((/** @type {number[]} */ [a, b, x], /** @type {number} */ r) => {
    const fit = table.fit[g][r];
    const usable = Number.isFinite(table.Q[r]) && table.Q[r] >= c.anchor_q_min &&
      Math.min(table.B[a][b], table.B[a][x], table.B[b][x]) >= c.b_frac_threshold && !Number.isNaN(fit);
    if (!usable) return [];
    const anchors = [a, b, x].map((i) => table.labels[i]);
    const ch = chosen.get(key(anchors));
    return [{ anchors: ch ? ch.anchors : anchors, label: (ch ? ch.anchors : anchors).join("+"), misfit: fit,
              recommended: Boolean(ch?.genes.includes(gene)), chosen: Boolean(ch) }];
  });
  return choices.sort((/** @type {any} */ p, /** @type {any} */ q) => Number(q.recommended) - Number(p.recommended) || p.misfit - q.misfit);
}

/**
 * The genes of a framework that the page opens as its file holds it, and
 * does not build (a framework of the quartet metric): every gene of the
 * file, in sorted order, as makeTasks orders them.
 * @param {any} framework  framework.json
 * @returns {string[]}
 */
export function storedGenes(framework) {
  return Object.keys(framework.alignments).sort(pyCompare);
}

/**
 * The charts a gene can be surveyed on in a framework that the page opens
 * as its file holds it: the file's one chart, marked recommended when the
 * file assigns the gene to it.
 * @param {any} framework  framework.json
 * @param {string} gene
 * @returns {{anchors: string[], label: string, recommended: boolean}[]}
 */
export function storedChartChoices(framework, gene) {
  const { anchors, label, genes } = framework.chart;
  return [{ anchors, label, recommended: genes.includes(gene) }];
}

/** The frameworks made by withChart, by framework and anchors. @type {WeakMap<object, Map<string, Promise<any>>>} */
const WITH_CHART = new WeakMap();

/**
 * The framework showing the chart of the given anchors.  A chart the
 * selection chose is shown as it is.  Another chart is added after the
 * chosen ones, as a recipe that names one more chart adds it, which gives
 * the framework another digest; the framework holds the chosen charts and
 * at most one more.  Made once for each framework and chart.
 * @param {any} framework  a framework that buildFramework built
 * @param {string[]} anchors
 * @returns {Promise<any>}
 */
export function withChart(framework, anchors) {
  const base = framework.base ?? framework;
  let made = WITH_CHART.get(base);
  if (!made) WITH_CHART.set(base, (made = new Map()));
  const key = [...anchors].sort(pyCompare).join("\0");
  const known = made.get(key);
  if (known) return known;
  /** @type {Pool} */
  const pool = base.pool;
  const chosen = pool.chosen.find((ch) => [...ch.anchors].sort(pyCompare).join("\0") === key);
  const result = (async () => {
    if (chosen) return chosen === base.chart ? base : { ...base, base, chart: chosen };
    const extra = { index: pool.chosen.length, anchors, label: anchors.join("+"), genes: [] };
    const charts = [...pool.chosen, extra];
    return { ...base, base, charts, chart: extra, framework_digest: await digestOf(base, charts) };
  })();
  made.set(key, result);
  return result;
}
