// A framework built in the page from a reader's alignment files, as
// `hifuku charts` and then `hifuku framework build` build one with the
// settings of the page: each file's stem labels its alignment; the taxon
// table follows the labels in sorted order; the model follows the sequence
// type of the first alignment ("auto"); the charts are those chart selection
// chooses, in the order assign_genes gives them.  The result has the form of
// a file in web/fixtures/frameworks/, with every chart in `charts` and the
// chart shown in `chart`.
import { readAlignment } from "@hifuku/phylo/alignment.js";
import { resolveModel } from "@hifuku/phylo/models.js";
import { pyCompare } from "@hifuku/phylo/nj.js";
import { writeNewick } from "@hifuku/phylo/newick.js";
import { scaleConstant } from "@hifuku/phylo/quartet.js";
import { chartGeometry, quartetSampleSize } from "./chart.js";
import { assignGenes, chartTable, selectCharts, unplaced } from "./charts.js";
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
 * and the metric and its constants.  A framework of the quartet metric
 * also keeps the warnings of the build.
 * @typedef {{files: NamedBytes[], failed: {label: string, reason: string}[], labels: string[],
 *   trees: Map<string, Tree>, newick: Map<string, string>, taxa: string[], table: any,
 *   chosen: Chart[], metric: any, check: any, warnings?: string[]}} Pool
 */

/** @param {unknown} error */
const reasonOf = (error) => (error instanceof Error ? error.message : String(error));

/**
 * Python's format(x, ".4g") for a finite x: four significant digits, in
 * exponent notation when the decimal exponent is below -4 or at least 4,
 * with trailing zeros removed.  A value half way between two such numbers
 * is rounded up, as toExponential rounds it, where Python rounds the exact
 * value to even; the text is for messages only.
 * @param {number} x
 * @returns {string}
 */
export function formatG4(x) {
  const [mantissa, e] = x.toExponential(3).split("e");
  const exp = Number(e);
  const trim = (/** @type {string} */ s) => (s.includes(".") ? s.replace(/0+$/, "").replace(/\.$/, "") : s);
  if (exp < -4 || exp >= 4) return `${trim(mantissa)}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
  return trim(x.toFixed(3 - exp));
}

/** The reason a gene that no chosen chart places is left out. */
const UNPLACED = "it does not fit any of the chosen charts";

/**
 * Build a framework from alignment files.  A file that cannot be read as
 * an alignment, or whose alignment gives no tree, is left out, and is
 * listed in pool.failed with the reason; the framework is built from the
 * rest, as `hifuku charts` would build it from the rest alone.
 *
 * With metric "quartet" the build follows `hifuku charts --metric
 * quartet`: the scale constant k_F of the trees of every gene, then the
 * quartet chart table, the selection and the assignment.  A gene that no
 * chosen chart places, which Python refuses with UnplacedGeneError, is left
 * out and listed in pool.failed with the reason, and the framework is built
 * again from the rest.  pool.warnings holds Python's warning for each gene
 * that needs more quartets than the cap on its chart at the default cell.
 *
 * onStep is given a structured event for the data read (once), each gene's
 * tree, each anchor pair and each triple measured, and the charts chosen
 * (the StepEvent of charts.js).  It reports the work and changes none of it.
 * @param {NamedBytes[]} files
 * @param {any} defaults  defaults.json
 * @param {{progress?: (text: string) => void, onStep?: (event: import("./charts.js").StepEvent) => void,
 *   metric?: "branch_score"|"quartet"}} [options]
 * @returns {Promise<any>}
 */
export async function buildFramework(files, defaults,
  { progress = () => {}, onStep = () => {}, metric = "branch_score" } = {}) {
  if (metric !== "branch_score" && metric !== "quartet") throw new Error(`unknown tree metric ${metric}`);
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
      const tree = geneTree({ alignments: texts, constants }, label);
      trees.set(label, tree);
      onStep({ kind: "tree", index: k, label, newick: writeNewick(tree) });
    } catch (error) {
      failed.push({ label, reason: reasonOf(error) });
    }
  }
  const c = constants;
  const numerics = { maxSweeps: c.jacobi_max_sweeps, smacofIters: c.smacof_iters, smacofTol: c.smacof_tol };
  let dataReported = false;
  const model = () => resolveModel(settings.model, /** @type {"DNA"|"AA"} */ (seqType)).label;
  for (;;) {
    const labels = [...trees.keys()];
    if (labels.length < 3) {
      const why = failed.length ? ` (${failed.map((f) => `${f.label}: ${f.reason}`).join("; ")})` : "";
      throw new Error(`a framework needs at least 3 alignments, and ${labels.length === 1 ? "1 was" : `${labels.length} were`} usable${why}`);
    }
    /** @type {Record<string, string>} */
    const alignments = Object.fromEntries(labels.map((label) => [label, texts[label]]));
    const framework = {
      schema: 1, dataset: null, model: model(), metric_w: settings.w,
      alignments, constants, layout: defaults.layout, requested: defaults.requested,
    };
    progress("Choosing the charts...");
    await breath();
    const taxa = frameworkTaxa(framework);
    if (!dataReported) {
      dataReported = true;
      onStep({ kind: "data", genes: labels.length, taxa: taxa.length, files: files.length });
    }
    const globalIndex = new Map(taxa.map((t, i) => [t, i]));
    const pool = labels.map((label) => /** @type {Tree} */ (trees.get(label)));
    const branchScore = { w: framework.metric_w, snap: c.anchor_snap, minShared: c.metric_min_shared_taxa, globalIndex };
    /** @type {any} */
    let table;
    /** @type {any} */
    let fields = {};
    /** @type {any} */
    let metricOptions = branchScore;
    if (metric === "quartet") {
      progress("Computing the scale constant k_F of the quartet metric...");
      await breath();
      const quartet = quartetConstants(c, pool, labels, globalIndex);
      metricOptions = { ...branchScore, quartet: { k: quartet.k, rho: quartet.rho, n: quartet.n, salt: BigInt(quartet.salt) } };
      const search = { kind: /** @type {"quartet"} */ ("quartet"), globalIndex,
                       quartet: { ...metricOptions.quartet, delta: c.quartet_quality_delta,
                                  bins: c.quartet_floor_bins, minTaxa: c.quartet_min_taxa } };
      table = chartTable(pool, labels, search, numerics, { progress, onStep });
      fields = { metric: "quartet", quartet };
    } else {
      table = chartTable(pool, labels, branchScore, numerics, { onStep });
    }
    const { rows } = selectCharts(table, { tol: c.selection_tol, qMin: c.anchor_q_min,
                                           bFracMin: c.b_frac_threshold, ...numerics });
    const lost = metric === "quartet" ? unplaced(table, rows) : [];
    if (lost.length) {
      // As `hifuku charts` would build the framework from the rest alone.
      for (const label of lost) {
        failed.push({ label, reason: UNPLACED });
        trees.delete(label);
      }
      continue;
    }
    const { anchors, genes } = assignGenes(table, rows);
    /** @type {Chart[]} */
    const chosen = anchors.map((/** @type {string[]} */ a, i) => ({ index: i, anchors: a, label: a.join("+"), genes: genes[i] }));
    // The table column of each chosen chart, in the order of the charts.
    onStep({ kind: "chosen", columns: chosen.map((chart) => /** @type {number} */ (rows.find((r) =>
      table.triples[r].map((/** @type {number} */ i) => table.labels[i]).join("\0") === chart.anchors.join("\0")))) });
    const check = { ...metricOptions, bFracMin: c.b_frac_threshold, qMin: c.anchor_q_min, maxSweeps: c.jacobi_max_sweeps };
    const warnings = metric === "quartet" ? sampleSizeWarnings(chosen, trees, fields.quartet, c, globalIndex) : [];
    progress("Taking the digests...");
    /** @type {Record<string, string>} */
    const sha256 = {};
    for (const label of labels) sha256[label] = await sha256Hex(/** @type {Uint8Array} */ (bytes.get(label)));
    /** @type {Pool} */
    const held = {
      files, failed, labels, trees, taxa, table, chosen, metric: metricOptions, check,
      newick: new Map(labels.map((label) => [label, writeNewick(/** @type {Tree} */ (trees.get(label)))])),
      ...(metric === "quartet" ? { warnings } : {}),
    };
    const built = { ...framework, ...fields, sha256, pool: held, charts: chosen, chart: chosen[0] };
    return { ...built, framework_digest: await digestOf(built, chosen) };
  }
}

/**
 * The quartet fields of a framework built from these trees, as
 * web_export.quartet_fields writes them: the scale constant k_F of the trees
 * (QuartetMetric.from_anchors), the cap of the sample size, the salt of the
 * sample seed as decimal text, the weight of the rate term, the scaled
 * length x*, the floor of placement taxa, the cell that "auto" gives, the
 * workgroups of the column dispatch for each walker, and the invocations of
 * a workgroup and the most pairs in one submit of the pair kernel.
 * @param {any} c  the constants
 * @param {Tree[]} trees @param {string[]} labels @param {Map<string, number>} globalIndex
 */
function quartetConstants(c, trees, labels, globalIndex) {
  const k = scaleConstant(trees, { n: c.quartet_n, salt: BigInt(c.quartet_salt), xStar: c.quartet_x_star,
                                   globalIndex, labels });
  return { k, n: c.quartet_n, salt: c.quartet_salt, rho: c.quartet_rho, x_star: c.quartet_x_star,
           min_taxa: c.quartet_min_taxa, auto_cell: c.quartet_cell,
           column_groups: c.quartet_column_groups, pair_threads: c.quartet_pair_threads,
           pair_submit: c.quartet_pair_submit };
}

/**
 * The warning of anchor_triangle.quartet_sample_size for each gene that
 * needs more quartets than the cap on the chart it is assigned to, at the
 * cell that "auto" gives: the size N_g would take without the cap, against
 * the cap, which the survey uses.  In the order of the charts and of their
 * genes.
 * @param {Chart[]} charts @param {Map<string, Tree>} trees @param {any} quartet  the quartet fields
 * @param {any} c  the constants @param {Map<string, number>} globalIndex
 * @returns {string[]}
 */
function sampleSizeWarnings(charts, trees, quartet, c, globalIndex) {
  const options = { cap: quartet.n, salt: BigInt(quartet.salt), k: quartet.k, rho: quartet.rho, globalIndex,
                    tolerance: c.quartet_second_order_tolerance, minTaxa: quartet.min_taxa };
  return charts.flatMap((chart) => {
    const anchors = chart.anchors.map((label) => /** @type {Tree} */ (trees.get(label)));
    return chart.genes.flatMap((gene) => {
      const size = quartetSampleSize(quartet.auto_cell, anchors, /** @type {Tree} */ (trees.get(gene)), options);
      const needed = Math.max(size.firstOrder, size.secondOrder);
      if (needed <= quartet.n) return [];
      return [`gene '${gene}' on chart '${chart.label}' needs a quartet sample of N = ${needed} quartets to match ` +
              `the cell ${formatG4(quartet.auto_cell)}, which is more than the cap of ${quartet.n}.  The survey ` +
              `uses ${quartet.n} quartets`];
    });
  });
}

/**
 * The framework digest of a built framework with the given charts, with
 * the quartet fields for a framework of the quartet metric.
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
    ...(framework.metric === "quartet" ? { quartet: framework.quartet } : {}),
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
  // The check of each pair: B_frac at least the threshold under the branch
  // score, and the quality above the pair's floor under the quartet metric.
  const passes = table.floor === null
    ? (/** @type {number} */ i, /** @type {number} */ j) => table.B[i][j] >= c.b_frac_threshold
    : (/** @type {number} */ i, /** @type {number} */ j) => table.B[i][j] > table.floor[i][j];
  const choices = table.triples.flatMap((/** @type {number[]} */ [a, b, x], /** @type {number} */ r) => {
    const fit = table.fit[g][r];
    const usable = Number.isFinite(table.Q[r]) && table.Q[r] >= c.anchor_q_min &&
      passes(a, b) && passes(a, x) && passes(b, x) && !Number.isNaN(fit);
    if (!usable) return [];
    const anchors = [a, b, x].map((i) => table.labels[i]);
    const ch = chosen.get(key(anchors));
    return [{ anchors: ch ? ch.anchors : anchors, label: (ch ? ch.anchors : anchors).join("+"), misfit: fit,
              recommended: Boolean(ch?.genes.includes(gene)), chosen: Boolean(ch) }];
  });
  return choices.sort((/** @type {any} */ p, /** @type {any} */ q) => Number(q.recommended) - Number(p.recommended) || p.misfit - q.misfit);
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
