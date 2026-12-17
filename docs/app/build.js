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

/**
 * Build a framework from alignment files.
 * @param {{name: string, bytes: Uint8Array}[]} files
 * @param {any} defaults  defaults.json
 * @param {{progress?: (text: string) => void}} [options]
 * @returns {Promise<any>}
 */
export async function buildFramework(files, defaults, { progress = () => {} } = {}) {
  if (files.length < 3) {
    throw new Error(`a framework needs at least 3 alignments, and ${files.length === 1 ? "1 was" : `${files.length} were`} given`);
  }
  /** @type {Map<string, Uint8Array>} */
  const bytes = new Map();
  for (const f of files) {
    const label = stemOf(f.name);
    if (!label) throw new Error(`the file ${f.name} has no name to label its alignment with`);
    if (bytes.has(label)) throw new Error(`two files would both be labeled ${label}; rename one`);
    bytes.set(label, f.bytes);
  }
  const labels = [...bytes.keys()].sort(pyCompare);
  const decoder = new TextDecoder("utf-8", { ignoreBOM: true, fatal: true });
  /** @type {Record<string, string>} */
  const alignments = {};
  for (const label of labels) {
    try {
      alignments[label] = decoder.decode(bytes.get(label));
    } catch {
      throw new Error(`${label} is not UTF-8 text`);
    }
  }
  const settings = defaults.settings;
  const first = readAlignment(alignments[labels[0]]);
  const framework = {
    schema: 1, dataset: null,
    model: resolveModel(settings.model, first.seqType).label, metric_w: settings.w,
    alignments,
    constants: { ...defaults.constants, min_occupancy: settings.min_occupancy },
    layout: defaults.layout, requested: defaults.requested,
  };
  const c = framework.constants;
  /** The trees, one at a time, so the page can say how far it is. @type {import("@hifuku/phylo/tree.js").Tree[]} */
  const trees = [];
  for (const [k, label] of labels.entries()) {
    progress(`Building the tree of ${label} (${k + 1} of ${labels.length})...`);
    await breath();
    try {
      trees.push(geneTree(framework, label));
    } catch (error) {
      throw new Error(`${label}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  progress("Choosing the charts...");
  await breath();
  const taxa = frameworkTaxa(framework);
  const metric = { w: framework.metric_w, snap: c.anchor_snap, minShared: c.metric_min_shared_taxa,
                   globalIndex: new Map(taxa.map((t, i) => [t, i])) };
  const numerics = { maxSweeps: c.jacobi_max_sweeps, smacofIters: c.smacof_iters, smacofTol: c.smacof_tol };
  const table = chartTable(trees, labels, metric, numerics);
  const { rows } = selectCharts(table, { tol: c.selection_tol, qMin: c.anchor_q_min,
                                         bFracMin: c.b_frac_threshold, ...numerics });
  if (!rows.length) throw new Error("no three of these alignments make a usable chart");
  const { anchors, genes } = assignGenes(table, rows);
  const treeOf = new Map(labels.map((label, k) => [label, trees[k]]));
  const charts = anchors.map((/** @type {string[]} */ a, i) => {
    const geometry = chartGeometry(a.map((label) => /** @type {any} */ (treeOf.get(label))),
      { ...metric, bFracMin: c.b_frac_threshold, qMin: c.anchor_q_min, maxSweeps: c.jacobi_max_sweeps });
    return { index: i, anchors: a, label: a.join("+"), genes: genes[i], geometry };
  });
  progress("Taking the digests...");
  /** @type {Record<string, string>} */
  const sha256 = {};
  for (const label of labels) sha256[label] = await sha256Hex(/** @type {Uint8Array} */ (bytes.get(label)));
  const digest = await frameworkDigest({
    scheme: c.digest_scheme, taxa,
    alignments: labels.map((label) => [label, sha256[label], writeNewick(/** @type {any} */ (treeOf.get(label)))]),
    charts: charts.map((ch) => [ch.anchors, ch.geometry.vertices, ch.geometry.dist, ch.geometry.qual]),
    model: framework.model, w: framework.metric_w,
  });
  const chartsOut = charts.map(({ geometry, ...rest }) => rest);
  return { ...framework, framework_digest: digest, sha256, charts: chartsOut, chart: chartsOut[0] };
}
