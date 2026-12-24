// A task's parsed data from the framework's FASTA texts (the alignment, the
// start tree, the anchor trees, the extent and the niche side), and its
// device inputs from that: the niche grid, the start trees' canonical flat
// states, the packed inputs of the peel, and the chart's placement tables.
// Each mirrors the Python helper that
// DeviceBackend.prepare and WgslWalk call, so the page and Python compute the
// same words: walk_state.device_grid, canonical_flat and
// device_backend.seed_state; wgsl.walker._inputs; chain_tree._anchor_reference
// and wgsl.placement._tables.  The trees, the split keys and the model come
// from @hifuku/phylo.  None of them uses an approximated Math function.

import { roundHalfEven } from "@hifuku/exact/round.js";
import { pcg64Seeded } from "@hifuku/exact/seedsequence.js";
import { readAlignment } from "@hifuku/phylo/alignment.js";
import { buildModel, frameworkModel } from "@hifuku/phylo/models.js";
import { njTree, pyCompare } from "@hifuku/phylo/nj.js";
import { anchorTable, distanceMatrix, placementTaxa, sampleRows } from "@hifuku/phylo/quartet.js";
import { leafValue, restrictedSplits } from "@hifuku/phylo/splits.js";
import { canonicalPermutation, relabelTo } from "@hifuku/phylo/tree.js";
import { chartGeometry, embedTriangle, gridExtent, quartetSampleSize, resonantCell } from "./chart.js";
import { sha256Hex, taskDigest } from "./digest.js";
import { pack } from "./packing.js";
import { modelPacked } from "./model.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/** @typedef {import("@hifuku/phylo/alignment.js").Alignment} Alignment */

/**
 * The dense device allocation of the niche map, as walk_state.device_grid.
 * @param {number} cell @param {number} origin @param {number} extent
 */
export function deviceGrid(cell, origin, extent) {
  const nOff = roundHalfEven(extent / cell);
  const nSide = 2 * nOff;
  return { n_off: nOff, n_side: nSide, grid_lo: origin - nOff * cell, sink: nSide * nSide };
}

/**
 * The flat state of a start tree as the pool holds it, float32 (4 nNodes):
 * parents, left children, right children and edge lengths, zero on the root,
 * renumbered into canonical form, as device_backend.seed_state.
 * @param {Tree} tree
 */
export function seedState(tree) {
  const n = tree.nNodes;
  const flat = new Float32Array(4 * n);
  for (let v = 0; v < n; v++) {
    flat[v] = tree.parent[v];
    flat[n + v] = tree.left[v];
    flat[2 * n + v] = tree.right[v];
    flat[3 * n + v] = Number.isFinite(tree.edge[v]) ? tree.edge[v] : 0;
  }
  const link = (/** @type {number} */ block, /** @type {number} */ v) => Math.round(flat[block * n + v]);
  let root = -1;
  for (let v = 0; v < n && root < 0; v++) if (link(0, v) < 0) root = v;
  const newOf = canonicalPermutation(Array.from({ length: n }, (_, v) => link(1, v)),
                                     Array.from({ length: n }, (_, v) => link(2, v)),
                                     root, tree.nLeaves, n);
  const out = new Float32Array(4 * n);
  for (let block = 0; block < 3; block++) {
    for (let v = 0; v < n; v++) {
      const l = link(block, v);
      out[block * n + newOf[v]] = l >= 0 ? newOf[l] : -1;
    }
  }
  for (let v = 0; v < n; v++) out[3 * n + newOf[v]] = flat[3 * n + v];
  return out;
}

/**
 * The start states of a task's start trees, in the leaf order of the first,
 * which is the survey's shared leaf order (tree_io.reference_leaf_order), as
 * the words of the export's start_state.
 * @param {Tree[]} trees
 */
export function startState(trees) {
  const canon = trees[0].names.slice(0, trees[0].nLeaves);
  const states = trees.map((t) => seedState(relabelTo(t, canon)));
  const out = new Float32Array(states.reduce((n, s) => n + s.length, 0));
  let at = 0;
  for (const s of states) {
    out.set(s, at);
    at += s.length;
  }
  return new Uint32Array(out.buffer);
}

/**
 * The peel's packed inputs, as wgsl.walker._inputs: the tip codes of each
 * leaf of the shared leaf order, the pattern weights and the frequencies as
 * float32.
 * @param {string[]} leafNames  the shared leaf order
 * @param {Alignment} alignment  as readAlignment gives it, one row per label
 * @param {number[]} freqs  the model's normalized frequencies
 */
export function peelInputs(leafNames, alignment, freqs) {
  return peelPacked(leafNames, alignment, freqs).words;
}

/**
 * The peel's packed inputs of peelInputs, with their layout, whose offsets
 * the peel and the product kernels read as INPUT_* constants.
 * @param {string[]} leafNames
 * @param {Alignment} alignment  as readAlignment gives it
 * @param {number[]} freqs
 */
export function peelPacked(leafNames, alignment, freqs) {
  const nP = alignment.nPatterns;
  const bytes = alignment.patterns;
  const row = new Map(alignment.labels.map((label, i) => [label, i]));
  const codes = new Uint32Array(leafNames.length * nP);
  leafNames.forEach((name, i) => {
    const r = row.get(name);
    if (r === undefined) throw new Error(`tree leaf ${name} is not in the alignment`);
    for (let j = 0; j < nP; j++) codes[i * nP + j] = bytes[r * nP + j];
  });
  return pack([["codes", codes], ["weights", Uint32Array.from(alignment.weights)],
               ["freqs", Float32Array.from(freqs)]]);
}

/**
 * The framework's taxa in the order of its taxon table, as Framework.build
 * fills it: the genes in Python's order of their labels (by code point),
 * each alignment's names in the order of its text, and each name at its
 * first appearance.  A taxon's position is its global index.
 * @param {any} framework  framework.json, with its alignments' texts
 * @returns {string[]}
 */
export function frameworkTaxa(framework) {
  /** @type {string[]} */
  const taxa = [];
  const seen = new Set();
  for (const gene of Object.keys(framework.alignments).sort(pyCompare)) {
    for (const name of readAlignment(framework.alignments[gene]).labels) {
      if (!seen.has(name)) {
        seen.add(name);
        taxa.push(name);
      }
    }
  }
  return taxa;
}

/** What each framework holds once built. @type {WeakMap<object, PreparedFramework>} */
const PREPARED = new WeakMap();
/**
 * The parsed data of each task, built once for each framework, gene and
 * set of run parameters, which are all that it reads.
 * @type {WeakMap<object, Map<string, ParsedTask>>}
 */
const PARSED = new WeakMap();

/**
 * @typedef {{taxa: string[], globalIndex: Map<string, number>, anchors: Tree[],
 *            chart: {vertices: number[][], dist: number[][], qual: number[][], Q: number},
 *            metric: import("./chart.js").MetricOptions}} PreparedFramework
 */

/**
 * The placement of a gene on a quartet chart, as cpu_backend.QuartetPlacement:
 * N_g, the placement taxa (global indices, ascending), the rows of the
 * placement sample, the terms of the three anchors on it, and the anchor
 * distances on the placement taxa with their vertices.
 * @typedef {{n: number, taxa: number[], rows: number[][],
 *            table: ReturnType<typeof anchorTable>,
 *            dist: number[], vertices: number[][]}} GenePlacement
 */

/**
 * @typedef {{alignment: Alignment, startTrees: Tree[], anchors: Tree[],
 *            extent: number, cell: number, quartet: GenePlacement|null}} ParsedTask
 */

/**
 * The constants of the quartet metric of a framework, or undefined for the
 * branch score.  The salt is decimal text in the framework file, because it
 * does not fit the integers that JSON readers hold exactly.
 * @param {any} framework
 * @returns {{k: number, rho: number, n: number, salt: bigint}|undefined}
 */
export function quartetOf(framework) {
  if (framework.metric !== "quartet") return undefined;
  const q = framework.quartet;
  return { k: q.k, rho: q.rho, n: q.n, salt: BigInt(q.salt) };
}

/**
 * The placement of a gene on a quartet chart, as QuartetPlacement.for_gene:
 * the placement taxa (the taxa the gene shares with all three anchors),
 * their sample of N_g quartets, the three anchor distances on that sample
 * (QuartetMetric.distance_matrix), their embedding in the plane
 * (anchor_triangle.anchors_on_placement_taxa) and the anchor table.
 * N_g is the framework's quartet_n of the gene when the framework holds
 * one, as an exported framework does for its one chart.  Otherwise N_g is
 * computed for the chart the framework shows, at the given cell, as
 * anchor_triangle.quartet_sample_size computes it at the gene's tree.
 * The sample is sampleRows of the placement taxa with N_g rows: the first
 * N_g rows of the pilot when the placement taxa have more quartets than
 * the cap, and otherwise a draw of its own of N_g rows.
 * A gene with fewer placement taxa than the floor is refused, as
 * PlacementFloorError refuses it.
 * @param {any} framework
 * @param {string} gene
 * @param {Tree} geneTree  a tree of the gene, normally its neighbor-joining tree
 * @param {Tree[]} anchors
 * @param {number} [cell]  the niche side, by default the cell that "auto" gives
 * @returns {GenePlacement}
 */
export function genePlacement(framework, gene, geneTree, anchors, cell = framework.quartet.auto_cell) {
  const q = /** @type {NonNullable<ReturnType<typeof quartetOf>>} */ (quartetOf(framework));
  const { globalIndex } = prepareFramework(framework);
  const taxa = placementTaxa(geneTree.names.slice(0, geneTree.nLeaves), anchors, globalIndex);
  const floor = framework.quartet.min_taxa;
  if (taxa.length < floor) {
    throw new Error(`gene ${gene} shares ${taxa.length} taxa with all three anchors of chart ` +
                    `${framework.chart.label}, below the floor of ${floor} taxa that the quartet ` +
                    "distance needs to place a gene; the gene is not placed on this chart");
  }
  const held = framework.quartet_n?.[gene];
  if (held !== undefined && (!Number.isInteger(held) || held < 1)) {
    throw new Error(`the quartet sample size ${held} of gene ${gene} is not a positive integer`);
  }
  const n = held ?? quartetSampleSize(cell, anchors, geneTree, {
    cap: q.n, salt: q.salt, k: q.k, rho: q.rho, globalIndex,
    tolerance: framework.constants.quartet_second_order_tolerance, minTaxa: floor }).n;
  const rows = sampleRows(taxa, n, q.salt);
  const D = distanceMatrix(anchors, rows, q.k, q.rho, globalIndex);
  const dist = [D[0][1], D[0][2], D[1][2]];
  return { n, taxa, rows, table: anchorTable(anchors, rows, q.k, globalIndex), dist,
           vertices: embedTriangle(dist[0], dist[1], dist[2]) };
}

/**
 * The neighbor-joining tree of one of the framework's genes, as the framework
 * holds it (Framework.build, nj.nj_tree): from the gene's FASTA text, with
 * the framework's occupancy floor and the cap of the distance corrections.
 * Every taxon of the gene is in the framework's taxa, so no restriction
 * applies.  A framework that buildFramework built holds each gene's tree
 * already, and gives a copy of it, so that a caller that changes the tree
 * does not change the framework's.
 * @param {any} framework @param {string} gene
 * @returns {Tree}
 */
export function geneTree(framework, gene) {
  const held = framework.pool?.trees.get(gene);
  if (held) return copyTree(held);
  const c = framework.constants;
  return njTree(readAlignment(framework.alignments[gene]),
                { minOccupancy: c.min_occupancy, cap: c.saturated_dist });
}

/** A tree whose arrays are copies. @param {Tree} t @returns {Tree} */
function copyTree(t) {
  return { nLeaves: t.nLeaves, nNodes: t.nNodes, names: [...t.names], parent: [...t.parent],
           left: [...t.left], right: [...t.right], edge: [...t.edge] };
}

/**
 * The parsed data of a task, from the framework's FASTA texts, as
 * DeviceBackend.prepare and driver._resolve_cell have it: the gene's
 * alignment, its start tree (the gene's neighbor-joining tree, as
 * SurveyRun.context gives it), the chart's anchor trees, the extent of the
 * device grid (grid_extent) and the niche side (resonant_cell, unless the
 * task states one).  Built once for each task.
 * @param {any} framework  framework.json
 * @param {any} task  a task of framework.json
 * @returns {ParsedTask}
 */
export function parseTask(framework, task) {
  let made = PARSED.get(framework);
  if (!made) PARSED.set(framework, (made = new Map()));
  const key = `${task.gene}/${JSON.stringify(task.inputs.requested)}`;
  const known = made.get(key);
  if (known) return known;
  const { anchors, chart, metric } = prepareFramework(framework);
  const alignment = readAlignment(framework.alignments[task.gene]);
  const start = geneTree(framework, task.gene);
  const requested = task.inputs.requested;
  // For a quartet chart, the anchor distances on the placement taxa place
  // the walkers and set the extent (WgslBackend._allocate), and "auto" is
  // the fixed cell of the quartet constants (driver._resolve_cell).
  // N_g, when the framework does not hold it, is computed at this cell
  // (driver._resolve_quartet_sample).
  const auto = () => (metric.quartet ? framework.quartet.auto_cell
    : resonantCell(chart.vertices, start, anchors, metric));
  const cell = requested.cell === "auto" ? auto() : requested.cell;
  const quartet = metric.quartet ? genePlacement(framework, task.gene, start, anchors, cell) : null;
  const parsed = { alignment, startTrees: [start], anchors, quartet,
                   extent: gridExtent(quartet ? quartet.vertices : chart.vertices, requested.origin),
                   cell };
  made.set(key, parsed);
  return parsed;
}

/**
 * The placement of a gene on the framework's chart, as parseTask finds it
 * with the framework's run parameters, or null for a chart of the branch
 * score.  The placement does not depend on the run parameters, so it is
 * the placement of every survey of the gene on the chart.
 * @param {any} framework  framework.json
 * @param {string} gene
 * @returns {GenePlacement|null}
 */
export function placementOfGene(framework, gene) {
  return parseTask(framework, { gene, inputs: { requested: framework.requested } }).quartet;
}

/**
 * What a framework holds, built from its FASTA texts as Framework.build
 * builds it: the taxa in the order of the taxon table and their global
 * indices, the chart's anchor trees, and the chart as
 * AnchorTriangle.from_anchors makes it (the anchors' distances and B_frac,
 * the checks, the vertices and the quality Q).  Built once for each
 * framework.  A chart that fails a check is refused, as Python refuses it.
 * @param {any} framework  framework.json
 * @returns {PreparedFramework}
 */
export function prepareFramework(framework) {
  const known = PREPARED.get(framework);
  if (known) return known;
  const c = framework.constants;
  const taxa = frameworkTaxa(framework);
  const globalIndex = new Map(taxa.map((t, i) => [t, i]));
  const anchors = framework.chart.anchors.map((/** @type {string} */ a) => geneTree(framework, a));
  const quartet = quartetOf(framework);
  const metric = { w: framework.metric_w, snap: c.anchor_snap, minShared: c.metric_min_shared_taxa,
                   globalIndex, ...(quartet ? { quartet } : {}) };
  const chart = chartGeometry(anchors, { ...metric, bFracMin: c.b_frac_threshold, qMin: c.anchor_q_min,
                                         maxSweeps: c.jacobi_max_sweeps });
  const prepared = { taxa, globalIndex, anchors, chart, metric };
  PREPARED.set(framework, prepared);
  return prepared;
}

/**
 * The placement tables of a chart for walkers shaped like walkTree, as
 * wgsl.placement._tables of chart_data: for each anchor, the keys and
 * lengths of its splits over the taxa it shares with walkTree, and
 * walkTree's leaf values with zero at each leaf the anchor lacks.
 * @param {Tree} walkTree  in the shared leaf order
 * @param {Tree[]} anchors  the chart's three anchors, in its order
 * @param {string[]} taxa  the framework's taxa, whose positions are the global indices
 */
export function placementData(walkTree, anchors, taxa) {
  return placementTables(walkTree, anchors, taxa).packed.words;
}

/**
 * The placement tables of placementData, with their layout, whose offsets the
 * placement kernel reads as DATA_* constants, and for each anchor the count
 * of its splits, the count of the taxa it shares with walkTree, and its
 * float32 split lengths, from which the kernel's constants follow.
 * @param {Tree} walkTree @param {Tree[]} anchors @param {string[]} taxa
 */
export function placementTables(walkTree, anchors, taxa) {
  const globalIndex = new Map(taxa.map((name, i) => [name, i]));
  const walkNames = walkTree.names.slice(0, walkTree.nLeaves);
  /** @type {[string, Float32Array|BigUint64Array][]} */
  const arrays = [];
  /** @type {{nRef: number, nShared: number, lengths: Float32Array}[]} */
  const info = [];
  anchors.forEach((anchor, k) => {
    const anchorNames = new Set(anchor.names.slice(0, anchor.nLeaves));
    const keep = new Set(walkNames.filter((name) => anchorNames.has(name)));
    const { keys, lengths } = restrictedSplits(anchor, keep, globalIndex);
    const leaves = BigUint64Array.from(walkNames, (name) =>
      (keep.has(name) ? leafValue(/** @type {number} */ (globalIndex.get(name))) : 0n));
    arrays.push([`keys${k}`, keys], [`lengths${k}`, lengths], [`leaves${k}`, leaves]);
    info.push({ nRef: keys.length, nShared: keep.size, lengths });
  });
  return { packed: pack(arrays), anchors: info };
}

/**
 * The quartet tables of a gene on a quartet chart, as
 * placement.quartet_chart_data makes them and placement._tables packs them:
 * the leaf node in walkTree of each taxon of each quartet (uint32, four rows
 * of N), and the topology (int32) and the float32 scaled length of each
 * quartet of each anchor (three rows of N).  The packed layout gives the
 * DATA_* offsets of the column and quartet placement kernels.
 * @param {Tree} walkTree  the walker's leaf order
 * @param {GenePlacement} quartet
 * @param {Map<string, number>} globalIndex
 */
export function quartetTables(walkTree, quartet, globalIndex) {
  const N = quartet.rows.length;
  /** @type {Map<number, number>} */
  const leafOf = new Map();
  for (let i = 0; i < walkTree.nLeaves; i++) {
    leafOf.set(/** @type {number} */ (globalIndex.get(walkTree.names[i])), i);
  }
  const leaves = new Uint32Array(4 * N);
  quartet.rows.forEach((row, q) => {
    row.forEach((g, j) => {
      const leaf = leafOf.get(g);
      if (leaf === undefined) throw new Error(`the walker's tree does not hold global taxon ${g}`);
      leaves[j * N + q] = leaf;
    });
  });
  const top = new Int32Array(3 * N);
  const x = new Float32Array(3 * N);
  quartet.table.topology.forEach((t, a) => top.set(t, a * N));
  quartet.table.x.forEach((v, a) => x.set(v, a * N));
  return { packed: pack([["leaves", leaves], ["anchor_top", top], ["anchor_x", x]]), anchors: [] };
}

/**
 * A task of framework.json for one gene on the framework's chart, made in
 * the page as scripts/web_export.py prepare_task makes it, without the
 * fields that follow the walker count (sizedTask adds those) or the device
 * inputs (completeTask adds those).  The sizes come from the gene's start
 * tree and alignment: the walk's buffers as wgsl/walk.py walker_buffers
 * sizes them, the bytes that one walker adds to each of the largest
 * bindings as wgsl/backend.py _walker_bytes, and the host generator as
 * np.random.default_rng(seed) starts.
 * @param {any} framework  framework.json
 * @param {string} gene
 * @param {any} requested  the run's parameters as the batch asks for them
 */
export function buildTask(framework, gene, requested) {
  const c = framework.constants;
  const draft = { gene, chart: framework.chart.index, inputs: { requested } };
  const parsed = parseTask(framework, draft);
  const start = parsed.startTrees[0];
  const L = start.nLeaves, N = start.nNodes;
  const P = parsed.alignment.nPatterns;
  const S = frameworkModel(framework.model).freqs.length;
  const K = requested.walk_steps;
  const grid = deviceGrid(parsed.cell, requested.origin, parsed.extent);
  const partials = Math.max(L - 2, 1) * S * P;
  const peelState = (2 * L - 1) + Math.max(L - 2, 1) * P;
  /** moves._out_words @param {number} k */
  const moveWords = (k) => k * (4 * (2 * L - 1) + 8) + 4;
  // Under the quartet metric the column buffer, column_words words for each
  // row of the placement sample, replaces the scratch of the branch-score
  // placement (walk.walker_buffers).
  const quartet = parsed.quartet;
  const placeScratch = quartet ? ["walk_quartet_cols", c.column_words * quartet.rows.length]
    : ["walk_place_scratch", 3 * N];
  const walkBuffers = [
    ["walk_states", 4 * N], ["walk_rng", 4], ["walk_parent_fit", 1],
    ["walk_moves_out", moveWords(1)], ["walk_moves_scratch", 8 * (2 * L - 1) + 3 * (L - 1)],
    ["walk_orders", (L - 1) * 3], ["walk_stacks", 2 * N], ["walk_edge_lengths", N],
    ["walk_pmat", N * S * S], ["walk_partials", partials], ["walk_peel_out", c.peel_record_words],
    ["walk_place_out", c.place_out_words], placeScratch, ["walk_canon_of", N],
    ["walk_prev_lengths", N], ["walk_prev_children", 2 * N], ["walk_rebuild", N],
    ["walk_peel_state", peelState], ["walk_sites", (P * c.site_bytes) / 4],
  ];
  // Transition matrices, partial likelihoods, peel state, candidate states,
  // walker states and step history, in bytes, and under the quartet metric
  // the quartet columns of N_g quartets.
  const walkerBytes = [4 * N * S * S, 4 * partials, 4 * peelState, 16 * N * K, 16 * N, 16 * N];
  if (quartet) walkerBytes.push(4 * c.column_words * quartet.n);
  const stats = c.pool_stats;
  return {
    ...(quartet ? { quartet_n: quartet.n } : {}),
    gene, chart: framework.chart.index,
    K, asks_for_a_halt: Boolean(requested.halt && !requested.force_full_run),
    n_sites: parsed.alignment.weights.reduce((a, b) => a + b, 0),
    n_nodes: N, n_leaves: L, canon: start.names.slice(0, L),
    pool: { n_niche: grid.n_side * grid.n_side + 1, state_dim: 4 * N,
            stats: { ...stats, words: 2 * (stats.MOVES_PAIR + c.n_move_types * c.move_counters.length) } },
    walk: { sink: grid.sink, n_side: grid.n_side, move_stride: moveWords(1),
            peel_blocks: Math.ceil(P / c.workgroup_size),
            // The workgroups of one walker's column dispatch, on a quartet chart.
            ...(quartet ? { column_groups: framework.quartet.column_groups } : {}) },
    host_rng: pcg64Seeded(requested.seed),
    inputs: { requested, rng_seed: requested.seed, walker_bytes: walkerBytes, walk_buffers: walkBuffers },
  };
}

/** The tasks made for each framework, by gene. @type {WeakMap<object, Map<string, Promise<any>>>} */
const TASKS = new WeakMap();

/**
 * The task of a gene on the framework's chart, with its task digest, as
 * SurveyRun.prepare makes it for a batch of the given run parameters
 * (by default the framework's), starting from nothing.  Made once for each
 * framework, chart, gene and set of parameters.
 * @param {any} framework  framework.json
 * @param {string} gene
 * @param {any} [requested]  the run parameters, as the batch asks for them
 * @returns {Promise<any>}
 */
export function makeTask(framework, gene, requested = framework.requested) {
  let made = TASKS.get(framework);
  if (!made) TASKS.set(framework, (made = new Map()));
  const key = `${framework.chart.index}/${gene}/${JSON.stringify(requested)}`;
  const known = made.get(key);
  if (known) return known;
  if (!(gene in framework.alignments)) throw new Error(`the framework has no gene ${gene}`);
  const c = framework.constants;
  const UTF8 = new TextEncoder();
  // The SHA-256 of each alignment file: kept from its bytes when the page
  // read the file, or else taken from the text.
  const hash = async (/** @type {string} */ label) => /** @type {[string, string]} */ (
    [label, framework.sha256?.[label] ?? await sha256Hex(UTF8.encode(framework.alignments[label]))]);
  const task = (async () => {
    const built = buildTask(framework, gene, requested);
    // A quartet task's digest holds the framework's quartet constants, the
    // cap of the sample size included (Framework.quartet_digest_parts).
    const q = framework.metric === "quartet" ? framework.quartet : null;
    const digest = await taskDigest({
      scheme: c.digest_scheme, framework: framework.framework_digest,
      anchors: await Promise.all(framework.chart.anchors.map(hash)), gene: await hash(gene),
      model: framework.model, w: framework.metric_w, params: requested, kinds: c.digested_params,
      ...(q ? { quartet: { n: q.n, salt: BigInt(q.salt), x_star: q.x_star, k: q.k, rho: q.rho } } : {}) });
    return { ...built, task_digest: digest };
  })();
  made.set(key, task);
  return task;
}

/**
 * The task of every gene of the framework on the chart it shows, in the
 * order of the labels (Python's sorted order, which a framework stores its
 * alignments in).
 * @param {any} framework
 */
export function makeTasks(framework) {
  return Promise.all(Object.keys(framework.alignments).sort(pyCompare).map((gene) => makeTask(framework, gene)));
}

/**
 * The task with its device inputs computed from its parsed data (parseTask):
 * the sizes, the peel inputs, the placement tables, the model words and the
 * start states, each as words, the niche grid, and the requested parameters
 * with the niche side settled.  This makes what DeviceBackend.prepare and
 * WgslWalk make.  A task already completed is returned as it is.
 * @param {any} framework  framework.json
 * @param {any} task  a task of framework.json
 */
export function completeTask(framework, task) {
  if (task.completed) return task;
  const parsed = parseTask(framework, task);
  const requested = { ...task.inputs.requested, cell: parsed.cell };
  const trees = parsed.startTrees;
  const walkTree = relabelTo(trees[0], trees[0].names.slice(0, trees[0].nLeaves));
  // The framework's model, from its label, as SurveyRun._model reads it.
  const { exchangeabilities, freqs } = frameworkModel(framework.model);
  const model = buildModel(exchangeabilities, freqs, framework.constants.jacobi_max_sweeps);
  const leaves = walkTree.names.slice(0, walkTree.nLeaves);
  const peel = peelPacked(leaves, parsed.alignment, model.freqs);
  const quartet = parsed.quartet;
  const tables = quartet ? quartetTables(walkTree, quartet, prepareFramework(framework).globalIndex)
    : placementTables(walkTree, parsed.anchors, prepareFramework(framework).taxa);
  const modelBuffer = modelPacked(model);
  const inputs = {
    ...task.inputs,
    requested,
    sizes: { n_leaves: walkTree.nLeaves, n_nodes: walkTree.nNodes,
             n_patterns: parsed.alignment.nPatterns, n_states: model.nStates,
             K: requested.walk_steps },
    peel_inputs: peel.words,
    place_data: tables.packed.words,
    model: modelBuffer.words,
    start_state: startState(trees),
    // The layouts of the three buffers and the anchors' counts and lengths,
    // from which the kernels' constants follow (gpu/constants.js).
    layouts: { peel: peel.layout, place: tables.packed.layout, model: modelBuffer.layout },
    anchors: tables.anchors,
    // The quartet placement of the gene: its sample size, the mean total
    // quartet length of each anchor and the vertices of the anchor
    // distances on the placement taxa.
    ...(quartet ? { quartet: { n_quartets: quartet.rows.length, anchor_s: quartet.table.s,
                               vertices: quartet.vertices } } : {}),
  };
  return { ...task, inputs, grid: deviceGrid(requested.cell, requested.origin, parsed.extent),
           completed: true };
}
