// A task's device inputs from its parsed data: the niche grid, the start
// trees' canonical flat states, the packed inputs of the peel, and the
// chart's placement tables.  Each mirrors the Python helper that
// DeviceBackend.prepare and WgslWalk call, so the page and Python compute the
// same words: walk_state.device_grid, canonical_flat and
// device_backend.seed_state; wgsl.walker._inputs; chain_tree._anchor_reference
// and wgsl.placement._tables.  The trees, the split keys and the model come
// from @hifuku/phylo.  None of them uses an approximated Math function.

import { roundHalfEven } from "@hifuku/exact/round.js";
import { buildModel } from "@hifuku/phylo/models.js";
import { leafValue, restrictedSplits } from "@hifuku/phylo/splits.js";
import { canonicalPermutation, relabelTo, treeOf } from "@hifuku/phylo/tree.js";
import { pack } from "./packing.js";
import { modelPacked } from "./model.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */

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
 * @param {{labels: string[], n_patterns: number, patterns: string, weights: number[]}} alignment
 *   the export's alignment, its patterns as base64 bytes, one row per label
 * @param {number[]} freqs  the model's normalized frequencies
 */
export function peelInputs(leafNames, alignment, freqs) {
  return peelPacked(leafNames, alignment, freqs).words;
}

/**
 * The peel's packed inputs of peelInputs, with their layout, whose offsets
 * the peel and the product kernels read as INPUT_* constants.
 * @param {string[]} leafNames
 * @param {{labels: string[], n_patterns: number, patterns: string, weights: number[]}} alignment
 * @param {number[]} freqs
 */
export function peelPacked(leafNames, alignment, freqs) {
  const nP = alignment.n_patterns;
  const bytes = Uint8Array.from(atob(alignment.patterns), (c) => c.charCodeAt(0));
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
 * The task with its device inputs computed from its parsed data: the sizes,
 * the peel inputs, the placement tables, the model words and the start
 * states, each as words, and the niche grid.  The export gives a task's
 * parsed data (web_export.parsed_task) and the framework's taxa and anchor
 * trees; this makes what DeviceBackend.prepare and WgslWalk make from them.
 * A task already completed is returned as it is.
 * @param {any} framework  framework.json
 * @param {any} task  a task of framework.json
 */
export function completeTask(framework, task) {
  if (task.completed) return task;
  const parsed = task.parsed;
  const requested = task.inputs.requested;
  const trees = parsed.start_trees.map(treeOf);
  const walkTree = relabelTo(trees[0], trees[0].names.slice(0, trees[0].nLeaves));
  const { exchangeabilities, freqs } = task.inputs.model_params;
  const model = buildModel(exchangeabilities, freqs, framework.constants.jacobi_max_sweeps);
  const anchors = framework.chart.anchors.map((/** @type {string} */ a) => treeOf(framework.anchor_trees[a]));
  const leaves = walkTree.names.slice(0, walkTree.nLeaves);
  const peel = peelPacked(leaves, parsed.alignment, model.freqs);
  const tables = placementTables(walkTree, anchors, framework.taxa);
  const modelBuffer = modelPacked(model);
  const inputs = {
    ...task.inputs,
    sizes: { n_leaves: walkTree.nLeaves, n_nodes: walkTree.nNodes,
             n_patterns: parsed.alignment.n_patterns, n_states: model.nStates,
             K: requested.walk_steps },
    peel_inputs: peel.words,
    place_data: tables.packed.words,
    model: modelBuffer.words,
    start_state: startState(trees),
    // The layouts of the three buffers and the anchors' counts and lengths,
    // from which the kernels' constants follow (gpu/constants.js).
    layouts: { peel: peel.layout, place: tables.packed.layout, model: modelBuffer.layout },
    anchors: tables.anchors,
  };
  return { ...task, inputs, grid: deviceGrid(requested.cell, requested.origin, parsed.extent),
           completed: true };
}
