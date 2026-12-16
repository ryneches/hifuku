// A task's device inputs from its parsed data: the niche grid, the start
// trees' canonical flat states, the packed inputs of the peel, and the
// chart's placement tables.  Each mirrors the Python helper that
// DeviceBackend.prepare and WgslWalk call, so the page and Python compute the
// same words: walk_state.device_grid, relabel_to, canonical_flat and
// device_backend.seed_state; wgsl.walker._inputs; chain_tree._anchor_reference
// with tree_io.HifukuTree.restrict and split_arrays, and
// wgsl.placement._tables.  None of them uses an approximated Math function.

import { pack } from "./packing.js";
import { buildModel, modelPacked } from "./model.js";

const M64 = (1n << 64n) - 1n;

/**
 * @typedef {{nLeaves: number, nNodes: number, names: string[], parent: number[],
 *            left: number[], right: number[], edge: number[]}} Tree
 */

/**
 * A tree from its record in the export (web_export.tree_record): the root's
 * edge, null there, is NaN.
 * @param {any} r
 * @returns {Tree}
 */
export function treeOf(r) {
  return { nLeaves: r.n_leaves, nNodes: r.n_nodes, names: r.names.slice(), parent: r.parent.slice(),
           left: r.left_child.slice(), right: r.right_child.slice(),
           edge: r.edge_len.map((/** @type {number|null} */ x) => (x === null ? NaN : x)) };
}

/**
 * Python's round(): to the nearest integer, ties to even.
 * @param {number} x
 */
export function roundHalfEven(x) {
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x);
}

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
 * The SplitMix64 finalizer of a global taxon index, as tree_io.leaf_value.
 * @param {number} index
 */
export function leafValue(index) {
  let z = (BigInt(index) + 0x9e3779b97f4a7c15n) & M64;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & M64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & M64;
  return (z ^ (z >> 31n)) & M64;
}

/**
 * The tree with leaf i bound to canonNames[i], as walk_state.relabel_to;
 * internal nodes keep their indices.
 * @param {Tree} tree @param {string[]} canonNames
 * @returns {Tree}
 */
export function relabelTo(tree, canonNames) {
  const { nNodes, nLeaves } = tree;
  const position = new Map(canonNames.map((name, i) => [name, i]));
  const newOf = Array.from({ length: nNodes }, (_, v) => v);
  for (let j = 0; j < nLeaves; j++) {
    const p = position.get(tree.names[j]);
    if (p === undefined) throw new Error(`leaf ${tree.names[j]} is not in the shared leaf order`);
    newOf[j] = p;
  }
  /** @type {Tree} */
  const out = { nLeaves, nNodes, names: new Array(nLeaves).fill(""), parent: new Array(nNodes).fill(-1),
                left: new Array(nNodes).fill(-1), right: new Array(nNodes).fill(-1),
                edge: new Array(nNodes).fill(NaN) };
  for (let old = 0; old < nNodes; old++) {
    const ni = newOf[old];
    const p = tree.parent[old];
    out.parent[ni] = p >= 0 ? newOf[p] : -1;
    out.left[ni] = tree.left[old] >= 0 ? newOf[tree.left[old]] : -1;
    out.right[ni] = tree.right[old] >= 0 ? newOf[tree.right[old]] : -1;
    out.edge[ni] = tree.edge[old];
    if (old < nLeaves) out.names[ni] = tree.names[old];
  }
  return out;
}

/**
 * The new index of every node with the leaves fixed: internal nodes in
 * post-order from nLeaves, left child first, the root last, as
 * tree_io._canonical_permutation.
 * @param {ArrayLike<number>} left @param {ArrayLike<number>} right
 * @param {number} root @param {number} nLeaves @param {number} nNodes
 */
function canonicalPermutation(left, right, root, nLeaves, nNodes) {
  const newOf = Array.from({ length: nNodes }, (_, v) => v);
  /** @type {[number, boolean][]} */
  const stack = [[root, false]];
  let next = nLeaves;
  while (stack.length) {
    const [node, done] = /** @type {[number, boolean]} */ (stack.pop());
    if (done) {
      if (node !== root) newOf[node] = next++;
      continue;
    }
    stack.push([node, true]);
    for (const child of [right[node], left[node]]) {
      if (child >= nLeaves) stack.push([child, false]);
    }
  }
  newOf[root] = nNodes - 1;
  return newOf;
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
 * The unrooted splits of an anchor restricted to the taxa of keep, sorted by
 * key with equal keys added: the keys and the float32 lengths of
 * build_split_ref(anchor.restrict(keep)), or of the anchor itself when keep
 * holds all its taxa.
 *
 * A leaf outside keep has the value zero, so the value below a node is that
 * of the matching node of the restricted tree.  The restricted tree's edges
 * are the two children of each node with kept leaves on both sides, each
 * found by descending past nodes with kept leaves on one side only and adding
 * the edge lengths on the way, top down, as HifukuTree.restrict does.  The
 * restricted tree's node order matters only for the two edges at its root,
 * which share a key and are added: two terms, so the order cannot change the
 * sum.
 * @param {Tree} anchor @param {Set<string>} keep @param {Map<string, number>} globalIndex
 */
export function restrictedSplits(anchor, keep, globalIndex) {
  const { nLeaves, nNodes, left, right } = anchor;
  const root = nNodes - 1;
  /** @type {bigint[]} */
  const clade = new Array(nNodes).fill(0n);
  const kept = new Array(nNodes).fill(0);
  /** @type {[number, boolean][]} */
  const stack = [[root, false]];
  while (stack.length) {
    const [v, ready] = /** @type {[number, boolean]} */ (stack.pop());
    if (v < nLeaves) {
      if (keep.has(anchor.names[v])) {
        kept[v] = 1;
        clade[v] = leafValue(/** @type {number} */ (globalIndex.get(anchor.names[v])));
      }
      continue;
    }
    if (ready) {
      kept[v] = kept[left[v]] + kept[right[v]];
      clade[v] = (clade[left[v]] + clade[right[v]]) & M64;
    } else {
      stack.push([v, true], [left[v], false], [right[v], false]);
    }
  }
  if (kept[root] < 2) throw new Error(`the restriction keeps ${kept[root]} taxa; a tree needs 2 or more`);
  const edgeOf = (/** @type {number} */ v) => (Number.isFinite(anchor.edge[v]) ? anchor.edge[v] : 0);
  /** @param {number} v @returns {[number, number]} */
  const resolve = (v) => {
    let total = edgeOf(v);
    while (v >= nLeaves) {
      const lOk = kept[left[v]] > 0;
      const rOk = kept[right[v]] > 0;
      if (lOk && rOk) break;
      v = lOk ? left[v] : right[v];
      total += edgeOf(v);
    }
    return [v, total];
  };
  const sides = [left[root], right[root]].filter((s) => kept[s] > 0);
  const newRoot = sides.length === 1 ? resolve(sides[0])[0] : root;
  const full = clade[newRoot];
  /** @type {[bigint, number][]} */
  const edges = [];
  const todo = [newRoot];
  while (todo.length) {
    const v = /** @type {number} */ (todo.pop());
    if (v < nLeaves) continue;
    for (const child of [left[v], right[v]]) {
      const [c, length] = resolve(child);
      const other = (full - clade[c]) & M64;
      edges.push([clade[c] < other ? clade[c] : other, length]);
      todo.push(c);
    }
  }
  edges.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
  /** @type {bigint[]} */
  const keys = [];
  /** @type {number[]} */
  const lengths = [];
  for (const [k, length] of edges) {
    if (keys.length && keys[keys.length - 1] === k) lengths[lengths.length - 1] += length;
    else {
      keys.push(k);
      lengths.push(length);
    }
  }
  return { keys: BigUint64Array.from(keys), lengths: Float32Array.from(lengths) };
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
