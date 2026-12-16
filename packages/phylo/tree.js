// Rooted binary trees as arrays, the form of hifuku.tree_io.HifukuTree.
//
// Leaves are nodes 0 to nLeaves - 1, named by names; internal nodes follow,
// and the root has parent -1.  parent, left and right hold node indices, -1
// for none, and edge holds the length of the edge above each node, NaN for
// the root.  The interchange form of a tree is its record, as
// scripts/web_export.py tree_record writes it: n_leaves, n_nodes, names,
// parent, left_child, right_child and edge_len, with null for the root's
// length.

import { pyStrip } from "./text.js";

/**
 * @typedef {{nLeaves: number, nNodes: number, names: string[], parent: number[],
 *            left: number[], right: number[], edge: number[]}} Tree
 */

/**
 * A tree from its record: the root's edge, null there, is NaN.
 * @param {any} r
 * @returns {Tree}
 */
export function treeOf(r) {
  return { nLeaves: r.n_leaves, nNodes: r.n_nodes, names: r.names.slice(), parent: r.parent.slice(),
           left: r.left_child.slice(), right: r.right_child.slice(),
           edge: r.edge_len.map((/** @type {number|null} */ x) => (x === null ? NaN : x)) };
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
export function canonicalPermutation(left, right, root, nLeaves, nNodes) {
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
 * The tree restricted to the leaves named in keep, as
 * tree_io._restrict_to_arrays: a node left with one child goes, and its edge
 * length is added to the child's, top down; a root left with one side goes
 * with the edge to it.  The nodes are numbered as a reading numbers them:
 * leaves in left-first order, then the internal nodes in that order, then
 * the root.  Each leaf name loses the whitespace at its ends, as str.strip
 * removes it.
 * @param {Tree} tree @param {Set<string>} keep
 * @returns {Tree}
 */
export function restrictTree(tree, keep) {
  const { nLeaves, nNodes, left, right } = tree;
  const root = nNodes - 1;
  const kept = new Array(nNodes).fill(0);
  /** @type {[number, boolean][]} */
  const stack = [[root, false]];
  while (stack.length) {
    const [v, ready] = /** @type {[number, boolean]} */ (stack.pop());
    if (v < nLeaves) {
      kept[v] = keep.has(tree.names[v]) ? 1 : 0;
      continue;
    }
    if (ready) kept[v] = kept[left[v]] + kept[right[v]];
    else stack.push([v, true], [left[v], false], [right[v], false]);
  }
  if (kept[root] === 0) throw new Error("the restriction produced an empty tree");
  if (kept[root] < 2) throw new Error(`the restriction kept ${kept[root]} taxon; a tree needs 2 or more`);
  const edgeOf = (/** @type {number} */ v) => (Number.isFinite(tree.edge[v]) ? tree.edge[v] : 0);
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
  /** @type {Map<number, [number, number, number, number]>} */
  const children = new Map();
  const todo = [newRoot];
  while (todo.length) {
    const v = /** @type {number} */ (todo.pop());
    if (v < nLeaves) continue;
    const [cl, el] = resolve(left[v]);
    const [cr, er] = resolve(right[v]);
    children.set(v, [cl, el, cr, er]);
    todo.push(cl, cr);
  }
  /** @type {number[]} */
  const leaves = [];
  /** @type {number[]} */
  const internals = [];
  const walk = [newRoot];
  while (walk.length) {
    const v = /** @type {number} */ (walk.pop());
    const c = children.get(v);
    if (!c) {
      leaves.push(v);
      continue;
    }
    if (v !== newRoot) internals.push(v);
    walk.push(c[2], c[0]);
  }
  const ordered = [...leaves, ...internals, newRoot];
  const n = ordered.length;
  const idx = new Map(ordered.map((v, i) => [v, i]));
  /** @type {Tree} */
  const out = { nLeaves: leaves.length, nNodes: n, names: leaves.map((v) => pyStrip(tree.names[v])),
                parent: new Array(n).fill(-1), left: new Array(n).fill(-1), right: new Array(n).fill(-1),
                edge: new Array(n).fill(NaN) };
  for (const v of ordered) {
    const c = children.get(v);
    if (!c) continue;
    const i = /** @type {number} */ (idx.get(v));
    const [cl, el, cr, er] = c;
    const li = /** @type {number} */ (idx.get(cl));
    const ri = /** @type {number} */ (idx.get(cr));
    out.left[i] = li;
    out.right[i] = ri;
    out.parent[li] = i;
    out.parent[ri] = i;
    out.edge[li] = el;
    out.edge[ri] = er;
  }
  out.edge[n - 1] = NaN;
  return out;
}
