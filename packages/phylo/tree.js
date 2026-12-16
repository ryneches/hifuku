// Rooted binary trees as arrays, the form of hifuku.tree_io.HifukuTree.
//
// Leaves are nodes 0 to nLeaves - 1, named by names; internal nodes follow,
// and the root has parent -1.  parent, left and right hold node indices, -1
// for none, and edge holds the length of the edge above each node, NaN for
// the root.  The interchange form of a tree is its record, as
// scripts/web_export.py tree_record writes it: n_leaves, n_nodes, names,
// parent, left_child, right_child and edge_len, with null for the root's
// length.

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
