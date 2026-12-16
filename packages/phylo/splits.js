// The splits of a tree as 64-bit keys, as hifuku.tree_io and
// hifuku.metric.splits compute them.
//
// A leaf's value is SplitMix64 of its global taxon index
// (tree_io.leaf_value).  A clade's value is the sum of its leaves' values
// modulo 2^64, and the key of the split above a node is the lesser of the
// clade's value and its complement in the whole tree's value.

import { splitmix64 } from "@hifuku/exact/splitmix64.js";

/** @typedef {import("./tree.js").Tree} Tree */

const M64 = (1n << 64n) - 1n;

/**
 * The SplitMix64 finalizer of a global taxon index, as tree_io.leaf_value.
 * @param {number} index
 */
export function leafValue(index) {
  return splitmix64(BigInt(index));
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
