// The normalized branch-score distance between two trees, read on the taxa
// they share, as hifuku.metric.branch_score computes it:
//
//     d^2 = (1 - w) (1 - B / sqrt(A C)) + w RF / (2 m - 6)
//
// A and C are the squared lengths of the two split-length vectors, B their
// inner product, RF the count of splits held by one tree and not the other,
// and m the count of shared taxa.  The three sums are correctly rounded
// (fsum), as Python's math.fsum, so the two give the same bits.  Split keys
// are the sums of the leaves' SplitMix64 values modulo 2^64, by the global
// index of each taxon.
//
// Ref: kuhner1994branch; robinson1981rf; shewchuk1997adaptive.

import { fsum } from "@hifuku/exact/sum.js";
import { leafValue } from "./splits.js";
import { restrictTree } from "./tree.js";

/** @typedef {import("./tree.js").Tree} Tree */

const M64 = (1n << 64n) - 1n;

/**
 * The keys and lengths of a list of edges, sorted by key with equal keys
 * added, as split_core.sort_and_group: the sort is stable, so the two halves
 * of the root's split are added in the order they came.
 * @param {bigint[]} keys @param {number[]} lengths
 */
function sortAndGroup(keys, lengths) {
  const order = keys.map((_, i) => i).sort((a, b) => (keys[a] < keys[b] ? -1 : keys[a] > keys[b] ? 1 : 0));
  /** @type {bigint[]} */
  const outKeys = [];
  /** @type {number[]} */
  const outLengths = [];
  for (const j of order) {
    if (outKeys.length && outKeys[outKeys.length - 1] === keys[j]) {
      outLengths[outLengths.length - 1] += lengths[j];
    } else {
      outKeys.push(keys[j]);
      outLengths.push(lengths[j]);
    }
  }
  return { keys: outKeys, lengths: outLengths };
}

/** A length, or zero when it is not finite. @param {number} x */
const finite = (x) => (Number.isFinite(x) ? x : 0.0);

/**
 * The post-order of a tree's internal nodes from its root, children first,
 * as the sweeps of split_core visit them.
 * @param {Tree} tree
 */
function postOrder(tree) {
  const { nLeaves, nNodes, left, right } = tree;
  /** @type {number[]} */
  const out = [];
  /** @type {[number, boolean][]} */
  const stack = [[nNodes - 1, false]];
  while (stack.length) {
    const [v, seen] = /** @type {[number, boolean]} */ (stack.pop());
    if (v < nLeaves) continue;
    if (seen) {
      out.push(v);
      continue;
    }
    stack.push([v, true]);
    if (left[v] >= 0) stack.push([left[v], false]);
    if (right[v] >= 0) stack.push([right[v], false]);
  }
  return out;
}

/**
 * The unrooted splits of a tree, sorted by key, with float64 lengths, as
 * HifukuTree.split_arrays: a non-finite length counts as zero.
 * @param {Tree} tree @param {Map<string, number>} globalIndex
 */
export function splitArrays(tree, globalIndex) {
  const { nLeaves, nNodes, left, right } = tree;
  /** @type {bigint[]} */
  const clade = new Array(nNodes).fill(0n);
  for (let v = 0; v < nLeaves; v++) clade[v] = leafValue(/** @type {number} */ (globalIndex.get(tree.names[v])));
  for (const v of postOrder(tree)) {
    let total = 0n;
    if (left[v] >= 0) total = (total + clade[left[v]]) & M64;
    if (right[v] >= 0) total = (total + clade[right[v]]) & M64;
    clade[v] = total;
  }
  const full = clade[nNodes - 1];
  /** @type {bigint[]} */
  const keys = [];
  /** @type {number[]} */
  const lengths = [];
  for (let v = 0; v < nNodes - 1; v++) {
    const other = (full - clade[v]) & M64;
    keys.push(clade[v] < other ? clade[v] : other);
    lengths.push(finite(tree.edge[v]));
  }
  return sortAndGroup(keys, lengths);
}

/**
 * The splits a tree induces on the taxa in shared, sorted by key, as
 * branch_score._masked_split_arrays and split_core.masked_split_keys_and_lengths:
 * a leaf outside shared has the value zero, and the lengths along a run of
 * nodes whose value does not change are added, the node's own length first.
 * @param {Tree} tree @param {Set<string>} shared @param {Map<string, number>} globalIndex
 */
export function maskedSplitArrays(tree, shared, globalIndex) {
  const { nLeaves, nNodes, left, right, parent } = tree;
  /** @type {bigint[]} */
  const x = new Array(nNodes).fill(0n);
  const acc = new Float64Array(nNodes);
  for (let i = 0; i < nLeaves; i++) {
    if (shared.has(tree.names[i])) x[i] = leafValue(/** @type {number} */ (globalIndex.get(tree.names[i])));
    acc[i] = finite(tree.edge[i]);
  }
  for (const v of postOrder(tree)) {
    const lc = left[v];
    const rc = right[v];
    const xl = lc >= 0 ? x[lc] : 0n;
    const xr = rc >= 0 ? x[rc] : 0n;
    const total = (xl + xr) & M64;
    x[v] = total;
    let run = 0.0;
    if (lc >= 0 && xl !== 0n && xl === total) run = acc[lc];
    else if (rc >= 0 && xr !== 0n && xr === total) run = acc[rc];
    acc[v] = finite(tree.edge[v]) + run;
  }
  const full = x[nNodes - 1];
  /** @type {bigint[]} */
  const keys = [];
  /** @type {number[]} */
  const lengths = [];
  for (let v = 0; v < nNodes - 1; v++) {
    const xv = x[v];
    if (xv === 0n || xv === full) continue;
    const p = parent[v];
    if (p >= 0 && x[p] === xv) continue;
    const other = (full - xv) & M64;
    keys.push(xv < other ? xv : other);
    lengths.push(acc[v]);
  }
  return sortAndGroup(keys, lengths);
}

/**
 * How many taxa two trees hold in common, as BranchScoreMetric.shared_taxa.
 * @param {Tree} t1 @param {Tree} t2
 */
export function sharedTaxa(t1, t2) {
  const set2 = new Set(t2.names.slice(0, t2.nLeaves));
  return new Set(t1.names.slice(0, t1.nLeaves).filter((n) => set2.has(n))).size;
}

/**
 * @typedef {{w: number, snap: [number, number], minShared: number,
 *            globalIndex: Map<string, number>}} MetricOptions
 *   w, the weight of topology; snap, precision.anchor_snap(); minShared,
 *   constants.METRIC_MIN_SHARED_TAXA; globalIndex, each taxon's position in
 *   the framework's taxon table.
 */

/**
 * The distance and the quality B_frac of two trees, as
 * branch_score._branch_score_dist_quality: NaN and 0 when they share too few
 * taxa or a tree has no length.
 * @param {Tree} t1  the tree measured
 * @param {Tree} t2  the reference, an anchor
 * @param {MetricOptions} options
 * @returns {[number, number]}
 */
export function branchScore(t1, t2, { w, snap, minShared, globalIndex }) {
  const names1 = t1.names.slice(0, t1.nLeaves);
  const set2 = new Set(t2.names.slice(0, t2.nLeaves));
  const set1 = new Set(names1);
  const sameSets = set1.size === set2.size && names1.every((n) => set2.has(n));
  /** @type {{keys: bigint[], lengths: number[]}} */
  let s1;
  /** @type {{keys: bigint[], lengths: number[]}} */
  let s2;
  let nShared;
  if (sameSets) {
    nShared = set1.size;
    s1 = splitArrays(t1, globalIndex);
    s2 = splitArrays(t2, globalIndex);
  } else {
    const shared = new Set(names1.filter((n) => set2.has(n)));
    nShared = shared.size;
    if (nShared < minShared) return [NaN, 0];
    s1 = maskedSplitArrays(t1, shared, globalIndex);
    s2 = splitArrays(restrictTree(t2, shared), globalIndex);
  }
  const A = fsum(s1.lengths.map((l) => l * l));
  const C = fsum(s2.lengths.map((l) => l * l));
  const at = new Map(s2.keys.map((k, i) => [k, i]));
  /** @type {number[]} */
  const products = [];
  s1.keys.forEach((k, i) => {
    const j = at.get(k);
    if (j !== undefined) products.push(s1.lengths[i] * s2.lengths[j]);
  });
  const B = fsum(products);
  const rf = s1.keys.length + s2.keys.length - 2 * products.length;
  if (A <= 0 || C <= 0) return [NaN, 0];
  let cosine = B / Math.sqrt(A * C);
  // precision.snapped_cosine
  const [c0, c1] = snap;
  if (cosine > 1) cosine = 1;
  else if (rf === 0 && 1 - cosine <= c0 + c1 * (2 * nShared - 3)) cosine = 1;
  const lengthTerm = 1 - cosine;
  const rfMax = 2 * nShared - 6;
  const topologyTerm = rfMax > 0 ? rf / rfMax : 0;
  let dSq = (1 - w) * lengthTerm + w * topologyTerm;
  if (dSq < 0) dSq = 0;
  const bFrac = A + C > 0 ? (2 * B) / (A + C) : 1;
  return [Math.sqrt(dSq), bFrac];
}
