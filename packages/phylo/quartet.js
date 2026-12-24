// The quartet Jensen-Shannon distance between two trees on a fixed sample of
// quartets, as hifuku.metric.quartet computes it:
//
//     d^2 = (1 - rho) d_shape^2 + rho H^2,
//     d_shape^2 = (1/N) sum_q JSD(pi_1(q), pi_2(q)).
//
// For each quartet q = {a, b, c, d} of the sample, the column of a tree gives
// the topology of q, its central length c_q and its pendant length p_q.  The
// scaled length is x_q = k (c_q / s), with s the mean of c_q + p_q over the
// sample and k the scale constant of the framework.  The distribution of q
// gives f(x) = 1 - (2/3) e^-x to the topology of the tree and e^-x / 3 to
// each other topology.  JSD is the Jensen-Shannon divergence in bits, and H^2
// is the squared Hellinger distance between the mean total lengths s of the
// two trees.
//
// The sample of a taxon set is that of quartet_reference.sample: a
// SplitMix64 stream from a seed of the sorted global indices and a salt,
// with a bounded draw by rejection, four distinct taxa in each row, and each
// row kept at its first appearance.  The 64-bit words are BigInt values, so
// the rows are Python's rows.
//
// The columns climb from the four leaves of each quartet to the root, as
// quartet._columns_kernel climbs, and add the lengths in the same order, so
// the lengths are Python's bits.  The sums over the sample are serial and in
// sample order, as in Python.  The divergence uses Math.exp, Math.log and
// Math.log1p, which ECMA-262 lets approximate, so a distance agrees with
// Python's within the float64 bound of precision.quartet_distance_error.
//
// Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
// Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
// Ref: endres2003metric (Definition 1, the function L; the metric property).
// Ref: steele2014fast (Figure 16, SplitMix64).

import { splitmix64 } from "@hifuku/exact/splitmix64.js";

/** @typedef {import("./tree.js").Tree} Tree */

const M64 = (1n << 64n) - 1n;
const TWO_64 = 1n << 64n;
/** The SplitMix64 increment, 2^64 divided by the golden ratio, made odd. */
const GOLDEN_GAMMA = 0x9e3779b97f4a7c15n;
const TWO_LN2 = 2.0 * Math.log(2.0);

/**
 * The topology code of each 4-bit value with two bits set, -1 for the other
 * values.  Bit j stands for taxon j of the quartet in ascending order of
 * global index.  A pair and its complement name the same split.
 */
const TOPOLOGY_OF_PAIR = Int8Array.from({ length: 16 }, (_, v) =>
  (v === 0b0011 || v === 0b1100 ? 0 : v === 0b0101 || v === 0b1010 ? 1
    : v === 0b1001 || v === 0b0110 ? 2 : -1));
/** The number of bits set in each 4-bit value. */
const POPCOUNT4 = Int8Array.from({ length: 16 }, (_, v) =>
  (v & 1) + ((v >> 1) & 1) + ((v >> 2) & 1) + ((v >> 3) & 1));

// -- the sample ---------------------------------------------------------------

/**
 * The distinct global indices of a taxon set, in ascending order.
 * @param {Iterable<number>} taxa
 */
function sortedTaxa(taxa) {
  return [...new Set(taxa)].sort((a, b) => a - b);
}

/**
 * The seed of the quartet sample of a taxon set, as
 * quartet_reference.sample_seed: acc = mix64(salt); acc = acc + mix64(g)
 * modulo 2^64 for each distinct global index g in ascending order; the seed
 * is mix64(acc).
 * @param {Iterable<number>} taxa  global taxon indices
 * @param {bigint} salt
 * @returns {bigint}
 */
export function sampleSeed(taxa, salt) {
  let acc = splitmix64(salt);
  for (const g of sortedTaxa(taxa)) acc = (acc + splitmix64(BigInt(g))) & M64;
  return splitmix64(acc);
}

/**
 * C(m, 4), the number of quartets of m taxa.
 * @param {number} m
 */
export function quartetCount(m) {
  const b = BigInt(m);
  return (b * (b - 1n) * (b - 2n) * (b - 3n)) / 24n;
}

/**
 * A uniform integer in [0, m) from a source of 64-bit words, as
 * quartet_reference.bounded: the function draws a word u, rejects u while
 * u >= m floor(2^64 / m), and then returns u mod m.  When m is a power of
 * two, the limit is 2^64 and no word is rejected.
 * @param {() => bigint} nextWord  gives the next 64-bit word
 * @param {number} m  the bound, m >= 1
 * @returns {number}
 */
export function bounded(nextWord, m) {
  const bm = BigInt(m);
  const limit = bm * (TWO_64 / bm);
  let u = nextWord();
  while (u >= limit) u = nextWord();
  return Number(u % bm);
}

/**
 * The fixed quartet sample of a taxon set, as quartet_reference.sample:
 *
 * 1. The taxa are the distinct global indices in ascending order; m is
 *    their count.
 * 2. If m < 4, the sample is empty.
 * 3. If C(m, 4) <= n, the sample is every quartet, in lexicographic order.
 * 4. Otherwise a SplitMix64 generator starts from sampleSeed.  Each row
 *    draws indices in [0, m) until it holds four distinct indices.  A draw
 *    rejects a word u while u >= m floor(2^64 / m), and then takes u mod m.
 *    The row is the four global indices in ascending order.  A row equal to
 *    an earlier row is discarded.  The sample stops at n rows.
 *
 * @param {Iterable<number>} taxa  global taxon indices
 * @param {number} n  the sample size
 * @param {bigint} salt
 * @returns {number[][]}  rows of four ascending global indices
 */
export function sampleRows(taxa, n, salt) {
  const sorted = sortedTaxa(taxa);
  const m = sorted.length;
  if (m < 4) return [];
  /** @type {number[][]} */
  const rows = [];
  if (quartetCount(m) <= BigInt(n)) {
    for (let a = 0; a < m; a++) {
      for (let b = a + 1; b < m; b++) {
        for (let c = b + 1; c < m; c++) {
          for (let d = c + 1; d < m; d++) rows.push([sorted[a], sorted[b], sorted[c], sorted[d]]);
        }
      }
    }
    return rows;
  }
  let state = sampleSeed(sorted, salt);
  const nextWord = () => {
    const u = splitmix64(state);
    state = (state + GOLDEN_GAMMA) & M64;
    return u;
  };
  const draw = () => bounded(nextWord, m);
  const seen = new Set();
  while (rows.length < n) {
    /** @type {number[]} */
    const held = [];
    while (held.length < 4) {
      const i = draw();
      if (!held.includes(i)) held.push(i);
    }
    const row = held.map((i) => sorted[i]).sort((a, b) => a - b);
    const key = row.join(",");
    if (seen.has(key)) continue;
    seen.add(key);
    rows.push(row);
  }
  return rows;
}

/**
 * The one quartet sample on which a set of trees is compared, as
 * hifuku.ordination.cloud_sample with no fixed sample: the sample of the
 * taxa that every tree holds, with sample size n and the salt.  The trees
 * can hold different taxa; the sample then leaves out each taxon that only
 * some of them hold, and leftOut gives their count, as the warning of
 * cloud_sample gives it.  No trees give an empty sample.
 * @param {Tree[]} trees
 * @param {number} n  the sample size
 * @param {bigint} salt
 * @param {Map<string, number>} globalIndex
 * @param {number} minTaxa  the floor of shared taxa, QUARTET_MIN_TAXA
 *   (the min_taxa of the quartet fields of framework.json)
 * @returns {{rows: number[][], shared: number[], leftOut: number}}  rows,
 *   the quartets as four ascending global indices; shared, the global
 *   indices of the taxa that every tree holds, in ascending order; leftOut,
 *   the number of taxa that some trees hold and others do not
 * @throws {Error} if the trees hold fewer than minTaxa taxa in common
 */
export function cloudSample(trees, n, salt, globalIndex, minTaxa) {
  if (trees.length === 0) return { rows: [], shared: [], leftOut: 0 };
  let common = new Set(trees[0].names.slice(0, trees[0].nLeaves));
  const all = new Set(common);
  for (const tree of trees.slice(1)) {
    const names = new Set(tree.names.slice(0, tree.nLeaves));
    for (const name of names) all.add(name);
    common = new Set([...common].filter((name) => names.has(name)));
  }
  if (common.size < minTaxa) {
    throw new Error(`the trees hold ${common.size} taxa in common, below the ${minTaxa} ` +
                    "that the quartet distance needs");
  }
  const shared = sortedTaxa([...common].map((name) => globalIndexOf(globalIndex, name)));
  return { rows: sampleRows(shared, n, salt), shared, leftOut: all.size - common.size };
}

/**
 * The taxa that a gene shares with each anchor tree of a chart, as global
 * indices in ascending order, as quartet.placement_taxa.
 * @param {Iterable<string>} geneNames
 * @param {Tree[]} anchors
 * @param {Map<string, number>} globalIndex
 */
export function placementTaxa(geneNames, anchors, globalIndex) {
  let held = new Set(geneNames);
  for (const anchor of anchors) {
    const names = new Set(anchor.names.slice(0, anchor.nLeaves));
    held = new Set([...held].filter((name) => names.has(name)));
  }
  return sortedTaxa([...held].map((name) => globalIndexOf(globalIndex, name)));
}

/** @param {Map<string, number>} globalIndex @param {string} name */
function globalIndexOf(globalIndex, name) {
  const g = globalIndex.get(name);
  if (g === undefined) throw new Error(`taxon ${name} is not in the framework's taxa`);
  return g;
}

// -- the columns ----------------------------------------------------------------

/**
 * The root of a tree: the node with no parent.
 * @param {Tree} tree
 */
function rootOf(tree) {
  for (let v = tree.nNodes - 1; v >= 0; v--) if (tree.parent[v] < 0) return v;
  throw new Error("the tree has no root");
}

/**
 * The quartet tree of each quartet of a sample, read from a tree, as
 * quartet.quartet_columns: the topology (0 for ab|cd, 1 for ac|bd, 2 for
 * ad|bc, -1 when the central length is zero), the central length and the
 * pendant length.
 *
 * Each of the four leaves climbs the parent pointers to the root and sets
 * its bit in each node it passes, so each node holds the bitwise OR of the
 * bits of the quartet's leaves below it.  The edge above a node is central
 * when the node's value has two bits, and pendant when it has one or three.
 * The edges are read in the order the climbs first reach them.
 * @param {Tree} tree
 * @param {number[][]} rows  quartets of four ascending global indices
 * @param {Map<string, number>} globalIndex
 * @returns {{topology: Int8Array, central: Float64Array, pendant: Float64Array}}
 */
export function quartetColumns(tree, rows, globalIndex) {
  const n = rows.length;
  const topology = new Int8Array(n);
  const central = new Float64Array(n);
  const pendant = new Float64Array(n);
  /** @type {Map<number, number>} */
  const leafOf = new Map();
  for (let i = 0; i < tree.nLeaves; i++) leafOf.set(globalIndexOf(globalIndex, tree.names[i]), i);
  const root = rootOf(tree);
  const { parent, edge } = tree;
  const mask = new Uint8Array(tree.nNodes);
  const reached = new Int32Array(tree.nNodes);
  for (let q = 0; q < n; q++) {
    const row = rows[q];
    for (let j = 0; j < 3; j++) {
      if (!(row[j] < row[j + 1])) throw new Error(`a quartet must hold four ascending global indices, not ${row}`);
    }
    let nReached = 0;
    for (let j = 0; j < 4; j++) {
      const bit = 1 << j;
      let v = leafOf.get(row[j]);
      if (v === undefined) throw new Error(`the tree does not hold global taxon ${row[j]}`);
      while (v !== root) {
        if (mask[v] === 0) reached[nReached++] = v;
        mask[v] |= bit;
        v = parent[v];
      }
    }
    let top = -1;
    let c = 0.0;
    let p = 0.0;
    for (let i = 0; i < nReached; i++) {
      const v = reached[i];
      const value = mask[v];
      const bits = POPCOUNT4[value];
      if (bits === 2) {
        c += edge[v];
        top = TOPOLOGY_OF_PAIR[value];
      } else if (bits === 1 || bits === 3) {
        p += edge[v];
      }
      mask[v] = 0;
    }
    topology[q] = c === 0.0 ? -1 : top;
    central[q] = c;
    pendant[q] = p;
  }
  return { topology, central, pendant };
}

// -- the scale, the divergence and the distance ----------------------------------------

/**
 * s = (1/N) sum_q (c_q + p_q), with the sum in sample order.
 * @param {Float64Array} central @param {Float64Array} pendant
 */
export function meanTotalLength(central, pendant) {
  let total = 0.0;
  for (let q = 0; q < central.length; q++) total += central[q] + pendant[q];
  return total / central.length;
}

/**
 * The scale constant k_F = x* r_F of a framework, as
 * hifuku.metric.quartet.scale_constant.  For each anchor tree A, the columns
 * on the sample of the taxa of A give s_A, the mean total quartet length, and
 * cbar_A, the mean central length, both with the sums in sample order.  r_F is
 * exp(sum(ln(s_A / cbar_A)) / |A|), with |A| the number of anchors.  The value
 * can differ from Python's in the last bits, because the sum of the logarithms
 * is a plain sum and not an exactly rounded one.
 * @param {Tree[]} trees  the anchor tree of each gene
 * @param {{n: number, salt: bigint, xStar: number, globalIndex: Map<string, number>,
 *   labels?: string[]}} options  the sample size and salt, x*, and the labels
 *   of the anchors, for the error messages
 * @returns {number}
 * @throws {Error} if there is no anchor tree, if an anchor has fewer than
 *   four taxa, or if an anchor has s_A = 0 or cbar_A = 0
 */
export function scaleConstant(trees, { n, salt, xStar, globalIndex, labels }) {
  if (trees.length === 0) throw new Error("the scale constant needs at least one anchor tree");
  if (labels !== undefined && labels.length !== trees.length) {
    throw new Error(`${trees.length} anchor trees and ${labels.length} labels; they must match`);
  }
  let logs = 0.0;
  trees.forEach((tree, index) => {
    const name = labels !== undefined ? `'${labels[index]}'` : `${index}`;
    const taxa = sortedTaxa(tree.names.slice(0, tree.nLeaves).map((t) => globalIndexOf(globalIndex, t)));
    const rows = sampleRows(taxa, n, salt);
    if (rows.length === 0) throw new Error(`anchor ${name} has ${taxa.length} taxa, and a quartet needs four`);
    const { central, pendant } = quartetColumns(tree, rows, globalIndex);
    const s = meanTotalLength(central, pendant);
    let total = 0.0;
    for (let q = 0; q < central.length; q++) total += central[q];
    const cBar = total / central.length;
    if (s === 0.0) throw new Error(`anchor ${name} has every sampled edge of length zero`);
    if (cBar === 0.0) {
      throw new Error(`anchor ${name} has no resolved quartet in its sample: every sampled central length is zero`);
    }
    logs += Math.log(s / cBar);
  });
  return xStar * Math.exp(logs / trees.length);
}

/**
 * The quartet columns of each tree on a sample, as the pair kernel reads
 * them, as hifuku.wgsl.pairs.pair_columns.  Row t of top and of central
 * holds the N values of tree t: the topology of each quartet (-1 where the
 * central length is zero), and the float64 central length rounded once to
 * float32.  s[t] is the mean total quartet length of tree t, in float64.
 * @param {Tree[]} trees  each holds every taxon of the sample
 * @param {number[][]} rows  quartets of four ascending global indices
 * @param {Map<string, number>} globalIndex
 * @returns {{top: Int32Array, central: Float32Array, s: Float64Array}}
 */
export function pairColumns(trees, rows, globalIndex) {
  const n = trees.length;
  const N = rows.length;
  const top = new Int32Array(n * N);
  const central = new Float32Array(n * N);
  const s = new Float64Array(n);
  trees.forEach((tree, t) => {
    const c = quartetColumns(tree, rows, globalIndex);
    top.set(c.topology, t * N);
    central.set(c.central, t * N);
    s[t] = meanTotalLength(c.central, c.pendant);
  });
  return { top, central, s };
}

/**
 * The scaled length x_q = k (c_q / s) of each quartet, or zeros when s = 0,
 * as quartet.scaled_lengths.
 * @param {Float64Array} central @param {Float64Array} pendant @param {number} k
 */
export function scaledLengths(central, pendant, k) {
  const s = meanTotalLength(central, pendant);
  const out = new Float64Array(central.length);
  if (s === 0.0) return out;
  for (let q = 0; q < central.length; q++) out[q] = k * (central[q] / s);
  return out;
}

/**
 * The terms of one tree on a sample: the topology and the scaled length of
 * each quartet, and the mean total quartet length s.
 * @param {Tree} tree @param {number[][]} rows @param {number} k @param {Map<string, number>} globalIndex
 * @returns {{topology: Int8Array, x: Float64Array, s: number}}
 */
export function treeTerms(tree, rows, k, globalIndex) {
  const { topology, central, pendant } = quartetColumns(tree, rows, globalIndex);
  return { topology, x: scaledLengths(central, pendant, k), s: meanTotalLength(central, pendant) };
}

/**
 * a ln(2a / s) from e = (2a - s) / s: a log1p(e), or a ln(2a / s) where e
 * rounds to -1, and zero for a = 0.
 * @param {number} a @param {number} e @param {number} s
 */
function divergenceTerm(a, e, s) {
  if (a === 0.0) return 0.0;
  if (e === -1.0) return a * Math.log((2.0 * a) / s);
  return a * Math.log1p(e);
}

/** L(p, q) = p log1p(e) + q log1p(-e), e = (p - q) / (p + q). @param {number} p @param {number} q */
function pairTerm(p, q) {
  const s = p + q;
  if (s === 0.0) return 0.0;
  const e = (p - q) / s;
  return divergenceTerm(p, e, s) + divergenceTerm(q, -e, s);
}

/**
 * The probability of type t of a quartet of the given topology whose other
 * types get `other`; 1/3 for an unresolved quartet.
 * @param {number} topology @param {number} other @param {number} t
 */
function entry(topology, other, t) {
  if (topology < 0) return 1.0 / 3.0;
  return t === topology ? 1.0 - 2.0 * other : other;
}

/**
 * The squared Hellinger distance between two mean total lengths, as
 * quartet_reference.rate_term.
 * @param {number} s1 @param {number} s2
 */
export function rateTerm(s1, s2) {
  const total = s1 + s2;
  if (total === 0.0) return 0.0;
  const diff = Math.sqrt(s1) - Math.sqrt(s2);
  return Math.min(1.0, (diff * diff) / total);
}

/**
 * d_shape^2 of two trees from their terms on one sample, as
 * QuartetMetric._pair_terms: the mean divergence in bits, in sample order.
 * @param {{topology: Int8Array, x: Float64Array}} a
 * @param {{topology: Int8Array, x: Float64Array}} b
 */
function shapeTerm(a, b) {
  const n = a.x.length;
  let acc = 0.0;
  for (let q = 0; q < n; q++) acc += quartetDivergence(a.topology[q], a.x[q], b.topology[q], b.x[q]);
  return acc / n;
}

/**
 * The divergence in bits of one quartet between two trees, as
 * quartet._divergences_kernel.
 * @param {number} top1 @param {number} x1 @param {number} top2 @param {number} x2
 */
function quartetDivergence(top1, x1, top2, x2) {
  const o1 = Math.exp(-x1) / 3.0;
  const o2 = Math.exp(-x2) / 3.0;
  let total = 0.0;
  for (let t = 0; t < 3; t++) total += pairTerm(entry(top1, o1, t), entry(top2, o2, t));
  return Math.max(0.0, total / TWO_LN2);
}

/**
 * The distance between two trees from their terms on one sample, as
 * QuartetMetric._pair_terms and distance: the mean divergence in bits, in
 * sample order, mixed with the rate term.
 * @param {{topology: Int8Array, x: Float64Array, s: number}} a
 * @param {{topology: Int8Array, x: Float64Array, s: number}} b
 * @param {number} rho
 */
export function termsDistance(a, b, rho) {
  const shape = shapeTerm(a, b);
  return Math.sqrt((1.0 - rho) * shape + rho * rateTerm(a.s, b.s));
}

/**
 * @typedef {{k: number, rho: number, n: number, salt: bigint,
 *            globalIndex: Map<string, number>}} QuartetOptions
 *   k, the scale constant of the framework; rho, the weight of the rate
 *   term; n and salt, the sample size and the salt of the seed; globalIndex,
 *   each taxon's position in the framework's taxon table.
 */

/**
 * The quartet distance between two trees on the sample of the taxa they
 * share, as QuartetMetric.distance with no fixed sample.  NaN when they
 * share fewer than four taxa.
 * @param {Tree} t1 @param {Tree} t2 @param {QuartetOptions} options
 */
export function quartetDistance(t1, t2, { k, rho, n, salt, globalIndex }) {
  const names2 = new Set(t2.names.slice(0, t2.nLeaves));
  const shared = t1.names.slice(0, t1.nLeaves).filter((name) => names2.has(name))
    .map((name) => globalIndexOf(globalIndex, name));
  const rows = sampleRows(shared, n, salt);
  if (rows.length === 0) return NaN;
  return termsDistance(treeTerms(t1, rows, k, globalIndex), treeTerms(t2, rows, k, globalIndex), rho);
}

/**
 * The distances among trees on one sample, as
 * QuartetMetric.distance_matrix: entry (i, j) compares tree i first.
 * @param {Tree[]} trees @param {number[][]} rows @param {number} k @param {number} rho
 * @param {Map<string, number>} globalIndex
 * @returns {number[][]}
 */
export function distanceMatrix(trees, rows, k, rho, globalIndex) {
  const n = trees.length;
  const out = Array.from({ length: n }, () => new Array(n).fill(0));
  if (rows.length === 0) {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) out[i][j] = NaN;
    return out;
  }
  const terms = trees.map((tree) => treeTerms(tree, rows, k, globalIndex));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) out[i][j] = out[j][i] = termsDistance(terms[i], terms[j], rho);
  }
  return out;
}

/**
 * The terms of each anchor on a sample, as QuartetMetric.anchor_table: the
 * topology and the scaled length of each quartet of each anchor, and the
 * mean total quartet length of each anchor.
 * @param {Tree[]} anchors @param {number[][]} rows @param {number} k @param {Map<string, number>} globalIndex
 * @returns {{rows: number[][], topology: Int8Array[], x: Float64Array[], s: number[]}}
 */
export function anchorTable(anchors, rows, k, globalIndex) {
  if (rows.length === 0) throw new Error("an anchor table needs a sample with at least one quartet");
  const terms = anchors.map((anchor) => treeTerms(anchor, rows, k, globalIndex));
  return { rows, topology: terms.map((t) => t.topology), x: terms.map((t) => t.x), s: terms.map((t) => t.s) };
}

/**
 * The distance from a tree to each anchor of a table, as
 * QuartetMetric.anchor_distances: entry a compares the tree first.
 * @param {Tree} tree
 * @param {{rows: number[][], topology: Int8Array[], x: Float64Array[], s: number[]}} table
 * @param {number} k @param {number} rho @param {Map<string, number>} globalIndex
 */
export function anchorDistances(tree, table, k, rho, globalIndex) {
  const terms = treeTerms(tree, table.rows, k, globalIndex);
  return table.s.map((s, a) => termsDistance(terms, { topology: table.topology[a], x: table.x[a], s }, rho));
}

// -- the terms of the sample size of a placement ----------------------------------
//
// The functions follow QuartetMetric.squared_distance_terms and
// second_order_terms and the helpers that they call, operation by
// operation (docs/theory/algebra/
// estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
// sections 3b to 3h).  Each mean over the sample is a serial sum in sample
// order, where numpy sums in pairs, so a mean can differ from Python's in the
// last bits.

/**
 * (1/N) sum_q v_q, with the sum in sample order.
 * @param {ArrayLike<number>} v
 */
function serialMean(v) {
  let total = 0.0;
  for (let q = 0; q < v.length; q++) total += v[q];
  return total / v.length;
}

/**
 * The columns of a tree on a sample, as the parts of
 * QuartetMetric.squared_distance_terms read them: the topology and the
 * scaled length x of each quartet, the total length t_q = c_q + p_q, its mean
 * s, and t_q / s - 1, which is zero when s = 0.
 * @param {Tree} tree @param {number[][]} rows @param {number} k @param {Map<string, number>} globalIndex
 */
function sampleParts(tree, rows, k, globalIndex) {
  const { topology, central, pendant } = quartetColumns(tree, rows, globalIndex);
  const n = rows.length;
  const total = new Float64Array(n);
  for (let q = 0; q < n; q++) total[q] = central[q] + pendant[q];
  const s = meanTotalLength(central, pendant);
  const relative = new Float64Array(n);
  if (s > 0.0) for (let q = 0; q < n; q++) relative[q] = total[q] / s - 1.0;
  return { topology, x: scaledLengths(central, pendant, k), total, s, relative };
}

/**
 * The distribution of one quartet over its three types, and its derivative
 * in x, as quartet._type_probabilities: the type of the tree gets
 * 1 - 2 e^-x / 3 with derivative 2 e^-x / 3, each other type gets e^-x / 3
 * with derivative -e^-x / 3, and an unresolved quartet gets 1/3 for each
 * type with derivative 0.
 * @param {number} topology @param {number} x
 * @returns {{p: number[], dp: number[]}}
 */
function typeProbabilities(topology, x) {
  if (topology < 0) return { p: [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dp: [0.0, 0.0, 0.0] };
  const other = Math.exp(-x) / 3.0;
  const p = [other, other, other];
  const dp = [-other, -other, -other];
  p[topology] = 1.0 - 2.0 * other;
  dp[topology] = 2.0 * other;
  return { p, dp };
}

/**
 * dJ_q/dx1 of one quartet in bits, as quartet._divergence_slope:
 * sum_t (d pi_1t/dx1) (1/2) log2(pi_1t / m_t), with m the mean of the two
 * distributions.  A type with probability zero adds zero.
 * @param {number} top1 @param {number} x1 @param {number} top2 @param {number} x2
 */
function divergenceSlope(top1, x1, top2, x2) {
  const { p, dp } = typeProbabilities(top1, x1);
  const { p: q } = typeProbabilities(top2, x2);
  let total = 0.0;
  for (let t = 0; t < 3; t++) {
    const m = 0.5 * (p[t] + q[t]);
    total += p[t] > 0.0 ? (dp[t] * Math.log2(p[t] / m)) / 2.0 : 0.0;
  }
  return total;
}

/**
 * The derivatives of H^2(a, b) = (sqrt(a) - sqrt(b))^2 / (a + b) in a and in
 * b, as quartet._rate_slopes; zeros when a or b is zero.
 * @param {number} a @param {number} b
 * @returns {[number, number]}
 */
function rateSlopes(a, b) {
  if (a <= 0.0 || b <= 0.0) return [0.0, 0.0];
  const root = Math.sqrt(a * b) * (a + b) ** 2;
  return [(-b * (b - a)) / root, (-a * (a - b)) / root];
}

/**
 * The second derivatives of H^2(a, b), as quartet._rate_curvatures:
 * (d2H^2/da^2, d2H^2/da db, d2H^2/db^2); zeros when a or b is zero.
 * @param {number} a @param {number} b
 * @returns {[number, number, number]}
 */
function rateCurvatures(a, b) {
  if (a <= 0.0 || b <= 0.0) return [0.0, 0.0, 0.0];
  const cube = (a + b) ** 3;
  const hAA = (-Math.sqrt(b) * (3.0 * a * a - 6.0 * a * b - b * b)) / (2.0 * a ** 1.5 * cube);
  const hAB = (a * a - 6.0 * a * b + b * b) / (2.0 * Math.sqrt(a * b) * cube);
  const hBB = (Math.sqrt(a) * (a * a + 6.0 * a * b - 3.0 * b * b)) / (2.0 * b ** 1.5 * cube);
  return [hAA, hAB, hBB];
}

/**
 * The first and second derivatives of J_q in l = ln x for each quartet of a
 * sample, in bits, as quartet._divergence_curvatures: g1 = dJ/dl1,
 * g2 = dJ/dl2, h11 = d2J/dl1^2, h22 = d2J/dl2^2 and h12 = d2J/dl1 dl2.  A
 * type with probability zero adds zero.
 * @param {Int8Array} top1 @param {Float64Array} x1 @param {Int8Array} top2 @param {Float64Array} x2
 */
function divergenceCurvatures(top1, x1, top2, x2) {
  const n = x1.length;
  const g1 = new Float64Array(n);
  const g2 = new Float64Array(n);
  const h11 = new Float64Array(n);
  const h22 = new Float64Array(n);
  const h12 = new Float64Array(n);
  const ln2 = Math.log(2.0);
  for (let i = 0; i < n; i++) {
    const { p, dp } = typeProbabilities(top1[i], x1[i]);
    const { p: q, dp: dq } = typeProbabilities(top2[i], x2[i]);
    const a = x1[i];
    const b = x2[i];
    for (let t = 0; t < 3; t++) {
      const m = 0.5 * (p[t] + q[t]);
      const dpL = a * dp[t];
      const dqL = b * dq[t];
      const ddpL = a * (1.0 - a) * dp[t];
      const ddqL = b * (1.0 - b) * dq[t];
      const slopeP = p[t] > 0.0 ? Math.log2(p[t] / m) / 2.0 : 0.0;
      const slopeQ = q[t] > 0.0 ? Math.log2(q[t] / m) / 2.0 : 0.0;
      const bendP = p[t] > 0.0 ? (1.0 / p[t] - 0.5 / m) / (2.0 * ln2) : 0.0;
      const bendQ = q[t] > 0.0 ? (1.0 / q[t] - 0.5 / m) / (2.0 * ln2) : 0.0;
      const cross = m > 0.0 ? -0.25 / (ln2 * m) : 0.0;
      g1[i] += slopeP * dpL;
      g2[i] += slopeQ * dqL;
      h11[i] += bendP * dpL ** 2 + slopeP * ddpL;
      h22[i] += bendQ * dqL ** 2 + slopeQ * ddqL;
      h12[i] += cross * dpL * dqL;
    }
  }
  return { g1, g2, h11, h22, h12 };
}

/**
 * The first-order value y_jq per quartet of the squared distance from a tree
 * to each anchor on a sample, as QuartetMetric.squared_distance_terms.  With
 * T the tree, A anchor j, t_q = c_q + p_q and S the mean of t_q,
 *
 *     Y_jq = J_jq - beta_T (tT_q / S_T - 1) - beta_A (tA_q / S_A - 1),
 *     y_jq = (1 - rho) Y_jq + rho (h_a (tT_q - S_T) + h_b (tA_q - S_A)),
 *
 * with beta the mean of x_q dJ_q/dx_q for the tree or the anchor and h_a and
 * h_b the derivatives of the rate term.  S and beta are taken over the
 * sample, so the result is a plug-in estimate.
 * @param {Tree} tree @param {Tree[]} anchors @param {number[][]} rows
 * @param {number} k @param {number} rho @param {Map<string, number>} globalIndex
 * @returns {Float64Array[]}  entry j holds y_jq for each quartet q
 * @throws {Error} if the sample is empty
 */
export function squaredDistanceTerms(tree, anchors, rows, k, rho, globalIndex) {
  if (rows.length === 0) throw new Error("the first-order terms need a sample with at least one quartet");
  const n = rows.length;
  const T = sampleParts(tree, rows, k, globalIndex);
  return anchors.map((anchor) => {
    const A = sampleParts(anchor, rows, k, globalIndex);
    const slopeT = new Float64Array(n);
    const slopeA = new Float64Array(n);
    for (let q = 0; q < n; q++) {
      slopeT[q] = T.x[q] * divergenceSlope(T.topology[q], T.x[q], A.topology[q], A.x[q]);
      slopeA[q] = A.x[q] * divergenceSlope(A.topology[q], A.x[q], T.topology[q], T.x[q]);
    }
    const betaT = serialMean(slopeT);
    const betaA = serialMean(slopeA);
    const y = new Float64Array(n);
    for (let q = 0; q < n; q++) {
      const divergence = quartetDivergence(T.topology[q], T.x[q], A.topology[q], A.x[q]);
      y[q] = divergence - betaT * T.relative[q] - betaA * A.relative[q];
    }
    if (rho > 0.0) {
      const [hA, hB] = rateSlopes(T.s, A.s);
      for (let q = 0; q < n; q++) {
        y[q] = (1.0 - rho) * y[q] + rho * (hA * (T.total[q] - T.s) + hB * (A.total[q] - A.s));
      }
    }
    return y;
  });
}

/**
 * The second-order terms of the squared distance from a tree to each anchor
 * on a sample, as QuartetMetric.second_order_terms.  For n anchors, row r of
 * values holds the value per quartet whose sample mean has deviation zeta_r,
 * in the order u_T, u_A of each anchor, dg_T of each anchor, dg_A of each
 * anchor.  forms[j] is the symmetric matrix E_j, and the second-order term
 * of the squared distance to anchor j is (1/2) zeta^T E_j zeta.  With
 * w = 1 - rho,
 *
 *     E[u_T, u_T] = w (a_TT + beta_T) + rho S_T^2 H2_aa,
 *     E[u_A, u_A] = w (a_AA + beta_A) + rho S_A^2 H2_bb,
 *     E[u_T, u_A] = w a_TA + rho S_T S_A H2_ab,
 *     E[u_T, dg_T] = E[u_A, dg_A] = -w,
 *
 * and zero elsewhere.  The means are taken over the sample.
 * @param {Tree} tree @param {Tree[]} anchors @param {number[][]} rows
 * @param {number} k @param {number} rho @param {Map<string, number>} globalIndex
 * @returns {{values: Float64Array[], forms: number[][][]}}
 * @throws {Error} if the sample is empty
 */
export function secondOrderTerms(tree, anchors, rows, k, rho, globalIndex) {
  if (rows.length === 0) throw new Error("the second-order terms need a sample with at least one quartet");
  const n = anchors.length;
  const size = 1 + 3 * n;
  const T = sampleParts(tree, rows, k, globalIndex);
  /** @type {Float64Array[]} */
  const values = Array.from({ length: size }, () => new Float64Array(rows.length));
  const forms = Array.from({ length: n }, () => Array.from({ length: size }, () => new Array(size).fill(0.0)));
  values[0] = T.relative;
  const w = 1.0 - rho;
  anchors.forEach((anchor, j) => {
    const A = sampleParts(anchor, rows, k, globalIndex);
    const { g1, g2, h11, h22, h12 } = divergenceCurvatures(T.topology, T.x, A.topology, A.x);
    const uA = 1 + j;
    const dgT = 1 + n + j;
    const dgA = 1 + 2 * n + j;
    values[uA] = A.relative;
    values[dgT] = g1;
    values[dgA] = g2;
    const [rAA, rAB, rBB] = rateCurvatures(T.s, A.s);
    const form = forms[j];
    form[0][0] = w * (serialMean(h11) + serialMean(g1)) + rho * T.s * T.s * rAA;
    form[uA][uA] = w * (serialMean(h22) + serialMean(g2)) + rho * A.s * A.s * rBB;
    form[0][uA] = form[uA][0] = w * serialMean(h12) + rho * T.s * A.s * rAB;
    form[0][dgT] = form[dgT][0] = -w;
    form[uA][dgA] = form[dgA][uA] = -w;
  });
  return { values, forms };
}

// -- the quality baseline and the quality floor ----------------------------------
//
// The functions follow hifuku.metric.quartet operation by operation: the
// same distinct values, the same fixed order of the two trees, and the same
// length groups.  The sums of the matrix products and of V_quartet can be in
// another order than numpy's, and precision.quartet_floor_error bounds two
// readings with sums in any order.

/**
 * The distinct values of an array in ascending order and the count of each,
 * as np.unique with return_counts.
 * @param {ArrayLike<number>} x
 * @returns {{values: Float64Array, counts: Float64Array}}
 */
function uniqueCounts(x) {
  const sorted = Float64Array.from(x).sort();
  const values = [];
  const counts = [];
  for (let i = 0; i < sorted.length; i++) {
    if (i > 0 && sorted[i] === sorted[i - 1]) counts[counts.length - 1] += 1;
    else { values.push(sorted[i]); counts.push(1); }
  }
  return { values: Float64Array.from(values), counts: Float64Array.from(counts) };
}

/**
 * The bytes of a typed array in memory order, the bytes that numpy's tobytes
 * gives on a little-endian machine.
 * @param {Float64Array|Int8Array} a
 */
function bytesOf(a) {
  return new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
}

/**
 * Python's a > b for two byte strings: the first byte that differs decides,
 * and a proper prefix is the smaller.
 * @param {Uint8Array} a @param {Uint8Array} b
 */
function bytesAbove(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== b[i]) return a[i] > b[i];
  return a.length > b.length;
}

/** Python's a == b for two byte strings. @param {Uint8Array} a @param {Uint8Array} b */
function bytesEqual(a, b) {
  return a.length === b.length && !bytesAbove(a, b) && !bytesAbove(b, a);
}

/**
 * The probabilities (other, big) of the distribution of each x, as
 * quartet._baseline_distribution: other = e^-x / 3 and big = 1 - 2 other,
 * and big = 1/3 exactly at x = 0.
 * @param {Float64Array} x
 */
function baselineDistribution(x) {
  const other = new Float64Array(x.length);
  const big = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) {
    other[i] = Math.exp(-x[i]) / 3.0;
    big[i] = x[i] === 0.0 ? 1.0 / 3.0 : 1.0 - 2.0 * other[i];
  }
  return { other, big };
}

/** The result of typeDivergences, reused to keep the inner loops free of allocation. */
const DIVERGENCES = new Float64Array(2);

/**
 * (J_same, J_diff) in bits, as quartet._type_divergences: the divergence of
 * the distributions (bigA, a, a) and (bigB, b, b), and of (bigA, a, a) and
 * (b, bigB, b).  The function writes them to DIVERGENCES.
 * @param {number} a @param {number} bigA @param {number} b @param {number} bigB
 */
function typeDivergences(a, bigA, b, bigB) {
  const low = pairTerm(a, b);
  let same = pairTerm(bigA, bigB);
  same += low;
  same += low;
  let diff = pairTerm(bigA, b);
  diff += pairTerm(a, bigB);
  diff += low;
  DIVERGENCES[0] = Math.max(0.0, same / TWO_LN2);
  DIVERGENCES[1] = Math.max(0.0, diff / TWO_LN2);
}

/**
 * The plug-in baseline E0 of the quality of a pair of trees, as
 * quartet.unrelated_baseline:
 *
 *     E0 = (1/N^2) sum_q sum_q' B(x1_q, x2_q'),  B = (J_same + 2 J_diff) / 3.
 *
 * B is computed once for each pair of distinct values and weighted by the
 * number of such pairs.  The two sets of distinct values are put in one
 * fixed order (the shorter first, then the smaller bytes), so the result
 * does not change when the trees change places.  Derivation:
 * docs/theory/algebra/endres2003metric-lin1991divergence-quartet-quality-baseline.py,
 * sections 2 and 4.
 * @param {Float64Array} x1  the scaled lengths of the first tree, N >= 1
 * @param {Float64Array} x2  the scaled lengths of the second tree on the same sample
 * @returns {number}  E0, in [0, 2/3]
 */
export function unrelatedBaseline(x1, x2) {
  let one = uniqueCounts(x1);
  let two = uniqueCounts(x2);
  if (one.values.length > two.values.length ||
      (one.values.length === two.values.length && bytesAbove(bytesOf(one.values), bytesOf(two.values)))) {
    [one, two] = [two, one];
  }
  let w1 = 0.0;
  for (const w of one.counts) w1 += w;
  let w2 = 0.0;
  for (const w of two.counts) w2 += w;
  const n2 = w1 * w2;
  const d1 = baselineDistribution(one.values);
  const d2 = baselineDistribution(two.values);
  let total = 0.0;
  for (let i = 0; i < one.values.length; i++) {
    let row = 0.0;
    for (let j = 0; j < two.values.length; j++) {
      typeDivergences(d1.other[i], d1.big[i], d2.other[j], d2.big[j]);
      row += two.counts[j] * ((DIVERGENCES[0] + 2.0 * DIVERGENCES[1]) / 3.0);
    }
    total += one.counts[i] * row;
  }
  return total / n2;
}

/** The first index i with a[i] >= v. @param {Float64Array} a @param {number} v */
function lowerBound(a, v) {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] < v) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/** The first index i with a[i] > v. @param {Float64Array} a @param {number} v */
function upperBound(a, v) {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (a[mid] <= v) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/**
 * The quantiles of sorted values at the probabilities i / bins, i = 1 to
 * bins - 1, as np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]) with
 * the default linear method.  The probability is i (1 / bins).  The virtual
 * index is (n - 1) p, and the value interpolates the two neighbors a and b
 * with t the fractional part: a + (b - a) t for t < 1/2, and
 * b - (b - a) (1 - t) for t >= 1/2.
 * @param {Float64Array} sorted  ascending
 * @param {number} bins
 */
function quantileEdges(sorted, bins) {
  const n = sorted.length;
  const step = 1.0 / bins;
  const edges = new Float64Array(bins - 1);
  for (let i = 1; i < bins; i++) {
    const p = i * step + 0.0;
    const index = (n - 1) * p;
    if (index >= n - 1) {
      edges[i - 1] = sorted[n - 1];
      continue;
    }
    const below = Math.floor(index);
    const t = index - below;
    const a = sorted[below];
    const b = sorted[below + 1];
    const diff = b - a;
    edges[i - 1] = t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t;
  }
  return edges;
}

/**
 * The group of each resolved quartet, in sample order, and the length of
 * each group, as quartet._length_groups.  When the resolved quartets have at
 * most `bins` distinct lengths, each distinct length is one group, in
 * ascending order.  Otherwise the quantile edges make `bins` groups of equal
 * count; a quartet goes to the number of edges at or below its length; the
 * empty groups are removed from the numbering, and each group takes the mean
 * of its lengths, with the sums in sample order.
 * @param {Int8Array} topology @param {Float64Array} x @param {number} bins
 * @returns {{group: Int32Array, lengths: Float64Array}}
 */
function lengthGroupsOf(topology, x, bins) {
  const kept = [];
  for (let q = 0; q < x.length; q++) if (topology[q] >= 0) kept.push(x[q]);
  const xr = Float64Array.from(kept);
  const values = uniqueCounts(xr).values;
  const group = new Int32Array(xr.length);
  if (values.length <= bins) {
    for (let i = 0; i < xr.length; i++) group[i] = lowerBound(values, xr[i]);
    return { group, lengths: values };
  }
  const edges = quantileEdges(Float64Array.from(xr).sort(), bins);
  const count = new Float64Array(bins);
  const total = new Float64Array(bins);
  for (let i = 0; i < xr.length; i++) {
    const g = upperBound(edges, xr[i]);
    group[i] = g;
    count[g] += 1;
    total[g] += xr[i];
  }
  const remap = new Int32Array(bins);
  const lengths = [];
  for (let g = 0; g < bins; g++) {
    remap[g] = lengths.length;
    if (count[g] > 0) lengths.push(total[g] / count[g]);
  }
  for (let i = 0; i < xr.length; i++) group[i] = remap[group[i]];
  return { group, lengths: Float64Array.from(lengths) };
}

/**
 * The length group of each quartet of one tree, in sample order, as
 * quartet.length_groups: the groups that floorVariances uses for V_pair,
 * and -1 for each unresolved quartet.  Two readings of the floor of a pair
 * agree within precision.quartet_floor_error only when both give each tree
 * the same labels.
 * @param {Int8Array} topology @param {Float64Array} x
 * @param {number} bins  the largest number of groups, QUARTET_FLOOR_BINS
 *   (the quartet_floor_bins of the constants of framework.json)
 * @returns {Int32Array}
 */
export function lengthGroups(topology, x, bins) {
  const labels = new Int32Array(x.length).fill(-1);
  const { group } = lengthGroupsOf(topology, x, bins);
  let i = 0;
  for (let q = 0; q < x.length; q++) if (topology[q] >= 0) labels[q] = group[i++];
  return labels;
}

/** The positions of the six pairs of taxa of a quartet. */
const POSITION_PAIRS = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
/** For each topology code, 1 for each position pair that is together, else 0. */
const TOGETHER = [[1, 0, 0, 0, 0, 1], [0, 1, 0, 0, 1, 0], [0, 0, 1, 1, 0, 0]];

/**
 * M = 2 H'H of one tree and its group lengths, as quartet._pair_gram.
 * H[pair, group] is `scale` times the sum of P - 1/3 over the resolved
 * quartets of the group that hold the pair; P is 1 when the tree puts the
 * two taxa of the pair together.  H is kept by pair, and only the groups
 * that one pair reaches are multiplied.
 * @param {Int32Array} pairIndex  the six pair indices of each quartet
 * @param {Int8Array} topology @param {Float64Array} x
 * @param {number} scale @param {number} bins
 * @returns {{gram: Float64Array, lengths: Float64Array}}  gram, row-major G x G
 */
function pairGram(pairIndex, topology, x, scale, bins) {
  const { group, lengths } = lengthGroupsOf(topology, x, bins);
  const G = lengths.length;
  /** @type {Map<number, number>} */
  const H = new Map();
  let i = 0;
  for (let q = 0; q < x.length; q++) {
    if (topology[q] < 0) continue;
    const together = TOGETHER[topology[q]];
    const g = group[i++];
    for (let j = 0; j < 6; j++) {
      const key = pairIndex[6 * q + j] * G + g;
      const value = scale * (together[j] - 1.0 / 3.0);
      H.set(key, (H.get(key) ?? 0.0) + value);
    }
  }
  const keys = Float64Array.from(H.keys()).sort();
  const gram = new Float64Array(G * G);
  for (let start = 0; start < keys.length;) {
    const pair = Math.floor(keys[start] / G);
    let end = start;
    while (end < keys.length && Math.floor(keys[end] / G) === pair) end++;
    for (let a = start; a < end; a++) {
      const ga = keys[a] - pair * G;
      const va = /** @type {number} */ (H.get(keys[a]));
      for (let b = start; b < end; b++) {
        gram[ga * G + (keys[b] - pair * G)] += va * /** @type {number} */ (H.get(keys[b]));
      }
    }
    start = end;
  }
  for (let e = 0; e < gram.length; e++) gram[e] *= 2.0;
  return { gram, lengths };
}

/**
 * Delta = J_diff - J_same at the group lengths of two trees, as
 * quartet._group_contrast; row-major, g1.length x g2.length.
 * @param {Float64Array} g1 @param {Float64Array} g2
 */
function groupContrast(g1, g2) {
  const d1 = baselineDistribution(g1);
  const d2 = baselineDistribution(g2);
  const out = new Float64Array(g1.length * g2.length);
  for (let i = 0; i < g1.length; i++) {
    for (let j = 0; j < g2.length; j++) {
      typeDivergences(d1.other[i], d1.big[i], d2.other[j], d2.big[j]);
      out[i * g2.length + j] = DIVERGENCES[1] - DIVERGENCES[0];
    }
  }
  return out;
}

/**
 * V_pair = (9/8) tr(Delta' M1 Delta M2) / (m (m - 3)), as
 * quartet._pair_variance, with the trace as the sum of the entries of
 * (Delta' M1 Delta) * M2, computed one row of Delta' M1 Delta at a time.
 * @param {Float64Array} M1  G1 x G1 @param {Float64Array} contrast  G1 x G2
 * @param {Float64Array} M2  G2 x G2 @param {number} G1 @param {number} G2
 * @param {number} m
 */
function pairVariance(M1, contrast, M2, G1, G2, m) {
  const left = new Float64Array(G1);
  const row = new Float64Array(G2);
  let trace = 0.0;
  for (let a = 0; a < G2; a++) {
    left.fill(0.0);
    for (let i = 0; i < G1; i++) {
      const c = contrast[i * G2 + a];
      if (c === 0.0) continue;
      const base = i * G1;
      for (let j = 0; j < G1; j++) left[j] += c * M1[base + j];
    }
    row.fill(0.0);
    for (let j = 0; j < G1; j++) {
      const c = left[j];
      if (c === 0.0) continue;
      const base = j * G2;
      for (let b = 0; b < G2; b++) row[b] += c * contrast[base + b];
    }
    for (let b = 0; b < G2; b++) trace += row[b] * M2[a * G2 + b];
  }
  return ((9.0 / 8.0) * trace) / (m * (m - 3));
}

/**
 * (1/N^2) sum_q v_q, as quartet._quartet_variance: v_q is the variance of
 * the divergence of quartet q of the first tree over the lengths of the
 * second tree, clamped at 0 against rounding.  Each tree is given by the
 * counts of its distinct lengths and their distributions.
 * @param {Float64Array} wRows @param {{other: Float64Array, big: Float64Array}} dRows
 * @param {Float64Array} wCols @param {{other: Float64Array, big: Float64Array}} dCols
 * @param {number} n
 */
function quartetVariance(wRows, dRows, wCols, dCols, n) {
  let total2 = 0.0;
  for (const w of wCols) total2 += w;
  let sum = 0.0;
  for (let i = 0; i < wRows.length; i++) {
    let s1 = 0.0;
    let s2 = 0.0;
    for (let j = 0; j < wCols.length; j++) {
      typeDivergences(dRows.other[i], dRows.big[i], dCols.other[j], dCols.big[j]);
      const same = DIVERGENCES[0];
      const diff = DIVERGENCES[1];
      s1 += wCols[j] * ((same + 2.0 * diff) / 3.0);
      s2 += wCols[j] * ((same * same + 2.0 * diff * diff) / 3.0);
    }
    const first = s1 / total2;
    const second = s2 / total2;
    sum += wRows[i] * Math.max(second - first * first, 0.0);
  }
  return sum / (n * n);
}

/**
 * (V_pair, V_quartet) of the quality floor of a pair of trees, as
 * quartet.floor_variances.  The two trees are first put in one fixed order,
 * by the bytes of their scaled lengths and then of their topology codes, so
 * the result does not change when they change places.  V_pair is zero
 * unless both trees resolve a quartet of the sample.  V_quartet is the
 * larger of its two values, one over each tree.  Derivation:
 * docs/theory/algebra/hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py,
 * sections 3 to 5.
 * @param {number[][]} rows  the sample, N >= 1 quartets of four ascending global indices
 * @param {number} nTaxa  m, the number of taxa of the relabeling, m >= 4
 * @param {Int8Array} top1 @param {Float64Array} x1
 * @param {Int8Array} top2 @param {Float64Array} x2
 * @param {number} bins  the largest number of length groups of each tree
 * @returns {[number, number]}
 */
export function floorVariances(rows, nTaxa, top1, x1, top2, x2, bins) {
  const xb1 = bytesOf(x1);
  const xb2 = bytesOf(x2);
  if (bytesAbove(xb1, xb2) || (bytesEqual(xb1, xb2) && bytesAbove(bytesOf(top1), bytesOf(top2)))) {
    [top1, x1, top2, x2] = [top2, x2, top1, x1];
  }
  const n = rows.length;
  const taxa = sortedTaxa(rows.flat());
  const k = taxa.length;
  const pos = new Map(taxa.map((t, i) => [t, i]));
  const pairIndex = new Int32Array(6 * n);
  for (let q = 0; q < n; q++) {
    const p = rows[q].map((t) => /** @type {number} */ (pos.get(t)));
    POSITION_PAIRS.forEach(([i, j], slot) => {
      pairIndex[6 * q + slot] = (p[i] * (2 * k - p[i] - 1)) / 2 + (p[j] - p[i] - 1);
    });
  }
  const u1 = uniqueCounts(x1);
  const u2 = uniqueCounts(x2);
  const d1 = baselineDistribution(u1.values);
  const d2 = baselineDistribution(u2.values);
  let vPair = 0.0;
  if (top1.some((t) => t >= 0) && top2.some((t) => t >= 0)) {
    const scale1 = 1.0 / n;
    const scale2 = ((nTaxa * (nTaxa - 1)) / 2) / (6.0 * n);
    const one = pairGram(pairIndex, top1, x1, scale1, bins);
    const two = pairGram(pairIndex, top2, x2, scale2, bins);
    const contrast = groupContrast(one.lengths, two.lengths);
    vPair = pairVariance(one.gram, contrast, two.gram, one.lengths.length, two.lengths.length, nTaxa);
  }
  const vQuartet = Math.max(quartetVariance(u1.counts, d1, u2.counts, d2, n),
                            quartetVariance(u2.counts, d2, u1.counts, d1, n));
  return [vPair, vQuartet];
}

/**
 * The quality floor q_min of a pair of trees, as quartet.quality_floor:
 *
 *     q_min = sqrt((1 - delta) / delta) sqrt(V_pair + V_quartet) / E0,
 *
 * the Cantelli bound at the false-pass level delta, with the offset of the
 * mean declared zero.  Infinity when E0 = 0.  Derivation:
 * docs/theory/algebra/hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py,
 * section 6.
 * @param {number[][]} rows @param {number} nTaxa
 * @param {Int8Array} top1 @param {Float64Array} x1
 * @param {Int8Array} top2 @param {Float64Array} x2
 * @param {number} baseline  E0 of the pair, from unrelatedBaseline
 * @param {number} delta  the false-pass level, QUARTET_QUALITY_DELTA (the
 *   quartet_quality_delta of the constants of framework.json)
 * @param {number} bins  QUARTET_FLOOR_BINS
 * @throws {Error} if delta is not in (0, 1)
 */
export function qualityFloor(rows, nTaxa, top1, x1, top2, x2, baseline, delta, bins) {
  if (!(delta > 0.0 && delta < 1.0)) throw new Error(`delta must be in (0, 1), not ${delta}`);
  if (baseline === 0.0) return Infinity;
  const [vPair, vQuartet] = floorVariances(rows, nTaxa, top1, x1, top2, x2, bins);
  return (Math.sqrt((1.0 - delta) / delta) * Math.sqrt(vPair + vQuartet)) / baseline;
}

/**
 * The distance, the quality and the quality floor of a pair of trees on
 * the sample of the taxa they share, as QuartetMetric.assess with no fixed
 * sample.  The quality is clip(1 - d_shape^2 / E0, 0, 1), and 1 when
 * E0 = 0.  A pair passes when its quality is above its floor.  A pair that
 * shares fewer than four taxa has no quartet and gives
 * (NaN, 0, Infinity).  As in Python, a pair that shares four or more taxa
 * is measured, also below QUARTET_MIN_TAXA, which bounds the placement
 * taxa of a gene and not the shared taxa of two anchors.
 * @param {Tree} t1 @param {Tree} t2
 * @param {QuartetOptions & {delta: number, bins: number}} options  delta, the
 *   false-pass level; bins, the largest number of length groups
 * @returns {{dist: number, qual: number, floor: number, taxa: number[]}}
 *   taxa, the global indices of the shared taxa in ascending order
 */
export function assessPair(t1, t2, { k, rho, n, salt, delta, bins, globalIndex }) {
  const taxa = placementTaxa(t1.names.slice(0, t1.nLeaves), [t2], globalIndex);
  const rows = sampleRows(taxa, n, salt);
  if (rows.length === 0) return { dist: NaN, qual: 0.0, floor: Infinity, taxa };
  const a = treeTerms(t1, rows, k, globalIndex);
  const b = treeTerms(t2, rows, k, globalIndex);
  const shape = shapeTerm(a, b);
  const rate = rateTerm(a.s, b.s);
  const baseline = unrelatedBaseline(a.x, b.x);
  const dist = Math.sqrt((1.0 - rho) * shape + rho * rate);
  const qual = baseline === 0.0 ? 1.0 : Math.min(1.0, Math.max(0.0, 1.0 - shape / baseline));
  const floor = qualityFloor(rows, taxa.length, a.topology, a.x, b.topology, b.x, baseline, delta, bins);
  return { dist, qual, floor, taxa };
}
