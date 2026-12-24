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
function quartetCount(m) {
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
 * The distance between two trees from their terms on one sample, as
 * QuartetMetric._pair_terms and distance: the mean divergence in bits, in
 * sample order, mixed with the rate term.
 * @param {{topology: Int8Array, x: Float64Array, s: number}} a
 * @param {{topology: Int8Array, x: Float64Array, s: number}} b
 * @param {number} rho
 */
export function termsDistance(a, b, rho) {
  const n = a.x.length;
  let acc = 0.0;
  for (let q = 0; q < n; q++) {
    const o1 = Math.exp(-a.x[q]) / 3.0;
    const o2 = Math.exp(-b.x[q]) / 3.0;
    let total = 0.0;
    for (let t = 0; t < 3; t++) total += pairTerm(entry(a.topology[q], o1, t), entry(b.topology[q], o2, t));
    acc += Math.max(0.0, total / TWO_LN2);
  }
  const shape = acc / n;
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
