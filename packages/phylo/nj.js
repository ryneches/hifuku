// Neighbor joining, as hifuku.nj builds its anchor and start trees.
//
// With m active units and row sums r_i, the join takes the pair with the
// least Q_ij = (m - 2) D_ij - r_i - r_j, ties broken on the canonical ranks
// of the pair; the new node u takes L_iu = D_ij/2 + (r_i - r_j)/(2 (m - 2))
// and L_ju = D_ij - L_iu, and the matrix reduces by D_uk = (D_ik + D_jk -
// D_ij)/2.  The rows go into label order first, so every sum runs in one
// fixed order whatever order the taxa arrived in.  Every operation is a
// binary64 addition, subtraction, multiplication or division in the order of
// nj_core.nj_joins, so the two give the same bits.
//
// The tree is written as nj._newick_from_joins writes it and read with
// readNewick, as nj_tree reads it with tree_io.read_tree, so its nodes are
// numbered alike.  Negative lengths become zero.
//
// Derived in docs/theory/algebra/saitou1987nj-neighbor-joining.py.
// Ref: saitou1987nj; ecma2026.

import { readNewick } from "./newick.js";
import { restrictTree } from "./tree.js";
import { treeDistances } from "./distance.js";

/** @typedef {import("./tree.js").Tree} Tree */
/** @typedef {import("./alignment.js").Alignment} Alignment */

/**
 * Python's ordering of str: by code point.  JavaScript's < on strings orders
 * by UTF-16 code unit, which differs above U+FFFF.
 * @param {string} a @param {string} b
 */
export function pyCompare(a, b) {
  const x = Array.from(a, (c) => /** @type {number} */ (c.codePointAt(0)));
  const y = Array.from(b, (c) => /** @type {number} */ (c.codePointAt(0)));
  const n = Math.min(x.length, y.length);
  for (let i = 0; i < n; i++) if (x[i] !== y[i]) return x[i] < y[i] ? -1 : 1;
  return x.length - y.length;
}

/**
 * A length as Python's repr writes it, so that reading it gives the same
 * binary64 value, the sign of zero included: String(-0) is "0".
 * @param {number} x
 */
const fmt = (x) => (Object.is(x, -0) ? "-0.0" : String(x));

/**
 * The joins of a matrix whose rows are in canonical order, as
 * nj_core.nj_joins.  D is changed.
 * @param {Float64Array[]} D
 */
function joins(D) {
  const n = D.length;
  let m = n;
  const slotUnit = Array.from({ length: n }, (_, i) => i);
  const slotKey = Array.from({ length: n }, (_, i) => i);
  const r = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let acc = 0;
    for (let j = 0; j < n; j++) acc += D[i][j];
    r[i] = acc;
  }
  /** @type {{i: number, j: number, li: number, lj: number}[]} */
  const out = [];
  let nextUnit = n;
  for (let step = 0; step < n - 3; step++) {
    // The pair with the least Q, ties broken on canonical rank (_least_q):
    // the best of each row, then the best of the rows in slot order.
    const coef = m - 2;
    let bi = -1, bj = -1, bq = Infinity, bLo = 0, bHi = 0;
    for (let i = 0; i < m; i++) {
      let rq = Infinity, rj = -1, rLo = 0, rHi = 0;
      const ki = slotKey[i];
      for (let j = i + 1; j < m; j++) {
        const q = coef * D[i][j] - r[i] - r[j];
        const kj = slotKey[j];
        const lo = ki < kj ? ki : kj;
        const hi = ki < kj ? kj : ki;
        if (q < rq) {
          rq = q; rj = j; rLo = lo; rHi = hi;
        } else if (q === rq && (lo < rLo || (lo === rLo && hi < rHi))) {
          rj = j; rLo = lo; rHi = hi;
        }
      }
      if (rj < 0) continue;
      if (rq < bq) {
        bq = rq; bi = i; bj = rj; bLo = rLo; bHi = rHi;
      } else if (rq === bq && (rLo < bLo || (rLo === bLo && rHi < bHi))) {
        bi = i; bj = rj; bLo = rLo; bHi = rHi;
      }
    }
    const i = bi, j = bj;
    const dij = D[i][j];
    const denom = 2.0 * (m - 2);
    const liu = dij / 2.0 + (r[i] - r[j]) / denom;
    out.push({ i: slotUnit[i], j: slotUnit[j], li: liu, lj: dij - liu });
    for (let k = 0; k < m; k++) {
      if (k === i || k === j) continue;
      const duk = (D[i][k] + D[j][k] - dij) / 2.0;
      r[k] = r[k] - D[k][i] - D[k][j] + duk;
      D[i][k] = duk;
      D[k][i] = duk;
    }
    let ru = 0;
    for (let k = 0; k < m; k++) if (k !== i && k !== j) ru += D[i][k];
    D[i][i] = 0;
    r[i] = ru;
    slotUnit[i] = nextUnit;
    slotKey[i] = slotKey[i] < slotKey[j] ? slotKey[i] : slotKey[j];
    nextUnit += 1;
    // Close the hole at j with the last active unit.
    const last = m - 1;
    if (j !== last) {
      for (let k = 0; k < m; k++) {
        D[j][k] = D[last][k];
        D[k][j] = D[k][last];
      }
      D[j][j] = 0;
      r[j] = r[last];
      slotUnit[j] = slotUnit[last];
      slotKey[j] = slotKey[last];
    }
    m -= 1;
  }
  const tail = [
    (D[0][1] + D[0][2] - D[1][2]) / 2.0,
    (D[0][1] + D[1][2] - D[0][2]) / 2.0,
    (D[0][2] + D[1][2] - D[0][1]) / 2.0,
  ];
  return { joins: out, tailUnits: slotUnit.slice(0, 3), tail };
}

/**
 * The Newick of the neighbor-joining tree of a distance matrix, as
 * nj._neighbor_join: labels may come in any order.  A label is written as it
 * is, without quotes, as nj._newick_from_joins writes it.
 * @param {string[]} labels @param {ArrayLike<number>[]} dist  symmetric, labels.length square
 * @returns {string}
 */
export function neighborJoin(labels, dist) {
  const m = labels.length;
  if (m < 3) throw new Error(`neighbor joining needs at least 3 taxa, got ${m}`);
  const order = Array.from({ length: m }, (_, k) => k)
    .sort((a, b) => pyCompare(labels[a], labels[b]) || a - b);
  const names = order.map((k) => labels[k]);
  const D = order.map((a) => Float64Array.from(order, (b) => dist[a][b]));
  const { joins: js, tailUnits, tail } = joins(D);
  /** @type {string[]} */
  const frag = names.slice();
  /** @type {string[]} */
  const key = names.slice();
  let next = m;
  for (const { i: a, j: b, li, lj } of js) {
    /** @type {[number, number]} */
    let left = [a, li];
    /** @type {[number, number]} */
    let right = [b, lj];
    if (pyCompare(key[b], key[a]) < 0) [left, right] = [right, left];
    frag[next] = `(${frag[left[0]]}:${fmt(left[1])},${frag[right[0]]}:${fmt(right[1])})`;
    key[next] = pyCompare(key[a], key[b]) <= 0 ? key[a] : key[b];
    next += 1;
  }
  // Root at the middle of the edge to the last of the three units in key order.
  const [a, b, c] = [0, 1, 2].sort((x, y) => pyCompare(key[tailUnits[x]], key[tailUnits[y]]) || x - y);
  const half = tail[c] / 2.0;
  const inner = `(${frag[tailUnits[a]]}:${fmt(tail[a])},${frag[tailUnits[b]]}:${fmt(tail[b])})`;
  return `(${inner}:${fmt(half)},${frag[tailUnits[c]]}:${fmt(half)});`;
}

/**
 * The neighbor-joining tree of an alignment, as nj.nj_tree: the corrected
 * distances of the taxa that carry enough of the alignment, joined, read,
 * with negative lengths made zero, and restricted to the taxa of namespace.
 * @param {Alignment} aln
 * @param {{minOccupancy: number, cap: number, namespace?: Set<string>}} options
 *   minOccupancy, the framework's min_occupancy; cap, constants._SATURATED_DIST;
 *   namespace, the taxa the tree may keep (all of them when absent).
 * @returns {Tree}
 */
export function njTree(aln, { minOccupancy, cap, namespace }) {
  const { d, labels } = treeDistances(aln, minOccupancy, cap);
  if (labels.length < 3) {
    throw new Error(`the alignment has ${aln.labels.length} taxa, of which ${labels.length} ` +
                    "carry enough of the gene to be placed; neighbor joining needs at least 3");
  }
  const { tree } = readNewick(neighborJoin(labels, d));
  tree.edge = tree.edge.map((x) => (x < 0 ? 0 : x));
  if (!namespace) return tree;
  const keep = tree.names.filter((name) => namespace.has(name));
  if (keep.length < 3) {
    throw new Error(`fewer than 3 taxa of the tree are in the namespace (${keep.length} of ${tree.nLeaves})`);
  }
  return keep.length === tree.nLeaves ? tree : restrictTree(tree, new Set(keep));
}
