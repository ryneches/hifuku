// Corrected pairwise distances of an alignment, as hifuku.nj computes them
// for neighbor joining.
//
// The observed proportion of differences p of a pair counts the sites at
// which both carry an unambiguous state, each with its pattern weight.  The
// counts are integers, so p is one rounded division, as the matrix products
// of nj._p_distances give it.  A pair with no comparable site takes the value
// that saturates the correction: 3/4 for DNA, 1 for protein.  The correction
// is Jukes and Cantor's for DNA, d = -(3/4) ln(1 - (4/3) p), and Kimura's
// for protein, d = -ln(1 - p - 0.2 p^2), with the logarithm correctly rounded
// (@hifuku/exact/log.js), as hifuku.nj takes it.  A pair the correction
// cannot invert takes the cap.  An identical pair gives -0, since ln 1 = 0.
//
// Ref: jukes1969; kimura1983; saitou1987nj.

import { log } from "@hifuku/exact/log.js";

/** @typedef {import("./alignment.js").Alignment} Alignment */

/** Whether a code is one unambiguous state. @param {"DNA"|"AA"} seqType */
const unambiguous = (seqType) => (seqType === "DNA"
  ? (/** @type {number} */ c) => c === 1 || c === 2 || c === 4 || c === 8
  : (/** @type {number} */ c) => c < 20);

/**
 * The fraction of the alignment's sites, by weight, at which each taxon
 * carries an unambiguous state, as nj.taxon_occupancy.
 * @param {Alignment} aln
 * @returns {number[]}
 */
export function taxonOccupancy(aln) {
  const ok = unambiguous(aln.seqType);
  const n = aln.labels.length;
  const P = aln.nPatterns;
  let total = 0;
  for (let j = 0; j < P; j++) total += aln.weights[j];
  return Array.from({ length: n }, (_, i) => {
    if (total <= 0) return 0;
    let held = 0;
    for (let j = 0; j < P; j++) if (ok(aln.patterns[i * P + j])) held += aln.weights[j];
    return held / total;
  });
}

/**
 * The observed proportions of differences between the taxa of rows, in that
 * order, as nj._p_distances restricted to them.
 * @param {Alignment} aln @param {number[]} rows
 * @returns {Float64Array[]}
 */
export function pDistances(aln, rows) {
  const ok = unambiguous(aln.seqType);
  const saturated = aln.seqType === "DNA" ? 0.75 : 1.0;
  const P = aln.nPatterns;
  const m = rows.length;
  // Each taxon's codes once, with every ambiguous code made 255, so that the
  // loop over pairs compares bytes.  The counts are integers, so the order in
  // which they are added does not change them.
  const codes = rows.map((r) => Uint8Array.from(aln.patterns.subarray(r * P, (r + 1) * P),
                                                (c) => (ok(c) ? c : 255)));
  const w = Float64Array.from(aln.weights);
  const p = Array.from({ length: m }, () => new Float64Array(m));
  for (let a = 0; a < m; a++) {
    const ca = codes[a];
    for (let b = a + 1; b < m; b++) {
      const cb = codes[b];
      let comparable = 0;
      let same = 0;
      for (let j = 0; j < P; j++) {
        const x = ca[j];
        const y = cb[j];
        if (x === 255 || y === 255) continue;
        comparable += w[j];
        if (x === y) same += w[j];
      }
      const v = comparable === 0 ? saturated : (comparable - same) / comparable;
      p[a][b] = p[b][a] = v;
    }
  }
  return p;
}

/**
 * The corrected distances of a matrix of proportions, and the pairs that
 * took the cap, as nj._jc69_correct and nj._kimura83_correct.
 * @param {Float64Array[]} p @param {"DNA"|"AA"} seqType @param {number} cap  _SATURATED_DIST
 * @returns {{d: Float64Array[], saturated: [number, number][]}}
 */
export function correctedDistances(p, seqType, cap) {
  const m = p.length;
  const d = Array.from({ length: m }, () => new Float64Array(m));
  /** @type {[number, number][]} */
  const saturated = [];
  for (let i = 0; i < m; i++) {
    for (let j = i + 1; j < m; j++) {
      const q = p[i][j];
      let v;
      if (seqType === "DNA") {
        if (q >= 0.75) {
          v = cap;
          saturated.push([i, j]);
        } else {
          v = -(3 / 4) * log(1 - (4 / 3) * q);
        }
      } else {
        const arg = 1 - q - 0.2 * q * q;
        if (arg <= 0) {
          v = cap;
          saturated.push([i, j]);
        } else {
          v = -log(arg);
        }
      }
      d[i][j] = d[j][i] = v;
    }
  }
  return { d, saturated };
}

/**
 * The matrix neighbor joining uses and its labels, as nj.tree_distances: the
 * taxa that carry a residue and hold at least minOccupancy of the sites, in
 * alignment order.
 * @param {Alignment} aln @param {number} minOccupancy @param {number} cap
 */
export function treeDistances(aln, minOccupancy, cap) {
  const occupancy = taxonOccupancy(aln);
  const rows = occupancy.flatMap((o, i) => (o > 0 && o >= minOccupancy ? [i] : []));
  const { d, saturated } = correctedDistances(pDistances(aln, rows), aln.seqType, cap);
  return { d, labels: rows.map((i) => aln.labels[i]), saturated,
           nDropped: aln.labels.length - rows.length };
}
