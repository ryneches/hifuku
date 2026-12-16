// An alignment read from FASTA into site patterns and their weights, as
// hifuku.alignment.load_alignment makes it.
//
// DNA codes are bit sets, A=1, C=2, G=4, T=8, an ambiguity the OR of its
// bases, and a gap, N, ? or X all four bits (15).  Amino-acid codes index
// ARNDCQEGHILKMFPSTWYV, and a gap or an ambiguity is 20.  The text is read as
// DNA first, and as protein when DNA refuses it, as load_alignment tries
// DendroPy's two matrices.  The symbols are those of DendroPy's two
// alphabets, with "x" a synonym of "N" in DNA as "X" is, which DendroPy
// 5.0.8 lacks and hifuku.alignment adds.  A sequence shorter than the
// longest is padded with the
// all-states code.  Identical columns are kept once, in the order first met,
// with their count as the weight.
//
// Ref: sukumaran2010dendropy (DnaCharacterMatrix and ProteinCharacterMatrix
// alphabets).  Concept from libpll-2 9be0d0a, src/maps.c, pll_map_nt.

import { readFasta } from "./fasta.js";

/** A symbol table from its pairs. @param {[string, number][]} pairs */
const table = (pairs) => new Map(pairs);

/** The DNA symbols of DendroPy with their codes. */
export const DNA_SYMBOLS = table([
  ["A", 1], ["a", 1], ["C", 2], ["c", 2], ["G", 4], ["g", 4], ["T", 8], ["t", 8],
  ["-", 15], ["?", 15], ["N", 15], ["n", 15], ["X", 15], ["x", 15],
  ["R", 5], ["r", 5], ["Y", 10], ["y", 10], ["M", 3], ["m", 3], ["W", 9], ["w", 9],
  ["S", 6], ["s", 6], ["K", 12], ["k", 12], ["V", 7], ["v", 7], ["H", 11], ["h", 11],
  ["D", 13], ["d", 13], ["B", 14], ["b", 14],
]);

const AA_ORDER = "ARNDCQEGHILKMFPSTWYV";

/** The amino-acid symbols of DendroPy with their codes. */
export const AA_SYMBOLS = table([
  ...Array.from(AA_ORDER, (c, i) => /** @type {[string, number]} */ ([c, i])),
  ...Array.from(AA_ORDER.toLowerCase(), (c, i) => /** @type {[string, number]} */ ([c, i])),
  ...Array.from("*-?BbZzXx", (c) => /** @type {[string, number]} */ ([c, 20])),
]);

/** The all-states code of each type, which pads a short sequence. */
const ALL_STATES = { DNA: 15, AA: 20 };

/**
 * @typedef {{seqType: "DNA"|"AA", labels: string[], nPatterns: number,
 *            patterns: Uint8Array, weights: Int32Array, nSites: number}} Alignment
 *   patterns holds one row of nPatterns codes per label.
 */

/**
 * The columns of rows, padded, kept once each in the order first met, with
 * their counts, as alignment._compress_patterns.
 * @param {number[][]} rows @param {number} pad
 */
export function compressPatterns(rows, pad) {
  const nTaxa = rows.length;
  if (nTaxa === 0) throw new Error("the alignment holds no sequence");
  const nCols = Math.max(...rows.map((r) => r.length));
  /** @type {Map<string, number>} */
  const slot = new Map();
  /** @type {number[][]} */
  const order = [];
  /** @type {number[]} */
  const counts = [];
  for (let j = 0; j < nCols; j++) {
    const col = rows.map((r) => (j < r.length ? r[j] : pad));
    const key = col.join(",");
    const at = slot.get(key);
    if (at === undefined) {
      slot.set(key, order.length);
      order.push(col);
      counts.push(1);
    } else {
      counts[at] += 1;
    }
  }
  const nPatterns = order.length;
  const patterns = new Uint8Array(nTaxa * nPatterns);
  order.forEach((col, j) => col.forEach((code, i) => { patterns[i * nPatterns + j] = code; }));
  return { nPatterns, patterns, weights: Int32Array.from(counts), nSites: nCols };
}

/**
 * The alignment of a FASTA text, as load_alignment reads a file that holds
 * the text: DNA when DendroPy's DNA alphabet reads it, else protein.
 * @param {string} text
 * @returns {Alignment}
 */
export function readAlignment(text) {
  /** @type {"DNA"|"AA"} */
  let seqType = "DNA";
  let read;
  try {
    read = readFasta(text, DNA_SYMBOLS);
  } catch {
    seqType = "AA";
    try {
      read = readFasta(text, AA_SYMBOLS);
    } catch (err) {
      throw new Error(`the text is not a DNA or protein alignment in FASTA: ${/** @type {Error} */ (err).message}`);
    }
  }
  return { seqType, labels: read.names, ...compressPatterns(read.rows, ALL_STATES[seqType]) };
}
