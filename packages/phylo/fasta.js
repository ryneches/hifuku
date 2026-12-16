// A FASTA reader that accepts and refuses what DendroPy 5's FastaReader
// does, for one alphabet.
//
// The text splits into lines at "\n", "\r\n" and "\r", as Python reads a
// file in text mode.  Each line loses its whitespace at both ends, as
// str.strip removes it, and a blank line is skipped.  A line that starts with
// ">" names a sequence: the rest of the line, stripped.  Names are compared
// in lower case, as DendroPy's TaxonNamespace compares them by default, and a
// repeated name is refused.  A name whose sequence is empty, followed by
// another name, is refused, and so is a sequence before any name.  Inside a
// sequence line, a whitespace character is skipped, and every other
// character must be a symbol of the alphabet.
//
// Ref: sukumaran2010dendropy (FastaReader; TaxonNamespace label lookup).

import { PY_SPACE, pyStrip } from "./text.js";

/**
 * The names and the symbols of each sequence of a FASTA text, read with the
 * symbols of an alphabet; or an Error saying what DendroPy refuses.
 * @param {string} text
 * @param {Map<string, number>} symbols  each symbol of the alphabet, with its code
 * @returns {{names: string[], rows: number[][]}}
 */
export function readFasta(text, symbols) {
  /** @type {string[]} */
  const names = [];
  /** @type {number[][]} */
  const rows = [];
  const seen = new Set();
  /** @type {number[]|null} */
  let current = null;
  const lines = text.split(/\r\n|\r|\n/);
  lines.forEach((line, k) => {
    const s = pyStrip(line);
    if (!s) return;
    if (s.startsWith(">")) {
      const name = pyStrip(s.slice(1));
      const key = name.toLowerCase();
      if (seen.has(key)) throw new Error(`FASTA line ${k + 1}: the sequence name '${name}' is repeated`);
      if (current !== null && current.length === 0) {
        throw new Error(`FASTA line ${k + 1}: a sequence was expected before the name '${name}'`);
      }
      seen.add(key);
      names.push(name);
      current = [];
      rows.push(current);
    } else if (current === null) {
      throw new Error(`FASTA line ${k + 1}: a line that starts with > must come before a sequence`);
    } else {
      for (const c of s) {
        if (PY_SPACE.has(/** @type {number} */ (c.codePointAt(0)))) continue;
        const code = symbols.get(c);
        if (code === undefined) throw new Error(`FASTA line ${k + 1}: '${c}' is not a symbol of the alphabet`);
        current.push(code);
      }
    }
  });
  return { names, rows };
}
