// readAlignment against alignment.load_alignment, from the fixture that
// scripts/phylo_conformance.py writes.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { AA_SYMBOLS, DNA_SYMBOLS, readAlignment } from "@hifuku/phylo/alignment.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/fasta.json", import.meta.url), "utf8"));

test("the symbol tables are DendroPy's alphabets with alignment's codes", () => {
  expect(Object.fromEntries(DNA_SYMBOLS)).toEqual(F.alphabets.DNA);
  expect(Object.fromEntries(AA_SYMBOLS)).toEqual(F.alphabets.AA);
});

describe("readAlignment is alignment.load_alignment", () => {
  for (const [k, c] of F.cases.entries()) {
    test(`case ${k}: ${JSON.stringify(c.text).slice(0, 50)}`, () => {
      if (c.error) {
        expect(() => readAlignment(c.text)).toThrow();
        return;
      }
      const a = readAlignment(c.text);
      expect(a.seqType).toBe(c.seq_type);
      expect(a.labels).toEqual(c.labels);
      expect(Array.from(a.weights)).toEqual(c.weights);
      expect(a.nSites).toBe(c.n_sites);
      const rows = c.labels.map((/** @type {string} */ _, /** @type {number} */ i) =>
        Array.from(a.patterns.subarray(i * a.nPatterns, (i + 1) * a.nPatterns)));
      expect(rows).toEqual(c.patterns);
    });
  }
});
