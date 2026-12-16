// readNewick against tree_io.read_tree, from the fixture that
// scripts/phylo_conformance.py writes.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { readNewick } from "@hifuku/phylo/newick.js";
import { pyStrip } from "@hifuku/phylo/text.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/newick.json", import.meta.url), "utf8"));

/** A length as the fixture holds it. @param {number} x */
const length = (x) => (Number.isNaN(x) ? null : Number.isFinite(x) ? x : x > 0 ? "Infinity" : "-Infinity");

test("pyStrip removes the code points that Python's str.strip removes", () => {
  for (let cp = 0; cp <= 0x10ffff; cp++) {
    if (cp >= 0xd800 && cp <= 0xdfff) continue;
    const c = String.fromCodePoint(cp);
    expect(pyStrip(`${c}x${c}`) === "x", `U+${cp.toString(16)}`).toBe(F.python_whitespace.includes(cp));
  }
});

describe("readNewick is tree_io.read_tree", () => {
  for (const [k, c] of F.cases.entries()) {
    test(`case ${k}: ${JSON.stringify(c.text).slice(0, 50)}`, () => {
      if (c.error) {
        expect(() => readNewick(c.text)).toThrow();
        return;
      }
      const { tree, labels, hadPolytomy } = readNewick(c.text);
      expect(labels).toEqual(c.labels);
      expect(tree.names).toEqual(c.labels.slice(0, c.n_leaves));
      expect([tree.nLeaves, tree.nNodes]).toEqual([c.n_leaves, c.n_nodes]);
      expect(tree.parent).toEqual(c.parent);
      expect(tree.left).toEqual(c.left_child);
      expect(tree.right).toEqual(c.right_child);
      expect(tree.edge.map(length)).toEqual(c.edge_len);
      expect(hadPolytomy).toBe(c.had_polytomy);
    });
  }
});
