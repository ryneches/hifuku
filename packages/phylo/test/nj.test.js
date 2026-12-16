// treeDistances, njTree and restrictTree against hifuku.nj and tree_io,
// from the fixture that scripts/phylo_conformance.py writes.  Lengths and
// distances are compared bit for bit, the sign of zero included.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { readAlignment } from "@hifuku/phylo/alignment.js";
import { treeDistances } from "@hifuku/phylo/distance.js";
import { njTree, pyCompare } from "@hifuku/phylo/nj.js";
import { readNewick } from "@hifuku/phylo/newick.js";
import { restrictTree } from "@hifuku/phylo/tree.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/nj.json", import.meta.url), "utf8"));

/** A length as the fixture holds it. @param {number} x */
const length = (x) => (Number.isNaN(x) ? null : Number.isFinite(x) ? x : x > 0 ? "Infinity" : "-Infinity");

/** Bit-for-bit equality of two numbers: Object.is tells -0 from 0. */
const same = (/** @type {any} */ a, /** @type {any} */ b) => Object.is(a, b);

/** @param {import("@hifuku/phylo/tree.js").Tree} t @param {any} c */
function expectTree(t, c) {
  expect([t.nLeaves, t.nNodes]).toEqual([c.n_leaves, c.n_nodes]);
  expect(t.names).toEqual(c.names);
  expect(t.parent).toEqual(c.parent);
  expect(t.left).toEqual(c.left_child);
  expect(t.right).toEqual(c.right_child);
  const lengths = t.edge.map(length);
  expect(lengths.every((x, k) => same(x, c.edge_len[k])), "edge lengths, bit for bit").toBe(true);
}

test("pyCompare orders by code point, as Python orders str", () => {
  // U+FF61 is above U+D835, the high surrogate of U+1D49C, in UTF-16 order only.
  expect(pyCompare("｡", "\u{1d49c}")).toBeLessThan(0);
  expect("｡" < "\u{1d49c}").toBe(false);
  expect(pyCompare("a", "ab")).toBeLessThan(0);
  expect(pyCompare("b", "b")).toBe(0);
});

describe("treeDistances and njTree are nj.tree_distances and nj.nj_tree", () => {
  for (const [k, c] of F.cases.entries()) {
    test(`case ${k} (min_occupancy ${c.min_occupancy})`, () => {
      const aln = readAlignment(c.text);
      const { d, labels } = treeDistances(aln, c.min_occupancy, F.saturated_dist);
      expect(labels).toEqual(c.labels);
      const bits = d.every((row, i) => Array.from(row).every((v, j) => same(v, c.d[i][j])));
      expect(bits, "distances, bit for bit").toBe(true);
      if (c.error) {
        expect(() => njTree(aln, { minOccupancy: c.min_occupancy, cap: F.saturated_dist })).toThrow();
        return;
      }
      expectTree(njTree(aln, { minOccupancy: c.min_occupancy, cap: F.saturated_dist }), c.tree);
    });
  }
});

describe("restrictTree is HifukuTree.restrict", () => {
  for (const [k, c] of F.restrict.entries()) {
    test(`restriction ${k}`, () => {
      const { tree } = readNewick(c.text);
      if (c.error) {
        expect(() => restrictTree(tree, new Set(c.keep))).toThrow();
        return;
      }
      expectTree(restrictTree(tree, new Set(c.keep)), c);
    });
  }
});
