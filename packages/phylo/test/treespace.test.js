// splitCoordinates, minimumSpanningTree and mstExtension against
// hifuku.ordination.split_coordinates and hifuku.fidelity, from the fixture
// that scripts/phylo_conformance.py writes.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { readNewick } from "@hifuku/phylo/newick.js";
import { minimumSpanningTree, mstExtension, splitCoordinates } from "@hifuku/phylo/treespace.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/treespace.json", import.meta.url), "utf8"));
const globalIndex = new Map(F.taxa.map((/** @type {string} */ name, /** @type {number} */ i) => [name, i]));

describe("tree space matches ordination and fidelity", () => {
  for (const [k, c] of F.cases.entries()) {
    test(`cloud ${k}: ${c.trees.length} trees, w = ${c.w}`, () => {
      const trees = c.trees.map((/** @type {string} */ t) => readNewick(t).tree);
      const { coords, width } = splitCoordinates(trees, c.w, globalIndex);
      expect(width).toBe(c.width);
      // The norm of each row adds its lengths in another order than Python
      // does, so a coordinate can differ in its last bits.
      coords.forEach((x, i) => expect(Math.abs(x - c.coords[i])).toBeLessThanOrEqual(1e-15 + 1e-13 * Math.abs(c.coords[i])));
      const edges = Array.from(minimumSpanningTree(c.coords, c.width));
      if (edges.some((v, i) => v !== c.edges[i])) {
        // With w = 1 every distance is a multiple of one indicator scale, so
        // ties are exact, and the order of a sum decides between them.  The
        // two trees are then both minimal: of one length, over every point.
        const length = (/** @type {number[]} */ e) => {
          let total = 0;
          for (let i = 0; i < e.length; i += 2) {
            let d = 0;
            for (let j = 0; j < c.width; j++) d += (c.coords[e[i] * c.width + j] - c.coords[e[i + 1] * c.width + j]) ** 2;
            total += Math.sqrt(d);
          }
          return total;
        };
        expect(c.w).toBe(1);
        expect(new Set(edges).size).toBe(c.trees.length);
        expect(Math.abs(length(edges) - length(c.edges))).toBeLessThanOrEqual(1e-12 * length(c.edges));
      }
      const extension = mstExtension(Int32Array.from(c.edges), c.xy);
      expect(Math.abs(extension - c.extension)).toBeLessThanOrEqual(1e-12 * c.extension);
    });
  }
});

test("trees on different taxa are refused", () => {
  const a = readNewick("((s0:1,s1:1):1,(s2:1,s3:1):1);").tree;
  const b = readNewick("((s0:1,s1:1):1,(s2:1,s4:1):1);").tree;
  const index = new Map(["s0", "s1", "s2", "s3", "s4"].map((name, i) => [name, i]));
  expect(() => splitCoordinates([a, b], 0.5, index)).toThrow(/same taxa/);
});

test("fewer than two points have no edges and no extension factor", () => {
  expect(minimumSpanningTree(new Float64Array(3), 3).length).toBe(0);
  expect(mstExtension(new Int32Array(0), [0.5, 0.5])).toBeNaN();
});
