// The quartet framework build in the page against `hifuku charts --metric
// quartet`: the scale constant k_F of the anchor trees.  Python's values, with
// the bound on two float64 readings of each, are the fixture
// quartet_build.json, which web_export.py writes.  The anchor trees are the
// neighbor-joining trees of the alignments of the example, as the page builds
// them.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { meanTotalLength, quartetColumns, sampleRows, scaleConstant } from "@hifuku/phylo/quartet.js";
import { geneTree } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/quartet_build.json");
/** @type {any} */
const fw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
const Q = fw.quartet;
const SALT = BigInt(Q.salt);
const globalIndex = new Map(F.taxa.map((/** @type {string} */ t, /** @type {number} */ i) => [t, i]));
const trees = F.labels.map((/** @type {string} */ label) => geneTree(fw, label));
const options = { n: Q.n, salt: SALT, xStar: Q.x_star, globalIndex };

/** The sample of a tree's own taxa. @param {any} tree */
const ownRows = (tree) =>
  sampleRows(tree.names.slice(0, tree.nLeaves).map((/** @type {string} */ t) => globalIndex.get(t)), Q.n, SALT);

describe("the scale constant", { timeout: 600000 }, () => {
  test("of the anchors is Python's k_F within its bound", () => {
    const k = scaleConstant(trees, options);
    expect(Math.abs(k - F.k.value)).toBeLessThanOrEqual(F.k.k_bound * F.k.value);
  });

  test("is built from each anchor's s and mean central length on its own sample", () => {
    trees.forEach((/** @type {any} */ tree, /** @type {number} */ i) => {
      const want = F.k.anchors[F.labels[i]];
      const rows = ownRows(tree);
      const { central, pendant } = quartetColumns(tree, rows, globalIndex);
      expect(rows.length).toBe(want.n);
      const s = meanTotalLength(central, pendant);
      const cBar = central.reduce((a, b) => a + b, 0) / central.length;
      expect(Math.abs(s - want.s)).toBeLessThanOrEqual(want.s_bound * want.s);
      expect(Math.abs(cBar - want.c_bar)).toBeLessThanOrEqual(want.c_bar_bound * want.c_bar);
    });
  });

  test("is refused, with the anchor named, when an anchor has no resolved quartet", () => {
    const star = { ...trees[1], edge: trees[1].edge.map((/** @type {number} */ e, /** @type {number} */ v) =>
      (v >= trees[1].nLeaves ? 0 : e)) };
    expect(() => scaleConstant([trees[0], star], { ...options, labels: ["a", "b"] }))
      .toThrow("anchor 'b' has no resolved quartet in its sample: every sampled central length is zero");
    expect(() => scaleConstant([star], options))
      .toThrow("anchor 0 has no resolved quartet in its sample: every sampled central length is zero");
  });

  test("is refused without an anchor", () => {
    expect(() => scaleConstant([], options)).toThrow("the scale constant needs at least one anchor tree");
  });
});
