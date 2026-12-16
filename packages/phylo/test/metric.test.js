// branchScore against hifuku.metric.branch_score.BranchScoreMetric, from the
// fixture that scripts/phylo_conformance.py writes, bit for bit.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { branchScore, sharedTaxa } from "@hifuku/phylo/metric.js";
import { readNewick } from "@hifuku/phylo/newick.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/metric.json", import.meta.url), "utf8"));
const globalIndex = new Map(F.taxa.map((/** @type {string} */ name, /** @type {number} */ i) => [name, i]));
const options = { w: F.w, snap: F.snap, minShared: F.min_shared, globalIndex };

describe("branchScore is BranchScoreMetric", () => {
  for (const [k, c] of F.cases.entries()) {
    test(`pair ${k} (${c.shared} shared taxa)`, () => {
      const t1 = readNewick(c.a).tree;
      const t2 = readNewick(c.b).tree;
      expect(sharedTaxa(t1, t2)).toBe(c.shared);
      const [d, quality] = branchScore(t1, t2, options);
      if (c.d === null) expect(d).toBeNaN();
      else expect(Object.is(d, c.d), `d ${d} against ${c.d}`).toBe(true);
      expect(Object.is(quality, c.quality), `quality ${quality} against ${c.quality}`).toBe(true);
    });
  }
});
