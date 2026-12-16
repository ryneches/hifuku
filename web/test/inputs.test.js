// The page's device inputs against Python's, word for word, from the same
// parsed data: the niche grid, the start states, the peel inputs and the
// placement tables of every task of the exported datasets.  Python's values
// are in the fixture host_math.json, computed with the helpers that
// DeviceBackend.prepare and WgslWalk call.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { buildModel } from "@hifuku/phylo/models.js";
import { treeOf } from "@hifuku/phylo/tree.js";
import { deviceGrid, peelInputs, placementData, startState } from "../../docs/app/inputs.js";
import { toBase64Words } from "../../docs/app/numeric.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/host_math.json");

for (const [dataset, D] of Object.entries(F.datasets)) {
  describe(dataset, () => {
    const anchors = D.anchors.map((/** @type {string} */ a) => treeOf(D.anchor_trees[a]));
    for (const [gene, T] of Object.entries(D.tasks)) {
      const trees = T.parsed.start_trees.map(treeOf);

      test(`${gene}: the niche grid is Python's`, () => {
        expect(deviceGrid(T.cell, T.origin, T.parsed.extent)).toEqual(T.inputs.grid);
      });

      test(`${gene}: the start states are Python's`, () => {
        expect(toBase64Words(startState(trees))).toBe(T.inputs.start_state);
      });

      test(`${gene}: the peel inputs are Python's`, () => {
        const model = buildModel(T.model_params.exchangeabilities, T.model_params.freqs,
                                 F.jacobi_max_sweeps);
        const leaves = trees[0].names.slice(0, trees[0].nLeaves);
        // The fixture's alignment, its patterns as base64, in the form
        // readAlignment gives.
        const r = T.parsed.alignment;
        const alignment = { seqType: /** @type {"DNA"|"AA"} */ ("DNA"), labels: r.labels, nPatterns: r.n_patterns,
                            patterns: Uint8Array.from(Buffer.from(r.patterns, "base64")),
                            weights: Int32Array.from(r.weights), nSites: 0 };
        expect(toBase64Words(peelInputs(leaves, alignment, model.freqs))).toBe(T.inputs.peel_inputs);
      });

      test(`${gene}: the placement tables are Python's`, () => {
        expect(toBase64Words(placementData(trees[0], anchors, D.taxa))).toBe(T.inputs.place_data);
      });
    }

    // Every task holds the anchors' taxa, so the cases below are where the
    // anchors are restricted to fewer taxa than they hold.
    for (const c of D.restricted) {
      test(`placement tables for a walk tree with ${c.label}, which restricts the anchors`, () => {
        const walk = treeOf(c.walk);
        expect(walk.nLeaves).toBeLessThan(anchors[0].nLeaves);
        expect(toBase64Words(placementData(walk, anchors, D.taxa))).toBe(c.place_data);
      });
    }
  });
}
