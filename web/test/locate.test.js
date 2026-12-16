// Where the page places a tree on a chart against archive.locate_tree, bit
// for bit: each exported gene's neighbor-joining tree, as built from the
// FASTA texts, as it is and with every branch length times 1.1, on chart 0.
// Python's values are the fixture host_math.json.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { readNewick } from "@hifuku/phylo/newick.js";
import { locateTree } from "../../docs/app/chart.js";
import { geneTree, prepareFramework } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/host_math.json");

for (const [dataset, D] of Object.entries(F.datasets)) {
  /** @type {any} */
  const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
  describe(`${dataset}: a tree's place is locate_tree's`, () => {
    const prepared = prepareFramework(fw);
    for (const c of /** @type {any[]} */ (D.located)) {
      test(`${c.gene}, lengths times ${c.scale}`, () => {
        const tree = geneTree(fw, c.gene);
        tree.edge = tree.edge.map((x) => x * c.scale);
        const place = locateTree(tree, prepared.anchors, prepared.chart.vertices, prepared.metric);
        if ("error" in place) throw new Error(place.error);
        expect(Object.is(place.lambda[0], c.lambda[0]), `lambda1 ${place.lambda[0]} ${c.lambda[0]}`).toBe(true);
        expect(Object.is(place.lambda[1], c.lambda[1]), `lambda2 ${place.lambda[1]} ${c.lambda[1]}`).toBe(true);
        expect(Object.is(place.z, c.z), `z ${place.z} ${c.z}`).toBe(true);
      });
    }
  });
}

test("a tree with a taxon outside the alignments has no place, and says why", () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const { anchors, chart, metric } = prepareFramework(fw);
  const { tree } = readNewick("((T01:0.1,T02:0.1):0.1,(T03:0.1,Stranger:0.1):0.1,T04:0.1);");
  const place = locateTree(tree, anchors, chart.vertices, metric);
  expect("error" in place && place.error).toMatch(/Stranger/);
});
