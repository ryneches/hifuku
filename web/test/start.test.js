// The golden path of checkpoint 3 (PLAN_JS_GOLDEN_PATH.md): from the FASTA
// texts that the framework export carries, and nothing Python built from
// them, the page's parsed data of every task equals Python's, bit for bit.
// That is the alignment's labels, patterns and weights; the start tree; the
// chart's anchor trees; the extent of the device grid; and the niche side,
// which the run asks for as "auto".  Python's values are the fixture
// host_math.json, from the helpers that DeviceBackend.prepare and
// driver._resolve_cell call.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { frameworkModel } from "@hifuku/phylo/models.js";
import { frameworkTaxa, parseTask, prepareFramework } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/host_math.json");

/** A tree as its record holds it, NaN lengths as null. @param {import("@hifuku/phylo/tree.js").Tree} t */
const record = (t) => ({
  n_leaves: t.nLeaves, n_nodes: t.nNodes, names: t.names, parent: t.parent,
  left_child: t.left, right_child: t.right, edge_len: t.edge.map((x) => (Number.isNaN(x) ? null : x)),
});

/** Bit-for-bit equality of two tree records: Object.is on every length. @param {any} a @param {any} b */
function sameTree(a, b) {
  const { edge_len: ea, ...ra } = a;
  const { edge_len: eb, ...rb } = b;
  expect(ra).toEqual(rb);
  expect(ea.length).toBe(eb.length);
  expect(ea.every((/** @type {any} */ x, /** @type {number} */ k) => Object.is(x, eb[k])), "lengths, bit for bit")
    .toBe(true);
}

for (const [dataset, D] of Object.entries(F.datasets)) {
  /** @type {any} */
  const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);

  describe(`${dataset}: the page's parsed data is Python's, from the FASTA texts`, () => {
    test("the export carries no tree, pattern, model parameter, taxon order or vertex that Python built", () => {
      expect(fw.anchors).toBeUndefined();
      expect(fw.anchor_trees).toBeUndefined();
      expect(fw.taxa).toBeUndefined();
      expect(fw.chart.vertices).toBeUndefined();
      for (const task of fw.tasks) {
        expect(task.parsed).toBeUndefined();
        expect(task.inputs.model_params).toBeUndefined();
      }
    });

    test("the taxa, in the order of the taxon table, are Python's", () => {
      expect(frameworkTaxa(fw)).toEqual(D.taxa);
    });

    test("the chart's distances, B_frac, vertices and quality are Python's, bit for bit", () => {
      const geometry = prepareFramework(fw).chart;
      /** @param {any} a @param {any} b */
      const same = (a, b) => a.flat().every((/** @type {number} */ x, /** @type {number} */ k) =>
        Object.is(x, b.flat()[k]));
      expect(same(geometry.dist, D.chart.dist), "distances").toBe(true);
      expect(same(geometry.qual, D.chart.qual), "B_frac").toBe(true);
      expect(same(geometry.vertices, D.chart.vertices), "vertices").toBe(true);
      expect(Object.is(geometry.Q, D.chart.Q), `Q ${geometry.Q} against ${D.chart.Q}`).toBe(true);
    });

    test(`the model read from the label "${fw.model}" is every task's`, () => {
      const model = frameworkModel(fw.model);
      for (const T of Object.values(D.tasks)) {
        expect(model.exchangeabilities).toEqual(/** @type {any} */ (T).model_params.exchangeabilities);
        expect(model.freqs).toEqual(/** @type {any} */ (T).model_params.freqs);
      }
    });

    for (const task of fw.tasks) {
      test(task.gene, () => {
        /** @type {any} */
        const T = D.tasks[task.gene];
        const parsed = parseTask(fw, task);
        // The alignment.
        const a = parsed.alignment;
        expect(a.labels).toEqual(T.parsed.alignment.labels);
        expect(a.nPatterns).toBe(T.parsed.alignment.n_patterns);
        expect(Buffer.from(a.patterns).toString("base64")).toBe(T.parsed.alignment.patterns);
        expect(Array.from(a.weights)).toEqual(T.parsed.alignment.weights);
        // The start tree and the anchors.
        expect(parsed.startTrees.length).toBe(T.parsed.start_trees.length);
        parsed.startTrees.forEach((t, k) => sameTree(record(t), T.parsed.start_trees[k]));
        D.anchors.forEach((/** @type {string} */ name, /** @type {number} */ k) =>
          sameTree(record(parsed.anchors[k]), D.anchor_trees[name]));
        // The grid.
        expect(task.inputs.requested.cell).toBe("auto");
        expect(Object.is(parsed.extent, T.parsed.extent), `extent ${parsed.extent}`).toBe(true);
        expect(Object.is(parsed.cell, T.cell), `cell ${parsed.cell} against ${T.cell}`).toBe(true);
      });
    }
  });
}
