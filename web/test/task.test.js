// A task made in the page (inputs.js, makeTask) against the task that
// scripts/web_export.py prepare_task made in Python, field by field, for
// every gene of both datasets.  Python's tasks are in the fixture
// setup.json.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { makeTask, makeTasks } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
const RECORDED = read("../fixtures/setup.json");

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  /** @type {any} */
  const framework = read(`../../docs/app/data/examples/${dataset}/framework.json`);
  describe(`${dataset}: the page makes each task as Python made it`, () => {
    test("a task for every gene, in the order of the alignments", async () => {
      const tasks = await makeTasks(framework);
      expect(tasks.map((t) => t.gene)).toEqual(Object.keys(RECORDED[dataset]));
    });
    for (const [gene, made] of Object.entries(RECORDED[dataset])) {
      test(gene, async () => {
        const want = /** @type {any} */ (made).task;
        /** @type {Record<string, any>} */
        const got = await makeTask(framework, gene);
        expect(Object.keys(got).sort()).toEqual(Object.keys(want).sort());
        for (const field of Object.keys(want)) expect(got[field], field).toEqual(want[field]);
      });
    }
  });
}

test("a gene the framework does not have is refused", () => {
  const framework = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  expect(() => makeTask(framework, "geneZ")).toThrow(/no gene geneZ/);
});
