// A task made in the page (inputs.js, buildTask) against the task that
// scripts/web_export.py prepare_task made in Python, field by field, for
// every exported task of both datasets.  The task digest is checked apart.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { buildTask } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  /** @type {any} */
  const framework = read(`../../docs/app/data/examples/${dataset}/framework.json`);
  describe(`${dataset}: the page makes each task as Python made it`, () => {
    for (const want of framework.tasks) {
      test(want.gene, () => {
        /** @type {Record<string, any>} */
        const got = buildTask(framework, want.gene, want.inputs.requested);
        for (const field of ["gene", "chart", "K", "asks_for_a_halt", "n_sites", "n_nodes", "n_leaves",
          "canon", "pool", "walk", "host_rng"]) {
          expect(got[field], field).toEqual(want[field]);
        }
        expect(got.inputs).toEqual(want.inputs);
      });
    }
  });
}
