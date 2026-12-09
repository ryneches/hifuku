// The golden-path test of the device inputs: from a task's device inputs and
// its walker count, the page builds the setup that Python recorded for it,
// operation for operation, and the kernels that Python wrote, character for
// character.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { buildSetup, chooseWalkers, fittedParams, kernelSource } from "../../docs/app/gpu/setup.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const VARIANTS = ["fast-fma", "fast-split", "int-split"];

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  describe(dataset, () => {
    const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
    const limits = fw.constants.export_limits;

    for (const task of fw.tasks) {
      test(`${task.gene}: the walker count is the fit's, and grows with the binding`, () => {
        expect(chooseWalkers(fw, task, limits)).toBe(task.M);
        const wide = chooseWalkers(fw, task, { ...limits, storage: 16 * limits.storage });
        expect(wide).toBeGreaterThanOrEqual(Math.min(fw.constants.archive_walk_m, 16 * task.M));
        expect(wide).toBeLessThanOrEqual(fw.constants.archive_walk_m);
      });

      test(`${task.gene}: the fitted parameters are Python's`, () => {
        expect(fittedParams(task.inputs.requested, task.M, fw.constants)).toEqual(task.params);
      });

      test(`${task.gene}: the built setup is the recorded setup`, () => {
        const built = buildSetup(fw, task, { M: task.M, limits });
        expect(built.ops.length).toBe(task.setup.length);
        built.ops.forEach((op, i) => expect(op, `op ${i}`).toEqual(task.setup[i]));
      });

      test(`${task.gene}: every kernel from its template is Python's`, () => {
        const built = buildSetup(fw, task, { M: task.M, limits });
        for (const variant of VARIANTS) {
          const k = read(`../../docs/app/data/examples/${dataset}/kernels-${variant}.json`);
          const templates = k.templates[task.gene];
          for (const [role, digest] of Object.entries(k.roles[task.gene])) {
            const made = kernelSource(k.sources[templates[role]], built.layout);
            expect(made, `${variant} ${role}`).toBe(k.sources[/** @type {string} */ (digest)]);
          }
        }
      });
    }
  });
}
