// The page's setup against Python's: from a task's device inputs and
// its walker count, the page builds the setup that Python recorded for it,
// operation for operation, and the kernels that Python made, digest for
// digest.  What Python made is the fixture setup.json, which web_export.py
// writes beside the export.
import { describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { buildSetup, chooseWalkers, fittedParams, kernelSource, variationBudget }
  from "../../docs/app/gpu/setup.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** @param {string} text */
const sha = (text) => createHash("sha256").update(text).digest("hex");

const VARIANTS = ["fast-fma", "fast-split", "int-split"];
const RECORDED = read("../fixtures/setup.json");

test("the fitted parameters and the budget are Python's, over every field the fit reads", () => {
  const { constants } = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const { cases } = read("../fixtures/params.json");
  expect(cases.length).toBeGreaterThan(100);
  for (const c of cases) {
    const fitted = fittedParams(c.requested, c.n, constants);
    expect(fitted, JSON.stringify(c.requested)).toEqual(c.fitted);
    expect(variationBudget(fitted)).toBe(c.variation_budget);
  }
});

describe("a setup that cannot be built as asked is refused", () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const limits = fw.constants.export_limits;
  const task = () => structuredClone(fw.tasks[0]);

  test("a walker count other than the one the parameters state", () => {
    const t = task();
    t.inputs.requested.n_walkers = 64;
    expect(() => buildSetup(fw, t, { M: 32, limits })).toThrow(/state 64 walkers/);
    expect(buildSetup(fw, t, { M: 64, limits }).M).toBe(64);
  });

  test("start states and a seed placement of different counts", () => {
    const t = task();
    t.seed.niches = [...t.seed.niches, t.seed.niches[0]];
    expect(() => buildSetup(fw, t, { M: 64, limits })).toThrow(/seed/);
  });

  test("a generator seed past the integers a double holds exactly", () => {
    const t = task();
    t.inputs.rng_seed = 2 ** 60;
    expect(() => buildSetup(fw, t, { M: 64, limits })).toThrow(/seed/);
  });
});

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  describe(dataset, () => {
    const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
    const limits = fw.constants.export_limits;

    for (const task of fw.tasks) {
      const made = RECORDED[dataset][task.gene];

      test(`${task.gene}: the walker count is the fit's, and grows with the binding`, () => {
        expect(chooseWalkers(fw, task, limits)).toBe(made.M);
        const wide = chooseWalkers(fw, task, { ...limits, storage: 16 * limits.storage });
        expect(wide).toBeGreaterThanOrEqual(Math.min(fw.constants.archive_walk_m, 16 * made.M));
        expect(wide).toBeLessThanOrEqual(fw.constants.archive_walk_m);
      });

      test(`${task.gene}: the fitted parameters are Python's`, () => {
        expect(fittedParams(task.inputs.requested, made.M, fw.constants)).toEqual(task.params);
      });

      test(`${task.gene}: the built setup is the recorded setup`, () => {
        const built = buildSetup(fw, task, { M: made.M, limits });
        expect(built.ops.length).toBe(made.setup.length);
        built.ops.forEach((op, i) => expect(op, `op ${i}`).toEqual(made.setup[i]));
      });

      test(`${task.gene}: every kernel from its template is Python's`, () => {
        const built = buildSetup(fw, task, { M: made.M, limits });
        for (const variant of VARIANTS) {
          const k = read(`../../docs/app/data/examples/${dataset}/kernels-${variant}.json`);
          const templates = k.templates[task.gene];
          for (const [role, digest] of Object.entries(made.kernels[variant])) {
            const source = kernelSource(k.sources[templates[role]], built.layout);
            expect(sha(source), `${variant} ${role}`).toBe(digest);
          }
        }
      });
    }
  });
}
