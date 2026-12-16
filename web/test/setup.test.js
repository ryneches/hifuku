// The page's setup against Python's: from a task's parsed data and its
// walker count, the page computes the device inputs and builds the setup
// that Python recorded for it, operation for operation, and the kernels that
// Python made, digest for digest.  What Python made is the fixture
// setup.json, which web_export.py writes beside the export.
import { describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { buildSetup, chooseWalkers, fittedParams, kernelSource, variationBudget }
  from "../../docs/app/gpu/setup.js";
import { kernelConstants } from "../../docs/app/gpu/constants.js";
import { completeTask, makeTasks } from "../../docs/app/inputs.js";
import { toBase64Words } from "../../docs/app/numeric.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** @param {string} text */
const sha = (text) => createHash("sha256").update(text).digest("hex");

/**
 * An op of a built setup in the form web_export.py records: data as base64.
 * @param {any} op
 */
function recordedForm(op) {
  /** @param {any} data */
  const text = (data) => (data instanceof Uint32Array ? toBase64Words(data) : data);
  if (op.op === "write") return { ...op, data: text(op.data) };
  if (op.op === "run") {
    return { ...op, steps: op.steps.map((/** @type {any} */ s) => ({ ...s,
      bindings: s.bindings.map((/** @type {any} */ b) =>
        (typeof b === "string" ? b : { data: text(b.data) })) })) };
  }
  return op;
}

const VARIANTS = ["fast-fma", "fast-split", "int-split"];
const RECORDED = read("../fixtures/setup.json");
/** Each example's framework, and the tasks the page makes for it. */
const EXAMPLES = Object.fromEntries(await Promise.all(["synthetic_2d", "ncldv_markers"].map(async (dataset) => {
  const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
  return [dataset, { fw, tasks: await makeTasks(fw) }];
})));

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
  const { fw, tasks } = EXAMPLES.synthetic_2d;
  const limits = fw.constants.export_limits;
  const task = () => structuredClone(tasks[0]);

  test("a walker count other than the one the parameters state", () => {
    const t = task();
    t.inputs.requested.n_walkers = 64;
    expect(() => buildSetup(fw, t, { M: 32, limits })).toThrow(/state 64 walkers/);
    expect(buildSetup(fw, t, { M: 64, limits }).M).toBe(64);
  });

  test("start states that are not a whole number of trees", () => {
    const t = completeTask(fw, task());
    t.inputs.start_state = new Uint32Array(4 * t.inputs.sizes.n_nodes + 1);
    expect(() => buildSetup(fw, t, { M: 64, limits })).toThrow(/whole number of states/);
  });

  test("more start trees than walkers go through the walkers in groups", () => {
    const t = completeTask(fw, task());
    const one = t.inputs.start_state;
    const three = new Uint32Array(3 * one.length);
    for (let i = 0; i < 3; i++) three.set(one, i * one.length);
    t.inputs.start_state = three;
    const built = buildSetup(fw, t, { M: 2, limits });
    expect(built.nSeeds).toBe(3);
    // Each group writes the walkers' states and runs the stages; the last
    // group holds one tree, which both walkers hold.
    const writes = built.ops.filter((op) => op.op === "write" && op.name === "walk_states");
    expect(writes.length).toBe(2);
    expect(writes[1].data).toEqual(new Uint32Array([...one, ...one]));
    const rows = built.ops.filter((op) => op.op === "run")
      .flatMap((op) => op.steps).filter((s) => s.role === "walk.write_state")
      .map((s) => Array.from(s.bindings.at(-1).data));
    expect(rows).toEqual([[2, 1, 0], [1, 1, 2]]);
  });

  test("a generator seed past the integers a double holds exactly", () => {
    const t = task();
    t.inputs.rng_seed = 2 ** 60;
    expect(() => buildSetup(fw, t, { M: 64, limits })).toThrow(/seed/);
  });
});

for (const dataset of ["synthetic_2d", "ncldv_markers"]) {
  describe(dataset, () => {
    const { fw, tasks } = EXAMPLES[dataset];
    const limits = fw.constants.export_limits;

    for (const task of tasks) {
      const made = RECORDED[dataset][task.gene];

      test(`${task.gene}: the walker count is the fit's, and grows with the binding`, () => {
        expect(chooseWalkers(fw, task, limits)).toBe(made.M);
        const wide = chooseWalkers(fw, task, { ...limits, storage: 16 * limits.storage });
        expect(wide).toBeGreaterThanOrEqual(Math.min(fw.constants.archive_walk_m, 16 * made.M));
        expect(wide).toBeLessThanOrEqual(fw.constants.archive_walk_m);
      });

      test(`${task.gene}: the fitted parameters are Python's`, () => {
        // The run asks for the niche side as "auto"; the completed task holds
        // the side the page settled, which the fit reads.
        const requested = completeTask(fw, task).inputs.requested;
        expect(fittedParams(requested, made.M, fw.constants)).toEqual(made.params);
      });

      test(`${task.gene}: the built setup is the recorded setup`, () => {
        const built = buildSetup(fw, task, { M: made.M, limits });
        expect(built.ops.length).toBe(made.setup.length);
        built.ops.forEach((op, i) => expect(recordedForm(op), `op ${i}`).toEqual(made.setup[i]));
      });

      test(`${task.gene}: the built setup holds its data as words, not text`, () => {
        const built = buildSetup(fw, task, { M: made.M, limits });
        for (const op of built.ops) {
          if (op.op === "write") expect(op.data).toBeInstanceOf(Uint32Array);
          if (op.op === "run") {
            for (const s of op.steps) {
              for (const b of s.bindings) if (typeof b !== "string") expect(b.data).toBeInstanceOf(Uint32Array);
            }
          }
        }
      });

      test(`${task.gene}: every kernel, from the one template and the page's constants, is Python's`, () => {
        const built = buildSetup(fw, task, { M: made.M, limits });
        const constants = kernelConstants(fw, built);
        for (const variant of VARIANTS) {
          const k = read(`../../docs/app/data/kernels-${variant}.json`);
          for (const [role, digest] of Object.entries(made.kernels[variant])) {
            const source = kernelSource(k.sources[k.templates[role]], constants(role));
            expect(sha(source), `${variant} ${role}`).toBe(digest);
          }
        }
      });
    }
  });
}
