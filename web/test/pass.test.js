import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

test("one pass from the seeded pool agrees with Python's", async () => {
  const F = read("../fixtures/pass.json");
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === F.gene);
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  // The walker count of Python's pass, which the comparison needs.
  const b = await Backend.open(device, kernels, arithmetic, fw, task, { M: F.M });
  const { resident: r, archive, walk } = b;
  expect(await archive.occupiedSlots()).toBe(task.seed.niches.length);
  await r.run(walk.passSteps(Int32Array.from(F.slots), Int32Array.from(F.parent_niches),
    -Infinity, -Infinity, Infinity));
  const got = await walk.candidates();
  let same = 0;
  got.niche.forEach((n, k) => { if (n === F.niche[k]) same++; });
  expect(same / got.niche.length).toBeGreaterThanOrEqual(0.99);
  got.fitness.forEach((f, k) => {
    if (got.niche[k] === F.niche[k]) {
      expect(Math.abs(f - F.fitness[k])).toBeLessThanOrEqual(1e-4 * Math.abs(F.fitness[k]));
    }
  });
  const counters = await archive.counters();
  expect(counters.best).toBeCloseTo(F.best, 3);
  r.release();
  device.destroy();
});

test("one pass at another walker count, from a setup the page builds, agrees with Python's", async () => {
  const F = read("../fixtures/pass_m96.json");
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === F.gene);
  expect(F.M).not.toBe(read("../fixtures/pass.json").M);
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  const b = await Backend.open(device, kernels, arithmetic, fw, task, { M: F.M });
  expect(b.task.M).toBe(F.M);
  expect(await b.archive.occupiedSlots()).toBe(task.seed.niches.length);
  await b.resident.run(b.walk.passSteps(Int32Array.from(F.slots), Int32Array.from(F.parent_niches),
    -Infinity, -Infinity, Infinity));
  const got = await b.walk.candidates();
  expect(got.niche.length).toBe(F.niche.length);
  let same = 0;
  got.niche.forEach((n, k) => { if (n === F.niche[k]) same++; });
  expect(same / got.niche.length).toBeGreaterThanOrEqual(0.99);
  got.fitness.forEach((f, k) => {
    if (got.niche[k] === F.niche[k]) {
      expect(Math.abs(f - F.fitness[k])).toBeLessThanOrEqual(1e-4 * Math.abs(F.fitness[k]));
    }
  });
  expect((await b.archive.counters()).best).toBeCloseTo(F.best, 3);
  b.release();
  device.destroy();
});
