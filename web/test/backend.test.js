import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { buildSetup, chooseWalkers } from "../../docs/app/gpu/setup.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

async function opened(gene = "geneB") {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === gene);
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  return { b: await Backend.open(device, kernels, arithmetic, fw, task), task, device };
}

test("a setup whose buffers the device cannot make is refused with the reason", async () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = structuredClone(fw.tasks.find((/** @type {any} */ t) => t.gene === "geneB"));
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  // The walkers' partials, at the largest buffer per walker: far past what
  // the device holds.
  const partials = task.inputs.walk_buffers.find((/** @type {any} */ b) => b[0] === "walk_partials");
  partials[1] = device.limits.maxBufferSize;
  await expect(Backend.open(device, kernels, arithmetic, fw, task)).rejects.toThrow(/could not be set up/);
  device.destroy();
});

/**
 * The device, with the out-of-memory error scopes whose turn fail(k) names
 * (k counts them from 1) reporting an error.
 * @param {GPUDevice} device
 * @param {(k: number) => boolean} fail
 */
function tight(device, fail) {
  /** @type {string[]} */
  const scopes = [];
  let k = 0;
  return /** @type {GPUDevice} */ (new Proxy(device, {
    get(target, key) {
      if (key === "pushErrorScope") {
        return (/** @type {GPUErrorFilter} */ filter) => {
          scopes.push(filter);
          target.pushErrorScope(filter);
        };
      }
      if (key === "popErrorScope") {
        return async () => {
          const real = await target.popErrorScope();
          if (scopes.pop() === "out-of-memory" && fail(++k)) {
            return { message: "out of memory (simulated)" };
          }
          return real;
        };
      }
      const value = Reflect.get(target, key, target);
      return typeof value === "function" ? value.bind(target) : value;
    },
  }));
}

/** The synthetic example's gene B, on a device of this machine. */
async function geneB() {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === "geneB");
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  const limits = { storage: device.limits.maxStorageBufferBindingSize,
                   workgroups: device.limits.maxComputeWorkgroupsPerDimension };
  return { fw, task, device, arithmetic, kernels, limits };
}

test("on an out-of-memory error of the walkers' buffers the walker count halves", async () => {
  const { fw, task, device, arithmetic, kernels, limits } = await geneB();
  const first = chooseWalkers(fw, task, limits);
  // The probe of the walkers' buffers fails twice; the setup then fits.
  const b = await Backend.open(tight(device, (k) => k <= 2), kernels, arithmetic, fw, task);
  expect(b.task.M).toBe(Math.floor(Math.floor(first / 2) / 2));
  expect((await b.readStats()).nKeys).toBe(task.seed.niches.length);
  b.release();
  device.destroy();
});

test("on an out-of-memory error of the setup the pool's capacity halves", async () => {
  const { fw, task, device, arithmetic, kernels, limits } = await geneB();
  const first = chooseWalkers(fw, task, limits);
  const full = buildSetup(fw, task, { M: first, limits }).capacity;
  // The probe passes, and the first setup fails.
  const b = await Backend.open(tight(device, (k) => k === 2), kernels, arithmetic, fw, task);
  expect(b.task.M).toBe(first);
  expect(b.task.pool.capacity).toBe(Math.floor(full / 2));
  expect((await b.readStats()).nKeys).toBe(task.seed.niches.length);
  b.release();
  device.destroy();
});

test("a stated walker count is kept, and a setup that never fits is refused", async () => {
  const { fw, task, device, arithmetic, kernels } = await geneB();
  // Every setup fails: the capacity halves down to the seeds, and then the
  // setup is refused, with the stated walker count kept throughout.
  await expect(Backend.open(tight(device, () => true), kernels, arithmetic, fw, task, { M: 64 }))
    .rejects.toThrow(/could not be set up/);
  device.destroy();
});

test("the seeded backend reads back the seed", async () => {
  const { b, task, device } = await opened();
  const stats = await b.readStats();
  expect(stats.nKeys).toBe(task.seed.niches.length);
  expect(Array.from(await b.readKeys(0))).toEqual([...task.seed.niches].sort((x, y) => x - y));
  b.release();
  device.destroy();
});

test("after a batch, keys come sorted and every elite unpacks to a tree", async () => {
  const { b, task, device } = await opened();
  const keys = await b.readKeys(0);
  await b.submitBatch(keys, task.per_checkpoint, -Infinity);
  const stats = await b.readStats();
  expect(stats.nKeys).toBeGreaterThan(keys.length);
  const fresh = await b.readKeys(keys.length);
  expect(Array.from(fresh)).toEqual(Array.from(fresh).sort((x, y) => x - y));
  const map = await b.readMap();
  expect(map.values.filter((v) => !Number.isNaN(v)).length).toBe(stats.nKeys);
  const done = await b.finalize();
  expect(done.elites.length).toBe(stats.nKeys);
  for (const e of done.elites) expect(e.newick.endsWith(";")).toBe(true);
  const first = done.elites[0];
  expect(await b.readTree(first.i, first.j)).toBe(first.newick);
  b.release();
  device.destroy();
});
