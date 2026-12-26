import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend, fitWalkerCount } from "../../docs/app/backend.js";
import { buildSetup, chooseWalkers } from "../../docs/app/gpu/setup.js";
import { completeTask, makeTask } from "../../docs/app/inputs.js";
import { candidates, knee, STORAGE_KEY } from "../../docs/app/gpu/probe.js";
import { createSettings } from "../../docs/app/settings.js";
import { fakeClock } from "./fake-clock.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** Python's seed placement of gene B, which the page makes on the device. */
const SEED = read("../fixtures/setup.json").synthetic_2d.geneB.seed;

/**
 * A backend for a gene with a stated walker count: a probed count follows the
 * machine's speed, and the tests that use this are not about the probe.
 */
async function opened(gene = "geneB") {
  const fw = read("../fixtures/frameworks/synthetic_2d.json");
  const task = await makeTask(fw, gene);
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  return { b: await Backend.open(device, kernels, arithmetic, fw, task, { M: 64 }), task, device };
}

test("a setup whose buffers the device cannot make is refused with the reason", async () => {
  const fw = read("../fixtures/frameworks/synthetic_2d.json");
  const task = structuredClone(await makeTask(fw, "geneB"));
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  // The walkers' partials, at the largest buffer per walker: far past what
  // the device holds.
  const partials = task.inputs.walk_buffers.find((/** @type {any} */ b) => b[0] === "walk_partials");
  partials[1] = device.limits.maxBufferSize;
  await expect(Backend.open(device, kernels, arithmetic, fw, task, { M: 64 }))
    .rejects.toThrow(/could not be set up/);
  device.destroy();
});

/**
 * The device, with the out-of-memory error scopes whose turn fail(k) names
 * (k counts them from 1, as they are pushed) reporting an error.  With
 * invalidToo, a validation scope pushed inside a failing out-of-memory scope
 * reports an error as well, as on a real device, where every later use of a
 * buffer that could not be made is invalid.
 * @param {GPUDevice} device
 * @param {(k: number) => boolean} fail
 * @param {{invalidToo?: boolean}} [options]
 */
function tight(device, fail, { invalidToo = false } = {}) {
  /** @type {{filter: string, k: number}[]} */
  const scopes = [];
  let k = 0;
  return /** @type {GPUDevice} */ (new Proxy(device, {
    get(target, key) {
      if (key === "pushErrorScope") {
        return (/** @type {GPUErrorFilter} */ filter) => {
          scopes.push({ filter, k: filter === "out-of-memory" ? ++k : k });
          target.pushErrorScope(filter);
        };
      }
      if (key === "popErrorScope") {
        return async () => {
          const real = await target.popErrorScope();
          const scope = /** @type {{filter: string, k: number}} */ (scopes.pop());
          if (scope.filter === "out-of-memory" && fail(scope.k)) {
            return { message: "out of memory (simulated)" };
          }
          if (scope.filter === "validation" && invalidToo && scope.k > 0 && fail(scope.k)) {
            return { message: "invalid buffer (simulated)" };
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
  const fw = read("../fixtures/frameworks/synthetic_2d.json");
  const task = await makeTask(fw, "geneB");
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  const limits = { storage: device.limits.maxStorageBufferBindingSize,
                   workgroups: device.limits.maxComputeWorkgroupsPerDimension };
  return { fw, task, device, arithmetic, kernels, limits };
}

test("on an out-of-memory error of the walkers' buffers the walker count halves", async () => {
  const { fw, task, device, arithmetic, kernels, limits } = await geneB();
  const first = chooseWalkers(fw, task, limits);
  // The probe of the walkers' buffers fails twice; the setup then fits.  The
  // throughput probe is off, so the count is the memory fit's.
  const b = await Backend.open(tight(device, (k) => k <= 2), kernels, arithmetic, fw, task,
                               { probe: false });
  expect(b.task.M).toBe(Math.floor(Math.floor(first / 2) / 2));
  expect((await b.readStats()).nKeys).toBe(SEED.niches.length);
  b.release();
  device.destroy();
});

test("on an out-of-memory error of the setup the pool's capacity halves", async () => {
  const { fw, task, device, arithmetic, kernels, limits } = await geneB();
  const first = chooseWalkers(fw, task, limits);
  const full = buildSetup(fw, task, { M: first, limits }).capacity;
  // The probe passes, and the first setup fails, with the validation errors
  // that follow from a buffer that could not be made.
  const b = await Backend.open(tight(device, (k) => k === 2, { invalidToo: true }),
                               kernels, arithmetic, fw, task, { probe: false });
  expect(b.task.M).toBe(first);
  expect(b.task.pool.capacity).toBe(Math.floor(full / 2));
  expect((await b.readStats()).nKeys).toBe(SEED.niches.length);
  b.release();
  device.destroy();
});

test("the throughput probe keeps the knee of the rates it is given, within the bound", async () => {
  const { fw, task, device, arithmetic, kernels, limits } = await geneB();
  const C = fw.constants;
  const bound = chooseWalkers(fw, task, limits);
  // Rates that rise to 128 walkers and are flat beyond, given in place of
  // timed passes, so the count the probe keeps does not depend on the machine.
  const rate = async (/** @type {number} */ m) => 1000 * Math.min(m, 128);
  const asked = /** @type {number[]} */ ([]);
  const b = await Backend.open(device, kernels, arithmetic, fw, task, {
    storage: null, clock: fakeClock(), rate: async (m) => { asked.push(m); return rate(m); } });
  const counts = candidates(bound, C.walker_probe_smallest);
  /** @type {[number, number][]} */
  const pairs = await Promise.all(counts.map(async (m) => /** @type {[number, number]} */ ([m, await rate(m)])));
  const want = knee(new Map(pairs), C.walker_probe_fraction);
  expect(asked.sort((x, y) => x - y)).toEqual(counts);
  expect(b.task.M).toBe(want);
  expect(b.fit?.source).toBe("probe");
  expect(b.fit?.probeSeconds).toBe(0);
  expect((await b.readStats()).nKeys).toBe(SEED.niches.length);
  b.release();
  device.destroy();
});

test("a cached measurement gives cached true and runs no passes, and the first open finds it", async () => {
  const { fw, task: exported, device, arithmetic, kernels } = await geneB();
  const task = completeTask(fw, exported);
  /** The browser's storage, in memory: the settings store writes to it only with consent. */
  const items = new Map();
  const browser = /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, String(v)); },
    removeItem: (/** @type {string} */ k) => { items.delete(k); },
  }));
  const settings = createSettings(browser);
  const asked = /** @type {number[]} */ ([]);
  const rate = async (/** @type {number} */ m) => { asked.push(m); return 1000 * Math.min(m, 128); };
  const options = { storage: settings.storage, clock: fakeClock(), rate };
  const measured = await fitWalkerCount(device, kernels, arithmetic, fw, task, options);
  expect(asked.length).toBeGreaterThan(1);
  expect(measured.cached).toBe(false);
  // Before consent, the result stays in memory for the visit.
  expect(items.size).toBe(0);
  asked.length = 0;
  const again = await fitWalkerCount(device, kernels, arithmetic, fw, task, options);
  expect(asked).toEqual([]);
  expect(again).toMatchObject({ walkers: measured.walkers, cached: true });
  // The first open of a survey of the gene probes no more.
  const b = await Backend.open(device, kernels, arithmetic, fw, exported, options);
  expect(asked).toEqual([]);
  expect(b.fit?.source).toBe("cache");
  expect(b.task.M).toBe(measured.walkers);
  b.release();
  settings.grant();
  expect(items.has(STORAGE_KEY)).toBe(true);
  device.destroy();
});

test("a stated walker count is not probed: its setup's capacity halves instead", async () => {
  const { fw, device, arithmetic, kernels, task: exported } = await geneB();
  const task = structuredClone(exported);
  task.inputs.requested.n_walkers = 64;
  // The first out-of-memory scope fails: it would be the probe's, had the
  // stated count been probed, and is the setup's.
  const b = await Backend.open(tight(device, (k) => k === 1), kernels, arithmetic, fw, task);
  expect(b.task.M).toBe(64);
  expect(b.task.params.n_walkers).toBe(64);
  b.release();
  device.destroy();
});

test("a setup that throws gives back its error scopes and its buffers", async () => {
  const { fw, task, device, arithmetic } = await geneB();
  const file = read(`../../docs/app/data/kernels-${arithmetic.name}.json`);
  const digest = file.templates["resident.fill"];
  file.sources[digest] += "\n// changed";
  await expect(Backend.open(device, new Kernels(file), arithmetic, fw, task, { M: 64 }))
    .rejects.toThrow(/digest/);
  // No scope is left open: a pop with none to pop is refused.
  await expect(device.popErrorScope()).rejects.toThrow();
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

test("the seeded backend reads back the seed that Python placed", async () => {
  const { b, device } = await opened();
  const stats = await b.readStats();
  expect(stats.nKeys).toBe(SEED.niches.length);
  expect(Array.from(await b.readKeys(0))).toEqual([...SEED.niches].sort((x, y) => x - y));
  b.release();
  device.destroy();
});

test("after a batch, keys come sorted and every elite unpacks to a tree", async () => {
  const { b, device } = await opened();
  const keys = await b.readKeys(0);
  await b.submitBatch(keys, b.task.per_checkpoint, -Infinity);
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
