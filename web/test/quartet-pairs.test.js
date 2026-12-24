// The quartet pair distances of a survey's elites against Python: the cloud
// sample, the host columns, and the device's d^2 of every pair.  What Python
// made is the fixture quartet_pairs.json, which web_export.py writes.
import { beforeAll, describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { chooseArithmetic, openDevice } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { DeviceLost, PAIR_ROLE, blockSize, pairSquaredDistances } from "../../docs/app/gpu/pairs.js";
import { prepareFramework } from "../../docs/app/inputs.js";
import { readNewick } from "@hifuku/phylo/newick.js";
import { cloudSample, pairColumns, rateTerm, sampleRows } from "@hifuku/phylo/quartet.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** @param {ArrayBufferView} a */
const sha = (a) => createHash("sha256").update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)).digest("hex");

const F = read("../fixtures/quartet_pairs.json");
/** @type {any} */
const fw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
const Q = fw.quartet;
const { globalIndex } = prepareFramework(fw);
const trees = F.newick.map((/** @type {string} */ t) => readNewick(t).tree);

/**
 * A tree of the given taxa, for the functions that read only the names.
 * @param {string[]} names
 * @returns {any}
 */
const named = (names) => ({ names, nLeaves: names.length });

describe("the cloud sample", () => {
  test("is Python's sample of the taxa that every elite holds", () => {
    const { rows, shared, leftOut } = cloudSample(trees, Q.n, BigInt(Q.salt), globalIndex, Q.min_taxa);
    expect(rows).toEqual(F.sample);
    expect(shared).toEqual(F.taxa_global);
    expect(leftOut).toBe(0);
  });

  test("of trees with different taxa is the sample of the taxa they share, and counts the others", () => {
    const taxa = F.taxa;
    const got = cloudSample([named(taxa.slice(0, -2)), named(taxa.slice(2))], Q.n, BigInt(Q.salt),
                            globalIndex, Q.min_taxa);
    const shared = taxa.slice(2, -2).map((/** @type {string} */ t) => globalIndex.get(t));
    expect(got.shared).toEqual(shared);
    expect(got.rows).toEqual(sampleRows(shared, Q.n, BigInt(Q.salt)));
    // Two taxa at each end are held by one tree only.
    expect(got.leftOut).toBe(4);
  });

  test("is refused below the floor of shared taxa, with the count and the floor", () => {
    const taxa = F.taxa.slice(0, Q.min_taxa + 1);
    const short = [named(taxa.slice(0, -1)), named(taxa.slice(1))];
    expect(() => cloudSample(short, Q.n, BigInt(Q.salt), globalIndex, Q.min_taxa))
      .toThrow(`the trees hold ${Q.min_taxa - 1} taxa in common, below the ${Q.min_taxa}`);
  });

  test("of no trees is empty", () => {
    expect(cloudSample([], Q.n, BigInt(Q.salt), globalIndex, Q.min_taxa))
      .toEqual({ rows: [], shared: [], leftOut: 0 });
  });
});

test("the columns are Python's pair_columns, bit for bit", () => {
  const { top, central, s } = pairColumns(trees, F.sample, globalIndex);
  expect(top.length).toBe(trees.length * F.sample.length);
  expect(sha(top)).toBe(F.columns.top_sha256);
  expect(sha(central)).toBe(F.columns.central_sha256);
  expect(Array.from(s)).toEqual(F.columns.s);
});

test("the pair kernel's workgroup is the framework's pair_threads", () => {
  const k = read("../../docs/app/data/kernels-fast-fma.json");
  const template = k.sources[k.templates[PAIR_ROLE]];
  expect(template).toContain(`const WORKGROUP: u32 = ${Q.pair_threads}u;`);
});

test("the block size is the most trees whose columns fit one binding", () => {
  expect(blockSize(1000, 8000 * 4 + 7)).toBe(4);
  expect(() => blockSize(1000, 7999)).toThrow(/8000 bytes, more than the 7999 bytes/);
});

test("fewer than two trees give no distance and no dispatch", async () => {
  const device = /** @type {any} */ (new Proxy({}, { get() { throw new Error("the device was used"); } }));
  const one = pairColumns(trees.slice(0, 1), F.sample, globalIndex);
  const got = await pairSquaredDistances(device, /** @type {any} */ (null), one, Q);
  expect(got.length).toBe(0);
});

describe("on the device", () => {
  /** @type {GPUDevice} */
  let device;
  /** @type {Kernels} */
  let kernels;
  const columns = pairColumns(trees, F.sample, globalIndex);
  const n = trees.length;
  const total = (n * (n - 1)) / 2;
  /** The columns of one tree, in bytes. */
  const perTree = 8 * F.sample.length;

  /**
   * The device with some of its properties replaced: its limits, or its
   * lost promise.
   * @param {Record<string, any>} over
   * @returns {GPUDevice}
   */
  const withProperties = (over) => /** @type {any} */ (new Proxy(device, {
    get(target, p) {
      if (p in over) return over[/** @type {string} */ (p)];
      const v = Reflect.get(target, p, target);
      return typeof v === "function" ? v.bind(target) : v;
    },
  }));
  /** The device with a binding limit of four trees' columns. */
  const smallBlocks = () => withProperties({ limits: {
    maxStorageBufferBindingSize: 4 * perTree, maxBufferSize: device.limits.maxBufferSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension } });

  beforeAll(async () => {
    ({ device } = await openDevice({ allowSoftware: true }));
    const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
    kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  });

  test("each d^2 is within the fixture's bound of numba's, in blocks of four trees too", async () => {
    /** @type {number[]} */
    const calls = [];
    const got = await pairSquaredDistances(device, kernels, columns, Q,
      { progress: (done, all) => { expect(all).toBe(total); calls.push(done); } });
    expect(got.length).toBe(total);
    let worst = 0;
    got.forEach((d2, p) => {
      const off = Math.abs(d2 - F.squared[p]);
      expect(off, `pair ${p}`).toBeLessThanOrEqual(F.bound[p]);
      worst = Math.max(worst, off / F.bound[p]);
    });
    expect(calls.at(-1)).toBe(total);
    console.log(`the device d^2 is within ${worst.toFixed(3)} of the bound of numba's`);
    // In blocks of four trees, many pairs cross two blocks; the values are
    // the same bits.
    const blocks = [];
    const inBlocks = await pairSquaredDistances(smallBlocks(), kernels, columns, Q,
      { progress: (done) => blocks.push(done) });
    expect(blocks.length).toBe(((n / 4) * (n / 4 + 1)) / 2);
    expect(Array.from(inBlocks)).toEqual(Array.from(got));
  });

  test("rho adds rho H^2 from the host to (1 - rho) times the shape term", async () => {
    const shape = await pairSquaredDistances(device, kernels, columns, { ...Q, rho: 0 });
    const rho = 0.25;
    const got = await pairSquaredDistances(device, kernels, columns, { ...Q, rho });
    const { s } = columns;
    for (let i = 0, p = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++, p++) {
        expect(got[p]).toBe((1 - rho) * shape[p] + rho * rateTerm(s[i], s[j]));
      }
    }
  });

  test("an abort after the first submit rejects with an AbortError, and the device stays usable", async () => {
    const control = new AbortController();
    let submits = 0;
    const stopped = pairSquaredDistances(smallBlocks(), kernels, columns, Q, {
      signal: control.signal,
      progress: () => { submits++; control.abort(); },
    });
    await expect(stopped).rejects.toMatchObject({ name: "AbortError" });
    expect(submits).toBe(1);
    const again = await pairSquaredDistances(device, kernels, columns, Q);
    again.forEach((d2, p) => expect(Math.abs(d2 - F.squared[p]), `pair ${p}`).toBeLessThanOrEqual(F.bound[p]));
  });

  test("a call with an aborted signal rejects before it compiles or uploads anything", async () => {
    const control = new AbortController();
    control.abort();
    const untouched = /** @type {any} */ (new Proxy({}, { get() { throw new Error("the device was used"); } }));
    const kernelsUnused = /** @type {any} */ (new Proxy({}, { get() { throw new Error("the kernels were used"); } }));
    await expect(pairSquaredDistances(untouched, kernelsUnused, columns, Q, { signal: control.signal }))
      .rejects.toMatchObject({ name: "AbortError" });
  });

  test("an abort after the last submit gives the full result", async () => {
    const control = new AbortController();
    const got = await pairSquaredDistances(device, kernels, columns, Q, {
      signal: control.signal,
      progress: (done, all) => { if (done === all) control.abort(); },
    });
    got.forEach((d2, p) => expect(Math.abs(d2 - F.squared[p]), `pair ${p}`).toBeLessThanOrEqual(F.bound[p]));
  });

  test("a device lost during the distances rejects with the loss and its reason", async () => {
    /** @type {(info: any) => void} */
    let lose = () => {};
    const lost = new Promise((resolve) => { lose = resolve; });
    const failing = withProperties({ lost, limits: smallBlocks().limits });
    const stopped = pairSquaredDistances(failing, kernels, columns, Q, {
      progress: () => lose({ reason: "destroyed", message: "the test lost the device" }),
    });
    await expect(stopped).rejects.toBeInstanceOf(DeviceLost);
    await expect(stopped).rejects.toThrow(
      "the GPU device was lost during the quartet pair distances (reason: destroyed): the test lost the device");
  });
});
