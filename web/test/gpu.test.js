import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { openDevice, chooseArithmetic, variantSupport } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Resident, replaySetup } from "../../docs/app/gpu/resident.js";
import { buildSetup } from "../../docs/app/gpu/setup.js";
import { kernelConstants } from "../../docs/app/gpu/constants.js";
import { makeTask } from "../../docs/app/inputs.js";

/** @param {string} p */
const data = (p) => JSON.parse(readFileSync(new URL(`../../docs/app/data/${p}`, import.meta.url), "utf8"));

/** @param {any} value */
function withGpu(value) {
  const saved = globalThis.navigator.gpu;
  Object.defineProperty(globalThis.navigator, "gpu", { value, configurable: true });
  return () => Object.defineProperty(globalThis.navigator, "gpu", { value: saved, configurable: true });
}

describe("device", () => {
  test("no WebGPU is refused with a reason", async () => {
    const restore = withGpu(undefined);
    try {
      await expect(openDevice()).rejects.toMatchObject({ reason: "no-webgpu" });
    } finally { restore(); }
  });

  test("a software adapter is refused unless asked for", async () => {
    const fake = { requestAdapter: async () => ({ info: { vendor: "mesa", device: "llvmpipe" },
      isFallbackAdapter: false, requestDevice: async () => { throw new Error("unused"); } }) };
    const restore = withGpu(fake);
    try {
      await expect(openDevice()).rejects.toMatchObject({ reason: "software-only" });
    } finally { restore(); }
  });

  test("a variant passes the self-test on this device", async () => {
    const { device } = await openDevice({ allowSoftware: true });
    const chosen = await chooseArithmetic(device, data("probe.json"));
    expect(["fast-fma", "fast-split", "int-split"]).toContain(chosen.name);
    device.destroy();
  });

  test("the variant exact by the specification is supported", async () => {
    const { device } = await openDevice({ allowSoftware: true });
    const support = await variantSupport(device, data("probe.json"));
    expect(support["int-split"]).toBe("supported");
    device.destroy();
  });

  test("a device that does not fuse fma is refused the fma variant", async () => {
    const probe = data("probe.json");
    // An fma probe whose residual is zero, as a device that rounds fma twice gives.
    probe.fma.source = probe.fma.source.replace(/residual\[0\] = [^;]+;/, "residual[0] = 0.0 * p;");
    probe.fma.sha256 = sha(probe.fma.source);
    const { device } = await openDevice({ allowSoftware: true });
    const support = await variantSupport(device, probe);
    expect(support["fast-fma"]).toMatch(/fma not fused/);
    expect(support["int-split"]).toBe("supported");
    device.destroy();
  });

  test("a TwoProduct that drops its error term is refused", async () => {
    const probe = data("probe.json");
    const v = probe.variants.find((/** @type {any} */ x) => x.name === "int-split");
    const start = v.error_free_source.indexOf("fn ff_two_prod(");
    const end = v.error_free_source.indexOf("\n}\n", start) + 3;
    v.error_free_source = v.error_free_source.slice(0, start) +
      "fn ff_two_prod(a: f32, b: f32) -> vec2<f32> {\n    return vec2<f32>(a * b, 0.0);\n}\n" +
      v.error_free_source.slice(end);
    v.error_free_sha256 = sha(v.error_free_source);
    const { device } = await openDevice({ allowSoftware: true });
    const support = await variantSupport(device, probe);
    expect(support["int-split"]).toMatch(/TwoProduct is inexact/);
    device.destroy();
  });
});

/** @param {string} text */
function sha(text) {
  return createHash("sha256").update(text).digest("hex");
}

describe("kernels", () => {
  test("a template whose digest does not match is refused", async () => {
    const file = data("kernels-int-split.json");
    const role = "archive.claim";
    const digest = file.templates[role];
    file.sources[digest] = file.sources[digest] + "\n// changed";
    await expect(new Kernels(file).sized(() => ({})).source("geneB", role)).rejects.toThrow(/digest/);
  });
});

describe("resident", () => {
  test("write and read back words", async () => {
    const { device } = await openDevice({ allowSoftware: true });
    const kernels = new Kernels(data("kernels-int-split.json")).sized(() => ({}));
    const r = new Resident(device, kernels, "geneB", { needsRuntime: false, runtimeGroup: 1 });
    r.alloc("a", 10);
    r.write("a", 2, new Uint32Array([7, 8, 9]));
    expect(Array.from(await r.read("a", 0, 6))).toEqual([0, 0, 7, 8, 9, 0]);
    r.release();
    device.destroy();
  });

  test("a recorded setup replays: the seeded pool holds the seed", async () => {
    const fw = JSON.parse(readFileSync(new URL("../fixtures/frameworks/synthetic_2d.json", import.meta.url), "utf8"));
    const task = await makeTask(fw, "geneB");
    const made = JSON.parse(readFileSync(new URL("../fixtures/setup.json", import.meta.url), "utf8"))
      .synthetic_2d[task.gene];
    const { device } = await openDevice({ allowSoftware: true });
    const arithmetic = await chooseArithmetic(device, data("probe.json"));
    // The kernels for the recording's walker count.
    const built = buildSetup(fw, task, { M: made.M, limits: fw.constants.export_limits });
    const kernels = new Kernels(data(`kernels-${arithmetic.name}.json`))
      .sized(kernelConstants(fw, built));
    const r = new Resident(device, kernels, task.gene, arithmetic);
    await replaySetup(r, made.setup);
    const slots = (await r.read("stats", task.pool.stats.S_SLOTS, task.pool.stats.S_SLOTS + 1))[0];
    expect(slots).toBe(made.seed.niches.length);
    const niche = new Int32Array((await r.read("pool", built.pool.P_NICHE, built.pool.P_NICHE + 1)).buffer)[0];
    expect(niche).toBe(made.seed.niches[0]);
    r.release();
    device.destroy();
  });
});
