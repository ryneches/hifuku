import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice } from "../../docs/app/gpu/device.js";
import { checkProbe, fmaSummary, runProfile, subnormalSummary } from "../../docs/app/gpu/profile.js";
import { amortized, calibrationTarget, copyBandwidth, fmaCheckReason, fmaThroughput, submission } from "../../docs/app/gpu/calibrate.js";
import { createHash } from "node:crypto";
import { browserOf, inferredBackend, issueUrl, machineOf, osOf, pack, PACKED, recordsOf, usefulRenderer } from "../../docs/app/host.js";

/** @param {string} p */
const data = (p) => JSON.parse(readFileSync(new URL(`../../docs/app/data/${p}`, import.meta.url), "utf8"));

/** @param {ArrayLike<number>} values @param {"f32"|"f64"} kind */
const b64 = (values, kind) => Buffer.from((kind === "f32" ? Float32Array : Float64Array)
  .from(values).buffer).toString("base64");

describe("profile", () => {
  test("a rule probe counts results outside their interval", () => {
    const probe = { kind: "rule", out: "f32", exact: b64([1, 2, 3], "f64"),
      lo: b64([0.5, 2, 2], "f64"), hi: b64([1.5, 2, 4], "f64") };
    const raw = Float32Array.from([1.25, 2.5, 3]).buffer;
    const result = /** @type {any} */ (checkProbe(probe, raw));
    expect(result.violations).toBe(1);
    expect(result.worst).toBe(Infinity);
  });

  test("a behavior probe names the outcome whose words it gave", () => {
    const probe = { kind: "behavior", outcomes: { kept: [1, 2], flushed: [0, 0] } };
    expect(checkProbe(probe, Uint32Array.from([0, 0]).buffer)).toMatchObject({ outcome: "flushed" });
    expect(checkProbe(probe, Uint32Array.from([0, 1]).buffer)).toMatchObject({ outcome: "other" });
  });

  test("the summaries agree with Python's", () => {
    expect(fmaSummary({ fma_expression: "fused", fma_function: "fused", fma_from_memory: "fused" }))
      .toBe("fused");
    expect(fmaSummary({ fma_expression: "unfused", fma_function: "unfused", fma_from_memory: "fused" }))
      .toBe("mixed");
    expect(subnormalSummary({ subnormal_load: "kept", subnormal_add: "flushed" })).toBe("mixed");
  });

  test("the profile of this device has every probe and meets every rule", async () => {
    const { device, adapter } = await openDevice({ allowSoftware: true });
    const probes = data("profile.json");
    const profile = await runProfile(device, adapter, probes, data("probe.json"));
    const names = probes.probes.map((/** @type {any} */ p) => p.name);
    expect([...Object.keys(profile.behavior), ...Object.keys(profile.rules)].sort()).toEqual([...names].sort());
    for (const [name, rule] of Object.entries(profile.rules)) {
      expect(/** @type {any} */ (rule).violations, name).toBe(0);
    }
    expect(profile.variants["int-split"]).toBe("supported");
    expect(profile.chosen).not.toBeNull();
    expect(JSON.parse(JSON.stringify(profile)).runtime).toBe("browser");
    device.destroy();
  });
});

describe("calibration", () => {
  test("the count doubles until a submission lasts the target", async () => {
    const seen = /** @type {number[]} */ ([]);
    const [n, warmup, values] = await amortized(async (k) => { seen.push(k); return k * 0.001; },
      0.004, 3, 4096);
    expect(n).toBe(4);
    expect(values).toEqual([0.001, 0.001, 0.001]);
    expect(warmup.length).toBe(1 + 2 * 3);
  });

  test("a slow report of finished work raises the target", async () => {
    // Firefox reports finished work about every 0.1 s, so a 0.05 s target
    // would stop at one dispatch, and time the wait.
    expect(calibrationTarget(0.05, 0.0001)).toBe(0.05);
    expect(calibrationTarget(0.05, 0.1)).toBeCloseTo(1.0);
    // With every submission floored at 0.1 s, the raised target groups
    // dispatches until the floor is a small part of each.
    const run = async (/** @type {number} */ k) => Math.max(0.1, k * 0.004);
    const [n, , values] = await amortized(run, calibrationTarget(0.05, 0.1), 3, 4096);
    expect(n).toBe(256);
    expect(values[0]).toBeCloseTo(0.004);
  });

  test("the fma check refuses a short loop and a missing dispatch", () => {
    const check = { indices: [0, 1], expected: [2.5e-4, 2.5e-4], tolerance: 2e-4 };
    expect(fmaCheckReason(Float32Array.from([2.5e-4, 2.5e-4]), check, 8, 8)).toBeNull();
    expect(fmaCheckReason(Float32Array.from([2.5e-4, 2.4e-4]), check, 8, 8)).toMatch(/did not run the loop/);
    expect(fmaCheckReason(Float32Array.from([2.5e-4, 2.5e-4]), check, 8, 7)).toMatch(/dispatches did not run/);
  });

  test("an fma loop cut short on the device is an error, not a throughput", async () => {
    const { device } = await openDevice({ allowSoftware: true });
    const bench = { ...data("bench.json"), target_seconds: 0.001, max_dispatches: 2 };
    const source = bench.fma.source.replace("k < 1024u", "k < 1000u");
    bench.fma = { ...bench.fma, source, sha256: createHash("sha256").update(source).digest("hex") };
    await expect(fmaThroughput(device, bench, 1)).rejects.toThrow(/did not run the loop/);
    device.destroy();
  });

  test("each workload runs and gives bench.py's metrics", async () => {
    const { device } = await openDevice({ allowSoftware: true });
    const bench = { ...data("bench.json"), target_seconds: 0.001, max_dispatches: 4 };
    bench.copy = { ...bench.copy, words: 1 << 14 };
    // A smaller run, checked at the sampled invocations it holds.
    const inside = bench.fma.check.indices.map((/** @type {number} */ i, /** @type {number} */ k) => [i, k])
      .filter((/** @type {number[]} */ [i]) => i < 1 << 10);
    bench.fma = { ...bench.fma, invocations: 1 << 10, check: { ...bench.fma.check,
      indices: inside.map((/** @type {number[]} */ [i]) => i),
      expected: inside.map((/** @type {number[]} */ [, k]) => bench.fma.check.expected[k]) } };
    const copy = await copyBandwidth(device, bench, 2);
    expect(copy.map((m) => m.metric)).toEqual(["seconds", "bandwidth"]);
    expect(copy[0].params.bytes_moved).toBe(8 * (1 << 14));
    const fma = await fmaThroughput(device, bench, 2);
    expect(fma[1].unit).toBe("GFLOP/s");
    expect(fma[0].params.checked).toBe(true);
    const one = await submission(device, bench, 2);
    expect(one[0].values).toHaveLength(2);
    expect(one[0].timing).toBe("host");
    device.destroy();
  });
});

describe("host", () => {
  test("the browser and the OS come from the hints or the user agent", () => {
    const pixel = "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) " +
      "Chrome/131.0.0.0 Mobile Safari/537.36";
    expect(browserOf(pixel)).toEqual({ name: "Chrome", version: "131.0.0.0" });
    expect(browserOf(pixel, [{ brand: "Not_A Brand", version: "8" },
      { brand: "Google Chrome", version: "131.0.6778.81" }])).toEqual({ name: "Chrome", version: "131.0.6778.81" });
    expect(osOf(pixel, { platform: "Android", platformVersion: "15.0.0" })).toBe("Android 15.0.0");
    const iphone = "Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 " +
      "(KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1";
    expect(browserOf(iphone)).toEqual({ name: "Safari", version: "18.2" });
    expect(osOf(iphone)).toBe("iOS 18.2");
    expect(osOf("", { platform: "Windows", platformVersion: "15.0.0" })).toBe("Windows 11");
    expect(inferredBackend("iOS 18.2")).toBe("Metal (inferred)");
  });

  test("a masked WebGL renderer is not offered as the GPU", () => {
    expect(usefulRenderer("Apple GPU")).toBeNull();
    expect(usefulRenderer("ANGLE (Qualcomm, Adreno (TM) 740, OpenGL ES 3.2)")).toBe("Adreno (TM) 740");
  });

  test("a record has bench.py's fields, and never a host name", () => {
    const host = { ua: "x", hints: null, cores: 8, device_memory_gib: 8, screen: null,
      webgl: { vendor: null, renderer: null } };
    const machine = machineOf({ host, adapterInfo: { vendor: "qualcomm", architecture: "adreno-7xx" },
      limits: {}, profile: null, user: { device: "Phone" }, bench: { commit: "abc" } });
    const [record] = recordsOf(machine, "small", [{ level: "calibration", workload: "submission",
      body: { params: {}, metric: "seconds", unit: "s", values: [1], warmup: [], timing: "host" } }]);
    expect(Object.keys(record).sort()).toEqual(["engine", "level", "machine", "metric", "params", "run",
      "schema", "status", "time", "timing", "unit", "values", "warmup", "workload"]);
    expect(record.machine.host).toBeNull();
    expect(record.params.size).toBe("small");
  });

  test("a packed run holds the machine once, as bench.pack writes it", () => {
    const machine = { host: null, runtime: "browser" };
    const records = recordsOf(machine, "small", [
      { level: "calibration", workload: "submission", body: { metric: "seconds", values: [1] } },
      { level: "survey", workload: "app_survey", status: "error", reason: "lost" }]);
    const packed = pack(records);
    expect(packed.format).toBe(PACKED);
    expect(Object.keys(packed).sort()).toEqual(["format", "machine", "measurements", "run", "schema"]);
    expect(packed.measurements.every((/** @type {any} */ m) => !("machine" in m) && !("run" in m))).toBe(true);
    const unpacked = packed.measurements.map((/** @type {any} */ m) =>
      ({ schema: packed.schema, run: packed.run, machine: packed.machine, ...m }));
    expect(unpacked).toEqual(records);
  });

  test("the issue link fills the form's text fields and asks for no label", () => {
    const url = new URL(issueUrl({ device: "Pixel 8", gpu: "Mali-G715", browser: "Chrome 143",
      os: "Android 16", notes: "charging" }));
    expect(url.pathname).toBe("/ryneches/hifuku/issues/new");
    expect(url.searchParams.get("template")).toBe("benchmark.yml");
    expect(url.searchParams.get("device")).toBe("Pixel 8 (Mali-G715)");
    expect(url.searchParams.get("browser")).toBe("Chrome 143 on Android 16");
    expect(url.searchParams.get("title")).toBe("Benchmark: Pixel 8 (Mali-G715) in Chrome 143");
    expect(url.searchParams.has("labels")).toBe(false);
  });
});
