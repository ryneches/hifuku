import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { qdRow } from "../../docs/app/halt.js";
import { landscapeRow } from "../../docs/app/landscape.js";
import { chooseArithmetic, isSoftware, openDevice } from "../../docs/app/gpu/device.js";
import { surveyJson } from "../../docs/app/format.js";
import { buildSetup, sizedTask } from "../../docs/app/gpu/setup.js";
import { makeTask } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

test("a pool of 300000 elites does not overflow an argument list", () => {
  const logl = Float64Array.from({ length: 300000 }, (_, k) => -1000 - (k % 97));
  expect(qdRow(logl, [])[2]).toBe(-1096);
  const ij = new Int32Array(2 * logl.length);
  const row = landscapeRow(ij, logl, -1100, { landscape_levels: [0, 1], landscape_peaks: 1 });
  expect(row[1]).toBe(-1000);
});

test("the device opens with the adapter's binding and buffer limits", async () => {
  const { device, adapter } = await openDevice({ allowSoftware: true });
  expect(device.limits.maxStorageBufferBindingSize).toBe(adapter.limits.maxStorageBufferBindingSize);
  expect(device.limits.maxBufferSize).toBe(adapter.limits.maxBufferSize);
  device.destroy();
});

test("Chrome's SwiftShader is known by its architecture", () => {
  expect(isSoftware({ info: { vendor: "google", architecture: "swiftshader" } })).toBe(true);
  expect(isSoftware({ info: { vendor: "nvidia", architecture: "blackwell" } })).toBe(false);
});

test("a probe kernel whose digest does not match is not run", async () => {
  const probe = read("../../docs/app/data/probe.json");
  for (const v of probe.variants) v.product_source += "\n// changed";
  const { device } = await openDevice({ allowSoftware: true });
  await expect(chooseArithmetic(device, probe)).rejects.toThrow(/digest/);
  device.destroy();
});

test("the arithmetic carries the runtime group of the export", async () => {
  const { device } = await openDevice({ allowSoftware: true });
  const chosen = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  expect(chosen.runtimeGroup).toBe(1);
  device.destroy();
});

test("the survey JSON gives the shape of the move tally", async () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  // A task sized to a walker count, as a backend holds it.
  const first = await makeTask(fw, Object.keys(fw.alignments)[0]);
  const task = sizedTask(buildSetup(fw, first, { M: 64, limits: fw.constants.export_limits }));
  const out = /** @type {any} */ (surveyJson(fw, task, /** @type {any} */ ({ history: [], landscape: [],
    qd: [], moves: [], checkpointSeconds: [], halted: false, haltIter: -1, stopReason: "stopped",
    wallSeconds: 0, hostRng: {}, elites: [], dropped: 0, capacity: 0 }), { engine: "e", adapter: "a", arithmetic: "x" }));
  expect(out.moves_shape).toEqual([fw.constants.n_move_types, fw.constants.move_counters.length]);
});
