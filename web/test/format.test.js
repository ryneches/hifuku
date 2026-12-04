import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { runSurvey } from "../../docs/app/driver.js";
import { surveyJson } from "../../docs/app/format.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

async function setup() {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === "geneB");
  const opened = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(opened.device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  return { fw, task, opened, arithmetic,
           b: await Backend.open(opened.device, kernels, arithmetic, fw, task) };
}

test("the survey JSON has every field of the format, and is strict JSON", async () => {
  const { fw, task, b, arithmetic, opened } = await setup();
  const out = surveyJson(fw, task, await runSurvey(b, fw, task),
    { engine: "wgsl-browser", adapter: "test", arithmetic: arithmetic.name });
  for (const key of ["framework_digest", "task_digest", "history", "landscape", "qd", "elites",
                     "stop_reason", "host_rng", "params", "precision"])
    expect(out).toHaveProperty(key);
  expect(JSON.parse(JSON.stringify(out))).toEqual(out);
  expect(out.elites.every((/** @type {any} */ e) => typeof e.newick === "string")).toBe(true);
  b.release();
  opened.device.destroy();
});

test("stop after the first checkpoint still gives survey JSON", async () => {
  const { fw, task, b, opened } = await setup();
  const control = new AbortController();
  const result = await runSurvey(b, fw, task, { signal: control.signal, onCheckpoint: () => control.abort() });
  expect(result.stopReason).toBe("stopped");
  expect(result.history.length).toBe(2);
  expect(result.elites.length).toBeGreaterThan(0);
  b.release();
  opened.device.destroy();
});

test("a lost device stops the run and keeps its checkpoints", async () => {
  const { fw, task, b, opened } = await setup();
  let fired = 0;
  const result = await runSurvey(b, fw, task, {
    lost: opened.lost,
    onCheckpoint: () => { if (++fired === 1) opened.device.destroy(); },
  });
  expect(result.stopReason).toBe("device-lost");
  expect(result.history.length).toBeGreaterThanOrEqual(2);
  expect(result.elites.length).toBeGreaterThan(0);
});
