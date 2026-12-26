import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic, isSoftware } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { runSurvey } from "../../docs/app/driver.js";
import { completeTask, makeTasks } from "../../docs/app/inputs.js";
import { chooseWalkers } from "../../docs/app/gpu/setup.js";
import { optional } from "./optional.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/**
 * @param {string} dataset
 * @param {(tasks: any[]) => any} pick
 * @param {number} [M]  a stated walker count, or the device's fit
 */
async function setup(dataset, pick, M = undefined) {
  const fw = read(`../fixtures/frameworks/${dataset}.json`);
  const task = pick(await makeTasks(fw));
  const { device, adapterInfo } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  return { fw, task, device, software: isSoftware({ info: adapterInfo }),
           b: await Backend.open(device, kernels, arithmetic, fw, task, { M }) };
}

test("a synthetic survey agrees with Python's WGSL survey", async () => {
  const F = read("../fixtures/survey.json");
  // At Python's walker count, so that both run the same survey.
  const { fw, task, device, b } = await setup("synthetic_2d",
    (tasks) => tasks.find((t) => t.gene === F.gene), F.M);
  const result = await runSurvey(b, fw);
  const nKeys = result.elites.length;
  expect(Math.abs(nKeys - F.n_keys)).toBeLessThanOrEqual(0.1 * F.n_keys);
  const best = Math.max(...result.elites.map((e) => e.logl));
  expect(Math.abs(best - F.best)).toBeLessThanOrEqual(1e-3 * Math.abs(F.best));
  expect(result.halted).toBe(F.halted);
  if (F.halted) expect(Math.abs(result.history.length - F.n_history)).toBeLessThanOrEqual(2);
  b.release();
  device.destroy();
});

// A browser stops a GPU task that runs about 2 s.  The page refuses a
// software adapter, so the limit concerns a hardware one, which must stay
// well under it.  A software adapter (Mesa's llvmpipe in CI) runs on the CPU
// at a speed that says nothing about a GPU, so there the times are only
// printed.
const HARDWARE_MARGIN_SECONDS = 1.0;

// The runner is a shared machine that can stop the job at any time, and a
// stop adds to the elapsed time of one submission.  The shortest of a few
// submissions is the one bounded.
const SUBMISSIONS = 3;

/**
 * Times the first batches of an NCLDV gene against the browser's limit.
 * @param {(tasks: any[]) => any} pick
 */
async function firstBatch(pick) {
  const { task, device, b, software } = await setup("ncldv_markers", pick);
  let shortest = Infinity;
  for (let i = 0; i < SUBMISSIONS; i++) {
    const keys = await b.readKeys(0);
    await b.submitBatch(keys, b.task.per_checkpoint, -Infinity);
    shortest = Math.min(shortest, b.lastSubmitSeconds);
  }
  if (software) {
    console.log(`${task.gene}: ${shortest.toFixed(2)} s on a software adapter`);
  } else {
    expect(shortest, task.gene).toBeLessThan(HARDWARE_MARGIN_SECONDS);
  }
  b.release();
  device.destroy();
}

// The cost of a pass grows with the walker count and the pattern count,
// which differ from gene to gene.  The gene with the largest product of the
// two bounds the others.  The walker count is the bound that Backend.open
// starts from, before the limits of a device and the walker probe lower it.
test("the NCLDV gene with the most work in a pass does not come near the browser's limit",
  { timeout: 600000 }, async () => {
    const fw = read("../fixtures/frameworks/ncldv_markers.json");
    const limits = { storage: Infinity, workgroups: Infinity };
    const work = (/** @type {any} */ t) =>
      chooseWalkers(fw, t, limits) * t.inputs.sizes.n_patterns;
    await firstBatch((tasks) => tasks.map((t) => completeTask(fw, t))
      .reduce((most, t) => (work(t) > work(most) ? t : most)));
  });

test.skipIf(!optional("bench"))("no submission of any NCLDV gene comes near the browser's limit",
  { timeout: 600000 }, async () => {
    const fw = read("../fixtures/frameworks/ncldv_markers.json");
    for (const gene of Object.keys(fw.alignments)) {
      await firstBatch((tasks) => tasks.find((x) => x.gene === gene));
    }
  });
