import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { createPause, runSurvey } from "../../docs/app/driver.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/**
 * A backend for gene B.  Without M, the walker count comes from the walker
 * probe, which times the device, so two runs on a busy machine can choose
 * different counts; a test that compares two runs passes the first one's.
 * @param {number} [M]
 */
async function setup(M) {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = fw.tasks.find((/** @type {any} */ t) => t.gene === "geneB");
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/examples/synthetic_2d/kernels-${arithmetic.name}.json`));
  return { fw, task, device, b: await Backend.open(device, kernels, arithmetic, fw, task, { M }) };
}

/** The fields of a survey that do not depend on time. @param {any} r */
const timeless = (r) => ({ stopReason: r.stopReason, halted: r.halted, haltIter: r.haltIter,
  history: r.history, landscape: r.landscape, qd: r.qd, moves: r.moves, elites: r.elites,
  dropped: r.dropped, capacity: r.capacity, hostRng: r.hostRng });

test("a run paused at checkpoint 3 and resumed gives the survey of a run with no pause", async () => {
  const plain = await setup();
  const want = await runSurvey(plain.b, plain.fw);
  const M = plain.b.task.M;
  plain.b.release();
  plain.device.destroy();

  // The same walker count, so that only the pause differs between the runs.
  const s = await setup(M);
  const pause = createPause();
  /** @type {any[]} */
  const paused = [];
  const got = await runSurvey(s.b, s.fw, {
    pause,
    onCheckpoint: (cp) => { if (cp.index === 3) pause.request(); },
    onPause: (r) => { paused.push(r); setTimeout(() => pause.resume(), 10); },
  });
  s.b.release();
  s.device.destroy();
  expect(paused.length).toBe(1);
  expect(paused[0].stopReason).toBe("paused");
  expect(paused[0].history.length).toBe(4);
  expect(paused[0].elites.length).toBeGreaterThan(0);
  expect(timeless(got)).toEqual(timeless(want));
});

test("the time spent paused is not in wall_seconds, and is recorded apart", async () => {
  const s = await setup();
  const pause = createPause();
  const started = performance.now();
  const got = await runSurvey(s.b, s.fw, {
    pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => { setTimeout(() => pause.resume(), 400); },
  });
  const total = (performance.now() - started) / 1000;
  s.b.release();
  s.device.destroy();
  expect(got.pausedSeconds).toBeGreaterThanOrEqual(0.4);
  expect(got.wallSeconds).toBeLessThanOrEqual(total - got.pausedSeconds + 0.05);
  expect(got.wallSeconds + got.pausedSeconds).toBeGreaterThanOrEqual(total - 0.05);
});

test("an abort during a pause ends the run as stopped", async () => {
  const s = await setup();
  const pause = createPause();
  const control = new AbortController();
  const got = await runSurvey(s.b, s.fw, {
    pause, signal: control.signal,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => { control.abort(); pause.resume(); },
  });
  s.b.release();
  s.device.destroy();
  expect(got.stopReason).toBe("stopped");
  expect(got.history.length).toBe(3);
});

test("a device lost during a pause ends the run as device-lost", async () => {
  const s = await setup();
  const pause = createPause();
  /** @type {(m: string) => void} */
  let reportLoss = () => {};
  /** @type {Promise<string>} */
  const lost = new Promise((resolve) => { reportLoss = resolve; });
  const got = await runSurvey(s.b, s.fw, {
    pause, lost,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => { reportLoss("the device was lost"); },
  });
  s.b.release();
  s.device.destroy();
  expect(got.stopReason).toBe("device-lost");
  expect(got.lostMessage).toBe("the device was lost");
});

test("createPause resolves a wait on resume and clears the request", async () => {
  const pause = createPause();
  pause.request();
  expect(pause.requested).toBe(true);
  const waited = pause.waitForResume();
  pause.resume();
  await waited;
  expect(pause.requested).toBe(false);
});
