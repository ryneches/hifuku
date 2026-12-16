import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { createPause, runSurvey } from "../../docs/app/driver.js";
import { fakeClock } from "./fake-clock.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/**
 * A backend for gene B with a stated walker count.  A probed count follows
 * the machine's speed, so two runs on a busy machine could choose different
 * counts, and these tests are not about the probe.
 */
const M = 64;

async function setup() {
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
  plain.b.release();
  plain.device.destroy();

  const s = await setup();
  const pause = createPause();
  /** @type {any[]} */
  const paused = [];
  const got = await runSurvey(s.b, s.fw, {
    pause,
    onCheckpoint: (cp) => { if (cp.index === 3) pause.request(); },
    onPause: (r) => { paused.push(r); queueMicrotask(() => pause.resume()); },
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
  // Each checkpoint takes one second of the fake clock, and the pause 400 ms.
  const clock = fakeClock();
  const got = await runSurvey(s.b, s.fw, {
    pause, clock,
    onCheckpoint: (cp) => { clock.advance(1000); if (cp.index === 2) pause.request(); },
    onPause: () => { clock.advance(400); pause.resume(); },
  });
  s.b.release();
  s.device.destroy();
  expect(got.pausedSeconds).toBe(0.4);
  expect(got.wallSeconds).toBe((clock.t - 400) / 1000);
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
