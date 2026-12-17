// A survey in legs (docs/app/driver.js): settings changed during a pause
// start a new leg, and a finished survey is carried on with the same backend.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { createPause, runSurvey } from "../../docs/app/driver.js";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { makeTask } from "../../docs/app/inputs.js";
import { fakeClock } from "./fake-clock.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** A backend whose archive gains a niche at each submission, and never ends. @param {any} task */
function growingBackend(task) {
  let submits = 0;
  const stats = () => ({ nKeys: 2 + submits, gain: submits, best: -10 + submits * 0.01, eliteRange: 1,
    moves: new BigInt64Array(4) });
  return /** @type {any} */ ({
    task,
    get submits() { return submits; },
    readStats: async () => stats(),
    readKeys: async (/** @type {number} */ since) => Int32Array.from({ length: 2 + submits - since }, (_, k) => since + k),
    readElites: async () => ({ ij: Int32Array.from({ length: 2 * (2 + submits) }, (_, k) => k),
      logl: Float64Array.from({ length: 2 + submits }, (_, k) => -10 - k) }),
    readMap: async () => null,
    submitBatch: async () => { submits++; },
    finalize: async () => ({ elites: [], dropped: 0, capacity: 100 }),
    hostRngState: () => ({}),
  });
}

const FAKE_FW = { constants: { landscape_levels: [0, 0.5, 1], landscape_peaks: 1,
  halt_qd_guard_doublings: 2, halt_qd_guard_variations: 2000 } };
const FAKE_TASK = { params: { halt_rule: "qd_score", qd_tau: 0.25, rate_window: 10, logl_floor: null,
  logl_margin: null, logl_margin_coeff: 5 }, n_sites: 100, per_checkpoint: 64, n_checkpoints: 5,
  asks_for_a_halt: false };

test("a run with no changes is one leg, to its budget", async () => {
  const b = growingBackend(FAKE_TASK);
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock() });
  expect(r.stopReason).toBe("budget");
  expect(r.history.length).toBe(6);
  expect(r.legs).toEqual([{ from: 0, budget: 320, tau: 0.25, halt: false, to: 320, ended: "budget" }]);
});

test("a budget changed during a pause starts a leg, and the run ends at the new budget", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const settings = { budget: 320, tau: 0.25, halt: false };
  let checkpoints = 0;
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause, settings,
    onCheckpoint: () => {
      checkpoints++;
      if (checkpoints === 2) pause.request();
    },
    onPause: () => {
      settings.budget = 512;
      settings.tau = 0.1;
      pause.resume();
    } });
  expect(r.history.at(-1)?.[0]).toBe(512);
  expect(r.legs).toEqual([
    { from: 0, budget: 320, tau: 0.25, halt: false, to: 128, ended: "changed" },
    { from: 128, budget: 512, tau: 0.1, halt: false, to: 512, ended: "budget" }]);
});

test("a finished survey is carried on: its rows go on on one axis, in a new leg", async () => {
  const b = growingBackend(FAKE_TASK);
  const first = await runSurvey(b, FAKE_FW, { clock: fakeClock() });
  const next = await runSurvey(b, FAKE_FW, { clock: fakeClock(), from: first.carry,
    settings: { budget: 640, tau: 0.25, halt: false } });
  expect(next.history.slice(0, first.history.length)).toEqual(first.history);
  expect(next.history.map((r) => r[0])).toEqual([0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640]);
  expect(next.qd.length).toBe(next.history.length);
  expect(next.legs.map((l) => [l.from, l.to, l.ended])).toEqual([[0, 320, "budget"], [320, 640, "budget"]]);
  // A budget already reached runs nothing.
  const none = await runSurvey(b, FAKE_FW, { clock: fakeClock(), from: next.carry,
    settings: { budget: 640, tau: 0.25, halt: false } });
  expect(none.history.length).toBe(next.history.length);
});

test("on the device, a carried-on survey goes on from its pool as an unbroken one", { timeout: 600000 }, async () => {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = await makeTask(fw, "geneB");
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  /** Two backends of one setup: one runs 6 checkpoints, the other 3 and then 3 more. */
  const open = () => Backend.open(device, kernels, arithmetic, fw, task, { M: 64 });
  const whole = await open();
  const per = whole.task.per_checkpoint;
  const unbroken = await runSurvey(whole, fw, { settings: { budget: 6 * per, tau: 0.25, halt: false } });
  whole.release();
  const legs = await open();
  const first = await runSurvey(legs, fw, { settings: { budget: 3 * per, tau: 0.25, halt: false } });
  const carried = await runSurvey(legs, fw, { from: first.carry, settings: { budget: 6 * per, tau: 0.25, halt: false } });
  legs.release();
  expect(carried.history).toEqual(unbroken.history);
  expect(carried.qd).toEqual(unbroken.qd);
  expect(carried.elites.map((e) => [e.i, e.j, e.logl])).toEqual(unbroken.elites.map((e) => [e.i, e.j, e.logl]));
  expect(carried.legs.map((l) => [l.from, l.to])).toEqual([[0, 3 * per], [3 * per, 6 * per]]);
  device.destroy();
});
