// A leave (docs/app/driver.js): the run ends at its next checkpoint boundary,
// with its open leg and its carry kept, so that the survey can go on later.
import { expect, test } from "vitest";
import { createPause, runSurvey } from "../../docs/app/driver.js";
import { fakeClock } from "./fake-clock.js";
import { FAKE_FW, FAKE_TASK, growingBackend } from "./stub-backend.js";

/** The fields of a survey that do not depend on time. @param {any} r */
const timeless = (r) => ({ stopReason: r.stopReason, halted: r.halted, haltIter: r.haltIter,
  history: r.history, landscape: r.landscape, qd: r.qd, moves: r.moves, elites: r.elites,
  dropped: r.dropped, capacity: r.capacity, hostRng: r.hostRng });

test("a leave during a run lets the checkpoint in flight finish and ends at its boundary", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  let onPauseCalls = 0;
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.leave(); },
    onPause: () => { onPauseCalls++; } });
  expect(r.stopReason).toBe("paused");
  expect(r.history.length).toBe(3);
  expect(b.submits).toBe(2);
  expect(r.carry).not.toBeNull();
  expect(r.legs.at(-1)?.ended).toBe(null);
  expect(onPauseCalls).toBe(0);
});

test("a leave during a pause ends the run at once, with no further submission", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => { pause.leave(); } });
  expect(r.stopReason).toBe("paused");
  expect(b.submits).toBe(2);
});

test("a leave during a submission lets that checkpoint finish and ends at its boundary", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const submit = b.submitBatch;
  b.submitBatch = async (/** @type {any[]} */ ...args) => {
    await submit(...args);
    if (b.submits === 3) await new Promise((resolve) => setTimeout(() => { pause.leave(); resolve(undefined); }, 0));
  };
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause });
  expect(r.stopReason).toBe("paused");
  expect(r.history.length).toBe(4);
  expect(b.submits).toBe(3);
});

test("a leave while the run waits at a pause ends the wait and the run", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  let onPauseCalls = 0;
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => {
      onPauseCalls++;
      setTimeout(() => pause.leave(), 0);
    } });
  expect(r.stopReason).toBe("paused");
  expect(onPauseCalls).toBe(1);
  expect(b.submits).toBe(2);
  expect(r.legs.at(-1)?.ended).toBe(null);
});

test("a leave during the read of a pause ends the run with no pause", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const finalize = b.finalize;
  let reads = 0;
  b.finalize = () => {
    reads++;
    if (reads > 1) return finalize();
    return new Promise((resolve) => setTimeout(() => { pause.leave(); resolve(finalize()); }, 0));
  };
  let onPauseCalls = 0;
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.request(); },
    onPause: () => { onPauseCalls++; } });
  expect(onPauseCalls).toBe(0);
  expect(r.stopReason).toBe("paused");
  expect(b.submits).toBe(2);
  expect(r.legs.at(-1)?.ended).toBe(null);
});

test("a left survey carried on with changed settings ends its open leg as changed", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const left = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.leave(); } });
  const got = await runSurvey(b, FAKE_FW, { clock: fakeClock(), from: left.carry,
    settings: { budget: 512, tau: 0.25, halt: false } });
  expect(got.legs).toEqual([
    { from: 0, budget: 320, tau: 0.25, halt: false, to: 128, ended: "changed" },
    { from: 128, budget: 512, tau: 0.25, halt: false, to: 512, ended: "budget" }]);
});

test("the read of a left survey is paused time, not wall time", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const clock = fakeClock();
  const finalize = b.finalize;
  b.finalize = async () => {
    clock.advance(1000);
    return finalize();
  };
  const r = await runSurvey(b, FAKE_FW, { clock, pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.leave(); } });
  expect(r.pausedSeconds).toBe(1);
  expect(r.wallSeconds).toBe(0);
});

test("a survey left at a boundary and carried on is the survey that never stopped, legs included", async () => {
  const want = await runSurvey(growingBackend(FAKE_TASK), FAKE_FW, { clock: fakeClock() });
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  const left = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause,
    onCheckpoint: (cp) => { if (cp.index === 2) pause.leave(); } });
  const got = await runSurvey(b, FAKE_FW, { clock: fakeClock(), from: left.carry });
  expect({ ...timeless(got), legs: got.legs }).toEqual({ ...timeless(want), legs: want.legs });
});

test("a device lost while a leave waits ends the run as device-lost, with no carry", async () => {
  const b = growingBackend(FAKE_TASK);
  const pause = createPause();
  /** @type {(message: string) => void} */
  let lose = () => {};
  /** @type {Promise<string>} */
  const lost = new Promise((resolve) => { lose = resolve; });
  const r = await runSurvey(b, FAKE_FW, { clock: fakeClock(), pause, lost,
    onCheckpoint: (cp) => {
      if (cp.index !== 2) return;
      pause.leave();
      lose("the GPU was reset");
    } });
  expect(r.stopReason).toBe("device-lost");
  expect(r.carry).toBeNull();
});
