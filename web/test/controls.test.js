import { expect, test } from "vitest";
import { continueSettings, controlsFor, nextState, openKept } from "../../docs/app/controls.js";

test("each state has its primary label and its enabled controls", () => {
  expect(controlsFor("ready")).toEqual({ primary: { label: "Illuminate", enabled: true, animated: false },
    restart: false, download: false, selectors: true });
  expect(controlsFor("opening")).toEqual({ primary: { label: "Opening...", enabled: false, animated: true },
    restart: false, download: false, selectors: false });
  expect(controlsFor("running")).toEqual({ primary: { label: "Stop", enabled: true, animated: true },
    restart: false, download: false, selectors: true });
  expect(controlsFor("stopping")).toEqual({ primary: { label: "Stopping...", enabled: false, animated: true },
    restart: false, download: false, selectors: true });
  expect(controlsFor("saving")).toEqual({ primary: { label: "Saving...", enabled: false, animated: true },
    restart: false, download: false, selectors: false });
  expect(controlsFor("paused")).toEqual({ primary: { label: "Resume", enabled: true, animated: false },
    restart: true, download: true, selectors: true });
  expect(controlsFor("finished")).toEqual({ primary: { label: "Continue", enabled: true, animated: false },
    restart: true, download: true, selectors: true });
  expect(controlsFor("ended")).toEqual({ primary: { label: "Restart", enabled: true, animated: false },
    restart: false, download: true, selectors: true });
  expect(controlsFor("readonly")).toEqual({ primary: { label: "Resume", enabled: false, animated: false },
    restart: true, download: true, selectors: true });
});

test("a read-only survey is restarted or left, and never resumed", () => {
  expect(nextState("readonly", "restart")).toBe("running");
  expect(nextState("readonly", "select")).toBe("ready");
  expect(() => nextState("readonly", "primary")).toThrow(/readonly/);
});

test("a finished run is continued or restarted; an ended run only restarted", () => {
  expect(nextState("finished", "primary")).toBe("running");
  expect(nextState("finished", "restart")).toBe("running");
  expect(nextState("running", "ended")).toBe("ended");
  expect(nextState("paused", "ended")).toBe("ended");
  expect(nextState("ended", "primary")).toBe("running");
  expect(() => nextState("ended", "restart")).toThrow(/ended/);
});

test("the primary button runs, asks for a pause, resumes and restarts", () => {
  expect(nextState("ready", "primary")).toBe("running");
  expect(nextState("running", "primary")).toBe("stopping");
  expect(nextState("stopping", "paused")).toBe("paused");
  expect(nextState("paused", "primary")).toBe("running");
  expect(nextState("finished", "primary")).toBe("running");
});

test("a run that ends while a pause is asked for is finished, not stopping", () => {
  expect(nextState("stopping", "finished")).toBe("finished");
  expect(nextState("running", "finished")).toBe("finished");
});

test("a run that ends during a pause, as when the device is lost, is finished", () => {
  expect(nextState("paused", "finished")).toBe("finished");
});

test("restart and a new selection discard a paused or finished run", () => {
  expect(nextState("paused", "restart")).toBe("running");
  expect(nextState("paused", "select")).toBe("ready");
  expect(nextState("finished", "select")).toBe("ready");
  expect(nextState("ready", "select")).toBe("ready");
});

test("a new selection during a run saves the survey at the next checkpoint, and then shows the selection", () => {
  expect(nextState("running", "leave")).toBe("saving");
  expect(nextState("stopping", "leave")).toBe("saving");
  expect(nextState("paused", "leave")).toBe("saving");
  expect(nextState("saving", "select")).toBe("ready");
  expect(nextState("saving", "ended")).toBe("ended");
  expect(() => nextState("saving", "leave")).toThrow(/saving/);
});

test("a kept survey opens in its kept state, and only from ready", () => {
  for (const kept of /** @type {const} */ (["paused", "finished", "ended", "readonly"])) {
    expect(openKept("ready", kept)).toBe(kept);
  }
  expect(() => openKept("running", "paused")).toThrow(/running/);
});

test("Continue after a halt runs on to the budget, with the halt off", () => {
  const settings = { budget: 6400, tau: 0.25, halt: true };
  const next = continueSettings("halted", 2560, settings, 640, 6400);
  expect(next).toEqual({ settings: { budget: 6400, tau: 0.25, halt: false }, raise: 6400 });
});

test("Continue after the budget raises it, by twice as much each time, and keeps the halt as it is", () => {
  for (const halt of [true, false]) {
    let s = { budget: 6400, tau: 0.25, halt };
    let raise = 6400;
    const budgets = [];
    for (let k = 0; k < 3; k++) {
      ({ settings: s, raise } = continueSettings("budget", s.budget, s, 640, raise));
      budgets.push(s.budget);
      expect(s.halt).toBe(halt);
    }
    expect(budgets).toEqual([12800, 25600, 51200]);
  }
});

test("one Continue carries a halted run on: a run halted past its halt is not halted again", () => {
  // Halted, Continue to the budget; then the budget used, Continue raises it,
  // and the halt stays off, so the survey that met the rule goes on.
  let { settings: s, raise } = continueSettings("halted", 2560, { budget: 6400, tau: 0.25, halt: true }, 640, 6400);
  ({ settings: s, raise } = continueSettings("budget", 6400, s, 640, raise));
  expect(s).toEqual({ budget: 12800, tau: 0.25, halt: false });
});

test("a run that halted at its budget is raised, and a budget the reader raised is run to", () => {
  expect(continueSettings("halted", 6400, { budget: 6400, tau: 0.25, halt: true }, 640, 100).settings)
    .toEqual({ budget: 6500, tau: 0.25, halt: false });
  expect(continueSettings("budget", 6400, { budget: 9000, tau: 0.25, halt: true }, 640, 100))
    .toEqual({ settings: { budget: 9000, tau: 0.25, halt: true }, raise: 100 });
});

test("an event that the state does not allow is refused", () => {
  expect(() => nextState("running", "select")).toThrow(/running/);
  expect(() => nextState("ready", "paused")).toThrow(/ready/);
  expect(() => nextState("stopping", "primary")).toThrow(/stopping/);
});

test("the controls of a state are a copy, so a change to them does not reach the next call", () => {
  const c = controlsFor("ready");
  c.primary.label = "changed";
  expect(controlsFor("ready").primary.label).toBe("Illuminate");
});
