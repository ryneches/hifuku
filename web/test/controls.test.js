import { expect, test } from "vitest";
import { controlsFor, nextState } from "../../docs/app/controls.js";

test("each state has its primary label and its enabled controls", () => {
  expect(controlsFor("ready")).toEqual({ primary: { label: "Illuminate", enabled: true, animated: false },
    restart: false, download: false, selectors: true });
  expect(controlsFor("running")).toEqual({ primary: { label: "Stop", enabled: true, animated: true },
    restart: false, download: false, selectors: false });
  expect(controlsFor("stopping")).toEqual({ primary: { label: "Stopping...", enabled: false, animated: true },
    restart: false, download: false, selectors: false });
  expect(controlsFor("paused")).toEqual({ primary: { label: "Resume", enabled: true, animated: false },
    restart: true, download: true, selectors: true });
  expect(controlsFor("finished")).toEqual({ primary: { label: "Restart", enabled: true, animated: false },
    restart: false, download: true, selectors: true });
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
