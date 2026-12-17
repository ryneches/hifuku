// @vitest-environment happy-dom
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { createModel, mount } from "../host.js";
import { channel } from "../link.js";
import trace from "./trace.js";

// A hover takes effect after the pointer rests, so the tests move a clock.
beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

/** A hover on key, and a rest long enough for it to take effect. @param {string} group @param {string|null} key */
const hover = (group, key) => {
  channel(group).publish({ kind: "hover", key });
  vi.advanceTimersByTime(100);
};

/** @param {Record<string, any>} extra */
const model = (extra) => createModel({
  series: { a: { x: [1, 2], y: [-10, -9], title: "row a" } }, fallback: null,
  labels: { x: "variations", y: "log-likelihood" }, empty: "Nothing to show.", group: "g", ...extra,
});

test("a hover event shows the row of its key", async () => {
  const m = model({ group: "tr1" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover("tr1", "a");
  expect(el.dataset.shown).toBe("a");
  expect(el.textContent).toContain("row a");
  cleanup();
});

test("a key with no row shows the fallback row, or the empty message", async () => {
  const m = model({ group: "tr2", fallback: "a" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover("tr2", "missing");
  expect(el.dataset.shown).toBe("a");
  m.set("fallback", null);
  hover("tr2", "other");
  expect(el.dataset.shown).toBe("");
  expect(el.textContent).toContain("Nothing to show.");
  cleanup();
});

test("an extend message adds points, and makes a row for a new key", async () => {
  const m = model({ group: "tr3" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  m.receive({ kind: "extend", points: [["a", 3, -8], ["b", 3, -20]] });
  hover("tr3", "b");
  expect(el.dataset.shown).toBe("b");
  expect(el.dataset.length).toBe("1");
  hover("tr3", "a");
  expect(el.dataset.length).toBe("3");
  cleanup();
});

test("the plot follows the width of its host, and stops when cleaned up", async () => {
  /** @type {any[]} */
  const observers = [];
  const saved = globalThis.ResizeObserver;
  globalThis.ResizeObserver = /** @type {any} */ (class {
    /** @param {Function} callback */
    constructor(callback) { this.callback = callback; this.stopped = false; observers.push(this); }
    /** @param {Element} target */
    observe(target) { this.target = target; }
    disconnect() { this.stopped = true; }
  });
  try {
    const m = model({ group: "tr4", fallback: "a" });
    const el = document.createElement("div");
    const cleanup = await mount(trace, el, m);
    expect(el.dataset.width).toBe("480");
    const box = observers[0].target;
    Object.defineProperty(box, "clientWidth", { value: 600, configurable: true });
    observers[0].callback();
    expect(el.dataset.width).toBe("600");
    cleanup();
    expect(observers[0].stopped).toBe(true);
  } finally {
    globalThis.ResizeObserver = saved;
  }
});

test("in compact form, the plot is smaller and has no title under it", async () => {
  const m = model({ group: "tr5", compact: true });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover("tr5", "a");
  expect(el.dataset.height).toBe("120");
  expect(el.textContent).not.toContain("row a");
  m.set("compact", false);
  expect(el.dataset.height).toBe("180");
  expect(el.textContent).toContain("row a");
  cleanup();
});

test("a selection pins the row, and clearing it shows the hovered row again", async () => {
  const m = model({ group: "tr6", series: { a: { x: [1], y: [-1] }, b: { x: [1], y: [-2] } } });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  const link = channel("tr6");
  hover("tr6", "a");
  link.publish({ kind: "select", key: "b" });
  expect(el.dataset.shown).toBe("b");
  hover("tr6", "a");
  expect(el.dataset.shown).toBe("b");
  m.receive({ kind: "extend", points: [["b", 2, -1.5]] });
  expect(el.dataset.length).toBe("2");
  link.publish({ kind: "select", key: null });
  expect(el.dataset.shown).toBe("a");
  cleanup();
});

test("a hover that leaves every cell keeps the row shown", async () => {
  const m = model({ group: "tr7" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover("tr7", "a");
  hover("tr7", null);
  expect(el.dataset.shown).toBe("a");
  cleanup();
});

test("with nothing to show, an empty plot of the same size keeps the card's height", async () => {
  const m = model({ group: "tr8", compact: true, series: {} });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  expect(el.dataset.shown).toBe("");
  expect(el.querySelectorAll(".uplot").length).toBe(1);
  expect(el.dataset.height).toBe("120");
  expect(el.textContent).toContain("Nothing to show.");
  cleanup();
});

test("a quick pass over a key does not change the row; a rest does; a selection does at once", async () => {
  const m = model({ group: "tr9", series: { a: { x: [1], y: [-1] }, b: { x: [1], y: [-2] } } });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  const link = channel("tr9");
  link.publish({ kind: "hover", key: "a" });
  vi.advanceTimersByTime(40);
  link.publish({ kind: "hover", key: "b" });
  vi.advanceTimersByTime(40);
  expect(el.dataset.shown).toBe("");
  vi.advanceTimersByTime(60);
  expect(el.dataset.shown).toBe("b");
  link.publish({ kind: "select", key: "a" });
  expect(el.dataset.shown).toBe("a");
  cleanup();
});

test("a change of row fades in, gently under reduced motion", async () => {
  /** @type {{opacity: number, duration: number}[]} */
  const fades = [];
  const saved = HTMLElement.prototype.animate;
  HTMLElement.prototype.animate = /** @type {any} */ (function (/** @type {any[]} */ frames, /** @type {any} */ options) {
    fades.push({ opacity: frames[0].opacity, duration: options.duration });
    return { cancel() {} };
  });
  const media = window.matchMedia;
  try {
    const m = model({ group: "tr10", series: { a: { x: [1], y: [-1] }, b: { x: [1], y: [-2] } } });
    const el = document.createElement("div");
    const cleanup = await mount(trace, el, m);
    hover("tr10", "a");
    expect(fades.at(-1)).toEqual({ opacity: 0, duration: 180 });
    window.matchMedia = /** @type {any} */ ((/** @type {string} */ q) => ({ matches: q.includes("reduce") }));
    hover("tr10", "b");
    expect(fades.at(-1)).toEqual({ opacity: 0.4, duration: 120 });
    const count = fades.length;
    m.receive({ kind: "extend", points: [["b", 2, -1]] });
    expect(fades.length).toBe(count);       // new points on the same row do not fade
    cleanup();
  } finally {
    HTMLElement.prototype.animate = saved;
    window.matchMedia = media;
  }
});

/** A row whose value changes at its points 0, 2 and 4. */
const steps = { a: { x: [100, 200, 300, 400, 500], y: [-10, -10, -9, -9, -8], title: "row a" },
  b: { x: [100], y: [-5] } };

/** Mount a trace of the row steps.a, shown, with the given step of a replay. @param {string} group */
const playable = async (group, step = 600) => {
  const m = model({ group, compact: true, series: steps, playhead: null, step });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover(group, "a");
  const box = /** @type {HTMLElement} */ (el.querySelector(".trace"));
  const key = (/** @type {string} */ k) => box.dispatchEvent(new KeyboardEvent("keydown", { key: k, bubbles: true }));
  const line = /** @type {HTMLElement} */ (el.querySelector(".trace-playhead"));
  return { m, el, cleanup, key, line };
};

test("the keys move the playhead between the points where the value changes", async () => {
  const { m, el, cleanup, key, line } = await playable("tp1");
  // Following the latest point, the playhead is on the last point.
  expect(m.get("playhead")).toBeNull();
  expect(line.hidden).toBe(false);
  const atLatest = parseFloat(line.style.left);
  key("Home");
  expect(m.get("playhead")).toEqual({ key: "a", x: 100 });
  expect(parseFloat(line.style.left)).toBeLessThan(atLatest);
  expect(el.dataset.playhead).toBe("0");
  key("ArrowRight");
  expect(m.get("playhead")).toEqual({ key: "a", x: 300 });
  key("ArrowLeft");
  expect(m.get("playhead")).toEqual({ key: "a", x: 100 });
  // The next change is the last point, which follows the latest point.
  key("ArrowRight");
  key("ArrowRight");
  expect(m.get("playhead")).toBeNull();
  key("Home");
  key("Escape");
  expect(m.get("playhead")).toBeNull();
  key("Home");
  key("End");
  expect(m.get("playhead")).toBeNull();
  expect(el.dataset.playhead).toBe("");
  cleanup();
});

test("the deck goes to the first point, replays and pauses, and goes to the latest point", async () => {
  const { m, el, cleanup } = await playable("tp5", 250);
  const button = (/** @type {string} */ cls) => /** @type {HTMLButtonElement} */ (el.querySelector(cls));
  const first = button(".trace-first"), latest = button(".trace-latest"), play = button(".trace-play");
  // The deck is in a bar above the plot, off the data; following the latest
  // point, its fast-forward button is off.
  expect(el.querySelector(".trace-bar > .trace-deck")).not.toBeNull();
  expect(el.querySelector(".u-over .trace-deck")).toBeNull();
  expect(latest.disabled).toBe(true);
  expect(first.disabled).toBe(false);
  expect(play.getAttribute("aria-label")).toBe("Replay from the first point");
  first.click();
  expect(m.get("playhead")).toEqual({ key: "a", x: 100 });
  expect(first.disabled).toBe(true);
  expect(latest.disabled).toBe(false);
  expect(play.getAttribute("aria-label")).toBe("Replay from the playhead");
  // Play, then pause after one step: the playhead stays where it is.
  play.click();
  expect(play.getAttribute("aria-label")).toBe("Pause");
  vi.advanceTimersByTime(250);
  expect(m.get("playhead")).toEqual({ key: "a", x: 200 });
  play.click();
  vi.advanceTimersByTime(1000);
  expect(m.get("playhead")).toEqual({ key: "a", x: 200 });
  expect(play.getAttribute("aria-label")).toBe("Replay from the playhead");
  latest.click();
  expect(m.get("playhead")).toBeNull();
  expect(latest.disabled).toBe(true);
  // From the latest point, play starts again at the first point.
  play.click();
  expect(m.get("playhead")).toEqual({ key: "a", x: 100 });
  cleanup();
});

test("before a press, the pointer shows the value and the x of the point that a press would take", async () => {
  const { el, cleanup, key, line } = await playable("tp6");
  key("Home");
  const p0 = parseFloat(line.style.left);
  key("Escape");
  const over = /** @type {HTMLElement} */ (el.querySelector(".u-over"));
  const label = /** @type {HTMLElement} */ (el.querySelector(".trace-hover-label"));
  expect(label.hidden).toBe(true);
  over.dispatchEvent(new PointerEvent("pointermove", { clientX: p0, clientY: 10, pointerType: "mouse" }));
  expect(label.hidden).toBe(false);
  expect(label.textContent).toBe("−10.00 at 100 variations");
  over.dispatchEvent(new PointerEvent("pointerleave", { pointerType: "mouse" }));
  expect(label.hidden).toBe(true);
  cleanup();
});

test("a press puts the playhead on the nearest point, and a drag scrubs it", async () => {
  const { m, el, cleanup, key, line } = await playable("tp2");
  // The pixels of points 0 and 2, from the playhead's line.
  key("Home");
  const p0 = parseFloat(line.style.left);
  key("ArrowRight");
  const p2 = parseFloat(line.style.left);
  key("Escape");
  expect(p2).toBeGreaterThan(p0);
  const over = /** @type {HTMLElement} */ (el.querySelector(".u-over"));
  const at = (/** @type {string} */ type, /** @type {number} */ x) =>
    over.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: 10, button: 0, pointerType: "mouse" }));
  at("pointerdown", p2 + 1);
  expect(m.get("playhead")).toEqual({ key: "a", x: 300 });
  at("pointermove", p0 + (p2 - p0) / 2 - 1);
  expect(m.get("playhead")).toEqual({ key: "a", x: 200 });
  at("pointerup", p0);
  // A move after the release does not scrub.
  at("pointermove", p2);
  expect(m.get("playhead")).toEqual({ key: "a", x: 200 });
  cleanup();
});

test("a double click replays from its point through every point, one step each step ms", async () => {
  const { m, el, cleanup, key, line } = await playable("tp3", 250);
  key("Home");
  const p0 = parseFloat(line.style.left);
  key("Escape");
  const over = /** @type {HTMLElement} */ (el.querySelector(".u-over"));
  over.dispatchEvent(new MouseEvent("dblclick", { clientX: p0, clientY: 10 }));
  expect(m.get("playhead")).toEqual({ key: "a", x: 100 });
  // A point whose value is the one before it takes its step too, so the
  // playhead moves at an even pace.
  for (const x of [200, 300, 400]) {
    vi.advanceTimersByTime(250);
    expect(m.get("playhead")).toEqual({ key: "a", x });
  }
  // The last point: the replay ends on the latest point.
  vi.advanceTimersByTime(250);
  expect(m.get("playhead")).toBeNull();
  cleanup();
});

test("a new row returns the playhead to the latest point", async () => {
  const { m, cleanup, key } = await playable("tp4");
  key("Home");
  hover("tp4", "b");
  expect(m.get("playhead")).toBeNull();
  cleanup();
});

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./trace.js")).toBe(block("../link.js"));
});
