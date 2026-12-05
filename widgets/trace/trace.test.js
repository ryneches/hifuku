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

test("in compact form, the title row is gone and a line of text gives the row's last value", async () => {
  const m = model({ group: "tr5", compact: true });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  hover("tr5", "a");
  const info = /** @type {HTMLElement} */ (el.querySelector(".trace-info"));
  expect(info.textContent).toContain("row a");
  expect(info.textContent).toContain("-9.00");
  expect(info.textContent).toContain("2 points");
  expect(el.dataset.height).toBe("120");
  m.set("compact", false);
  expect(el.dataset.height).toBe("180");
  expect(info.textContent).toBe("");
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

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./trace.js")).toBe(block("../link.js"));
});
