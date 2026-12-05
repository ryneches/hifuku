// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { createModel, mount } from "../host.js";
import { channel } from "../link.js";
import trace from "./trace.js";

/** @param {Record<string, any>} extra */
const model = (extra) => createModel({
  series: { a: { x: [1, 2], y: [-10, -9], title: "row a" } }, fallback: null,
  labels: { x: "variations", y: "log-likelihood" }, empty: "Nothing to show.", group: "g", ...extra,
});

test("a hover event shows the row of its key", async () => {
  const m = model({ group: "tr1" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  channel("tr1").publish({ kind: "hover", key: "a" });
  expect(el.dataset.shown).toBe("a");
  expect(el.textContent).toContain("row a");
  cleanup();
});

test("a key with no row shows the fallback row, or the empty message", async () => {
  const m = model({ group: "tr2", fallback: "a" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  channel("tr2").publish({ kind: "hover", key: "missing" });
  expect(el.dataset.shown).toBe("a");
  m.set("fallback", null);
  channel("tr2").publish({ kind: "hover", key: "other" });
  expect(el.dataset.shown).toBe("");
  expect(el.textContent).toContain("Nothing to show.");
  cleanup();
});

test("an extend message adds points, and makes a row for a new key", async () => {
  const m = model({ group: "tr3" });
  const el = document.createElement("div");
  const cleanup = await mount(trace, el, m);
  m.receive({ kind: "extend", points: [["a", 3, -8], ["b", 3, -20]] });
  channel("tr3").publish({ kind: "hover", key: "b" });
  expect(el.dataset.shown).toBe("b");
  expect(el.dataset.length).toBe("1");
  channel("tr3").publish({ kind: "hover", key: "a" });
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
  channel("tr5").publish({ kind: "hover", key: "a" });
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
  link.publish({ kind: "hover", key: "a" });
  link.publish({ kind: "select", key: "b" });
  expect(el.dataset.shown).toBe("b");
  link.publish({ kind: "hover", key: "a" });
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
  channel("tr7").publish({ kind: "hover", key: "a" });
  channel("tr7").publish({ kind: "hover", key: null });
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

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./trace.js")).toBe(block("../link.js"));
});
