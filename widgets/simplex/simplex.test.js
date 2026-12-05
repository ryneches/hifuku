// @vitest-environment happy-dom
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { createModel, mount } from "../host.js";
import { channel } from "../link.js";
import simplex, { simplexGeometry, viewOf as viewOfCanvas } from "./simplex.js";

const geometry = { vertices: [[0, 0], [1, 0], [0.5, 0.8]], origin: 0, cell: 0.25, labels: ["A", "B", "C"] };

test("a cell maps to the plane and back", () => {
  const g = simplexGeometry([[0, 0], [1, 0], [0.5, 0.8]], 0.0, 0.1);
  for (const [i, j] of [[0, 0], [3, 2], [-1, 4], [5, -2]]) {
    const [x, y] = g.center(i, j);
    expect(g.cellOfPoint(x, y)).toEqual([i, j]);
  }
});

/** @param {string} group @param {number[]} cells @param {number[]} values */
const modelOf = (group, cells, values) => createModel({
  geometry, cells: Int32Array.from(cells), values: Float32Array.from(values), selected: null, group,
});

/** The view a widget keeps on its canvas, for the tests. @param {HTMLElement} el */
const viewOf = (el) => /** @type {any} */ (viewOfCanvas(/** @type {HTMLCanvasElement} */ (el.querySelector("canvas"))));

/**
 * Dispatch a mouse event at the center of cell (i, j).
 * @param {HTMLElement} el @param {string} type @param {number} i @param {number} j
 */
function pointAt(el, type, i, j) {
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  const view = viewOf(el);
  const [x, y] = view.toCss(view.geometry.center(i, j));
  canvas.dispatchEvent(new MouseEvent(type, { clientX: x, clientY: y }));
}

test("hovering over a cell with a value publishes its key", async () => {
  const model = modelOf("s1", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  /** @type {any[]} */
  const seen = [];
  const off = channel("s1").subscribe((e) => seen.push(e));
  pointAt(el, "mousemove", 1, 1);
  expect(seen).toContainEqual({ kind: "hover", key: "1,1" });
  off();
  cleanup();
});

test("a click publishes select and writes selected", async () => {
  const model = modelOf("s2", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  /** @type {any[]} */
  const seen = [];
  const off = channel("s2").subscribe((e) => seen.push(e));
  pointAt(el, "click", 1, 1);
  expect(seen).toContainEqual({ kind: "select", key: "1,1" });
  expect(model.get("selected")).toBe("1,1");
  off();
  cleanup();
});

test("new values replace the cells drawn", async () => {
  const model = modelOf("s3", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  model.set("cells", Int32Array.from([0, 0, 2, 1]));
  model.set("values", Float32Array.from([-5, -7]));
  expect([...viewOf(el).values.keys()].sort()).toEqual(["0,0", "2,1"]);
  cleanup();
});

test("with no cells, the triangle is drawn and nothing throws", async () => {
  const model = modelOf("s4", [], []);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  expect(viewOf(el).values.size).toBe(0);
  pointAt(el, "mousemove", 0, 0);
  cleanup();
});

test("an empty geometry draws nothing, and a geometry set later is drawn", async () => {
  const model = createModel({ geometry: {}, cells: new Int32Array(0), values: new Float32Array(0),
    selected: null, group: "s6" });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  expect(viewOf(el).geometry).toBe(null);
  model.set("geometry", geometry);
  model.set("cells", Int32Array.from([1, 1]));
  model.set("values", Float32Array.from([-2]));
  expect(viewOf(el).geometry).not.toBe(null);
  expect(viewOf(el).values.get("1,1")).toBe(-2);
  cleanup();
});

test("a geometry with no cell side draws the triangle, and no cell is found", async () => {
  const model = createModel({ geometry: { ...geometry, cell: null }, cells: new Int32Array(0),
    values: new Float32Array(0), selected: null, group: "s7" });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  expect(viewOf(el).geometry).not.toBe(null);
  expect(viewOf(el).labels).toEqual(["A", "B", "C"]);
  expect(viewOf(el).cellAt(100, 100)).toBe(null);
  cleanup();
});

test("the canvas fits the width of its host and keeps its shape", async () => {
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, modelOf("s8", [], []));
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  expect(canvas.style.width).toBe("100%");
  expect(canvas.style.maxWidth).toBe("720px");
  expect(canvas.style.height).toBe("auto");
  cleanup();
});

test("a click selects a cell, and a second click on it clears the selection", async () => {
  const model = modelOf("s9", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  /** @type {any[]} */
  const seen = [];
  const off = channel("s9").subscribe((e) => seen.push(e));
  pointAt(el, "click", 1, 1);
  expect(viewOf(el).selected).toBe("1,1");
  pointAt(el, "click", 1, 1);
  expect(seen.filter((e) => e.kind === "select")).toEqual([
    { kind: "select", key: "1,1" }, { kind: "select", key: null }]);
  expect(model.get("selected")).toBe(null);
  expect(viewOf(el).selected).toBe(null);
  off();
  cleanup();
});

test("a click where there is no cell clears the selection", async () => {
  const model = modelOf("s10", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  pointAt(el, "click", 1, 1);
  pointAt(el, "click", 9, 9);
  expect(viewOf(el).selected).toBe(null);
  expect(model.get("selected")).toBe(null);
  cleanup();
});

test("Escape on the chart clears the selection", async () => {
  const model = modelOf("s11", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  pointAt(el, "click", 1, 1);
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  expect(canvas.tabIndex).toBe(0);
  canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
  expect(viewOf(el).selected).toBe(null);
  cleanup();
});

test("a selection from another widget of the group is outlined, and the hover is kept apart", async () => {
  const model = modelOf("s12", [1, 1, 2, 2], [-10, -11]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  channel("s12").publish({ kind: "select", key: "2,2" });
  pointAt(el, "mousemove", 1, 1);
  expect(viewOf(el).selected).toBe("2,2");
  expect(viewOf(el).hover).toBe("1,1");
  cleanup();
});

test("on a screen of pixel ratio 2 the canvas has twice the pixels and the same cells", async () => {
  const saved = window.devicePixelRatio;
  Object.defineProperty(window, "devicePixelRatio", { value: 2, configurable: true });
  try {
    const model = modelOf("s13", [1, 1], [-10]);
    const el = document.createElement("div");
    const cleanup = await mount(simplex, el, model);
    const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
    expect([canvas.width, canvas.height]).toEqual([1440, 1240]);
    pointAt(el, "click", 1, 1);
    expect(model.get("selected")).toBe("1,1");
    cleanup();
  } finally {
    Object.defineProperty(window, "devicePixelRatio", { value: saved, configurable: true });
  }
});

test("the empty chart has a margin, so cells near the triangle do not move it, and it never shrinks", async () => {
  const model = modelOf("s14", [], []);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const corner = () => viewOf(el).toCss(geometry.vertices[2]);
  const before = corner();
  // A cell just outside the triangle, inside the margin.
  model.set("cells", Int32Array.from([-1, 1]));
  model.set("values", Float32Array.from([-5]));
  expect(corner()).toEqual(before);
  // A cell far outside the margin grows the frame.
  model.set("cells", Int32Array.from([12, 12]));
  model.set("values", Float32Array.from([-5]));
  const grown = corner();
  expect(grown).not.toEqual(before);
  // Fewer cells do not shrink it.
  model.set("cells", new Int32Array(0));
  model.set("values", new Float32Array(0));
  expect(corner()).toEqual(grown);
  // A new geometry starts again from the margin.
  model.set("geometry", { ...geometry, labels: ["X", "Y", "Z"] });
  expect(corner()).toEqual(before);
  cleanup();
});

test("the gap between cells is a field: a number of pixels, or automatic by the cells' size", async () => {
  const model = modelOf("s15", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const auto = viewOf(el).gapPixels();
  expect(auto).toBeGreaterThanOrEqual(1.5);
  expect(auto).toBeLessThanOrEqual(3);
  model.set("gap", 4);
  expect(viewOf(el).gapPixels()).toBe(4);
  model.set("gap", 0);
  expect(viewOf(el).gapPixels()).toBe(0);
  model.set("gap", "auto");
  model.set("geometry", { ...geometry, cell: 0.004 });
  expect(viewOf(el).gapPixels()).toBe(0);
  cleanup();
});

test("binary fields arrive as a DataView in a notebook, and read the same", async () => {
  const cells = Int32Array.from([1, 2]);
  const values = Float32Array.from([-3]);
  const model = createModel({ geometry, cells: new DataView(cells.buffer),
    values: new DataView(values.buffer), selected: null, group: "s5" });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  expect(viewOf(el).values.get("1,2")).toBe(-3);
  cleanup();
});

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./simplex.js")).toBe(block("../link.js"));
});
