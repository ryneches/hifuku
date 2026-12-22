// @vitest-environment happy-dom
import { expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { createModel, mount } from "../host.js";
import { channel } from "../link.js";
import simplex, { linspace, niceTicks, onLongestSide, simplexGeometry, viewOf as viewOfCanvas, wendlandGrid }
  from "./simplex.js";

const geometry = { vertices: [[0, 0], [1, 0], [0.5, 0.8]], origin: 0, cell: 0.25, labels: ["A", "B", "C"] };

test("a cell maps to the plane and back", () => {
  const g = simplexGeometry([[0, 0], [1, 0], [0.5, 0.8]], 0.0, 0.1);
  for (const [i, j] of [[0, 0], [3, 2], [-1, 4], [5, -2]]) {
    const [x, y] = g.center(i, j);
    expect(g.cellOfPoint(x, y)).toEqual([i, j]);
  }
});

test("the contour view's field equals Python's wendland_grid", () => {
  /** @type {any} */
  // Vite rewrites new URL(path, import.meta.url) for the browser, so the
  // path is joined to the file's own folder.
  const here = fileURLToPath(import.meta.url).replace(/[^/]*$/, "");
  const F = JSON.parse(readFileSync(`${here}../../web/fixtures/wendland.json`, "utf8"));
  for (const c of F.cases) {
    const xs = linspace(Math.min(...c.points.map((/** @type {number[]} */ p) => p[0])),
      Math.max(...c.points.map((/** @type {number[]} */ p) => p[0])), c.n);
    const ys = linspace(Math.min(...c.points.map((/** @type {number[]} */ p) => p[1])),
      Math.max(...c.points.map((/** @type {number[]} */ p) => p[1])), c.n);
    const got = wendlandGrid(c.points, c.values, xs, ys, c.support);
    c.grid.forEach((/** @type {number|null} */ want, /** @type {number} */ k) => {
      if (want === null) expect(got[k]).toBeNaN();
      else expect(Math.abs(got[k] - want)).toBeLessThan(1e-9 * Math.abs(want));
    });
    expect(c.grid.some((/** @type {number|null} */ v) => v !== null)).toBe(true);
  }
});

test("the triangle is drawn on its longest side, with the third vertex above it", () => {
  // A tall triangle: the side from P1 to P2 is the shortest, and P3 is far
  // up; the longest side is P1 to P3.
  const tall = [[0, 0], [0.3, 0], [0.4, 1]];
  const turned = onLongestSide(tall);
  const side = (/** @type {number[][]} */ v, /** @type {number} */ a, /** @type {number} */ b) =>
    Math.hypot(v[b][0] - v[a][0], v[b][1] - v[a][1]);
  expect(side(tall, 0, 2)).toBeGreaterThan(Math.max(side(tall, 0, 1), side(tall, 1, 2)));
  // The sides keep their lengths.
  for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) expect(side(turned, a, b)).toBeCloseTo(side(tall, a, b), 12);
  // The longest side, P1 to P3, is level, and P2 is above it.
  expect(turned[2][1]).toBeCloseTo(turned[0][1], 12);
  expect(turned[1][1]).toBeGreaterThan(turned[0][1]);
  // A triangle already on its longest side is unchanged; one upside down is turned over.
  const flat = [[0, 0], [1, 0], [0.5, 0.8]];
  onLongestSide(flat).forEach((p, k) => p.forEach((x, n) => expect(x).toBeCloseTo(flat[k][n], 12)));
  const under = onLongestSide([[0, 0], [1, 0], [0.5, -0.8]]);
  expect(under[2][1]).toBeGreaterThan(under[0][1]);
});

test("turning the triangle keeps each cell in its place in the triangle", () => {
  const tall = [[0, 0], [0.3, 0], [0.1, 1]];
  const before = simplexGeometry(tall, 0, 0.1), after = simplexGeometry(onLongestSide(tall), 0, 0.1);
  for (const [i, j] of [[0, 0], [3, 2], [5, 1]]) {
    const [x, y] = after.center(i, j);
    expect(after.cellOfPoint(x, y)).toEqual([i, j]);
    // The center's distances to the vertices are the same before and after.
    const d = (/** @type {number[]} */ p, /** @type {number[][]} */ v) => v.map((q) => Math.hypot(p[0] - q[0], p[1] - q[1]));
    d(after.center(i, j), onLongestSide(tall)).forEach((x2, k) =>
      expect(x2).toBeCloseTo(d(before.center(i, j), tall)[k], 12));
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

test("each elite keeps its place, and an unknown place is left out", async () => {
  const model = modelOf("s3p", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  model.set("places", Float32Array.from([0.1, 0.2, NaN, NaN]));
  model.set("cells", Int32Array.from([0, 0, 2, 1]));
  model.set("values", Float32Array.from([-5, -7]));
  const places = viewOf(el).places;
  expect([...places.keys()]).toEqual(["0,0"]);
  expect(places.get("0,0")[0]).toBeCloseTo(0.1, 6);
  expect(places.get("0,0")[1]).toBeCloseTo(0.2, 6);
  cleanup();
});

test("the smoothed field lies between the values and does not pass through them", () => {
  const xs = linspace(0, 1, 41), ys = linspace(0, 1, 3);
  const got = wendlandGrid([[0.25, 0.5], [0.75, 0.5]], [-100, -50], xs, ys, 0.6);
  const finite = [...got].filter(Number.isFinite);
  expect(Math.min(...finite)).toBeGreaterThanOrEqual(-100 - 1e-9);
  expect(Math.max(...finite)).toBeLessThanOrEqual(-50 + 1e-9);
  // Row 1 is y = 0.5; column 10 is x = 0.25, the first point.
  expect(got[41 + 10]).toBeGreaterThan(-100);
  expect(got[41 + 10]).toBeLessThan(-75);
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

test("each gap is centered on its grid line, so the triangle's sides on the grid lie in the gaps", async () => {
  const model = modelOf("s16", [0, 0], [-10]);
  model.set("gap", 4);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  const { to } = view.frame();
  // Cell (0, 0) touches the sides l1 = 0 and l2 = 0 of the triangle.
  const drawn = view.insetCorners(0, 0, 4, to);
  const full = view.geometry.corners(0, 0).map(to);
  /** The distance from p to the line through a and b. */
  const off = (/** @type {number[]} */ p, /** @type {number[]} */ a, /** @type {number[]} */ b) =>
    Math.abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1])) / Math.hypot(b[0] - a[0], b[1] - a[1]);
  // Each side of the drawn cell is half the gap inside its grid line.
  expect(off(drawn[0], full[0], full[1])).toBeCloseTo(2, 6);
  expect(off(drawn[0], full[3], full[0])).toBeCloseTo(2, 6);
  expect(off(drawn[2], full[1], full[2])).toBeCloseTo(2, 6);
  expect(off(drawn[2], full[2], full[3])).toBeCloseTo(2, 6);
  cleanup();
});

test("the automatic gap is at most 2 pixels", async () => {
  const model = modelOf("s17", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const gap = viewOf(el).gapPixels();
  expect(gap).toBeGreaterThanOrEqual(1);
  expect(gap).toBeLessThanOrEqual(2);
  cleanup();
});

test("the anchor labels fall outside the triangle: below a horizontal base, above the apex", async () => {
  const model = modelOf("s18", [], []);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  const { to } = view.frame();
  const at = view.labelPlaces();
  const corners = geometry.vertices.map(to);
  // P1 and P2 make the horizontal base: their labels are centered below them.
  for (const k of [0, 1]) {
    expect(at[k].x).toBeCloseTo(corners[k][0], 6);
    expect(at[k].y).toBeGreaterThan(corners[k][1]);
  }
  expect(at[2].x).toBeCloseTo(corners[2][0], 6);
  expect(at[2].y).toBeLessThan(corners[2][1]);
  // A triangle with no horizontal side: each label is outside it.
  model.set("geometry", { vertices: [[0, 0], [1, 0.3], [0.2, 0.9]], origin: 0, cell: 0.25, labels: ["A", "B", "C"] });
  const tilted = viewOf(el);
  const turned = [[0, 0], [1, 0.3], [0.2, 0.9]].map(tilted.frame().to);
  /** Whether p is inside the triangle t. */
  const inside = (/** @type {number[]} */ p, /** @type {number[][]} */ t) => {
    const s = (/** @type {number[]} */ a, /** @type {number[]} */ b) =>
      Math.sign((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]));
    const d = [s(t[0], t[1]), s(t[1], t[2]), s(t[2], t[0])];
    return d.every((v) => v >= 0) || d.every((v) => v <= 0);
  };
  for (const place of tilted.labelPlaces()) expect(inside([place.x, place.y], turned)).toBe(false);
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

/**
 * A pointer event on the canvas at client position (x, y).
 * @param {HTMLElement} el @param {string} type @param {number} id @param {number} x @param {number} y
 */
const pointer = (el, type, id, x, y) => /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"))
  .dispatchEvent(new PointerEvent(type, { pointerId: id, clientX: x, clientY: y, button: 0, pointerType: "touch", bubbles: true }));

test("the home view holds the triangle grown by three niches, within its margins", async () => {
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, modelOf("z1", [], []));
  const view = viewOf(el);
  // Barycentric coordinates down to -3 cells of 0.25.
  const r = 0.75;
  const reach = [view.geometry.point(1 + 2 * r, -r), view.geometry.point(-r, 1 + 2 * r), view.geometry.point(-r, -r)]
    .map((/** @type {number[]} */ p) => view.toCss(p));
  const xs = reach.map((p) => p[0]), ys = reach.map((p) => p[1]);
  // 12 pixels at the sides, 28 at the top, and at the bottom the color
  // scale's row: 28 pixels, 4 from the edge, and 2 to spare.
  const room = [Math.min(...xs) - 12, 720 - 12 - Math.max(...xs), Math.min(...ys) - 28, 620 - 34 - Math.max(...ys)];
  for (const v of room) expect(v).toBeGreaterThanOrEqual(-1e-9);
  // The grown triangle touches the margins on its tighter axis.
  expect(Math.min(...room)).toBeCloseTo(0, 6);
  cleanup();
});

test("the wheel zooms about the pointer: the point under it stays, and the rest grows", async () => {
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, modelOf("z2", [1, 1], [-10]));
  const view = viewOf(el);
  const at = view.geometry.center(1, 1), other = view.geometry.vertices[0];
  const [x, y] = view.toCss(at);
  const span = () => Math.hypot(...[0, 1].map((k) => view.toCss(at)[k] - view.toCss(other)[k]));
  const before = span();
  const wheel = new WheelEvent("wheel", { deltaY: -200, bubbles: true, cancelable: true });
  // happy-dom's WheelEvent does not take a position, so it is set here.
  Object.defineProperties(wheel, { clientX: { value: x }, clientY: { value: y } });
  /** @type {HTMLCanvasElement} */ (el.querySelector("canvas")).dispatchEvent(wheel);
  expect(wheel.defaultPrevented).toBe(true);
  expect(view.toCss(at)[0]).toBeCloseTo(x, 9);
  expect(view.toCss(at)[1]).toBeCloseTo(y, 9);
  expect(span() / before).toBeCloseTo(Math.exp(200 * 0.002), 9);
  cleanup();
});

test("a drag pans the chart and does not select; a tap still selects", async () => {
  const model = modelOf("z3", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  const [x, y] = view.toCss(view.geometry.center(1, 1));
  pointer(el, "pointerdown", 1, x, y);
  pointer(el, "pointermove", 1, x + 30, y + 10);
  pointer(el, "pointerup", 1, x + 30, y + 10);
  el.querySelector("canvas")?.dispatchEvent(new MouseEvent("click", { clientX: x + 30, clientY: y + 10, bubbles: true }));
  expect(model.get("selected")).toBe(null);
  // The chart moved with the pointer: the cell is now under it.
  const [nx, ny] = view.toCss(view.geometry.center(1, 1));
  expect(nx).toBeCloseTo(x + 30, 9);
  expect(ny).toBeCloseTo(y + 10, 9);
  // A press that moves less than four pixels is a click.
  pointer(el, "pointerdown", 2, nx, ny);
  pointer(el, "pointermove", 2, nx + 2, ny);
  pointer(el, "pointerup", 2, nx + 2, ny);
  el.querySelector("canvas")?.dispatchEvent(new MouseEvent("click", { clientX: nx, clientY: ny, bubbles: true }));
  expect(model.get("selected")).toBe("1,1");
  cleanup();
});

test("a pinch zooms by the change of the distance between the fingers", async () => {
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, modelOf("z4", [1, 1], [-10]));
  const view = viewOf(el);
  pointer(el, "pointerdown", 1, 300, 300);
  pointer(el, "pointerdown", 2, 400, 300);
  pointer(el, "pointermove", 2, 500, 300);
  pointer(el, "pointerup", 1, 300, 300);
  pointer(el, "pointerup", 2, 500, 300);
  expect(view.zoom.k).toBeCloseTo(2, 9);
  cleanup();
});

test("the keys and the buttons zoom and fit; the fit button is off at the home view", async () => {
  const el = document.createElement("div");
  const clicks = vi.fn();
  el.addEventListener("click", clicks);
  const model = modelOf("z5", [1, 1], [-10]);
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  const fit = /** @type {HTMLButtonElement} */ (el.querySelector("[data-zoom=fit]"));
  expect(fit.disabled).toBe(true);
  canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "+", bubbles: true }));
  expect(view.zoom.k).toBeCloseTo(1.5, 9);
  expect(fit.disabled).toBe(false);
  /** @type {HTMLButtonElement} */ (el.querySelector("[data-zoom=out]")).click();
  expect(view.zoom.k).toBeCloseTo(1, 9);
  canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true }));
  expect(view.atHome()).toBe(false);
  fit.click();
  expect(view.atHome()).toBe(true);
  expect(fit.disabled).toBe(true);
  // A press of a button does not reach the host as a click beside the chart.
  expect(clicks).not.toHaveBeenCalled();
  // The zoom stops at 64.
  for (let k = 0; k < 20; k++) canvas.dispatchEvent(new KeyboardEvent("keydown", { key: "+", bubbles: true }));
  expect(view.zoom.k).toBe(64);
  // A new geometry starts again at the home view.
  model.set("geometry", { ...geometry, labels: ["X", "Y", "Z"] });
  expect(view.atHome()).toBe(true);
  expect(fit.disabled).toBe(true);
  cleanup();
});

test("the drawing takes the size and the shape the canvas is shown at, so the margin is in CSS pixels", async () => {
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, modelOf("z6", [], []));
  const view = viewOf(el);
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  /** @param {number} w @param {number} h */
  const show = (w, h) => {
    Object.defineProperty(canvas, "clientWidth", { value: w, configurable: true });
    Object.defineProperty(canvas, "clientHeight", { value: h, configurable: true });
    view.fitBuffer();
  };
  // A phone: narrow and tall.
  show(390, 550);
  expect([view.width, view.height]).toEqual([390, 550]);
  expect(view.scale()).toBe(1);
  /** The x of the corners of the triangle grown by n niches of 0.25. @param {number} n */
  const grown = (n) => {
    const r = 0.25 * n;
    return [view.geometry.point(1 + 2 * r, -r), view.geometry.point(-r, 1 + 2 * r), view.geometry.point(-r, -r)]
      .map((/** @type {number[]} */ p) => view.toCss(p)[0]);
  };
  // Narrower than 480 pixels, the home view holds the triangle grown by two
  // niches, and it fills the width but for 12 CSS pixels on each side.
  expect(Math.min(...grown(2))).toBeCloseTo(12, 6);
  expect(Math.max(...grown(2))).toBeCloseTo(390 - 12, 6);
  // From 480 pixels, by three.
  show(480, 550);
  expect(Math.min(...grown(3))).toBeCloseTo(12, 6);
  expect(Math.max(...grown(3))).toBeCloseTo(480 - 12, 6);
  // A shape beyond the limits is held at four times as tall as it is wide.
  show(100, 1000);
  expect([view.width, view.height]).toEqual([100, 400]);
  cleanup();
});

test("the ticks of the color scale are the roundest values whose labels do not touch", () => {
  const texts = (/** @type {number} */ lo, /** @type {number} */ hi) => niceTicks(lo, hi).map((t) => t.text);
  // On a bar of 150 pixels, at 6.2 pixels a character and a gap of 6: a
  // range of 10.1 puts steps of 5 74.3 pixels apart, and labels of 5
  // characters need 37; a step of 2 is 29.7 apart, too close.
  expect(texts(-1571.3, -1561.2)).toEqual(["−1570", "−1565"]);
  // A step of 0.2 is 51.7 pixels apart; labels of 7 characters need 49.4.
  expect(texts(-1565.89, -1565.31)).toEqual(["−1565.8", "−1565.6", "−1565.4"]);
  // A step of 0.02 is 33.3 pixels apart; "-0.04" needs 37.
  expect(texts(-0.04, 0.05)).toEqual(["0.00", "0.05"]);
  // A step of 500 is 63 pixels apart; a step of 200, 25.2.
  expect(texts(-48210, -47020)).toEqual(["−48000", "−47500"]);
  // Every tick is in the range, and no two labels touch.
  for (const [lo, hi] of [[-1571.3, -1561.2], [3, 3.0004], [-9e5, -1e3], [0.1, 0.9], [-1e-6, 2e-6]]) {
    const ticks = niceTicks(lo, hi);
    expect(ticks.length).toBeGreaterThanOrEqual(1);
    for (const t of ticks) expect(t.value >= lo - 1e-9 && t.value <= hi + 1e-9).toBe(true);
    const widest = Math.max(...ticks.map((t) => t.text.length)) * 10 * 0.62;
    for (let k = 1; k < ticks.length; k++) {
      expect((150 * (ticks[k].value - ticks[k - 1].value)) / (hi - lo)).toBeGreaterThanOrEqual(widest + 6);
    }
  }
  // A single value has one tick, with two decimals.
  expect(texts(-12.5, -12.5)).toEqual(["−12.50"]);
});

test("the color scale names its values, ticks round values, and marks the selected cell", async () => {
  // Two cells: the contour view needs three for its map, which happy-dom
  // cannot draw, and the scale is the same without it.
  const model = createModel({ geometry, cells: Int32Array.from([0, 0, 1, 1]),
    values: Float32Array.from([-1571.3, -1561.2]), selected: null, scale: "log-likelihood", group: "c1" });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg.simplex-scale"));
  const texts = () => Array.from(svg.querySelectorAll("text")).map((t) => t.textContent);
  expect(svg.style.display).toBe("");
  expect(texts()[0]).toBe("log-likelihood");
  // A labeled tick at -1570 and at -1565.
  expect(svg.querySelectorAll("line").length).toBe(2);
  expect(texts().slice(1)).toEqual(["−1570", "−1565"]);
  // The cells view has a continuous bar; the contour view its twelve bands.
  expect(svg.querySelectorAll("linearGradient").length).toBe(1);
  model.set("mode", "contour");
  expect(svg.querySelectorAll("rect").length).toBe(12);
  // A selected cell has a mark on the bar, at its value.
  expect(svg.querySelectorAll("path").length).toBe(0);
  channel("c1").publish({ kind: "select", key: "1,1" });
  const mark = /** @type {SVGPathElement} */ (svg.querySelector("path"));
  const x = Number(/** @type {string} */ (mark.getAttribute("d")).slice(1).split(",")[0]) + 4;
  // One row: the label, then the bar.  "log-likelihood" has 14 characters,
  // ceil(14 * 11 * 0.62) = 96 pixels, so the bar starts at 8 + 96 + 8 = 112
  // and ends 150 pixels on, and the scale is 28 pixels tall.
  expect([svg.dataset.barStart, svg.dataset.barEnd, svg.getAttribute("height")]).toEqual(["112", "262", "28"]);
  // The value of cell (1, 1) is the highest, at the bar's right end.
  expect(x).toBeCloseTo(262, 3);
  // A mark of the model for the cell moves the mark to the mark's value:
  // -1566.25 is halfway along the bar from -1571.3 to -1561.2.
  const markX = () => Number(/** @type {string} */ (svg.querySelector("path")?.getAttribute("d")).slice(1).split(",")[0]) + 4;
  model.set("mark", { key: "1,1", value: -1566.25 });
  expect(markX()).toBeCloseTo(112 + 75, 3);
  // A mark for another cell does not move it.
  model.set("mark", { key: "0,0", value: -1571.3 });
  expect(markX()).toBeCloseTo(262, 3);
  model.set("mark", null);
  // False hides the scale, and so do no values.
  model.set("scale", false);
  expect(svg.style.display).toBe("none");
  model.set("scale", "logL");
  model.set("cells", new Int32Array(0));
  model.set("values", new Float32Array(0));
  expect(svg.style.display).toBe("none");
  cleanup();
});

test("the home view keeps out of the color scale's row at the bottom, before any values come", async () => {
  const model = createModel({ geometry, cells: new Int32Array(0), values: new Float32Array(0), selected: null,
    scale: "log-likelihood", group: "c2" });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = /** @type {any} */ (viewOfCanvas(/** @type {HTMLCanvasElement} */ (el.querySelector("canvas"))));
  // The scale's 28 pixels, its offset of 4 from the edge, and 2 to spare.
  expect(view.insets.bottom).toBe(34);
  const lowest = () => {
    const { x0, x1, y0, y1 } = view.bounds, { to } = view.frame();
    return Math.max(...[[x0, y0], [x1, y0], [x0, y1], [x1, y1]].map((p) => to(p)[1]));
  };
  expect(lowest()).toBeLessThanOrEqual(view.height - 34 + 1e-9);
  // Without a scale, the margin alone: 28 pixels.
  model.set("scale", false);
  expect(view.insets.bottom).toBe(0);
  expect(lowest()).toBeLessThanOrEqual(view.height - 28 + 1e-9);
  cleanup();
});

/**
 * A model with one elite at cell (1, 1) and one layer of three trees: the
 * first at the center of cell (1, 1), the second with no place, the third at
 * the center of cell (2, 0).
 * @param {string} group
 */
const layeredModel = (group) => createModel({
  geometry, cells: Int32Array.from([1, 1]), values: Float32Array.from([-10]), selected: null, group,
  layers: [{ id: "runs.nwk", label: "runs.nwk", color: "#1f77b4", mode: "visible",
             points: [0.375, 0.375, NaN, NaN, 0.625, 0.125] }],
  pin: null,
});

/**
 * Dispatch a click at the place (lambda1, lambda2).
 * @param {HTMLElement} el @param {number} l1 @param {number} l2
 */
function clickAt(el, l1, l2) {
  const canvas = /** @type {HTMLCanvasElement} */ (el.querySelector("canvas"));
  const view = viewOf(el);
  const [x, y] = view.toCss(view.geometry.point(l1, l2));
  canvas.dispatchEvent(new MouseEvent("click", { clientX: x, clientY: y }));
}

test("the layers' pill has buttons for the elites and the anchors, and one for each layer", async () => {
  const el = document.createElement("div");
  const plain = await mount(simplex, el, modelOf("L0", [1, 1], [-10]));
  const titles = () => Array.from(/** @type {HTMLElement} */ (el.querySelector(".simplex-layers"))
    .querySelectorAll("button")).map((b) => b.title);
  expect(/** @type {HTMLElement} */ (el.querySelector(".simplex-layers")).hidden).toBe(false);
  expect(titles()).toEqual(["Elites, shown", "Anchors, shown with names and the triangle"]);
  plain();
  const cleanup = await mount(simplex, el, layeredModel("L1"));
  expect(titles()).toEqual(["Elites, shown", "Anchors, shown with names and the triangle", "runs.nwk, shown"]);
  cleanup();
});

test("with no chart the layers' pill is hidden", async () => {
  const el = document.createElement("div");
  const model = createModel({ geometry: null, cells: new Int32Array(0), values: new Float32Array(0),
    selected: null, group: "L0b" });
  const cleanup = await mount(simplex, el, model);
  expect(/** @type {HTMLElement} */ (el.querySelector(".simplex-layers")).hidden).toBe(true);
  cleanup();
});

test("the anchors' button cycles the frame: hidden, points, names, the triangle", async () => {
  const model = modelOf("F1", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const modes = [];
  for (let k = 0; k < 4; k++) {
    /** @type {HTMLButtonElement} */ (el.querySelectorAll(".simplex-layers button")[1]).click();
    modes.push(model.get("frame"));
  }
  expect(modes).toEqual(["hidden", "points", "labeled", "full"]);
  expect(viewOf(el).frameMode).toBe("full");
  cleanup();
});

test("a click on an anchor selects it as a pin, over the cell under it, while the frame shows it", async () => {
  const model = modelOf("F2", [0, 0], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  // P3 is the vertex at (l1, l2) = (0, 0), anchor 2.
  clickAt(el, 0, 0);
  expect(model.get("pin")).toEqual({ layer: "#anchors", index: 2 });
  clickAt(el, 1, 0);
  expect(model.get("pin")).toEqual({ layer: "#anchors", index: 0 });
  // Hiding the frame clears the anchor's pin, and the anchors take no clicks.
  model.set("frame", "full");
  /** @type {HTMLButtonElement} */ (el.querySelectorAll(".simplex-layers button")[1]).click();
  expect(model.get("frame")).toBe("hidden");
  expect(model.get("pin")).toBe(null);
  expect(viewOf(el).pinAt(...viewOf(el).toCss(viewOf(el).geometry.point(0, 0)))).toBe(null);
  cleanup();
});

test("the frame draws a ring at each anchor from points on, and the names from labeled on", async () => {
  const model = modelOf("F3", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  const texts = vi.fn(), arcs = vi.fn();
  const ctx = /** @type {any} */ ({ beginPath() {}, arc: arcs, stroke() {}, save() {}, restore() {},
    strokeText() {}, fillText: texts });
  const corners = view.geometry.vertices;
  for (const [mode, names] of [["hidden", 0], ["points", 0], ["labeled", 3], ["full", 3]]) {
    texts.mockClear();
    arcs.mockClear();
    view.frameMode = mode;
    view.paintFrame(ctx, corners);
    expect(texts).toHaveBeenCalledTimes(/** @type {number} */ (names));
    expect(arcs).toHaveBeenCalledTimes(mode === "hidden" ? 0 : 3);
  }
  cleanup();
});

test("the frame's triangle is dashed, and each side stops short of the anchors", async () => {
  const model = modelOf("F4", [1, 1], [-10]);
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  /** @type {number[][]} */
  const moves = [];
  /** @type {number[][]} */
  const lines = [];
  /** @type {number[][]} */
  const dashes = [];
  const ctx = /** @type {any} */ ({ beginPath() {}, stroke() {}, save() {}, restore() {},
    moveTo: (/** @type {number} */ x, /** @type {number} */ y) => moves.push([x, y]),
    lineTo: (/** @type {number} */ x, /** @type {number} */ y) => lines.push([x, y]),
    setLineDash: (/** @type {number[]} */ d) => dashes.push(d) });
  const corners = [[0, 0], [200, 0], [100, 160]];
  view.paintTriangle(ctx, corners);
  expect(moves).toHaveLength(3);
  expect(dashes).toHaveLength(1);
  expect(dashes[0].length).toBe(2);
  // Each end of a side is 10 pixels (the ring's 4 and a gap of 6) from its
  // vertex, at the scale of 1 that a canvas laid out at its size has.
  const s = view.scale();
  moves.forEach((p, k) => expect(Math.hypot(p[0] - corners[k][0], p[1] - corners[k][1])).toBeCloseTo(10 * s, 9));
  lines.forEach((p, k) => {
    const b = corners[(k + 1) % 3];
    expect(Math.hypot(p[0] - b[0], p[1] - b[1])).toBeCloseTo(10 * s, 9);
  });
  cleanup();
});

test("a layer's button cycles its mode: hidden, shown, labeled, trajectory, labeled trajectory", async () => {
  const model = layeredModel("L2");
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const modes = [];
  for (let k = 0; k < 5; k++) {
    /** @type {HTMLButtonElement} */ (el.querySelectorAll(".simplex-layers button")[2]).click();
    modes.push(model.get("layers")[0].mode);
  }
  expect(modes).toEqual(["labeled", "trajectory", "labeled-trajectory", "hidden", "visible"]);
  expect(viewOf(el).layers[0].mode).toBe("visible");
  cleanup();
});

test("a click on a pin selects the pin over the cell under it, and a second click clears it", async () => {
  const model = layeredModel("L3");
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  clickAt(el, 0.375, 0.375);
  expect(model.get("pin")).toEqual({ layer: "runs.nwk", index: 0 });
  expect(model.get("selected")).toBe(null);
  clickAt(el, 0.625, 0.125);
  expect(model.get("pin")).toEqual({ layer: "runs.nwk", index: 2 });
  clickAt(el, 0.625, 0.125);
  expect(model.get("pin")).toBe(null);
  cleanup();
});

test("a hidden layer's pins take no clicks, and the cell under them is selected", async () => {
  const model = layeredModel("L4");
  model.set("layers", model.get("layers").map((/** @type {any} */ l) => ({ ...l, mode: "hidden" })));
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  clickAt(el, 0.375, 0.375);
  expect(model.get("pin")).toBe(null);
  expect(model.get("selected")).toBe("1,1");
  cleanup();
});

test("hiding the elites hides their cells from the pointer, and the pins still take clicks", async () => {
  const model = layeredModel("L5");
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  /** @type {HTMLButtonElement} */ (el.querySelectorAll(".simplex-layers button")[0]).click();
  expect(model.get("elites")).toBe(false);
  pointAt(el, "click", 1, 0);
  expect(model.get("selected")).toBe(null);
  clickAt(el, 0.625, 0.125);
  expect(model.get("pin")).toEqual({ layer: "runs.nwk", index: 2 });
  cleanup();
});

test("selecting a cell clears the selected pin", async () => {
  const model = layeredModel("L6");
  model.set("pin", { layer: "runs.nwk", index: 2 });
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  pointAt(el, "click", 1, 1);
  // The click at the center of (1, 1) lands on pin 0, over the cell.
  expect(model.get("pin")).toEqual({ layer: "runs.nwk", index: 0 });
  // A click on a part of the cell away from the pin selects the cell.
  clickAt(el, 0.27, 0.27);
  expect(model.get("selected")).toBe("1,1");
  expect(model.get("pin")).toBe(null);
  cleanup();
});

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./simplex.js")).toBe(block("../link.js"));
});

/**
 * A model with three elites and two links between them: (1, 1) to (2, 0),
 * and (2, 0) to (0, 2).
 * @param {string} group
 */
const linkedModel = (group) => createModel({
  geometry, cells: Int32Array.from([1, 1, 2, 0, 0, 2]), values: Float32Array.from([-10, -11, -12]),
  selected: null, group, links: Int32Array.from([1, 1, 2, 0, 2, 0, 0, 2]),
  links_label: "Minimum spanning tree",
});

test("links add a button to the layers' pill, and the button shows and hides them", async () => {
  const model = linkedModel("K1");
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const pill = /** @type {HTMLElement} */ (el.querySelector(".simplex-layers"));
  expect(pill.hidden).toBe(false);
  const titles = () => Array.from(pill.querySelectorAll("button")).map((b) => b.title);
  expect(titles()).toEqual(["Elites, shown", "Anchors, shown with names and the triangle", "Minimum spanning tree, hidden"]);
  expect(viewOf(el).linksShown).toBe(false);
  /** @type {HTMLButtonElement} */ (pill.querySelectorAll("button")[2]).click();
  expect(model.get("links_shown")).toBe(true);
  expect(viewOf(el).linksShown).toBe(true);
  expect(titles()).toEqual(["Elites, shown", "Anchors, shown with names and the triangle", "Minimum spanning tree, shown"]);
  cleanup();
});

test("shown links draw one line for each link whose two ends have a value", async () => {
  const model = linkedModel("K2");
  model.set("links_shown", true);
  // A third link reaches a cell with no value, and is not drawn.
  model.set("links", Int32Array.from([1, 1, 2, 0, 2, 0, 0, 2, 0, 2, 3, 3]));
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const view = viewOf(el);
  // The simulated document has no 2D context, so a context that records.
  const lineTo = vi.fn();
  const ctx = /** @type {any} */ ({ beginPath() {}, moveTo() {}, lineTo, stroke() {}, save() {}, restore() {} });
  view.paintLinks(ctx, (/** @type {number[]} */ p) => p);
  expect(lineTo).toHaveBeenCalledTimes(2);
  // Each line ends at the other elite's point, its cell's center here.
  const ends = lineTo.mock.calls.map(([x, y]) => [x, y]);
  expect(ends).toEqual([view.geometry.center(2, 0), view.geometry.center(0, 2)]);
  lineTo.mockClear();
  model.set("links_shown", false);
  view.paintLinks(ctx, (/** @type {number[]} */ p) => p);
  expect(lineTo).not.toHaveBeenCalled();
  cleanup();
});

test("with no links the pill has no links' button", async () => {
  const model = linkedModel("K3");
  model.set("links", new Int32Array(0));
  const el = document.createElement("div");
  const cleanup = await mount(simplex, el, model);
  const titles = Array.from(/** @type {HTMLElement} */ (el.querySelector(".simplex-layers"))
    .querySelectorAll("button")).map((b) => b.title);
  expect(titles).toEqual(["Elites, shown", "Anchors, shown with names and the triangle"]);
  cleanup();
});
