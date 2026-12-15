// @vitest-environment happy-dom
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { createModel, mount } from "../host.js";
import { channel } from "../link.js";
import tree, { bestTurn, cladeKeys, equalAngleLayout, fitWithReach, frameOf, parseNewick, sceneOf } from "./tree.js";

const fresh = () => document.createElement("div");

// A hover takes effect after the pointer rests, so the tests move a clock.
beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

/** A hover on key, and a rest long enough for it to take effect. @param {string} group @param {string|null} key */
const hover = (group, key) => {
  channel(group).publish({ kind: "hover", key });
  vi.advanceTimersByTime(100);
};

/** Let every transition end. */
const settle = () => vi.advanceTimersByTime(10000);

test("the equal-angle layout places every leaf, and an edge's length is its branch length", () => {
  const { nodes, edges } = equalAngleLayout("((a:1,b:2):0.5,(c:1,d:1):0.5,e:3);");
  expect(nodes.filter((n) => n.name).map((n) => n.name).sort()).toEqual(["a", "b", "c", "d", "e"]);
  const e = /** @type {any} */ (nodes.find((n) => n.name === "e"));
  expect(Math.hypot(e.x - nodes[0].x, e.y - nodes[0].y)).toBeCloseTo(3, 10);
  expect(edges.length).toBe(nodes.length - 1);
  for (const [p, c] of edges) {
    expect(Math.hypot(nodes[c].x - nodes[p].x, nodes[c].y - nodes[p].y)).toBeCloseTo(nodes[c].length, 10);
  }
});

test("a quoted label with a quote reads back as written", () => {
  expect(parseNewick("('it''s here':1,b:2,c:3);").children[0].name).toBe("it's here");
});

test("a branch length that is not a finite number is refused", () => {
  expect(() => parseNewick("(a:x,b:1,c:1);")).toThrow(/branch length/);
  expect(() => parseNewick("(a:,b:1,c:1);")).toThrow(/branch length/);
});

test("text after the end of the tree is refused", () => {
  expect(() => parseNewick("(a:1,b:1,c:1);(d:1,e:1);")).toThrow(/after the end/);
  expect(parseNewick("(a:1,b:1,c:1);\n").children.length).toBe(3);
  expect(parseNewick("(a:1,b:1,c:1)").children.length).toBe(3);
});

test("a tree message adds a tree without sending them all again", async () => {
  const model = createModel({ trees: {}, requested: null, group: "t7" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t7").publish({ kind: "select", key: "k" });
  expect(model.get("requested")).toBe("k");
  model.receive({ kind: "tree", key: "k", entry: { newick: "(a:1,b:1,c:1);", caption: "sent" } });
  expect(el.querySelectorAll("line").length).toBe(3);
  expect(el.textContent).toContain("sent");
  cleanup();
});

/**
 * Two pointer releases on the drawing, ms apart, at nearby points.
 * @param {Element} svg @param {number} ms @param {number} [dx]
 */
const doubleTap = (svg, ms, dx = 0) => {
  svg.dispatchEvent(new PointerEvent("pointerup", { clientX: 50, clientY: 50, pointerType: "touch" }));
  vi.advanceTimersByTime(ms);
  svg.dispatchEvent(new PointerEvent("pointerup", { clientX: 50 + dx, clientY: 50, pointerType: "touch" }));
};

/** Record the downloads that the widget starts: the file name and the text. */
const downloads = () => {
  /** @type {{name: string, blob: Blob}[]} */
  const seen = [];
  /** @type {Map<string, Blob>} */
  const blobs = new Map();
  vi.spyOn(URL, "createObjectURL").mockImplementation((blob) => {
    const href = `blob:${blobs.size}`;
    blobs.set(href, /** @type {Blob} */ (blob));
    return href;
  });
  vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(/** @this {HTMLAnchorElement} */ function () {
    seen.push({ name: this.download, blob: /** @type {Blob} */ (blobs.get(this.href)) });
  });
  return seen;
};

test("a double tap on the tree downloads its Newick string, named by the stem and the key", async () => {
  const seen = downloads();
  const newick = "(a:1,b:1,c:1);";
  const model = createModel({ trees: { "3,-1": newick }, requested: null, download: "synth-geneB", group: "t20" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t20").publish({ kind: "select", key: "3,-1" });
  const svg = /** @type {Element} */ (el.querySelector("svg"));
  doubleTap(svg, 200);
  expect(seen.map((d) => d.name)).toEqual(["synth-geneB-3_-1.nwk"]);
  expect(await seen[0].blob.text()).toBe(`${newick}\n`);
  cleanup();
  vi.restoreAllMocks();
});

test("taps too far apart in time or in space, or with the download off, download nothing", async () => {
  const seen = downloads();
  const model = createModel({ trees: { k: "(a:1,b:1,c:1);" }, requested: null, group: "t21" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t21").publish({ kind: "select", key: "k" });
  const svg = /** @type {Element} */ (el.querySelector("svg"));
  doubleTap(svg, 600);
  vi.advanceTimersByTime(1000);
  doubleTap(svg, 100, 80);
  vi.advanceTimersByTime(1000);
  expect(seen).toEqual([]);
  doubleTap(svg, 100);
  expect(seen.map((d) => d.name)).toEqual(["tree-k.nwk"]);
  model.set("download", false);
  vi.advanceTimersByTime(1000);
  doubleTap(svg, 100);
  expect(seen.length).toBe(1);
  cleanup();
  vi.restoreAllMocks();
});

test("with no tree shown, a double tap downloads nothing", async () => {
  const seen = downloads();
  const model = createModel({ trees: {}, requested: null, group: "t22" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  doubleTap(/** @type {Element} */ (el.querySelector("svg")), 100);
  expect(seen).toEqual([]);
  cleanup();
  vi.restoreAllMocks();
});

test("with labels off, the tree has no leaf labels, and turning them on draws them", async () => {
  const model = createModel({ trees: { k: "(a:1,b:1,c:1);" }, requested: null, labels: false, group: "t8" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t8").publish({ kind: "select", key: "k" });
  expect(el.querySelectorAll("text").length).toBe(0);
  expect(el.querySelectorAll("line").length).toBe(3);
  model.set("labels", true);
  expect(el.querySelectorAll("text").length).toBe(3);
  cleanup();
});

const star = "(a:1,b:1,c:1,d:1);";       // four edges
const three = "(a:1,b:1,c:1);";          // three edges

test("a hover draws a tree the model holds once the pointer rests, and a quick pass draws nothing", async () => {
  const model = createModel({ trees: { k: three }, requested: null, group: "t9" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t9").publish({ kind: "hover", key: "k" });
  vi.advanceTimersByTime(40);
  channel("t9").publish({ kind: "hover", key: null });
  vi.advanceTimersByTime(200);
  expect(el.querySelectorAll("line").length).toBe(0);
  hover("t9", "k");
  expect(el.querySelectorAll("line").length).toBe(3);
  cleanup();
});

test("a new tree fades in, gently under reduced motion", async () => {
  /** @type {{opacity: number, duration: number}[]} */
  const fades = [];
  const saved = HTMLElement.prototype.animate;
  HTMLElement.prototype.animate = /** @type {any} */ (function (/** @type {any[]} */ frames, /** @type {any} */ options) {
    fades.push({ opacity: frames[0].opacity, duration: options.duration });
    return { cancel() {} };
  });
  const media = window.matchMedia;
  try {
    const model = createModel({ trees: { a: three, b: star }, requested: null, group: "t13" });
    const el = fresh();
    const cleanup = await mount(tree, el, model);
    hover("t13", "a");
    expect(fades.at(-1)).toEqual({ opacity: 0, duration: 180 });
    window.matchMedia = /** @type {any} */ ((/** @type {string} */ q) => ({ matches: q.includes("reduce") }));
    channel("t13").publish({ kind: "select", key: "b" });
    expect(fades.at(-1)).toEqual({ opacity: 0.4, duration: 120 });
    cleanup();
  } finally {
    HTMLElement.prototype.animate = saved;
    window.matchMedia = media;
  }
});

test("a hover asks for a missing tree only once the pointer rests", async () => {
  const model = createModel({ trees: {}, requested: null, group: "t10" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  /** @type {string[]} */
  const asked = [];
  model.on("change:requested", () => { if (model.get("requested")) asked.push(model.get("requested")); });
  const link = channel("t10");
  link.publish({ kind: "hover", key: "k1" });
  vi.advanceTimersByTime(100);
  link.publish({ kind: "hover", key: "k2" });
  expect(asked).toEqual([]);
  vi.advanceTimersByTime(200);
  expect(asked).toEqual(["k2"]);
  cleanup();
});

test("a selection pins the tree, and clearing it shows the hovered tree", async () => {
  const model = createModel({ trees: { s: three, h: star }, requested: null, group: "t11" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const link = channel("t11");
  link.publish({ kind: "select", key: "s" });
  hover("t11", "h");
  expect(el.querySelectorAll("line").length).toBe(3);
  link.publish({ kind: "select", key: null });
  settle();
  expect(el.querySelectorAll("line").length).toBe(4);
  cleanup();
});

test("every tree has the same stroke width and label size, whatever its shape", async () => {
  const model = createModel({ trees: { wide: "((a:5,b:5):0.1,c:5);", tall: "(a:0.1,b:0.1,(c:0.1,d:9):0.1);" },
    requested: null, labels: true, group: "t12" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  /** @type {Set<string>} */
  const widths = new Set(), sizes = new Set();
  for (const key of ["wide", "tall"]) {
    channel("t12").publish({ kind: "select", key });
    settle();
    for (const line of Array.from(el.querySelectorAll("line"))) widths.add(String(line.getAttribute("stroke-width")));
    for (const text of Array.from(el.querySelectorAll("text"))) sizes.add(String(text.getAttribute("font-size")));
  }
  expect([...widths]).toEqual(["1.25"]);
  expect([...sizes]).toEqual(["11"]);
  cleanup();
});

test("a select event draws the tree the model holds for the key", async () => {
  const model = createModel({ trees: { k1: "(a:1,b:1,c:1);" }, requested: null, group: "t1" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t1").publish({ kind: "select", key: "k1" });
  expect(el.querySelectorAll("line").length).toBe(3);
  cleanup();
});

test("the drawing carries its own stroke and size, so a host without a style sheet shows it", async () => {
  const model = createModel({ trees: { k: "(a:1,b:1,c:1);" }, requested: null, group: "t6" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t6").publish({ kind: "select", key: "k" });
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  expect(svg.style.width).toBe("100%");
  for (const line of Array.from(el.querySelectorAll("line"))) expect(line.getAttribute("stroke")).toBe("currentColor");
  for (const text of Array.from(el.querySelectorAll("text"))) expect(text.getAttribute("fill")).toBe("currentColor");
  cleanup();
});

test("a select event for a missing tree requests it, and the tree is drawn when it arrives", async () => {
  const model = createModel({ trees: {}, requested: null, group: "t2" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t2").publish({ kind: "select", key: "k2" });
  expect(model.get("requested")).toBe("k2");
  model.set("trees", { k2: { newick: "(a:1,b:1,c:1);", caption: "the elite" } });
  expect(el.querySelectorAll("line").length).toBe(3);
  expect(el.textContent).toContain("the elite");
  cleanup();
});

test("a Newick string that does not parse gives a message, and the widget keeps working", async () => {
  const model = createModel({ trees: { bad: "((a:1,b:1", good: "(a:1,b:1,c:1);" }, requested: null, group: "t3" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t3").publish({ kind: "select", key: "bad" });
  expect(el.textContent).toMatch(/could not be read/);
  channel("t3").publish({ kind: "select", key: "good" });
  expect(el.querySelectorAll("line").length).toBe(3);
  cleanup();
});

test("a caption replaces the parse message", async () => {
  const model = createModel({ trees: { k: { newick: "", caption: "The tree could not be found." } },
    requested: null, group: "t5" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t5").publish({ kind: "select", key: "k" });
  expect(el.textContent).toBe("The tree could not be found.");
  cleanup();
});

test("after its cleanup, a rendered copy no longer reacts to the channel", async () => {
  const model = createModel({ trees: { k: "(a:1,b:1,c:1);" }, requested: null, group: "t4" });
  const first = fresh(), second = fresh();
  const cleanupFirst = await mount(tree, first, model);
  const cleanupSecond = await mount(tree, second, model);
  cleanupFirst();
  channel("t4").publish({ kind: "select", key: "k" });
  expect(first.querySelectorAll("line").length).toBe(0);
  expect(second.querySelectorAll("line").length).toBe(3);
  cleanupSecond();
});

test("a tree that fits its box at the largest scale unturned is not turned", () => {
  // A 2 by 1 rectangle in a 3 by 2 box: scale min(3/2, 2/1) = 1.5 unturned.
  // A quarter turn gives min(3/1, 2/2) = 1, and a turn between gives less.
  const rect = [{ x: 0, y: 0 }, { x: 2, y: 0 }, { x: 2, y: 1 }, { x: 0, y: 1 }];
  expect(bestTurn(rect, 3, 2)).toBe(0);
  // A square fits a square box best unturned; a turn by 45 degrees makes its box root 2 wider.
  expect(bestTurn([{ x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 1 }, { x: 0, y: 1 }], 1, 1)).toBe(0);
});

test("a long tree turns along the long side of its box", () => {
  // A 10 by 0.1 bar in a box 0.1 wide and 10 tall: a quarter turn gives
  // scale min(0.1/0.1, 10/10) = 1, and any other turn makes the bar's box
  // wider than 0.1 and less.
  const bar = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 10, y: 0.1 }, { x: 0, y: 0.1 }];
  expect(Math.abs(bestTurn(bar, 0.1, 10))).toBeCloseTo(Math.PI / 2, 12);
  // The bar at 30 degrees, in a box of its own flat size, turns back by 30
  // degrees to lie flat.
  const c = Math.cos(Math.PI / 6), s = Math.sin(Math.PI / 6);
  const tilted = bar.map(({ x, y }) => ({ x: c * x - s * y, y: s * x + c * y }));
  expect(bestTurn(tilted, 10, 0.1)).toBeCloseTo(-Math.PI / 6, 12);
});

test("a thin tree in a square box lies along a diagonal, where its width and height bind equally", () => {
  // A segment of length L turned by t has a box L|cos t| by L|sin t|, so in a
  // 1 by 1 box its scale is 1 / (L max(|cos t|, |sin t|)), largest at 45 degrees.
  const segment = [{ x: 0, y: 0 }, { x: 10, y: 0 }, { x: 5, y: 1e-9 }];
  expect(Math.abs(bestTurn(segment, 1, 1))).toBeCloseTo(Math.PI / 4, 6);
});

test("the widget turns a wide tree upright in a tall drawing", async () => {
  // The equal-angle layout of this tree puts a at (5, 8.66), b at (-10, 0)
  // and c near the root: 15 wide and about 8.7 tall.
  const model = createModel({ trees: { k: "(a:10,b:10,c:0.1);" }, requested: null, labels: false, group: "t9" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  Object.defineProperties(svg, { clientWidth: { value: 100 }, clientHeight: { value: 400 } });
  channel("t9").publish({ kind: "select", key: "k" });
  const xs = [], ys = [];
  for (const line of Array.from(el.querySelectorAll("line"))) {
    xs.push(Number(line.getAttribute("x1")), Number(line.getAttribute("x2")));
    ys.push(Number(line.getAttribute("y1")), Number(line.getAttribute("y2")));
  }
  const w = Math.max(...xs) - Math.min(...xs), h = Math.max(...ys) - Math.min(...ys);
  expect(h).toBeGreaterThan(w);
  // The tree touches one pair of sides of the room inside the padding.
  const room = (/** @type {number} */ n) => n - 2 * (2 * 1.25 + 4);
  expect(Math.max(w / room(100), h / room(400))).toBeCloseTo(1, 9);
  // Unturned, the 15-wide layout would get a scale of 87 / 15 = 5.8, so its
  // longest edge, of length 10, would be 58 pixels long.
  const longest = Math.max(...Array.from(el.querySelectorAll("line")).map((l) => Math.hypot(
    Number(l.getAttribute("x2")) - Number(l.getAttribute("x1")),
    Number(l.getAttribute("y2")) - Number(l.getAttribute("y1")))));
  expect(longest).toBeGreaterThan(58 * 1.5);
  cleanup();
});

/** The clade keys of a Newick string, sorted. @param {string} newick */
const keysOf = (newick) => {
  const { nodes, edges } = equalAngleLayout(newick);
  return [...cladeKeys(nodes, edges).keys].sort();
};

test("one unrooted tree written from two roots has the same clade keys", () => {
  // Rooted at leaf a, both strings have the clades {b, c, d} and {c, d}.
  const sep = "\u0000";
  const keys = keysOf("(a:1,b:1,(c:1,d:1):1);");
  expect(keysOf("((b:1,a:1):1,d:1,c:1);")).toEqual(keys);
  expect(keys).toEqual(["a", "b", ["b", "c", "d"].join(sep), "c", ["c", "d"].join(sep), "d"].sort());
});

// ((a,b),(c,d),e) and ((a,c),(b,d),e) share the five leaf edges and the
// edge {a} | {b, c, d, e} at the root's side of a, and differ in two
// splits each: ab|cde and cd|abe against ac|bde and bd|ace.
const before = "((a:1,b:1):1,(c:1,d:1):1,e:1);", after = "((a:1,c:1):1,(b:1,d:1):1,e:1);";

test("a transition keeps the shared splits and fades the others out and in", () => {
  const a = frameOf(before, 400, 300, false), b = frameOf(after, 400, 300, false);
  const counts = { [-1]: 0, 0: 0, 1: 0 };
  for (const edge of sceneOf(a, b).edges) counts[edge.change]++;
  expect(counts).toEqual({ [-1]: 2, 0: 5, 1: 2 });
  // The same tree, written from another root, changes nothing.
  const same = frameOf("(e:1,(d:1,c:1):1,(b:1,a:1):1);", 400, 300, false);
  expect(sceneOf(a, same).edges.every((edge) => edge.change === 0)).toBe(true);
  // A shared edge ends at the spots of the second tree.
  for (const edge of sceneOf(a, b).edges.filter((e) => e.change === 0)) {
    expect([...b.spots.values()]).toContainEqual(edge.child.to);
    expect([...b.spots.values()]).toContainEqual(edge.parent.to);
  }
});

test("a new tree takes the mirror image of its drawing that is nearest the last one", () => {
  const a = frameOf(before, 400, 300, false);
  // The same tree, mirrored left to right, as the last frame.
  const mirrored = { ...a, spots: new Map([...a.spots].map(([k, s]) => [k, { ...s, x: 400 - s.x }])) };
  const b = frameOf(before, 400, 300, false, mirrored);
  for (const [key, spot] of mirrored.spots) {
    const now = /** @type {any} */ (b.spots.get(key));
    expect(now.x).toBeCloseTo(spot.x, 9);
    expect(now.y).toBeCloseTo(spot.y, 9);
  }
});

test("a new tree moves in from the last, and the changed edges glow and fade", async () => {
  const model = createModel({ trees: { p: before, q: after }, requested: null, labels: false, group: "t14" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t14").publish({ kind: "select", key: "p" });
  expect(el.querySelectorAll("line.change").length).toBe(0);
  channel("t14").publish({ kind: "select", key: "q" });
  // Seven edges of the first tree and the two new splits of the second, and
  // a band of color under each of the four changed edges.
  expect(el.querySelectorAll("line.edge").length).toBe(9);
  expect(el.querySelectorAll("line.change").length).toBe(4);
  vi.advanceTimersByTime(300);
  const glow = Number(el.querySelector("line.change")?.getAttribute("opacity"));
  expect(glow).toBeGreaterThan(0.9);
  settle();
  expect(el.querySelectorAll("line.change").length).toBe(0);
  expect(el.querySelectorAll("line.edge").length).toBe(7);
  cleanup();
});

test("a new tree for the selected key, after the trees are cleared and sent again, moves in", async () => {
  const model = createModel({ trees: { k: before }, requested: null, labels: false, group: "t17" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t17").publish({ kind: "select", key: "k" });
  // A host that clears the trees at a checkpoint; the widget keeps its drawing and asks again.
  model.set("trees", {});
  expect(model.get("requested")).toBe("k");
  expect(el.querySelectorAll("line.edge").length).toBe(7);
  model.set("trees", { k: after });
  expect(el.querySelectorAll("line.change").length).toBe(4);
  settle();
  // The same tree sent again draws it at once.
  model.set("trees", {});
  model.set("trees", { k: after });
  expect(el.querySelectorAll("line.change").length).toBe(0);
  cleanup();
});

test("a click that selects the item whose tree is moving in lets the transition go on", async () => {
  const model = createModel({ trees: { p: before, q: after }, requested: null, labels: false, group: "t18" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  hover("t18", "p");
  settle();
  hover("t18", "q");
  vi.advanceTimersByTime(100);
  const first = el.querySelector("line.edge");
  const was = Number(el.querySelector("line.change")?.getAttribute("opacity"));
  channel("t18").publish({ kind: "select", key: "q" });
  // The same elements, still in the transition, and the glow still rising.
  expect(el.querySelector("line.edge")).toBe(first);
  expect(el.querySelectorAll("line.change").length).toBe(4);
  vi.advanceTimersByTime(100);
  expect(Number(el.querySelector("line.change")?.getAttribute("opacity"))).toBeGreaterThan(was);
  settle();
  expect(el.querySelectorAll("line.edge").length).toBe(7);
  cleanup();
});

test("the drawing fits the room that the drawing has once its caption is shown", async () => {
  const model = createModel({ trees: { p: { newick: before, caption: "a caption of two lines" },
    q: { newick: after, caption: "another caption of two lines" } }, requested: null, labels: false, group: "t19" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  const note = /** @type {HTMLElement} */ (el.querySelector(".note"));
  // As in a column of fixed height: a caption of two lines leaves the drawing less room.
  Object.defineProperties(svg, { clientWidth: { value: 448 },
    clientHeight: { get: () => (/two lines/.test(note.textContent ?? "") ? 132 : 180) } });
  for (const key of ["p", "q"]) {
    channel("t19").publish({ kind: "select", key });
    settle();
    expect(svg.getAttribute("viewBox")).toBe("0 0 448 132");
    for (const line of Array.from(el.querySelectorAll("line"))) {
      for (const a of ["y1", "y2"]) expect(Number(line.getAttribute(a))).toBeLessThanOrEqual(132);
    }
  }
  cleanup();
});

test("a host that resizes the drawing in the same task as a select gets a drawing that fits", async () => {
  const model = createModel({ trees: { p: before, q: after }, requested: null, labels: false, group: "t20" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  let room = 180;
  Object.defineProperties(svg, { clientWidth: { value: 448 }, clientHeight: { get: () => room } });
  // The host's own subscriber runs after the widget's, as the browser
  // application's does when it names the selected niche beside the heading.
  const off = channel("t20").subscribe((event) => { if (event.kind === "select") room = 132; });
  for (const key of ["p", "q"]) {
    room = 180;
    channel("t20").publish({ kind: "select", key });
    settle();
    expect(svg.getAttribute("viewBox")).toBe("0 0 448 132");
  }
  off();
  cleanup();
});

test("a drawing whose size depends on the last drawing is drawn again at most three times", async () => {
  const model = createModel({ trees: { p: before }, requested: null, labels: false, group: "t21" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  let draws = 0;
  const set = svg.setAttribute.bind(svg);
  svg.setAttribute = (name, value) => { if (name === "viewBox") draws++; set(name, value); };
  Object.defineProperties(svg, { clientWidth: { value: 448 }, clientHeight: { get: () => 100 + 10 * draws } });
  channel("t21").publish({ kind: "select", key: "p" });
  settle();
  expect(draws).toBe(4);
  cleanup();
});

test("the fit with labels is the largest scale at which the points and their reach fit", () => {
  // Points at x = 0 and x = 1, one reaching 2 to the left and the other 10
  // to the right, in a box 100 wide: k + 2 + 10 = 100, so k = 88, and the
  // extent from -2 to 98 is centered at ox = 2.
  const reach = [{ left: 2, right: 0, up: 1, down: 1 }, { left: 0, right: 10, up: 1, down: 1 }];
  const fit = fitWithReach([0, 1], [0, 0], reach, 100, 50);
  expect(fit.k).toBeCloseTo(88, 9);
  expect(fit.ox).toBeCloseTo(2, 9);
  expect(fit.oy).toBeCloseTo(25, 9);
  // Reach that cannot fit leaves a fifth of the scale without reach.
  expect(fitWithReach([0, 1], [0, 0], reach, 10, 50).k).toBeCloseTo(0.2 * 10, 9);
});

test("with labels in a short, wide drawing, the labels stay inside it and the tree keeps its room", async () => {
  const model = createModel({ trees: { k: "((alpha:1,beta:1):1,(gamma:1,delta:1):1,epsilon:1);" },
    requested: null, labels: true, group: "t22" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  const svg = /** @type {SVGSVGElement} */ (el.querySelector("svg"));
  Object.defineProperties(svg, { clientWidth: { value: 407 }, clientHeight: { value: 120 } });
  channel("t22").publish({ kind: "select", key: "k" });
  settle();
  // Without a canvas the widget takes 0.6 of the font size for each character.
  for (const text of Array.from(el.querySelectorAll("text"))) {
    const x = Number(text.getAttribute("x")), y = Number(text.getAttribute("y"));
    const width = (text.textContent ?? "").length * 11 * 0.6;
    const [left, right] = text.getAttribute("text-anchor") === "end" ? [x - width, x] : [x, x + width];
    expect(left).toBeGreaterThanOrEqual(-1e-6);
    expect(right).toBeLessThanOrEqual(407 + 1e-6);
    expect(y).toBeLessThanOrEqual(120);
    expect(y).toBeGreaterThanOrEqual(0);
  }
  // A margin of 55 pixels on each side left the tree 10 pixels of height.
  const ys = Array.from(el.querySelectorAll("line.edge")).flatMap((l) => [Number(l.getAttribute("y1")), Number(l.getAttribute("y2"))]);
  expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(80);
  cleanup();
});

test("with a duration of 0, or under reduced motion, a new tree is drawn at once", async () => {
  const media = window.matchMedia;
  try {
    const model = createModel({ trees: { p: before, q: after }, requested: null, labels: false, duration: 0, group: "t15" });
    const el = fresh();
    const cleanup = await mount(tree, el, model);
    channel("t15").publish({ kind: "select", key: "p" });
    channel("t15").publish({ kind: "select", key: "q" });
    expect(el.querySelectorAll("line.change").length).toBe(0);
    expect(el.querySelectorAll("line.edge").length).toBe(7);
    model.set("duration", 600);
    window.matchMedia = /** @type {any} */ ((/** @type {string} */ q) => ({ matches: q.includes("reduce") }));
    channel("t15").publish({ kind: "select", key: "p" });
    expect(el.querySelectorAll("line.change").length).toBe(0);
    cleanup();
  } finally {
    window.matchMedia = media;
  }
});

test("a sideways drag sets the transition's length, and plays the last transition again", async () => {
  const model = createModel({ trees: { p: before, q: after }, requested: null, labels: false, group: "t16" });
  const el = fresh();
  const cleanup = await mount(tree, el, model);
  channel("t16").publish({ kind: "select", key: "p" });
  channel("t16").publish({ kind: "select", key: "q" });
  settle();
  const svg = /** @type {Element} */ (el.querySelector("svg"));
  const at = (/** @type {string} */ type, /** @type {number} */ x) =>
    svg.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: 50, pointerType: "mouse", button: 0 }));
  at("pointerdown", 100);
  // 80 pixels to the right halves the length; 160 to the left would make it four times as long.
  at("pointermove", 180);
  expect(model.get("duration")).toBe(300);
  expect(el.querySelector(".note")?.textContent).toMatch(/^Transition 0\.30 s/);
  at("pointerup", 180);
  expect(el.querySelectorAll("line.change").length).toBe(4);
  expect(el.querySelector(".note")?.textContent).not.toMatch(/Transition/);
  settle();
  at("pointerdown", 100);
  at("pointermove", -1000);
  expect(model.get("duration")).toBe(6000);
  at("pointerup", -1000);
  cleanup();
});

test("the link block is the same as widgets/link.js", () => {
  const block = (/** @type {string} */ p) => {
    const t = readFileSync(new URL(p, import.meta.url), "utf8");
    return t.slice(t.indexOf("// link begin"), t.indexOf("// link end"));
  };
  expect(block("./tree.js")).toBe(block("../link.js"));
});
