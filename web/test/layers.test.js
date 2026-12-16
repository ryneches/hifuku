// A file of Newick trees as a layer of pins on the chart.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { layerFromText, looksLikeNewick, pinKey, pinOfKey, placeLayer } from "../../docs/app/layers.js";
import { geneTree, prepareFramework } from "../../docs/app/inputs.js";
import { locateTree } from "../../docs/app/chart.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
/** @type {any} */
const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");

/** The Newick text of a tree, with its branch lengths. @param {any} t */
function newickOf(t) {
  /** @type {string[][]} */
  const kids = Array.from({ length: t.nNodes }, () => []);
  for (let v = 0; v < t.nNodes - 1; v++) kids[t.parent[v]].push(String(v));
  /** @param {number} v @returns {string} */
  const text = (v) => (v < t.nLeaves ? t.names[v] : `(${kids[v].map((c) => text(Number(c))).join(",")})`)
    + (v === t.nNodes - 1 ? "" : `:${t.edge[v]}`);
  return `${text(t.nNodes - 1)};`;
}

test("each tree of a file has its place, as locateTree gives it, and a tree with no place says why", () => {
  const prepared = prepareFramework(fw);
  const trees = Object.keys(fw.alignments).slice(0, 2).map((g) => geneTree(fw, g));
  const text = `${newickOf(trees[0])}\n((T01,Stranger),T02,T03);\n${newickOf(trees[1])}\n`;
  const layer = layerFromText("runs.nwk", text, new Set());
  expect(layer.trees.length).toBe(3);
  const { points, missing } = placeLayer(layer, prepared);
  // The trees as read back from their Newick texts have the places of the
  // trees themselves.
  [[0, trees[0]], [2, trees[1]]].forEach(([k, t]) => {
    const place = /** @type {any} */ (locateTree(/** @type {any} */ (t), prepared.anchors,
      prepared.chart.vertices, prepared.metric));
    const n = /** @type {number} */ (k);
    expect([points[2 * n], points[2 * n + 1]]).toEqual([place.lambda[0], place.lambda[1]]);
  });
  expect(points[2]).toBeNaN();
  expect(missing.get(1)).toMatch(/Stranger/);
});

test("a second file of the same name gets an id of its own, and the next color", () => {
  const a = layerFromText("runs.nwk", "(a,b,c);", new Set());
  const b = layerFromText("runs.nwk", "(a,b,c);", new Set([a.id]));
  expect(b.id).toBe("runs.nwk (2)");
  expect(b.color).not.toBe(a.color);
});

test("a pin's key names its layer and index, and does not look like a niche's", () => {
  const key = pinKey("a/b.nwk", 12);
  expect(pinOfKey(key)).toEqual({ layer: "a/b.nwk", index: 12 });
  expect(pinOfKey("3,4")).toBe(null);
  expect(pinOfKey(null)).toBe(null);
});

test("a file is taken as Newick when it starts with a parenthesis", () => {
  expect(looksLikeNewick("\n  ((a,b),c);")).toBe(true);
  expect(looksLikeNewick(">seq1\nACGT\n")).toBe(false);
});

test("a file whose trees start with a rooting comment is Newick, and each tree is read", () => {
  const text = "[&R] ((a:1,b:2):3,c:4);\n[&U] [another comment]\n((a:1,c:2):3,b:4);\n";
  expect(looksLikeNewick(text)).toBe(true);
  const layer = layerFromText("rooted.nwk", text, new Set());
  expect(layer.trees.map((t) => t.error)).toEqual([null, null]);
  expect(layer.trees.map((t) => t.tree?.names)).toEqual([["a", "b", "c"], ["a", "c", "b"]]);
  expect(looksLikeNewick("[an unclosed comment")).toBe(false);
});
