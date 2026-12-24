// A file of Newick trees as a layer of pins on the chart.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { layerFromText, looksLikeNewick, pinKey, pinOfKey, placeLayer } from "../../docs/app/layers.js";
import { geneTree, genePlacement, prepareFramework } from "../../docs/app/inputs.js";
import { locateTree } from "../../docs/app/chart.js";
import { writeNewick } from "@hifuku/phylo/newick.js";
import { restrictTree } from "@hifuku/phylo/tree.js";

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

// Dropped trees on a chart of the quartet metric: the place of a tree is its
// place on the placement of the gene that the page shows, as locate_tree
// gives it in Python (the fixture quartet_layers.json).
describe("a chart of the quartet metric places a dropped tree with the placement of the shown gene", () => {
  /** @type {any} */
  const quartetFw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
  /** @type {any} */
  const L = read("../fixtures/quartet_layers.json");
  const base = prepareFramework(quartetFw);
  const prepared = { ...base, quartet: genePlacement(quartetFw, L.gene, geneTree(quartetFw, L.gene), base.anchors) };
  /** @param {string[]} texts */
  const layerOf = (texts) => layerFromText("trees.nwk", texts.join("\n"), new Set());

  test("the placement taxa of the fixture are those of the page", () => {
    expect(prepared.quartet.taxa.map((/** @type {number} */ g) => base.taxa[g])).toEqual(L.placement_taxa);
  });

  test("each tree has the place that locate_tree gives it, within the fixture's tolerance", () => {
    expect(L.lambda_tolerance).toBeGreaterThan(0);
    const { points, missing } = placeLayer(layerOf(L.cases.map((/** @type {any} */ c) => c.newick)), prepared);
    expect(missing.size).toBe(0);
    L.cases.forEach((/** @type {any} */ c, /** @type {number} */ k) => {
      for (let a = 0; a < 2; a++) {
        expect(Math.abs(points[2 * k + a] - c.lam[a]), `tree ${k}, lambda${a + 1}`).toBeLessThanOrEqual(L.lambda_tolerance);
      }
    });
  });

  test("a taxon of a tree beyond the placement taxa is ignored", () => {
    // Every taxon of this chart is a placement taxon of the gene of the
    // fixture, so a gene with one taxon fewer gives a placement for which
    // each tree of the fixture has one extra leaf.
    const gene = geneTree(quartetFw, L.gene);
    const extra = gene.names[0];
    const narrow = restrictTree(gene, new Set(gene.names.filter((/** @type {string} */ n) => n !== extra)));
    const placement = genePlacement(quartetFw, L.gene, narrow, base.anchors);
    expect(placement.taxa.length).toBe(L.placement_taxa.length - 1);
    const text = L.cases[0].newick;
    const whole = placeLayer(layerOf([text]), { ...base, quartet: placement });
    const trimmed = restrictTree(/** @type {any} */ (layerOf([text]).trees[0].tree), new Set(narrow.names));
    const without = placeLayer(layerOf([writeNewick(trimmed)]), { ...base, quartet: placement });
    expect(whole.missing.size + without.missing.size).toBe(0);
    for (let a = 0; a < 2; a++) {
      expect(Math.abs(whole.points[a] - without.points[a])).toBeLessThanOrEqual(L.lambda_tolerance);
    }
  });

  test("a tree that lacks a placement taxon has no place, and the reason names it", () => {
    const { points, missing } = placeLayer(layerOf([L.missing.newick]), prepared);
    expect(points[0]).toBeNaN();
    expect(missing.get(0)).toBe(`it lacks 1 of the gene's placement taxa: ${L.missing.removed}`);
  });

  test("the reason names at most five of the taxa that a tree lacks", () => {
    const kept = L.placement_taxa.slice(7);
    const star = `(${kept.map((/** @type {string} */ t) => `${t}:1`).join(",")});`;
    const { missing } = placeLayer(layerOf([star]), prepared);
    expect(missing.get(0)).toBe(`it lacks 7 of the gene's placement taxa: ${L.placement_taxa.slice(0, 5).join(", ")}, ...`);
  });

  test("with no placement of a gene, no tree has a place and the reason says so", () => {
    const { points, missing } = placeLayer(layerOf([L.cases[0].newick]), base);
    expect(points[0]).toBeNaN();
    expect(missing.get(0)).toMatch(/placement/);
  });
});
