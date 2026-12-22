// The minimum spanning tree of the elites (mst.js) against Python's
// fidelity.minimum_spanning_tree and mst_extension, from the fixture of
// @hifuku/phylo's tree space.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { elitesTree } from "../../docs/app/mst.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../../packages/phylo/conformance/treespace.json", import.meta.url), "utf8"));
/** The triangle on which a place (l1, l2) is the plane's point (l1, l2). */
const UNIT = [[1, 0], [0, 1], [0, 0]];

/**
 * The fixture's cloud as elites: tree k in cell (k, 2k), placed at the
 * fixture's map point k.
 * @param {any} c
 */
const elitesOf = (c) => c.trees.map((/** @type {string} */ newick, /** @type {number} */ k) =>
  ({ key: `${k},${2 * k}`, newick, place: [c.xy[2 * k], c.xy[2 * k + 1]] }));

test("the links are Python's edges, as cell keys, and the extension factor is Python's", () => {
  for (const c of F.cases.filter((/** @type {any} */ c) => c.w === 0.5)) {
    const { links, extension, elites } = elitesTree(elitesOf(c), c.w, UNIT);
    expect(elites).toBe(c.trees.length);
    const want = [];
    for (let k = 0; k < c.edges.length; k += 2) want.push(c.edges[k], 2 * c.edges[k], c.edges[k + 1], 2 * c.edges[k + 1]);
    expect(Array.from(links)).toEqual(want);
    expect(Math.abs(extension - c.extension)).toBeLessThanOrEqual(1e-12 * c.extension);
  }
});

test("an elite with no tree or no place is left out, and fewer than two give no tree", () => {
  const c = F.cases.find((/** @type {any} */ c) => c.w === 0.5);
  const elites = elitesOf(c);
  elites[0].place = [NaN, NaN];
  elites[1].newick = "";
  const { links, elites: n } = elitesTree(elites, c.w, UNIT);
  expect(n).toBe(c.trees.length - 2);
  expect(links.length).toBe(4 * (n - 1));
  const keys = new Set(Array.from({ length: links.length / 2 }, (_, k) => `${links[2 * k]},${links[2 * k + 1]}`));
  expect(keys.has("0,0") || keys.has("1,2")).toBe(false);
  const one = elitesTree(elitesOf(c).slice(0, 1), c.w, UNIT);
  expect(one.links.length).toBe(0);
  expect(one.extension).toBeNaN();
});
