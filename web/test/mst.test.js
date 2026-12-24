// The minimum spanning tree of the elites (mst.js) against Python's
// fidelity.minimum_spanning_tree and mst_extension, from the fixture of
// @hifuku/phylo's tree space.
import { describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { chooseArithmetic, openDevice } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { pairSquaredDistances } from "../../docs/app/gpu/pairs.js";
import { prepareFramework } from "../../docs/app/inputs.js";
import { readNewick } from "@hifuku/phylo/newick.js";
import { pairColumns } from "@hifuku/phylo/quartet.js";
import { elitesTree, elitesTreeOfDistances, quartetTreeInputs } from "../../docs/app/mst.js";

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

describe("the tree from the squared distances of the quartet pairs", () => {
  /** @param {string} p */
  const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));
  /** @type {any} */
  const Q = read("../fixtures/quartet_pairs.json");
  const keys = Q.keys.map((/** @type {number[]} */ c) => `${c[0]},${c[1]}`);
  const elites = keys.map((/** @type {string} */ key) => ({ key }));
  const xy = Float64Array.from(Q.x.flat());
  const n = elites.length;

  /** The links as Python's edges, by elite index, whose cells are the fixture's keys. */
  const edgesOf = (/** @type {Int32Array} */ links) => {
    const at = new Map(keys.map((/** @type {string} */ k, /** @type {number} */ i) => [k, i]));
    const out = [];
    for (let k = 0; k < links.length; k += 4) out.push([at.get(`${links[k]},${links[k + 1]}`), at.get(`${links[k + 2]},${links[k + 3]}`)]);
    return out;
  };
  describe("the inputs of the device", () => {
    const fw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
    const { globalIndex } = prepareFramework(fw);
    /** The fixture's elites with trees, each at a place of its own. */
    const placed = () => keys.map((/** @type {string} */ key, /** @type {number} */ k) =>
      ({ key, newick: Q.newick[k], place: [k / (2 * n), 0.25 + k / (4 * n)] }));
    const sha = (/** @type {ArrayBufferView} */ a) =>
      createHash("sha256").update(new Uint8Array(a.buffer, a.byteOffset, a.byteLength)).digest("hex");

    test("are the columns of Python's cloud sample, and the places on the placement's triangle", () => {
      const P = [[2, 1], [-1, 3], [0.5, -2]];
      const got = quartetTreeInputs(placed(), fw.quartet, globalIndex, P);
      expect(got.elites.map((e) => e.key)).toEqual(keys);
      expect(got.leftOut).toBe(0);
      expect(sha(got.columns.top)).toBe(Q.columns.top_sha256);
      expect(sha(got.columns.central)).toBe(Q.columns.central_sha256);
      got.elites.forEach((e, k) => {
        const [l1, l2] = e.place;
        const x = P[2][0] + l1 * (P[0][0] - P[2][0]) + l2 * (P[1][0] - P[2][0]);
        const y = P[2][1] + l1 * (P[0][1] - P[2][1]) + l2 * (P[1][1] - P[2][1]);
        expect([got.xy[2 * k], got.xy[2 * k + 1]]).toEqual([x, y]);
      });
    });

    test("leave out an elite with no tree or no place", () => {
      const elites = placed();
      elites[0].newick = "";
      elites[1].place = [NaN, 0];
      const got = quartetTreeInputs(elites, fw.quartet, globalIndex, UNIT);
      expect(got.elites.map((e) => e.key)).toEqual(keys.slice(2));
      expect(got.columns.s.length).toBe(n - 2);
      expect(got.xy.length).toBe(2 * (n - 2));
    });

    test("are refused when the elites share fewer taxa than the floor", () => {
      expect(() => quartetTreeInputs(placed(), { ...fw.quartet, min_taxa: Q.taxa.length + 1 }, globalIndex, UNIT))
        .toThrow(`the trees hold ${Q.taxa.length} taxa in common, below the ${Q.taxa.length + 1}`);
    });
  });

  /** The sum of the squared distances of a tree's edges, and of their bounds. */
  const sums = (/** @type {number[][]} */ edges, /** @type {ArrayLike<number>} */ d2) => {
    let length = 0, bound = 0;
    for (const [a, b] of edges) {
      const [i, j] = a < b ? [a, b] : [b, a];
      const p = i * n - (i * (i + 1)) / 2 + j - i - 1;
      length += d2[p];
      bound += Q.bound[p];
    }
    return { length, bound };
  };

  test("the edges are Python's, in its order, and the extension factor is Python's", () => {
    const { links, extension, elites: m } = elitesTreeOfDistances(elites, Q.squared, xy);
    expect(m).toBe(n);
    expect(edgesOf(links)).toEqual(Q.edges);
    expect(Math.abs(extension - Q.extension)).toBeLessThanOrEqual(1e-12 * Q.extension);
  });

  test("of two equally near elites, the one of lower index joins first", () => {
    const d2 = new Float64Array(6).fill(1);
    const { links } = elitesTreeOfDistances([{ key: "0,0" }, { key: "1,1" }, { key: "2,2" }, { key: "3,3" }], d2,
      [0, 0, 1, 0, 2, 0, 3, 0]);
    expect(Array.from(links)).toEqual([0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 3, 3]);
  });

  test("no elite, one elite and two elites", () => {
    const none = elitesTreeOfDistances([], [], []);
    expect(none.links.length).toBe(0);
    expect(none.elites).toBe(0);
    expect(none.extension).toBeNaN();
    const one = elitesTreeOfDistances([{ key: "0,0" }], [], [0, 0]);
    expect(one.links.length).toBe(0);
    expect(one.elites).toBe(1);
    expect(one.extension).toBeNaN();
    const two = elitesTreeOfDistances([{ key: "3,4" }, { key: "5,6" }], [2], [0, 0, 1, 0]);
    expect(Array.from(two.links)).toEqual([3, 4, 5, 6]);
    expect(two.extension).toBe(1);
  });

  test("a count of distances or positions that does not match the elites is refused", () => {
    expect(() => elitesTreeOfDistances(elites, Q.squared.slice(1), xy)).toThrow(/do not match 32 elites/);
    expect(() => elitesTreeOfDistances(elites, Q.squared, xy.slice(2))).toThrow(/do not match 32 elites/);
  });

  test("the device distances give a tree as long as the fixture's, within the bounds of its edges", async () => {
    const fw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
    const { globalIndex } = prepareFramework(fw);
    const trees = Q.newick.map((/** @type {string} */ t) => readNewick(t).tree);
    const { device } = await openDevice({ allowSoftware: true });
    const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
    const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
    const d2 = await pairSquaredDistances(device, kernels, pairColumns(trees, Q.sample, globalIndex), fw.quartet);
    const got = elitesTreeOfDistances(elites, d2, xy);
    const gotEdges = edgesOf(got.links);
    expect(gotEdges.length).toBe(n - 1);
    const a = sums(gotEdges, d2);
    const b = sums(Q.edges, Q.squared);
    const allowed = Math.max(a.bound, b.bound);
    console.log(`device tree: ${gotEdges.length - Q.edges.filter((/** @type {number[]} */ e) =>
      gotEdges.some((g) => g[0] === e[0] && g[1] === e[1])).length} edges differ; length off by ${Math.abs(a.length - b.length)} of ${allowed}`);
    expect(Math.abs(a.length - b.length)).toBeLessThanOrEqual(allowed);
    // The fixture's elites have no near-tie, so the float32 tree has the float64 tree's edges.
    /** @param {number[][]} e */
    const asSet = (e) => new Set(e.map(([i, j]) => (i < j ? `${i},${j}` : `${j},${i}`)));
    expect(asSet(gotEdges)).toEqual(asSet(Q.edges));
  });

  test("a squared distance that is not a number is refused, with the pair it belongs to", () => {
    const d2 = Float64Array.from(Q.squared);
    // The pair (2, 5) of the condensed order.
    d2[2 * n - 3 + 5 - 2 - 1] = NaN;
    expect(() => elitesTreeOfDistances(elites, d2, xy))
      .toThrow("the squared distance of elites 2 and 5 is not a number");
  });
});
