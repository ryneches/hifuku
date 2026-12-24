// The quartet metric against hifuku.metric.quartet, from the fixture that
// scripts/phylo_conformance.py writes.  The sample rows, the topologies and
// the lengths are equal to Python's: the rows are a function of integers,
// and the lengths are sums in the order of Python's parent walk.  A distance
// uses exp, log and log1p, which ECMA-262 lets approximate, so it is within
// the bound of two float64 readings (precision.quartet_distance_error).
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { anchorDistances, anchorTable, bounded, distanceMatrix, quartetColumns, quartetDistance,
  sampleRows, sampleSeed } from "@hifuku/phylo/quartet.js";
import { readNewick } from "@hifuku/phylo/newick.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../conformance/quartet.json", import.meta.url), "utf8"));
const globalIndex = new Map(F.taxa.map((/** @type {string} */ name, /** @type {number} */ i) => [name, i]));

describe("the bounded draw is quartet_reference.bounded", () => {
  test("words at the rejection limit and above it are rejected, and the words below are not", () => {
    // Each bound has a case at and above its limit, unless the limit is 2^64.
    expect(F.bounded.filter((/** @type {any} */ c) => c.read > 1).length).toBeGreaterThan(5);
    for (const c of F.bounded) {
      const words = c.words.map(BigInt);
      let read = 0;
      const next = () => words[read++];
      expect(bounded(next, c.m), `m ${c.m}, words ${c.words}`).toBe(c.value);
      expect(read, `m ${c.m}, words ${c.words}`).toBe(c.read);
    }
  });
});

describe("the sample is quartet_reference.sample", () => {
  for (const [k, c] of F.samples.entries()) {
    test(`set ${k} (${new Set(c.taxa).size} taxa, n ${c.n})`, () => {
      const salt = BigInt(c.salt);
      expect(sampleSeed(c.taxa, salt).toString()).toBe(c.seed);
      expect(sampleRows(c.taxa, c.n, salt)).toEqual(c.rows);
    });
  }

  test("the order and repeats of the taxa do not change it", () => {
    const c = F.samples.find((/** @type {any} */ s) => s.rows.length > 10);
    const shuffled = [...c.taxa].reverse().concat(c.taxa.slice(0, 3));
    expect(sampleRows(shuffled, c.n, BigInt(c.salt))).toEqual(c.rows);
  });

  test("a smaller sample is a prefix of a larger one", () => {
    const c = F.samples.find((/** @type {any} */ s) => s.taxa.length === 61);
    const salt = BigInt(c.salt);
    expect(sampleRows(c.taxa, 40, salt)).toEqual(sampleRows(c.taxa, 400, salt).slice(0, 40));
  });
});

describe("quartetColumns is quartet_columns", () => {
  for (const [k, c] of F.columns.entries()) {
    test(`tree ${k} (${c.rows.length} quartets)`, () => {
      const cols = quartetColumns(readNewick(c.tree).tree, c.rows, globalIndex);
      expect(Array.from(cols.topology)).toEqual(c.topology);
      expect(Array.from(cols.central)).toEqual(c.central);
      expect(Array.from(cols.pendant)).toEqual(c.pendant);
    });
  }

  test("a quartet of a taxon the tree does not hold is refused", () => {
    const tree = readNewick(F.columns[1].tree).tree;
    expect(() => quartetColumns(tree, [[0, 1, 2, 3]], globalIndex)).toThrow(/does not hold/);
  });
});

test("anchorTable is QuartetMetric.anchor_table", () => {
  const t = F.table;
  const anchors = t.anchors.map((/** @type {string} */ text) => readNewick(text).tree);
  const table = anchorTable(anchors, t.rows, t.k, globalIndex);
  expect(table.topology.map((row) => Array.from(row))).toEqual(t.topology);
  expect(table.x.map((row) => Array.from(row))).toEqual(t.x);
  expect(table.s).toEqual(t.s);
});

describe("quartetDistance is QuartetMetric.distance within two float64 bounds", () => {
  for (const [k, c] of F.distances.entries()) {
    test(`pair ${k} (${c.n_quartets} quartets, rho ${c.rho})`, () => {
      const t1 = readNewick(c.a).tree;
      const t2 = readNewick(c.b).tree;
      const options = { k: c.k, rho: c.rho, n: c.n, salt: BigInt(c.salt), globalIndex };
      const d = quartetDistance(t1, t2, options);
      expect(Math.abs(d - c.d), `d ${d} against ${c.d}`).toBeLessThanOrEqual(c.bound);
    });
  }

  test("trees that share fewer than four taxa have no distance", () => {
    const a = readNewick("((q0:1,q1:1):1,(q2:1,q3:1):1);").tree;
    const b = readNewick("((q0:1,q1:1):1,(q2:1,q60:1):1);").tree;
    expect(quartetDistance(a, b, { k: 1, rho: 0, n: 10, salt: 1n, globalIndex })).toBeNaN();
  });

  test("distanceMatrix and anchorDistances give the pair distances on one sample", () => {
    const t = F.table;
    const anchors = t.anchors.map((/** @type {string} */ text) => readNewick(text).tree);
    const D = distanceMatrix(anchors, t.rows, t.k, 0.3, globalIndex);
    const table = anchorTable(anchors, t.rows, t.k, globalIndex);
    const toAnchors = anchorDistances(anchors[0], table, t.k, 0.3, globalIndex);
    expect(D[0][0]).toBe(0);
    expect(D[0][1]).toBe(D[1][0]);
    expect(toAnchors[0]).toBe(0);
    expect(toAnchors[1]).toBe(D[0][1]);
    expect(toAnchors[2]).toBe(D[0][2]);
  });
});
