// The quartet framework build in the page against `hifuku charts --metric
// quartet`: the scale constant k_F of the anchor trees, the distance, the
// quality and the quality floor of each pair of anchors, and the chart
// table, the chosen charts and the gene assignment.  Python's values,
// with the bound on two float64 readings of each, are the fixture
// quartet_build.json, which web_export.py writes.  The anchor trees are the
// neighbor-joining trees of the alignments of the example, as the page builds
// them.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import {
  assessPair, lengthGroups, meanTotalLength, placementTaxa, quartetColumns, sampleRows,
  scaleConstant, treeTerms,
} from "@hifuku/phylo/quartet.js";
import { assignGenes, chartTable, selectCharts, unplaced } from "../../docs/app/charts.js";
import { geneTree } from "../../docs/app/inputs.js";
import { sha256Hex } from "../../docs/app/digest.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/quartet_build.json");
/** @type {any} */
const fw = read("../../docs/app/data/examples/ncldv_markers_quartet/framework.json");
const Q = fw.quartet;
const SALT = BigInt(Q.salt);
const globalIndex = new Map(F.taxa.map((/** @type {string} */ t, /** @type {number} */ i) => [t, i]));
const trees = F.labels.map((/** @type {string} */ label) => geneTree(fw, label));
const options = { n: Q.n, salt: SALT, xStar: Q.x_star, globalIndex };

/** The sample of a tree's own taxa. @param {any} tree */
const ownRows = (tree) =>
  sampleRows(tree.names.slice(0, tree.nLeaves).map((/** @type {string} */ t) => globalIndex.get(t)), Q.n, SALT);

describe("the scale constant", { timeout: 600000 }, () => {
  test("of the anchors is Python's k_F within its bound", () => {
    const k = scaleConstant(trees, options);
    expect(Math.abs(k - F.k.value)).toBeLessThanOrEqual(F.k.k_bound * F.k.value);
  });

  test("is built from each anchor's s and mean central length on its own sample", () => {
    trees.forEach((/** @type {any} */ tree, /** @type {number} */ i) => {
      const want = F.k.anchors[F.labels[i]];
      const rows = ownRows(tree);
      const { central, pendant } = quartetColumns(tree, rows, globalIndex);
      expect(rows.length).toBe(want.n);
      const s = meanTotalLength(central, pendant);
      const cBar = central.reduce((a, b) => a + b, 0) / central.length;
      expect(Math.abs(s - want.s)).toBeLessThanOrEqual(want.s_bound * want.s);
      expect(Math.abs(cBar - want.c_bar)).toBeLessThanOrEqual(want.c_bar_bound * want.c_bar);
    });
  });

  test("is refused, with the anchor named, when an anchor has no resolved quartet", () => {
    const star = { ...trees[1], edge: trees[1].edge.map((/** @type {number} */ e, /** @type {number} */ v) =>
      (v >= trees[1].nLeaves ? 0 : e)) };
    expect(() => scaleConstant([trees[0], star], { ...options, labels: ["a", "b"] }))
      .toThrow("anchor 'b' has no resolved quartet in its sample: every sampled central length is zero");
    expect(() => scaleConstant([star], options))
      .toThrow("anchor 0 has no resolved quartet in its sample: every sampled central length is zero");
  });

  test("is refused without an anchor", () => {
    expect(() => scaleConstant([], options)).toThrow("the scale constant needs at least one anchor tree");
  });
});

describe("the pair assessment", { timeout: 600000 }, () => {
  const C = fw.constants;
  // The page's own k_F, which is within k_bound of Python's; the bounds of
  // the pair cover a second reading with such a k_F.
  const k = scaleConstant(trees, options);
  const pairOptions = {
    k, rho: Q.rho, n: Q.n, salt: SALT, delta: C.quartet_quality_delta,
    bins: C.quartet_floor_bins, globalIndex,
  };

  test("puts each quartet of each tree in Python's length group", async () => {
    for (const p of F.pairs) {
      const [i, j] = p.pair;
      const shared = placementTaxa(trees[i].names.slice(0, trees[i].nLeaves), [trees[j]], globalIndex);
      expect(shared, `the shared taxa of ${p.labels}`).toEqual(p.taxa_global);
      const rows = sampleRows(shared, Q.n, SALT);
      expect(rows.length).toBe(p.n);
      for (const [side, t] of [i, j].entries()) {
        const { topology, x } = treeTerms(trees[t], rows, k, globalIndex);
        const labels = lengthGroups(topology, x, C.quartet_floor_bins);
        const digest = await sha256Hex(new Uint8Array(Int32Array.from(labels).buffer));
        expect(digest, `the length groups of ${p.labels[side]} in the pair ${p.labels}`)
          .toBe(p.groups_digest[side]);
        expect(new Set(labels.filter((g) => g >= 0)).size).toBe(p.groups[side]);
      }
    }
  });

  test("of each pair is Python's distance, quality and floor within their bounds", () => {
    for (const p of F.pairs) {
      const [i, j] = p.pair;
      const got = assessPair(trees[i], trees[j], pairOptions);
      const name = `the pair ${p.labels}`;
      expect(got.taxa, name).toEqual(p.taxa_global);
      expect(Math.abs(got.dist - p.dist), name).toBeLessThanOrEqual(p.dist_bound);
      expect(Math.abs(got.qual - p.qual), name).toBeLessThanOrEqual(p.qual_bound);
      if (p.floor === null) {
        expect(got.floor, name).toBe(Infinity);
      } else {
        expect(Math.abs(got.floor - p.floor), name).toBeLessThanOrEqual(p.floor_bound);
      }
      expect(got.qual > got.floor, name).toBe(p.passes);
    }
  });

  /**
   * A copy of a tree that holds only its first `keep` taxa under their own
   * names; the other leaves take names that no anchor holds.
   * @param {any} tree @param {number} keep @param {Map<string, number>} index
   */
  const keepTaxa = (tree, keep, index) => {
    const names = tree.names.map((/** @type {string} */ name, /** @type {number} */ v) => {
      if (v >= tree.nLeaves || v < keep) return name;
      const other = `not shared ${v}`;
      if (!index.has(other)) index.set(other, index.size);
      return other;
    });
    return { ...tree, names };
  };

  test("is (NaN, 0, Infinity) for a pair that shares fewer than four taxa", () => {
    const index = new Map(globalIndex);
    const got = assessPair(trees[0], keepTaxa(trees[1], 3, index), { ...pairOptions, globalIndex: index });
    expect(got.taxa.length).toBe(3);
    expect(got.dist).toBeNaN();
    expect(got.qual).toBe(0);
    expect(got.floor).toBe(Infinity);
  });

  test("measures a pair below the floor of shared taxa, as QuartetMetric.assess does", () => {
    const index = new Map(globalIndex);
    const keep = C.quartet_min_taxa - 1;
    const got = assessPair(trees[0], keepTaxa(trees[1], keep, index), { ...pairOptions, globalIndex: index });
    expect(got.taxa.length).toBeLessThan(C.quartet_min_taxa);
    expect(Number.isFinite(got.dist)).toBe(true);
    expect(got.qual).toBeGreaterThanOrEqual(0);
    expect(got.qual).toBeLessThanOrEqual(1);
    expect(got.floor).toBeGreaterThan(0);
  });

  test("refuses a false-pass level outside (0, 1)", () => {
    expect(() => assessPair(trees[0], trees[1], { ...pairOptions, delta: 1 }))
      .toThrow("delta must be in (0, 1), not 1");
  });
});

describe("the chart table", { timeout: 600000 }, () => {
  const C = fw.constants;
  const T = F.triples;
  const metric = {
    kind: /** @type {"quartet"} */ ("quartet"), globalIndex,
    quartet: { k: scaleConstant(trees, options), rho: Q.rho, n: Q.n, salt: SALT,
               delta: C.quartet_quality_delta, bins: C.quartet_floor_bins, minTaxa: C.quartet_min_taxa },
  };
  const numerics = { maxSweeps: C.jacobi_max_sweeps, smacofIters: C.smacof_iters, smacofTol: C.smacof_tol };
  const table = chartTable(trees, F.labels, metric, numerics);
  // The selection tolerance and the misfit argmin have no rounding bound,
  // because SMACOF stops iteratively; the fixture records their margins, and
  // the choices must be Python's.
  const { rows } = selectCharts(table, { tol: C.selection_tol, qMin: C.anchor_q_min,
                                         bFracMin: C.b_frac_threshold, ...numerics });

  test("holds the triples of Python's table and the floor of each pair", () => {
    expect(table.triples).toEqual(T.triples);
    for (const p of F.pairs) {
      const [i, j] = p.pair;
      expect(/** @type {number[][]} */ (table.floor)[i][j] < table.B[i][j], `the pair ${p.labels}`).toBe(p.passes);
    }
  });

  test("chooses Python's charts, in Python's order", () => {
    expect(rows).toEqual(T.chosen);
  });

  test("measures each gene on each chosen chart within Python's misfit and its bound", () => {
    table.genes.forEach((gene, g) => {
      T.chosen.forEach((/** @type {number} */ r, /** @type {number} */ c) => {
        const want = T.misfit[g][c];
        const got = table.fit[g][r];
        const name = `gene ${gene} on row ${r}`;
        if (want === null) {
          expect(got, name).toBeNaN();
        } else {
          expect(Math.abs(got - want), name).toBeLessThanOrEqual(T.misfit_bound[g][c]);
        }
      });
    });
  });

  test("puts each gene on Python's chart and leaves Python's genes unplaced", () => {
    expect(unplaced(table, rows)).toEqual(T.unplaced);
    if (T.unplaced.length === 0) {
      const { anchors, genes } = assignGenes(table, rows);
      expect(anchors).toEqual(T.anchors);
      expect(genes).toEqual(T.genes);
    } else {
      // Python's assign_genes raises UnplacedGeneError, and the fixture then
      // holds no assignment.
      expect(() => assignGenes(table, rows)).toThrow(`gene '${T.unplaced[0]}' does not fit any of the chosen charts`);
      expect(T.anchors).toEqual([]);
      expect(T.genes).toEqual([]);
    }
  });

  test("leaves out a gene below the floor of placement taxa, as _chart_misfit does", () => {
    const index = new Map(globalIndex);
    const names = trees[0].names.map((/** @type {string} */ name, /** @type {number} */ v) => {
      if (v >= trees[0].nLeaves || v < C.quartet_min_taxa - 1) return name;
      const other = `not shared ${v}`;
      index.set(other, index.size);
      return other;
    });
    const sparse = { ...trees[0], names };
    const small = chartTable([trees[1], trees[2], trees[3], sparse], ["a", "b", "c", "sparse"],
                             { ...metric, globalIndex: index }, numerics);
    // The sparse gene has fewer placement taxa than the floor on every chart,
    // also on the charts it anchors.
    const all = small.triples.map((_t, r) => r);
    expect(small.Q.every(Number.isFinite)).toBe(true);
    all.forEach((r) => expect(small.fit[3][r], `row ${r}`).toBeNaN());
    expect(unplaced(small, all)).toEqual(["sparse"]);
    // assign_genes raises UnplacedGeneError with this message.
    expect(() => assignGenes(small, all)).toThrow("gene 'sparse' does not fit any of the chosen charts");
  });
});
