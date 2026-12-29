// Chart selection in the page against `hifuku charts` (charts.chart_table,
// ChartTable.select, assign_genes), from the FASTA texts of each exported
// framework.  The distances, B_frac and Q are Python's bit for bit; the
// misfits and the reconstruction error agree to rounding, because the page's
// SMACOF and hypot are not Python's operation for operation (see the header of
// docs/app/charts.js); the chosen charts and the gene assignment must be the
// same.  Python's values are the fixture host_math.json.
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { pyCompare } from "@hifuku/phylo/nj.js";
import { assignGenes, chartTable, independentEdgeCount, reconstructionError, selectCharts }
  from "../../docs/app/charts.js";
import { geneTree, prepareFramework } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const F = read("../fixtures/host_math.json");

/** A matrix with NaN as null, as the fixture holds it. @param {number[][]} m */
const nulls = (m) => m.map((row) => row.map((x) => (Number.isFinite(x) ? x : null)));

/**
 * Whether two matrices agree within a relative tolerance, null for null.
 * @param {any[][]} a @param {any[][]} b @param {number} rel
 */
function close(a, b, rel) {
  return a.every((row, i) => row.every((x, j) => {
    const y = b[i][j];
    if (x === null || y === null) return x === y;
    return Math.abs(x - y) <= rel * Math.max(Math.abs(y), 1e-300);
  }));
}

for (const [dataset, D] of Object.entries(F.datasets)) {
  /** @type {any} */
  const fw = read(`../fixtures/frameworks/${dataset}.json`);
  /** @type {any} */
  const S = D.selection;

  describe(`${dataset}: chart selection is hifuku charts's`, { timeout: 600000 }, () => {
    const c = fw.constants;
    const labels = Object.keys(fw.alignments).sort(pyCompare);
    const numerics = { maxSweeps: c.jacobi_max_sweeps, smacofIters: c.smacof_iters, smacofTol: c.smacof_tol };
    const table = chartTable(labels.map((g) => geneTree(fw, g)), labels, prepareFramework(fw).metric, numerics);

    test("the pool, its distances, B_frac and Q are Python's, bit for bit", () => {
      expect(labels).toEqual(S.labels);
      expect(table.triples).toEqual(S.triples);
      expect(nulls(table.D)).toEqual(S.D);
      expect(nulls(table.B)).toEqual(S.B);
      expect(nulls([table.Q])[0]).toEqual(S.Q);
    });

    test("each gene's misfit on each triple agrees with Python's to rounding", () => {
      expect(close(nulls(table.fit), S.fit, 1e-12)).toBe(true);
    });

    test("the chosen charts and the gene assignment are Python's", () => {
      const options = { tol: c.selection_tol, qMin: c.anchor_q_min, bFracMin: c.b_frac_threshold, ...numerics };
      const { rows } = selectCharts(table, options);
      expect(rows).toEqual(S.rows);
      // The reconstruction error agrees with Python's to rounding and to the
      // majorization's stopping tolerance.
      expect(Math.abs(reconstructionError(table, rows, numerics) - S.error)).toBeLessThan(1e-6);
      const { anchors, genes } = assignGenes(table, rows);
      expect(anchors).toEqual(S.anchors);
      expect(genes).toEqual(S.genes);
    });
  });
}

test("a table with a floor passes a pair only when its quality is above the floor, as ChartTable.select", () => {
  /** The next float64 above a positive x. @param {number} x */
  const nextUp = (x) => {
    const bits = new BigInt64Array(Float64Array.of(x).buffer);
    bits[0] += 1n;
    return new Float64Array(bits.buffer)[0];
  };
  // Four anchors at the corners of a unit square.
  const X = [[0, 0], [1, 0], [1, 1], [0, 1]];
  const D = X.map((p) => X.map((r) => Math.hypot(p[0] - r[0], p[1] - r[1])));
  const f = 0.3;
  const floor = D.map((row) => row.map(() => f));
  const B = D.map((row) => row.map(() => 0.9));
  // The pair 0, 1 has a quality equal to its floor, and the pair 2, 3 one
  // ULP above its floor.
  B[0][1] = B[1][0] = f;
  B[2][3] = B[3][2] = nextUp(f);
  const triples = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
  const table = { labels: ["a", "b", "c", "d"], D, B, floor, triples, Q: [0.5, 0.5, 0.5, 0.5],
                  genes: ["a", "b", "c", "d"], fit: X.map(() => [0, 0, 0, 0]) };
  const options = { tol: 0.01, qMin: 0.05, bFracMin: 0.05, maxSweeps: 50, smacofIters: 300, smacofTol: 1e-9 };
  // Rows 0 and 1 hold the pair 0, 1 and are refused; rows 2 and 3 hold the
  // pair 2, 3 and pass.
  expect(selectCharts(table, options).rows).toEqual([2, 3]);
  // With the pair 2, 3 also at its floor, no triple passes.
  B[2][3] = B[3][2] = f;
  expect(() => selectCharts(table, options)).toThrow("with every pair above its quality floor");
});

test("a pair the metric cannot measure carries no weight in the selection, as ChartTable.select", () => {
  // Five anchors in the plane.  The pair 0, 1 has no distance and a B_frac of
  // zero, as the branch score gives two trees that share fewer taxa than its
  // floor.  ChartTable.select chooses rows 5, 7 and 9 of this table, with a
  // reconstruction error of 0.1531715532030185.
  const X = [[0, 0], [1, 0], [1.2, 0.9], [0.3, 1.1], [-0.4, 0.6]];
  const D = X.map((p) => X.map((r) => Math.hypot(p[0] - r[0], p[1] - r[1])));
  /** @type {number[][]} */
  const B = D.map((row, i) => row.map((_, j) => (i === j ? 1 : 0.9)));
  D[0][1] = D[1][0] = NaN;
  B[0][1] = B[1][0] = 0;
  /** @type {number[][]} */
  const triples = [];
  for (let a = 0; a < 5; a++) for (let b = a + 1; b < 5; b++) for (let c = b + 1; c < 5; c++) triples.push([a, b, c]);
  const table = { labels: ["a", "b", "c", "d", "e"], D, B, floor: null, triples, Q: triples.map(() => 0.5),
                  genes: ["a", "b", "c", "d", "e"], fit: X.map(() => triples.map(() => 0)) };
  const options = { tol: 0.01, qMin: 0.05, bFracMin: 0.05, maxSweeps: 50, smacofIters: 300, smacofTol: 1e-9 };
  const { rows } = selectCharts(table, options);
  expect(rows).toEqual([5, 7, 9]);
  expect(Math.abs(reconstructionError(table, rows, options) - 0.1531715532030185)).toBeLessThan(1e-6);
});

test("the pebble game counts the independent pairs, as Laman's condition asks", () => {
  /** @param {number} n @param {number[][]} edges */
  const W = (n, edges) => {
    const m = Array.from({ length: n }, () => new Array(n).fill(0));
    for (const [i, j] of edges) m[i][j] = m[j][i] = 1;
    return m;
  };
  // A triangle holds three points still: 2n - 3 = 3.
  expect(independentEdgeCount(W(3, [[0, 1], [0, 2], [1, 2]]))).toBe(3);
  // Two triangles sharing one point: all 6 edges independent, one short of the
  // 2n - 3 = 7 that hold five points still, so the hinge turns.
  expect(independentEdgeCount(W(5, [[0, 1], [0, 2], [1, 2], [2, 3], [2, 4], [3, 4]]))).toBe(6);
  // The complete graph on four points: 6 edges, 2n - 3 = 5 independent.
  expect(independentEdgeCount(W(4, [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]))).toBe(5);
});
