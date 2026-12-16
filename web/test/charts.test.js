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
  const fw = read(`../../docs/app/data/examples/${dataset}/framework.json`);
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
