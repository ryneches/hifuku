// The page's start of a survey against Python's, bit for bit: the grid's
// extent and the resonant niche side of every task of the exported datasets,
// from the chart's vertices, its anchor trees and the task's start tree.
// Python's values are those the export records (parsed.extent and the
// requested cell, which driver._resolve_cell settled).
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { treeOf } from "@hifuku/phylo/tree.js";
import { gridExtent, resonantCell } from "../../docs/app/chart.js";

const DATASETS = ["synthetic_2d", "ncldv_markers"];

for (const name of DATASETS) {
  /** @type {any} */
  const fw = JSON.parse(readFileSync(new URL(`../../docs/app/data/examples/${name}/framework.json`,
                                             import.meta.url), "utf8"));
  const c = fw.constants;
  const options = { w: fw.metric_w, snap: c.anchor_snap, minShared: c.metric_min_shared_taxa,
                    globalIndex: new Map(fw.taxa.map((/** @type {string} */ t, /** @type {number} */ i) => [t, i])) };
  const anchors = fw.chart.anchors.map((/** @type {string} */ a) => treeOf(fw.anchor_trees[a]));

  describe(`${name}: the extent and the cell are Python's`, () => {
    for (const task of fw.tasks) {
      test(task.gene, () => {
        const q = task.inputs.requested;
        expect(Object.is(gridExtent(fw.chart.vertices, q.origin), task.parsed.extent)).toBe(true);
        const cell = resonantCell(fw.chart.vertices, treeOf(task.parsed.start_trees[0]), anchors, options);
        expect(Object.is(cell, q.cell), `${cell} against ${q.cell}`).toBe(true);
      });
    }
  });
}
