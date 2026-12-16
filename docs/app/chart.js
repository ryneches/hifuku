// The chart's geometry, from its three vertices: the constants of the closed
// form that places a point on it, its altitudes, the extent of the device
// grid and the resonant niche side.  Mirrors hifuku.anchor_triangle
// (trilateration_arrays, chart_altitudes, grid_extent, resonant_cell)
// operation for operation, so the page and Python hold the same bits.
//
// Derived in docs/theory/algebra/higham2002accuracy-two-by-two-inverse.py.
// Ref: higham2002accuracy; ecma2026.

import { inverse2x2 } from "@hifuku/exact/linalg.js";
import { branchScore, sharedTaxa } from "@hifuku/phylo/metric.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/** @typedef {import("@hifuku/phylo/metric.js").MetricOptions} MetricOptions */

/**
 * The altitude from each vertex of the chart to the side opposite it, as
 * anchor_triangle.chart_altitudes: twice the area over the side's length,
 * the length written out as sqrt(dx dx + dy dy).
 * @param {number[][]} vertices  the chart's three vertices, [x, y]
 * @returns {number[]}
 */
export function chartAltitudes(vertices) {
  const [P0, P1, P2] = vertices;
  const a = [P1[0] - P0[0], P1[1] - P0[1]];
  const b = [P2[0] - P0[0], P2[1] - P0[1]];
  const twiceArea = Math.abs(a[0] * b[1] - a[1] * b[0]);
  return [0, 1, 2].map((i) => {
    const j = (i + 1) % 3;
    const k = (i + 2) % 3;
    const dx = vertices[k][0] - vertices[j][0];
    const dy = vertices[k][1] - vertices[j][1];
    const opposite = Math.sqrt(dx * dx + dy * dy);
    return opposite > 0 ? twiceArea / opposite : Infinity;
  });
}

/**
 * The half-width of the device grid, anchored at origin, that covers every
 * barycentric coordinate a tree can reach, as anchor_triangle.grid_extent:
 * the window [1 - R/h, R/h] of the narrowest altitude h, with R = 1.
 * @param {number[][]} vertices @param {number} origin
 */
export function gridExtent(vertices, origin) {
  const h = Math.min(...chartAltitudes(vertices));
  const lo = 1.0 - 1.0 / h;
  const hi = 1.0 / h;
  return Math.max(Math.abs(hi - origin), Math.abs(origin - lo));
}

/**
 * The niche side at which one nearest-neighbor interchange of tree crosses
 * about one cell, as anchor_triangle.resonant_cell with resonance one:
 * w over the largest 2 d h (m - 3) of the three anchors, d the distance from
 * tree to the anchor, h the anchor's altitude and m the taxa the two share.
 * Derived in docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py.
 * @param {number[][]} vertices @param {Tree} tree  the start tree
 * @param {Tree[]} anchors  the chart's three anchors, in its order
 * @param {MetricOptions} options
 */
export function resonantCell(vertices, tree, anchors, options) {
  const altitudes = chartAltitudes(vertices);
  let binding = 0.0;
  anchors.forEach((anchor, k) => {
    const h = altitudes[k];
    const [d] = branchScore(tree, anchor, options);
    if (!Number.isFinite(d) || d <= 0 || !Number.isFinite(h)) return;
    const m = sharedTaxa(tree, anchor);
    if (m <= 3) return;
    binding = Math.max(binding, 2.0 * d * h * (m - 3));
  });
  if (binding <= 0) {
    throw new Error("no anchor of this chart can measure this tree, so the cell the metric asks for " +
                    "is undefined; the chart cannot survey the gene");
  }
  return (1.0 * options.w) / binding;
}

/**
 * The inverse of the trilateration system, the inverse of the barycentric
 * basis [P1 - P3, P2 - P3], the constant part of the right-hand side, and
 * the third vertex.
 * @param {number[]} P1 @param {number[]} P2 @param {number[]} P3  [x, y]
 */
export function trilaterationArrays(P1, P2, P3) {
  const [x1, y1] = P1;
  const [x2, y2] = P2;
  const [x3, y3] = P3;
  const aInv = inverse2x2(2 * (x2 - x1), 2 * (y2 - y1), 2 * (x3 - x1), 2 * (y3 - y1));
  const norm1 = x1 * x1 + y1 * y1;
  const rhsOff = [(x2 * x2 + y2 * y2) - norm1, (x3 * x3 + y3 * y3) - norm1];
  const mBaryInv = inverse2x2(x1 - x3, x2 - x3, y1 - y3, y2 - y3);
  return { aInv, mBaryInv, rhsOff, p3: [x3, y3] };
}
