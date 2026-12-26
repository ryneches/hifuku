// The chart's geometry, from its three vertices: the constants of the closed
// form that places a point on it, its altitudes, the extent of the device
// grid and the resonant niche side.  Mirrors hifuku.anchor_triangle
// (trilateration_arrays, chart_altitudes, grid_extent, resonant_cell)
// operation for operation, so the page and Python hold the same bits.
// It also holds the size N_g of the quartet placement sample of a gene
// (quartet_sample_size), which follows Python operation by operation but
// has serial sums where numpy sums in pairs.
//
// Derived in docs/theory/algebra/higham2002accuracy-two-by-two-inverse.py.
// Ref: higham2002accuracy; ecma2026.

import { inverse2x2, jacobiEigh } from "@hifuku/exact/linalg.js";
import { branchScore, sharedTaxa } from "@hifuku/phylo/metric.js";
import { anchorDistances as quartetAnchorDistances, anchorTable, placementTaxa, quartetCount, quartetDistance,
  sampleRows, secondOrderTerms, squaredDistanceTerms, termsDistance } from "@hifuku/phylo/quartet.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/**
 * The options of the chart's metric: those of the branch score, and, for a
 * framework with the quartet metric, its constants (k, rho, the sample size
 * n and the salt of the sample seed).
 * @typedef {import("@hifuku/phylo/metric.js").MetricOptions &
 *   {quartet?: {k: number, rho: number, n: number, salt: bigint}}} MetricOptions
 */

/**
 * The chart metric from t1 to t2, and the quality of the pair.  For the
 * branch score, the quality is B_frac (branch_score._branch_score_dist_quality).
 * For the quartet metric, the distance is QuartetMetric.distance on the
 * sample of the taxa the two share, and the quality is NaN: the page does
 * not compute the quality of the quartet metric or its floor, because it
 * builds no quartet framework.  A quartet framework that the page opens
 * passed its pair gate when Python built it.
 * @param {Tree} t1 @param {Tree} t2 @param {MetricOptions} options
 * @returns {[number, number]}
 */
export function treeDistance(t1, t2, options) {
  const q = options.quartet;
  if (q) return [quartetDistance(t1, t2, { ...q, globalIndex: options.globalIndex }), NaN];
  return branchScore(t1, t2, options);
}

/**
 * The pairwise distances and qualities of trees, as anchor_triangle.anchor_distances:
 * the metric of trees[i] against trees[j] for i < j, symmetric, with a zero
 * diagonal of distances and a diagonal of one of qualities.  onPair, when
 * given, is called with i, j and the quality as each pair is measured.
 * @param {Tree[]} trees @param {MetricOptions} options
 * @param {(i: number, j: number, quality: number) => void} [onPair]
 */
export function anchorDistances(trees, options, onPair) {
  const n = trees.length;
  const dist = Array.from({ length: n }, () => new Array(n).fill(0));
  const qual = Array.from({ length: n }, () => new Array(n).fill(1));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const [s, q] = treeDistance(trees[i], trees[j], options);
      dist[i][j] = dist[j][i] = s;
      qual[i][j] = qual[j][i] = q;
      onPair?.(i, j, q);
    }
  }
  return { dist, qual };
}

/**
 * Three points in the plane at these pairwise distances, as
 * anchor_triangle.embed_anchor_triangle: P1 at the origin, P2 on the x-axis,
 * P3 by the law of cosines.  Distances that admit no planar triangle, or a
 * first pair at distance zero, are refused.
 * @param {number} d12 @param {number} d13 @param {number} d23
 * @returns {number[][]}
 */
export function embedTriangle(d12, d13, d23) {
  if (d12 === 0) throw new Error("anchors 1 and 2 are at tree distance zero; they may be the same tree");
  const x3 = (d12 * d12 + d13 * d13 - d23 * d23) / (2.0 * d12);
  const radicand = d13 * d13 - x3 * x3;
  if (radicand < 0) {
    throw new Error(`the anchor distances d12=${d12}, d13=${d13}, d23=${d23} violate the triangle ` +
                    "inequality: they admit no planar triangle");
  }
  return [[0, 0], [d12, 0], [x3, Math.sqrt(radicand)]];
}

/**
 * The triangle quality Q = lambda_min / lambda_max of the 2x2 covariance of
 * three points, as anchor_triangle.triangle_quality: every sum in its order,
 * the eigenvalues from the shared Jacobi eigensolver.
 * @param {number[][]} P  the three points
 * @param {number} maxSweeps  the constants' jacobi_max_sweeps
 */
export function triangleQuality(P, maxSweeps) {
  const xs = P.map((p) => p[0]);
  const ys = P.map((p) => p[1]);
  const cx = ((xs[0] + xs[1]) + xs[2]) / 3.0;
  const cy = ((ys[0] + ys[1]) + ys[2]) / 3.0;
  const dx = xs.map((x) => x - cx);
  const dy = ys.map((y) => y - cy);
  const sxx = ((dx[0] * dx[0] + dx[1] * dx[1]) + dx[2] * dx[2]) / 3.0;
  const sxy = ((dx[0] * dy[0] + dx[1] * dy[1]) + dx[2] * dy[2]) / 3.0;
  const syy = ((dy[0] * dy[0] + dy[1] * dy[1]) + dy[2] * dy[2]) / 3.0;
  if (![sxx, sxy, syy].every(Number.isFinite)) throw new Error("the anchor positions are not finite numbers");
  const { eigvals } = jacobiEigh([[sxx, sxy], [sxy, syy]], maxSweeps);
  const [lmin, lmax] = eigvals;
  if (lmax === 0) throw new Error("all three anchor positions are identical");
  return { Q: lmin / lmax, lmin, lmax };
}

/**
 * A chart from its three anchor trees, as AnchorTriangle.from_anchors: their
 * distances and B_frac, then three checks in order (B_frac of each pair at
 * least bFracMin, a planar triangle, Q at least qMin), and the vertices.
 * For the quartet metric, the qualities are NaN and the first check is not
 * made (treeDistance).
 * @param {Tree[]} anchors  the chart's three anchor trees, in its order
 * @param {MetricOptions & {bFracMin: number, qMin: number, maxSweeps: number}} options
 */
export function chartGeometry(anchors, options) {
  const { dist, qual } = anchorDistances(anchors, options);
  for (const [i, j] of [[0, 1], [0, 2], [1, 2]]) {
    if (!options.quartet && qual[i][j] < options.bFracMin) {
      throw new Error(`metric saturation: anchor pair (r${i + 1}, r${j + 1}) has B_frac ` +
                      `${qual[i][j]} < ${options.bFracMin}`);
    }
  }
  const vertices = embedTriangle(dist[0][1], dist[0][2], dist[1][2]);
  const { Q } = triangleQuality(vertices, options.maxSweeps);
  if (Q < options.qMin) throw new Error(`triangle quality Q = ${Q} < ${options.qMin}: the anchors are near-collinear`);
  return { vertices, dist, qual, Q };
}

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
  if (options.quartet) {
    throw new Error("the resonant cell is defined for the branch score only; a quartet framework " +
                    "takes the cell of its quartet constants");
  }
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

/**
 * The barycentric coordinates and the out-of-plane residual z of a point at
 * squared distances sq from the chart's three vertices, as
 * anchor_triangle.barycentric_from_squared, operation for operation: a
 * point at distance zero from a vertex is that vertex, with z zero;
 * otherwise linear trilateration through the chart's constants.  The
 * constants are taken once for a chart; null where they do not exist (the
 * solve is singular), and the point then has no place.
 * @param {number[]} sq  the three squared distances
 * @param {number[][]} P  the chart's vertices
 * @param {ReturnType<typeof trilaterationArrays>|null} tri
 * @returns {{lambda: number[], z: number}|null}
 */
export function barycentricFromSquared(sq, P, tri) {
  for (let k = 0; k < 3; k++) {
    if (sq[k] === 0) {
      const lambda = [0, 0, 0];
      lambda[k] = 1;
      return { lambda, z: 0 };
    }
  }
  if (tri === null) return null;
  const rhs0 = tri.rhsOff[0] - (sq[1] - sq[0]);
  const rhs1 = tri.rhsOff[1] - (sq[2] - sq[0]);
  const Xu = tri.aInv[0] * rhs0 + tri.aInv[1] * rhs1;
  const Xv = tri.aInv[2] * rhs0 + tri.aInv[3] * rhs1;
  const dXu = Xu - tri.p3[0];
  const dXv = Xv - tri.p3[1];
  const lambda1 = tri.mBaryInv[0] * dXu + tri.mBaryInv[1] * dXv;
  const lambda2 = tri.mBaryInv[2] * dXu + tri.mBaryInv[3] * dXv;
  const lambda3 = 1.0 - lambda1 - lambda2;
  const du = Xu - P[0][0];
  const dv = Xv - P[0][1];
  const negC = -(du * du + dv * dv - sq[0]);
  return { lambda: [lambda1, lambda2, lambda3], z: Math.sqrt(negC > 0 ? negC : 0) };
}

/**
 * The trilateration constants of a chart, or null where its solve is
 * singular (the three vertices are collinear).
 * @param {number[][]} P
 */
export function chartConstants(P) {
  try {
    return trilaterationArrays(P[0], P[1], P[2]);
  } catch {
    return null;
  }
}

/**
 * Where a tree sits on a chart, as archive.locate_tree with coords
 * "barycentric": the chart metric from the tree to each anchor, then the
 * barycentric solve.  A tree with a taxon outside the framework's taxa, or
 * one the chart cannot measure (too few taxa shared with an anchor), has no
 * place: the reason is given instead.
 * @param {Tree} tree @param {Tree[]} anchors  the chart's three anchors
 * @param {number[][]} P  the chart's vertices
 * @param {MetricOptions} metric
 * @param {{table: ReturnType<typeof import("@hifuku/phylo/quartet.js").anchorTable>}} [placement]  for the
 *   quartet metric, the anchor terms on the placement sample of a gene
 *   (QuartetMetric.anchor_table); the tree is then measured on that sample,
 *   whatever taxa it has beyond the sample's, and P is the chart's
 *   vertices on the same sample.
 * @returns {{lambda: number[], z: number} | {error: string}}
 */
export function locateTree(tree, anchors, P, metric, placement) {
  const unknown = tree.names.filter((name) => !metric.globalIndex.has(name));
  if (unknown.length) {
    return { error: `${unknown.length} of its taxa are not in the alignments' taxa (${unknown.slice(0, 3).join(", ")}` +
                    `${unknown.length > 3 ? ", …" : ""})` };
  }
  const q = metric.quartet;
  const s = q && placement
    ? quartetAnchorDistances(tree, placement.table, q.k, q.rho, metric.globalIndex)
    : anchors.map((a) => treeDistance(tree, a, metric)[0]);
  const sq = s.map((d) => d * d);
  if (!sq.every(Number.isFinite)) return { error: "it shares too few taxa with an anchor for the chart to measure it" };
  const place = barycentricFromSquared(sq, P, chartConstants(P));
  return place ?? { error: "the chart's anchors are collinear, so no tree has a place on it" };
}

// -- the size of the placement sample of a gene -------------------------------------
//
// The functions follow anchor_triangle.quartet_sample_size and the
// functions it calls, operation by operation (docs/theory/algebra/
// estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py,
// sections 1, 3e and 3h to 3j).  The means over the sample are serial sums
// in sample order, where numpy sums in pairs.  No rounding bound covers the
// two sizes, so a size that is near a step can differ from Python's.

/**
 * A gene shares too few taxa with the anchors of a chart to be placed, as
 * anchor_triangle.PlacementFloorError with no gene or chart name.
 */
export class PlacementFloorError extends Error {
  /**
   * @param {number} count  the number of placement taxa: the taxa that the
   *   gene shares with all three anchors
   * @param {number} floor  the least number of placement taxa, QUARTET_MIN_TAXA
   */
  constructor(count, floor) {
    super(`the gene shares ${count} taxa with all three anchors of the chart, below the floor of ${floor} ` +
          "taxa that the quartet distance needs to place a gene; the gene is not placed on this chart");
    this.name = "PlacementFloorError";
    this.count = count;
    this.floor = floor;
  }
}

/**
 * L = M A^-1, the affine map from the differences of squared distances to the
 * two barycentric coordinates, from the trilateration constants.
 * @param {ReturnType<typeof trilaterationArrays>} tri
 * @returns {number[][]}
 */
function coordinateMap(tri) {
  const M = tri.mBaryInv;
  const A = tri.aInv;
  return [0, 1].map((i) => [0, 1].map((j) => M[2 * i] * A[j] + M[2 * i + 1] * A[2 + j]));
}

/**
 * sigma_1 and sigma_2, the spread per quartet of the two coordinates of a
 * tree, as anchor_triangle.quartet_position_spread: the standard deviation
 * over the sample of w_q = -L (y_2q - y_1q, y_3q - y_1q).
 * @param {Float64Array[]} y  the first-order terms of the three anchors
 * @param {number[][]} L
 * @returns {number[]}
 */
function positionSpread(y, L) {
  const n = y[0].length;
  return [0, 1].map((i) => {
    const w = new Float64Array(n);
    for (let q = 0; q < n; q++) w[q] = -((y[1][q] - y[0][q]) * L[i][0] + (y[2][q] - y[0][q]) * L[i][1]);
    let total = 0.0;
    for (let q = 0; q < n; q++) total += w[q];
    const mean = total / n;
    let squares = 0.0;
    for (let q = 0; q < n; q++) squares += (w[q] - mean) * (w[q] - mean);
    return Math.sqrt(squares / n);
  });
}

/**
 * R_1 and R_2, the scale of the second-order term of each coordinate, as
 * anchor_triangle.quartet_second_order_spread:
 * R_i^2 = (tr H_i C)^2 + 2 tr(H_i C H_i C), with
 * H_i = -sum_k L_ik (E_(k+1) - E_1) and C the covariance of the values per
 * quartet (np.cov with bias=True: the product of the centered rows times
 * 1/N).
 * @param {{values: Float64Array[], forms: number[][][]}} terms
 * @param {number[][]} L
 * @returns {number[]}
 */
function secondOrderSpread(terms, L) {
  const { values, forms: E } = terms;
  const size = values.length;
  const n = values[0].length;
  const centered = values.map((row) => {
    let total = 0.0;
    for (let q = 0; q < n; q++) total += row[q];
    const mean = total / n;
    return row.map((v) => v - mean);
  });
  const scale = 1 / n;
  const C = centered.map((a) => centered.map((b) => {
    let total = 0.0;
    for (let q = 0; q < n; q++) total += a[q] * b[q];
    return total * scale;
  }));
  /** @param {number[][]} X @param {number[][]} Y */
  const product = (X, Y) => X.map((row) => Y[0].map((_v, j) => {
    let total = 0.0;
    for (let r = 0; r < size; r++) total += row[r] * Y[r][j];
    return total;
  }));
  /** @param {number[][]} X */
  const trace = (X) => {
    let total = 0.0;
    for (let r = 0; r < size; r++) total += X[r][r];
    return total;
  };
  return [0, 1].map((i) => {
    const H = E[0].map((row, r) => row.map((_v, c) =>
      -(L[i][0] * (E[1][r][c] - E[0][r][c]) + L[i][1] * (E[2][r][c] - E[0][r][c]))));
    const HC = product(H, C);
    return Math.sqrt(trace(HC) ** 2 + 2.0 * trace(product(HC, HC)));
  });
}

/**
 * The standard deviation of a coordinate placed from a sample of N of the Q
 * quartets drawn without replacement, as
 * anchor_triangle.quartet_position_error: sigma sqrt((Q - N) / (N (Q - 1))),
 * and zero when the sample holds every quartet.
 *
 * Python divides two exact integers, with one rounding.  Here Q - N is
 * exact, and N (Q - 1) is exact while it is below 2^53.  sampleForCell
 * reads N up to Q, so the two agree for every N only while Q^2 < 2^53:
 * Q below about 9.49e7, which is at most 219 placement taxa.  For a larger
 * Q, the quotient can differ from Python's in the last bit.
 * @param {number} n  N @param {number} q  Q @param {number} spread  sigma
 */
function positionError(n, q, spread) {
  if (n >= q || q <= 1) return 0.0;
  return spread * Math.sqrt((q - n) / (n * (q - 1)));
}

/**
 * The least sample size N whose coordinate error is at most `cell`, as
 * anchor_triangle.quartet_sample_for_cell: N = Q B / (B + Q - 1) with
 * B = (sigma / cell)^2, rounded up, then moved until the error at N is at
 * most the cell and the error at N - 1 is larger.  N is in [1, Q].
 * @param {number} cell @param {number} q  Q @param {number} spread  sigma
 */
function sampleForCell(cell, q, spread) {
  if (q <= 1) return Math.max(q, 0);
  if (spread === 0.0) return 1;
  if (cell <= 0.0) return q;
  const b = (spread / cell) ** 2;
  let n = Math.min(q, Math.max(1, Math.ceil((q * b) / (b + q - 1))));
  while (n < q && positionError(n, q, spread) > cell) n++;
  while (n > 1 && positionError(n - 1, q, spread) <= cell) n--;
  return n;
}

/**
 * The least sample size N at which the first-order error holds, as
 * anchor_triangle.quartet_sample_floor: for each coordinate, the N of
 * sampleForCell with sigma = R_i and a cell of 2 tolerance sigma_i; when
 * sigma_i = 0 and R_i > 0, the N with sigma = 1 and a cell of
 * sqrt(2 tolerance h / R_i).  The result is the larger N of the two.
 * @param {number} q  Q @param {number[]} spread @param {number[]} curvature
 * @param {number} cell  h @param {number} tolerance
 */
function sampleFloor(q, spread, curvature, cell, tolerance) {
  const sizes = spread.map((s, i) => {
    const r = curvature[i];
    if (s > 0.0 || r === 0.0) return sampleForCell(2.0 * tolerance * s, q, r);
    return sampleForCell(Math.sqrt((2.0 * tolerance * cell) / r), q, 1.0);
  });
  return Math.max(...sizes);
}

/**
 * N_g, the size of the placement sample of a gene on a chart, as
 * anchor_triangle.quartet_sample_size with the two sizes of
 * quartet_sample_bounds.
 *
 * The pilot sample is the first `cap` rows of the placement sample of the
 * gene: the sample of the taxa that the gene shares with all three anchors.
 * The three anchor distances are measured on the pilot and embedded, and at
 * `tree` the spreads sigma_i and R_i are estimated on it.  firstOrder is the
 * least N at which the error of each coordinate, with the finite-population
 * correction, is at most the cell (from the larger sigma_i).  secondOrder is
 * the least N at which the second-order term is at most a share `tolerance`
 * of the first-order error.  N_g is the larger of the two, and at most
 * `cap`.  When Q, the number of quartets of the placement taxa, is at most
 * `cap`, the pilot holds every quartet and N_g is at most Q.
 *
 * The placement sample is sampleRows(placement taxa, N_g, salt).  When Q is
 * more than `cap`, that is the first N_g rows of the pilot; when Q is at
 * most `cap`, it is the draw of N_g rows, or every quartet when N_g is Q.
 * Python gives a warning when the gene needs more than `cap` quartets; the
 * caller can compare the two sizes with `cap` for the same message.
 * @param {number} cell  the niche side
 * @param {Tree[]} anchors  the three anchor trees of the chart
 * @param {Tree} tree  a tree of the gene, normally its neighbor-joining tree
 * @param {{cap: number, salt: bigint, k: number, rho: number, globalIndex: Map<string, number>,
 *   tolerance: number, minTaxa: number}} options  the cap of the sample size, the salt of
 *   the sample seed, the scale constant, the weight of the rate term, each taxon's position
 *   in the framework's taxon table, QUARTET_SECOND_ORDER_TOLERANCE and QUARTET_MIN_TAXA
 * @returns {{n: number, firstOrder: number, secondOrder: number, nQuartets: number}}
 * @throws {PlacementFloorError} if the gene has fewer than minTaxa placement taxa
 * @throws {Error} if the anchor distances on the pilot do not embed in the plane
 */
export function quartetSampleSize(cell, anchors, tree, { cap, salt, k, rho, globalIndex, tolerance, minTaxa }) {
  const taxa = placementTaxa(tree.names.slice(0, tree.nLeaves), anchors, globalIndex);
  if (taxa.length < minTaxa) throw new PlacementFloorError(taxa.length, minTaxa);
  const rows = sampleRows(taxa, cap, salt);
  const table = anchorTable(anchors, rows, k, globalIndex);
  const terms = [0, 1, 2].map((a) => ({ topology: table.topology[a], x: table.x[a], s: table.s[a] }));
  const d = [[0, 1], [0, 2], [1, 2]].map(([i, j]) => termsDistance(terms[i], terms[j], rho));
  const P = embedTriangle(d[0], d[1], d[2]);
  const L = coordinateMap(trilaterationArrays(P[0], P[1], P[2]));
  const nQuartets = Number(quartetCount(taxa.length));
  const spread = positionSpread(squaredDistanceTerms(tree, anchors, rows, k, rho, globalIndex), L);
  const curvature = secondOrderSpread(secondOrderTerms(tree, anchors, rows, k, rho, globalIndex), L);
  const firstOrder = sampleForCell(cell, nQuartets, Math.max(...spread));
  const secondOrder = sampleFloor(nQuartets, spread, curvature, cell, tolerance);
  return { n: Math.min(Math.max(firstOrder, secondOrder), cap), firstOrder, secondOrder, nQuartets };
}
