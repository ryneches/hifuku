// Chart selection: measure every chart a pool of anchors admits, choose a
// covering set, and put each gene on the chart it sits flattest on.  Mirrors
// hifuku.charts (chart_table, ChartTable.select, assign_genes, smacof) and
// the command `hifuku charts`.
//
// The rules are Python's exactly: the same usable triples (Q at least q_min,
// every pair's B_frac at least b_frac_min), the same greedy order, ties broken
// by the lower row as Python's min breaks them, the same stopping tolerance,
// and the same majorization cap and tolerance.  The anchor distances, B_frac
// and Q are Python's bit for bit (docs/app/chart.js).
//
// The numerics of the reconstruction error are not.  Python's SMACOF takes a
// pseudo-inverse from LAPACK, classical scaling from numpy's eigh, shortest
// paths from SciPy, and, when classical scaling gives nothing, a random start
// from numpy's normal draws.  Here the pseudo-inverse comes from the weighted
// Laplacian's identity on each connected component, classical scaling from
// the shared Jacobi eigensolver, shortest paths from Floyd-Warshall, and the
// fallback start is a fixed configuration; the misfit's hypot is Math.hypot.
// The errors therefore agree with Python's only to rounding, about 1e-14
// relative, or to the majorization's stopping tolerance where the two stop a
// step apart.  Selection compares errors, so where two candidate charts are
// that close the two can choose differently.  Measured on the studies of the
// repository (16 December 2026), the closest decision was 1.75e-5 apart, and
// distances perturbed by up to 1e-4 changed no selection.  The consequence,
// in an extremely rare case, is one reasonable chart in place of another
// reasonable chart: both pass the checks a survey applies.  An exact tie,
// which two candidates that cover the same pairs give, stays exact here and
// is broken as Python breaks it.
//
// Ref: deleeuw2009smacof; gower1966pcoa; laman1970rigidity; jacobs1997pebble.

import { jacobiEigh } from "@hifuku/exact/linalg.js";
import { branchScore } from "@hifuku/phylo/metric.js";
import { anchorDistances, embedTriangle, triangleQuality, trilaterationArrays } from "./chart.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/** @typedef {import("@hifuku/phylo/metric.js").MetricOptions} MetricOptions */

/**
 * @typedef {{maxSweeps: number, smacofIters: number, smacofTol: number}} Numerics
 *   the constants' jacobi_max_sweeps, smacof_iters and smacof_tol
 */

/** The Euclidean distances between the rows of X. @param {number[][]} X */
function pairwise(X) {
  const n = X.length;
  const d = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let k = 0; k < X[i].length; k++) s += (X[i][k] - X[j][k]) ** 2;
      d[i][j] = d[j][i] = Math.sqrt(s);
    }
  }
  return d;
}

/**
 * Classical scaling, as ordination.mds: center -d^2/2 by rows and columns,
 * and scale the leading eigenvectors by the roots of their eigenvalues.
 * @param {number[][]} D @param {number} dim @param {number} maxSweeps
 */
export function classicalScaling(D, dim, maxSweeps) {
  const n = D.length;
  const A = D.map((row) => row.map((x) => -0.5 * x * x));
  const rowMean = A.map((row) => row.reduce((s, x) => s + x, 0) / n);
  const colMean = A[0].map((_, j) => A.reduce((s, row) => s + row[j], 0) / n);
  const mean = rowMean.reduce((s, x) => s + x, 0) / n;
  const alpha = A.map((row, i) => row.map((x, j) => x - rowMean[i] - colMean[j] + mean));
  const sym = alpha.map((row, i) => row.map((x, j) => 0.5 * (x + alpha[j][i])));
  const { eigvals, U } = jacobiEigh(sym, maxSweeps);
  const order = eigvals.map((_, k) => k).reverse();
  const keep = Math.min(dim, n);
  return Array.from({ length: n }, (_, i) =>
    order.slice(0, keep).map((k) => U[i][k] * Math.sqrt(Math.max(eigvals[k], 0))));
}

/**
 * The start of the majorization, as charts._starting_configuration: classical
 * scaling of the distances, where a pair that carries no weight takes its
 * shortest path through the weighted pairs, and a pair that no path joins a
 * separation wider than any path.  When classical scaling gives nothing, a
 * fixed configuration (Python draws a random one).
 * @param {number[][]} D @param {number[][]} W @param {number} dim @param {number} maxSweeps
 */
function startingConfiguration(D, W, dim, maxSweeps) {
  const n = D.length;
  let filled = D;
  if (!W.every((row, i) => row.every((w, j) => i === j || w > 0))) {
    const dist = D.map((row, i) => row.map((x, j) => (i === j ? 0 : W[i][j] > 0 ? x : Infinity)));
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const through = dist[i][k] + dist[k][j];
          if (through < dist[i][j]) dist[i][j] = through;
        }
      }
    }
    const reachable = dist.flat().filter(Number.isFinite);
    const widest = reachable.length ? Math.max(...reachable) : 1.0;
    filled = dist.map((row, i) => row.map((x, j) => (i === j ? 0 : Number.isFinite(x) ? x : 2 * widest + 1)));
  }
  let X;
  try {
    X = classicalScaling(filled, dim, maxSweeps);
  } catch {
    X = null;
  }
  const usable = X && X.every((row) => row.every(Number.isFinite)) &&
    !X.every((row) => row.every((x) => Math.abs(x) <= 1e-8));
  if (usable) return /** @type {number[][]} */ (X);
  // A fixed spread of points, in place of Python's normal draws.
  return Array.from({ length: n }, (_, i) => Array.from({ length: dim }, (_, k) => ((i * (k + 2) * 7919) % 101) / 101));
}

/**
 * The pseudo-inverse of the weighted Laplacian V = diag(W 1) - W: on each
 * connected component, (V_c + J/n_c)^-1 - J/n_c, and zero for an isolated
 * point, which is the minimum-norm inverse np.linalg.pinv gives.
 * @param {number[][]} W
 */
function laplacianPinv(W) {
  const n = W.length;
  const out = Array.from({ length: n }, () => new Array(n).fill(0));
  const seen = new Array(n).fill(false);
  for (let s = 0; s < n; s++) {
    if (seen[s]) continue;
    /** @type {number[]} */
    const comp = [];
    const stack = [s];
    seen[s] = true;
    while (stack.length) {
      const v = /** @type {number} */ (stack.pop());
      comp.push(v);
      for (let u = 0; u < n; u++) {
        if (!seen[u] && u !== v && W[v][u] > 0) {
          seen[u] = true;
          stack.push(u);
        }
      }
    }
    const m = comp.length;
    if (m === 1) continue;
    const M = comp.map((i) => comp.map((j) => {
      const v = i === j ? W[i].reduce((acc, w, k) => (k === i ? acc : acc + w), 0) : -W[i][j];
      return v + 1 / m;
    }));
    const inv = invert(M);
    comp.forEach((i, a) => comp.forEach((j, b) => { out[i][j] = inv[a][b] - 1 / m; }));
  }
  return out;
}

/** The inverse of a square matrix by Gauss-Jordan elimination with partial pivoting. @param {number[][]} M */
function invert(M) {
  const n = M.length;
  const a = M.map((row, i) => [...row, ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const pivot = a[c][c];
    for (let k = 0; k < 2 * n; k++) a[c][k] /= pivot;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = a[r][c];
      if (f !== 0) for (let k = 0; k < 2 * n; k++) a[r][k] -= f * a[c][k];
    }
  }
  return a.map((row) => row.slice(n));
}


/**
 * Weighted multidimensional scaling by majorization, as charts.smacof: the
 * Guttman transform X = V+ B(X) X until a step lowers the weighted stress by
 * less than the tolerance.
 * @param {number[][]} D @param {number[][]} W @param {number} dim @param {Numerics} numerics
 */
export function smacof(D, W, dim, { maxSweeps, smacofIters, smacofTol }) {
  const n = D.length;
  const w = W.map((row, i) => row.map((x, j) => (i === j ? 0 : x)));
  // Flat arrays for the loop, which selection runs thousands of times.
  const Df = Float64Array.from(D.flat());
  const Wf = Float64Array.from(w.flat());
  const Vp = Float64Array.from(laplacianPinv(w).flat());
  const X = Float64Array.from(startingConfiguration(D, w, dim, maxSweeps).flat());
  const B = new Float64Array(n * n);
  const BX = new Float64Array(n * dim);
  /** The distance between rows i and j of X. @param {number} i @param {number} j */
  const dist = (i, j) => {
    let s = 0;
    for (let k = 0; k < dim; k++) {
      const t = X[i * dim + k] - X[j * dim + k];
      s += t * t;
    }
    return Math.sqrt(s);
  };
  const stress = () => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const wij = Wf[i * n + j];
        if (wij !== 0) {
          const e = Df[i * n + j] - dist(i, j);
          s += wij * e * e;
        }
      }
    }
    return s;
  };
  let previous = stress();
  for (let it = 0; it < smacofIters; it++) {
    // B(X) = diag(BW 1) - BW, with BW_ij = w_ij D_ij / d_ij(X) where d_ij > 0.
    B.fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const wij = Wf[i * n + j];
        if (wij === 0) continue;
        const d = dist(i, j);
        const bw = d > 0 ? wij * (Df[i * n + j] / d) : 0;
        B[i * n + j] = -bw;
        B[j * n + i] = -bw;
        B[i * n + i] += bw;
        B[j * n + j] += bw;
      }
    }
    // X = V+ (B X).
    BX.fill(0);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < n; k++) {
        const b = B[i * n + k];
        if (b !== 0) for (let c = 0; c < dim; c++) BX[i * dim + c] += b * X[k * dim + c];
      }
    }
    X.fill(0);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < n; k++) {
        const v = Vp[i * n + k];
        if (v !== 0) for (let c = 0; c < dim; c++) X[i * dim + c] += v * BX[k * dim + c];
      }
    }
    const current = stress();
    if (previous - current < smacofTol) break;
    previous = current;
  }
  return Array.from({ length: n }, (_, i) => Array.from(X.subarray(i * dim, (i + 1) * dim)));
}

/**
 * @typedef {{labels: string[], D: number[][], B: number[][], triples: number[][],
 *            Q: number[], genes: string[], fit: number[][]}} ChartTable
 */

/**
 * The quality Q of one triple, or NaN where it admits no planar triangle, as
 * anchor_triangle.triple_quality.
 * @param {number[][]} D @param {number} a @param {number} b @param {number} c @param {number} maxSweeps
 */
function tripleQuality(D, a, b, c, maxSweeps) {
  try {
    return triangleQuality(embedTriangle(D[a][b], D[a][c], D[b][c]), maxSweeps).Q;
  } catch {
    return NaN;
  }
}

/**
 * How poorly a chart serves a gene's tree, or NaN where it cannot, as
 * charts._chart_misfit: the out-of-plane residual and the anisotropy of the
 * triangle, as the length of their right-angled sum.
 * @param {number[]} s  the metric distances from the gene's tree to the three anchors
 * @param {number[][]} P  the triangle's vertices
 * @param {ReturnType<typeof trilaterationArrays>|null} tri  its trilateration
 *   constants, or null where they do not exist (a singular solve)
 * @param {number} anisotropy  sqrt(lambda_max) - sqrt(lambda_min) of the triangle
 */
function misfit(s, P, tri, anisotropy) {
  const sq = s.map((x) => x * x);
  let z = 0;
  if (!sq.some((x) => x === 0)) {
    if (tri === null) return NaN;
    const rhs0 = tri.rhsOff[0] - (sq[1] - sq[0]);
    const rhs1 = tri.rhsOff[1] - (sq[2] - sq[0]);
    const Xu = tri.aInv[0] * rhs0 + tri.aInv[1] * rhs1;
    const Xv = tri.aInv[2] * rhs0 + tri.aInv[3] * rhs1;
    const du = Xu - P[0][0];
    const dv = Xv - P[0][1];
    const negC = -(du * du + dv * dv - sq[0]);
    z = Math.sqrt(negC > 0 ? negC : 0);
  }
  return Math.hypot(Math.abs(z), anisotropy);
}

/**
 * Every chart a pool of anchors admits, measured, as charts.chart_table with
 * each anchor also a gene: the distances and B_frac of every pair, the triples
 * a < b < c, the quality of each, and the misfit of every gene on each.
 * @param {Tree[]} trees @param {string[]} labels @param {MetricOptions} metric @param {Numerics} numerics
 * @returns {ChartTable}
 */
export function chartTable(trees, labels, metric, numerics) {
  if (trees.length < 3) throw new Error(`a chart needs three anchors, and the pool holds ${trees.length}`);
  const { dist: D, qual: B } = anchorDistances(trees, metric);
  /** @type {number[][]} */
  const triples = [];
  const n = trees.length;
  for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) for (let c = b + 1; c < n; c++) triples.push([a, b, c]);
  const Q = triples.map(([a, b, c]) => tripleQuality(D, a, b, c, numerics.maxSweeps));
  const fit = trees.map(() => new Array(triples.length).fill(NaN));
  // The distance from each gene's tree to each anchor, measured once, in the
  // order _chart_misfit measures it (the gene's tree first).
  /** @type {(number|undefined)[][]} */
  const toAnchor = trees.map(() => new Array(n));
  const distance = (/** @type {number} */ g, /** @type {number} */ a) => {
    let s = toAnchor[g][a];
    if (s === undefined) toAnchor[g][a] = s = branchScore(trees[g], trees[a], metric)[0];
    return s;
  };
  triples.forEach(([a, b, c], column) => {
    if (!Number.isFinite(Q[column])) return;
    const P = embedTriangle(D[a][b], D[a][c], D[b][c]);
    let tri = null;
    try {
      tri = trilaterationArrays(P[0], P[1], P[2]);
    } catch {
      tri = null;
    }
    const { lmin, lmax } = triangleQuality(P, numerics.maxSweeps);
    const anisotropy = Math.sqrt(Math.max(lmax, 0)) - Math.sqrt(Math.max(lmin, 0));
    trees.forEach((_tree, g) => {
      fit[g][column] = misfit([distance(g, a), distance(g, b), distance(g, c)], P, tri, anisotropy);
    });
  });
  return { labels, D, B, triples, Q, genes: labels.slice(), fit };
}

/** The pairs a set of triples measures, as ChartTable.covered_pairs. @param {ChartTable} table @param {number[]} rows */
function coveredPairs(table, rows) {
  const n = table.labels.length;
  const W = Array.from({ length: n }, () => new Array(n).fill(0));
  for (const r of rows) {
    const [a, b, c] = table.triples[r];
    for (const [i, j] of [[a, b], [a, c], [b, c]]) W[i][j] = W[j][i] = 1;
  }
  return W;
}

/**
 * How much of the anchor geometry a set of triples keeps, as
 * ChartTable.reconstruction_error: the anchors re-embedded from the covered
 * pairs, scored against every pair.
 * @param {ChartTable} table @param {number[]} rows @param {Numerics} numerics
 */
export function reconstructionError(table, rows, numerics) {
  const X = smacof(table.D, coveredPairs(table, rows), 2, numerics);
  const d = pairwise(X);
  const n = table.labels.length;
  let total = 0;
  let miss = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      total += table.D[i][j] ** 2;
      miss += (table.D[i][j] - d[i][j]) ** 2;
    }
  }
  return total === 0 ? 0 : Math.sqrt(miss / total);
}

/**
 * The count of measured pairs that constrain the shape independently in the
 * plane, by the pebble game, as charts.independent_edge_count.
 * @param {number[][]} W
 */
export function independentEdgeCount(W) {
  const n = W.length;
  if (n < 2) return 0;
  /** @type {number[][]} */
  const covers = Array.from({ length: n }, () => []);
  const free = new Array(n).fill(2);
  /** @param {number} start @param {number} blocked */
  const bringPebble = (start, blocked) => {
    if (free[start] >= 2) return false;
    /** @type {Map<number, number>} */
    const cameFrom = new Map([[start, -1]]);
    const stack = [start];
    while (stack.length) {
      const point = /** @type {number} */ (stack.pop());
      for (const next of covers[point]) {
        if (cameFrom.has(next) || next === blocked) continue;
        cameFrom.set(next, point);
        if (free[next] > 0) {
          let node = next;
          while (cameFrom.get(node) !== -1) {
            const prev = /** @type {number} */ (cameFrom.get(node));
            covers[prev].splice(covers[prev].indexOf(node), 1);
            covers[node].push(prev);
            node = prev;
          }
          free[next] -= 1;
          free[start] += 1;
          return true;
        }
        stack.push(next);
      }
    }
    return false;
  };
  let count = 0;
  for (let u = 0; u < n; u++) {
    for (let v = u + 1; v < n; v++) {
      if (!(W[u][v] > 0)) continue;
      while (free[u] + free[v] < 4) {
        if (!(bringPebble(u, v) || bringPebble(v, u))) break;
      }
      if (free[u] + free[v] >= 4) {
        covers[u].push(v);
        free[u] -= 1;
        count += 1;
      }
    }
  }
  return count;
}

/**
 * Choose a covering set of charts, then add while it pays, as
 * ChartTable.select: cover every anchor, taking the triple that covers the
 * most anchors not yet covered and, among those, the lowest reconstruction
 * error; then add the triple that lowers the error most while it removes more
 * than tol.  Ties go to the lower row.  rigid says whether the chosen charts
 * hold the stitched frame still (Python warns when they do not).
 * @param {ChartTable} table
 * @param {{tol: number, qMin: number, bFracMin: number} & Numerics} options
 * @returns {{rows: number[], rigid: boolean}}
 */
export function selectCharts(table, options) {
  const { tol, qMin, bFracMin } = options;
  const usable = table.triples.flatMap(([a, b, c], r) =>
    (Number.isFinite(table.Q[r]) && table.Q[r] >= qMin &&
     Math.min(table.B[a][b], table.B[a][c], table.B[b][c]) >= bFracMin ? [r] : []));
  if (usable.length === 0) {
    throw new Error(`no triple of these anchors makes a usable chart: none has triangle quality at least ${qMin} ` +
                    `with every pair overlapping at least ${bFracMin}`);
  }
  /** @type {number[]} */
  const chosen = [];
  const uncovered = new Set(table.labels.map((_, i) => i));
  const newly = (/** @type {number} */ r) => table.triples[r].filter((i) => uncovered.has(i)).length;
  while (uncovered.size) {
    const candidates = usable.filter((r) => newly(r) > 0);
    if (!candidates.length) break;
    let best = -1;
    let bestKey = [0, 0];
    for (const r of candidates) {
      const key = [-newly(r), reconstructionError(table, [...chosen, r], options)];
      if (best < 0 || key[0] < bestKey[0] || (key[0] === bestKey[0] && key[1] < bestKey[1])) {
        best = r;
        bestKey = key;
      }
    }
    chosen.push(best);
    for (const i of table.triples[best]) uncovered.delete(i);
  }
  let error = reconstructionError(table, chosen, options);
  for (;;) {
    const rest = usable.filter((r) => !chosen.includes(r));
    if (!rest.length) break;
    let bestRow = -1;
    let bestError = Infinity;
    for (const r of rest) {
      const e = reconstructionError(table, [...chosen, r], options);
      if (e < bestError || (e === bestError && r < bestRow)) {
        bestError = e;
        bestRow = r;
      }
    }
    if (error - bestError <= tol) break;
    chosen.push(bestRow);
    error = bestError;
  }
  const rows = chosen.slice().sort((x, y) => x - y);
  const n = table.labels.length;
  const rigid = n < 2 || independentEdgeCount(coveredPairs(table, rows)) === 2 * n - 3;
  return { rows, rigid };
}

/**
 * Put every gene on the chosen chart it sits flattest on, as
 * charts.assign_genes: the least misfit, the first on a tie; a chart no gene
 * chose is left out.
 * @param {ChartTable} table @param {number[]} rows
 * @returns {{anchors: string[][], genes: string[][]}}
 */
export function assignGenes(table, rows) {
  if (!rows.length) throw new Error("no charts were given to assign genes to");
  /** @type {Map<number, string[]>} */
  const placed = new Map(rows.map((r) => [r, []]));
  table.genes.forEach((gene, g) => {
    let best = -1;
    rows.forEach((r) => {
      const f = table.fit[g][r];
      if (!Number.isNaN(f) && (best < 0 || f < table.fit[g][best])) best = r;
    });
    if (best < 0) throw new Error(`gene '${gene}' does not fit any of the chosen charts`);
    /** @type {string[]} */ (placed.get(best)).push(gene);
  });
  const chosen = [...placed].filter(([, names]) => names.length);
  return { anchors: chosen.map(([r]) => table.triples[r].map((i) => table.labels[i])),
           genes: chosen.map(([, names]) => names) };
}
