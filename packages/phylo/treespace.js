// Trees as points of a Euclidean space, and the minimum spanning tree of a
// set of points, as hifuku.ordination.split_coordinates and
// hifuku.fidelity.minimum_spanning_tree and mst_extension compute them.
//
// On one taxon set the normalized branch-score distance is the Euclidean
// distance between two concatenated vectors: the unit-length split-length
// vector scaled by sqrt((1 - w) / 2), and the split-indicator vector scaled
// by sqrt(w / (2m - 6)).  A cloud of trees is then a set of points, and the
// minimum spanning tree of their tree distances is found without the full
// distance matrix.
//
// Ref: kuhner1994branch; robinson1981rf; gower1966pcoa; smith2022robust.

import { splitArrays } from "./metric.js";

/** @typedef {import("./tree.js").Tree} Tree */

/**
 * The coordinates of trees on one taxon set, as
 * ordination.split_coordinates: one row of 2S values for each tree, where S
 * is the number of distinct splits over all of them, in ascending key order.
 * The first S columns hold the scaled lengths and the rest the scaled
 * indicators.
 * @param {Tree[]} trees  trees that hold the same taxa
 * @param {number} w  the weight of topology
 * @param {Map<string, number>} globalIndex  each taxon's position in the taxon table
 * @returns {{coords: Float64Array, width: number}}
 */
export function splitCoordinates(trees, w, globalIndex) {
  const n = trees.length;
  if (n === 0) return { coords: new Float64Array(0), width: 0 };
  const first = new Set(trees[0].names.slice(0, trees[0].nLeaves));
  for (const t of trees) {
    const names = t.names.slice(0, t.nLeaves);
    if (names.length !== first.size || !names.every((name) => first.has(name))) {
      throw new Error("splitCoordinates needs trees that hold the same taxa");
    }
  }
  const splits = trees.map((t) => splitArrays(t, globalIndex));
  const union = [...new Set(splits.flatMap((s) => s.keys))].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  const column = new Map(union.map((key, k) => [key, k]));
  const s = union.length;
  const width = 2 * s;
  const rfMax = 2 * first.size - 6;
  const lengthScale = w < 1 ? Math.sqrt((1 - w) / 2) : 0;
  const indicatorScale = w > 0 && rfMax > 0 ? Math.sqrt(w / rfMax) : 0;
  const coords = new Float64Array(n * width);
  splits.forEach(({ keys, lengths }, row) => {
    let sq = 0;
    for (const l of lengths) sq += l * l;
    const norm = Math.sqrt(sq);
    const scale = norm > 0 ? lengthScale / norm : 0;
    keys.forEach((key, k) => {
      const col = /** @type {number} */ (column.get(key));
      coords[row * width + col] = scale * lengths[k];
      coords[row * width + s + col] = indicatorScale;
    });
  });
  return { coords, width };
}

/**
 * The edges of a minimum spanning tree of points by Euclidean distance, as
 * fidelity.minimum_spanning_tree: Prim's algorithm on the complete graph,
 * each distance computed when it is needed, so the memory is linear in the
 * point count and the time quadratic in it.  Of two equally near points, the
 * one of lower index joins first.
 * @param {Float64Array|number[]} coords  the points, row after row
 * @param {number} width  the coordinates of each point
 * @returns {Int32Array}  for each point but the first, the point it joined and its own index, in the order they joined
 */
export function minimumSpanningTree(coords, width) {
  const n = width > 0 ? Math.floor(coords.length / width) : 0;
  const edges = new Int32Array(2 * Math.max(n - 1, 0));
  if (n < 2) return edges;
  const inside = new Uint8Array(n);
  const best = new Float64Array(n).fill(Infinity);
  const via = new Int32Array(n);
  let v = 0;
  for (let step = 0; step < n - 1; step++) {
    inside[v] = 1;
    const base = v * width;
    let next = -1;
    let nearest = Infinity;
    for (let u = 0; u < n; u++) {
      if (inside[u]) continue;
      let d = 0;
      const at = u * width;
      for (let c = 0; c < width; c++) {
        const diff = coords[at + c] - coords[base + c];
        d += diff * diff;
      }
      if (d < best[u]) {
        best[u] = d;
        via[u] = v;
      }
      if (best[u] < nearest) {
        nearest = best[u];
        next = u;
      }
    }
    edges[2 * step] = via[next];
    edges[2 * step + 1] = next;
    v = next;
  }
  return edges;
}

/**
 * Smith's minimum spanning tree extension factor of a map, as
 * fidelity.mst_extension: the length on the map of the minimum spanning
 * tree of the original distances, over the length of the minimum spanning
 * tree of the map's own distances.  1 when the map keeps the tree; NaN for
 * fewer than two points, or a map whose points coincide.
 * @param {Int32Array} edges  the minimum spanning tree of the original distances
 * @param {Float64Array|number[]} xy  the positions on the map, x and y of each point
 */
export function mstExtension(edges, xy) {
  const n = Math.floor(xy.length / 2);
  if (n < 2) return NaN;
  /** @param {Int32Array} e */
  const length = (e) => {
    let total = 0;
    for (let k = 0; k < e.length; k += 2) {
      total += Math.hypot(xy[2 * e[k]] - xy[2 * e[k + 1]], xy[2 * e[k] + 1] - xy[2 * e[k + 1] + 1]);
    }
    return total;
  };
  const own = length(minimumSpanningTree(xy, 2));
  return own > 0 ? length(edges) / own : NaN;
}
