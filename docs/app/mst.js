// The minimum spanning tree of a survey's elites by their exact tree
// distances, and the chart's extension factor of it (Smith 2022), as
// hifuku.fidelity.minimum_spanning_tree and mst_extension compute them.
//
// The chart draws the tree's edges between the elites.  Where the chart
// keeps the tree distances, the edges are short and join neighbors on the
// chart.  Where it distorts them, long edges cross the chart, and the
// extension factor grows above 1.
//
// The work is quadratic in the elite count, so the page runs it in a worker
// (mst-worker.js).
//
// Ref: smith2022robust.

import { readNewick } from "@hifuku/phylo/newick.js";
import { cloudSample, pairColumns } from "@hifuku/phylo/quartet.js";
import { minimumSpanningTree, mstExtension, splitCoordinates } from "@hifuku/phylo/treespace.js";

/**
 * @typedef {{key: string, newick: string, place: number[]}} Elite
 *   an elite: its niche key "i,j", its tree, and its place (l1, l2) on the chart
 */

/**
 * The minimum spanning tree of elites, as the cell keys of its edges, and
 * the chart's extension factor of it.  An elite with no tree or no place is
 * left out.
 * @param {Elite[]} elites
 * @param {number} w  the weight of topology in the chart's metric
 * @param {number[][]} vertices  the chart's triangle P1, P2, P3 in the plane
 * @returns {{links: Int32Array, extension: number, elites: number}}
 */
export function elitesTree(elites, w, vertices) {
  const kept = elites.filter((e) => e.newick && e.place && Number.isFinite(e.place[0]) && Number.isFinite(e.place[1]));
  if (kept.length < 2) return { links: new Int32Array(0), extension: NaN, elites: kept.length };
  const trees = kept.map((e) => readNewick(e.newick).tree);
  // A split's key needs a position for each taxon; any one order serves,
  // since the trees hold the same taxa.
  const names = trees[0].names.slice(0, trees[0].nLeaves).sort();
  const globalIndex = new Map(names.map((name, i) => [name, i]));
  const { coords, width } = splitCoordinates(trees, w, globalIndex);
  const edges = minimumSpanningTree(coords, width);
  const xy = planeOf(kept, vertices);
  const cell = kept.map((e) => e.key.split(",").map(Number));
  const links = new Int32Array(2 * edges.length);
  for (let k = 0; k < edges.length; k += 2) {
    const a = cell[edges[k]], b = cell[edges[k + 1]];
    links.set([a[0], a[1], b[0], b[1]], 2 * k);
  }
  return { links, extension: mstExtension(edges, xy), elites: kept.length };
}

/**
 * The inputs of the quartet distances of elites on the device, as
 * hifuku.widgets.SurveyView.show_mst reads them: the quartet columns of
 * each elite on the cloud sample (ordination.cloud_sample: framework.quartet
 * n quartets on the taxa that every elite holds), and the position of each
 * elite on the plane of the anchor distances on the gene's placement taxa.
 * An elite with no tree or no place is left out.  leftOut is the count of
 * taxa that some elites hold and others do not, which the sample does not
 * use.  Elites that share fewer taxa than framework.quartet.min_taxa are
 * refused, as cloudSample refuses them.
 * @param {Elite[]} elites
 * @param {{n: number, salt: string, min_taxa: number}} quartet  the quartet fields of framework.json
 * @param {Map<string, number>} globalIndex  the global index of each taxon of the framework
 * @param {number[][]} vertices  the vertices P1, P2, P3 of the gene's placement
 * @returns {{elites: Elite[], columns: {top: Int32Array, central: Float32Array, s: Float64Array},
 *   xy: Float64Array, leftOut: number}}
 */
export function quartetTreeInputs(elites, quartet, globalIndex, vertices) {
  const kept = elites.filter((e) => e.newick && e.place && Number.isFinite(e.place[0]) && Number.isFinite(e.place[1]));
  const trees = kept.map((e) => readNewick(e.newick).tree);
  const { rows, leftOut } = cloudSample(trees, quartet.n, BigInt(quartet.salt), globalIndex, quartet.min_taxa);
  return { elites: kept, columns: pairColumns(trees, rows, globalIndex), xy: planeOf(kept, vertices), leftOut };
}

/**
 * The position of each elite on the plane of a triangle: x and y of each
 * place (l1, l2), P3 + l1 (P1 - P3) + l2 (P2 - P3).
 * @param {Elite[]} elites @param {number[][]} vertices  P1, P2, P3
 */
function planeOf(elites, vertices) {
  const [p1, p2, p3] = vertices;
  const xy = new Float64Array(2 * elites.length);
  elites.forEach((e, k) => {
    const [l1, l2] = e.place;
    xy[2 * k] = p3[0] + l1 * (p1[0] - p3[0]) + l2 * (p2[0] - p3[0]);
    xy[2 * k + 1] = p3[1] + l1 * (p1[1] - p3[1]) + l2 * (p2[1] - p3[1]);
  });
  return xy;
}

/**
 * The minimum spanning tree of elites from the squared distances of every
 * pair, and the chart's extension factor of it, as
 * hifuku.fidelity.minimum_spanning_tree_of_distances and mst_extension give
 * them.  Prim's algorithm from the first elite; of two equally near elites,
 * the one of lower index joins first.  Squared distances give the tree of
 * the distances.
 * @param {{key: string}[]} elites  the elites, in the order of the distances
 * @param {Float64Array|Float32Array|number[]} d2  the squared distances, for i < j, row after row
 * @param {Float64Array|number[]} xy  the position of each elite on the chart's plane, x and y
 * @returns {{links: Int32Array, extension: number, elites: number}}
 */
export function elitesTreeOfDistances(elites, d2, xy) {
  const n = elites.length;
  if (n < 2) return { links: new Int32Array(0), extension: NaN, elites: n };
  if (d2.length !== (n * (n - 1)) / 2) {
    throw new Error(`${d2.length} squared distances do not match ${n} elites`);
  }
  if (xy.length !== 2 * n) throw new Error(`${xy.length / 2} positions do not match ${n} elites`);
  const edges = new Int32Array(2 * (n - 1));
  const inside = new Uint8Array(n);
  const best = new Float64Array(n).fill(Infinity);
  const via = new Int32Array(n);
  let v = 0;
  for (let step = 0; step < n - 1; step++) {
    inside[v] = 1;
    let next = -1;
    let nearest = Infinity;
    for (let u = 0; u < n; u++) {
      if (inside[u]) continue;
      const d = v < u ? d2[v * n - (v * (v + 1)) / 2 + u - v - 1] : d2[u * n - (u * (u + 1)) / 2 + v - u - 1];
      if (Number.isNaN(d)) {
        throw new Error(`the squared distance of elites ${Math.min(u, v)} and ${Math.max(u, v)} is not a number`);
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
    if (next < 0) throw new Error("no squared distance is finite");
    edges[2 * step] = via[next];
    edges[2 * step + 1] = next;
    v = next;
  }
  const cell = elites.map((e) => e.key.split(",").map(Number));
  const links = new Int32Array(2 * edges.length);
  for (let k = 0; k < edges.length; k += 2) {
    const a = cell[edges[k]], b = cell[edges[k + 1]];
    links.set([a[0], a[1], b[0], b[1]], 2 * k);
  }
  return { links, extension: mstExtension(edges, xy), elites: n };
}
