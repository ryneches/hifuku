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
  const [p1, p2, p3] = vertices;
  const xy = new Float64Array(2 * kept.length);
  kept.forEach((e, k) => {
    const [l1, l2] = e.place;
    xy[2 * k] = p3[0] + l1 * (p1[0] - p3[0]) + l2 * (p2[0] - p3[0]);
    xy[2 * k + 1] = p3[1] + l1 * (p1[1] - p3[1]) + l2 * (p2[1] - p3[1]);
  });
  const cell = kept.map((e) => e.key.split(",").map(Number));
  const links = new Int32Array(2 * edges.length);
  for (let k = 0; k < edges.length; k += 2) {
    const a = cell[edges[k]], b = cell[edges[k + 1]];
    links.set([a[0], a[1], b[0], b[1]], 2 * k);
  }
  return { links, extension: mstExtension(edges, xy), elites: kept.length };
}
