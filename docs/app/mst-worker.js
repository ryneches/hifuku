// The minimum spanning tree of the elites (mst.js), in a Web Worker, so
// that the page goes on drawing while the tree is found.  The page posts
// an id, the elites, the metric's weight and the chart's triangle, or, for
// the quartet metric, the elites with the squared distances of their pairs
// (d2) and their positions on the plane (xy).  The worker posts the id with
// the tree's links and the extension factor, or with the reason it could
// not find them.
//
// A worker does not read the page's import map, and mst.js imports
// @hifuku/phylo by name, so `make bundle` (web/bundle.mjs) bundles this file
// into docs/app/bundles/mst-worker.js, which the page starts.
import { elitesTree, elitesTreeOfDistances } from "./mst.js";

/** The worker's global scope, which posts to the page. @type {any} */
const scope = globalThis;

scope.onmessage = (/** @type {MessageEvent} */ event) => {
  const { id, elites, w, vertices, d2, xy } = event.data;
  try {
    const { links, extension, elites: n } = d2
      ? elitesTreeOfDistances(elites, d2, xy)
      : elitesTree(elites, w, vertices);
    scope.postMessage({ id, links, extension, elites: n }, [links.buffer]);
  } catch (error) {
    scope.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
