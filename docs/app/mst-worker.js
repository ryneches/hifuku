// The minimum spanning tree of the elites (mst.js), in a Web Worker, so
// that the page goes on drawing while the tree is found.  The page posts
// an id, the elites, the metric's weight and the chart's triangle; the
// worker posts the id with the tree's links and the extension factor, or
// with the reason it could not find them.
//
// A worker does not read the page's import map, and mst.js imports
// @hifuku/phylo by name, so `make bundle` (web/bundle.mjs) bundles this file
// into docs/app/bundles/mst-worker.js, which the page starts.
import { elitesTree } from "./mst.js";

/** The worker's global scope, which posts to the page. @type {any} */
const scope = globalThis;

scope.onmessage = (/** @type {MessageEvent} */ event) => {
  const { id, elites, w, vertices } = event.data;
  try {
    const { links, extension, elites: n } = elitesTree(elites, w, vertices);
    scope.postMessage({ id, links, extension, elites: n }, [links.buffer]);
  } catch (error) {
    scope.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
