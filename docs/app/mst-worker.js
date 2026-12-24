// The minimum spanning tree of the elites (mst.js), in a Web Worker, so
// that the page goes on drawing while the tree is found.  The page posts
// an id, the elites, the metric's weight and the chart's triangle, or, for
// the quartet metric, the elites with the squared distances of their pairs
// (d2) and their positions on the plane (xy).  The worker posts the id with
// the tree's links and the extension factor, or with the reason it could
// not find them.
//
// For the quartet metric, the page first posts an id, the elites, the
// quartet fields of the framework (quartet), the global index of each taxon
// and the vertices of the gene's placement.  The worker posts the id with
// the inputs of the device (mst.js, quartetTreeInputs): the elites kept,
// their quartet columns, their positions and the count of taxa left out.
// The columns took about 6 ms for each elite at 16,384 quartets in Node on
// the CPU of an NVIDIA GB10, about 6 s for 1,000 elites, so the worker
// reads them and the page goes on.
//
// A worker does not read the page's import map, and mst.js imports
// @hifuku/phylo by name, so `make bundle` (web/bundle.mjs) bundles this file
// into docs/app/bundles/mst-worker.js, which the page starts.
import { elitesTree, elitesTreeOfDistances, quartetTreeInputs } from "./mst.js";

/** The worker's global scope, which posts to the page. @type {any} */
const scope = globalThis;

scope.onmessage = (/** @type {MessageEvent} */ event) => {
  const { id, elites, w, vertices, d2, xy, quartet, globalIndex } = event.data;
  try {
    if (quartet) {
      const inputs = quartetTreeInputs(elites, quartet, globalIndex, vertices);
      const { top, central, s } = inputs.columns;
      scope.postMessage({ id, inputs }, [top.buffer, central.buffer, s.buffer, inputs.xy.buffer]);
      return;
    }
    const { links, extension, elites: n } = d2
      ? elitesTreeOfDistances(elites, d2, xy)
      : elitesTree(elites, w, vertices);
    scope.postMessage({ id, links, extension, elites: n }, [links.buffer]);
  } catch (error) {
    scope.postMessage({ id, error: error instanceof Error ? error.message : String(error) });
  }
};
