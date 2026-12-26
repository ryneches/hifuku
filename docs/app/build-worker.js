// The framework build of the browser application (build.js), in a Web
// Worker, so that the page goes on drawing and answering while neighbor
// joining and chart selection run.  The page posts the alignment files,
// defaults.json and the tree metric ("branch_score" when it posts none);
// the worker posts each progress line, each structured step (step), then the framework or the reason it
// could not be built.  With the reason, noChart tells whether no triple made
// a usable chart (NoUsableChartError).
//
// No browser is known to apply a page's import map inside a worker, and
// build.js imports the packages by name (@hifuku/exact, @hifuku/phylo).
// `make bundle` (web/bundle.mjs) therefore bundles this file and every
// module it imports into one file, docs/app/bundles/build-worker.js, which
// the page starts.
import { buildFramework } from "./build.js";
import { NoUsableChartError } from "./charts.js";

/** The worker's global scope, which posts to the page. @type {any} */
const scope = globalThis;

scope.onmessage = async (/** @type {MessageEvent} */ event) => {
  const { files, defaults, metric = "branch_score" } = event.data;
  try {
    const framework = await buildFramework(files, defaults, {
      metric, progress: (/** @type {string} */ text) => scope.postMessage({ progress: text }),
      onStep: (/** @type {object} */ step) => scope.postMessage({ step }),
    });
    scope.postMessage({ framework });
  } catch (error) {
    scope.postMessage({ error: error instanceof Error ? error.message : String(error),
                        noChart: error instanceof NoUsableChartError });
  }
};
