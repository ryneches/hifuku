// What the page supports for the tree metric of a framework.  The page runs
// a survey on a framework of the quartet metric, as the Python host does,
// with every tool: the minimum spanning tree of the elites from their
// quartet distances, the survey JSON with the metric, and the places of
// dropped trees with the placement of the gene shown.  The page builds
// frameworks with the branch score only, and for a quartet framework it
// says so.

/** The page builds its frameworks with this metric only. */
export const BUILD_NOTE = "The page builds frameworks with the branch score only. " +
  "To survey with the quartet metric, build the framework with hifuku in Python (--metric quartet).";

/**
 * The tools of the page that a framework's metric permits, and the note
 * that the page shows for the framework.  Every metric permits every tool.
 * The note of a quartet framework is BUILD_NOTE.
 * @param {any} framework  framework.json, or null
 * @returns {{mst: boolean, download: boolean, layers: boolean, note: string|null}}
 */
export function metricSupport(framework) {
  return { mst: true, download: true, layers: true, note: framework?.metric === "quartet" ? BUILD_NOTE : null };
}
