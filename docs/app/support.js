// What the page supports for the tree metric of a framework.  The page runs
// a survey on a framework of the quartet metric, as the Python host does,
// but three of its tools use the branch score only: the minimum spanning
// tree of the elites, the survey JSON (which names no metric), and the
// places of dropped trees (which use the anchor distances of the chart
// search, each on the taxa that its anchor pair shares, while the walkers
// use the anchor distances on the placement taxa of the gene).  The
// page also builds frameworks with the branch score only.  For a quartet
// framework, these tools are off, and the page says why.

/** The page builds its frameworks with this metric only. */
export const BUILD_NOTE = "The page builds frameworks with the branch score only. " +
  "To survey with the quartet metric, build the framework with hifuku in Python (--metric quartet).";

/**
 * The tools of the page that a framework's metric permits, and the note
 * that the page shows for those that it does not.
 * @param {any} framework  framework.json, or null
 * @returns {{mst: boolean, download: boolean, layers: boolean, note: string|null}}
 */
export function metricSupport(framework) {
  if (framework?.metric !== "quartet") return { mst: true, download: true, layers: true, note: null };
  return {
    mst: false, download: false, layers: false,
    note: "This framework uses the quartet metric. The survey runs, but three tools are off: " +
      "the minimum spanning tree of the elites and the survey download, which use or name only " +
      "the branch score, and the places of dropped trees, which the page would measure on the " +
      "anchor distances of the chart search while the walkers are placed with the anchor " +
      "distances on the taxa that the gene shares with all three anchors. " + BUILD_NOTE,
  };
}

/** The reason that a dropped tree has no place on a quartet framework. */
export const LAYER_NOTE = "the page does not place dropped trees on a chart of the quartet metric";
