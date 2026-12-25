// The files the browser reads, and the survey JSON it writes.
// The survey JSON follows the fields of hifuku.survey_io.SurveyRecord.

/** @param {string} url */
export async function loadFramework(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

/**
 * The trees of a survey's elites as the text of a Newick file: one tree on
 * each line, in the order of the elites, and a newline after the last tree.
 * An elite with no tree has no line.  The text is empty when no elite has a
 * tree.
 * @param {{newick: string|null}[]} elites
 * @returns {string}
 */
export function elitesNewick(elites) {
  return elites.filter((e) => e.newick).map((e) => `${e.newick}\n`).join("");
}

/**
 * The name of a download without its extension: the key of the data set,
 * the metric, the gene and the chart, joined by hyphens.  The chart is its
 * anchors joined by "+".  The name of a paused survey ends with "-paused".
 * @param {{dataset: string, metric: import("./store.js").Metric, gene: string, chart: string}} parts
 * @param {boolean} [paused]
 * @returns {string}
 */
export function downloadStem({ dataset, metric, gene, chart }, paused = false) {
  return `${dataset}-${metric}-${gene}-${chart}${paused ? "-paused" : ""}`;
}

/**
 * The file name of a download: downloadStem, then the extension.
 * @param {{dataset: string, metric: import("./store.js").Metric, gene: string, chart: string}} parts
 * @param {"json"|"nwk"} ext
 * @param {boolean} [paused]
 * @returns {string}
 */
export function downloadName(parts, ext, paused = false) {
  return `${downloadStem(parts, paused)}.${ext}`;
}

/**
 * A copy of value in which every number that is not finite is null, so that
 * the result is strict JSON.
 * @param {any} value
 * @returns {any}
 */
function finite(value) {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (Array.isArray(value)) return value.map(finite);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, finite(v)]));
  }
  return value;
}

/**
 * The survey as JSON: the framework and task it ran, the engine and device,
 * every per-checkpoint row, how it stopped, and the elites with their trees.
 * Seals are not computed, but every field a seal is computed from is here.
 * A survey carried on past a pause with new settings, or past its halt or
 * budget (Continue), lists its legs: the variations made before each, its
 * budget, tau and halt, where it ended and why.  n_iters is the budget the
 * survey began with.
 * Schema 5 adds the metric.  A survey with a placement (a quartet survey)
 * also holds the constants of the quartet metric as the framework file
 * gives them (quartet: k, rho, x_star, the salt as decimal text because it
 * is a 64-bit integer, and cap, which is the framework's quartet.n, the cap
 * of the sample size), the gene's sample size (quartet_n) and the three
 * anchor distances on the gene's placement taxa with their vertices
 * (placement_anchors: taxa, dist, vertices).  A survey without a placement
 * has none of these three keys.  A quartet framework without a placement,
 * and a placement with a branch-score framework, are refused.
 * Schema 6 adds dataset_id: the identity of the data set that the survey
 * ran on, as datasetId gives it (the digest of the stems and the bytes of
 * its alignment files).  It is null when the caller does not give it.
 * @param {any} framework
 * @param {any} task
 * @param {import("./driver.js").SurveyResult} result
 * @param {{engine: string, adapter: string, arithmetic: string}} device
 * @param {import("./inputs.js").GenePlacement|null} [placement]  the gene's
 *   placement on a quartet chart; omitted for the branch score
 * @param {string|null} [datasetId]  the identity of the data set
 */
export function surveyJson(framework, task, result, device, placement = null, datasetId = null) {
  const p = task.params;
  const quartet = framework.metric === "quartet";
  if (quartet && !placement) {
    throw new Error("a survey of the quartet metric is written with the placement of its gene; none was given");
  }
  if (!quartet && placement) {
    throw new Error("a placement was given for a survey of the branch score, which has no placement");
  }
  const q = framework.quartet;
  return finite({
    format: "hifuku-web-survey",
    schema_version: 6,
    metric: quartet ? "quartet" : "branch_score",
    dataset: framework.dataset,
    dataset_id: datasetId,
    framework_digest: framework.framework_digest,
    model: framework.model,
    chart: task.chart,
    chart_anchors: framework.chart.anchors,
    gene: task.gene,
    task_digest: task.task_digest,
    seed: p.seed,
    n_iters: p.n_iters,
    n_walkers: task.M,
    checkpoint_every: task.per_checkpoint,
    params: p,
    engine: device.engine,
    device: { adapter: device.adapter, arithmetic: device.arithmetic },
    precision: { logL: "float32", z: "float-float", lam: "float-float", edge_len: "float32" },
    history: result.history,
    landscape: result.landscape,
    qd: result.qd,
    moves: result.moves,
    moves_shape: [framework.constants.n_move_types, framework.constants.move_counters.length],
    checkpoint_seconds: result.checkpointSeconds,
    halted: result.halted,
    halt_iter: result.haltIter,
    stop_reason: result.stopReason,
    legs: result.legs ?? [],
    wall_seconds: result.wallSeconds,
    paused_seconds: result.pausedSeconds,
    host_rng: result.hostRng,
    elites: result.elites.map((e) => ({ i: e.i, j: e.j, logL: e.logl, z: e.z, lam: e.lam, newick: e.newick })),
    dropped: result.dropped,
    capacity: result.capacity,
    ...(quartet && placement ? {
      quartet: { k: q.k, rho: q.rho, x_star: q.x_star, salt: String(q.salt), cap: q.n },
      quartet_n: placement.n,
      placement_anchors: { taxa: placement.taxa, dist: placement.dist, vertices: placement.vertices },
    } : {}),
  });
}
