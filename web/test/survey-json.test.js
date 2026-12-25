// The survey JSON of schema 6: the metric, the identity of the data set, and
// for the quartet metric its constants and the placement of the gene.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { surveyJson } from "../../docs/app/format.js";
import { makeTask, parseTask } from "../../docs/app/inputs.js";
import { buildSetup, sizedTask } from "../../docs/app/gpu/setup.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const RESULT = /** @type {any} */ ({ history: [[0, 1]], landscape: [[2]], qd: [[3]], moves: [[4]],
  checkpointSeconds: [5], halted: false, haltIter: -1, stopReason: "stopped", legs: [{ from: 0, to: 1 }],
  wallSeconds: 6, pausedSeconds: 7, hostRng: { s: 8 }, dropped: 9, capacity: 10,
  elites: [{ i: 0, j: 1, logl: -11, z: [12, 13], lam: [14, 15], newick: "(a,b);" }] });
const DEVICE = { engine: "e", adapter: "a", arithmetic: "x" };

/** The keys of the schema 4 output. */
const SCHEMA_4_KEYS = [
  "format", "schema_version", "dataset", "framework_digest", "model", "chart", "chart_anchors", "gene",
  "task_digest", "seed", "n_iters", "n_walkers", "checkpoint_every", "params", "engine", "device",
  "precision", "history", "landscape", "qd", "moves", "moves_shape", "checkpoint_seconds", "halted",
  "halt_iter", "stop_reason", "legs", "wall_seconds", "paused_seconds", "host_rng", "elites", "dropped",
  "capacity"];

/** @param {string} example */
async function setup(example) {
  const fw = read(`../../docs/app/data/examples/${example}/framework.json`);
  const first = await makeTask(fw, Object.keys(fw.alignments).sort()[0]);
  return { fw, task: sizedTask(buildSetup(fw, first, { M: 64, limits: fw.constants.export_limits })) };
}

/** The identity of a data set, as datasetId gives it. */
const DATASET_ID = "ab".repeat(32);

test("a branch-score survey has the schema 4 keys, the metric and the data set id, each with the value its source gives", async () => {
  const { fw, task } = await setup("synthetic_2d");
  const out = surveyJson(fw, task, RESULT, DEVICE, null, DATASET_ID);
  expect(Object.keys(out).sort()).toEqual([...SCHEMA_4_KEYS, "metric", "dataset_id"].sort());
  const p = task.params;
  expect(out).toEqual({
    format: "hifuku-web-survey", schema_version: 6, metric: "branch_score", dataset_id: DATASET_ID,
    dataset: fw.dataset, framework_digest: fw.framework_digest, model: fw.model,
    chart: task.chart, chart_anchors: fw.chart.anchors, gene: task.gene, task_digest: task.task_digest,
    seed: p.seed, n_iters: p.n_iters, n_walkers: task.M, checkpoint_every: task.per_checkpoint, params: p,
    engine: "e", device: { adapter: "a", arithmetic: "x" },
    precision: { logL: "float32", z: "float-float", lam: "float-float", edge_len: "float32" },
    history: RESULT.history, landscape: RESULT.landscape, qd: RESULT.qd, moves: RESULT.moves,
    moves_shape: [fw.constants.n_move_types, fw.constants.move_counters.length],
    checkpoint_seconds: RESULT.checkpointSeconds, halted: false, halt_iter: -1, stop_reason: "stopped",
    legs: RESULT.legs, wall_seconds: 6, paused_seconds: 7, host_rng: RESULT.hostRng,
    elites: [{ i: 0, j: 1, logL: -11, z: [12, 13], lam: [14, 15], newick: "(a,b);" }],
    dropped: 9, capacity: 10 });
});

test("a branch-score survey given no placement has no quartet keys", async () => {
  const { fw, task } = await setup("synthetic_2d");
  const out = surveyJson(fw, task, RESULT, DEVICE, null);
  for (const key of ["quartet", "quartet_n", "placement_anchors"]) expect(out).not.toHaveProperty(key);
});

test("a quartet survey holds the constants of the metric and the placement, with the salt as text", async () => {
  const { fw, task } = await setup("synthetic_2d");
  const placement = { n: 7689, taxa: [0, 2, 5], rows: [], table: {},
                      dist: [0.5, 0.75, 1.25], vertices: [[0, 0], [0.5, 0], [0.25, 0.5]] };
  const salt = "18446744073709551557";   // above 2^53, below 2^64
  expect(String(Number(salt))).not.toBe(salt);
  for (const held of [salt, BigInt(salt)]) {
    const quartetFw = { ...fw, metric: "quartet",
      quartet: { k: 12.5, rho: 0.25, x_star: 1.75, salt: held, n: 16384, min_taxa: 25 } };
    const out = surveyJson(quartetFw, task, RESULT, DEVICE, /** @type {any} */ (placement), DATASET_ID);
    expect(out.metric).toBe("quartet");
    expect(out.schema_version).toBe(6);
    expect(out.dataset_id).toBe(DATASET_ID);
    expect(out.quartet).toEqual({ k: 12.5, rho: 0.25, x_star: 1.75, salt, cap: 16384 });
    expect(typeof out.quartet.salt).toBe("string");
    expect(out.quartet_n).toBe(7689);
    expect(out.placement_anchors).toEqual({ taxa: [0, 2, 5], dist: [0.5, 0.75, 1.25],
                                             vertices: [[0, 0], [0.5, 0], [0.25, 0.5]] });
    expect(JSON.parse(JSON.stringify(out)).quartet.salt).toBe(salt);
  }
});

test("the quartet example's survey holds the framework's salt text and the page's own placement", async () => {
  const { fw, task } = await setup("ncldv_markers_quartet");
  const placement = parseTask(fw, task).quartet;
  expect(placement).not.toBeNull();
  const out = surveyJson(fw, task, RESULT, DEVICE, placement);
  expect(out.quartet.salt).toBe(fw.quartet.salt);
  expect(BigInt(out.quartet.salt)).toBeGreaterThan(BigInt(Number.MAX_SAFE_INTEGER));
  expect(out.quartet).toEqual({ k: fw.quartet.k, rho: fw.quartet.rho, x_star: fw.quartet.x_star,
                                salt: fw.quartet.salt, cap: fw.quartet.n });
  expect(out.quartet_n).toBe(fw.quartet_n[task.gene]);
  expect(out.placement_anchors.dist).toEqual(placement?.dist);
  expect(out.placement_anchors.taxa).toEqual(placement?.taxa);
  expect(out.placement_anchors.vertices).toEqual(placement?.vertices);
});

test("a placement without the quartet metric, or the quartet metric without a placement, is refused", async () => {
  const branch = await setup("synthetic_2d");
  const quartet = await setup("ncldv_markers_quartet");
  const placement = parseTask(quartet.fw, quartet.task).quartet;
  expect(() => surveyJson(branch.fw, branch.task, RESULT, DEVICE, placement))
    .toThrow(/placement.*branch score|branch score.*placement/);
  expect(() => surveyJson(quartet.fw, quartet.task, RESULT, DEVICE))
    .toThrow(/quartet.*placement/);
  expect(() => surveyJson(quartet.fw, quartet.task, RESULT, DEVICE, null))
    .toThrow(/quartet.*placement/);
});
