// The survey JSON of schema 5: the metric, and for the quartet metric its
// constants and the placement of the gene.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { surveyJson } from "../../docs/app/format.js";
import { makeTask } from "../../docs/app/inputs.js";
import { buildSetup, sizedTask } from "../../docs/app/gpu/setup.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

const RESULT = /** @type {any} */ ({ history: [], landscape: [], qd: [], moves: [], checkpointSeconds: [],
  halted: false, haltIter: -1, stopReason: "stopped", wallSeconds: 0, pausedSeconds: 0, hostRng: {}, elites: [],
  dropped: 0, capacity: 0 });
const DEVICE = { engine: "e", adapter: "a", arithmetic: "x" };

async function setup() {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const first = await makeTask(fw, Object.keys(fw.alignments)[0]);
  return { fw, task: sizedTask(buildSetup(fw, first, { M: 64, limits: fw.constants.export_limits })) };
}

test("a branch-score survey is the schema 4 output with the metric and the new version", async () => {
  const { fw, task } = await setup();
  const old = read("./survey_schema4.json");
  const out = surveyJson(fw, task, RESULT, DEVICE);
  expect(out).toEqual({ ...old, schema_version: 5, metric: "branch_score" });
  expect(Object.keys(out).sort()).toEqual([...Object.keys(old), "metric"].sort());
});

test("a branch-score survey given no placement has no quartet keys", async () => {
  const { fw, task } = await setup();
  const out = surveyJson(fw, task, RESULT, DEVICE, null);
  for (const key of ["quartet", "quartet_n", "placement_anchors"]) expect(out).not.toHaveProperty(key);
});

test("a quartet survey holds the constants of the metric and the placement, with the salt as text", async () => {
  const { fw, task } = await setup();
  const salt = "18446744073709551557";   // above 2^53, below 2^64
  expect(String(Number(salt))).not.toBe(salt);
  const quartetFw = { ...fw, metric: "quartet",
    quartet: { k: 12.5, rho: 0.25, x_star: 1.75, salt, n: 16384, min_taxa: 25 } };
  const placement = { n: 7689, taxa: [0, 2, 5], rows: [], table: {},
                      dist: [0.5, 0.75, 1.25], vertices: [[0, 0], [0.5, 0], [0.25, 0.5]] };
  const out = surveyJson(quartetFw, task, RESULT, DEVICE, /** @type {any} */ (placement));
  expect(out.metric).toBe("quartet");
  expect(out.schema_version).toBe(5);
  expect(out.quartet).toEqual({ k: 12.5, rho: 0.25, x_star: 1.75, salt, cap: 16384 });
  expect(typeof out.quartet.salt).toBe("string");
  expect(out.quartet_n).toBe(7689);
  expect(out.placement_anchors).toEqual({ taxa: [0, 2, 5], dist: [0.5, 0.75, 1.25],
                                           vertices: [[0, 0], [0.5, 0], [0.25, 0.5]] });
  // The text survives a round trip through JSON.
  expect(JSON.parse(JSON.stringify(out)).quartet.salt).toBe(salt);
});
