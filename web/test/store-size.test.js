// The host bytes of one saved survey (docs/app/store.js, entryBytes), as the
// page keeps it: the NCLDV gene with the most taxa, at the quick budget, with
// the walker count that the probe chooses on this device.  The test prints
// each part, and the bound of the saved state: the persistent buffers at the
// pool's full capacity.  It asserts only that the saved state holds bytes.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { runSurvey } from "../../docs/app/driver.js";
import { makeTasks, makeTask } from "../../docs/app/inputs.js";
import { surveyJson } from "../../docs/app/format.js";
import { Session } from "../../docs/app/session.js";
import { entryBytes, sizeOf } from "../../docs/app/store.js";
import { optional } from "./optional.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** The buffers of a saved state (backend.js, saveState). */
const PERSISTENT = ["pool", "pool_state", "slot_map", "stats", "walk_rng"];

/**
 * Each niche's value by key, from a checkpoint map, as the page records it
 * (main.js, cellsOf).
 * @param {{r0: number, c0: number, rows: number, cols: number, values: Float64Array}} map
 * @param {number} nOff
 */
function byKeyOf(map, nOff) {
  /** @type {Map<string, number>} */
  const byKey = new Map();
  for (let r = 0; r < map.rows; r++) {
    for (let c = 0; c < map.cols; c++) {
      const v = map.values[r * map.cols + c];
      if (!Number.isNaN(v)) byKey.set(`${map.r0 + r - nOff},${map.c0 + c - nOff}`, v);
    }
  }
  return byKey;
}

/** @param {number} n */
const mib = (n) => `${n} bytes (${(n / 2 ** 20).toFixed(2)} MiB)`;

test.skipIf(!optional("bench"))("the host bytes of one saved NCLDV survey", { timeout: 1800000 }, async () => {
  const fw = read("../../docs/app/data/examples/ncldv_markers/framework.json");
  // The gene with the most taxa; of genes with as many, the one with the
  // most sites.
  const tasks = await makeTasks(fw);
  const largest = tasks.reduce((a, t) =>
    t.n_leaves > a.n_leaves || (t.n_leaves === a.n_leaves && t.n_sites > a.n_sites) ? t : a);
  const gene = largest.gene;
  const requested = { ...fw.requested, n_iters: fw.constants.budget_quick };
  const exported = await makeTask(fw, gene, requested);

  const { device, adapterInfo } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  const b = await Backend.open(device, kernels, arithmetic, fw, exported, { adapterInfo, storage: null });
  const task = b.task;

  // The session as the page fills it at each checkpoint and at the end (keep).
  const session = new Session();
  const result = await runSurvey(b, fw, {
    settings: { budget: task.params.n_iters, tau: task.params.qd_tau, halt: task.asks_for_a_halt },
    onCheckpoint: async (cp) => {
      if (!cp.map) return;
      const byKey = byKeyOf(cp.map, task.grid.n_off);
      const changed = session.changed(byKey);
      const trees = changed.length ? await b.readTrees(changed) : null;
      session.recordCheckpoint(cp.iters, byKey);
      if (trees) session.recordTrees(cp.iters, trees);
    } });
  session.finish(result.elites, surveyJson(fw, task, result,
    { engine: "wgsl-browser", adapter: b.identity.adapter, arithmetic: arithmetic.name }, null, "dataset"));
  const saved = await b.saveState();
  const worstSaved = 4 * PERSISTENT.reduce((n, name) => n + b.resident.get(name).words, 0);
  const capacity = b.archive.capacity;
  const claimed = await b.archive.occupiedSlots();
  b.release();
  device.destroy();

  // The base framework belongs to the data set (storeBytes counts it with
  // the input), so it is counted first and the survey's charts leave it out.
  const seen = new Set();
  const framework = sizeOf(fw, seen);
  const parts = entryBytes(/** @type {any} */ ({ session, saved, framework: fw, task: exported }), seen);
  const worstSurvey = parts.total - parts.saved + worstSaved;
  console.log([
    `adapter ${b.identity.adapter}, arithmetic ${arithmetic.name}`,
    `gene ${gene}: ${exported.n_leaves} taxa, ${exported.n_sites} sites`,
    `walkers ${task.M}, pool capacity ${capacity} slots, ${claimed} claimed, ` +
      `${result.history.at(-1)?.[0] ?? 0} variations, stop reason ${result.stopReason}`,
    `output ${mib(parts.output)}, history ${mib(parts.history)}, saved ${mib(parts.saved)}, ` +
      `charts ${mib(parts.charts)}, total ${mib(parts.total)}`,
    `saved state at the full pool capacity ${mib(worstSaved)}`,
    `one survey at the full pool capacity ${mib(worstSurvey)}; ten ${mib(10 * worstSurvey)}`,
    `the data set's base framework ${mib(framework)}`,
  ].join("\n"));
  expect(parts.saved).toBeGreaterThan(0);
});
