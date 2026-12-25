import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend } from "../../docs/app/backend.js";
import { runSurvey } from "../../docs/app/driver.js";
import { downloadName, elitesNewick, surveyJson } from "../../docs/app/format.js";
import { makeTask } from "../../docs/app/inputs.js";
import { datasetKeyOf } from "../../docs/app/store.js";
import { fakeClock } from "./fake-clock.js";

test("downloadName joins the data set's key, the metric, the gene and the chart, with -paused for a paused survey", () => {
  const files = [{ name: "a.fa", bytes: new Uint8Array(1) }];
  const example = datasetKeyOf({ id: "f".repeat(64), key: "ncldv_markers", name: "NCLDV", files });
  const reader = datasetKeyOf({ id: `0123456789${"a".repeat(54)}`, key: "", name: "Your alignments", files });
  expect([example, reader]).toEqual(["ncldv_markers", "alignments-01234567"]);
  const parts = { dataset: example, metric: /** @type {const} */ ("branch_score"), gene: "polB", chart: "a+b+c" };
  expect(downloadName(parts, "json")).toBe("ncldv_markers-branch_score-polB-a+b+c.json");
  expect(downloadName(parts, "json", true)).toBe("ncldv_markers-branch_score-polB-a+b+c-paused.json");
  const quartet = { dataset: reader, metric: /** @type {const} */ ("quartet"), gene: "g1", chart: "x+y+z" };
  expect(downloadName(quartet, "nwk")).toBe("alignments-01234567-quartet-g1-x+y+z.nwk");
  expect(downloadName(quartet, "nwk", true)).toBe("alignments-01234567-quartet-g1-x+y+z-paused.nwk");
});

test("elitesNewick gives one tree on each line in the order given, skips null trees, and ends with a newline", () => {
  expect(elitesNewick([{ newick: "(b,(a,c));" }, { newick: null }, { newick: "(a,(b,c));" }]))
    .toBe("(b,(a,c));\n(a,(b,c));\n");
  expect(elitesNewick([{ newick: null }, { newick: null }])).toBe("");
  expect(elitesNewick([])).toBe("");
});

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/**
 * A backend for gene B with a stated walker count: a probed count follows
 * the machine's speed, and these tests are not about the probe.
 */
async function setup() {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = await makeTask(fw, "geneB");
  const opened = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(opened.device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  return { fw, task, opened, arithmetic,
           b: await Backend.open(opened.device, kernels, arithmetic, fw, task, { M: 64 }) };
}

test("the survey JSON has every field of the format, and is strict JSON", async () => {
  const { fw, task, b, arithmetic, opened } = await setup();
  const out = surveyJson(fw, b.task, await runSurvey(b, fw),
    { engine: "wgsl-browser", adapter: "test", arithmetic: arithmetic.name });
  for (const key of ["framework_digest", "task_digest", "history", "landscape", "qd", "elites",
                     "stop_reason", "host_rng", "params", "precision", "legs"])
    expect(out).toHaveProperty(key);
  // An unbroken run is one leg, from no variations to the last.
  expect(out.legs).toHaveLength(1);
  expect(out.legs[0].from).toBe(0);
  expect(out.legs[0].to).toBe(out.history.at(-1)[0]);
  expect(JSON.parse(JSON.stringify(out))).toEqual(out);
  expect(out.elites.every((/** @type {any} */ e) => typeof e.newick === "string")).toBe(true);
  // Each elite's chart coordinates lie within its niche.
  const { origin, cell } = b.task.inputs.requested;
  for (const e of out.elites) {
    expect(e.lam).toHaveLength(2);
    [e.i, e.j].forEach((k, n) => {
      expect(e.lam[n]).toBeGreaterThanOrEqual(origin + k * cell - 1e-12);
      expect(e.lam[n]).toBeLessThanOrEqual(origin + (k + 1) * cell + 1e-12);
    });
  }
  expect(out.schema_version).toBe(6);
  b.release();
  opened.device.destroy();
});

test("stop after the first checkpoint still gives survey JSON", async () => {
  const { fw, task, b, opened } = await setup();
  const control = new AbortController();
  const result = await runSurvey(b, fw, { signal: control.signal, onCheckpoint: () => control.abort() });
  expect(result.stopReason).toBe("stopped");
  expect(result.history.length).toBe(2);
  expect(result.elites.length).toBeGreaterThan(0);
  b.release();
  opened.device.destroy();
});

/**
 * A backend whose submission fails after the first checkpoint: in a browser,
 * a pending read can reject before device.lost resolves.  onFail runs as the
 * submission fails, so a test decides when the loss is reported.
 * @param {() => void} onFail
 * @param {any} task
 */
function failingBackend(onFail, task) {
  let submits = 0;
  const stats = { nKeys: 2, gain: 0, best: -10, eliteRange: 1, moves: new BigInt64Array(4) };
  return /** @type {any} */ ({
    task,
    readStats: async () => stats,
    readKeys: async (/** @type {number} */ since) => (since ? new Int32Array(0) : Int32Array.of(5, 9)),
    readElites: async () => ({ ij: Int32Array.of(0, 0, 0, 1), logl: Float64Array.of(-10, -11) }),
    readMap: async () => ({ r0: 0, c0: 0, rows: 1, cols: 2, values: Float64Array.of(-10, -11) }),
    submitBatch: async () => {
      if (++submits === 2) {
        onFail();
        throw new Error("AbortError: the buffer was destroyed before its map completed");
      }
    },
    finalize: async () => { throw new Error("unreachable"); },
    hostRngState: () => ({}),
  });
}

const FAKE_FW = { constants: { landscape_levels: [0, 0.5, 1], landscape_peaks: 1,
  halt_qd_guard_doublings: 2, halt_qd_guard_variations: 2000 } };
const FAKE_TASK = { params: { halt_rule: "qd_score", qd_tau: 0.25, rate_window: 10, logl_floor: null,
  logl_margin: null, logl_margin_coeff: 5 }, n_sites: 100, per_checkpoint: 64, n_checkpoints: 5,
  asks_for_a_halt: true };

test("a read that fails before the loss is reported still ends as device-lost", async () => {
  /** @type {(m: string) => void} */
  let lose = () => {};
  const lost = new Promise((resolve) => { lose = resolve; });
  // The loss is reported after the read has failed, and the clock does not
  // move, so the report always comes within the time the run waits for it.
  const clock = fakeClock();
  const b = failingBackend(() => queueMicrotask(() => lose("the GPU was reset")), FAKE_TASK);
  const result = await runSurvey(b, FAKE_FW, { lost, clock });
  expect(result.stopReason).toBe("device-lost");
  expect(result.lostMessage).toBe("the GPU was reset");
  expect(result.elites.length).toBe(2);
  const lengths = [result.history.length, result.qd.length, result.landscape.length, result.moves.length];
  expect(new Set(lengths).size).toBe(1);
});

test("a read that fails with no loss reported in time is an error", async () => {
  // The device never reports a loss, and the time the run waits for one has
  // passed as soon as it starts waiting.
  const lost = new Promise(() => {});
  const clock = { now: () => 0, after: () => Promise.resolve() };
  await expect(runSurvey(failingBackend(() => {}, FAKE_TASK), FAKE_FW, { lost, clock }))
    .rejects.toThrow(/AbortError/);
});

test("a lost device stops the run and keeps its checkpoints", async () => {
  const { fw, task, b, opened } = await setup();
  let fired = 0;
  // The clock does not move, so however long the device takes to report the
  // loss, the run waits for the report rather than calling it an error.
  const result = await runSurvey(b, fw, {
    lost: opened.lost, clock: fakeClock(),
    onCheckpoint: () => { if (++fired === 1) opened.device.destroy(); },
  });
  expect(result.stopReason).toBe("device-lost");
  expect(result.history.length).toBeGreaterThanOrEqual(2);
  expect(result.elites.length).toBeGreaterThan(0);
});
