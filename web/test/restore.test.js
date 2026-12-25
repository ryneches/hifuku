// The device state of a survey, saved and restored (docs/app/backend.js): a
// survey restored in a fresh backend on a new device goes on as the survey
// that never stopped.
import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { openDevice, chooseArithmetic } from "../../docs/app/gpu/device.js";
import { Kernels } from "../../docs/app/gpu/kernels.js";
import { Backend, probeKey, SavedStateRefused } from "../../docs/app/backend.js";
import { runSurvey } from "../../docs/app/driver.js";
import { makeTask } from "../../docs/app/inputs.js";

/** @param {string} p */
const read = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), "utf8"));

/** A stated walker count, so that the probe does not choose the count. */
const M = 64;
const TAU = 0.25;
/**
 * The buffers that the setup writes and the kernels only read.  The setup
 * of the new backend writes them, and restore must not, so the fill below
 * leaves them as they are.
 */
const INPUTS = new Set(["walk_peel_inputs", "walk_place_data", "walk_model"]);

/** The framework, gene B's task, a new device, and the inputs of Backend.open on it. */
async function setup() {
  const fw = read("../../docs/app/data/examples/synthetic_2d/framework.json");
  const task = await makeTask(fw, "geneB");
  const { device } = await openDevice({ allowSoftware: true });
  const arithmetic = await chooseArithmetic(device, read("../../docs/app/data/probe.json"));
  const kernels = new Kernels(read(`../../docs/app/data/kernels-${arithmetic.name}.json`));
  return { fw, task, device, arithmetic, kernels };
}

/** The fields of a survey that do not depend on time. @param {any} r */
const timeless = (r) => ({ stopReason: r.stopReason, halted: r.halted, haltIter: r.haltIter,
  history: r.history, landscape: r.landscape, qd: r.qd, moves: r.moves, elites: r.elites,
  dropped: r.dropped, capacity: r.capacity, hostRng: r.hostRng });

test("a survey saved at checkpoint 2 and restored in a fresh backend runs on to checkpoint 5 as the survey that never stopped",
  { timeout: 600000 }, async () => {
    const s0 = await setup();
    const b0 = await Backend.open(s0.device, s0.kernels, s0.arithmetic, s0.fw, s0.task, { M });
    const pc = b0.task.per_checkpoint;
    const want = await runSurvey(b0, s0.fw, { settings: { budget: 5 * pc, tau: TAU, halt: false } });
    b0.release();
    s0.device.destroy();

    const s1 = await setup();
    const b1 = await Backend.open(s1.device, s1.kernels, s1.arithmetic, s1.fw, s1.task, { M });
    const first = await runSurvey(b1, s1.fw, { settings: { budget: 2 * pc, tau: TAU, halt: false } });
    const saved = await b1.saveState();
    // The saved words are the bound that the claimed slots and the field
    // widths give: each claimed slot's pool fields and state, then slot_map,
    // stats and walk_rng whole.
    const claimed = await b1.archive.occupiedSlots();
    const slotWords = s1.fw.layout.pool_fields.reduce((/** @type {number} */ a, /** @type {[string, number]} */ f) =>
      a + f[1], 0) + b1.archive.stateDim;
    const wholeWords = ["slot_map", "stats", "walk_rng"].reduce((a, n) => a + b1.resident.get(n).words, 0);
    const savedWords = Object.values(saved.buffers).flat().reduce((a, r) => a + r.words.length, 0);
    expect(savedWords).toBe(claimed * slotWords + wholeWords);
    b1.release();
    s1.device.destroy();

    const s2 = await setup();
    const b2 = await Backend.reopen(s2.device, s2.kernels, s2.arithmetic, s2.fw, s2.task, saved, {});
    // Every buffer that the saved state does not hold, other than the inputs
    // that the setup writes, is filled with 0xffffffff, so that a buffer
    // that a pass reads before it writes it, and that the saved state leaves
    // out, changes the survey.
    for (const [name, { words }] of b2.resident.buffers) {
      if (!(name in saved.buffers) && !INPUTS.has(name)) {
        b2.resident.write(name, 0, new Uint32Array(words).fill(0xffffffff));
      }
    }
    const got = await runSurvey(b2, s2.fw, { from: first.carry,
      settings: { budget: 5 * pc, tau: TAU, halt: false } });
    b2.release();
    s2.device.destroy();
    expect(timeless(got)).toEqual(timeless(want));
  });

test("restore refuses a saved state whose header differs, and names the field", { timeout: 600000 }, async () => {
  const s = await setup();
  const b = await Backend.open(s.device, s.kernels, s.arithmetic, s.fw, s.task, { M });
  const saved = await b.saveState();
  saved.header.walkers += 1;
  const refused = await b.restore(saved).catch((/** @type {unknown} */ e) => e);
  expect(refused).toBeInstanceOf(SavedStateRefused);
  expect(/** @type {SavedStateRefused} */ (refused).reason).toMatch(/walkers/);
  b.release();
  s.device.destroy();
});

test("restore refuses a backend that has run a pass, and names reopen", { timeout: 600000 }, async () => {
  const s = await setup();
  const b = await Backend.open(s.device, s.kernels, s.arithmetic, s.fw, s.task, { M });
  const saved = await b.saveState();
  await runSurvey(b, s.fw, { settings: { budget: b.task.per_checkpoint, tau: TAU, halt: false } });
  await expect(b.restore(saved)).rejects.toThrow(/Backend\.reopen/);
  b.release();
  s.device.destroy();
});

test("probeKey gives the same key as before the adapter identity was taken out of it", () => {
  const device = /** @type {any} */ ({ limits: { maxBufferSize: 268435456,
    maxStorageBufferBindingSize: 134217728, maxComputeWorkgroupStorageSize: 32768,
    maxComputeInvocationsPerWorkgroup: 256 } });
  const framework = { constants: { hifuku_version: "0.29.1.dev3+g1a2b3c4", walker_probe_fraction: 0.9,
    walker_probe_smallest: 32 } };
  const task = { K: 8, inputs: { sizes: { n_states: 4 } } };
  const named = { vendor: "nvidia", architecture: "blackwell", device: "", description: "NVIDIA GB10" };
  const unnamed = { vendor: "", architecture: "", device: "", description: "" };
  // The keys that probeKey gave before adapterIdentity was taken out of it.
  expect(probeKey(device, named, framework, task)).toBe('{"adapter":["nvidia","blackwell","","NVIDIA GB10"],'
    + '"hifuku":"0.29.1","fraction":0.9,"smallest":32,"states":4,"walkSteps":8}');
  expect(probeKey(device, unnamed, framework, task)).toBe('{"adapter":["limits",268435456,134217728,32768,256],'
    + '"hifuku":"0.29.1","fraction":0.9,"smallest":32,"states":4,"walkSteps":8}');
});
