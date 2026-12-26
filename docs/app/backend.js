// The survey bookkeeping of the device engine: the Backend protocol.
// Mirrors hifuku.device_backend.DeviceBackend with the engine hooks of
// hifuku.wgsl.backend.WgslBackend.

import { SYSTEM_CLOCK } from "./clock.js";
import { Archive } from "./gpu/archive.js";
import { kernelConstants } from "./gpu/constants.js";
import { Resident, replaySetup } from "./gpu/resident.js";
import { probeWalkers, walkerSize } from "./gpu/probe.js";
import { buildSetup, chooseWalkers, sizedTask } from "./gpu/setup.js";
import { completeTask } from "./inputs.js";
import { Walk } from "./gpu/walk.js";
import { maxOf, minOf } from "./numeric.js";
import { Pcg64 } from "@hifuku/exact/pcg64.js";
import { stateToNewick } from "./walkstate.js";

/**
 * The indices of values in ascending order, ties by index, as a stable sort.
 * @param {ArrayLike<number>} values
 */
function stableOrder(values) {
  return Array.from({ length: values.length }, (_, k) => k)
    .sort((a, b) => values[a] - values[b] || a - b);
}

/**
 * The first index at which sorted holds value or more, as np.searchsorted.
 * @param {Int32Array} sorted
 * @param {number} value
 */
function searchLeft(sorted, value) {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * The walker count whose largest buffers this device makes, as
 * WgslBackend.fit finds it: the walkers' largest buffers are made once, and
 * the count is halved on each out-of-memory error until they are made.
 * WebGPU reports no device memory, so the count is found by trying.
 * @param {GPUDevice} device
 * @param {any} task
 * @param {number} walkers  the count the limits allow
 */
async function fitWalkers(device, task, walkers) {
  const sizes = task.inputs.walker_bytes;
  for (;;) {
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    const buffers = sizes.map((/** @type {number} */ bytes) => device.createBuffer({
      size: Math.max(4, 4 * Math.ceil((walkers * bytes) / 4)), usage: GPUBufferUsage.STORAGE }));
    const invalid = await device.popErrorScope();
    const memory = await device.popErrorScope();
    for (const b of buffers) b.destroy();
    if (invalid) throw new Error(`the walkers' buffers could not be made on this GPU: ${invalid.message}`);
    if (!memory) return walkers;
    if (walkers === 1) {
      throw new Error(`one walker's buffers do not fit on this GPU: ${memory.message}`);
    }
    walkers = Math.floor(walkers / 2);
  }
}

/**
 * The release that a version names: "0.29.1" of "0.29.1.dev3+g1a2b3c4".
 * A build of the site between releases keeps the cache of the release.
 * @param {string} version
 */
export function releaseOf(version) {
  return /^\d+(\.\d+)*/.exec(String(version))?.[0] ?? String(version);
}

/** The format identifier of a saved device state. */
export const SAVED_STATE_FORMAT = "hifuku-saved-state";
/** The version of the saved device state's format. */
export const SAVED_STATE_VERSION = 1;

/** The buffers that a saved device state holds: those that a pass reads from an earlier pass. */
const PERSISTENT_BUFFERS = ["pool", "pool_state", "slot_map", "stats", "walk_rng"];

/**
 * The fields that a saved device state must share with the backend that
 * restores it, in the order in which restore compares them.
 * @typedef {{format: string, version: number, adapter: string, arithmetic: string, walkers: number,
 *   capacity: number, taskDigest: string, frameworkDigest: string}} SavedStateHeader
 */

/** The sentence that follows each reason why a saved state cannot be restored here. */
export const READ_ONLY_NOTE = "A survey goes on bit for bit only on the device that saved it, so here it can be "
  + "viewed, downloaded and shown as a layer, but not continued.";

/**
 * The name of an adapter for a reader, from its identity (adapterIdentity):
 * its names, or its limits when the browser names none.
 * @param {string} identity
 */
function adapterName(identity) {
  try {
    const parts = JSON.parse(identity);
    if (parts[0] === "limits") return `an unnamed GPU with the limits ${parts.slice(1).join(", ")}`;
    return parts.filter(Boolean).join(" ") || identity;
  } catch {
    return identity;
  }
}

/**
 * Why a saved state cannot be restored in a backend with the header here, or
 * null when the headers are equal.  The fields are compared in this order:
 * the format and its version, the adapter, the arithmetic, the walker count,
 * the pool's capacity, the task digest and the framework digest.  The reason
 * names the first field that differs and its two values, and READ_ONLY_NOTE
 * follows it.
 * @param {SavedStateHeader} saved
 * @param {SavedStateHeader} here
 * @returns {string|null}
 */
export function restoreRefusal(saved, here) {
  /** @type {string|null} */
  let reason = null;
  if (saved.format !== here.format) {
    reason = `This saved state has the format ${saved.format}. This page reads the format ${here.format}.`;
  } else if (saved.version !== here.version) {
    reason = `This saved state has version ${saved.version} of its format. This page reads version ${here.version}.`;
  } else if (saved.adapter !== here.adapter) {
    let [a, b] = [adapterName(saved.adapter), adapterName(here.adapter)];
    if (a === b) [a, b] = [saved.adapter, here.adapter];
    reason = `This survey was saved on another GPU (${a}). This page runs on ${b}.`;
  } else if (saved.arithmetic !== here.arithmetic) {
    reason = `This survey was saved with the arithmetic ${saved.arithmetic}. This page uses ${here.arithmetic}.`;
  } else if (saved.walkers !== here.walkers) {
    reason = `This survey was saved with ${saved.walkers} walkers. This device opens it with ${here.walkers}.`;
  } else if (saved.capacity !== here.capacity) {
    reason = `This survey was saved with a pool capacity of ${saved.capacity} slots. This device opens a pool `
      + `of ${here.capacity} slots.`;
  } else if (saved.taskDigest !== here.taskDigest) {
    reason = `This saved state has the task digest ${saved.taskDigest}. This survey has ${here.taskDigest}.`;
  } else if (saved.frameworkDigest !== here.frameworkDigest) {
    reason = `This saved state has the framework digest ${saved.frameworkDigest}. This chart has `
      + `${here.frameworkDigest}.`;
  }
  return reason === null ? null : `${reason} ${READ_ONLY_NOTE}`;
}

/** A saved state that a backend cannot restore.  Its reason is from restoreRefusal. */
export class SavedStateRefused extends Error {
  /** @param {string} reason */
  constructor(reason) {
    super(reason);
    this.name = "SavedStateRefused";
    /** Why the saved state cannot be restored, for the reader. */
    this.reason = reason;
  }
}

/**
 * The device state of a survey and the host fields that a resumed run
 * reads.  Each buffer has a list of ranges.  A range holds the words that
 * start at its word offset in the buffer.
 * @typedef {{header: SavedStateHeader, buffers: Record<string, {offset: number, words: Uint32Array}[]>,
 *   host: {rng: import("@hifuku/exact/pcg64.js").Pcg64State, knownNiche: Int32Array,
 *          knownSlot: Int32Array, lastBest: number}}} SavedState
 */

/**
 * The identity of an adapter, as JSON: its vendor, architecture, device and
 * description.  An adapter that the browser does not name is known by the
 * device's limits, which tell most GPUs apart.
 * @param {GPUDevice} device
 * @param {any} info  the adapter's information, where the page has it
 * @returns {string}
 */
export function adapterIdentity(device, info) {
  const named = info ?? /** @type {any} */ (device).adapterInfo ?? {};
  const names = [named.vendor, named.architecture, named.device, named.description];
  const adapter = names.some(Boolean) ? names
    : ["limits", device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize,
       device.limits.maxComputeWorkgroupStorageSize, device.limits.maxComputeInvocationsPerWorkgroup];
  return JSON.stringify(adapter);
}

/**
 * The walker probe's cache key, as walker_probe.cache_key: the adapter, the
 * release of Hifuku that exported the page's data, the state count and the
 * walk steps.  The taxon and pattern counts are not in it: they set the
 * gene's size, by which the probe chooses among the sweeps under the key.
 * @param {GPUDevice} device
 * @param {any} info  the adapter's information, where the page has it
 * @param {any} framework
 * @param {any} task
 * @returns {string}
 */
export function probeKey(device, info, framework, task) {
  const C = framework.constants;
  return JSON.stringify({
    adapter: JSON.parse(adapterIdentity(device, info)), hifuku: releaseOf(C.hifuku_version),
    fraction: C.walker_probe_fraction,
    smallest: C.walker_probe_smallest,
    states: task.inputs.sizes.n_states, walkSteps: task.K });
}

/**
 * Variations per second of one survey pass at walkers walkers, as
 * hifuku.walker_probe.pass_rate: a survey opened at that count with a pool
 * of a few passes, untimed warm-up passes, then the fastest of the timed
 * passes.  The survey's buffers are destroyed before the return.
 * @param {GPUDevice} device
 * @param {import("./gpu/kernels.js").Kernels} kernels
 * @param {{name: string, needsRuntime: boolean, runtimeGroup: number}} arithmetic
 * @param {any} framework
 * @param {any} task  a task that completeTask has completed
 * @param {number} walkers
 */
async function passRate(device, kernels, arithmetic, framework, task, walkers) {
  const C = framework.constants;
  const perPass = walkers * task.K;
  // One start state of 4 words a node for each seed (buildSetup).
  const nSeeds = task.inputs.start_state.length / (4 * task.inputs.sizes.n_nodes);
  const backend = await Backend.open(device, kernels, arithmetic, framework, task, {
    M: walkers,
    capacity: nSeeds + perPass * (C.walker_probe_warmup + C.walker_probe_passes + 1) });
  try {
    const keys = await backend.readKeys(0);
    await backend.readStats();
    let best = Infinity;
    for (let i = 0; i < C.walker_probe_warmup + C.walker_probe_passes; i++) {
      const started = performance.now();
      await backend.submitBatch(keys, perPass, -Infinity);
      if (i >= C.walker_probe_warmup) best = Math.min(best, (performance.now() - started) / 1000);
    }
    return perPass / best;
  } finally {
    backend.resident.release();
  }
}

/**
 * The size limits of a buffer of the device.  A buffer larger than either
 * limit cannot be made, as in WgslArchive._check_sizes.
 * @param {GPUDevice} device
 */
function bufferLimits(device) {
  return { storage: Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize),
           workgroups: device.limits.maxComputeWorkgroupsPerDimension };
}

/**
 * How a walker count was chosen: stated, the device's bound, a probe, or
 * the probe's cache (a sweep of this size, or interpolated or scaled from
 * the sweeps of others, listed in from), with the bound, the rates of the
 * probe and the probe's time in seconds.
 * @typedef {{source: string, bound: number|null, rates: Record<string, number>,
 *   from: {size: number, walkers: number}[], probeSeconds: number}} WalkerFit
 */

/**
 * The walker count of a survey of a task on this device, as Backend.open
 * chooses it (WgslBackend.fit).  A stated walker count, M or the task's
 * requested count, is kept.  Otherwise the bound is the largest count the
 * device's limits hold, halved on each out-of-memory error while the
 * walkers' largest buffers are tried, and the walker probe (probeWalkers)
 * times passes at counts up to the bound and keeps the smallest count near
 * the best throughput.  The probe reads its earlier results from storage,
 * and writes its new result there; without storage, it uses the browser's
 * localStorage.  probe false keeps the bound.  report hears the bound and
 * each step of the probe.  rate, when given, gives the variations per second
 * at a walker count in place of timed passes; clock times the probe.  cached
 * is true when earlier results gave the count with no timed pass.
 * @param {GPUDevice} device
 * @param {import("./gpu/kernels.js").Kernels} kernels
 * @param {{name: string, needsRuntime: boolean, runtimeGroup: number}} arithmetic
 * @param {any} framework
 * @param {any} task  a task that completeTask has completed
 * @param {{M?: number, probe?: boolean, adapterInfo?: any, storage?: Storage|null,
 *   report?: (event: import("./gpu/probe.js").ProbeEvent | {kind: "bound", walkers: number}) => void,
 *   rate?: (walkers: number) => Promise<number>, clock?: import("./clock.js").Clock}} [options]
 * @returns {Promise<{walkers: number, fit: WalkerFit, cached: boolean}>}
 */
export async function fitWalkerCount(device, kernels, arithmetic, framework, task,
                                     { M, probe = true, adapterInfo, storage, report = () => {}, rate,
                                       clock = SYSTEM_CLOCK } = {}) {
  const stated = M ?? (task.inputs.requested.n_walkers === "auto" ? undefined : task.inputs.requested.n_walkers);
  /** @type {WalkerFit} */
  const fit = { source: stated === undefined ? "bound" : "stated", bound: null, rates: {}, from: [],
    probeSeconds: 0 };
  // A stated walker count is not measured (WgslBackend.fit).
  if (stated !== undefined) return { walkers: stated, fit, cached: false };
  let walkers = await fitWalkers(device, task, chooseWalkers(framework, task, bufferLimits(device)));
  fit.bound = walkers;
  report({ kind: "bound", walkers });
  if (!probe) return { walkers, fit, cached: false };
  const started = clock.now();
  fit.source = "probe";
  const C = framework.constants;
  const sizes = task.inputs.sizes;
  let cached = false;
  walkers = await probeWalkers(walkers,
    { fraction: C.walker_probe_fraction, smallest: C.walker_probe_smallest,
      octaves: C.walker_probe_bucket_octaves, exponent: C.walker_probe_knee_exponent },
    probeKey(device, adapterInfo, framework, task),
    walkerSize({ taxa: sizes.n_leaves, patterns: sizes.n_patterns, states: sizes.n_states }),
    rate ?? ((m) => passRate(device, kernels, arithmetic, framework, task, m)),
    storage,
    (event) => {
      if (event.kind === "cached") {
        cached = true;
        fit.source = event.how === "measured" ? "cache" : event.how;
        fit.from = event.from.map((p) => ({ size: p.size, walkers: p.walkers }));
        fit.rates = event.how === "measured" ? event.from[0].rates ?? {} : {};
      } else if (event.kind === "rate") {
        fit.rates[event.walkers] = event.rate;
      }
      report(event);
    });
  fit.probeSeconds = (clock.now() - started) / 1000;
  return { walkers, fit, cached };
}

export class Backend {
  /**
   * @param {Resident} resident
   * @param {Archive} archive
   * @param {Walk} walk
   * @param {any} framework
   * @param {any} task
   */
  constructor(resident, archive, walk, framework, task) {
    this.resident = resident;
    this.archive = archive;
    this.walk = walk;
    this.framework = framework;
    this.task = task;
    this.rng = new Pcg64(task.host_rng);
    /** Every niche the driver has been given, sorted, and the slot of each. */
    this.knownNiche = new Int32Array(0);
    this.knownSlot = new Int32Array(0);
    this.lastBest = -Infinity;
    /** The longest submission of the last batch, in seconds. */
    this.lastSubmitSeconds = 0;
    /** Whether submitBatch has run a pass, after which restore refuses. */
    this.submitted = false;
    /**
     * How open chose the walker count: stated, the device's bound, a probe,
     * or the probe's cache (a sweep of this size, or interpolated or scaled
     * from the sweeps of others, listed in from), with the rates of the
     * probe and the pool's capacity in elites.
     * @type {{source: string, bound: number|null, rates: Record<string, number>, probeSeconds: number,
     *   from: {size: number, walkers: number}[], walkers: number, capacity: number, seeds: number}|null}
     */
    this.fit = null;
    /**
     * The adapter and the float-float arithmetic on which the survey runs,
     * which open sets.
     * @type {{adapter: string, arithmetic: string}}
     */
    this.identity = { adapter: "", arithmetic: "" };
  }

  /** The bytes of every buffer this survey holds on the device. */
  deviceBytes() {
    let words = 0;
    for (const b of this.resident.buffers.values()) words += b.words;
    return 4 * words;
  }

  /**
   * A backend where Python's prepare and seed end: the setup of the task,
   * built from its device inputs, with the seed placed in the pool, on this
   * device.  The walker count is the one given.  Otherwise the bound is the
   * largest count the device's limits hold, halved on each out-of-memory
   * error while the walkers' largest buffers are tried, and the walker
   * probe times passes at counts up to the bound and keeps the smallest
   * count near the best throughput (WgslBackend.fit).  The pool's capacity
   * is then halved on each out-of-memory error of the setup, down to what
   * the seeds need (WgslBackend._allocate).  capacity, when given, is the
   * pool's capacity to begin with.  probe false keeps the bound, for a
   * caller that needs the count to follow from the device's limits alone.
   * report, when given, hears the bound and each step of the probe.  storage,
   * when given, holds the probe's results in place of the browser's
   * localStorage, for example a store that writes only with the reader's
   * consent.  rate, when given, gives the variations per second at a walker
   * count in place of timed passes on the device, so that a test of the
   * probe does not depend on the machine's speed; clock times the probe for
   * the diagnostics.  The backend's fit records how its walker count was
   * chosen.
   * @param {GPUDevice} device
   * @param {import("./gpu/kernels.js").Kernels} kernels
   * @param {{name: string, needsRuntime: boolean, runtimeGroup: number}} arithmetic
   * @param {any} framework
   * @param {any} exported  a task of framework.json
   * @param {{M?: number, capacity?: number, probe?: boolean, adapterInfo?: any, storage?: Storage|null,
   *   report?: (event: import("./gpu/probe.js").ProbeEvent | {kind: "bound", walkers: number}) => void,
   *   rate?: (walkers: number) => Promise<number>, clock?: import("./clock.js").Clock}} [options]
   */
  static async open(device, kernels, arithmetic, framework, exported,
                    { M, capacity: asked, probe = true, adapterInfo, storage, report = () => {},
                      rate, clock = SYSTEM_CLOCK } = {}) {
    // The device inputs, computed once from the task's parsed data, for every
    // setup the loop below tries, and for every count the walker probe times.
    const task = completeTask(framework, exported);
    const limits = bufferLimits(device);
    const { walkers, fit } = await fitWalkerCount(device, kernels, arithmetic, framework, task,
      { M, probe, adapterInfo, storage, report, rate, clock });
    /** @type {number|undefined} */
    let capacity = asked;
    for (;;) {
      const built = buildSetup(framework, task, { M: walkers, limits, capacity });
      const sized = sizedTask(built);
      const resident = new Resident(device, kernels.sized(kernelConstants(framework, built)), sized.gene,
                                    arithmetic);
      // WebGPU does not throw when it cannot make a buffer: the buffer is
      // invalid, and the work that uses it is dropped.  The error scopes
      // catch that here, where every buffer of the survey is made; both are
      // popped whatever the setup does.
      device.pushErrorScope("out-of-memory");
      device.pushErrorScope("validation");
      /** @type {GPUError|null} */
      let invalid = null;
      /** @type {GPUError|null} */
      let memory = null;
      let made = false;
      try {
        await replaySetup(resident, built.ops);
        made = true;
      } finally {
        invalid = await device.popErrorScope();
        memory = await device.popErrorScope();
        if (!made) resident.release();
      }
      if (!memory && !invalid) {
        const archive = new Archive(resident, sized, framework.constants);
        // A start tree off the grid is not placed (WgslBackend.seed).
        if (await archive.occupiedSlots() === 0) {
          resident.release();
          throw new Error("no start tree landed on the niche grid of this survey");
        }
        const opened = new Backend(resident, archive, new Walk(resident, archive, sized), framework, sized);
        opened.fit = { ...fit, walkers, capacity: built.capacity, seeds: built.nSeeds };
        opened.identity = { adapter: adapterIdentity(device, adapterInfo), arithmetic: arithmetic.name };
        return opened;
      }
      resident.release();
      // A buffer that could not be made makes every later use of it
      // invalid, so an out-of-memory error comes with validation errors.
      // Either way the pool halves, down to what the seeds need
      // (WgslBackend._allocate); an out-of-memory error of the walkers'
      // buffers, which Python refuses at once, halves the pool too.
      if (memory && built.capacity > built.nSeeds) {
        capacity = Math.max(built.nSeeds, Math.floor(built.capacity / 2));
        continue;
      }
      const reasons = [memory, invalid].filter((e) => e).map((e) => /** @type {GPUError} */ (e).message);
      throw new Error(`the survey's buffers could not be set up on this GPU: ${reasons.join("; ")}`);
    }
  }

  /**
   * A backend opened as open opens it, at the walker count and the pool's
   * capacity of a saved state, with the saved state restored.  Use reopen
   * to continue a saved survey.
   * @param {GPUDevice} device
   * @param {import("./gpu/kernels.js").Kernels} kernels
   * @param {{name: string, needsRuntime: boolean, runtimeGroup: number}} arithmetic
   * @param {any} framework
   * @param {any} exported  a task of framework.json
   * @param {SavedState} saved
   * @param {Parameters<typeof Backend.open>[5]} [options]  the options of open, other than M and capacity
   */
  static async reopen(device, kernels, arithmetic, framework, exported, saved, options = {}) {
    const backend = await Backend.open(device, kernels, arithmetic, framework, exported,
      { ...options, M: saved.header.walkers, capacity: saved.header.capacity });
    try {
      await backend.restore(saved);
    } catch (error) {
      backend.release();
      throw error;
    }
    return backend;
  }

  /**
   * Draw the parents of whole passes, and run the passes, one submission
   * each.  The parents are drawn as niches and turned into pool slots.
   * @param {Int32Array} keys
   * @param {number} nVariations
   * @param {number} loglFloor
   */
  async submitBatch(keys, nVariations, loglFloor) {
    const { M, K } = this.task;
    const passes = Math.max(1, Math.floor(nVariations / (M * K)));
    if (keys.length === 0) return;
    const draws = this.rng.drawMany(keys.length, passes * M);
    const assigns = Int32Array.from(draws, (d) => keys[d]);
    const slots = Int32Array.from(assigns, (n) => this.knownSlot[searchLeft(this.knownNiche, n)]);
    const topBand = Number.isFinite(loglFloor)
      ? this.framework.constants.parent_tier_top * (this.lastBest - loglFloor) : Infinity;
    const claimed = await this.archive.occupiedSlots();
    this.lastSubmitSeconds = 0;
    this.submitted = true;
    for (let p = 0; p < passes; p++) {
      const s = slots.subarray(p * M, (p + 1) * M);
      const bad = s.findIndex((x) => x < 0 || x >= claimed);
      if (bad >= 0) {
        throw new Error(`walker ${bad} names pool slot ${s[bad]}, and the pool has claimed slots 0 to ${claimed - 1}`);
      }
      await this.resident.run(this.walk.passSteps(s, assigns.subarray(p * M, (p + 1) * M),
        loglFloor, this.lastBest, topBand));
      this.lastSubmitSeconds = Math.max(this.lastSubmitSeconds, this.resident.lastSubmitSeconds);
    }
  }

  /** The survey statistics, as read_stats. */
  async readStats() {
    const nKeys = await this.archive.occupiedSlots();
    const { gain, best, moves } = await this.archive.counters();
    if (nKeys === 0) {
      this.lastBest = -Infinity;
      return { nKeys: 0, gain, best: -Infinity, eliteRange: 0, moves };
    }
    this.lastBest = best;
    const eliteRange = best - await this.archive.minOccupiedFitness();
    return { nKeys, gain, best, eliteRange: Math.max(eliteRange, 0), moves };
  }

  /**
   * The niche keys added at or after since, sorted, as read_keys.  The slot
   * of each is kept for submitBatch, and never returned.
   * @param {number} since
   */
  async readKeys(since) {
    const nSlots = await this.archive.occupiedSlots();
    if (nSlots <= since) return new Int32Array(0);
    const niche = /** @type {Int32Array} */ (await this.archive.readPool("niche", since, nSlots));
    const order = stableOrder(niche);
    const freshNiche = Int32Array.from(order, (k) => niche[k]);
    const freshSlot = Int32Array.from(order, (k) => since + k);
    const mergedNiche = Int32Array.from([...this.knownNiche, ...freshNiche]);
    const mergedSlot = Int32Array.from([...this.knownSlot, ...freshSlot]);
    const keep = stableOrder(mergedNiche);
    this.knownNiche = Int32Array.from(keep, (k) => mergedNiche[k]);
    this.knownSlot = Int32Array.from(keep, (k) => mergedSlot[k]);
    return freshNiche;
  }

  /** The occupied slots, their niches and their fitness, as _occupied. */
  async occupied() {
    const nSlots = await this.archive.occupiedSlots();
    const niche = /** @type {Int32Array} */ (await this.archive.readPool("niche", 0, nSlots));
    const fit = /** @type {Float32Array} */ (await this.archive.readPool("fitness", 0, nSlots));
    const live = [];
    for (let k = 0; k < nSlots; k++) if (fit[k] > this.framework.constants.occupied) live.push(k);
    return { nSlots, slots: live, niches: live.map((k) => niche[k]), fits: live.map((k) => fit[k]) };
  }

  /**
   * The chart place of each elite: a map from the key "i,j" of its niche to
   * its (lambda1, lambda2), where placement put it within the niche.
   * @returns {Promise<Map<string, number[]>>}
   */
  async readPlaces() {
    const { n_off: nOff, n_side: nSide } = this.task.grid;
    const { nSlots, slots, niches } = await this.occupied();
    const places = nSlots ? /** @type {Float64Array} */ (await this.archive.readPool("place", 0, nSlots))
      : new Float64Array(0);
    return new Map(slots.map((slot, k) => [
      `${Math.floor(niches[k] / nSide) - nOff},${(niches[k] % nSide) - nOff}`,
      [places[3 * slot + 1], places[3 * slot + 2]]]));
  }

  /**
   * The elite log-likelihoods over the bounding window of the filled
   * niches, row-major, NaN where empty, as read_map.
   */
  async readMap() {
    const nSide = this.task.grid.n_side;
    const { niches, fits } = await this.occupied();
    if (!niches.length) return { r0: 0, c0: 0, rows: 1, cols: 1, values: Float64Array.of(NaN) };
    const rows = niches.map((n) => Math.floor(n / nSide));
    const cols = niches.map((n) => n % nSide);
    const r0 = minOf(rows), c0 = minOf(cols);
    const nRows = maxOf(rows) - r0 + 1, nCols = maxOf(cols) - c0 + 1;
    const values = new Float64Array(nRows * nCols).fill(NaN);
    niches.forEach((_, k) => { values[(rows[k] - r0) * nCols + (cols[k] - c0)] = fits[k]; });
    return { r0, c0, rows: nRows, cols: nCols, values };
  }

  /** The occupied niches (i, j) and their log-likelihoods, sorted by (i, j). */
  async readElites() {
    const { n_off: nOff, n_side: nSide } = this.task.grid;
    const { niches, fits } = await this.occupied();
    const order = niches.map((_, k) => k).sort((a, b) =>
      niches[a] - niches[b]);
    const ij = new Int32Array(2 * order.length);
    const logl = new Float64Array(order.length);
    order.forEach((k, r) => {
      ij[2 * r] = Math.floor(niches[k] / nSide) - nOff;
      ij[2 * r + 1] = (niches[k] % nSide) - nOff;
      logl[r] = fits[k];
    });
    return { ij, logl };
  }

  /**
   * The Newick of the elite in niche (i, j), or null when it is empty.
   * @param {number} i
   * @param {number} j
   */
  async readTree(i, j) {
    const { n_off: nOff, n_side: nSide } = this.task.grid;
    const flat = (i + nOff) * nSide + (j + nOff);
    const { slots, niches } = await this.occupied();
    const k = niches.indexOf(flat);
    if (k < 0) return null;
    const state = await this.archive.readStates(slots[k], slots[k] + 1);
    return stateToNewick(state, this.task.canon, this.task.n_nodes, this.task.n_leaves);
  }

  /**
   * The Newick strings of the elites of some niches, in one read of the
   * states of the slots from the first of them to the last.
   * @param {Iterable<string>} keys  niche keys "i,j"
   * @returns {Promise<Map<string, string>>}  key -> Newick, for each key with an elite
   */
  async readTrees(keys) {
    const { n_off: nOff, n_side: nSide } = this.task.grid;
    const wanted = new Set(keys);
    const out = new Map();
    if (!wanted.size) return out;
    const { slots, niches } = await this.occupied();
    /** @type {[string, number][]} */
    const found = [];
    niches.forEach((flat, k) => {
      const key = `${Math.floor(flat / nSide) - nOff},${(flat % nSide) - nOff}`;
      if (wanted.has(key)) found.push([key, slots[k]]);
    });
    if (!found.length) return out;
    const first = Math.min(...found.map(([, s]) => s)), last = Math.max(...found.map(([, s]) => s));
    const states = await this.archive.readStates(first, last + 1);
    const d = this.task.pool.state_dim;
    for (const [key, slot] of found) {
      const at = (slot - first) * d;
      out.set(key, stateToNewick(states.subarray(at, at + d), this.task.canon, this.task.n_nodes, this.task.n_leaves));
    }
    return out;
  }

  /** Every elite with its niche, log-likelihood, z, chart place and Newick, as finalize. */
  async finalize() {
    const { n_off: nOff, n_side: nSide } = this.task.grid;
    const { nSlots, slots, niches, fits } = await this.occupied();
    const places = nSlots ? /** @type {Float64Array} */ (await this.archive.readPool("place", 0, nSlots))
      : new Float64Array(0);
    const states = nSlots ? await this.archive.readStates(0, nSlots) : new Float32Array(0);
    const d = this.task.pool.state_dim;
    const elites = slots.map((slot, k) => ({
      i: Math.floor(niches[k] / nSide) - nOff,
      j: (niches[k] % nSide) - nOff,
      logl: fits[k],
      z: places[3 * slot],
      lam: [places[3 * slot + 1], places[3 * slot + 2]],
      newick: stateToNewick(states.subarray(slot * d, (slot + 1) * d), this.task.canon,
        this.task.n_nodes, this.task.n_leaves),
    })).sort((a, b) => a.i - b.i || a.j - b.j);
    return { elites, dropped: await this.archive.saturated(), capacity: this.archive.capacity };
  }

  /** The host generator's state. */
  hostRngState() {
    return this.rng.state;
  }

  /** The header of a saved state of this backend. @returns {SavedStateHeader} */
  stateHeader() {
    return { format: SAVED_STATE_FORMAT, version: SAVED_STATE_VERSION,
             adapter: this.identity.adapter, arithmetic: this.identity.arithmetic,
             walkers: this.task.M, capacity: this.archive.capacity,
             taskDigest: this.task.task_digest, frameworkDigest: this.framework.framework_digest };
  }

  // The resident buffers of a survey fall into three classes, by what a
  // pass reads of them:
  //   input: written by the setup and only read by the kernels.  These are
  //     walk_peel_inputs (the gene's packed alignment), walk_place_data and
  //     walk_model.  A backend opened on the same task makes them again.
  //   persistent: read by a pass from what an earlier pass wrote.  These are
  //     pool, pool_state, slot_map, stats and walk_rng.  Of pool and
  //     pool_state, a pass reads only the claimed slots.
  //   scratch: written in each pass before the pass reads them.  These are
  //     cand, cand_state, winners and every walker buffer other than
  //     walk_rng.  The first step of each pass rebuilds every matrix and
  //     peels every node, so walk_prev_lengths, walk_prev_children and
  //     walk_peel_state carry nothing from one pass to the next.
  // The host fields that a resumed run reads are the generator of the
  // parents (rng), the niches and slots of the parents (knownNiche,
  // knownSlot), and the best fitness at the last read of the statistics
  // (lastBest).  A run carried on from a finished survey submits before it
  // reads the statistics, so lastBest sets the parent tier of its first pass.

  /**
   * The persistent buffers and the host fields of this survey, as the
   * device holds them after the last submission.  Of pool and pool_state,
   * only the claimed slots are read: one range for each field of pool, and
   * one range of pool_state.  The setup writes the other slots, and nothing
   * writes them before the pool claims them, so a backend of the same setup
   * holds the same words there.
   * @returns {Promise<SavedState>}
   */
  async saveState() {
    const r = this.resident;
    const claimed = await this.archive.occupiedSlots();
    /** @param {string} name @param {number} lo @param {number} hi */
    const range = async (name, lo, hi) => ({ offset: lo, words: await r.read(name, lo, hi) });
    /** @type {SavedState["buffers"]} */
    const buffers = { pool: [] };
    for (const [field, width] of /** @type {[string, number][]} */ (this.framework.layout.pool_fields)) {
      const at = this.archive.pool[field];
      buffers.pool.push(await range("pool", at, at + width * claimed));
    }
    buffers.pool_state = [await range("pool_state", 0, claimed * this.archive.stateDim)];
    for (const name of ["slot_map", "stats", "walk_rng"]) {
      buffers[name] = [await range(name, 0, r.get(name).words)];
    }
    return {
      header: this.stateHeader(), buffers,
      host: { rng: this.rng.state, knownNiche: Int32Array.from(this.knownNiche),
              knownSlot: Int32Array.from(this.knownSlot), lastBest: this.lastBest },
    };
  }

  /**
   * Write a saved state into this backend's buffers and host fields.  The
   * saved state must have the header of this backend.  If a field of the
   * header differs, restore throws a SavedStateRefused whose reason names
   * the first such field (restoreRefusal).
   * The saved state holds only the claimed slots of the pool.  The other
   * slots must hold what the setup wrote, so restore throws on a backend
   * that has run a pass.  Use reopen to continue a saved survey.  restore
   * also throws for a buffer that saveState does not write.
   * @param {SavedState} saved
   */
  async restore(saved) {
    if (this.submitted) {
      throw new Error("this backend has run a pass, and a saved state can be restored only into a "
        + "backend that has run no pass. Open a new backend with Backend.reopen.");
    }
    for (const name of Object.keys(saved.buffers)) {
      if (!PERSISTENT_BUFFERS.includes(name)) {
        throw new Error(`the saved state holds the buffer ${name}, which a saved state does not hold`);
      }
    }
    const reason = restoreRefusal(saved.header, this.stateHeader());
    if (reason !== null) throw new SavedStateRefused(reason);
    for (const [name, ranges] of Object.entries(saved.buffers)) {
      for (const { offset, words } of ranges) {
        this.resident.write(name, offset, /** @type {Uint32Array<ArrayBuffer>} */ (words));
      }
    }
    this.rng = new Pcg64(saved.host.rng);
    this.knownNiche = Int32Array.from(saved.host.knownNiche);
    this.knownSlot = Int32Array.from(saved.host.knownSlot);
    this.lastBest = saved.host.lastBest;
  }

  /** Destroy the device buffers. */
  release() {
    this.resident.release();
  }
}
