// The setup of a survey on the device, built from the task's device inputs
// for a walker count the page chooses: the run parameters fitted to it, the
// buffers of the pool and the walkers with their first contents, the seed
// placed in the pool, and the layout from which the kernels are made.
// Mirrors hifuku.wgsl.backend.WgslBackend.prepare and seed, through
// WgslArchive and WgslWalk; the op stream has the form of the setup that
// scripts/web_export.py records, so that the two compare operation for
// operation.

import { completeTask } from "../inputs.js";
import { scoreSteps } from "./walk.js";

/**
 * The buffers of the pool kernels that seed the pool, in binding order (archive._KERNELS).
 * @type {[string, string[]][]}
 */
const PLACEMENT = [
  ["claim", ["cand", "slot_map", "pool", "stats", "params"]],
  ["resolve", ["cand", "slot_map", "params"]],
  ["seed_winners", ["cand", "pool", "winners", "params"]],
  ["best_fitness", ["cand", "winners", "params"]],
  ["best_index", ["cand", "pool", "winners", "params"]],
  ["write_winners", ["cand", "pool", "winners", "stats", "params"]],
  ["copy_states", ["cand", "cand_state", "pool_state", "winners", "params"]],
];
/** The roles whose kernels use the float-float arithmetic (web_export.ARITHMETIC_ROLES). */
const ARITHMETIC_ROLES = new Set(["stage.moves", "stage.matrices", "stage.product",
                                  "stage.placement", "archive.write_winners"]);
/** The empty slot of the niche map (archive._EMPTY_CELL). */
const EMPTY_CELL = -1;
const AUTO = "auto";

/**
 * The run parameters with the walker count and the checkpoint cadence
 * settled on n walkers, as ArchiveParams.fitted: a fixed number of passes
 * per checkpoint, and, when a halt is asked for, a cadence capped so that
 * the budget holds the checkpoints the halt rule needs, never below one pass.
 * @param {Record<string, any>} requested  the parameters before fitting
 * @param {number} n  the walker count
 * @param {Record<string, any>} constants  the constants of framework.json
 * @returns {Record<string, any>}
 */
export function fittedParams(requested, n, constants) {
  const fitting = requested.n_walkers === AUTO || requested.checkpoint_every === AUTO;
  if (!fitting) return { ...requested };
  const walkers = requested.n_walkers === AUTO ? n : requested.n_walkers;
  let cadence = requested.checkpoint_every;
  if (cadence === AUTO) {
    const passSize = walkers * requested.walk_steps;
    cadence = constants.device_passes_per_checkpoint * passSize;
    if (requested.halt && !requested.force_full_run) {
      const checkpoints = requested.halt_rule === "rate" ? Math.max(1, requested.rate_window)
                                                          : constants.halt_qd_min_checkpoints;
      const forTheRule = Math.floor(requested.n_iters / checkpoints);
      cadence = Math.max(passSize, Math.min(cadence, forTheRule));
    }
  }
  return { ...requested, n_walkers: walkers, checkpoint_every: cadence };
}

/**
 * The walker count a device holds, as WgslBackend.fit sizes it: the largest
 * at most the walker cap whose largest per-walker buffer fits one storage
 * binding and whose walkers fit one dispatch dimension.  A count that the
 * requested parameters state is kept.
 * @param {any} framework
 * @param {any} task
 * @param {{storage: number, workgroups: number}} limits
 */
export function chooseWalkers(framework, task, limits) {
  const stated = task.inputs.requested.n_walkers;
  if (stated !== AUTO) return stated;
  const perWalker = Math.max(...task.inputs.walker_bytes);
  const walkers = Math.min(framework.constants.archive_walk_m, limits.workgroups,
                           Math.floor(limits.storage / perWalker));
  if (walkers < 1) {
    throw new Error(`one walker needs ${perWalker} bytes in one binding, and this device's ` +
                    `bindings hold ${limits.storage}`);
  }
  return walkers;
}

/**
 * The variations the full budget makes, as ArchiveParams.variation_budget:
 * a whole number of checkpoints of whole passes, at least one checkpoint.
 * @param {Record<string, any>} params  fitted parameters
 */
export function variationBudget(params) {
  const perPass = params.n_walkers * params.walk_steps;
  const passes = Math.max(1, Math.floor(params.checkpoint_every / perPass));
  const perCheckpoint = passes * perPass;
  return Math.max(1, Math.floor(params.n_iters / perCheckpoint)) * perCheckpoint;
}

/**
 * The offsets of a buffer's fields, each with its words per slot, for count
 * slots, as archive._layout.
 * @param {[string, number][]} fields
 * @param {number} count
 * @returns {{offsets: Record<string, number>, words: number}}
 */
function layout(fields, count) {
  /** @type {Record<string, number>} */
  const offsets = {};
  let at = 0;
  for (const [name, words] of fields) {
    offsets[name] = at;
    at += words * count;
  }
  return { offsets, words: at };
}

/**
 * A workgroup count as (x, y) within the per-dimension limit, as Resident.grid.
 * @param {number} groups
 * @param {number} limit
 */
function grid(groups, limit) {
  return groups <= limit ? groups : [limit, Math.ceil(groups / limit)];
}

const M64 = (1n << 64n) - 1n;
const JUMP = [0xbeac0467eba5facbn, 0xd86b048b86aa9922n];

/** @param {bigint} x @param {bigint} k */
const rotl = (x, k) => ((x << k) | (x >> (64n - k))) & M64;

/** One step of xoroshiro128+, as xoroshiro.next_word. @param {bigint[]} s */
function step(s) {
  const s0 = s[0];
  const s1 = s[1] ^ s0;
  s[0] = rotl(s0, 55n) ^ s1 ^ ((s1 << 14n) & M64);
  s[1] = rotl(s1, 36n);
}

/** Advance a state by 2^64 steps, as xoroshiro.jump. @param {bigint[]} s */
function jump(s) {
  let a = 0n;
  let b = 0n;
  for (const word of JUMP) {
    for (let bit = 0n; bit < 64n; bit++) {
      if (word & (1n << bit)) {
        a ^= s[0];
        b ^= s[1];
      }
      step(s);
    }
  }
  s[0] = a;
  s[1] = b;
}

/** @param {bigint} seed */
function splitmix64(seed) {
  let z = (seed + 0x9e3779b97f4a7c15n) & M64;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & M64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & M64;
  return z ^ (z >> 31n);
}

/**
 * The generator states of n walkers, as xoroshiro.initial_states: SplitMix64
 * of the seed gives both words of walker 0, and each later walker is the one
 * before it jumped 2^64 steps.  Four 32-bit words per walker, low word first.
 * @param {number} n
 * @param {number} seed
 */
export function initialStates(n, seed) {
  const z = splitmix64(BigInt.asUintN(64, BigInt(seed)));
  const s = [z, z];
  const out = new Uint32Array(4 * n);
  for (let m = 0; m < n; m++) {
    if (m) jump(s);
    for (let k = 0; k < 2; k++) {
      out[4 * m + 2 * k] = Number(s[k] & 0xffffffffn);
      out[4 * m + 2 * k + 1] = Number(s[k] >> 32n);
    }
  }
  return out;
}

/** @param {number} x */
const f32Bits = (x) => new Uint32Array(new Float32Array([x]).buffer)[0];

/**
 * The op stream of a setup, in the order and with the ops web_export._ops
 * records: a write of more than one word that holds one value throughout is
 * a fill.  Data is held as words, which replaySetup writes as they are.
 */
class Ops {
  constructor() {
    /** @type {any[]} */
    this.ops = [];
  }

  /** @param {string} name @param {number} words */
  alloc(name, words) {
    this.ops.push({ op: "alloc", name, words });
  }

  /** @param {string} name @param {Uint32Array} words @param {number} [offset] */
  write(name, words, offset = 0) {
    if (words.length > 1 && words.every((w) => w === words[0])) {
      this.ops.push({ op: "fill", name, offset, count: words.length, word: words[0] });
    } else {
      this.ops.push({ op: "write", name, offset, data: words });
    }
  }

  /** @param {any[]} steps */
  run(steps) {
    this.ops.push({ op: "run", steps });
  }
}

/**
 * One step of a run, with its data bindings as words.
 * @param {string} role
 * @param {number|number[]} workgroups
 * @param {(string|Uint32Array)[]} bindings
 */
function stepOf(role, workgroups, bindings) {
  return { role, workgroups,
           bindings: bindings.map((b) => (typeof b === "string" ? b : { data: b })),
           arithmetic: ARITHMETIC_ROLES.has(role) };
}

/**
 * The setup of a task for M walkers.
 * @param {any} framework  framework.json
 * @param {any} rawTask  a task of framework.json, with its parsed data, or
 *   the same task completed by completeTask
 * @param {{M: number, limits: {storage: number, workgroups: number}, capacity?: number}} options
 *   capacity, when given, bounds the pool's capacity further, as
 *   WgslBackend._allocate halves it on an out-of-memory error.
 * @returns {{ops: any[], params: Record<string, any>, M: number, layout: Record<string, number>,
 *            cand: Record<string, number>, pool: Record<string, number>,
 *            capacity: number, nCand: number, nSeeds: number, task: any}}
 *   task is the completed task, with its device inputs and grid.
 */
export function buildSetup(framework, rawTask, options) {
  const { M, limits } = options;
  const constants = framework.constants;
  // The device inputs, computed from the task's parsed data.
  const task = completeTask(framework, rawTask);
  const inputs = task.inputs;
  const stated = inputs.requested.n_walkers;
  if (stated !== AUTO && stated !== M) {
    throw new Error(`the parameters state ${stated} walkers, and the setup was asked for ${M}`);
  }
  if (!Number.isSafeInteger(inputs.rng_seed)) {
    throw new Error(`the generator seed ${inputs.rng_seed} is not an integer that this page ` +
                    "holds exactly");
  }
  const params = fittedParams(inputs.requested, M, constants);
  const K = params.walk_steps;
  const workgroup = constants.workgroup_size;
  const nNodes = inputs.sizes.n_nodes;
  const stateDim = 4 * nNodes;
  /** @type {Uint32Array} */
  const start = inputs.start_state;
  const nSeeds = start.length / stateDim;
  if (!Number.isInteger(nSeeds) || nSeeds < 1) {
    throw new Error(`the task's start states hold ${start.length} words, which is not a ` +
                    `whole number of states of ${stateDim} words`);
  }
  const { n_side: nSide, sink } = task.grid;
  const nNiche = nSide * nSide + 1;

  // The pool holds what the run can reach, each seed and one niche per
  // variation, within one storage binding (WgslBackend._allocate).
  const reachable = variationBudget(params) + nSeeds;
  const capacity = Math.min(reachable, Math.floor(limits.storage / (4 * stateDim)),
                            options.capacity ?? Infinity);
  if (capacity < nSeeds) {
    throw new Error(`the pool would hold ${capacity} trees, fewer than the ${nSeeds} seeds`);
  }
  const nCand = Math.max(M * K, nSeeds);
  const cand = layout(framework.layout.cand_fields, nCand);
  const pool = layout(framework.layout.pool_fields, capacity);
  const stats = task.pool.stats;
  const nStats = 2 * (stats.MOVES_PAIR + constants.n_move_types * constants.move_counters.length);
  const ops = new Ops();

  // The pool (WgslArchive.__init__).
  ops.alloc("cand", cand.words);
  ops.alloc("cand_state", nCand * stateDim);
  ops.alloc("pool", pool.words);
  ops.write("pool", new Uint32Array(capacity).fill(f32Bits(constants.empty_fitness)),
            pool.offsets.P_FIT);
  ops.write("pool", new Uint32Array(capacity).fill(EMPTY_CELL >>> 0), pool.offsets.P_NICHE);
  ops.alloc("pool_state", capacity * stateDim);
  ops.alloc("slot_map", nNiche);
  ops.run([stepOf("resident.fill", grid(Math.ceil(nNiche / workgroup), limits.workgroups),
                  ["slot_map", Uint32Array.of(EMPTY_CELL >>> 0)])]);
  ops.alloc("winners", 2 * capacity);
  ops.alloc("stats", nStats);

  // The walkers (WgslWalk.__init__), their data, and their generators.
  for (const [name, perWalker] of inputs.walk_buffers) ops.alloc(name, M * perWalker);
  for (const [name, key] of [["walk_peel_inputs", "peel_inputs"],
                             ["walk_place_data", "place_data"], ["walk_model", "model"]]) {
    /** @type {Uint32Array} */
    const words = inputs[key];
    ops.alloc(name, words.length);
    ops.write(name, words);
  }
  ops.write("walk_rng", initialStates(M, inputs.rng_seed));

  // The start trees, scored by the walk's stages with no move and placed in
  // the pool (WgslBackend.seed, WgslWalk.place_trees).  The trees go through
  // the walkers in groups of at most M, each walker holding one tree of its
  // group in turn, and tree i becomes candidate i.
  const walk = { M, N: nNodes, L: inputs.sizes.n_leaves, peelBlocks: task.walk.peel_blocks,
                 workgroup, grid: (/** @type {number} */ g) => grid(g, limits.workgroups) };
  for (let lo = 0; lo < nSeeds; lo += M) {
    const count = Math.min(M, nSeeds - lo);
    const states = new Uint32Array(M * stateDim);
    for (let m = 0; m < M; m++) {
      const tree = lo + (m % count);
      states.set(start.subarray(tree * stateDim, (tree + 1) * stateDim), m * stateDim);
    }
    ops.write("walk_states", states);
    ops.run(scoreSteps(walk, true, count, 1, lo, 0, 0)
      .map((s) => stepOf(s.role, s.workgroups, s.bindings)));
  }
  const n = nSeeds;
  ops.run(PLACEMENT.map(([name, buffers]) => {
    const invocations = n * (name === "copy_states" ? workgroup : 1);
    return stepOf(`archive.${name}`,
                  grid(Math.max(1, Math.ceil(invocations / workgroup)), limits.workgroups),
                  buffers.map((b) => (b === "params" ? Uint32Array.of(n, sink >>> 0) : b)));
  }));

  return { ops: ops.ops, params, M, capacity, nCand, nSeeds, cand: cand.offsets,
           pool: pool.offsets, task,
           layout: { ...cand.offsets, ...pool.offsets, CAP: capacity, W_INDEX: capacity } };
}

/**
 * The task of a setup of buildSetup, with its device inputs and grid, and
 * with the fields that depend on the walker count: the walker count, the
 * fitted parameters, the cadence and the pool's layout.
 * @param {ReturnType<typeof buildSetup>} built
 */
export function sizedTask(built) {
  const { params, M, task } = built;
  const perPass = M * params.walk_steps;
  const perCheckpoint = Math.max(1, Math.floor(params.checkpoint_every / perPass)) * perPass;
  return { ...task, M, params, per_checkpoint: perCheckpoint,
           n_checkpoints: Math.max(1, Math.floor(params.n_iters / perCheckpoint)),
           pool: { ...task.pool, capacity: built.capacity, n_cand: built.nCand,
                   cand: built.cand, pool: built.pool } };
}

/**
 * A kernel's source from its template: each placeholder {NAME} replaced by
 * the literal of that constant (gpu/constants.js kernelConstants).
 * @param {string} template
 * @param {Record<string, string>} values  literals, such as "128u" or "vec2<f32>(...)"
 */
export function kernelSource(template, values) {
  return template.replace(/\{([A-Z0-9_]+)\}/g, (_, name) => {
    if (!(name in values)) throw new Error(`a kernel template names ${name}, which has no value`);
    return values[name];
  });
}
