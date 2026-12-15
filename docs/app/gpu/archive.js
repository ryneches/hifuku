// The elite pool on the device: its dispatches and its reads.
// Mirrors hifuku.wgsl.archive.WgslArchive.

import { f32Words, i32Words, orderedToFloat } from "../numeric.js";

/** The buffers of each pool kernel, in binding order (archive._KERNELS). */
const KERNELS = {
  claim: ["cand", "slot_map", "pool", "stats", "params"],
  resolve: ["cand", "slot_map", "params"],
  seed_winners: ["cand", "pool", "winners", "params"],
  best_fitness: ["cand", "winners", "params"],
  best_index: ["cand", "pool", "winners", "params"],
  write_winners: ["cand", "pool", "winners", "stats", "params"],
  copy_states: ["cand", "cand_state", "pool_state", "winners", "params"],
  tally_moves: ["cand", "stats", "parent_niche", "params"],
  smallest_elite: ["pool", "stats", "params"],
};
const PLACEMENT = ["claim", "resolve", "seed_winners", "best_fitness", "best_index",
                   "write_winners", "copy_states"];

/** @param {number} x */
function f32Bits(x) {
  return new Uint32Array(new Float32Array([x]).buffer)[0];
}

/** @param {number} bits */
function bitsF32(bits) {
  return new Float32Array(new Uint32Array([bits]).buffer)[0];
}

/**
 * The smallest float32 above the float32 t.
 * @param {number} t
 */
function nextUp32(t) {
  if (Number.isNaN(t) || t === Infinity) return t;
  if (t === 0) return bitsF32(1);
  const bits = f32Bits(t);
  return bitsF32(t > 0 ? bits + 1 : bits - 1);
}

/**
 * The float32 form of the test parent >= best - topBand, as
 * archive.parent_threshold: the smallest float32 at or above the exact
 * difference, -Infinity without a finite band, and -0 for a zero.
 * @param {number} best
 * @param {number} topBand
 */
export function parentThreshold(best, topBand) {
  if (!Number.isFinite(topBand)) return -Infinity;
  const exact = best - topBand;
  let t = Math.fround(exact);
  if (t < exact) t = nextUp32(t);
  if (t === 0) t = -0;
  return t;
}

/** The float32 bits of a threshold. @param {number} t */
export const thresholdBits = (t) => f32Bits(t);

/**
 * An int64 from its two words, low word first.
 * @param {Uint32Array} words
 * @param {number} at
 */
function int64(words, at) {
  return BigInt.asIntN(64, (BigInt(words[at + 1]) << 32n) | BigInt(words[at]));
}

export class Archive {
  /**
   * @param {import("./resident.js").Resident} resident
   * @param {any} task  a task of framework.json
   * @param {any} constants  the constants of framework.json
   */
  constructor(resident, task, constants) {
    this.resident = resident;
    this.cand = task.pool.cand;
    this.pool = task.pool.pool;
    this.stats = task.pool.stats;
    this.capacity = task.pool.capacity;
    this.stateDim = task.pool.state_dim;
    this.nCand = task.pool.n_cand;
    this.constants = constants;
    /** The workgroup size of every exported kernel. */
    this.workgroup = constants.workgroup_size;
    this.count = 0;
  }

  /**
   * One dispatch of a pool kernel.
   * @param {keyof typeof KERNELS} name
   * @param {number} invocations
   * @param {number[]} params
   * @param {Int32Array} [extra]  the parent niches of tally_moves
   * @returns {import("./resident.js").Step}
   */
  step(name, invocations, params, extra) {
    const bindings = KERNELS[name].map((b) => {
      if (b === "params") return Uint32Array.from(params, (p) => p >>> 0);
      if (b === "parent_niche") {
        const niches = /** @type {Int32Array} */ (extra);
        return new Uint32Array(niches.buffer, niches.byteOffset, niches.length);
      }
      return b;
    });
    return { role: `archive.${name}`, bindings, arithmetic: name === "write_winners",
             workgroups: this.resident.grid(Math.max(1, Math.ceil(invocations / this.workgroup))) };
  }

  /**
   * The dispatches that merge count candidates in the buffers into the pool.
   * @param {number} sink
   * @param {number} count
   */
  placementSteps(sink, count) {
    if (count > this.nCand) {
      throw new Error(`a batch of ${count} candidates exceeds the buffer of ${this.nCand}`);
    }
    this.count = count;
    const params = [count, sink];
    return PLACEMENT.map((name) => this.step(/** @type {keyof typeof KERNELS} */ (name),
      count * (name === "copy_states" ? this.workgroup : 1), params));
  }

  /**
   * The dispatch that adds the last batch's outcomes to the move tally.
   * @param {Int32Array} parentNiche
   * @param {number} walkSteps
   * @param {number} nSide
   * @param {number} best
   * @param {number} topBand
   */
  tallyStep(parentNiche, walkSteps, nSide, best, topBand) {
    const n = this.count;
    if (Math.ceil(n / walkSteps) > parentNiche.length) {
      throw new Error(`${n} candidates of ${walkSteps} steps need ${Math.ceil(n / walkSteps)} parent niches`);
    }
    const t = parentThreshold(best, topBand);
    const every = t === -Infinity ? 1 : 0;
    const bits = every ? 0 : f32Bits(t);
    return this.step("tally_moves", n, [n, walkSteps, nSide, every, bits], parentNiche);
  }

  /** How many slots hold a claimed cell, at most the capacity. */
  async occupiedSlots() {
    const s = this.stats.S_SLOTS;
    return Math.min((await this.resident.read("stats", s, s + 1))[0], this.capacity);
  }

  /** Cells the pool had no room for. */
  async saturated() {
    const s = this.stats.S_DROPPED;
    return (await this.resident.read("stats", s, s + 1))[0];
  }

  /**
   * Slots [lo, hi) of a pool field: niche, fitness, or place.  A place is
   * three values for each slot, (z, lambda1, lambda2), from the float-float
   * pairs the device stores in the order lambda1, lambda2, z, as
   * hifuku.wgsl.archive._places_of.
   * @param {"niche"|"fitness"|"place"} field
   * @param {number} lo
   * @param {number} hi
   */
  async readPool(field, lo, hi) {
    const p = this.pool;
    if (field === "niche") return i32Words(await this.resident.read("pool", p.P_NICHE + lo, p.P_NICHE + hi));
    if (field === "fitness") return f32Words(await this.resident.read("pool", p.P_FIT + lo, p.P_FIT + hi));
    const words = f32Words(await this.resident.read("pool", p.P_PLACE + 6 * lo, p.P_PLACE + 6 * hi));
    const out = new Float64Array(3 * (hi - lo));
    for (let k = 0; k < hi - lo; k++) {
      /** @param {number} q  the pair: 0 lambda1, 1 lambda2, 2 z */
      const pair = (q) => words[6 * k + 2 * q] + words[6 * k + 2 * q + 1];
      out[3 * k] = pair(2);
      out[3 * k + 1] = pair(0);
      out[3 * k + 2] = pair(1);
    }
    return out;
  }

  /**
   * The packed tree states of slots [lo, hi), flat.
   * @param {number} lo
   * @param {number} hi
   */
  async readStates(lo, hi) {
    const d = this.stateDim;
    return f32Words(await this.resident.read("pool_state", lo * d, hi * d));
  }

  /** The smallest elite fitness, or 1e30 when no slot holds one. */
  async minOccupiedFitness() {
    const n = await this.occupiedSlots();
    const s = this.stats.S_MIN;
    this.resident.write("stats", s, Uint32Array.of(0xffffffff));
    if (n) await this.resident.run([this.step("smallest_elite", n, [n])]);
    const word = (await this.resident.read("stats", s, s + 1))[0];
    return word === 0xffffffff ? 1.0e30 : orderedToFloat(word);
  }

  /**
   * The gain counter in log-likelihood, the best fitness placed (-1e30
   * before any), and the int64 move tally.
   */
  async counters() {
    const words = await this.resident.read("stats", 0, this.stats.words);
    const gain = Number(int64(words, 2 * this.stats.GAIN_PAIR)) * 2 ** -this.constants.gain_fixed_bits;
    const bestWord = words[this.stats.S_BEST];
    const best = bestWord === 0 ? -1.0e30 : orderedToFloat(bestWord);
    const first = 2 * this.stats.MOVES_PAIR;
    const moves = new BigInt64Array((words.length - first) / 2);
    for (let k = 0; k < moves.length; k++) moves[k] = int64(words, first + 2 * k);
    return { gain, best, moves };
  }

  /** The outcome codes and the int64 gains of the last batch. */
  async outcomes() {
    const c = this.cand;
    const n = this.count;
    const outcome = i32Words(await this.resident.read("cand", c.C_OUTCOME, c.C_OUTCOME + n));
    const words = await this.resident.read("cand", c.C_GAIN, c.C_GAIN + 2 * n);
    const gain = new BigInt64Array(n);
    for (let k = 0; k < n; k++) gain[k] = int64(words, 2 * k);
    return { outcome, gain };
  }
}
