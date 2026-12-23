// One survey pass of the walkers on the device, as a list of dispatches.
// Mirrors hifuku.wgsl.walk.WgslWalk.pass_steps.

import { f32Words, i32Words } from "../numeric.js";
import { parentThreshold, thresholdBits } from "./archive.js";

/** The buffers of each joining kernel, in binding order (walk._KERNELS). */
const GLUE = {
  load_parents: ["slots", "pool", "pool_state", "states", "parent_fit", "params"],
  commit: ["moves_out", "states", "rng", "params"],
  lengths: ["states", "edge_lengths", "params"],
  rebuild_flags: ["edge_lengths", "prev_lengths", "rebuild", "peel_state", "params"],
  dirty: ["orders", "states", "prev_children", "rebuild", "peel_state", "params"],
  canon: ["orders", "canon_of", "params"],
  write_state: ["states", "canon_of", "cand_state", "params"],
  write_scalars: ["place_out", "peel_out", "moves_out", "parent_fit", "cand", "params"],
};
/** The pool's buffers keep their names; the walker's carry the prefix walk_. */
const POOL_BUFFERS = new Set(["pool", "pool_state", "cand", "cand_state"]);

/** @param {string} name */
const residentName = (name) => (POOL_BUFFERS.has(name) ? name : `walk_${name}`);

/**
 * A dispatch of a joining kernel.
 * @param {(groups: number) => number|number[]} grid  workgroups within the limit of a dimension
 * @param {number} workgroup
 * @param {keyof typeof GLUE} name
 * @param {number} invocations
 * @param {number[]} params
 * @param {Int32Array} [host]  the host words of a host binding
 * @returns {import("./resident.js").Step}
 */
function glueStep(grid, workgroup, name, invocations, params, host) {
  const bindings = GLUE[name].map((b) => {
    if (b === "params") return Uint32Array.from(params, (p) => p >>> 0);
    if (b === "slots") {
      const h = /** @type {Int32Array} */ (host);
      return new Uint32Array(h.buffer, h.byteOffset, h.length);
    }
    return residentName(b);
  });
  return { role: `walk.${name}`, bindings, arithmetic: false,
           workgroups: grid(Math.max(1, Math.ceil(invocations / workgroup))) };
}

/**
 * The dispatches from the walkers' states to candidates, as
 * WgslWalk._score_steps.  The stages score and place every walker.  Walker m
 * below count then writes its candidate to row m * stride + row.  first is
 * true for the first step after the states changed other than by a move, and
 * then every matrix is rebuilt and every node peeled.  On a quartet chart
 * (columnGroups above zero), a column dispatch of columnGroups workgroups a
 * walker reads the quartet columns of the whole sample from the post-order
 * of the tree after the move, and the quartet placement places each walker
 * from its columns.
 * @param {{M: number, N: number, L: number, peelBlocks: number, workgroup: number,
 *          grid: (groups: number) => number|number[], columnGroups?: number}} walk
 * @param {boolean} first
 * @param {number} count
 * @param {number} stride
 * @param {number} row
 * @param {number} floorOn
 * @param {number} floorBits
 * @returns {import("./resident.js").Step[]}
 */
export function scoreSteps(walk, first, count, stride, row, floorOn, floorBits) {
  const { M, N, L, grid, workgroup } = walk;
  const glue = glueStep.bind(null, grid, workgroup);
  const perWalker = Math.ceil(M / workgroup);
  const flag = first ? 1 : 0;
  const placement = walk.columnGroups
    ? [{ role: "stage.columns", workgroups: grid(M * walk.columnGroups), arithmetic: false,
         bindings: ["walk_place_data", "walk_states", "walk_orders", "walk_quartet_cols"] },
       { role: "stage.quartet_placement", workgroups: M, arithmetic: true,
         bindings: ["walk_place_data", "walk_quartet_cols", "walk_place_out"] }]
    : [{ role: "stage.placement", workgroups: M, arithmetic: true,
         bindings: ["walk_place_data", "walk_states", "walk_orders", "walk_place_out",
                    "walk_place_scratch"] }];
  return [
    { role: "stage.orders", workgroups: perWalker, arithmetic: false,
      bindings: ["walk_states", "walk_orders", "walk_stacks"] },
    glue("lengths", M * N, [M]),
    glue("rebuild_flags", M * N, [M, flag]),
    glue("dirty", M * (L - 1), [M, flag]),
    { role: "stage.matrices", workgroups: grid(M * N), arithmetic: true,
      bindings: ["walk_model", "walk_edge_lengths", "walk_pmat", "walk_rebuild"] },
    { role: "stage.peel", workgroups: grid(M * walk.peelBlocks), arithmetic: false,
      bindings: ["walk_peel_inputs", "walk_orders", "walk_pmat", "walk_sites",
                 "walk_partials", "walk_peel_state"] },
    { role: "stage.product", workgroups: M, arithmetic: true,
      bindings: ["walk_peel_inputs", "walk_sites", "walk_peel_out"] },
    ...placement,
    glue("canon", M * N, [count]),
    glue("write_state", M * N, [count, stride, row]),
    glue("write_scalars", M, [count, stride, row, floorOn, floorBits]),
  ];
}

export class Walk {
  /**
   * @param {import("./resident.js").Resident} resident
   * @param {import("./archive.js").Archive} archive
   * @param {any} task  a task of framework.json
   */
  constructor(resident, archive, task) {
    this.resident = resident;
    this.archive = archive;
    this.M = task.M;
    this.K = task.K;
    this.N = task.n_nodes;
    this.L = task.n_leaves;
    this.sink = task.walk.sink;
    this.nSide = task.walk.n_side;
    /** Peel workgroups per walker: one per block of patterns. */
    this.peelBlocks = task.walk.peel_blocks;
    /** Workgroups of one walker's column dispatch; zero off a quartet chart. */
    this.columnGroups = task.walk.column_groups ?? 0;
    this.workgroup = archive.workgroup;
  }

  /**
   * A dispatch of a joining kernel.
   * @param {keyof typeof GLUE} name
   * @param {number} invocations
   * @param {number[]} params
   * @param {Int32Array} [host]  the host words of a host binding
   * @returns {import("./resident.js").Step}
   */
  glue(name, invocations, params, host) {
    return glueStep((g) => this.resident.grid(g), this.workgroup, name, invocations, params,
                    host);
  }

  /**
   * The thirteen dispatches of step k of every walker.  The rebuild_flags and
   * dirty kernels find the matrices to rebuild and the nodes to peel by
   * comparison with the step before; the first step of a pass rebuilds and
   * peels everything.
   * @param {number} k
   * @param {number} floorOn
   * @param {number} floorBits
   * @returns {import("./resident.js").Step[]}
   */
  walkSteps(k, floorOn, floorBits) {
    const { M, N } = this;
    const walk = { M, N, L: this.L, peelBlocks: this.peelBlocks, workgroup: this.workgroup,
                   grid: (/** @type {number} */ g) => this.resident.grid(g),
                   columnGroups: this.columnGroups };
    return [
      { role: "stage.moves", workgroups: Math.ceil(M / this.workgroup), arithmetic: true,
        bindings: ["walk_states", "walk_rng", "walk_moves_out", "walk_moves_scratch"] },
      this.glue("commit", M * 4 * N, [M]),
      ...scoreSteps(walk, k === 0, M, this.K, k, floorOn, floorBits),
    ];
  }

  /**
   * The dispatches of one pass, for one submission.  Walker m starts from
   * pool slot slots[m], whose niche is parentNiches[m].  A candidate below
   * loglFloor is flagged; -Infinity applies no floor.
   * @param {Int32Array} slots
   * @param {Int32Array} parentNiches
   * @param {number} loglFloor
   * @param {number} best
   * @param {number} topBand
   */
  passSteps(slots, parentNiches, loglFloor, best, topBand) {
    if (slots.length !== this.M || parentNiches.length !== this.M) {
      throw new Error(`a pass of ${this.M} walkers needs ${this.M} slots and parent niches`);
    }
    const floorOn = loglFloor === -Infinity ? 0 : 1;
    const floorBits = floorOn ? thresholdBits(parentThreshold(loglFloor, 0)) : 0;
    const steps = [this.glue("load_parents", this.M * 4 * this.N, [this.M], slots)];
    for (let k = 0; k < this.K; k++) steps.push(...this.walkSteps(k, floorOn, floorBits));
    steps.push(...this.archive.placementSteps(this.sink, this.M * this.K));
    steps.push(this.archive.tallyStep(parentNiches, this.K, this.nSide, best, topBand));
    return steps;
  }

  /**
   * The last pass's candidates: niche, fitness, flag and place of each.  The
   * place is (lambda1, lambda2) for each candidate, each the sum of the
   * float-float pair that the device stores (WgslWalk.candidates).
   */
  async candidates() {
    const c = this.archive.cand;
    const n = this.M * this.K;
    const r = this.resident;
    const words = f32Words(await r.read("cand", c.C_PLACE, c.C_PLACE + 6 * n));
    const lam = new Float64Array(2 * n);
    for (let k = 0; k < n; k++) {
      lam[2 * k] = words[6 * k] + words[6 * k + 1];
      lam[2 * k + 1] = words[6 * k + 2] + words[6 * k + 3];
    }
    return {
      niche: i32Words(await r.read("cand", c.C_NICHE, c.C_NICHE + n)),
      fitness: f32Words(await r.read("cand", c.C_FIT, c.C_FIT + n)),
      flag: i32Words(await r.read("cand", c.C_FLAG, c.C_FLAG + n)),
      lam,
    };
  }
}
