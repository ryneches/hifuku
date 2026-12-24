// The constants in the headers of a task's kernels that the task or the run
// sets: the sizes, the strides, the offsets of the packed buffers, the move
// mix, and the chart's placement constants.  Each kernel is exported once, as
// a template with a placeholder for each of these constants
// (scripts/web_export.py), and the page fills it with the values here,
// written as Python's kernel generators write them, so that the page's
// kernel is Python's, character for character.  The generators mirrored:
// wgsl.walker._peel_header and product_source, wgsl.moves.moves_source and
// draws_source, wgsl.walker.traversal_source, wgsl.pmat.kernel_source,
// wgsl.placement.placement_source and _chart_constants, wgsl.walk.WgslWalk's
// glue header, and wgsl.archive.WgslArchive._source.

import { fsum } from "@hifuku/exact/sum.js";
import { floatHex } from "@hifuku/exact/format.js";
import { trilaterationArrays } from "../chart.js";
import { prepareFramework } from "../inputs.js";

/** A u32 literal. @param {number} n */
const u32 = (n) => {
  if (!Number.isInteger(n) || n < 0 || n > 0xffffffff) throw new Error(`${n} is not a u32 value`);
  return `${n}u`;
};
/** An i32 literal. @param {number} n */
const i32 = (n) => {
  if (!Number.isInteger(n) || n < -0x80000000 || n > 0x7fffffff) throw new Error(`${n} is not an i32 value`);
  return `${n}i`;
};
/**
 * An f32 literal of a value rounded to float32, as wgsl.moves._f32 and
 * library.wgsl_f32 write it.
 * @param {number} x
 */
const f32 = (x) => `${floatHex(Math.fround(x))}f`;
/**
 * A float-float literal, as library.wgsl_ff: the value rounded to float32,
 * and the remainder rounded to float32.  Math.fround rounds to nearest with
 * ties to even, as numpy's float32 conversion does.
 * @param {number} x
 */
const ff = (x) => {
  const hi = Math.fround(x);
  return `vec2<f32>(${floatHex(hi)}f, ${floatHex(Math.fround(x - hi))}f)`;
};

/**
 * The smallest J >= 0 with 2^J >= w, by exact doubling, as
 * precision.scale_squarings defines it.
 * @param {number} w
 */
export function scaleSquarings(w) {
  if (!(w >= 0)) throw new Error(`the scale width ${w} is negative`);
  let j = 0;
  while (2 ** j < w) j += 1;
  return j;
}

/**
 * The barycentric coordinates of the chart's three vertices, the places of
 * the three anchors (walk_state.VERTICES).
 */
const VERTICES = [[1, 0], [0, 1], [0, 0]];

/**
 * The flat device niche of each vertex of the chart, or the sink, as
 * walk_state.vertex_niches: floor((lambda - origin) / cell) by float64
 * division, shifted by n_off.
 * @param {number} cell @param {number} origin @param {number} nOff @param {number} nSide @param {number} sink
 */
export function vertexNiches(cell, origin, nOff, nSide, sink) {
  return VERTICES.map(([lam1, lam2]) => {
    const i = Math.floor((lam1 - origin) / cell) + nOff;
    const j = Math.floor((lam2 - origin) / cell) + nOff;
    return i >= 0 && i < nSide && j >= 0 && j < nSide ? i * nSide + j : sink;
  });
}

/**
 * The offsets of a packed buffer as constants named PREFIX_NAME, as
 * packing.wgsl_offsets writes them.
 * @param {Record<string, {offset: number}>} layout @param {string} prefix
 */
function offsets(layout, prefix) {
  return Object.fromEntries(Object.entries(layout).map(([name, slot]) =>
    [`${prefix}_${name.toUpperCase()}`, u32(slot.offset)]));
}

/**
 * The anchor's sum of squared split lengths, C of metric.splits.SplitRef:
 * the correctly rounded sum of the exact squares, as build_split_ref computes
 * it.  The square of a float32 value is exact in float64, and a correctly
 * rounded sum does not depend on its order, so any correct implementation
 * gives Python's bits.
 * Ref: shewchuk1997adaptive (Theorems 7 and 10).
 * @param {Float32Array} lengths
 */
export function squaredLengthSum(lengths) {
  return fsum(Array.from(lengths, (x) => x * x));
}

/**
 * The constants of the quartet pair kernel, as hifuku.wgsl.pairs.pairs_source
 * writes them: the sample size, and the scale constant k rounded to float32.
 * @param {number} nQuartets
 * @param {number} k
 * @returns {Record<string, string>}
 */
export function pairConstants(nQuartets, k) {
  return { N_QUARTETS: u32(nQuartets), K_SCALE: f32(k) };
}

/**
 * The constants of each kernel of a built setup, by role, as literals.  A
 * role of the archive or of the walk's glue takes the values of its group.
 * @param {any} framework  framework.json
 * @param {{task: any, params: Record<string, any>, layout: Record<string, number>}} built
 *   a setup of buildSetup: its completed task, its fitted parameters and its
 *   walker-count layout
 * @returns {(role: string) => Record<string, string>}
 */
export function kernelConstants(framework, built) {
  const { task, params } = built;
  const inputs = task.inputs;
  const { n_leaves: L, n_nodes: N, n_patterns: P, n_states: S } = inputs.sizes;
  const K = params.walk_steps;
  const workgroup = framework.constants.workgroup_size;
  const { n_off: nOff, n_side: nSide, sink } = task.grid;
  const peelBlock = (2 * L - 1) + Math.max(L - 2, 1) * P;
  const layout = Object.fromEntries(Object.entries(built.layout).map(([k, v]) => [k, u32(v)]));
  const sizes = { N_LEAVES: u32(L), N_NODES: u32(N) };
  const peelOffsets = offsets(inputs.layouts.peel, "INPUT");

  // The chart's constants (placement._chart_constants).  A quartet chart
  // places the walkers with the anchor distances on the placement taxa of
  // the gene, with no topology weight
  // (placement.quartet_chart_data).
  const quartet = inputs.quartet;
  const w = quartet ? 0 : framework.metric_w;
  const [P1, P2, P3] = quartet ? quartet.vertices : prepareFramework(framework).chart.vertices;
  const tri = trilaterationArrays(P1, P2, P3);
  const cell = params.cell, origin = params.origin;
  /** @type {Record<string, string>} */
  const chart = {};
  inputs.anchors.forEach((/** @type {any} */ a, /** @type {number} */ k) => {
    const rfMax = 2 * a.nShared - 6;
    chart[`N_REF${k}`] = i32(a.nRef);
    chart[`C${k}`] = ff(squaredLengthSum(a.lengths));
    chart[`T${k}`] = ff(rfMax > 0 ? w / rfMax : 0);
    chart[`S_COUNT${k}`] = i32(2 * a.nShared - 3);
  });
  chart.ONE_MINUS_W = ff(1 - w);
  tri.aInv.forEach((v, i) => { chart[`A_INV${i}`] = ff(v); });
  tri.mBaryInv.forEach((v, i) => { chart[`MBARY${i}`] = ff(v); });
  tri.rhsOff.forEach((v, i) => { chart[`RHS_OFF${i}`] = ff(v); });
  tri.p3.forEach((v, i) => { chart[`P3_${i}`] = ff(v); });
  chart.BIN_ORIGIN = ff(origin);
  chart.INV_CELL = ff(1 / cell);
  chart.BIN_OFFSET = i32(nOff);
  chart.N_GRID = i32(nSide);
  chart.SINK = i32(sink);
  chart.PLACE = "true";
  vertexNiches(cell, origin, nOff, nSide, sink).forEach((v, k) => { chart[`VERTEX_NICHE${k}`] = i32(v); });

  // The move mix (params.move_thresholds), as the float32 values the walk
  // compares with.
  const spr = params.p_move_spr;
  const nni = spr + params.p_move_nni;
  const slide = nni + params.p_move_slide;
  const squarings = scaleSquarings(params.scale_width);

  /** @type {Record<string, Record<string, string>>} */
  const byRole = {
    "stage.matrices": { S: u32(S), ...offsets(inputs.layouts.model, "MODEL") },
    "stage.moves": {
      ...sizes, K_STEPS: u32(K), SCRATCH: u32(8 * N + 3 * (L - 1)),
      OUT_STRIDE: u32(K * (4 * N + 8) + 4),
      SPR_T: f32(spr), NNI_T: f32(nni), SLIDE_T: f32(slide), SIGMA: f32(params.sigma_slide),
      SCALE_WIDTH: ff(params.scale_width * 2 ** -squarings), SCALE_SQUARINGS: u32(squarings),
    },
    "stage.orders": { ...sizes },
    "stage.peel": {
      N_STATES: u32(S), ...sizes, N_INNER: u32(Math.max(L - 2, 1)), N_PATTERNS: u32(P),
      PEEL_BLOCK: u32(peelBlock), BLOCKS: u32(Math.ceil(P / workgroup)),
      AMINO: S === 20 ? "true" : "false", ...peelOffsets,
    },
    "stage.product": { N_PATTERNS: u32(P), ...peelOffsets },
    "stage.placement": { ...sizes, ...offsets(inputs.layouts.place, "DATA"), ...chart },
  };
  if (quartet) {
    // The column and quartet placement kernels (placement.columns_source and
    // placement_source with quartet tables).  The float32 constants of the
    // metric are the float32 values nearest the float64 ones.
    const data = offsets(inputs.layouts.place, "DATA");
    const nQuartets = u32(quartet.n_quartets);
    byRole["stage.columns"] = { ...sizes, N_INNER: u32(L - 1), N_QUARTETS: nQuartets,
                                WALKERS: u32(params.n_walkers), ...data };
    /** @type {Record<string, string>} */
    const anchorS = {};
    quartet.anchor_s.forEach((/** @type {number} */ s, /** @type {number} */ a) => { anchorS[`ANCHOR_S${a}`] = f32(s); });
    const q = framework.quartet;
    byRole["stage.quartet_placement"] = { ...sizes, ...data, N_QUARTETS: nQuartets, RHO: f32(q.rho),
                                          K_SCALE: f32(q.k), ...anchorS, ...chart };
  }
  const archive = { ...layout, SDIM: u32(4 * N) };
  // The walk's moves write one step a walker (WgslWalk: moves._out_words(L, 1)).
  const glue = { ...layout, ...sizes, N4: u32(4 * N), PEEL_BLOCK: u32(peelBlock),
                 MOVE_STRIDE: u32(4 * N + 12), MOVE_TAIL: u32(4 * N + 8), SINK: i32(sink) };
  return (role) => {
    if (role.startsWith("archive.")) return archive;
    if (role.startsWith("walk.")) return glue;
    return byRole[role] ?? {};
  };
}
