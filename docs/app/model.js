// The words of a substitution model that the matrix rebuild reads.  Mirrors
// hifuku.wgsl.pmat._model_buffer.  The model itself, its symmetric matrix and
// its eigensystem, is @hifuku/phylo/models.js.

import { pack } from "./packing.js";

/** @typedef {import("@hifuku/phylo/models.js").Model} Model */

/**
 * The high and low float32 parts of binary64 values, as pmat._split.
 * @param {number[]} values
 */
function split(values) {
  const hi = Float32Array.from(values, (x) => Math.fround(x));
  const lo = Float32Array.from(values, (x, k) => Math.fround(x - hi[k]));
  return [hi, lo];
}

/**
 * The packed words the matrix rebuild reads, as pmat._model_buffer: U, the
 * eigenvalues and R_ij = invSqrtPi_i sqrtPi_j, each as float-float pairs.
 * @param {Model} model
 */
export function modelWords(model) {
  return modelPacked(model).words;
}

/**
 * The packed words of modelWords, with their layout, whose offsets the
 * matrix rebuild reads as MODEL_* constants.
 * @param {Model} model
 */
export function modelPacked(model) {
  const n = model.nStates;
  const [uHi, uLo] = split(model.U.flat());
  const [lHi, lLo] = split(model.eigvals);
  /** @type {number[]} */
  const R = [];
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) R.push(model.invSqrtPi[i] * model.sqrtPi[j]);
  }
  const [rHi, rLo] = split(R);
  return pack([["u_hi", uHi], ["u_lo", uLo], ["lambda_hi", lHi], ["lambda_lo", lLo],
               ["r_hi", rHi], ["r_lo", rLo]]);
}
