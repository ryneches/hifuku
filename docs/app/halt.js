// The QD-score halt rule.
// Mirrors hifuku.driver._qd_row and _qd_decision, and hifuku.halt.

import { fsum } from "@hifuku/exact/sum.js";
import { minOf } from "./numeric.js";

/**
 * The QD-score row (S, N, m) of one checkpoint: the exact sum and the count
 * of the elite log-likelihoods, and the lowest elite of this and every
 * earlier row.
 * @param {Float64Array} logl
 * @param {[number, number, number][]} rows
 * @returns {[number, number, number]}
 */
export function qdRow(logl, rows) {
  let lowest = minOf(logl);
  if (rows.length) lowest = Math.min(rows[rows.length - 1][2], lowest);
  return [fsum(logl), logl.length, lowest];
}

/**
 * The strictly earlier checkpoint whose variation count is nearest half of
 * checkpoint i's; the first of equals, as np.argmin.
 * @param {number[]} v
 * @param {number} i
 */
function half(v, i) {
  if (i <= 0) return null;
  let best = 0;
  for (let k = 1; k < i; k++) {
    if (Math.abs(v[k] - v[i] / 2) < Math.abs(v[best] - v[i] / 2)) best = k;
  }
  return best;
}

/**
 * The growth exponent at checkpoint i, or null when undecided.
 * @param {number[]} v
 * @param {number[]} qd
 * @param {number} i
 */
function growth(v, qd, i) {
  const h = half(v, i);
  if (h === null || v[h] <= 0 || qd[h] <= 0 || qd[i] <= 0) return null;
  return Math.log2(qd[i] / qd[h]) / Math.log2(v[i] / v[h]);
}

/**
 * True when checkpoint i is guard doublings past the first checkpoint with
 * positive variations, and at least floor variations into the survey.
 * @param {number[]} v
 * @param {number} i
 * @param {number} guard
 * @param {number} floor
 */
function pastGuard(v, i, guard, floor) {
  const first = v.find((x) => x > 0);
  return first !== undefined && v[i] >= Math.max(first * 2 ** guard, floor);
}

/**
 * The QD-score rule at the last row: halt when the growth exponent there
 * and at its half checkpoint are both at or below tau, past the guard.
 * @param {number[]} variations
 * @param {[number, number, number][]} rows
 * @param {number} tau
 * @param {number} guard the guard in doublings past the first checkpoint
 * @param {number} floor the guard in variations
 * @returns {{halts: boolean, beta: number|null}}
 */
export function qdDecision(variations, rows, tau, guard, floor) {
  if (!Number.isFinite(guard) || !Number.isFinite(floor)) {
    throw new Error("the QD-score rule needs its guard in doublings and in variations");
  }
  const i = rows.length - 1;
  if (rows[i][1] === 0) return { halts: false, beta: null };
  const offset = rows[i][2];
  const qd = rows.map(([s, n]) => s - n * offset);
  const past = pastGuard(variations, i, guard, floor);
  const beta = past ? growth(variations, qd, i) : null;
  let halts = false;
  if (past && beta !== null && beta <= tau) {
    const h = half(variations, i);
    const betaH = h === null ? null : growth(variations, qd, h);
    halts = betaH !== null && betaH <= tau;
  }
  return { halts, beta };
}
