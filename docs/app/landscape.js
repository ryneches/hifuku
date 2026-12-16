// The landscape row of a checkpoint.
// Mirrors hifuku.landscape.landscape_row and its peaks.

import { fsum } from "@hifuku/exact/sum.js";
import { quantileLinear } from "@hifuku/exact/stats.js";
import { maxOf } from "./numeric.js";

/**
 * The landscape row of an archive whose niches are ij with logl: the floor,
 * the best, the count and volume above the floor, the quantiles above the
 * floor, and the highest local maxima.  A value numpy leaves NaN is null.
 * @param {Int32Array} ij  niche pairs (i, j), flat
 * @param {Float64Array} logl
 * @param {number} floor
 * @param {{landscape_levels: number[], landscape_peaks: number}} constants
 * @returns {(number|null)[]}
 */
export function landscapeRow(ij, logl, floor, constants) {
  const levels = constants.landscape_levels;
  const nPeaks = constants.landscape_peaks;
  /** @type {(number|null)[]} */
  const row = new Array(4 + levels.length + 3 * nPeaks).fill(null);
  row[0] = floor;
  const above = Array.from(logl).filter((v) => v >= floor).sort((a, b) => a - b);
  row[2] = above.length;
  row[3] = above.length ? fsum(above.map((v) => v - floor)) : 0;
  if (logl.length) row[1] = maxOf(logl);
  if (above.length) levels.forEach((q, k) => { row[4 + k] = quantileLinear(above, q); });
  peaks(ij, logl, nPeaks).forEach((p, k) => {
    row[4 + levels.length + 3 * k] = p[0];
    row[5 + levels.length + 3 * k] = p[1];
    row[6 + levels.length + 3 * k] = p[2];
  });
  return row;
}

/**
 * The nPeaks highest local maxima as (i, j, logL), as landscape._peaks_exact:
 * a niche is a maximum when no occupied one of its 8 neighbors is higher; a
 * tie goes to the niche that comes first in (i, j).  When a niche occurs
 * twice, its last value counts.
 * @param {Int32Array} ij
 * @param {Float64Array} logl
 * @param {number} nPeaks
 * @returns {[number, number, number][]}
 */
function peaks(ij, logl, nPeaks) {
  /** @type {Map<string, number>} */
  const at = new Map();
  for (let k = 0; k < logl.length; k++) at.set(`${ij[2 * k]},${ij[2 * k + 1]}`, logl[k]);
  /** @type {[number, number, number][]} */
  const found = [];
  for (const [key, v] of at) {
    const [i, j] = key.split(",").map(Number);
    let top = true;
    for (let di = -1; di <= 1 && top; di++) {
      for (let dj = -1; dj <= 1 && top; dj++) {
        if (di === 0 && dj === 0) continue;
        const w = at.get(`${i + di},${j + dj}`);
        const before = di < 0 || (di === 0 && dj < 0);
        if (w !== undefined && (w > v || (w === v && before))) top = false;
      }
    }
    if (top) found.push([v, i, j]);
  }
  found.sort((a, b) => b[0] - a[0] || a[1] - b[1] || a[2] - b[2]);
  return found.slice(0, nPeaks).map(([v, i, j]) => [i, j, v]);
}
