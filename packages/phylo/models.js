// Reversible substitution models: the symmetric matrix of a model and its
// eigensystem.  Mirrors hifuku.substitution._symmetric_matrix and
// _build_model, operation for operation.  Every operation is a binary64
// addition, subtraction, multiplication, division, absolute value or square
// root, which ECMA-262 fixes to round to nearest, ties to even (Sections
// 6.1.6.1 and 21.3.2.33), as IEEE 754 fixes them for Python, so both compute
// the same bits.
//
// Derived in docs/theory/algebra/higham2002accuracy-tavare1986gtr-model-construction.py
// and rutishauser1966jacobi-golub2013matrix-jacobi-rotation.py.
// Ref: rutishauser1966jacobi; tavare1986gtr; ecma2026.

import { jacobiEigh } from "@hifuku/exact/linalg.js";

/**
 * @typedef {{nStates: number, freqs: number[], sqrtPi: number[], invSqrtPi: number[],
 *            eigvals: number[], U: number[][], S: number[][]}} Model
 */

/**
 * The frequencies, their roots and the symmetric matrix S = D^(1/2) Q D^(-1/2)
 * of a reversible model normalized to a mean rate of one, in the order of
 * operations of substitution._symmetric_matrix.
 * @param {ArrayLike<number>} exchangeabilities  r_ij for i < j, in row order
 * @param {ArrayLike<number>} freqs  the frequencies, which need not sum to one
 */
export function symmetricMatrix(exchangeabilities, freqs) {
  const f = Array.from(freqs, Number);
  const n = f.length;
  const r = Array.from(exchangeabilities, Number);
  if (r.length !== (n * (n - 1)) / 2) {
    throw new Error(`${n} states need ${(n * (n - 1)) / 2} exchangeabilities, and ` +
                    `${r.length} were given`);
  }
  if (!f.every((x) => x > 0) || !r.every((x) => x > 0)) {
    throw new Error("every frequency and every exchangeability must be positive");
  }
  const rate = Array.from({ length: n }, () => new Array(n).fill(0));
  let k = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      rate[i][j] = rate[j][i] = r[k++];
    }
  }
  let total = f[0];
  for (let i = 1; i < n; i++) total = total + f[i];
  const pi = f.map((x) => x / total);
  const sqrtPi = pi.map((p) => Math.sqrt(p));
  const invSqrtPi = sqrtPi.map((q) => 1 / q);
  /** @type {number[]} */
  const d = [];
  for (let i = 0; i < n; i++) {
    /** @type {number|null} */
    let acc = null;
    for (let j = 0; j < n; j++) {
      if (j !== i) {
        const term = rate[i][j] * pi[j];
        acc = acc === null ? term : acc + term;
      }
    }
    d.push(/** @type {number} */ (acc));
  }
  let mu = pi[0] * d[0];
  for (let i = 1; i < n; i++) mu = mu + pi[i] * d[i];
  const S = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    S[i][i] = -(d[i] / mu);
    for (let j = i + 1; j < n; j++) {
      S[i][j] = S[j][i] = ((rate[i][j] * sqrtPi[i]) * sqrtPi[j]) / mu;
    }
  }
  return { pi, sqrtPi, invSqrtPi, S };
}

/**
 * The model of these exchangeabilities and frequencies, as
 * substitution._build_model holds it.
 * @param {ArrayLike<number>} exchangeabilities
 * @param {ArrayLike<number>} freqs
 * @param {number} maxSweeps  the most Jacobi sweeps before the method is refused
 * @returns {Model}
 */
export function buildModel(exchangeabilities, freqs, maxSweeps) {
  const { pi, sqrtPi, invSqrtPi, S } = symmetricMatrix(exchangeabilities, freqs);
  const { eigvals, U } = jacobiEigh(S, maxSweeps);
  return { nStates: pi.length, freqs: pi, sqrtPi, invSqrtPi, eigvals, U, S };
}
