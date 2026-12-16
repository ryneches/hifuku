// The substitution model: its symmetric matrix, its eigensystem by the cyclic
// Jacobi method, and the words the matrix rebuild reads.  Mirrors
// hifuku.substitution._symmetric_matrix and jacobi_eigh, and
// hifuku.wgsl.pmat._model_buffer, operation for operation.  Every operation
// is a binary64 addition, subtraction, multiplication, division, absolute
// value or square root, which ECMA-262 fixes to round to nearest, ties to
// even (Sections 6.1.6.1 and 21.3.2.33), as IEEE 754 fixes them for Python,
// so both compute the same bits.
//
// Derived in docs/theory/algebra/higham2002accuracy-tavare1986gtr-model-construction.py
// and rutishauser1966jacobi-golub2013matrix-jacobi-rotation.py.
// Ref: rutishauser1966jacobi; tavare1986gtr; ecma2026.

import { pack } from "./packing.js";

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
 * The eigensystem of a symmetric matrix by Rutishauser's cyclic Jacobi
 * method, as substitution.jacobi_eigh: U[i][k] is component i of
 * eigenvector k, and the eigenpairs are in ascending order of eigenvalue,
 * equal eigenvalues in the order of their diagonal position.
 * @param {number[][]} S
 * @param {number} maxSweeps  the constants' jacobi_max_sweeps
 * @returns {{eigvals: number[], U: number[][]}}
 */
export function jacobiEigh(S, maxSweeps) {
  const n = S.length;
  const a = S.map((row) => row.slice());
  /** @type {number[][]} */
  const v = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  const d = Array.from({ length: n }, (_, p) => a[p][p]);
  const b = d.slice();
  const z = new Array(n).fill(0);

  /** @param {number} x @param {number} y @param {number} s @param {number} tau */
  const rotate = (x, y, s, tau) => [x - s * (y + x * tau), y + s * (x - y * tau)];

  let converged = false;
  for (let sweep = 1; sweep <= maxSweeps; sweep++) {
    let sm = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) sm = sm + Math.abs(a[p][q]);
    }
    if (sm === 0) {
      converged = true;
      break;
    }
    const tresh = sweep < 4 ? 0.2 * sm / (n * n) : 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const g = 100 * Math.abs(a[p][q]);
        if (sweep > 4 && Math.abs(d[p]) + g === Math.abs(d[p])
            && Math.abs(d[q]) + g === Math.abs(d[q])) {
          a[p][q] = 0;
        } else if (Math.abs(a[p][q]) > tresh) {
          let h = d[q] - d[p];
          let t;
          if (Math.abs(h) + g === Math.abs(h)) {
            t = a[p][q] / h;
          } else {
            const theta = 0.5 * h / a[p][q];
            t = 1 / (Math.abs(theta) + Math.sqrt(1 + theta * theta));
            if (theta < 0) t = -t;
          }
          const c = 1 / Math.sqrt(1 + t * t);
          const s = t * c;
          const tau = s / (1 + c);
          h = t * a[p][q];
          z[p] = z[p] - h;
          z[q] = z[q] + h;
          d[p] = d[p] - h;
          d[q] = d[q] + h;
          a[p][q] = 0;
          for (let j = 0; j < p; j++) [a[j][p], a[j][q]] = rotate(a[j][p], a[j][q], s, tau);
          for (let j = p + 1; j < q; j++) [a[p][j], a[j][q]] = rotate(a[p][j], a[j][q], s, tau);
          for (let j = q + 1; j < n; j++) [a[p][j], a[q][j]] = rotate(a[p][j], a[q][j], s, tau);
          for (let j = 0; j < n; j++) [v[j][p], v[j][q]] = rotate(v[j][p], v[j][q], s, tau);
        }
      }
    }
    for (let p = 0; p < n; p++) {
      b[p] = b[p] + z[p];
      d[p] = b[p];
      z[p] = 0;
    }
  }
  if (!converged) {
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        if (a[p][q] !== 0) {
          throw new Error(`the Jacobi method did not converge in ${maxSweeps} sweeps`);
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, k) => k)
    .sort((x, y) => (d[x] < d[y] ? -1 : d[x] > d[y] ? 1 : x - y));
  return { eigvals: order.map((k) => d[k]), U: v.map((row) => order.map((k) => row[k])) };
}

/**
 * The model of these exchangeabilities and frequencies, as
 * substitution._build_model holds it.
 * @param {ArrayLike<number>} exchangeabilities
 * @param {ArrayLike<number>} freqs
 * @param {number} maxSweeps
 * @returns {Model}
 */
export function buildModel(exchangeabilities, freqs, maxSweeps) {
  const { pi, sqrtPi, invSqrtPi, S } = symmetricMatrix(exchangeabilities, freqs);
  const { eigvals, U } = jacobiEigh(S, maxSweeps);
  return { nStates: pi.length, freqs: pi, sqrtPi, invSqrtPi, eigvals, U, S };
}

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
