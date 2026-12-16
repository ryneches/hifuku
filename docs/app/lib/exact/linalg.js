// Small dense linear algebra, operation for operation as Hifuku's Python
// reference, so that the two give the same bits.  Every operation is a
// binary64 addition, subtraction, multiplication, division, absolute value
// or square root, which ECMA-262 fixes to round to nearest, ties to even, as
// IEEE 754 fixes them for Python.
//
// References: hifuku.substitution.jacobi_eigh, and the 2x2 inverse of
// hifuku.anchor_triangle.trilateration_arrays.
// Derived in docs/theory/algebra/rutishauser1966jacobi-golub2013matrix-jacobi-rotation.py
// and higham2002accuracy-two-by-two-inverse.py.
// Ref: rutishauser1966jacobi; higham2002accuracy; ecma2026.

/**
 * The inverse of [[a, b], [c, d]], flattened by rows, as the adjugate over
 * the determinant.
 * @param {number} a @param {number} b @param {number} c @param {number} d
 * @returns {number[]}
 */
export function inverse2x2(a, b, c, d) {
  const det = a * d - b * c;
  if (det === 0) throw new Error("the matrix [[a, b], [c, d]] is singular: its determinant is zero");
  return [d / det, -b / det, -c / det, a / det];
}

/**
 * The eigensystem of a symmetric matrix by Rutishauser's cyclic Jacobi
 * method, as substitution.jacobi_eigh: U[i][k] is component i of
 * eigenvector k, and the eigenpairs are in ascending order of eigenvalue,
 * equal eigenvalues in the order of their diagonal position.
 * @param {number[][]} S
 * @param {number} maxSweeps  the most sweeps before the method is refused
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
