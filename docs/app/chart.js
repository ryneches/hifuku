// The constants of the closed form that places a point on the chart, from the
// chart's three vertices.  Mirrors hifuku.anchor_triangle.trilateration_arrays
// operation for operation, so the page and Python hold the same bits.
//
// Derived in docs/theory/algebra/higham2002accuracy-two-by-two-inverse.py.
// Ref: higham2002accuracy; ecma2026.

/**
 * The inverse of [[a, b], [c, d]], flattened by rows, as the adjugate over
 * the determinant.
 * @param {number} a @param {number} b @param {number} c @param {number} d
 */
function inverse2x2(a, b, c, d) {
  const det = a * d - b * c;
  if (det === 0) throw new Error("the matrix [[a, b], [c, d]] is singular: its determinant is zero");
  return [d / det, -b / det, -c / det, a / det];
}

/**
 * The inverse of the trilateration system, the inverse of the barycentric
 * basis [P1 - P3, P2 - P3], the constant part of the right-hand side, and
 * the third vertex.
 * @param {number[]} P1 @param {number[]} P2 @param {number[]} P3  [x, y]
 */
export function trilaterationArrays(P1, P2, P3) {
  const [x1, y1] = P1;
  const [x2, y2] = P2;
  const [x3, y3] = P3;
  const aInv = inverse2x2(2 * (x2 - x1), 2 * (y2 - y1), 2 * (x3 - x1), 2 * (y3 - y1));
  const norm1 = x1 * x1 + y1 * y1;
  const rhsOff = [(x2 * x2 + y2 * y2) - norm1, (x3 * x3 + y3 * y3) - norm1];
  const mBaryInv = inverse2x2(x1 - x3, x2 - x3, y1 - y3, y2 - y3);
  return { aInv, mBaryInv, rhsOff, p3: [x3, y3] };
}
