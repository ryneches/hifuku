// A correctly rounded sum of binary64 values.
//
// Reference: Python's math.fsum.  The result is the exact sum, rounded once to
// nearest with ties to even.  That value is unique, so this function gives
// math.fsum's bits whatever the order of the values.
// Ref: shewchuk1997adaptive (Theorem 7, TWO-SUM; Theorem 10, GROW-EXPANSION).

/**
 * The correctly rounded sum of finite values, as Python's math.fsum.
 * Shewchuk's partials, with CPython's correction of a half-way final sum.
 * @param {Iterable<number>} values
 * @returns {number}
 */
export function fsum(values) {
  /** @type {number[]} */
  const partials = [];
  for (let x of values) {
    let i = 0;
    for (let y of partials) {
      if (Math.abs(x) < Math.abs(y)) [x, y] = [y, x];
      const hi = x + y;
      const lo = y - (hi - x);
      if (lo !== 0) partials[i++] = lo;
      x = hi;
    }
    partials.length = i;
    partials.push(x);
  }
  let n = partials.length;
  if (n === 0) return 0;
  let hi = partials[--n];
  let lo = 0;
  while (n > 0) {
    const x = hi;
    const y = partials[--n];
    hi = x + y;
    lo = y - (hi - x);
    if (lo !== 0) break;
  }
  if (n > 0 && ((lo < 0 && partials[n - 1] < 0) || (lo > 0 && partials[n - 1] > 0))) {
    const y = lo * 2;
    const x = hi + y;
    if (y === x - hi) hi = x;
  }
  return hi;
}
