// Rounding to an integer, as Python rounds.
//
// Reference: Python's round(x) of a float, to the nearest integer with ties
// to even.  Math.round rounds ties up.

/**
 * Python's round(): to the nearest integer, ties to even.  Python's result
 * is an integer, which has no sign of zero, so a zero result is +0.
 * @param {number} x
 */
export function roundHalfEven(x) {
  return (Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : Math.round(x)) + 0;
}
