// Order statistics in numpy's arithmetic.
//
// Reference: numpy.quantile with the default "linear" method.

/**
 * np.quantile(sorted, q) with the default linear method, in numpy's own
 * arithmetic: the virtual index (n - 1) * q, and the two-sided lerp.
 * @param {ArrayLike<number>} sorted  ascending, not empty
 * @param {number} q
 * @returns {number}
 */
export function quantileLinear(sorted, q) {
  const n = sorted.length;
  const virtual = (n - 1) * q;
  if (virtual >= n - 1) return sorted[n - 1];
  if (virtual < 0) return sorted[0];
  const below = Math.floor(virtual);
  const t = virtual - below;
  const a = sorted[below];
  const b = sorted[below + 1];
  const diff = b - a;
  return t >= 0.5 ? b - diff * (1 - t) : a + diff * t;
}
