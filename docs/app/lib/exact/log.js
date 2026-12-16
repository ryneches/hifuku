// The natural logarithm of a binary64 number, correctly rounded to nearest,
// ties to even.
//
// Reference: hifuku.correctly_rounded.log.  A correctly rounded result is
// unique, so the two give the same bits although their code differs, and
// Math.log, which ECMA-262 lets approximate, does not.
//
// Ziv's strategy: approximate ln x in integer fixed point with P fractional
// bits and a proven error bound E, and return the rounding of the interval
// [V - E, V + E] / 2^P when both ends round to the same binary64 number;
// otherwise repeat at a higher P.  ln x = 2 (atanh(s) + k atanh(1/3)) with
// x = f 2^k, f in [1/sqrt 2, sqrt 2) and s = (f - 1)/(f + 1).
// Derived in docs/theory/algebra/ziv1991fast-correctly-rounded-log.py.
// Ref: ziv1991fast (Section 2); ecma2026.

/** The fractional bits of each stage; the last keeps P + 11 <= 1024 (item 9). */
const STAGES = [128, 256, 512, 1000];

const TWO_52 = 1n << 52n;
const TWO_53 = 1n << 53n;

/**
 * 2^P atanh(numerator/denominator) for a ratio in [0, 1/3], as an integer
 * short of the exact value by at most 3 n + 2, and the term count n.  Every
 * division is a floor (the derivation, items 4 to 7).
 * @param {bigint} numerator @param {bigint} denominator @param {bigint} p
 * @returns {[bigint, bigint]}
 */
function atanhSum(numerator, denominator, p) {
  const a = (numerator << p) / denominator;
  const a2 = (a * a) >> p;
  let term = a;
  let total = 0n;
  let n = 0n;
  while (term) {
    total += term / (2n * n + 1n);
    term = (term * a2) >> p;
    n += 1n;
  }
  return [total, n];
}

/** @type {Map<number, [bigint, bigint]>} */
const LN2 = new Map();

/** atanhSum of 1/3 at P bits. @param {number} p */
function ln2Sum(p) {
  let value = LN2.get(p);
  if (!value) {
    value = atanhSum(1n, 3n, BigInt(p));
    LN2.set(p, value);
  }
  return value;
}

/**
 * [M - D, M + D, k] with x = (M/D) 2^k exactly and M/D in [1/sqrt 2, sqrt 2),
 * M an integer in [2^52, 2^53), from the bits of a finite x > 0.
 * @param {number} x
 * @returns {[bigint, bigint, bigint]}
 */
function reduce(x) {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  const bits = view.getBigUint64(0);
  const biased = Number((bits >> 52n) & 0x7ffn);
  let m = bits & (TWO_52 - 1n);
  let e;
  if (biased === 0) {
    // A subnormal number: x = m 2^-1074, normalized to M in [2^52, 2^53).
    const shift = 53 - m.toString(2).length;
    m <<= BigInt(shift);
    e = -1022 - shift;
  } else {
    m |= TWO_52;
    e = biased - 1023;
  }
  if (m * m > 2n * TWO_52 * TWO_52) return [m - TWO_53, m + TWO_53, BigInt(e + 1)];
  return [m - TWO_52, m + TWO_52, BigInt(e)];
}

/**
 * The natural logarithm of x, correctly rounded to nearest, ties to even:
 * -Infinity for 0, Infinity for Infinity, NaN for a negative number or NaN.
 * Throws when the last stage cannot decide the rounding, which no binary64
 * argument is known to need.
 * @param {number} x
 * @returns {number}
 */
export function log(x) {
  if (Number.isNaN(x) || x < 0) return NaN;
  if (x === 0) return -Infinity;
  if (x === Infinity) return Infinity;
  if (x === 1) return 0;
  const [num, den, k] = reduce(x);
  const absNum = num < 0n ? -num : num;
  const absK = k < 0n ? -k : k;
  for (const p of STAGES) {
    const bp = BigInt(p);
    const [sf, nf] = atanhSum(absNum, den, bp);
    const [s2, n2] = ln2Sum(p);
    const v = 2n * ((num < 0n ? -sf : sf) + k * s2);
    const bound = 2n * (3n * nf + 2n) + 2n * absK * (3n * n2 + 2n);
    // Number of a BigInt is the Number value for it (ECMA-262, 21.1.1.1), which
    // rounds to nearest, ties to even, below 2^1024 (6.1.6.1); |v| + bound <
    // 2^(P + 11) <= 2^1024.  The scaling by 2^-P is exact, since the result is
    // a normal number.
    const scale = 2 ** -p;
    const low = Number(v - bound) * scale;
    const high = Number(v + bound) * scale;
    if (low === high) return low;
  }
  throw new Error(`log(${x}) needs more than ${STAGES[STAGES.length - 1]} bits to round`);
}
