// Float helpers that give the same result as Python and numpy, digit for digit.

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

/**
 * Python's format(x, ".17g") for a finite x.
 * @param {number} x
 * @returns {string}
 */
export function formatG17(x) {
  if (x === 0) return Object.is(x, -0) ? "-0" : "0";
  const sign = x < 0 ? "-" : "";
  const { digits, e } = digits17(Math.abs(x));
  const trim = (/** @type {string} */ s) => s.replace(/0+$/, "");
  let text;
  if (e < -4 || e >= 17) {
    const m = trim(digits.slice(1));
    text = `${digits[0]}${m ? "." + m : ""}e${e < 0 ? "-" : "+"}` +
      String(Math.abs(e)).padStart(2, "0");
  } else if (e >= 0) {
    const frac = trim(digits.slice(e + 1));
    text = digits.slice(0, e + 1) + (frac ? "." + frac : "");
  } else {
    text = "0." + trim("0".repeat(-e - 1) + digits);
  }
  return sign + text;
}

/**
 * The 17 significant digits of a positive finite x, rounded half to even as
 * Python rounds, and the decimal exponent of the first digit.
 *
 * toExponential rounds half up.  The two differ only when the exact value
 * lies half way between two 17-digit numbers, which needs an 18th digit of 5.
 * Such a value is rounded from its exact decimal expansion, which BigInt
 * gives: x is m * 2^k, so x is m * 5^-k / 10^-k when k < 0.
 * @param {number} x
 * @returns {{digits: string, e: number}}
 */
function digits17(x) {
  const [m16, e16] = x.toExponential(16).split("e");
  const fast = { digits: m16.replace(".", ""), e: Number(e16) };
  if (x.toExponential(17).split("e")[0].slice(-1) !== "5") return fast;
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  const hi = view.getUint32(0);
  const biased = (hi >>> 20) & 0x7ff;
  let mantissa = (BigInt(hi & 0xfffff) << 32n) | BigInt(view.getUint32(4));
  let k = -1074;
  if (biased !== 0) { mantissa |= 1n << 52n; k = biased - 1075; }
  const exact = k >= 0 ? mantissa << BigInt(k) : mantissa * 5n ** BigInt(-k);
  const scale = k >= 0 ? 0 : -k;
  const all = exact.toString();
  let e = all.length - 1 - scale;
  if (all.length <= 17) return { digits: all.padEnd(17, "0"), e };
  let keep = all.slice(0, 17);
  const rest = all.slice(17);
  const odd = Number(keep[16]) % 2 === 1;
  const up = rest[0] > "5" || (rest[0] === "5" && (/[1-9]/.test(rest.slice(1)) || odd));
  if (up) {
    keep = (BigInt(keep) + 1n).toString();
    if (keep.length > 17) { keep = keep.slice(0, 17); e += 1; }
  }
  return { digits: keep, e };
}

/**
 * The least of values, or Infinity for none.  A loop, because spreading a
 * large array into Math.min overflows the argument list of an engine.
 * @param {ArrayLike<number>} values
 */
export function minOf(values) {
  let m = Infinity;
  for (let k = 0; k < values.length; k++) if (values[k] < m) m = values[k];
  return m;
}

/**
 * The greatest of values, or -Infinity for none.
 * @param {ArrayLike<number>} values
 */
export function maxOf(values) {
  let m = -Infinity;
  for (let k = 0; k < values.length; k++) if (values[k] > m) m = values[k];
  return m;
}

/** @param {Uint32Array} words */
export const f32Words = (words) =>
  new Float32Array(words.buffer, words.byteOffset, words.length);

/** @param {Uint32Array} words */
export const i32Words = (words) =>
  new Int32Array(words.buffer, words.byteOffset, words.length);

/**
 * Words from base64 of little-endian 32-bit words.
 * @param {string} text
 */
export function fromBase64Words(text) {
  const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
  return new Uint32Array(bytes.buffer, 0, bytes.length / 4);
}

/**
 * Base64 of little-endian 32-bit words, as web_export.py writes it.
 * @param {Uint32Array} words
 */
export function toBase64Words(words) {
  const bytes = new Uint8Array(words.buffer, words.byteOffset, words.byteLength);
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000)
    text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
}

/**
 * The float32 that WGSL's ordered_u32 maps to word, as archive._unordered.
 * @param {number} word
 */
export function orderedToFloat(word) {
  const bits = (word >>> 31 ? word ^ 0x80000000 : word ^ 0xffffffff) >>> 0;
  return f32Words(new Uint32Array([bits]))[0];
}
