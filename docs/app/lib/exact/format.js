// Text forms of binary64 values, as Python writes them.
//
// References: Python's format(x, ".17g"), which rounds half to even from
// the exact decimal value, and float.hex.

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
 * Python's repr of a finite float, which json.dumps also writes: the
 * shortest digits that read back as x (as JavaScript's toExponential gives
 * them), in fixed notation with at least one digit after the point where
 * the decimal point falls from 4 places left of the first digit to 16
 * places right of it, and otherwise as d.ddde±XX with at least two
 * exponent digits.  The sign of zero is kept.
 * @param {number} x
 * @returns {string}
 */
export function pyRepr(x) {
  if (!Number.isFinite(x)) throw new Error(`${x} has no finite repr`);
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const sign = x < 0 ? "-" : "";
  const [m, e] = Math.abs(x).toExponential().split("e");
  const digits = m.replace(".", "");
  const exp = Number(e);
  // x = 0.digits × 10^point.
  const point = exp + 1;
  if (point > -4 && point <= 16) {
    if (point <= 0) return `${sign}0.${"0".repeat(-point)}${digits}`;
    if (point >= digits.length) return `${sign}${digits}${"0".repeat(point - digits.length)}.0`;
    return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
  }
  const mantissa = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
  return `${sign}${mantissa}e${exp < 0 ? "-" : "+"}${String(Math.abs(exp)).padStart(2, "0")}`;
}

/**
 * A float64 value as Python's float.hex writes it: the sign, then 0x1. and
 * 13 hexadecimal digits of the significand and a signed binary exponent, or
 * 0x0. for zero and the subnormal values.
 * @param {number} x
 */
export function floatHex(x) {
  if (!Number.isFinite(x)) throw new Error(`${x} has no finite hexadecimal form`);
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  const bits = view.getBigUint64(0);
  const sign = bits >> 63n ? "-" : "";
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const significand = bits & ((1n << 52n) - 1n);
  if (exponent === 0 && significand === 0n) return `${sign}0x0.0p+0`;
  const digits = significand.toString(16).padStart(13, "0");
  if (exponent === 0) return `${sign}0x0.${digits}p-1022`;
  const e = exponent - 1023;
  return `${sign}0x1.${digits}p${e < 0 ? "-" : "+"}${Math.abs(e)}`;
}
