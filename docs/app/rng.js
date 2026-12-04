// numpy's PCG64 (XSL RR 128/64) and Generator.integers(0, n) for n <= 2^32.
// Sources: numpy/random/src/pcg64/pcg64.h (pcg64_next32, which keeps the
// high half of a 64-bit output for the next call) and
// numpy/random/src/distributions/distributions.c
// (buffered_bounded_lemire_uint32).

const M128 = (1n << 128n) - 1n;
const MULT = 0x2360ed051fc65da44385df649fccf645n;
const M64 = (1n << 64n) - 1n;

/**
 * The state of numpy's bit generator, with the 128-bit integers as decimal
 * strings.
 * @typedef {{state: string, inc: string, has_uint32: number, uinteger: number}} Pcg64State
 */

export class Pcg64 {
  /** @param {Pcg64State} s */
  constructor(s) {
    this.s = BigInt(s.state);
    this.inc = BigInt(s.inc);
    this.has32 = s.has_uint32;
    this.u32 = s.uinteger;
  }

  /** The next 64-bit output: step the state, then permute it. */
  next64() {
    this.s = (this.s * MULT + this.inc) & M128;
    const x = ((this.s >> 64n) ^ this.s) & M64;
    const rot = this.s >> 122n;
    return ((x >> rot) | (x << ((64n - rot) & 63n))) & M64;
  }

  /** The next 32-bit output: the low half, then the kept high half. */
  next32() {
    if (this.has32) {
      this.has32 = 0;
      return this.u32;
    }
    const n = this.next64();
    this.has32 = 1;
    this.u32 = Number(n >> 32n);
    return Number(n & 0xffffffffn);
  }

  /**
   * One draw of Generator.integers(0, n), by Lemire's method.
   * @param {number} n
   */
  integers(n) {
    const rng = n - 1;
    if (rng === 0) return 0;
    if (rng === 0xffffffff) return this.next32();
    const excl = BigInt(rng + 1);
    let m = BigInt(this.next32()) * excl;
    let left = m & 0xffffffffn;
    if (left < excl) {
      const threshold = BigInt((0xffffffff - rng) % (rng + 1));
      while (left < threshold) {
        m = BigInt(this.next32()) * excl;
        left = m & 0xffffffffn;
      }
    }
    return Number(m >> 32n);
  }

  /**
   * count draws of integers(0, n), in the order numpy fills an array.
   * @param {number} n
   * @param {number} count
   */
  drawMany(n, count) {
    const out = new Int32Array(count);
    for (let i = 0; i < count; i++) out[i] = this.integers(n);
    return out;
  }

  /** @returns {Pcg64State} */
  get state() {
    return { state: this.s.toString(), inc: this.inc.toString(),
             has_uint32: this.has32, uinteger: this.u32 };
  }
}
