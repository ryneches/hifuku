// numpy's SeedSequence for an integer seed, and the PCG64 state that
// np.random.default_rng(seed) starts from.  Sources, numpy 2.5.5:
// numpy/random/bit_generator.pyx (_int_to_uint32_array, hashmix, mix,
// SeedSequence.mix_entropy, SeedSequence.generate_state),
// numpy/random/_pcg64.pyx (PCG64.__init__: generate_state(4, uint64), the
// first two words the state and the last two the increment), and
// numpy/random/src/pcg64/pcg64.h (pcg_setseq_128_srandom_r).
//
// The arithmetic is on 32-bit unsigned words, which wrap as numpy's uint32
// does: Math.imul for a product, >>> 0 for the rest.

const POOL_SIZE = 4;
const INIT_A = 0x43b0d7e5, MULT_A = 0x931e8875;
const INIT_B = 0x8b51f9dd, MULT_B = 0x58f38ded;
const MIX_MULT_L = 0xca01f9dd, MIX_MULT_R = 0x4973f715;
const XSHIFT = 16;
const M128 = (1n << 128n) - 1n;
const MULT = 0x2360ed051fc65da44385df649fccf645n;

/**
 * A non-negative integer as 32-bit words, lowest first; zero is one word.
 * @param {bigint} n
 */
function words(n) {
  if (n < 0n) throw new Error("a seed is a non-negative integer");
  if (n === 0n) return [0];
  const out = [];
  for (; n > 0n; n >>= 32n) out.push(Number(n & 0xffffffffn));
  return out;
}

/** @param {number} value @param {{h: number}} hash */
function hashmix(value, hash) {
  value = (value ^ hash.h) >>> 0;
  hash.h = Math.imul(hash.h, MULT_A) >>> 0;
  value = Math.imul(value, hash.h) >>> 0;
  return (value ^ (value >>> XSHIFT)) >>> 0;
}

/** @param {number} x @param {number} y */
function mix(x, y) {
  const r = (Math.imul(MIX_MULT_L, x) - Math.imul(MIX_MULT_R, y)) >>> 0;
  return (r ^ (r >>> XSHIFT)) >>> 0;
}

/**
 * The entropy pool of SeedSequence(seed), with no spawn key.
 * @param {bigint} seed
 */
export function seedPool(seed) {
  const entropy = words(seed);
  const pool = new Uint32Array(POOL_SIZE);
  const hash = { h: INIT_A };
  for (let i = 0; i < POOL_SIZE; i++) pool[i] = hashmix(i < entropy.length ? entropy[i] : 0, hash);
  for (let src = 0; src < POOL_SIZE; src++) {
    for (let dst = 0; dst < POOL_SIZE; dst++) {
      if (src !== dst) pool[dst] = mix(pool[dst], hashmix(pool[src], hash));
    }
  }
  for (let src = POOL_SIZE; src < entropy.length; src++) {
    for (let dst = 0; dst < POOL_SIZE; dst++) pool[dst] = mix(pool[dst], hashmix(entropy[src], hash));
  }
  return pool;
}

/**
 * SeedSequence(seed).generate_state(n, np.uint32).
 * @param {bigint} seed @param {number} n
 */
export function generateState(seed, n) {
  const pool = seedPool(seed);
  const out = new Uint32Array(n);
  let h = INIT_B;
  for (let i = 0; i < n; i++) {
    let v = (pool[i % POOL_SIZE] ^ h) >>> 0;
    h = Math.imul(h, MULT_B) >>> 0;
    v = Math.imul(v, h) >>> 0;
    out[i] = (v ^ (v >>> XSHIFT)) >>> 0;
  }
  return out;
}

/**
 * The state of np.random.default_rng(seed).bit_generator, in the form that
 * Pcg64 takes: generate_state(4, np.uint64), each 64-bit word from two
 * 32-bit words, low first; then PCG's srandom with the first two as the
 * initial state (high word first) and the last two as the sequence.
 * @param {bigint|number} seed
 * @returns {import("./pcg64.js").Pcg64State}
 */
export function pcg64Seeded(seed) {
  const w = generateState(BigInt(seed), 8);
  const u64 = (/** @type {number} */ k) => (BigInt(w[2 * k + 1]) << 32n) | BigInt(w[2 * k]);
  const initState = (u64(0) << 64n) | u64(1);
  const initSeq = (u64(2) << 64n) | u64(3);
  const inc = ((initSeq << 1n) | 1n) & M128;
  let state = inc;                                  // one step from 0
  state = (state + initState) & M128;
  state = (state * MULT + inc) & M128;
  return { state: state.toString(), inc: inc.toString(), has_uint32: 0, uinteger: 0 };
}
