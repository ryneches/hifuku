// The xoroshiro128+ generator of Blackman and Vigna, its step and its jump of
// 2^64 steps, on BigInt states.
//
// Reference: hifuku.wgsl.xoroshiro.next_word and jump, which use the shift and
// rotation constants (55, 14, 36) and the jump polynomial of the published
// generator.

const M64 = (1n << 64n) - 1n;
const JUMP = [0xbeac0467eba5facbn, 0xd86b048b86aa9922n];

/** @param {bigint} x @param {bigint} k */
const rotl = (x, k) => ((x << k) | (x >> (64n - k))) & M64;

/**
 * Advance a state [s0, s1] by one step, in place, and return the output word
 * of that step, s0 + s1 modulo 2^64.
 * @param {bigint[]} s
 * @returns {bigint}
 */
export function step(s) {
  const s0 = s[0];
  const s1 = s[1] ^ s0;
  const out = (s[0] + s[1]) & M64;
  s[0] = rotl(s0, 55n) ^ s1 ^ ((s1 << 14n) & M64);
  s[1] = rotl(s1, 36n);
  return out;
}

/**
 * Advance a state [s0, s1] by 2^64 steps, in place, so that states jumped
 * from one seed give streams that do not overlap for 2^64 steps.
 * @param {bigint[]} s
 */
export function jump(s) {
  let a = 0n;
  let b = 0n;
  for (const word of JUMP) {
    for (let bit = 0n; bit < 64n; bit++) {
      if (word & (1n << bit)) {
        a ^= s[0];
        b ^= s[1];
      }
      step(s);
    }
  }
  s[0] = a;
  s[1] = b;
}
