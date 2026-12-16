// SplitMix64, the 64-bit mixing function of Steele, Lea and Flood's
// SplitMix generator, on BigInt values.
//
// Reference: hifuku.tree_io.leaf_value and hifuku.wgsl.xoroshiro._splitmix64,
// which use the same three steps of shifts, exclusive-ors and
// multiplications modulo 2^64.

const M64 = (1n << 64n) - 1n;

/**
 * The SplitMix64 output for the state seed: seed advanced by the golden-ratio
 * increment 0x9e3779b97f4a7c15, then mixed.  The value is a 64-bit unsigned
 * BigInt.
 * @param {bigint} seed  taken modulo 2^64
 * @returns {bigint}
 */
export function splitmix64(seed) {
  let z = (BigInt.asUintN(64, seed) + 0x9e3779b97f4a7c15n) & M64;
  z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & M64;
  z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & M64;
  return (z ^ (z >> 31n)) & M64;
}
