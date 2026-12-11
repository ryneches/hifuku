// Many typed arrays in one buffer of 32-bit words, as hifuku.wgsl.packing.pack
// lays them out: each array starts on a multiple of 4 words, a uint64 element
// takes two words with the low word first, and an empty buffer is 4 zero words.

/** Each array starts on a multiple of this many words (packing._ALIGN). */
const ALIGN = 4;

/**
 * @typedef {Float32Array|Int32Array|Uint32Array|BigUint64Array} Packable
 * @typedef {{words: Uint32Array, layout: Record<string, {offset: number, length: number}>}} Packed
 */

/**
 * The words of an array, in little-endian order.
 * @param {Packable} array
 */
function wordsOf(array) {
  return new Uint32Array(array.buffer, array.byteOffset, array.byteLength / 4);
}

/**
 * Lay out the arrays one after another, in the order given.
 * @param {[string, Packable][]} arrays
 * @returns {Packed}
 */
export function pack(arrays) {
  /** @type {Record<string, {offset: number, length: number}>} */
  const layout = {};
  let total = 0;
  for (const [name, array] of arrays) {
    const n = wordsOf(array).length;
    layout[name] = { offset: total, length: array.length };
    total += Math.ceil(n / ALIGN) * ALIGN;
  }
  const words = new Uint32Array(Math.max(total, ALIGN));
  for (const [name, array] of arrays) words.set(wordsOf(array), layout[name].offset);
  return { words, layout };
}
