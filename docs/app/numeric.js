// The page's own helpers for arrays of numbers and for the 32-bit words that
// it exchanges with the GPU and the export.  The helpers that reproduce
// Python and numpy bit for bit are in @hifuku/exact.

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
