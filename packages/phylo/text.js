// Python's handling of whitespace, which the readers of Hifuku and DendroPy
// rely on and JavaScript's differs from.

/** The code points that Python's str.isspace accepts, which str.strip removes. */
export const PY_SPACE = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
  0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

/**
 * Python's str.strip() with no argument.  String.prototype.trim removes a
 * different set: it keeps U+001C to U+001F and U+0085, and removes U+FEFF.
 * @param {string} s
 */
export function pyStrip(s) {
  const cps = Array.from(s);
  let a = 0;
  let b = cps.length;
  while (a < b && PY_SPACE.has(/** @type {number} */ (cps[a].codePointAt(0)))) a++;
  while (b > a && PY_SPACE.has(/** @type {number} */ (cps[b - 1].codePointAt(0)))) b--;
  return cps.slice(a, b).join("");
}
