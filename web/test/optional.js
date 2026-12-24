// The opt-in test groups of the browser tests.  HIFUKU_OPTIONAL holds group
// names separated by commas, or "all".  The Python suite names the same groups
// with pytest --optional.  A test of a group is written
// test.skipIf(!optional("name"))(...).

/**
 * Whether a group of optional tests is on.
 * @param {string} group
 * @param {string | undefined} [value] the list of groups; the default is the
 *   variable HIFUKU_OPTIONAL, and a test passes a value to avoid changing it
 * @returns {boolean}
 */
export function optional(group, value = process.env.HIFUKU_OPTIONAL) {
  const named = (value ?? "").split(",").map((s) => s.trim());
  return named.includes("all") || named.includes(group);
}
