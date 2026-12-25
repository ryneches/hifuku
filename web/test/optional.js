// The opt-in test groups of the browser tests.  HIFUKU_OPTIONAL holds group
// names separated by commas, or "all".  The Python suite names the same groups
// with pytest --optional, and both read them from tests/optional_groups.json.
// A test of a group is written test.skipIf(!optional("name"))(...).
import { readFileSync } from "node:fs";

/**
 * Each optional group, with its description.
 * @type {Record<string, string>}
 */
export const OPTIONAL_GROUPS = JSON.parse(readFileSync(
  new URL("../../tests/optional_groups.json", import.meta.url), "utf8"));

/** @param {string[]} names */
function refuseUnknown(names) {
  const unknown = names.filter((n) => n !== "all" && !Object.hasOwn(OPTIONAL_GROUPS, n));
  if (unknown.length > 0) {
    const listing = Object.entries(OPTIONAL_GROUPS).map(([n, d]) => `  ${n}: ${d}`).join("\n");
    throw new Error(`unknown optional group ${unknown.join(", ")}; the groups are:\n${listing}`);
  }
}

/**
 * Whether a group of optional tests is on.  An unknown group name, in the
 * list or as the group, is an error, so that a mistyped name does not skip
 * its tests without notice.
 * @param {string} group
 * @param {string | undefined} [value] the list of groups; the default is the
 *   variable HIFUKU_OPTIONAL, and a test passes a value to avoid changing it
 * @returns {boolean}
 */
export function optional(group, value = process.env.HIFUKU_OPTIONAL) {
  const named = (value ?? "").split(",").map((s) => s.trim()).filter((s) => s !== "");
  refuseUnknown([group, ...named]);
  return named.includes("all") || named.includes(group);
}
