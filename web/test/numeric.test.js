import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { fsum, quantileLinear, formatG17 } from "../../docs/app/numeric.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../fixtures/numeric.json", import.meta.url), "utf8"));

describe("numeric helpers match Python exactly", () => {
  test("fsum is math.fsum", () => {
    for (const c of F.fsum) expect(fsum(c.values)).toBe(c.sum);
  });
  test("quantileLinear is np.quantile", () => {
    for (const c of F.quantile)
      c.levels.forEach((/** @type {number} */ q, /** @type {number} */ k) =>
        expect(quantileLinear(c.sorted, q)).toBe(c.result[k]));
  });
  test("formatG17 is Python's .17g", () => {
    for (const c of F.g17) expect(formatG17(c.value)).toBe(c.text);
  });
});
