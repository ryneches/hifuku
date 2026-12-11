import { expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { qdDecision } from "../../docs/app/halt.js";

/** @type {any} */
const F = JSON.parse(readFileSync(new URL("../fixtures/halt.json", import.meta.url), "utf8"));

// JavaScript's Math.log2 and the C library's log2 behind Python's math.log2
// may round differently, so the growth exponent agrees within a few units in
// the last place, and the decisions agree exactly.
const ULPS = 4;

test("the QD-score rule decides as Python's", () => {
  let halted = 0;
  for (const c of F.cases) {
    for (let i = 0; i < c.variations.length; i++) {
      /** @type {[number, number, number][]} */
      const rows = c.sums.slice(0, i + 1).map((/** @type {number} */ s, /** @type {number} */ k) =>
        [s, c.counts[k], c.minima[k]]);
      const got = qdDecision(c.variations.slice(0, i + 1), rows, c.tau, F.guard_doublings,
        F.guard_variations);
      expect(got.halts).toBe(c.halts[i]);
      if (c.beta[i] === null) {
        expect(got.beta).toBeNull();
      } else {
        expect(Math.abs(/** @type {number} */ (got.beta) - c.beta[i]))
          .toBeLessThanOrEqual(ULPS * Number.EPSILON * Math.abs(c.beta[i]));
      }
      if (got.halts) halted++;
    }
  }
  expect(halted).toBeGreaterThan(0);
});
