// The helpers that write the constants of a task's kernels.  The kernels as a
// whole are compared with Python's, digest for digest, in setup.test.js; these
// tests pin the edge cases of the formats and of the definitions.
import { describe, expect, test } from "vitest";
import { scaleSquarings, squaredLengthSum, vertexNiches } from "../../docs/app/gpu/constants.js";

test("the scale's squarings are the least J >= 0 with 2^J >= w", () => {
  expect([0, 0.2, 1, 2, 2 + 2 ** -51, 3, 4, 5].map(scaleSquarings)).toEqual([0, 0, 0, 1, 2, 2, 2, 3]);
  expect(() => scaleSquarings(-1)).toThrow();
});

test("C is the correctly rounded sum of the exact squares, whatever their order", () => {
  // The square of 2^-27 is 2^-54.  Two of them with 1: the exact sum
  // 1 + 2^-53 lies half-way between 1 and 1 + 2^-52, and rounds to the even
  // value, 1.
  expect(squaredLengthSum(Float32Array.of(1, 2 ** -27, 2 ** -27))).toBe(1);
  // Four of them with 1: the exact sum is 1 + 2^-52, a float64 value.  A sum
  // from the left drops each 2^-54 into 1 and gives 1; the correctly rounded
  // sum gives 1 + 2^-52 in any order.
  expect(squaredLengthSum(Float32Array.of(1, 2 ** -27, 2 ** -27, 2 ** -27, 2 ** -27))).toBe(1 + 2 ** -52);
  expect(squaredLengthSum(Float32Array.of(2 ** -27, 2 ** -27, 1, 2 ** -27, 2 ** -27))).toBe(1 + 2 ** -52);
});

test("the vertices fall in the niches of floor((lambda - origin) / cell), or in the sink", () => {
  // A cell of 0.25 from the origin 0, with n_off 2 and a side of 4: the
  // vertex (1, 0) has i = 4 + 2 = 6, outside the side, so the sink; (0, 1)
  // likewise; (0, 0) is niche (2, 2) = 2 * 4 + 2 = 10.
  expect(vertexNiches(0.25, 0, 2, 4, 16)).toEqual([16, 16, 10]);
  // With a side of 8: (1, 0) is (6, 2) = 50, (0, 1) is (2, 6) = 22.
  expect(vertexNiches(0.25, 0, 2, 8, 64)).toEqual([50, 22, 18]);
});
