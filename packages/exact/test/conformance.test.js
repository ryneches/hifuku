// Each module of @hifuku/exact against the fixtures of its reference
// (scripts/exact_conformance.py in the Hifuku repository).
import { describe, expect, test } from "vitest";
import { readFileSync } from "node:fs";
import { fsum } from "@hifuku/exact/sum.js";
import { quantileLinear } from "@hifuku/exact/stats.js";
import { floatHex, formatG17, pyRepr } from "@hifuku/exact/format.js";
import { roundHalfEven } from "@hifuku/exact/round.js";
import { Pcg64 } from "@hifuku/exact/pcg64.js";
import { generateState, pcg64Seeded } from "@hifuku/exact/seedsequence.js";
import { splitmix64 } from "@hifuku/exact/splitmix64.js";
import { jump, step } from "@hifuku/exact/xoroshiro.js";
import { inverse2x2, jacobiEigh } from "@hifuku/exact/linalg.js";
import { log } from "@hifuku/exact/log.js";

/** @param {string} name @returns {any} */
const fixture = (name) =>
  JSON.parse(readFileSync(new URL(`../conformance/${name}.json`, import.meta.url), "utf8"));

describe("sum.js", () => {
  test("fsum is math.fsum", () => {
    for (const c of fixture("sum").fsum) expect(fsum(c.values)).toBe(c.sum);
  });
  test("fsum does not depend on the order of the values", () => {
    for (const c of fixture("sum").fsum) expect(fsum([...c.values].reverse())).toBe(c.sum);
  });
});

test("stats.js: quantileLinear is np.quantile", () => {
  for (const c of fixture("stats").quantile)
    c.levels.forEach((/** @type {number} */ q, /** @type {number} */ k) =>
      expect(quantileLinear(c.sorted, q)).toBe(c.result[k]));
});

describe("format.js", () => {
  test("formatG17 is Python's .17g", () => {
    for (const c of fixture("format").g17) expect(formatG17(c.value)).toBe(c.text);
  });
  test("pyRepr is Python's repr", () => {
    for (const c of fixture("format").repr) expect(pyRepr(c.value)).toBe(c.text);
  });
  test("floatHex is float.hex", () => {
    for (const c of fixture("format").hex) expect(floatHex(c.value)).toBe(c.text);
  });
  test("floatHex refuses a value with no hexadecimal form", () => {
    expect(() => floatHex(Infinity)).toThrow();
    expect(() => floatHex(NaN)).toThrow();
  });
});

test("round.js: roundHalfEven is Python's round", () => {
  for (const c of fixture("round").round) expect(roundHalfEven(c.value)).toBe(c.result);
});

test("pcg64.js: draws and state match numpy bit for bit", () => {
  for (const c of fixture("pcg64").cases) {
    const g = new Pcg64(c.initial);
    for (const block of c.blocks)
      expect(Array.from(g.drawMany(block.n, block.draws.length))).toEqual(block.draws);
    expect(g.state).toEqual(c.final);
  }
});

test("seedsequence.js: SeedSequence's words and default_rng's state match numpy", () => {
  for (const c of fixture("seedsequence").cases) {
    expect(Array.from(generateState(BigInt(c.seed), 8))).toEqual(c.words);
    expect(pcg64Seeded(BigInt(c.seed))).toEqual({ state: c.state, inc: c.inc, has_uint32: 0, uinteger: 0 });
  }
});

test("splitmix64.js is tree_io.leaf_value", () => {
  for (const c of fixture("splitmix64").splitmix64)
    expect(splitmix64(BigInt(c.seed)).toString()).toBe(c.value);
});

test("xoroshiro.js: words and jumps are wgsl.xoroshiro's", () => {
  for (const c of fixture("xoroshiro").cases) {
    const s = c.state.map(BigInt);
    expect(c.words.map(() => step(s).toString())).toEqual(c.words);
    expect(s.map(String)).toEqual(c.after_words);
    jump(s);
    expect(s.map(String)).toEqual(c.after_jump);
  }
});

describe("log.js", () => {
  test("log is ln x correctly rounded", () => {
    const wrong = fixture("log").log.filter((/** @type {any} */ c) => log(c.x) !== c.log);
    expect(wrong.slice(0, 5)).toEqual([]);
  });
  test("log of the special values is Math.log's", () => {
    expect(log(1)).toBe(0);
    expect(log(0)).toBe(-Infinity);
    expect(log(-0)).toBe(-Infinity);
    expect(log(Infinity)).toBe(Infinity);
    expect(log(-1)).toBeNaN();
    expect(log(NaN)).toBeNaN();
  });
});

describe("linalg.js", () => {
  const F = fixture("linalg");
  test("jacobiEigh is substitution.jacobi_eigh", () => {
    for (const c of F.eigh) {
      const { eigvals, U } = jacobiEigh(c.S, F.jacobi_max_sweeps);
      expect(eigvals).toEqual(c.eigvals);
      expect(U).toEqual(c.U);
    }
  });
  test("inverse2x2 is anchor_triangle._inverse_2x2", () => {
    for (const c of F.inverse2x2) {
      const [a, b, cc, d] = c.m;
      expect(inverse2x2(a, b, cc, d)).toEqual(c.inverse);
    }
  });
  test("inverse2x2 refuses a singular matrix", () => {
    expect(() => inverse2x2(1, 2, 2, 4)).toThrow(/singular/);
  });
});
