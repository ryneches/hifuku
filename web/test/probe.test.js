import { expect, test } from "vitest";
import { STORAGE_KEY, answersFor, cachedPoints, candidates, estimate, knee, mergedPoint, probeWalkers,
  walkerSize } from "../../docs/app/gpu/probe.js";
import { releaseOf } from "../../docs/app/backend.js";

const RULE = { fraction: 0.9, smallest: 8, octaves: 1, exponent: -1 };

/** A Storage held in a Map. */
function memoryStorage() {
  const items = new Map();
  return /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, v); },
  }));
}

/**
 * @param {number} size @param {number} walkers @param {number} [bound] @param {number} [fastest]
 */
const point = (size, walkers, bound = 512, fastest = walkers) => ({ size, walkers, bound, fastest });

test("the counts are the bound and its halvings, as Python's", () => {
  expect(candidates(384, 8)).toEqual([12, 24, 48, 96, 192, 384]);
  expect(candidates(61, 8)).toEqual([15, 30, 61]);
  expect(candidates(8, 8)).toEqual([8]);
  expect(candidates(1, 8)).toEqual([1]);
});

test("the knee is the smallest count near the best", () => {
  const rates = new Map([[12, 681], [24, 1140], [48, 1915], [96, 2293], [192, 735]]);
  expect(knee(rates, 0.9)).toBe(96);
  expect(knee(new Map([[192, 0.85], [384, 0.95], [512, 1]]), 0.9)).toBe(384);
});

test("the size is a walker's partials and matrices, as Python's", () => {
  expect(walkerSize({ taxa: 4, patterns: 10, states: 4 })).toBe(4 * (2 * 4 * 10 + 7 * 16));
});

test("a cached sweep answers unless the bound grew past a rising sweep", () => {
  const hit = point(1000, 96, 192, 96);
  expect(answersFor(hit, 192) && answersFor(hit, 64) && answersFor(hit, 384)).toBe(true);
  expect(answersFor(point(1000, 384, 384, 384), 512)).toBe(false);
});

test("the bucket rules are Python's", () => {
  const one = [point(1000, 96)];
  expect(estimate(one, 1000, 512, RULE)?.walkers).toBe(96);
  expect(estimate(one, 2000, 512, RULE)).not.toBeNull();
  expect(estimate(one, 2001, 512, RULE)).toBeNull();
  expect(estimate(one, 499, 512, RULE)).toBeNull();
  const two = estimate([point(1000, 128), point(4000, 32)], 2000, 512, { ...RULE, octaves: 2 });
  expect([two?.walkers, two?.how, two?.from.map((p) => p.size)]).toEqual([64, "interpolated", [1000, 4000]]);
  const scaled = estimate(one, 1500, 512, RULE);
  expect([scaled?.walkers, scaled?.how]).toEqual([64, "scaled"]);
  expect(estimate(one, 1000, 50, RULE)?.walkers).toBe(50);
  expect(estimate([point(2000, 2, 8, 2)], 4000, 8, RULE)?.walkers).toBe(1);
});

test("the probe times each count once, then estimates from its cache for nearby sizes", async () => {
  const rates = new Map([[12, 681], [24, 1140], [48, 1915], [96, 2293], [192, 735]]);
  /** @type {number[]} */
  const timed = [];
  const rateOf = async (/** @type {number} */ m) => { timed.push(m); return /** @type {number} */ (rates.get(m)); };
  const storage = memoryStorage();
  expect(await probeWalkers(192, RULE, "key", 1000, rateOf, storage)).toBe(96);
  expect(timed).toEqual([12, 24, 48, 96, 192]);
  expect(JSON.parse(/** @type {string} */ (storage.getItem(STORAGE_KEY))).key.points[0].walkers).toBe(96);
  timed.length = 0;
  expect(await probeWalkers(150, RULE, "key", 1000, rateOf, storage)).toBe(96);
  expect(await probeWalkers(192, RULE, "key", 1500, rateOf, storage)).toBe(64);
  expect(timed).toEqual([]);
  expect(cachedPoints(storage, "key").map((p) => p.size)).toEqual([1000]);
});

test("a sweep slowed by other work does not bury a faster one", async () => {
  // Another tab or application on the same device only slows a pass, and slows
  // the largest counts most, so the knee such a sweep measures sits too low.
  // The highest rate seen at each count is kept, and the knee read off those.
  const clean = { size: 1000, walkers: 96, bound: 192, fastest: 192,
                  rates: { 48: 1900, 96: 2293, 192: 2300 } };
  const slow = { size: 1000, walkers: 48, bound: 192, fastest: 48,
                 rates: { 48: 900, 96: 800, 192: 600 } };

  const kept = mergedPoint(clean, slow, RULE);
  expect(kept.walkers).toBe(96);
  expect(kept.fastest).toBe(192);
  expect(kept.rates).toEqual({ 48: 1900, 96: 2293, 192: 2300 });

  // A sweep bounded low still contributes the counts it did time.
  const narrow = { size: 1000, walkers: 48, bound: 96, fastest: 96,
                   rates: { 48: 1900, 96: 2400 } };
  const wide = { size: 1000, walkers: 192, bound: 192, fastest: 192,
                 rates: { 96: 2293, 192: 2500 } };
  const both = mergedPoint(narrow, wide, RULE);
  expect(both.rates).toEqual({ 48: 1900, 96: 2400, 192: 2500 });
  expect(both.bound).toBe(192);

  // A point carrying no rates is not merged: the later one stands.
  expect(mergedPoint({ size: 1000, walkers: 8, bound: 8, fastest: 8 }, wide,
                     RULE).walkers).toBe(192);
});

test("without a key or a storage the probe measures every time", async () => {
  let calls = 0;
  const rateOf = async (/** @type {number} */ m) => { calls++; return m; };
  expect(await probeWalkers(64, RULE, null, 1000, rateOf, memoryStorage())).toBe(64);
  expect(await probeWalkers(64, RULE, "key", 1000, rateOf, null)).toBe(64);
  expect(calls).toBe(8);
  expect(await probeWalkers(4, RULE, "key", 1000, async () => { throw new Error("timed"); }, null)).toBe(4);
});

test("the cache is kept for a release, not for each build between releases", () => {
  expect(releaseOf("0.29.1.dev3+g1a2b3c4.d20261211")).toBe("0.29.1");
  expect(releaseOf("0.29.0")).toBe("0.29.0");
});
