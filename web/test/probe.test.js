import { expect, test } from "vitest";
import { STORAGE_KEY, candidates, knee, probeWalkers, stillHolds } from "../../docs/app/gpu/probe.js";

const RULE = { fraction: 0.9, smallest: 8 };

/** A Storage held in a Map. */
function memoryStorage() {
  const items = new Map();
  return /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, v); },
  }));
}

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

test("a cached knee holds within the bound", () => {
  const hit = { walkers: 96, bound: 192, fastest: 96 };
  expect(stillHolds(hit, 150)).toBe(true);
  expect(stillHolds(hit, 384)).toBe(true);
  expect(stillHolds(hit, 64)).toBe(false);
  expect(stillHolds({ walkers: 384, bound: 384, fastest: 384 }, 512)).toBe(false);
});

test("the probe times each count once and then reads its cache", async () => {
  const rates = new Map([[12, 681], [24, 1140], [48, 1915], [96, 2293], [192, 735]]);
  /** @type {number[]} */
  const timed = [];
  const rateOf = async (/** @type {number} */ m) => { timed.push(m); return /** @type {number} */ (rates.get(m)); };
  const storage = memoryStorage();
  expect(await probeWalkers(192, RULE, "key", rateOf, storage)).toBe(96);
  expect(timed).toEqual([12, 24, 48, 96, 192]);
  expect(JSON.parse(/** @type {string} */ (storage.getItem(STORAGE_KEY))).key.walkers).toBe(96);
  timed.length = 0;
  expect(await probeWalkers(150, RULE, "key", rateOf, storage)).toBe(96);
  expect(timed).toEqual([]);
});

test("without a key or a storage the probe measures every time", async () => {
  let calls = 0;
  const rateOf = async (/** @type {number} */ m) => { calls++; return m; };
  expect(await probeWalkers(64, RULE, null, rateOf, memoryStorage())).toBe(64);
  expect(await probeWalkers(64, RULE, "key", rateOf, null)).toBe(64);
  expect(calls).toBe(8);
  expect(await probeWalkers(4, RULE, "key", async () => { throw new Error("timed"); }, null)).toBe(4);
});
