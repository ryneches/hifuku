// The walker probe: choose a survey's walker count by timing survey passes.
// Mirrors hifuku.walker_probe.

/** The localStorage item that holds the probe results. */
export const STORAGE_KEY = "hifuku.walkerProbe";

/**
 * The walker counts a probe times, ascending: the bound and each halving of
 * it that is at least smallest.  A bound at or below smallest is alone.
 * @param {number} bound
 * @param {number} smallest
 */
export function candidates(bound, smallest) {
  const counts = [bound];
  while (Math.floor(counts[counts.length - 1] / 2) >= smallest) {
    counts.push(Math.floor(counts[counts.length - 1] / 2));
  }
  return counts.sort((a, b) => a - b);
}

/**
 * The smallest walker count whose rate is at least fraction of the best.
 * @param {Map<number, number>} rates  walker count to variations per second
 * @param {number} fraction
 */
export function knee(rates, fraction) {
  const best = Math.max(...rates.values());
  return Math.min(...[...rates].filter(([, r]) => r >= fraction * best).map(([m]) => m));
}

/**
 * The size of a gene for the probe's buckets, as walker_probe.walker_size:
 * the bytes of one walker's partial likelihoods and transition matrices.
 * @param {{taxa: number, patterns: number, states: number}} shape
 */
export function walkerSize({ taxa, patterns, states }) {
  return 4 * (Math.max(taxa - 2, 1) * states * patterns + (2 * taxa - 1) * states * states);
}

/**
 * True when a cached sweep answers for bound, as walker_probe.answers_for:
 * the bound is no larger than the sweep's, or the sweep was fastest below
 * its own bound.
 * @param {{bound: number, fastest: number}} point
 * @param {number} bound
 */
export function answersFor(point, bound) {
  return bound <= point.bound || point.fastest < point.bound;
}

/**
 * A cached sweep of one gene size.
 * @typedef {{size: number, walkers: number, bound: number, fastest: number,
 *   rates?: Record<string, number>, time?: string}} Point
 */

/**
 * The walker count for a gene of size from the sweeps of other sizes, as
 * walker_probe.estimate, or null when none is in its bucket: interpolated on
 * log-log axes between the nearest serving sweeps on each side, or scaled by
 * the exponent from the nearest one, rounded and within 1 and bound.
 * @param {Point[]} points
 * @param {number} size
 * @param {number} bound
 * @param {{octaves: number, exponent: number}} bucket
 * @returns {{walkers: number, how: "measured"|"interpolated"|"scaled", from: Point[]}|null}
 */
export function estimate(points, size, bound, { octaves, exponent }) {
  const serving = points.filter((p) => Math.abs(Math.log2(size / p.size)) <= octaves && answersFor(p, bound));
  if (serving.length === 0) return null;
  const below = serving.filter((p) => p.size <= size);
  const above = serving.filter((p) => p.size >= size);
  /** @type {number} */
  let kneeAt;
  /** @type {"measured"|"interpolated"|"scaled"} */
  let how;
  /** @type {Point[]} */
  let from;
  if (below.length && above.length) {
    const lo = below.reduce((a, b) => (b.size > a.size ? b : a));
    const hi = above.reduce((a, b) => (b.size < a.size ? b : a));
    if (lo.size === hi.size) {
      [kneeAt, how, from] = [lo.walkers, "measured", [lo]];
    } else {
      const t = Math.log(size / lo.size) / Math.log(hi.size / lo.size);
      kneeAt = Math.exp(Math.log(lo.walkers) + t * (Math.log(hi.walkers) - Math.log(lo.walkers)));
      [how, from] = ["interpolated", [lo, hi]];
    }
  } else {
    const near = serving.reduce((a, b) =>
      (Math.abs(Math.log(size / b.size)) < Math.abs(Math.log(size / a.size)) ? b : a));
    kneeAt = near.walkers * (size / near.size) ** exponent;
    [how, from] = ["scaled", [near]];
  }
  return { walkers: Math.min(bound, Math.max(1, Math.round(kneeAt))), how, from };
}

/**
 * The page's storage, or null where there is none or it cannot be used.
 * @returns {Storage|null}
 */
function defaultStorage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

/**
 * @param {Storage|null} storage
 * @returns {Record<string, any>}
 */
function readAll(storage) {
  if (!storage) return {};
  try {
    return JSON.parse(storage.getItem(STORAGE_KEY) ?? "{}") ?? {};
  } catch {
    return {};
  }
}

/**
 * The sweeps cached under key, as walker_probe.cached.
 * @param {Storage|null} storage
 * @param {string} key
 * @returns {Point[]}
 */
export function cachedPoints(storage, key) {
  const entry = readAll(storage)[key];
  if (!entry || !Array.isArray(entry.points)) return [];
  return entry.points.filter((/** @type {any} */ p) => p && ["size", "walkers", "bound", "fastest"]
    .every((k) => typeof p[k] === "number"));
}

/**
 * The later sweep carrying the highest rate either one measured at a count.
 *
 * Mirrors hifuku.walker_probe.merged.  Other work on the device can only slow
 * a pass, and it slows the largest counts most, whose working set competes for
 * the same memory, so the knee a sweep taken under load measures sits below
 * the one the device gives on its own.  Another tab or application is enough.
 * The highest rate ever seen at a count is therefore the best estimate of the
 * rate a quiet device gives, and the knee is read off those.  A sweep bounded
 * low still contributes the counts it did time.
 *
 * This assumes the device's own throughput does not fall.  Points carrying no
 * rates are not merged: the later one stands.
 * @param {Point|null|undefined} earlier
 * @param {Point} result
 * @param {{fraction: number}} rule
 * @returns {Point}
 */
export function mergedPoint(earlier, result, rule) {
  if (!earlier?.rates || !result.rates) return result;
  /** @type {Map<number, number>} */
  const rates = new Map();
  for (const [count, rate] of Object.entries(earlier.rates)) rates.set(Number(count), rate);
  for (const [count, rate] of Object.entries(result.rates)) {
    const seen = rates.get(Number(count));
    rates.set(Number(count), seen === undefined ? rate : Math.max(rate, seen));
  }
  const fastest = [...rates].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  return { ...result, rates: Object.fromEntries(rates), walkers: knee(rates, rule.fraction),
           fastest, bound: Math.max(...rates.keys()) };
}

/**
 * What the probe tells its caller as it goes: the walker count it is about
 * to time (index of of), each rate it measured, or the estimate from cached
 * sweeps that it used in place of a sweep.
 * @typedef {{kind: "timing", walkers: number, index: number, of: number}
 *   | {kind: "rate", walkers: number, rate: number}
 *   | {kind: "cached", walkers: number, how: "measured"|"interpolated"|"scaled", from: Point[]}} ProbeEvent
 */

/**
 * The walker count to run, at most bound: estimated from the cached sweeps
 * in the bucket of size, or from timing each of the candidates with rateOf
 * and keeping the knee, which is then cached.  A key of null neither reads
 * nor writes the cache.  report, when given, hears each step.
 * @param {number} bound
 * @param {{fraction: number, smallest: number, octaves: number, exponent: number}} rule
 * @param {string|null} key  the device, the release, the state count and the walk steps
 * @param {number} size  the gene's walkerSize
 * @param {(walkers: number) => Promise<number>} rateOf  variations per second
 * @param {Storage|null} [storage]
 * @param {(event: ProbeEvent) => void} [report]
 */
export async function probeWalkers(bound, rule, key, size, rateOf, storage = defaultStorage(),
                                   report = () => {}) {
  const counts = candidates(bound, rule.smallest);
  if (counts.length === 1) return counts[0];
  const found = key === null ? null : estimate(cachedPoints(storage, key), size, bound, rule);
  if (found) {
    report({ kind: "cached", walkers: found.walkers, how: found.how, from: found.from });
    return found.walkers;
  }
  /** @type {Map<number, number>} */
  const rates = new Map();
  for (const [index, m] of counts.entries()) {
    report({ kind: "timing", walkers: m, index: index + 1, of: counts.length });
    const rate = await rateOf(m);
    rates.set(m, rate);
    report({ kind: "rate", walkers: m, rate });
  }
  const walkers = knee(rates, rule.fraction);
  if (key === null || !storage) return walkers;

  const fastest = [...rates].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  const all = readAll(storage);
  const points = cachedPoints(storage, key);
  const kept = points.filter((p) => p.size !== size);
  const point = mergedPoint(points.find((p) => p.size === size),
                            { size, walkers, bound, fastest, rates: Object.fromEntries(rates),
                              time: new Date().toISOString() }, rule);
  all[key] = { points: [...kept, point].sort((a, b) => a.size - b.size) };
  try {
    storage.setItem(STORAGE_KEY, JSON.stringify(all));
  } catch {
    // A full or blocked storage is not an error: the next survey measures again.
  }
  // The knee of this sweep merged with any earlier one, so a sweep taken while
  // something else held the device does not set this run's count either.  The
  // bound still limits it: it is what this device can hold now.
  return Math.min(point.walkers, bound);
}
