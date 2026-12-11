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
 * True when a cached result answers for bound: its count is within the
 * bound, and the bound has not grown past the bound of a sweep that was
 * fastest at its own bound.
 * @param {{walkers: number, bound: number, fastest: number}} hit
 * @param {number} bound
 */
export function stillHolds(hit, bound) {
  if (hit.walkers > bound) return false;
  return bound <= hit.bound || hit.fastest < hit.bound;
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
 * The walker count to run, at most bound: from the cache, or from timing
 * each of the candidates with rateOf and keeping the knee.  A key of null
 * neither reads nor writes the cache.
 * @param {number} bound
 * @param {{fraction: number, smallest: number}} rule
 * @param {string|null} key  the device, the version and the gene shape
 * @param {(walkers: number) => Promise<number>} rateOf  variations per second
 * @param {Storage|null} [storage]
 */
export async function probeWalkers(bound, rule, key, rateOf, storage = defaultStorage()) {
  const counts = candidates(bound, rule.smallest);
  if (counts.length === 1) return counts[0];
  const hit = key === null ? undefined : readAll(storage)[key];
  if (hit && stillHolds(hit, bound)) return hit.walkers;
  /** @type {Map<number, number>} */
  const rates = new Map();
  for (const m of counts) rates.set(m, await rateOf(m));
  const walkers = knee(rates, rule.fraction);
  if (key !== null && storage) {
    const fastest = [...rates].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
    const all = readAll(storage);
    all[key] = { walkers, bound, fastest, rates: Object.fromEntries(rates),
                 time: new Date().toISOString() };
    try {
      storage.setItem(STORAGE_KEY, JSON.stringify(all));
    } catch {
      // A full or blocked storage is not an error: the next survey measures again.
    }
  }
  return walkers;
}
