import { describe, expect, it } from "vitest";
import { browserHeap, describeFit, formatBytes, formatRate, mstText, pageBytes, pairProgressText, probeMessage,
  rateRows }
  from "../../docs/app/diagnostics.js";
import { probeWalkers } from "../../docs/app/gpu/probe.js";

describe("the diagnostics text", () => {
  it("states bytes in binary units", () => {
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(3 * 1024 * 1024)).toBe("3.00 MiB");
    expect(formatBytes(37.2 * 1024 ** 3)).toBe("37.2 GiB");
  });

  it("states the extension factor with the elites, and the taxa that the quartet sample left out", () => {
    expect(mstText(2.4085, 1251, 60000)).toBe("2.41, 1,251 elites at 60,000 variations");
    expect(mstText(2.4085, 1251, 60000, 3))
      .toBe("2.41, 1,251 elites at 60,000 variations; the quartet sample left out 3 taxa that not every elite holds");
    expect(mstText(2.4085, 40, 100, 1)).toMatch(/left out 1 taxon that not every elite holds$/);
    expect(mstText(NaN, 0, 0)).toBe("none");
  });

  it("states the progress of the quartet distances of the elites' pairs", () => {
    expect(pairProgressText(1500, 780625)).toBe("finding the quartet distances: 1,500 of 780,625 pairs");
  });

  it("states a rate to three significant figures", () => {
    expect(formatRate(123456)).toBe("123,000 variations/s");
    expect(formatRate(12.345)).toBe("12.3 variations/s");
    expect(formatRate(0)).toBe("none");
  });

  it("names how the walker count was chosen", () => {
    const fit = { walkers: 128, bound: 512, probeSeconds: 2.04 };
    expect(describeFit({ ...fit, source: "probe" })).toBe("128 of a bound of 512, measured in 2.0 s");
    expect(describeFit({ ...fit, source: "cache" })).toMatch(/earlier measurement/);
    expect(describeFit({ ...fit, source: "stated", bound: null })).toBe("128, as the task states");
    expect(describeFit({ ...fit, source: "interpolated",
      from: [{ size: 2048, walkers: 256 }, { size: 4096, walkers: 64 }] }))
      .toBe("128 of a bound of 512, interpolated between 256 at 2.00 KiB a walker and 64 at 4.00 KiB a walker");
  });

  it("lists the probe's rates ascending and marks the chosen count", () => {
    expect(rateRows({ 64: 3, 8: 1, 16: 2 }, 16)).toEqual([
      { walkers: 8, rate: 1, chosen: false }, { walkers: 16, rate: 2, chosen: true },
      { walkers: 64, rate: 3, chosen: false }]);
  });

  it("tells the reader that a probe is timing, and which step it is on", () => {
    expect(probeMessage({ kind: "timing", walkers: 64, index: 2, of: 4 }))
      .toMatch(/^Measuring this GPU's throughput: timing 64 walkers \(2 of 4\)/);
    expect(probeMessage({ kind: "rate", walkers: 64, rate: 1 })).toBeNull();
  });
});

describe("the probe's report", () => {
  const rule = { fraction: 0.9, smallest: 8, octaves: 1, exponent: -1 };
  /** A storage held in a map. */
  const memory = () => {
    /** @type {Map<string, string>} */
    const items = new Map();
    return /** @type {Storage} */ (/** @type {unknown} */ ({
      getItem: (/** @type {string} */ k) => items.get(k) ?? null,
      setItem: (/** @type {string} */ k, /** @type {string} */ v) => items.set(k, v) }));
  };

  it("reports each count it times and each rate, then the cache on a second call", async () => {
    const storage = memory();
    /** @type {any[]} */
    const events = [];
    const rate = async (/** @type {number} */ m) => Math.min(m, 16) * 100;
    expect(await probeWalkers(32, rule, "k", 1000, rate, storage, (e) => events.push(e))).toBe(16);
    expect(events.map((e) => `${e.kind}:${e.walkers}`))
      .toEqual(["timing:8", "rate:8", "timing:16", "rate:16", "timing:32", "rate:32"]);
    events.length = 0;
    expect(await probeWalkers(32, rule, "k", 1000, rate, storage, (e) => events.push(e))).toBe(16);
    expect(events).toHaveLength(1);
    expect([events[0].kind, events[0].walkers, events[0].how, events[0].from[0].rates])
      .toEqual(["cached", 16, "measured", { 8: 800, 16: 1600, 32: 1600 }]);
  });
});

describe("the memory accounting", () => {
  it("pageBytes puts each file in its class and counts the files of size 0 apart", () => {
    const entries = [
      { name: "http://h/app/main.js?v=1", decodedBodySize: 1000 },
      { name: "http://h/app/gpu/walk.mjs", decodedBodySize: 200 },
      { name: "http://h/app/data/kernels-abc.json", decodedBodySize: 5000 },
      { name: "http://h/app/data/ncldv/genes.json", decodedBodySize: 700 },
      { name: "http://h/app/data/loader.js", decodedBodySize: 30 },
      { name: "http://h/app/index.html", decodedBodySize: 40 },
      { name: "http://h/app/style.css", decodedBodySize: 0 },
      { name: "http://h/app/other.js", decodedBodySize: 0 },
    ];
    expect(pageBytes(entries)).toEqual({ scripts: 1200, kernels: 5000, data: 730, other: 40, total: 6970, unreported: 2 });
    expect(pageBytes([])).toEqual({ scripts: 0, kernels: 0, data: 0, other: 0, total: 0, unreported: 0 });
  });

  it("browserHeap uses measureUserAgentSpecificMemory when isolated, else performance.memory, else null", async () => {
    const both = { measureUserAgentSpecificMemory: async () => ({ bytes: 123 }), memory: { usedJSHeapSize: 45 } };
    expect(await browserHeap(both, true)).toEqual({ bytes: 123, source: "measureUserAgentSpecificMemory" });
    expect(await browserHeap(both, false)).toEqual({ bytes: 45, source: "performance.memory" });
    expect(await browserHeap({}, true)).toBeNull();
    expect(await browserHeap({ memory: { usedJSHeapSize: 9 } }, true)).toEqual({ bytes: 9, source: "performance.memory" });
  });

  it("browserHeap falls back to performance.memory, else null, when the measurement rejects or throws", async () => {
    const memory = { usedJSHeapSize: 45 };
    const rejects = { measureUserAgentSpecificMemory: () => Promise.reject(new Error("SecurityError")), memory };
    const throws = { measureUserAgentSpecificMemory: () => { throw new Error("not allowed"); }, memory };
    expect(await browserHeap(rejects, true)).toEqual({ bytes: 45, source: "performance.memory" });
    expect(await browserHeap(throws, true)).toEqual({ bytes: 45, source: "performance.memory" });
    expect(await browserHeap({ measureUserAgentSpecificMemory: rejects.measureUserAgentSpecificMemory }, true))
      .toBeNull();
  });
});
