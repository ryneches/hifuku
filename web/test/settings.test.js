import { expect, test, vi } from "vitest";
import { CONSENT_KEY, createSettings, describeMeasurements } from "../../docs/app/settings.js";

/** A Storage in memory. */
const memoryStorage = () => {
  const items = new Map();
  return /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: (/** @type {string} */ k) => items.get(k) ?? null,
    setItem: (/** @type {string} */ k, /** @type {string} */ v) => { items.set(k, String(v)); },
    removeItem: (/** @type {string} */ k) => { items.delete(k); },
    keys: () => [...items.keys()],
  }));
};

test("nothing is written before consent; the first setting asks once, and holds for the visit", () => {
  const storage = memoryStorage();
  const onAsk = vi.fn();
  const s = createSettings(storage, { onAsk });
  expect(s.consent()).toBe("unknown");
  s.set("hifuku.chartView", "contour");
  s.set("hifuku.treeLabels", "true");
  expect(onAsk).toHaveBeenCalledTimes(1);
  expect(/** @type {any} */ (storage).keys()).toEqual([]);
  expect(s.get("hifuku.chartView")).toBe("contour");
  expect(s.items()).toEqual([["hifuku.chartView", "Chart view", false], ["hifuku.treeLabels", "Tree labels", false]]);
  // Consent writes the held settings and the consent.
  s.grant();
  expect(storage.getItem(CONSENT_KEY)).toBe("granted");
  expect(storage.getItem("hifuku.chartView")).toBe("contour");
  expect(s.items().every(([, , saved]) => saved)).toBe(true);
  s.set("hifuku.treeDuration", "300");
  expect(storage.getItem("hifuku.treeDuration")).toBe("300");
});

test("Not now holds the settings for the visit, writes nothing, and does not ask again", () => {
  const storage = memoryStorage();
  const onAsk = vi.fn();
  const s = createSettings(storage, { onAsk });
  s.set("hifuku.chartView", "contour");
  s.decline();
  s.set("hifuku.treeLabels", "true");
  expect(onAsk).toHaveBeenCalledTimes(1);
  expect(/** @type {any} */ (storage).keys()).toEqual([]);
  expect(s.get("hifuku.treeLabels")).toBe("true");
  // A later visit, over the same storage, asks again.
  const next = createSettings(storage, { onAsk });
  next.set("hifuku.chartView", "cells");
  expect(onAsk).toHaveBeenCalledTimes(2);
});

test("items saved before the page asked count as consent", () => {
  const storage = memoryStorage();
  storage.setItem("hifuku.walkerProbe", "{}");
  const onAsk = vi.fn();
  const s = createSettings(storage, { onAsk });
  expect(s.consent()).toBe("granted");
  expect(storage.getItem(CONSENT_KEY)).toBe("granted");
  s.set("hifuku.chartView", "contour");
  expect(onAsk).not.toHaveBeenCalled();
  expect(storage.getItem("hifuku.chartView")).toBe("contour");
});

test("clearing everything removes every item and the consent, and stops saving for the visit", () => {
  const storage = memoryStorage();
  const onAsk = vi.fn();
  const s = createSettings(storage, { onAsk });
  s.grant();
  s.set("hifuku.chartView", "contour");
  s.storage.setItem("hifuku.walkerProbe", "{\"k\":1}");
  expect(storage.getItem("hifuku.walkerProbe")).toBe("{\"k\":1}");
  s.clearAll();
  expect(/** @type {any} */ (storage).keys()).toEqual([]);
  expect(s.consent()).toBe("declined");
  s.set("hifuku.treeLabels", "false");
  expect(/** @type {any} */ (storage).keys()).toEqual([]);
  expect(onAsk).not.toHaveBeenCalled();
  // One item clears alone.
  s.grant();
  s.clear("hifuku.treeLabels");
  expect(storage.getItem("hifuku.treeLabels")).toBeNull();
  expect(storage.getItem(CONSENT_KEY)).toBe("granted");
});

test("a store over no storage, or a storage that throws, keeps the visit's settings", () => {
  const s = createSettings(null);
  s.set("hifuku.chartView", "contour");
  s.grant();
  expect(s.get("hifuku.chartView")).toBe("contour");
  expect(s.items()).toEqual([["hifuku.chartView", "Chart view", false]]);
  const broken = /** @type {Storage} */ (/** @type {unknown} */ ({
    getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); },
    removeItem: () => { throw new Error("blocked"); } }));
  const b = createSettings(broken);
  b.set("hifuku.chartView", "contour");
  expect(b.get("hifuku.chartView")).toBe("contour");
});

test("the walker counts read as one line for each GPU, whatever the types of the adapter's fields", () => {
  const day = (/** @type {number} */ ms) => new Date(ms).toISOString().slice(0, 10);
  const key = (/** @type {any[]} */ adapter) => JSON.stringify({ adapter, hifuku: "0.27.3", states: 4 });
  const saved = JSON.stringify({
    // Chromium names the adapter.
    [key(["google", "swiftshader", "", ""])]: { points: [{ size: 1, walkers: 256, time: "2026-12-16T10:00:00Z" }] },
    // Firefox does not: the key holds the device's limits, which are numbers.
    [key(["limits", 268435456, 134217728, 32768, 1024])]: { points: [
      { size: 1, walkers: 64, time: "2026-12-10T10:00:00Z" }, { size: 4, walkers: 256, time: "2026-12-12T10:00:00Z" }] },
    // An entry with no points, and one whose key is not JSON, give no line.
    [key(["nvidia", "", "", ""])]: { points: [] },
    "not json": { points: [{ walkers: 8 }] },
  });
  expect(describeMeasurements(saved, day)).toEqual([
    "Google Swiftshader: 256 walkers, measured 2026-12-16, Hifuku 0.27.3",
    "Unknown GPU: 64 to 256 walkers for 2 gene sizes, measured 2026-12-12, Hifuku 0.27.3",
  ]);
  expect(describeMeasurements(null)).toEqual([]);
  expect(describeMeasurements("{broken")).toEqual([]);
  expect(describeMeasurements("[1, 2]")).toEqual([]);
});
