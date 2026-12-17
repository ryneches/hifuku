// The page's saved settings: the items it keeps in the browser's storage
// for the next visit, and the reader's consent to keep them.  Nothing is
// written until the reader agrees.  Before that, a setting lasts for the
// visit: the store holds it in memory.  A page asks for consent where it
// chooses (the browser application asks in its welcome); the store's onAsk
// hook can also ask at the first setting.

/** The item that holds the reader's consent. */
export const CONSENT_KEY = "hifuku.consent";

/**
 * The items the page saves, with a name for each in the settings tool.  An
 * item of these found in storage without a consent item was saved before the
 * page asked, and counts as consent.
 */
export const ITEMS = {
  "hifuku.chartView": "Chart view",
  "hifuku.openTools": "Open tools",
  "hifuku.treeLabels": "Tree labels",
  "hifuku.treeDuration": "Tree transition",
  "hifuku.runSettings": "Run settings",
  "hifuku.walkerProbe": "Measured walker counts",
};

/** @param {string} word */
const capital = (word) => word.replace(/\b\w/g, (c) => c.toUpperCase());

/**
 * The walker counts of the probe's saved results, one line for each GPU:
 * its vendor and name, the walker count (or the range and the number of
 * gene sizes), the day of the last measurement, and the Hifuku release.
 * For example, "Google Swiftshader: 256 walkers, measured Dec 16, 2026,
 * Hifuku 0.27.3".  The probe's key names the adapter by [vendor,
 * architecture, device, description], or, for an adapter that the browser
 * does not name, by ["limits", ...the device's limits], which reads as
 * "Unknown GPU"; a field of any other type is read as text.  An entry that
 * cannot be read gives no line.
 * @param {string|null} text  the probe's saved item, JSON
 * @param {(ms: number) => string} [day]  a time, in ms since the epoch, as a day
 * @returns {string[]}
 */
export function describeMeasurements(text, day = (ms) => new Date(ms).toLocaleDateString(undefined,
  { day: "numeric", month: "short", year: "numeric" })) {
  /** @type {any} */
  let all = {};
  try { all = JSON.parse(text ?? "{}"); } catch { return []; }
  if (!all || typeof all !== "object") return [];
  const word = (/** @type {any} */ v) => (v === null || v === undefined ? "" : String(v));
  return Object.entries(all).flatMap(([key, entry]) => {
    /** @type {any} */
    let k = {};
    try { k = JSON.parse(key); } catch { return []; }
    const adapter = Array.isArray(k?.adapter) ? k.adapter : [];
    const [vendor, architecture, device, description] = adapter.map(word);
    const name = vendor === "limits" ? "Unknown GPU"
      : [vendor, device || description || architecture].filter(Boolean).map(capital).join(" ") || "A GPU";
    const points = Array.isArray(entry?.points) ? entry.points.filter((/** @type {any} */ p) =>
      typeof p?.walkers === "number") : [];
    if (!points.length) return [];
    const walkers = [...new Set(points.map((/** @type {any} */ p) => p.walkers))].sort((a, b) => a - b);
    const counts = walkers.length === 1 ? `${walkers[0]} walkers`
      : `${walkers[0]} to ${walkers.at(-1)} walkers for ${points.length} gene sizes`;
    const times = points.map((/** @type {any} */ p) => Date.parse(word(p.time))).filter(Number.isFinite);
    const when = times.length ? `, measured ${day(Math.max(...times))}` : "";
    const release = k.hifuku ? `, Hifuku ${word(k.hifuku)}` : "";
    return [`${name}: ${counts}${when}${release}`];
  });
}

/**
 * @typedef {"granted"|"unknown"|"declined"} Consent
 *   granted: saved items are written; unknown: not asked, or asked and not
 *   answered; declined: the reader chose Not now in this visit.
 */

/**
 * A store of the page's settings over a Storage, or over none.
 * @param {Storage|null} storage
 * @param {{onAsk?: () => void, onChange?: () => void}} [hooks]
 *   onAsk hears the first setting that would be saved without consent, once
 *   in each visit; onChange hears every change of a setting or of consent.
 */
export function createSettings(storage, { onAsk = () => {}, onChange = () => {} } = {}) {
  /** @type {Map<string, string>} the settings of this visit that are not written */
  const held = new Map();
  /** @param {string} key */
  const stored = (key) => {
    try { return storage?.getItem(key) ?? null; } catch { return null; }
  };
  /**
   * Write an item; false when there is no storage, or it is full or blocked.
   * @param {string} key @param {string} value
   */
  const write = (key, value) => {
    if (!storage) return false;
    try { storage.setItem(key, value); return true; } catch { return false; }
  };
  /** @param {string} key */
  const remove = (key) => {
    try { storage?.removeItem(key); } catch { /* nothing to remove */ }
  };
  /** @type {Consent} */
  let consent = stored(CONSENT_KEY) === "granted" ? "granted"
    : Object.keys(ITEMS).some((key) => stored(key) !== null) ? "granted" : "unknown";
  // Items saved before the page asked count as consent, which is then saved.
  if (consent === "granted" && stored(CONSENT_KEY) !== "granted") write(CONSENT_KEY, "granted");
  let asked = false;

  const api = {
    /** The reader's consent. */
    consent: () => consent,
    /** @param {string} key */
    get: (key) => held.get(key) ?? stored(key),
    /**
     * Set a setting: written at once with consent, else held for the visit,
     * and the first such setting of the visit asks for consent.
     * @param {string} key @param {string} value
     */
    set(key, value) {
      // A setting that cannot be written is held for the visit.
      if (consent === "granted") {
        if (write(key, value)) held.delete(key);
        else held.set(key, value);
      } else {
        held.set(key, value);
        if (consent === "unknown" && !asked) {
          asked = true;
          onAsk();
        }
      }
      onChange();
    },
    /** Remove a setting, saved or held. @param {string} key */
    clear(key) {
      held.delete(key);
      remove(key);
      onChange();
    },
    /** Agree to save: write the consent and every setting held in this visit. */
    grant() {
      consent = "granted";
      write(CONSENT_KEY, "granted");
      for (const [key, value] of [...held]) if (write(key, value)) held.delete(key);
      onChange();
    },
    /** Not now: hold the settings for this visit, and do not ask again in it. */
    decline() {
      consent = "declined";
      onChange();
    },
    /**
     * Remove every saved setting and the consent, and stop saving: the
     * settings of this visit stay, held, and the page does not ask again in
     * this visit.
     */
    clearAll() {
      for (const key of [...Object.keys(ITEMS), CONSENT_KEY]) remove(key);
      held.clear();
      consent = "declined";
      onChange();
    },
    /** The settings there are, saved or held, as [key, name, saved]. */
    items: () => Object.entries(ITEMS).filter(([key]) => api.get(key) !== null)
      .map(([key, name]) => /** @type {[string, string, boolean]} */ ([key, name, !held.has(key) && stored(key) !== null])),
    /** A Storage for a module that keeps its own item, such as the walker probe, through this store. */
    storage: /** @type {Storage} */ (/** @type {unknown} */ ({
      getItem: (/** @type {string} */ key) => api.get(key),
      setItem: (/** @type {string} */ key, /** @type {string} */ value) => api.set(key, String(value)),
      removeItem: (/** @type {string} */ key) => api.clear(key),
    })),
  };
  return api;
}
