// The data sets the page holds and the surveys made on them.  A survey is
// kept under its address (data set, metric, gene, chart), so that a return to
// an address shows the survey that was made there and nothing else.  This
// module has no DOM and no GPU code.
import { canonicalDigest } from "./digest.js";
import { stemOf } from "./build.js";

/** @typedef {"branch_score"|"quartet"} Metric */
/** @typedef {{dataset: string, metric: Metric, gene: string, chart: string}} Address */
/** @typedef {{name: string, bytes: Uint8Array}} NamedBytes */
/** @typedef {{id: string, key: string, name: string, files: NamedBytes[]}} Dataset */
/**
 * The line of the minimum spanning tree in the diagnostics: its extension
 * factor with the elites, the variations and the taxa left out, or a note.
 * @typedef {{factor: number, elites: number, iters: number, leftOut: number}|{note: string}} MstLine
 */
/**
 * A survey that the store keeps at its address.  leg is the id of the leg
 * of the page state (lifecycle.js) that made the entry.
 * @typedef {{address: Address, frameworkDigest: string, framework: any, task: any|null,
 *   result: import("./driver.js").SurveyResult|null,
 *   session: import("./session.js").Session,
 *   view: {cells: Int32Array, values: Float32Array, places: Float32Array,
 *     lastPlaces: Map<string, number[]>, links: Int32Array, mst: MstLine}|null,
 *   saved: import("./backend.js").SavedState|null,
 *   state: import("./controls.js").RunState, readOnly: string|null,
 *   runSettings: import("./driver.js").RunSettings, raise: number,
 *   seedUsed: number|null, fit: any, leg: number}} SurveyEntry
 */

/**
 * The entry of a new survey when it starts at an address: running, with the
 * framework shown and the page's session, which the run then fills.  It has
 * no task, result, view, saved state, seed or walker fit yet.  It holds a
 * copy of the run settings, and the id of the leg that starts it.
 * @param {{address: Address, framework: any, session: import("./session.js").Session,
 *   runSettings: import("./driver.js").RunSettings, raise: number, leg: number}} start
 * @returns {SurveyEntry}
 */
export function newSurveyEntry({ address, framework, session, runSettings, raise, leg }) {
  return { address, frameworkDigest: framework.framework_digest, framework, task: null, result: null, session,
    view: null, saved: null, state: "running", readOnly: null, runSettings: { ...runSettings }, raise,
    seedUsed: null, fit: null, leg };
}

/**
 * The live entry of a leg that goes live at an address, by the goLive
 * effect of the page state (lifecycle.js).  When onKept is true, the leg
 * goes on in the kept entry at the address, with the session of the start.
 * A Restart clears the result and the view of the kept entry, and a reopen
 * keeps them.  The entry is then running, with no saved state, and it is
 * not read-only.  When onKept is false, or the store holds no entry at the
 * address, the entry of a new survey (newSurveyEntry) is the live entry.
 * The live entry has the leg of the effect.
 * @param {{onKept: boolean, restart: boolean, leg: number}} effect
 * @param {SurveyEntry|undefined} kept  the entry at the address
 * @param {Omit<Parameters<typeof newSurveyEntry>[0], "leg">} start  the start of a new survey
 * @returns {SurveyEntry}
 */
export function liveEntry(effect, kept, start) {
  if (!effect.onKept || !kept) return newSurveyEntry({ ...start, leg: effect.leg });
  return { ...kept, session: start.session, saved: null, state: "running", readOnly: null, leg: effect.leg,
    ...(effect.restart ? { result: null, view: null } : {}) };
}

/** @type {Record<Metric, string>} */
export const METRIC_LABELS = { branch_score: "Branch score", quartet: "Quartet" };
/**
 * The metric that the Metric selector shows when the page opens.  The
 * command line has the same default (hifuku.constants.DEFAULT_METRIC).
 * @type {Metric}
 */
export const DEFAULT_METRIC = "quartet";

/**
 * The key of a data set in the names of downloads: the key of an example,
 * or "alignments-" and the first eight digits of the id for the reader's
 * own alignments.
 * @param {Dataset} d
 * @returns {string}
 */
export function datasetKeyOf(d) {
  return d.key || `alignments-${d.id.slice(0, 8)}`;
}

/**
 * The key of an address, to find its survey.
 * @param {Address} a
 */
export function addressKey(a) {
  return JSON.stringify([a.dataset, a.metric, a.gene, a.chart]);
}

/**
 * The digest of the base framework that a chart framework was made from.
 * withChart gives the base itself for the base's own chart, and otherwise a
 * framework that holds the base.  The chart framework's own digest includes
 * its charts, so it differs from the base digest when a chart is added.
 * @param {any} framework  a base framework, or a chart framework of withChart
 * @returns {string}
 */
export function baseDigestOf(framework) {
  return (framework.base ?? framework).framework_digest;
}

/**
 * Why a kept survey cannot show at an address here, or null when it can.
 * A survey shows only under its own data set, metric and base framework.
 * The base framework is compared by its digest (baseDigestOf), which the
 * store holds, so that the check needs no chart search.  The reason names
 * the first of these that differs, in that order, and its two values.
 * @param {SurveyEntry} entry
 * @param {{dataset: string, metric: Metric, baseDigest: string}} here
 *   the address's data set and metric, and the digest of the base framework
 *   that the store holds for them
 * @returns {string|null}
 */
export function attachRefusal(entry, here) {
  const { dataset, metric } = entry.address;
  if (dataset !== here.dataset) {
    return `This survey was made on the data set ${dataset}, and this address is on the data set ${here.dataset}.`;
  }
  if (metric !== here.metric) {
    return `This survey was made with the metric ${METRIC_LABELS[metric]}, and this address uses the metric `
      + `${METRIC_LABELS[here.metric]}.`;
  }
  const made = baseDigestOf(entry.framework);
  if (made !== here.baseDigest) {
    return `This survey was made on the base framework digest ${made}, and this address has the base `
      + `framework digest ${here.baseDigest}.`;
  }
  return null;
}

const UTF8 = new TextEncoder();

/**
 * The identity of a data set: the digest of the stems of its files and their
 * bytes, in the order of the stems by code unit.  The order of the files, their
 * extensions and their folders do not change it.
 * @param {NamedBytes[]} files
 * @returns {Promise<string>}
 */
export async function datasetId(files) {
  if (files.length === 0) throw new Error("a data set needs at least one alignment file");
  /** @type {Map<string, Uint8Array>} */
  const byStem = new Map();
  for (const f of files) {
    const stem = stemOf(f.name);
    if (!stem) throw new Error(`the file ${f.name} has no name to label its alignment with`);
    if (byStem.has(stem)) throw new Error(`two files would both be labeled ${stem}; rename one`);
    byStem.set(stem, f.bytes);
  }
  /** @type {Uint8Array[]} */
  const parts = [];
  for (const stem of [...byStem.keys()].sort()) {
    parts.push(UTF8.encode(stem), /** @type {Uint8Array} */ (byStem.get(stem)));
  }
  return canonicalDigest("hifuku-web-dataset", parts);
}

export class SurveyStore {
  constructor() {
    /** @type {Map<string, Dataset>} */
    this._datasets = new Map();
    /** @type {Map<string, Promise<any>>} */
    this._building = new Map();
    /** @type {Map<string, any>} */
    this._built = new Map();
    /** @type {Map<string, SurveyEntry>} */
    this._entries = new Map();
  }

  /**
   * Hold a data set.  When the store holds its id already, the held data
   * set is returned.
   * @param {Dataset} d
   * @returns {{dataset: Dataset, added: boolean}}
   */
  addDataset(d) {
    const held = this._datasets.get(d.id);
    if (held) return { dataset: held, added: false };
    this._datasets.set(d.id, d);
    return { dataset: d, added: true };
  }

  /** @param {string} id @returns {Dataset|undefined} */
  dataset(id) {
    return this._datasets.get(id);
  }

  /** The data sets in the order they were opened. @returns {Dataset[]} */
  datasets() {
    return [...this._datasets.values()];
  }

  /**
   * The framework of a data set for a metric.  The build runs once; calls
   * that come while it runs share its promise.  A build that fails is
   * forgotten, so that the next call builds again.
   * @param {string} id @param {Metric} metric @param {() => Promise<any>} build
   * @returns {Promise<any>}
   */
  frameworkOf(id, metric, build) {
    const key = JSON.stringify([id, metric]);
    let promise = this._building.get(key);
    if (!promise) {
      promise = Promise.resolve().then(build).then(
        (framework) => {
          this._built.set(key, framework);
          return framework;
        },
        (error) => {
          this._building.delete(key);
          throw error;
        },
      );
      this._building.set(key, promise);
    }
    return promise;
  }

  /** @param {string} id @param {Metric} metric */
  hasFramework(id, metric) {
    return this._built.has(JSON.stringify([id, metric]));
  }

  /**
   * The base framework of a data set for a metric, when its build has
   * ended, else undefined.
   * @param {string} id @param {Metric} metric
   */
  builtFramework(id, metric) {
    return this._built.get(JSON.stringify([id, metric]));
  }

  /**
   * The resolved frameworks of a data set, one for each metric built.
   * @param {string} id
   * @returns {any[]}
   */
  frameworksOf(id) {
    return (/** @type {Metric[]} */ (Object.keys(METRIC_LABELS)))
      .map((m) => this._built.get(JSON.stringify([id, m])))
      .filter((f) => f !== undefined);
  }

  /**
   * Go to an address.  The base framework of the data set and metric is
   * built when it is not held.  For a kept address, the framework is the
   * entry's and no chart is made; for another address, chart makes the
   * chart framework from the base and the anchors.  An entry that another
   * caller puts at the address while chart runs is not returned: the result
   * has no entry, and the caller gets the entry again before it puts one.
   * @param {Address} address
   * @param {{build: () => Promise<any>, chart: (base: any, anchors: string[]) => Promise<any>}} makers
   * @returns {Promise<{base: any, framework: any, entry: SurveyEntry|undefined}>}
   */
  async visit(address, { build, chart }) {
    const base = await this.frameworkOf(address.dataset, address.metric, build);
    const entry = this.get(address);
    if (entry) return { base, framework: entry.framework, entry };
    const framework = await chart(base, address.chart.split("+"));
    return { base, framework, entry: undefined };
  }

  /** @param {Address} address @returns {SurveyEntry|undefined} */
  get(address) {
    return this._entries.get(addressKey(address));
  }

  /** Keep a survey at its address, in place of one kept there. @param {SurveyEntry} entry */
  put(entry) {
    this._entries.set(addressKey(entry.address), entry);
  }

  /** The surveys in the order they were first kept. @returns {SurveyEntry[]} */
  entries() {
    return [...this._entries.values()];
  }

  /**
   * The data sets in the order opened, each with its surveys in the order made.
   * @returns {{dataset: Dataset, entries: SurveyEntry[]}[]}
   */
  groups() {
    const all = this.entries();
    return this.datasets().map((dataset) => ({
      dataset,
      entries: all.filter((e) => e.address.dataset === dataset.id),
    }));
  }
}

/**
 * The objects that a count has reached.  A Set serves, and so does any
 * object with the same has and add.
 * @typedef {{has: (o: object) => boolean, add: (o: object) => unknown}} Seen
 */

/**
 * A seen set on top of another that it does not change: it holds the
 * objects of base and the objects added to it.  Counts that start from one
 * base thus need no copy of it.
 * @param {Seen} base
 * @returns {Seen}
 */
export function seenOver(base) {
  const added = new Set();
  return { has: (o) => added.has(o) || base.has(o), add: (o) => added.add(o) };
}

/**
 * The size of a value in bytes, as the page counts it: a typed array or an
 * ArrayBuffer by its byte length, a string as 2 bytes for each code unit, a
 * number or a bigint as 8, a boolean as 4, and an array, plain object, Map
 * or Set as the sum of its keys and values.  A typed array is counted by the
 * whole buffer it views, so views on one buffer count that buffer once.  An
 * object that is reached twice is counted once.  Calls that share one seen
 * set count an object once between them.
 * @param {any} value
 * @param {Seen} [seen]
 * @returns {number}
 */
export function sizeOf(value, seen = new Set()) {
  switch (typeof value) {
    case "string":
      return 2 * value.length;
    case "number":
    case "bigint":
      return 8;
    case "boolean":
      return 4;
    case "object":
      break;
    default:
      return 0;
  }
  if (value === null || seen.has(value)) return 0;
  seen.add(value);
  if (ArrayBuffer.isView(value)) {
    const buffer = value.buffer;
    if (seen.has(buffer)) return 0;
    seen.add(buffer);
    return buffer.byteLength;
  }
  if (value instanceof ArrayBuffer
    || (typeof SharedArrayBuffer !== "undefined" && value instanceof SharedArrayBuffer)) return value.byteLength;
  let n = 0;
  if (value instanceof Map) {
    for (const [k, v] of value) n += sizeOf(k, seen) + sizeOf(v, seen);
  } else if (value instanceof Set) {
    for (const v of value) n += sizeOf(v, seen);
  } else if (Array.isArray(value)) {
    for (const v of value) n += sizeOf(v, seen);
  } else {
    for (const [k, v] of Object.entries(value)) n += sizeOf(k, seen) + sizeOf(v, seen);
  }
  return n;
}

/**
 * The bytes a survey holds: its output, its history (the traces, the history
 * of each niche, and the trees), its saved device state, and its charts (its
 * chart framework and task).  The parts are counted against one seen set, so
 * an object that two parts share counts once.  A caller that has counted the
 * data set's base framework in the same seen set gets the charts without the
 * base framework.  measure counts each part; it is sizeOf unless a caller
 * gives another.
 * @param {SurveyEntry} e
 * @param {Seen} [seen]
 * @param {typeof sizeOf} [measure]
 */
export function entryBytes(e, seen = new Set(), measure = sizeOf) {
  const output = measure(e.session.output, seen);
  const history = measure([e.session.traces, e.session.history, e.session.trees], seen);
  const saved = measure(e.saved, seen);
  const charts = measure([e.framework, e.task], seen);
  return { output, history, saved, charts, total: output + history + saved + charts };
}

/**
 * The bytes a data set holds: its alignment files, and its frameworks that
 * are built.  The frameworks are counted against the seen set, with measure
 * (sizeOf unless a caller gives another).
 * @param {Dataset} d @param {SurveyStore} store @param {Seen} [seen]
 * @param {typeof sizeOf} [measure]
 */
export function datasetBytes(d, store, seen = new Set(), measure = sizeOf) {
  const alignments = d.files.reduce((n, f) => n + f.bytes.byteLength, 0);
  const frameworks = measure(store.frameworksOf(d.id), seen);
  return { alignments, frameworks, total: alignments + frameworks };
}

/**
 * The bytes the store holds: the input of its data sets, and the output of
 * its surveys.  One seen set covers the whole store, so an object shared
 * between data sets, between surveys, or between a survey and its data set
 * counts once.  The data sets are counted first.
 * @param {SurveyStore} store
 */
export function storeBytes(store) {
  const seen = new Set();
  const input = store.datasets().reduce((n, d) => n + datasetBytes(d, store, seen).total, 0);
  const output = store.entries().reduce((n, e) => n + entryBytes(e, seen).total, 0);
  return { input, output, total: input + output };
}
