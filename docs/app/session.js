// What the page keeps of one run: each niche's trace, the elites' trees, the
// tree of each niche at each checkpoint where its elite changed, and the
// survey to download.  The page resets it whenever the gene or the example
// changes, so that nothing of one run is shown as another's.

export class Session {
  constructor() {
    /** @type {Map<string, {iters: number[], logl: number[]}>} */
    this.traces = new Map();
    /** @type {Map<string, string>} */
    this.trees = new Map();
    /**
     * The tree of each niche from each checkpoint where its elite changed,
     * in the order of the checkpoints.
     * @type {Map<string, {iters: number[], newick: string[]}>}
     */
    this.history = new Map();
    /** @type {object|null} */
    this.output = null;
  }

  /**
   * A copy of the session that shares no array or map with it, so that a
   * run that goes on in the copy leaves this session as it was.
   * @returns {Session}
   */
  copy() {
    const c = new Session();
    c.traces = new Map([...this.traces].map(([k, t]) => [k, { iters: [...t.iters], logl: [...t.logl] }]));
    c.trees = new Map(this.trees);
    c.history = new Map([...this.history].map(([k, h]) => [k, { iters: [...h.iters], newick: [...h.newick] }]));
    c.output = this.output;
    return c;
  }

  /** Forget the run. */
  reset() {
    this.traces = new Map();
    this.trees = new Map();
    this.history = new Map();
    this.output = null;
  }

  /**
   * The niches whose value at a checkpoint is not the last value of their
   * trace: the niches filled since the last checkpoint, and those whose
   * elite improved.  Call it before recordCheckpoint.
   * @param {Map<string, number>} values  niche key "i,j" -> log-likelihood
   * @returns {string[]}
   */
  changed(values) {
    return [...values].filter(([key, v]) => this.traces.get(key)?.logl.at(-1) !== v).map(([key]) => key);
  }

  /**
   * Keep the trees of some niches at a checkpoint.
   * @param {number} iters
   * @param {Map<string, string>} trees  niche key -> Newick
   */
  recordTrees(iters, trees) {
    for (const [key, newick] of trees) {
      const h = this.history.get(key) ?? { iters: [], newick: [] };
      h.iters.push(iters);
      h.newick.push(newick);
      this.history.set(key, h);
    }
  }

  /**
   * The tree of a niche at a checkpoint: the last one kept at or before it,
   * or undefined.
   * @param {string} key
   * @param {number} iters
   */
  treeAt(key, iters) {
    const h = this.history.get(key);
    if (!h) return undefined;
    let found;
    for (let k = 0; k < h.iters.length && h.iters[k] <= iters; k++) found = h.newick[k];
    return found;
  }

  /**
   * Add a checkpoint's value of every filled niche to its trace.
   * @param {number} iters
   * @param {Map<string, number>} values  niche key "i,j" -> log-likelihood
   */
  recordCheckpoint(iters, values) {
    for (const [key, v] of values) {
      const t = this.traces.get(key) ?? { iters: [], logl: [] };
      t.iters.push(iters);
      t.logl.push(v);
      this.traces.set(key, t);
    }
  }

  /**
   * Keep the trees of the finished run, and the survey to download.
   * @param {{i: number, j: number, newick: string|null}[]} elites
   * @param {object|null} output
   */
  finish(elites, output) {
    for (const e of elites) if (e.newick) this.trees.set(`${e.i},${e.j}`, e.newick);
    this.output = output;
  }

  /**
   * Add a checkpoint that readCheckpoint read: the value of every filled
   * niche to its trace, and the trees of the niches that changed.
   * @param {number} iters
   * @param {{byKey: Map<string, number>, trees: Map<string, string>|null}} read
   */
  recordRead(iters, read) {
    this.recordCheckpoint(iters, read.byKey);
    if (read.trees) this.recordTrees(iters, read.trees);
  }

  /** @param {string} key */
  traceOf(key) {
    return this.traces.get(key);
  }

  /** @param {string} key */
  treeOf(key) {
    return this.trees.get(key);
  }
}

/**
 * The filled niches of a checkpoint map, as the simplex widget's fields,
 * and each niche's value by key.
 * @param {{r0: number, c0: number, rows: number, cols: number, values: Float64Array}} map
 * @param {number} nOff
 */
export function cellsOf(map, nOff) {
  /** @type {number[]} */
  const ij = [];
  /** @type {Map<string, number>} */
  const byKey = new Map();
  for (let r = 0; r < map.rows; r++) {
    for (let c = 0; c < map.cols; c++) {
      const v = map.values[r * map.cols + c];
      if (Number.isNaN(v)) continue;
      const i = map.r0 + r - nOff, j = map.c0 + c - nOff;
      ij.push(i, j);
      byKey.set(`${i},${j}`, v);
    }
  }
  return { cells: Int32Array.from(ij), values: Float32Array.from(byKey.values()), byKey };
}

/**
 * Read a checkpoint for a session: the filled niches of its map (cellsOf),
 * and the trees of the niches whose elite changed since the session's last
 * checkpoint.  readTrees reads the trees of some niches from the device; it
 * is not called when no niche changed.  The session does not change, so a
 * caller can drop the read; Session.recordRead adds it.
 * @param {Session} session
 * @param {{r0: number, c0: number, rows: number, cols: number, values: Float64Array}} map
 * @param {number} nOff
 * @param {(keys: string[]) => Promise<Map<string, string>>} readTrees
 */
export async function readCheckpoint(session, map, nOff, readTrees) {
  const mapped = cellsOf(map, nOff);
  const changed = session.changed(mapped.byKey);
  const trees = changed.length ? await readTrees(changed) : null;
  return { ...mapped, trees };
}
