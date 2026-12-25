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

  /** @param {string} key */
  traceOf(key) {
    return this.traces.get(key);
  }

  /** @param {string} key */
  treeOf(key) {
    return this.trees.get(key);
  }
}
