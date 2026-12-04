// What the page keeps of one run: each niche's trace, the elites' trees, and
// the survey to download.  The page resets it whenever the gene or the
// example changes, so that nothing of one run is shown as another's.

export class Session {
  constructor() {
    /** @type {Map<string, {iters: number[], logl: number[]}>} */
    this.traces = new Map();
    /** @type {Map<string, string>} */
    this.trees = new Map();
    /** @type {object|null} */
    this.output = null;
  }

  /** Forget the run. */
  reset() {
    this.traces = new Map();
    this.trees = new Map();
    this.output = null;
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
