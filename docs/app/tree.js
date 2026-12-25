// The spanning-tree region of the application page.  It finds the minimum
// spanning tree of the elites by their tree distances in a worker
// (mst-worker.js), at each checkpoint and at a pause or the end of a leg, and
// draws it on the chart as its links.  A request made while the worker is busy
// waits, and a newer one replaces it, so the tree shown is at most one request
// behind the run.
//
// On a quartet chart, the tree is of the elites' quartet distances on the
// cloud sample.  A second worker reads the elites' quartet columns (mst.js,
// quartetTreeInputs), the GPU finds the distance of every pair from them
// (gpu/pairs.js), and the first worker finds the tree.  The GPU runs the
// survey, so the page finds this tree at a pause and at the end of a leg, not
// at each checkpoint.  The diagnostics show the pairs done, with a Stop button
// that leaves the survey paused.
//
// The page statechart (lifecycle.js) asks for a tree (askTree) and stops it
// (stopTree).  Each request holds the leg of the page state and the address of
// the survey shown.  A tree draws only while the page shows the survey of its
// leg at its address.  A tree of a leg whose survey the store keeps changes the
// kept entry at its address when the entry has the leg of the request, and
// does not draw.
import { isLive } from "./lifecycle.js";
import { MST_NEXT_PAUSE, MST_STOPPED, pairProgressText } from "./diagnostics.js";
import { DeviceLost } from "./gpu/pairs.js";
import { addressKey } from "./store.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").MstLine} MstLine */
/** @typedef {import("./lifecycle.js").PageState} PageState */
/** @typedef {import("./lifecycle.js").PageEvent} PageEvent */
/**
 * A request for a tree: the leg of the page state, the address of the survey
 * shown, the variation count of the elites, and the taxa that the quartet
 * sample left out.
 * @typedef {{leg: number, address: Address, iters: number, leftOut: number}} Asked
 */
/**
 * A worker as the tree region uses it.
 * @typedef {{postMessage(message: any, transfer?: Transferable[]): void, terminate(): void,
 *   onmessage: ((event: {data: any}) => void)|null, onerror: ((event: {message: string}) => void)|null}} TreeWorker
 */
/**
 * What the tree region uses.  worker makes a worker of mst-worker.js.
 * pairSquaredDistances finds the squared quartet distances of the elites'
 * pairs on the device of the page (gpu/pairs.js).  chart is the model of the
 * chart widget, with its links and its geometry.  diagnostics shows the line
 * of the tree and its Stop button.  store holds the kept surveys.  page gives
 * the page state and its dispatch.  framework gives the framework shown.
 * quartet gives the quartet fields, the global index and the placement
 * vertices of the gene shown.  elites gives the variation count and the tree
 * of a niche's elite, at a checkpoint or at a stop (a pause or the end of a
 * leg).  lost tells the reader that the device was lost, with its message.
 * @typedef {{worker(): TreeWorker,
 *   pairSquaredDistances(columns: any, quartet: any,
 *     options: {signal: AbortSignal, progress: (done: number, total: number) => void}): Promise<Float64Array>,
 *   chart: {get(name: string): any, set(name: string, value: any): void},
 *   diagnostics: {setMst(factor: number, elites: number, iters: number, leftOut?: number): void,
 *     setMstNote(text: string): void, offerMstStop(stop: (() => void)|null): void},
 *   store: import("./store.js").SurveyStore,
 *   page(): {readonly state: PageState, dispatch(event: PageEvent): void},
 *   framework(): any, quartet(): {quartet: any, globalIndex: any, vertices: any},
 *   elites(at: "checkpoint"|"stop"): {iters: number, treeOf: (key: string) => string|undefined},
 *   lost(message: string): void}} TreeDeps
 */

/**
 * Make the tree region.  runners holds the runners of the effects askTree
 * and stopTree.  The other members let the view set the places of the
 * elites, show a kept tree, go on with a survey and clear the tree.
 * @param {TreeDeps} deps
 */
export function createTree(deps) {
  const { chart, diagnostics, store } = deps;
  /** @type {TreeWorker|null} */
  let worker = null;
  let busy = false;
  /** The message that waits for the worker.  @type {any} */
  let waiting = null;
  /** The request of each message, by its id.  @type {Map<number, Asked>} */
  const asked = new Map();
  let lastId = 0;
  /** The quartet pair distances that run, and their request, or null.  @type {{control: AbortController, request: Asked}|null} */
  let pairs = null;
  /** The place (l1, l2) of each filled niche's elite at the last checkpoint.  @type {Map<string, number[]>} */
  let places = new Map();
  /** The line of the tree in the diagnostics, as the chart view keeps it.  @type {MstLine} */
  let line = { note: "none" };

  /**
   * Show the line of the tree in the diagnostics, and keep it for the chart
   * view.
   * @param {MstLine} shown
   */
  function show(shown) {
    line = shown;
    if ("note" in shown) diagnostics.setMstNote(shown.note);
    else diagnostics.setMst(shown.factor, shown.elites, shown.iters, shown.leftOut);
  }

  /**
   * Whether the page shows the survey of a request: the leg of the page
   * state and the address shown are those of the request.  A live survey
   * shows until its leg ends.  A kept survey shows while the page goes to no
   * other address.
   * @param {Asked} request
   */
  function shows(request) {
    const state = deps.page().state;
    return state.leg === request.leg && state.shown !== null &&
      addressKey(state.shown) === addressKey(request.address) && (isLive(state) || state.target === null);
  }

  /**
   * Change the chart view of the kept entry of a request: the entry at its
   * address, when the entry has the leg of the request.  A live entry keeps
   * its chart view when the page keeps it.
   * @param {Asked} request
   * @param {{links?: Int32Array, mst: MstLine}} change
   */
  function keepIn(request, change) {
    const entry = store.get(request.address);
    if (!entry || entry.leg !== request.leg || entry.state === "running" || !entry.view) return;
    store.put({ ...entry, view: { ...entry.view, ...change } });
  }

  /**
   * Give a tree or its failure to the survey of its request.  The page draws
   * it while it shows that survey, and the store keeps it in the kept entry
   * of the request.  A tree that draws sends TREE with the leg of the
   * request, also when the chart or the store throws.
   * @param {Asked} request @param {Int32Array} links @param {MstLine} shown
   * @param {boolean} tree  whether the worker found a tree
   */
  function settle(request, links, shown, tree) {
    const drawn = shows(request);
    try {
      if (drawn) {
        chart.set("links", links);
        show(shown);
      }
      keepIn(request, { links, mst: shown });
    } finally {
      if (drawn && tree) deps.page().dispatch({ type: "TREE", leg: request.leg });
    }
  }

  /** @param {any} message */
  function post(message) {
    if (busy) {
      if (waiting) asked.delete(waiting.id);
      waiting = message;
      return;
    }
    busy = true;
    worker ??= start();
    worker.postMessage(message, message.d2 ? [message.d2.buffer, message.xy.buffer] : []);
  }

  /** Start the worker of the tree. */
  function start() {
    const w = deps.worker();
    w.onmessage = (event) => {
      busy = false;
      const { id, links, extension, elites, error } = event.data;
      const request = asked.get(id);
      asked.delete(id);
      if (request && error) {
        if (shows(request)) console.warn(`minimum spanning tree: ${error}`);
        settle(request, new Int32Array(0), { note: `none: ${error}` }, true);
      } else if (request) {
        if (shows(request)) {
          console.log(`minimum spanning tree: ${elites} elites at ${request.iters} variations, extension ${extension}`);
        }
        settle(request, links, { factor: extension, elites, iters: request.iters, leftOut: request.leftOut }, true);
      }
      if (waiting) {
        const next = waiting;
        waiting = null;
        post(next);
      }
    };
    w.onerror = (event) => {
      console.warn(`minimum spanning tree worker: ${event.message}`);
      busy = false;
      worker = null;
      w.terminate();
      chart.set("links", new Int32Array(0));
      show({ note: `none: the worker of the minimum spanning tree failed (${event.message})` });
    };
    return w;
  }

  /**
   * Post a request to the worker.
   * @param {Asked} request @param {any} message
   */
  function send(request, message) {
    const id = ++lastId;
    asked.set(id, request);
    post({ id, ...message });
  }

  /**
   * Find the quartet distances of the elites' pairs on the GPU, then ask the
   * worker for their minimum spanning tree.  The elites are placed on the
   * plane of the anchor distances on the gene's placement taxa.  Elites that
   * share too few taxa for the quartet distance get the reason in place of
   * the tree.
   * @param {Asked} request
   * @param {import("./mst.js").Elite[]} elites
   */
  async function quartetTree(request, elites) {
    pairs?.control.abort();
    const control = new AbortController();
    const mine = { control, request };
    pairs = mine;
    // While the columns and the pair distances run, the tree's line offers
    // a Stop, which leaves the survey paused.
    diagnostics.offerMstStop(() => deps.page().dispatch({ type: "STOP_TREE" }));
    const goesOn = () => shows(request) && !control.signal.aborted;
    try {
      const { quartet, globalIndex, vertices } = deps.quartet();
      show({ note: `reading the quartet columns of ${elites.length.toLocaleString("en-US")} elites` });
      const read = performance.now();
      const inputs = await columnsAside({ elites, quartet, globalIndex, vertices }, control.signal);
      if (!goesOn()) return;
      const n = inputs.elites.length;
      show({ note: pairProgressText(0, (n * (n - 1)) / 2) });
      const started = performance.now();
      console.log(`quartet columns: ${n} elites in ${((started - read) / 1000).toFixed(2)} s`);
      const d2 = await deps.pairSquaredDistances(inputs.columns, quartet, { signal: control.signal,
        progress: (done, total) => { if (goesOn()) show({ note: pairProgressText(done, total) }); } });
      // A stop that comes after the last submit leaves a full result, which
      // is no longer the result of the elites shown.
      if (!goesOn()) return;
      console.log(`quartet pair distances: ${d2.length} pairs of ${n} elites on ` +
                  `${inputs.columns.top.length / Math.max(n, 1)} quartets in ` +
                  `${((performance.now() - started) / 1000).toFixed(2)} s`);
      send({ ...request, leftOut: inputs.leftOut },
        { elites: inputs.elites.map((/** @type {{key: string}} */ e) => ({ key: e.key })), d2, xy: inputs.xy });
    } catch (error) {
      // A stop has said so (stop), and a new survey or address has cleared the tree.
      if (!goesOn()) return;
      const message = error instanceof Error ? error.message : String(error);
      console.warn(`minimum spanning tree: ${message}`);
      settle(request, new Int32Array(0), { note: `none: ${message}` }, false);
      if (error instanceof DeviceLost) deps.lost(message);
    } finally {
      // A newer request offers its own Stop.
      if (pairs === mine || pairs === null) diagnostics.offerMstStop(null);
      if (pairs === mine) pairs = null;
    }
  }

  /**
   * The inputs of the quartet pair distances (mst.js, quartetTreeInputs),
   * read in a worker of their own (mst-worker.js).  A stop ends the worker,
   * and the call rejects with an AbortError.
   * @param {any} request  the elites, the quartet fields, the global index and the vertices
   * @param {AbortSignal} signal
   * @returns {Promise<ReturnType<typeof import("./mst.js").quartetTreeInputs>>}
   */
  function columnsAside(request, signal) {
    return new Promise((resolve, reject) => {
      const w = deps.worker();
      const stop = () => {
        w.terminate();
        reject(new DOMException("the quartet columns of the elites stopped", "AbortError"));
      };
      signal.addEventListener("abort", stop, { once: true });
      w.onmessage = ({ data }) => {
        signal.removeEventListener("abort", stop);
        w.terminate();
        if (data.error !== undefined) reject(new Error(data.error));
        else resolve(data.inputs);
      };
      w.onerror = (event) => {
        signal.removeEventListener("abort", stop);
        w.terminate();
        reject(new Error(`the worker of the quartet columns failed: ${event.message}`));
      };
      w.postMessage({ id: 0, ...request });
    });
  }

  /**
   * Stop the quartet columns at once and the pair distances that the GPU
   * finds at their next submit, and give the line of a stopped tree to the
   * survey of their request.  The page shows that survey until the stop, and
   * the kept entry of the request gets the line too.
   */
  function stop() {
    if (!pairs) return;
    const { control, request } = pairs;
    control.abort();
    pairs = null;
    diagnostics.offerMstStop(null);
    show({ note: MST_STOPPED });
    keepIn(request, { mst: { note: MST_STOPPED } });
  }

  /** @type {Pick<import("./page.js").Runners, "askTree"|"stopTree">} */
  const runners = {
    // Ask for the tree of the elites at their last places, for the leg of
    // the effect and the address shown.  A quartet survey asks only at a
    // stop.  The go to another address stops the quartet pair distances, so
    // a quartet leg that ends while the page leaves its survey does not
    // start them.  Its line reads stopped, and the kept entry gets that line.
    askTree: (effect) => {
      const state = deps.page().state;
      const framework = deps.framework();
      const { iters, treeOf } = deps.elites(effect.at);
      const elites = [...places].map(([key, place]) => ({ key, place, newick: treeOf(key) })).filter((e) => e.newick);
      if (elites.length < 2 || !framework || state.shown === null) return;
      /** @type {Asked} */
      const request = { leg: effect.leg, address: state.shown, iters, leftOut: 0 };
      if (framework.metric === "quartet") {
        if (effect.at === "stop" && state.target !== null) show({ note: MST_STOPPED });
        else if (effect.at === "stop") void quartetTree(request, /** @type {any} */ (elites));
        return;
      }
      send(request, { elites, w: framework.metric_w, vertices: chart.get("geometry").vertices });
    },
    stopTree: () => stop(),
  };

  return {
    runners,
    /**
     * Set the places of the elites at a checkpoint, or of a kept survey.
     * @param {Map<string, number[]>} placed
     */
    place(placed) { places = placed; },
    /** The places of the elites at the last checkpoint. */
    get places() { return places; },
    /** The line of the tree in the diagnostics. */
    get line() { return line; },
    show,
    /**
     * A quartet survey goes on (Resume, Continue): stop the tree of its last
     * pause, clear it, and forget each tree of the live leg that the worker
     * has not given yet, so that a tree of the elites before does not draw.
     * The next pause finds the tree again.
     */
    goOn() {
      stop();
      if (deps.framework()?.metric !== "quartet") return;
      const leg = deps.page().state.leg;
      for (const [id, request] of asked) if (request.leg === leg) asked.delete(id);
      chart.set("links", new Int32Array(0));
      show({ note: MST_NEXT_PAUSE });
    },
    /** Forget the tree of the last survey: the pairs stop, and the places, the links and the line clear. */
    clear() {
      pairs?.control.abort();
      pairs = null;
      diagnostics.offerMstStop(null);
      places = new Map();
      chart.set("links", new Int32Array(0));
      show({ factor: NaN, elites: 0, iters: 0, leftOut: 0 });
    },
  };
}
