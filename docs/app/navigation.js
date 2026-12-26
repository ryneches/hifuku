// The navigation of the application page.  It runs the effects of the page
// statechart (lifecycle.js) that move the page between addresses and data
// sets: it builds the base framework of a data set and metric, goes to an
// address, shows the survey kept there, shows the address shown before again
// after a failed go, keeps a survey in the store, and loads data files.  It
// holds the data set and the address shown.  It has no DOM and no GPU code:
// the view draws, and the leg runner (runner.js) holds the backend.
import { restoreRefusal } from "./backend.js";
import { METRIC_PHRASES, openedText, wholeAddress } from "./address.js";
import { NoUsableChartError } from "./charts.js";
import { attachRefusal, datasetId, liveEntry, METRIC_LABELS } from "./store.js";
import { addressLabel } from "./surveys.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Metric} Metric */
/** @typedef {import("./store.js").Dataset} Dataset */
/** @typedef {import("./store.js").SurveyEntry} SurveyEntry */
/** @typedef {import("./store.js").NamedBytes} NamedBytes */
/** @typedef {import("./lifecycle.js").PageState} PageState */
/** @typedef {import("./lifecycle.js").PageEvent} PageEvent */
/** @typedef {import("./lifecycle.js").ShownPhase} ShownPhase */
/** @typedef {import("./runner.js").Outcome} Outcome */
/** The kind of a kept survey that the page shows. @typedef {"paused"|"finished"|"ended"|"readonly"} KeptKind */
/**
 * The readout of a failed go.  noChart is the error message when the chart
 * search found no usable chart.
 * @typedef {{text: string, urgent: boolean, noChart?: string}} GoFailure
 */
/**
 * The survey shown, as the view holds it: its framework, its task, its
 * session, its chart view, its run settings, the raise of its budget, its
 * seed and its walker fit.
 * @typedef {{framework: any, task: any|null, session: import("./session.js").Session,
 *   view: SurveyEntry["view"], runSettings: import("./driver.js").RunSettings, raise: number,
 *   seedUsed: number|null, fit: any}} ShownSurvey
 */
/**
 * What the navigation tells the view.  fillSelectors fills the Gene and
 * Chart lists from a base framework, with the address selected.
 * showFramework shows a framework with no survey.  showKept shows a kept
 * survey of a kind as it was left, with its readout.  readout writes the
 * readout, and a screen reader hears it at once when urgent is true.  said
 * gives the text of the readout.  metric selects a metric when it gets one,
 * and gives the metric selected.  memory draws the memory figures.  opened
 * tells that the page holds a data set.  keepOutput makes the download of a
 * survey in its session.  survey gives the survey shown.  freshSurvey makes
 * the view of a new survey.  copySession puts a copy of the session shown in
 * its place.  prep, when given, is the preparation popup: open tells it
 * that a chart search starts, with the note of a quartet chart search that
 * found no usable chart or null; and step gives it each step of the
 * search.  The popup gets the end of the search from the page state.
 * @typedef {{fillSelectors(base: any, address: Address): void, showFramework(framework: any): Promise<void>,
 *   showKept(entry: SurveyEntry, kind: KeptKind): Promise<void>, readout(text: string, urgent?: boolean): void,
 *   said(): string, metric(value?: Metric): Metric, memory(): void, opened(): void,
 *   keepOutput(task: any, result: import("./driver.js").SurveyResult): void, survey(): ShownSurvey,
 *   freshSurvey(): void, copySession(): void, prep?: PrepView}} NavigationView
 */
/**
 * The preparation popup, as the navigation tells it of a chart search.
 * @typedef {{open(note: string|null): void, step(event: import("./charts.js").StepEvent): void}} PrepView
 */
/**
 * What the navigation uses.  buildAside builds the base framework of data
 * files for a metric, and gives each structured step of the search to
 * onStep.  withChart makes the chart framework of a base and its
 * anchors.  defaults gives defaults.json.  example gives the name and the
 * files of an example by its key (examples.js).  takeFiles takes the data
 * files of a reader, or of an example with its key and name, and calls
 * loadFiles for their alignments.  legs gives the outcome of the
 * last leg and of the last save (runner.js).  page gives the page state and
 * its dispatch.  headerHere gives the header of a saved state that this
 * device makes for a kept survey.
 * @typedef {{store: import("./store.js").SurveyStore,
 *   buildAside(files: NamedBytes[], defaults: any, progress: (text: string) => void, metric: Metric,
 *     onStep?: (event: import("./charts.js").StepEvent) => void): Promise<any>,
 *   withChart(base: any, anchors: string[]): Promise<any>, defaults(): Promise<any>,
 *   example(key: string): Promise<import("./examples.js").Example>,
 *   takeFiles(files: NamedBytes[], example?: {key: string, name: string}|null): Promise<void>,
 *   legs: {readonly outcome: Outcome|null, takeLeft(): Outcome|null},
 *   page(): {readonly state: PageState, dispatch(event: PageEvent): void},
 *   headerHere(entry: SurveyEntry, saved: import("./backend.js").SavedState):
 *     import("./backend.js").SavedStateHeader,
 *   view: NavigationView}} NavigationDeps
 */

/** The name of the reader's alignments until their first chart search counts their genes and taxa. */
const READER_NAME = "Your alignments";

/** The phase of the page state for the kind of a kept survey that a go shows. @type {Record<KeptKind, ShownPhase>} */
const SHOWN_PHASE = { paused: "keptPaused", finished: "keptFinished", readonly: "readonly", ended: "ended" };

/** The message of an error. @param {unknown} error */
const messageOf = (error) => (error instanceof Error ? error.message : String(error));

/**
 * The phase in which the page keeps a survey that the reader left: ended
 * with no saved state, else paused or finished by why it stopped.
 * @param {Outcome} left
 * @returns {"paused"|"finished"|"ended"}
 */
const leftKind = (left) => ((left.saved ?? null) === null ? "ended"
  : left.result.stopReason === "paused" ? "paused" : "finished");

/** The sentence of a failed go about the survey that the reader left, by the phase of its keep. */
const KEPT_TEXT = {
  paused: "The survey was saved and paused. Resume goes on with it.",
  finished: "The survey was saved and finished. Continue goes on with it.",
  ended: "The survey was kept as ended. Restart begins it again.",
};

/**
 * The kind of a kept survey: read-only when this device cannot restore it,
 * else paused or finished as it was kept, else ended.
 * @param {SurveyEntry} entry
 * @returns {KeptKind}
 */
function keptKind(entry) {
  if (entry.readOnly !== null) return "readonly";
  return entry.state === "paused" || entry.state === "finished" ? entry.state : "ended";
}

/**
 * Make the navigation.  runners holds the runners of the effects build,
 * show, restore, keep, keepFailed, keepReadonly, goLive and loadData.  Each
 * build and show ends in BUILT and SHOWN, or in BUILD_FAILED or
 * SHOW_FAILED.  Each load ends in DATA_OPENED, also when it fails.  The
 * page calls drawn after each dispatch.
 * @param {NavigationDeps} deps
 */
export function createNavigation(deps) {
  const { store, view } = deps;
  // dataset, shown and built are copies of the address shown of the page
  // state, with the data set and the base framework of that address.  The
  // downloads, the Surveys tool and the selectors read them with no page
  // state.  A go changes them before it sends SHOWN, so they can be ahead of
  // the page state while the page goes to an address.  The controls are off
  // then.
  /** The data set shown, or null. @type {Dataset|null} */
  let dataset = null;
  /** The address shown, or null. @type {Address|null} */
  let shown = null;
  /** The last address shown on each data set, by its id. @type {Map<string, Address>} */
  const lastShown = new Map();
  /** The base framework of the data set and metric shown, with every chart it offers. @type {any} */
  let built = null;
  /** The go to an address that is under way (goTo), or null. @type {Promise<void>|null} */
  let going = null;
  /**
   * The show of the address shown before after a failed go, or of a kept
   * survey that the device refuses, until it ends, or null.  The page state
   * takes a selection while it runs, and a go waits until it ends.
   * @type {Promise<void>|null}
   */
  let restoring = null;
  /**
   * The readout of a go that failed, until the runner of the restore effect
   * writes it after it shows the address shown before.
   * @type {{text: string, urgent: boolean}|null}
   */
  let failure = null;
  /**
   * The note of a quartet chart search that found no usable chart, until
   * the go to the data set under the branch score shows it, or null.
   * @type {string|null}
   */
  let fallback = null;
  /** The callers that wait until the page goes to no address (openedAt). @type {(() => void)[]} */
  const whenGone = [];

  /**
   * Do an action.  An error goes to the readout.
   * @param {() => Promise<void>|void} action
   * @returns {Promise<void>}
   */
  async function act(action) {
    try {
      await action();
    } catch (error) {
      view.readout(`The page could not do that: ${messageOf(error)}`);
    }
  }

  /**
   * Do a show that runs after the page state is free again, and keep it in
   * restoring until it ends, so that a go does not draw before it ends.
   * @param {() => Promise<void>} action
   * @returns {Promise<void>}
   */
  function restore(action) {
    const done = act(action);
    restoring = done;
    void done.then(() => { if (restoring === done) restoring = null; });
    return done;
  }

  /**
   * Tell the page state that a go failed in its build or in its show.  The
   * runner of the restore effect writes the readout of the failure after it
   * shows the address shown before.  With no address shown before, the
   * readout of the failure is written here, and the navigation holds no
   * data set and no address again.  When the page state goes to another
   * address in place of the failed one, the go to that address writes the
   * note of the failure (fallback).
   * @param {GoFailure|null} readout
   */
  function goFailed(readout) {
    // The handoff of the readout to the restore runner works because the
    // dispatch runs that runner before it returns.  goFailed always runs
    // after an await of a go, thus never inside another dispatch, where the
    // runner would wait in the queue.
    const text = readout?.text ?? null;
    failure = readout;
    const page = deps.page();
    const noChart = readout?.noChart ?? null;
    // The page state decides whether the page goes to the branch score.
    fallback = noChart === null ? null : `The quartet metric makes no usable chart of these alignments (${noChart}), ` +
      "so the page shows them with the branch score.";
    const target = page.state.target;
    // The failure event carries the readout's text, which the preparation
    // of the page state keeps for the popup.
    const reason = text === null ? {} : { reason: text };
    page.dispatch(page.state.data === "building" ? { type: "BUILD_FAILED", noChart: noChart !== null, ...reason }
      : { type: "SHOW_FAILED", ...reason });
    if (fallback !== null && page.state.target !== null && page.state.target !== target) {
      failure = null;
      return;
    }
    fallback = null;
    if (page.state.shown === null) {
      shown = null;
      dataset = null;
      built = null;
    }
    if (failure !== null) view.readout(failure.text, failure.urgent);
    failure = null;
  }

  /**
   * Start a go to an address for an effect of the page.  The go that is
   * under way does each step of a go, so another effect of the same go
   * starts nothing.  When the go ends and the page state still goes to an
   * address, the page state gets the failure of the go.
   * @param {Address} address
   */
  function goVia(address) {
    if (going !== null) return;
    /** The readout of the failure of the go, or null.  @type {GoFailure|null} */
    let readout = null;
    going = (async () => {
      try {
        readout = await goTo(address) ?? null;
      } catch (error) {
        readout = { text: `The page could not do that: ${messageOf(error)}`, urgent: false };
      } finally {
        going = null;
        const { target, survey } = deps.page().state;
        if (target !== null && survey !== "leaving" && survey !== "saving") goFailed(readout);
      }
    })();
  }

  /**
   * Go to an address.  The page state has left the survey shown, saved it
   * and kept it at its address before (leave, saveAndRelease and keep).
   * The base framework of the address's data set and metric is built when
   * the store does not hold it, and the address is made whole on it
   * (wholeAddress).  The Gene and Chart lists are filled from the base
   * framework.  The survey kept at the address shows as it was left.  A new
   * address shows an empty chart and Illuminate.  The page state gets BUILT
   * and SHOWN.  When the chart search or the show fails, it gives the
   * readout of the failure, and its caller sends the failure to the page
   * state.  The note of a quartet chart search with no usable chart
   * (fallback) follows the readout of the address shown.
   * @param {Address} address
   * @returns {Promise<GoFailure|undefined>}
   */
  async function goTo(address) {
    const before = shown;
    const page = deps.page();
    // A survey that the reader left was saved for this go.
    const left = deps.legs.takeLeft();
    // The survey left is kept and its device memory is released.
    view.memory();
    // A show of the address shown before that is under way ends first.
    await restoring;
    const target = /** @type {Dataset} */ (store.dataset(address.dataset));
    const metric = address.metric;
    /** Whether a chart search ran for this go: the store runs build only when it holds no base framework. */
    let searched = false;
    const build = async () => {
      searched = true;
      console.log(`chart search: ${target.name}, ${metric}`);
      view.readout(`Choosing the charts of ${target.name} with ${METRIC_PHRASES[metric]}...`);
      view.prep?.open(fallback);
      return deps.buildAside(target.files, await deps.defaults(), (text) => view.readout(text), metric,
        (event) => view.prep?.step(event));
    };
    /**
     * The readout of a failure.  When the reader left a survey for this go,
     * the readout also gives the phase in which the page kept the survey.
     * stay is a sentence that follows the error.
     * @param {string} text @param {unknown} error @param {string} [stay]
     */
    const failed = (text, error, stay = "") => ({
      text: `${text}: ${messageOf(error)}${stay}` + (left ? ` ${KEPT_TEXT[leftKind(left)]}` : ""), urgent: true });
    /** @type {any} */
    let base;
    try {
      base = await store.frameworkOf(target.id, metric, build);
    } catch (error) {
      if (!(error instanceof NoUsableChartError)) return failed("The chart search failed", error);
      // On the data set shown, the page shows the address shown again.  On
      // another data set, the page state goes to the branch score in place
      // of the address, and that go writes the readout.
      const stay = before?.dataset === target.id ? `. The page stays on ${METRIC_PHRASES[before.metric]}.` : "";
      return { ...failed("The chart search failed", error, stay), noChart: error.message };
    }
    // The page state takes BUILT only while it builds the data of the address.
    page.dispatch({ type: "BUILT", address, searched });
    /** @type {ReturnType<typeof wholeAddress>} */
    let whole;
    /** @type {Awaited<ReturnType<import("./store.js").SurveyStore["visit"]>>} */
    let visited;
    try {
      whole = wholeAddress(address, base);
      visited = await store.visit(whole.address, { build, chart: deps.withChart });
    } catch (error) {
      return failed("The page could not show that chart", error);
    }
    const fresh = before?.dataset !== target.id || before?.metric !== metric;
    dataset = target;
    built = base;
    const here = whole.address;
    shown = here;
    lastShown.set(target.id, here);
    // The reader's alignments are named by their genes and taxa once the
    // first chart search has counted them.
    if (!target.key && target.name === READER_NAME) {
      target.name = `${READER_NAME} (${base.pool.labels.length} genes, ${base.pool.taxa.length} taxa)`;
    }
    view.opened();
    view.fillSelectors(base, here);
    // A kept survey shows only under its own data set, metric and base
    // framework.  In its place the address shows as new, on a chart made
    // again.
    const refused = visited.entry ? attachRefusal(visited.entry, { dataset: target.id, metric,
      baseDigest: visited.base.framework_digest }) : null;
    /** @type {ShownPhase} */
    let phase = "none";
    if (visited.entry && refused === null) {
      phase = SHOWN_PHASE[await showKept(visited.entry)];
    } else if (refused !== null) {
      await view.showFramework(await deps.withChart(base, here.chart.split("+")));
      view.readout(`${refused} The page shows this address with no survey. Illuminate starts one.`);
    } else {
      await view.showFramework(visited.framework);
      view.readout(fresh ? openedText(target.name, base, here)
        : `${addressLabel(here)}: no survey yet. Illuminate starts one.`);
    }
    if (whole.replaced !== null) {
      view.readout(`${view.said()} ${whole.replaced} is not usable with ${METRIC_PHRASES[metric]}, so the page ` +
        `shows ${here.gene}.`);
    }
    if (fallback !== null) {
      view.readout(`${view.said()} ${fallback}`);
      fallback = null;
    }
    view.memory();
    page.dispatch({ type: "SHOWN", address: here, phase });
    return undefined;
  }

  /**
   * Show a kept survey as it was left (the view's showKept).  The return
   * computes nothing again: its device state stays on the host until Resume
   * or Continue, and its tree is the one kept.  A survey whose saved state
   * this device cannot restore (restoreRefusal) opens read-only, and the
   * store keeps it read-only with the reason.  It gives the kind of the kept
   * survey.
   * @param {SurveyEntry} entry
   * @returns {Promise<KeptKind>}
   */
  async function showKept(entry) {
    if (entry.saved && entry.readOnly === null) {
      const reason = restoreRefusal(entry.saved.header, deps.headerHere(entry, entry.saved));
      if (reason !== null) {
        entry = { ...entry, state: "readonly", readOnly: reason };
        store.put(entry);
      }
    }
    const kind = keptKind(entry);
    await view.showKept(entry, kind);
    return kind;
  }

  /**
   * Keep a survey that the reader left, or whose leg ended, at the address
   * where it was made: the survey shown, its result and its saved device
   * state.  A survey with a saved state is kept paused or finished, by why
   * it stopped.  One without is kept ended.  When output is true, the
   * download of the survey is made first.
   * @param {Address} address @param {number} leg  the leg that made the survey
   * @param {Outcome} left @param {boolean} output
   */
  function keepLeft(address, leg, left, output) {
    // A run left at a checkpoint ends with no pause, so its download is made here.
    if (output) view.keepOutput(left.task, left.result);
    const saved = left.saved ?? null;
    const state = leftKind(left);
    const s = view.survey();
    store.put({ address, frameworkDigest: s.framework.framework_digest, framework: s.framework, task: s.task,
      result: left.result, session: s.session, view: s.view, saved, state, readOnly: null,
      runSettings: { ...s.runSettings }, raise: s.raise, seedUsed: s.seedUsed, fit: s.fit, leg });
  }

  /**
   * Open data files as a data set: an example's, named by its key, or the
   * reader's (null).  The data set shown, opened again, does not change.
   * When the store holds another data set already, the page goes to it with
   * no chart search, under the selected metric if its charts are built and
   * else under a metric whose charts are.  Otherwise the data set goes in
   * the store, and the page goes to it under the selected metric.
   * @param {NamedBytes[]} files @param {string|null} key
   * @param {string} [name]  the name of an example
   */
  async function loadFiles(files, key, name = key ?? READER_NAME) {
    view.readout("Loading...");
    const id = await datasetId(files);
    const metric = view.metric();
    const held = store.dataset(id);
    // The data set shown, opened again, stays as it is, and a run goes on.
    if (held && id === dataset?.id) {
      view.readout(`${held.name}: the page holds these alignments already, and they are open.`);
      return;
    }
    const builtFor = /** @type {Metric[]} */ (Object.keys(METRIC_LABELS)).filter((m) => store.hasFramework(id, m));
    if (held && builtFor.length) {
      const last = lastShown.get(id);
      await openedAt({ dataset: id, metric: builtFor.includes(metric) ? metric : builtFor[0],
                       gene: last?.gene ?? "", chart: last?.chart ?? "" });
      if (shown?.dataset === id) {
        view.readout(`${held.name}: the page holds these alignments already, and shows them with no ` +
          `new chart search. ${view.said()}`);
      }
      return;
    }
    store.addDataset({ id, key: key ?? "", name: key ? name : READER_NAME, files });
    view.memory();
    await openedAt({ dataset: id, metric, gene: "", chart: "" });
  }

  /**
   * Load an example: its files, with their names in the manifest, go
   * through the intake of a reader's files (takeFiles), as one data set.
   * When the page cannot get the files, the readout says so, and the load
   * ends with no data set.
   * @param {string} key
   */
  async function loadExample(key) {
    view.readout("Loading...");
    /** @type {import("./examples.js").Example} */
    let example;
    try {
      example = await deps.example(key);
    } catch (error) {
      view.readout(`The page could not open the example: ${messageOf(error)}`, true);
      return;
    }
    await deps.takeFiles(example.files, { key, name: example.name });
  }

  /**
   * Tell the page that the load of data files goes to an address, and wait
   * until the page goes to no address.  A go from a live survey first
   * leaves the survey and saves it.
   * @param {Address} address
   */
  async function openedAt(address) {
    const page = deps.page();
    page.dispatch({ type: "DATA_OPENED", address });
    if (page.state.target !== null) await new Promise((resolve) => { whenGone.push(() => resolve(undefined)); });
  }

  /** @type {Pick<import("./page.js").Runners, "build"|"show"|"restore"|"keep"|"keepFailed"|"keepReadonly"|"goLive"|"loadData">} */
  const runners = {
    build: (effect) => goVia(effect.address),
    show: (effect) => goVia(effect.address),
    // The address shown before shows again, and then the readout of the
    // failure of the go.  A go that failed after it changed the address
    // shown gets the address and the data set of the page state back.  The
    // address shows its kept survey, as a go shows it.  An address with no
    // kept survey, or with a kept survey that the address refuses, shows
    // its chart with no survey.  Thus Illuminate starts on the framework of
    // the address shown.  A go that starts during this show waits until it
    // ends.
    restore: (effect) => {
      const readout = failure;
      failure = null;
      const { dataset: id, metric } = effect.address;
      shown = effect.address;
      dataset = store.dataset(id) ?? dataset;
      built = store.builtFramework(id, metric) ?? built;
      return restore(async () => {
        view.metric(metric);
        view.fillSelectors(built, effect.address);
        const entry = store.get(effect.address);
        const refused = entry ? attachRefusal(entry, { dataset: id, metric, baseDigest: built.framework_digest })
          : null;
        if (entry && refused === null) await showKept(entry);
        else await view.showFramework(await deps.withChart(built, effect.address.chart.split("+")));
        if (readout !== null) view.readout(readout.text, readout.urgent);
      });
    },
    keep: (effect) => {
      const outcome = deps.legs.outcome;
      // A leg that ended and cannot go on has made its download already.  A
      // leg left with a saved state makes it here.
      if (outcome) keepLeft(effect.address, effect.leg, outcome, (outcome.saved ?? null) !== null);
    },
    // The survey is kept as it failed, with its chart and traces and no
    // trees or download.
    keepFailed: (effect) => {
      const live = store.get(effect.address);
      if (live?.state !== "running") return;
      const s = view.survey();
      store.put({ ...live, session: s.session, view: s.view, result: null, saved: null, state: "ended",
        leg: effect.leg });
    },
    // The kept entry was made by an earlier leg, and keeps the id of that leg.
    // A go that starts during the show waits until it ends.
    keepReadonly: (effect) => restore(async () => {
      const entry = store.get(effect.address);
      if (!entry) return;
      const readonly = { ...entry, state: /** @type {const} */ ("readonly"), readOnly: effect.reason };
      store.put(readonly);
      await showKept(readonly);
    }),
    // The page state tells whether the leg goes on in the kept entry at the
    // address or in a new entry (liveEntry).  A new entry gets the view of a
    // new survey here.  A leg on a kept entry goes on in a copy of the kept
    // session, or in the new session of a Restart, which the open of the leg
    // made, so that the store's session is never changed in place.
    goLive: (effect) => {
      if (!effect.onKept) view.freshSurvey();
      else if (!effect.restart) view.copySession();
      const s = view.survey();
      store.put(liveEntry(effect, store.get(effect.address),
        { address: effect.address, framework: s.framework, session: s.session, runSettings: s.runSettings,
          raise: s.raise }));
    },
    loadData: (effect, dispatch) => act(async () => {
      try {
        if (effect.key !== null) await loadExample(effect.key);
        else await deps.takeFiles(effect.files);
      } finally {
        // A load that goes to no address, or that fails, ends here.
        dispatch({ type: "DATA_OPENED", address: null });
      }
    }),
  };

  return {
    runners, loadFiles,
    /**
     * Take the page state after a dispatch.  The loads that wait until the
     * page goes to no address go on.
     * @param {PageState} state
     */
    drawn(state) {
      if (state.target === null) for (const resolve of whenGone.splice(0)) resolve();
    },
    /** The data set shown, or null. */
    get dataset() { return dataset; },
    /** The address shown, or null. */
    get shown() { return shown; },
    /** The base framework of the data set and metric shown. */
    get built() { return built; },
  };
}
