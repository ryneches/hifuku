// The Surveys tool of the application page: the surveys that the store
// keeps, by data set, each with its state and size.  A press on a row goes to
// its survey, and the buttons of a row download its JSON or show its elites'
// trees as a layer on the chart.  surveysView makes the rows from the store
// with no DOM, and createSurveysTool draws them.
import { formatBytes } from "./diagnostics.js";
import { elitesNewick } from "./format.js";
import { addressKey, attachRefusal, datasetBytes, entryBytes, METRIC_LABELS, seenOver, sizeOf } from "./store.js";

/** @typedef {import("./store.js").Address} Address */
/** @typedef {import("./store.js").Dataset} Dataset */
/** @typedef {import("./store.js").Seen} Seen */
/** @typedef {import("./store.js").SurveyEntry} SurveyEntry */
/** @typedef {import("./store.js").SurveyStore} SurveyStore */

/**
 * One row of the tool.  label names the address.  elites is the number of
 * niches filled at the last checkpoint.  bytes is the size of the survey
 * without the base framework of its data set.  canGo is false for a survey
 * that its own address refuses (attachRefusal).
 * @typedef {{address: Address, label: string, elites: number, state: string, bytes: number,
 *   canGo: boolean, canDownload: boolean, canLayer: boolean, active: boolean}} SurveyRow
 */

/**
 * The leg that runs on the page on the survey at the active address: the
 * page's run state, and the result that the leg kept at its pause or its
 * end (null while it runs or when it failed).
 * @typedef {{state: import("./controls.js").RunState, result: import("./driver.js").SurveyResult|null}} LiveLeg
 */

/**
 * The label of an address: its metric, its gene and its chart.
 * @param {Address} a
 */
export const addressLabel = (a) => `${METRIC_LABELS[a.metric]} · ${a.gene} · ${a.chart}`;

/**
 * The state of a kept survey, as the tool shows it.  A survey that its own
 * address refuses is "refused".  A survey that this device cannot continue
 * is "read-only".  A finished or ended survey is "ended:" and why it
 * stopped, with each hyphen as a space, or "ended: failed" when its leg
 * failed and it has no result.  Another state shows by its name.
 * @param {SurveyEntry} e
 * @param {string} [baseDigest]  the digest of the base framework that the
 *   store holds for the survey's data set and metric.  With no digest, the
 *   survey is not refused.
 * @returns {string}
 */
export function stateLabel(e, baseDigest) {
  if (baseDigest !== undefined
    && attachRefusal(e, { dataset: e.address.dataset, metric: e.address.metric, baseDigest }) !== null) {
    return "refused";
  }
  if (e.readOnly !== null || e.state === "readonly") return "read-only";
  if (e.state === "finished" || e.state === "ended") {
    return `ended: ${e.result ? e.result.stopReason.replaceAll("-", " ") : "failed"}`;
  }
  return e.state;
}

/**
 * Whether two lists hold the same items, in any order.
 * @param {unknown[]} a @param {unknown[]} b
 */
function sameItems(a, b) {
  if (a.length !== b.length) return false;
  const held = new Set(a);
  return b.every((x) => held.has(x));
}

/**
 * The sizes of the surveys and the data sets, kept between views.  A kept
 * entry is never changed in place (the store replaces it), so the size of
 * a kept entry is kept by the entry object.  The entry of a leg that runs
 * holds the page's session, which the run changes, so its size is counted
 * again at each view.
 *
 * The size of a row is counted against the base frameworks of its data set.
 * The total is counted against one seen set for the whole store, as
 * storeBytes counts it, so that an object that two surveys share counts
 * once.  The rows cannot give the total, because two rows can count one
 * shared object.  A kept entry is thus counted twice, once for its row and
 * once into the total, when it first shows; after that, neither count runs
 * again.  An object counts once in a seen set wherever it is first reached,
 * so the total does not depend on the order of the counts.  A new kept entry
 * is counted on top of the seen set of the total before it.  When a kept
 * entry or a framework leaves the store, the total is counted again.
 */
export class SurveySizes {
  /** @param {typeof sizeOf} [measure]  counts each part; sizeOf unless a test gives another */
  constructor(measure = sizeOf) {
    this.measure = measure;
    /** The seen set of each data set's built frameworks. @type {WeakMap<Dataset, {frameworks: any[], seen: Set<object>}>} */
    this._bases = new WeakMap();
    /** The size of each kept entry's row, with the base it was counted on. @type {WeakMap<SurveyEntry, {base: object, bytes: number}>} */
    this._rows = new WeakMap();
    /** The total of the data sets and the kept entries. @type {{parts: object[], seen: Set<object>, bytes: number}|null} */
    this._kept = null;
  }

  /**
   * The base frameworks of a data set, counted when they change.
   * @param {SurveyStore} store @param {Dataset} d
   */
  _base(store, d) {
    const frameworks = store.frameworksOf(d.id);
    let held = this._bases.get(d);
    if (!held || !sameItems(held.frameworks, frameworks)) {
      const seen = new Set();
      datasetBytes(d, store, seen, this.measure);
      held = { frameworks, seen };
      this._bases.set(d, held);
    }
    return held;
  }

  /**
   * The size of a row: the entry without the base frameworks of its data set.
   * @param {SurveyStore} store @param {Dataset} d @param {SurveyEntry} e @param {boolean} live
   */
  row(store, d, e, live) {
    const base = this._base(store, d);
    const held = live ? undefined : this._rows.get(e);
    if (held && held.base === base) return held.bytes;
    const bytes = entryBytes(e, seenOver(base.seen), this.measure).total;
    if (!live) this._rows.set(e, { base, bytes });
    return bytes;
  }

  /**
   * The size of the whole store, equal to storeBytes(store).total.
   * @param {SurveyStore} store @param {SurveyEntry|null} live  the entry of the leg that runs, or null
   */
  total(store, live) {
    const datasets = store.datasets();
    const frameworks = datasets.flatMap((d) => store.frameworksOf(d.id));
    const kept = store.entries().filter((e) => e !== live);
    const parts = [...datasets, ...frameworks, ...kept];
    const before = this._kept;
    const held = before ? new Set(before.parts) : new Set();
    const now = new Set(parts);
    const grows = before !== null && before.parts.every((p) => now.has(p));
    if (!grows) {
      const seen = new Set();
      let bytes = datasets.reduce((n, d) => n + datasetBytes(d, store, seen, this.measure).total, 0);
      bytes += kept.reduce((n, e) => n + entryBytes(e, seen, this.measure).total, 0);
      this._kept = { parts, seen, bytes };
    } else if (parts.length > held.size) {
      // Only new parts are counted, on top of the seen set of the total before.
      const k = /** @type {NonNullable<typeof before>} */ (before);
      let bytes = k.bytes;
      for (const d of datasets) {
        if (!held.has(d)) bytes += d.files.reduce((n, f) => n + f.bytes.byteLength, 0);
      }
      const newFrameworks = frameworks.filter((f) => !held.has(f));
      if (newFrameworks.length) bytes += this.measure(newFrameworks, k.seen);
      for (const e of kept) if (!held.has(e)) bytes += entryBytes(e, k.seen, this.measure).total;
      this._kept = { parts, seen: k.seen, bytes };
    }
    const k = /** @type {NonNullable<typeof this._kept>} */ (this._kept);
    return k.bytes + (live ? entryBytes(live, seenOver(k.seen), this.measure).total : 0);
  }
}

/**
 * The rows of the tool: each data set of the store in the order opened, with
 * its surveys in the order made, and the size of the whole store.  The row
 * at the active address is active.  The size of a row leaves out the base
 * frameworks of its data set, which the whole store counts once.
 *
 * When live is given and the store keeps the active survey as running, a
 * leg runs on it on the page: its row gives the leg's state (stateLabel,
 * with the leg's state and result), and its size is counted again.  Sizes
 * come from sizes, which keeps them between views; with no sizes given,
 * every size is counted, and the function is pure.
 * @param {SurveyStore} store
 * @param {Address|null} active
 * @param {LiveLeg|null} [live]
 * @param {SurveySizes} [sizes]
 * @returns {{groups: {id: string, name: string, rows: SurveyRow[]}[], totalBytes: number}}
 */
export function surveysView(store, active, live = null, sizes = new SurveySizes()) {
  const activeKey = active ? addressKey(active) : null;
  const activeEntry = active ? store.get(active) : undefined;
  const running = live && activeEntry?.state === "running" ? activeEntry : null;
  const groups = store.groups().map(({ dataset, entries }) => ({
    id: dataset.id,
    name: dataset.name,
    rows: entries.map((e) => {
      const kept = stateLabel(e, store.builtFramework(e.address.dataset, e.address.metric)?.framework_digest);
      const state = e === running && kept !== "refused"
        ? stateLabel({ ...e, state: /** @type {LiveLeg} */ (live).state, result: /** @type {LiveLeg} */ (live).result })
        : kept;
      const output = /** @type {{elites: {newick: string|null}[]}|null} */ (e.session.output);
      const refused = state === "refused";
      return {
        address: e.address,
        label: addressLabel(e.address),
        elites: e.session.traces.size,
        state,
        bytes: sizes.row(store, dataset, e, e === running),
        canGo: !refused,
        canDownload: Boolean(output),
        canLayer: !refused && output !== null && elitesNewick(output.elites) !== "",
        active: addressKey(e.address) === activeKey,
      };
    }),
  }));
  return { groups, totalBytes: sizes.total(store, running) };
}

/**
 * @param {string} tag
 * @param {Record<string, string>} [attrs]
 * @param {(Node|string)[]} [children]
 */
function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

/** The count of rows made, which makes the id of each row's label unique. */
let made = 0;

/**
 * Put the children of a node in an order, and remove the others.  A node
 * already in its place does not move, so that the focus in it stays.
 * @param {Element} parent @param {Element[]} children
 */
function arrange(parent, children) {
  const wanted = new Set(children);
  for (const c of Array.from(parent.children)) if (!wanted.has(c)) c.remove();
  children.forEach((c, k) => {
    if (parent.children[k] !== c) parent.insertBefore(c, parent.children[k] ?? null);
  });
}

/**
 * The Surveys tool.  render draws a view of surveysView.  It changes the
 * rows that it drew before in place, by address, so that the focus and a
 * press in progress stay across a render.  Each row is a button that calls
 * onGo, with a JSON button that calls onDownload and a Show as layer button
 * that calls onLayer.  A button that its row does not offer is disabled.
 * The footer gives the size of the whole store.
 * @param {{onGo: (address: Address) => void, onDownload: (address: Address, kind: "json") => void,
 *   onLayer: (address: Address) => void}} handlers
 */
export function createSurveysTool({ onGo, onDownload, onLayer }) {
  const list = el("div", { class: "surveys-list" });
  const total = el("p", { class: "surveys-total" });
  const element = el("div", { class: "surveys" }, [list, total]);
  /**
   * The parts of each row drawn, by the key of its address.
   * @type {Map<string, {li: HTMLElement, go: HTMLButtonElement, label: HTMLElement, meta: HTMLElement,
   *   json: HTMLButtonElement, layer: HTMLButtonElement, row: SurveyRow}>}
   */
  const rows = new Map();
  /** The parts of each data set drawn, by its id. @type {Map<string, {section: HTMLElement, name: HTMLElement, ul: HTMLElement, empty: HTMLElement}>} */
  const groups = new Map();
  /**
   * A button of a row, which calls press with the row that the button now shows.
   * @param {string} cls @param {(Node|string)[]} children @param {(row: SurveyRow) => void} press
   * @param {() => SurveyRow} current
   */
  const button = (cls, children, press, current) => {
    const b = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: cls }, children));
    b.addEventListener("click", () => press(current()));
    return b;
  };
  /** @param {SurveyRow} row */
  const partsOf = (row) => {
    const key = addressKey(row.address);
    let parts = rows.get(key);
    if (!parts) {
      const id = `hifuku-survey-${made++}`;
      const label = el("span", { class: "survey-label", id });
      const meta = el("span", { class: "survey-meta" });
      const current = () => /** @type {NonNullable<typeof parts>} */ (rows.get(key)).row;
      const go = button("survey-go", [label, meta], (r) => onGo(r.address), current);
      const json = button("survey-action", ["JSON"], (r) => onDownload(r.address, "json"), current);
      const layer = button("survey-action", ["Show as layer"], (r) => onLayer(r.address), current);
      for (const b of [json, layer]) b.setAttribute("aria-describedby", id);
      const li = el("li", { class: "survey-row" }, [go, el("span", { class: "survey-actions" }, [json, layer])]);
      parts = { li, go, label, meta, json, layer, row };
      rows.set(key, parts);
    }
    parts.row = row;
    parts.label.textContent = row.label;
    parts.meta.textContent =
      `${row.elites.toLocaleString()} ${row.elites === 1 ? "elite" : "elites"} · ${row.state} · ${formatBytes(row.bytes)}`;
    parts.go.disabled = !row.canGo;
    parts.json.disabled = !row.canDownload;
    parts.layer.disabled = !row.canLayer;
    if (row.active) parts.go.setAttribute("aria-current", "true");
    else parts.go.removeAttribute("aria-current");
    parts.li.classList.toggle("active", row.active);
    return parts.li;
  };
  /** @param {{id: string, name: string, rows: SurveyRow[]}} g */
  const groupOf = (g) => {
    let parts = groups.get(g.id);
    if (!parts) {
      const name = el("h3");
      const ul = el("ul");
      const empty = el("p", { class: "note" }, ["No surveys yet."]);
      parts = { section: el("section", { class: "surveys-group" }, [name, ul, empty]), name, ul, empty };
      groups.set(g.id, parts);
    }
    parts.name.textContent = g.name;
    arrange(parts.ul, g.rows.map(partsOf));
    parts.ul.hidden = g.rows.length === 0;
    parts.empty.hidden = g.rows.length > 0;
    return parts.section;
  };
  return {
    element,
    /** @param {ReturnType<typeof surveysView>} view */
    render(view) {
      const shownKeys = new Set(view.groups.flatMap((g) => g.rows.map((r) => addressKey(r.address))));
      for (const key of [...rows.keys()]) if (!shownKeys.has(key)) rows.delete(key);
      const shownGroups = new Set(view.groups.map((g) => g.id));
      for (const id of [...groups.keys()]) if (!shownGroups.has(id)) groups.delete(id);
      arrange(list, view.groups.map(groupOf));
      total.textContent = `Total ${formatBytes(view.totalBytes)}`;
    },
  };
}
