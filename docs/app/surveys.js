// The Surveys tool of the application page: the surveys that the store
// keeps, by data set, each with its state and size.  A press on a row goes to
// its survey, and the buttons of a row download its JSON or its elites' trees,
// or show the trees as a layer on the chart.  surveysView makes the rows from
// the store with no DOM, and createSurveysTool draws them.  The downloads
// menu of the page lists the same surveys (downloadsView,
// createDownloadsMenu).
import { formatBytes } from "./diagnostics.js";
import { elitesNewick } from "./format.js";
import { controlsOf, runState } from "./lifecycle.js";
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
 * that its own address refuses (attachRefusal).  canTrees and canLayer are
 * true when the survey is not refused and its download holds a tree.
 * @typedef {{address: Address, label: string, elites: number, state: string, bytes: number,
 *   canGo: boolean, canDownload: boolean, canTrees: boolean, canLayer: boolean, active: boolean}} SurveyRow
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
 * The digest of the base framework that the store holds for the data set
 * and the metric of a survey, or undefined when it holds none.
 * @param {SurveyStore} store @param {SurveyEntry} e
 * @returns {string|undefined}
 */
const baseDigest = (store, e) => store.builtFramework(e.address.dataset, e.address.metric)?.framework_digest;

/**
 * Whether the store refuses a survey at its own address: the base framework
 * of its data set and metric is not the one that the survey was made on.
 * @param {SurveyStore} store @param {SurveyEntry} e
 * @returns {boolean}
 */
export const isRefused = (store, e) => stateLabel(e, baseDigest(store, e)) === "refused";

/**
 * Whether the download of a survey holds the tree of one elite or more.
 * @param {SurveyEntry} e
 */
function hasTrees(e) {
  const output = /** @type {{elites: {newick: string|null}[]}|null} */ (e.session.output);
  return output !== null && elitesNewick(output.elites) !== "";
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
    /** The total of the data sets and the kept entries. @type {{parts: object[], seen: Set<object>, bytes: number, input: number}|null} */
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
      const input = datasets.reduce((n, d) => n + datasetBytes(d, store, seen, this.measure).total, 0);
      const bytes = input + kept.reduce((n, e) => n + entryBytes(e, seen, this.measure).total, 0);
      this._kept = { parts, seen, bytes, input };
    } else if (parts.length > held.size) {
      // Only new parts are counted, on top of the seen set of the total before.
      const k = /** @type {NonNullable<typeof before>} */ (before);
      let input = k.input;
      for (const d of datasets) {
        if (!held.has(d)) input += d.files.reduce((n, f) => n + f.bytes.byteLength, 0);
      }
      const newFrameworks = frameworks.filter((f) => !held.has(f));
      if (newFrameworks.length) input += this.measure(newFrameworks, k.seen);
      let bytes = k.bytes + (input - k.input);
      for (const e of kept) if (!held.has(e)) bytes += entryBytes(e, k.seen, this.measure).total;
      this._kept = { parts, seen: k.seen, bytes, input };
    }
    const k = /** @type {NonNullable<typeof this._kept>} */ (this._kept);
    return k.bytes + (live ? entryBytes(live, seenOver(k.seen), this.measure).total : 0);
  }

  /**
   * The input and output bytes of the whole store, equal to storeBytes(store).
   * The input is the data sets and their frameworks, and the output is the rest.
   * @param {SurveyStore} store @param {SurveyEntry|null} live  the entry of the leg that runs, or null
   */
  split(store, live) {
    const total = this.total(store, live);
    const input = /** @type {NonNullable<typeof this._kept>} */ (this._kept).input;
    return { input, output: total - input, total };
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
 *
 * While busy is true, an action of the page is under way.  The rows then
 * offer no go and no layer, because the page ignores a go and a layer
 * would land on the chart that the page is leaving.
 * @param {SurveyStore} store
 * @param {Address|null} active
 * @param {LiveLeg|null} [live]
 * @param {SurveySizes} [sizes]
 * @param {boolean} [busy]
 * @returns {{groups: {id: string, name: string, rows: SurveyRow[]}[], totalBytes: number}}
 */
export function surveysView(store, active, live = null, sizes = new SurveySizes(), busy = false) {
  const activeKey = active ? addressKey(active) : null;
  const activeEntry = active ? store.get(active) : undefined;
  const running = live && activeEntry?.state === "running" ? activeEntry : null;
  const groups = store.groups().map(({ dataset, entries }) => ({
    id: dataset.id,
    name: dataset.name,
    rows: entries.map((e) => {
      const kept = stateLabel(e, baseDigest(store, e));
      const state = e === running && kept !== "refused"
        ? stateLabel({ ...e, state: /** @type {LiveLeg} */ (live).state, result: /** @type {LiveLeg} */ (live).result })
        : kept;
      const refused = state === "refused";
      const trees = !refused && hasTrees(e);
      return {
        address: e.address,
        label: addressLabel(e.address),
        elites: e.session.traces.size,
        state,
        bytes: sizes.row(store, dataset, e, e === running),
        canGo: !refused && !busy,
        canDownload: Boolean(e.session.output),
        canTrees: trees,
        canLayer: trees && !busy,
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
 * onGo.  Its JSON button calls onDownload with "json", its Trees button
 * calls onDownload with "newick", and its Show as layer button calls
 * onLayer.  A button that its row does not offer is disabled.  The footer
 * gives the size of the whole store.
 * @param {{onGo: (address: Address) => void, onDownload: (address: Address, kind: "json"|"newick") => void,
 *   onLayer: (address: Address) => void}} handlers
 */
export function createSurveysTool({ onGo, onDownload, onLayer }) {
  const list = el("div", { class: "surveys-list" });
  const total = el("p", { class: "surveys-total" });
  const element = el("div", { class: "surveys" }, [list, total]);
  /**
   * The parts of each row drawn, by the key of its address.
   * @type {Map<string, {li: HTMLElement, go: HTMLButtonElement, label: HTMLElement, meta: HTMLElement,
   *   json: HTMLButtonElement, trees: HTMLButtonElement, layer: HTMLButtonElement, row: SurveyRow}>}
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
      const trees = button("survey-action", ["Trees"], (r) => onDownload(r.address, "newick"), current);
      const layer = button("survey-action", ["Show as layer"], (r) => onLayer(r.address), current);
      for (const b of [json, trees, layer]) b.setAttribute("aria-describedby", id);
      const li = el("li", { class: "survey-row" }, [go, el("span", { class: "survey-actions" }, [json, trees, layer])]);
      parts = { li, go, label, meta, json, trees, layer, row };
      rows.set(key, parts);
    }
    parts.row = row;
    parts.label.textContent = row.label;
    parts.meta.textContent =
      `${row.elites.toLocaleString()} ${row.elites === 1 ? "elite" : "elites"} · ${row.state} · ${formatBytes(row.bytes)}`;
    parts.go.disabled = !row.canGo;
    parts.json.disabled = !row.canDownload;
    parts.trees.disabled = !row.canTrees;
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

/**
 * One survey in the downloads menu.  canJson is true when the survey has a
 * download.  canTrees is true when the survey is not refused at its own
 * address and its download holds a tree.
 * @typedef {{address: Address, label: string, canJson: boolean, canTrees: boolean}} DownloadEntry
 */

/**
 * The surveys of the downloads menu: each data set of the store that has a
 * survey, in the order opened, with its surveys in the order made.  The
 * function counts no sizes and has no DOM.
 * @param {SurveyStore} store
 * @returns {{id: string, name: string, entries: DownloadEntry[]}[]}
 */
export function downloadsView(store) {
  return store.groups().filter((g) => g.entries.length > 0).map(({ dataset, entries }) => ({
    id: dataset.id,
    name: dataset.name,
    entries: entries.map((e) => ({
      address: e.address,
      label: addressLabel(e.address),
      canJson: Boolean(e.session.output),
      canTrees: stateLabel(e, baseDigest(store, e)) !== "refused" && hasTrees(e),
    })),
  }));
}

/** The count of downloads menus made, which makes the id of each menu unique. */
let menus = 0;

/**
 * The downloads menu: a toggle button and the menu that it opens.  The menu
 * is drawn from view each time it opens.  It has a group for each survey,
 * with the name of the data set and the label of the survey, and two items:
 * JSON calls onDownload with "json", and Trees (Newick) calls onDownload
 * with "newick".  An item that the survey does not offer is disabled.
 *
 * A press on the toggle opens the menu and puts the focus on its first
 * enabled item.  ArrowDown or ArrowUp on the toggle opens the menu at the
 * first or the last enabled item.  In the menu, ArrowDown and ArrowUp move
 * the focus to the next or the previous enabled item, and go round at the
 * ends.  Home and End move it to the first and the last enabled item.
 * Escape closes the menu and puts the focus on the toggle.  A choice of an
 * item does the same, and then calls onDownload.  Tab, or a click outside
 * the toggle and the menu, closes the menu.
 * @param {{view: () => ReturnType<typeof downloadsView>,
 *   onDownload: (address: Address, kind: "json"|"newick") => void}} handlers
 */
export function createDownloadsMenu({ view, onDownload }) {
  const id = `hifuku-downloads-${menus++}`;
  const toggle = /** @type {HTMLButtonElement} */ (el("button", { class: "md-button download-toggle", type: "button",
    "aria-label": "Downloads", title: "Downloads", "aria-haspopup": "menu", "aria-expanded": "false",
    "aria-controls": id }, ["▾"]));
  const menu = el("div", { class: "download-menu", id, role: "menu", "aria-label": "Downloads" });
  menu.hidden = true;
  /** The enabled items of the menu, in order. */
  const enabled = () => /** @type {HTMLButtonElement[]} */ (Array.from(menu.querySelectorAll("[role=menuitem]")))
    .filter((b) => !b.disabled);
  /**
   * An item of the menu.
   * @param {string} text @param {boolean} offered @param {() => void} choose
   */
  const item = (text, offered, choose) => {
    const b = /** @type {HTMLButtonElement} */ (el("button", { type: "button", role: "menuitem", tabindex: "-1" }, [text]));
    b.disabled = !offered;
    b.addEventListener("click", () => {
      close(true);
      choose();
    });
    return b;
  };
  /** Draw the menu from the view. */
  const draw = () => {
    const groups = view();
    menu.replaceChildren(...groups.flatMap((g) => [
      el("div", { class: "download-dataset", role: "presentation", "aria-hidden": "true" }, [g.name]),
      ...g.entries.map((e) => el("div", { class: "download-entry", role: "group", "aria-label": `${g.name} · ${e.label}` }, [
        el("div", { class: "download-label", role: "presentation", "aria-hidden": "true" }, [e.label]),
        el("div", { class: "download-items", role: "none" }, [
          item("JSON", e.canJson, () => onDownload(e.address, "json")),
          item("Trees (Newick)", e.canTrees, () => onDownload(e.address, "newick"))]),
      ])),
    ]));
    if (groups.length === 0) {
      menu.append(el("p", { class: "note", role: "presentation" }, ["No surveys yet."]));
    }
  };
  /**
   * Open the menu, with the focus on its first or last enabled item.
   * @param {"first"|"last"} at
   */
  const open = (at) => {
    draw();
    menu.hidden = false;
    toggle.setAttribute("aria-expanded", "true");
    const items = enabled();
    (at === "first" ? items[0] : items.at(-1))?.focus();
  };
  /**
   * Close the menu.
   * @param {boolean} refocus  whether the focus goes back to the toggle
   */
  const close = (refocus) => {
    if (menu.hidden) return;
    menu.hidden = true;
    toggle.setAttribute("aria-expanded", "false");
    if (refocus) toggle.focus();
  };
  toggle.addEventListener("click", () => {
    if (menu.hidden) open("first");
    else close(true);
  });
  toggle.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      open(e.key === "ArrowDown" ? "first" : "last");
    } else if (e.key === "Escape") {
      close(true);
    }
  });
  menu.addEventListener("keydown", (e) => {
    const items = enabled();
    const at = items.indexOf(/** @type {HTMLButtonElement} */ (document.activeElement));
    /** @type {HTMLButtonElement|undefined} */
    let next;
    if (e.key === "ArrowDown") next = items[(at + 1) % items.length];
    else if (e.key === "ArrowUp") next = items[at < 0 ? items.length - 1 : (at - 1 + items.length) % items.length];
    else if (e.key === "Home") next = items[0];
    else if (e.key === "End") next = items.at(-1);
    else if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      close(true);
      return;
    } else if (e.key === "Tab") {
      close(false);
      return;
    } else {
      return;
    }
    e.preventDefault();
    next?.focus();
  });
  document.addEventListener("click", (e) => {
    const target = /** @type {Node} */ (e.target);
    if (!toggle.contains(target) && !menu.contains(target)) close(false);
  });
  return {
    toggle,
    menu,
    /** Close the menu, and leave the focus where it is. */
    close: () => close(false),
  };
}

/**
 * Draw the Surveys tool from the store when its panel shows.  The returned
 * function draws the tool, with the survey shown as the active row.  While
 * a leg runs on the survey shown, the store keeps it as running (goLive),
 * and its row gives the page's state with the result of the leg.  The row
 * of a survey that opens reads running.  A row cannot go to its survey while
 * the page state takes no selection.  A hidden tool is not drawn.  It draws
 * when its panel shows again, because a panel that shows changes size from
 * none, in any layout.
 *
 * tool is the Surveys tool, and panel its panel.  store holds the kept
 * surveys, and sizes keeps their sizes between draws.  page gives the page
 * state.  nav gives the address shown.  legs gives the outcome of the last
 * leg (runner.js).
 * @param {{tool: ReturnType<typeof createSurveysTool>, panel: HTMLElement,
 *   store: import("./store.js").SurveyStore, sizes: SurveySizes,
 *   page(): {readonly state: import("./lifecycle.js").PageState}, nav(): {readonly shown: Address|null},
 *   legs(): {readonly outcome: import("./runner.js").Outcome|null}}} parts
 * @returns {() => void}
 */
export function createSurveysView({ tool, panel, store, sizes, page, nav, legs }) {
  /** Whether the store or the run changed while the tool was hidden. */
  let stale = true;
  const show = () => {
    if (panel.getClientRects().length === 0) {
      stale = true;
      return;
    }
    stale = false;
    const run = runState(page().state);
    tool.render(surveysView(store, nav().shown,
      { state: run === "opening" ? "running" : run, result: legs().outcome?.result ?? null },
      sizes, !controlsOf(page().state).selectors));
  };
  new ResizeObserver(() => { if (stale) show(); }).observe(panel);
  return show;
}
