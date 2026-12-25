// The Surveys tool of the application page: the surveys that the store
// keeps, by data set, each with its state and size.  A press on a row goes to
// its survey, and the buttons of a row download its JSON or show its elites'
// trees as a layer on the chart.  surveysView makes the rows from the store
// with no DOM, and createSurveysTool draws them.
import { formatBytes } from "./diagnostics.js";
import { elitesNewick } from "./format.js";
import { addressKey, attachRefusal, datasetBytes, entryBytes, METRIC_LABELS, storeBytes } from "./store.js";

/** @typedef {import("./store.js").Address} Address */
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
 * The rows of the tool: each data set of the store in the order opened, with
 * its surveys in the order made, and the size of the whole store.  The row
 * at the active address is active.  The size of a row leaves out the base
 * frameworks of its data set, which the whole store counts once.
 * @param {SurveyStore} store
 * @param {Address|null} active
 * @returns {{groups: {id: string, name: string, rows: SurveyRow[]}[], totalBytes: number}}
 */
export function surveysView(store, active) {
  const activeKey = active ? addressKey(active) : null;
  const groups = store.groups().map(({ dataset, entries }) => {
    /** @type {Set<object>} */
    const baseSeen = new Set();
    datasetBytes(dataset, store, baseSeen);
    return {
      id: dataset.id,
      name: dataset.name,
      rows: entries.map((e) => {
        const state = stateLabel(e, store.builtFramework(e.address.dataset, e.address.metric)?.framework_digest);
        const output = /** @type {{elites: {newick: string|null}[]}|null} */ (e.session.output);
        const refused = state === "refused";
        return {
          address: e.address,
          label: addressLabel(e.address),
          elites: e.session.traces.size,
          state,
          bytes: entryBytes(e, new Set(baseSeen)).total,
          canGo: !refused,
          canDownload: Boolean(output),
          canLayer: !refused && output !== null && elitesNewick(output.elites) !== "",
          active: addressKey(e.address) === activeKey,
        };
      }),
    };
  });
  return { groups, totalBytes: storeBytes(store).total };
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

/** The count of rows drawn, which makes the id of each row's label unique. */
let drawn = 0;

/**
 * The Surveys tool.  render draws a view of surveysView in place of the last
 * one.  Each row is a button that calls onGo, with a JSON button that calls
 * onDownload and a Show as layer button that calls onLayer.  A button that
 * its row does not offer is disabled.  The footer gives the size of the
 * whole store.
 * @param {{onGo: (address: Address) => void, onDownload: (address: Address, kind: "json") => void,
 *   onLayer: (address: Address) => void}} handlers
 */
export function createSurveysTool({ onGo, onDownload, onLayer }) {
  const list = el("div", { class: "surveys-list" });
  const total = el("p", { class: "surveys-total" });
  const element = el("div", { class: "surveys" }, [list, total]);
  /**
   * A button of a row.
   * @param {string} cls @param {(Node|string)[]} children @param {boolean} enabled @param {() => void} press
   */
  const button = (cls, children, enabled, press) => {
    const b = /** @type {HTMLButtonElement} */ (el("button", { type: "button", class: cls }, children));
    b.disabled = !enabled;
    b.addEventListener("click", press);
    return b;
  };
  /** @param {SurveyRow} row */
  const rowOf = (row) => {
    const id = `hifuku-survey-${drawn++}`;
    const go = button("survey-go", [
      el("span", { class: "survey-label", id }, [row.label]),
      el("span", { class: "survey-meta" },
        [`${row.elites.toLocaleString()} ${row.elites === 1 ? "elite" : "elites"} · ${row.state} · ${formatBytes(row.bytes)}`]),
    ], row.canGo, () => onGo(row.address));
    if (row.active) go.setAttribute("aria-current", "true");
    const json = button("survey-action", ["JSON"], row.canDownload, () => onDownload(row.address, "json"));
    const layer = button("survey-action", ["Show as layer"], row.canLayer, () => onLayer(row.address));
    for (const b of [json, layer]) b.setAttribute("aria-describedby", id);
    return el("li", { class: `survey-row${row.active ? " active" : ""}` },
      [go, el("span", { class: "survey-actions" }, [json, layer])]);
  };
  return {
    element,
    /** @param {ReturnType<typeof surveysView>} view */
    render(view) {
      list.replaceChildren(...view.groups.map((g) => el("section", { class: "surveys-group" }, [
        el("h3", {}, [g.name]),
        g.rows.length ? el("ul", {}, g.rows.map(rowOf)) : el("p", { class: "note" }, ["No surveys yet."]),
      ])));
      total.textContent = `Total ${formatBytes(view.totalBytes)}`;
    },
  };
}
