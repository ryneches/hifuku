// A line plot of one row at a time, on uPlot, as an anywidget front-end
// module.  The row shown follows the hover events of the widget's group.
// The model contract is in README.md.

import uPlotModule from "./vendor/uPlot.esm.js";

/** The vendored module is not type-checked, so its constructor is typed here. */
const uPlot = /** @type {new (options: object, data: unknown[], target: HTMLElement) => {destroy(): void}} */ (
  /** @type {unknown} */ (uPlotModule));

// link begin
/** @typedef {{kind: "hover"|"select", key: string|null}} LinkEvent */
/**
 * The channel of a group.
 * @param {string} group
 */
function channel(group) {
  const global = /** @type {any} */ (globalThis);
  global.__linkedSelectionChannels ??= new Map();
  /** @type {Map<string, Set<(event: LinkEvent) => void>>} */
  const registry = global.__linkedSelectionChannels;
  if (!registry.has(group)) registry.set(group, new Set());
  const subscribers = /** @type {Set<(event: LinkEvent) => void>} */ (registry.get(group));
  return {
    /** Send an event to every subscriber of the group. @param {LinkEvent} event */
    publish(event) {
      for (const fn of [...subscribers]) fn(event);
    },
    /**
     * Receive the group's events until the returned function is called.
     * @param {(event: LinkEvent) => void} fn
     */
    subscribe(fn) {
      subscribers.add(fn);
      return () => { subscribers.delete(fn); };
    },
  };
}
// link end

/** @typedef {{x: number[], y: (number|null)[], title?: string}} Row */

/** The plot width, in CSS pixels, before the host lays the widget out. */
const DEFAULT_WIDTH = 480;

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const box = document.createElement("div");
  box.className = "trace";
  const message = document.createElement("p");
  message.className = "note";
  el.replaceChildren(box, message);
  /** @type {Map<string, Row>} */
  let rows = new Map();
  /** @type {{destroy(): void}|null} */
  let plot = null;
  /** @type {string|null} */
  let hovered = null;

  const load = () => {
    /** @type {Record<string, Row>} */
    const series = model.get("series") ?? {};
    rows = new Map(Object.entries(series).map(([k, r]) =>
      [k, { x: [...r.x], y: [...r.y], title: r.title }]));
  };
  const draw = () => {
    const fallback = model.get("fallback");
    const key = hovered !== null && rows.has(hovered) ? hovered
      : fallback !== null && fallback !== undefined && rows.has(fallback) ? fallback : null;
    plot?.destroy();
    plot = null;
    el.dataset.shown = key ?? "";
    if (key === null) {
      el.dataset.length = "0";
      message.textContent = model.get("empty") ?? "";
      return;
    }
    const row = /** @type {Row} */ (rows.get(key));
    el.dataset.length = String(row.x.length);
    message.textContent = row.title ?? "";
    const labels = model.get("labels") ?? { x: "", y: "" };
    // A host can render the widget before it lays it out, when its width is
    // still 0; the plot then takes a default width until the host resizes it.
    const width = box.clientWidth ? Math.max(240, box.clientWidth) : DEFAULT_WIDTH;
    el.dataset.width = String(width);
    plot = new uPlot({
      width, height: 180,
      scales: { x: { time: false } },
      axes: [{ label: labels.x }, { label: labels.y, size: 70 }],
      series: [{}, { stroke: "#3a6ea5", width: 1.5 }],
      legend: { show: false },
    }, [row.x, row.y], box);
  };
  /** @param {any} msg */
  const onMessage = (msg) => {
    if (msg?.kind !== "extend") return;
    for (const [key, x, y] of msg.points) {
      const row = rows.get(key) ?? { x: [], y: [] };
      row.x.push(x);
      row.y.push(y);
      rows.set(key, row);
    }
    draw();
  };
  const onSeries = () => { load(); draw(); };
  load();
  draw();
  // The plot is drawn again at the new width when the host's width changes.
  let lastWidth = box.clientWidth;
  const resize = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => {
    if (box.clientWidth === lastWidth) return;
    lastWidth = box.clientWidth;
    draw();
  });
  resize?.observe(box);
  model.on("change:series", onSeries);
  model.on("change:fallback", draw);
  model.on("msg:custom", onMessage);
  const off = channel(model.get("group")).subscribe((event) => {
    if (event.kind !== "hover" || event.key === hovered) return;
    hovered = event.key;
    draw();
  });
  return () => {
    off();
    resize?.disconnect();
    model.off("change:series", onSeries);
    model.off("change:fallback", draw);
    model.off("msg:custom", onMessage);
    plot?.destroy();
  };
}

export default { render };
