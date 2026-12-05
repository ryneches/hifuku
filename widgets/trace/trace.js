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
/** How long the pointer rests on a key before the row follows it. */
const DWELL_MS = 80;

/**
 * Fade an element in after its content changes.  Under reduced motion the
 * fade is shorter and starts from part of the opacity; a fade moves nothing.
 * @param {HTMLElement} el
 */
function fadeIn(el) {
  const reduce = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true;
  el.animate?.([{ opacity: reduce ? 0.4 : 0 }, { opacity: 1 }],
    { duration: reduce ? 120 : 180, easing: "ease-out" });
}

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const box = document.createElement("div");
  box.className = "trace";
  const message = document.createElement("p");
  message.className = "note";
  // In compact form, one line of text in place of the title: the row's title,
  // its last value and its number of points.
  const info = document.createElement("p");
  info.className = "trace-info note";
  el.replaceChildren(box, info, message);
  /** @type {Map<string, Row>} */
  let rows = new Map();
  /** @type {{destroy(): void}|null} */
  let plot = null;
  /** The last cell hovered; a hover that leaves every cell keeps it. @type {string|null} */
  let hovered = null;
  /** The selected cell, which the row follows while it is set. @type {string|null} */
  let selected = null;
  /** The key of the row last drawn, so that a new row fades in. @type {string|null} */
  let drawnKey = null;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let dwell;

  const load = () => {
    /** @type {Record<string, Row>} */
    const series = model.get("series") ?? {};
    rows = new Map(Object.entries(series).map(([k, r]) =>
      [k, { x: [...r.x], y: [...r.y], title: r.title }]));
  };
  const draw = () => {
    const fallback = model.get("fallback");
    const wanted = selected ?? hovered;
    const key = wanted !== null && rows.has(wanted) ? wanted
      : fallback !== null && fallback !== undefined && rows.has(fallback) ? fallback : null;
    plot?.destroy();
    plot = null;
    el.dataset.shown = key ?? "";
    if (key !== drawnKey) {
      drawnKey = key;
      fadeIn(el);
    }
    info.textContent = "";
    // With nothing to show, an empty plot of the same size keeps the place,
    // so that the widget does not change height.
    const row = key === null ? { x: [], y: [] } : /** @type {Row} */ (rows.get(key));
    const compact = model.get("compact") === true;
    el.dataset.length = String(row.x.length);
    if (key === null) {
      message.textContent = model.get("empty") ?? "";
    } else if (compact) {
      const y = row.y.at(-1);
      const last = typeof y === "number" && Number.isFinite(y) ? y.toFixed(2) : "none";
      message.textContent = "";
      info.textContent = `${"title" in row && row.title ? row.title : key} · ${last} · ${row.x.length} points`;
    } else {
      message.textContent = row.title ?? "";
    }
    const labels = model.get("labels") ?? { x: "", y: "" };
    // A host can render the widget before it lays it out, when its width is
    // still 0; the plot then takes a default width until the host resizes it.
    const width = box.clientWidth ? Math.max(240, box.clientWidth) : DEFAULT_WIDTH;
    const height = compact ? 120 : 180;
    el.dataset.width = String(width);
    el.dataset.height = String(height);
    plot = new uPlot({
      width, height,
      scales: { x: { time: false } },
      axes: compact ? [{ size: 30 }, { size: 64 }] : [{ label: labels.x }, { label: labels.y, size: 70 }],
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
  model.on("change:compact", draw);
  model.on("msg:custom", onMessage);
  // The row shown is the selected cell's, else the last hovered cell's.  A
  // hover takes effect once the pointer has rested for DWELL_MS, so that a
  // pointer crossing the chart does not flick through every row on its way;
  // a selection takes effect at once.
  const off = channel(model.get("group")).subscribe((event) => {
    if (event.kind === "hover") {
      clearTimeout(dwell);
      const key = event.key;
      if (key === null) return;
      dwell = setTimeout(() => {
        if (key === hovered) return;
        hovered = key;
        if (selected === null) draw();
      }, DWELL_MS);
      return;
    }
    if (event.key === selected) return;
    selected = event.key;
    draw();
  });
  return () => {
    off();
    resize?.disconnect();
    clearTimeout(dwell);
    model.off("change:series", onSeries);
    model.off("change:fallback", draw);
    model.off("change:compact", draw);
    model.off("msg:custom", onMessage);
    plot?.destroy();
  };
}

export default { render };
