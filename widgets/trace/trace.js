// A line plot of one row at a time, on uPlot, as an anywidget front-end
// module.  The row shown follows the hover events of the widget's group.
// The model contract is in README.md.

import uPlotModule from "./vendor/uPlot.esm.js";

/**
 * The part of a uPlot instance that the widget uses: the overlay over the
 * plotting area, and the maps between values and CSS pixels in it.
 * @typedef {{destroy(): void, over: HTMLElement,
 *   valToPos(value: number, scale: string): number, posToVal(pos: number, scale: string): number}} Plot
 */
/** The vendored module is not type-checked, so its constructor is typed here. */
const uPlot = /** @type {new (options: object, data: unknown[], target: HTMLElement) => Plot} */ (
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

/** The line, when the host sets no --trace-line. */
const LINE = "#3a6ea5";
/** The playhead, when the host sets no --trace-playhead. */
const PLAYHEAD = "#e4572e";
/** The time of one step of a replay when the model sets no step, in ms. */
const STEP_MS = 600;
/** The diameter of the playhead's mark on its point, in CSS pixels. */
const MARK_PX = 9;
/** The size of a value from which its label is a whole number. */
const WHOLE_FROM = 100;

/**
 * The index of the point of xs nearest to x.
 * @param {number[]} xs  increasing
 * @param {number} x
 */
function nearest(xs, x) {
  let best = 0;
  for (let k = 1; k < xs.length; k++) if (Math.abs(xs[k] - x) < Math.abs(xs[best] - x)) best = k;
  return best;
}

/**
 * The indices of the points where the row's value changes: the first point,
 * and each point whose y is not the y before it.
 * @param {(number|null)[]} ys
 */
function changes(ys) {
  return ys.flatMap((y, k) => (k === 0 || y !== ys[k - 1] ? [k] : []));
}

/** The top of the label of the point under the pointer, in CSS pixels. */
const HINT_TOP = 2;

/**
 * The default look of the playhead and its deck.  Each rule is inside
 * :where(), so it has no specificity, and any rule of a host's style sheet
 * overrides it.  The deck is a pill in a bar above the plot, right-aligned,
 * where it covers no data; a host can move the deck's element elsewhere,
 * for example into its own heading.  On a coarse pointer (a touch screen)
 * its buttons are larger.
 */
const STYLE = `
:where(.trace) { position: relative; }
:where(.trace-empty) { position: absolute; inset: 0; display: grid; place-items: center; margin: 0; padding: 0 1em;
  text-align: center; pointer-events: none; }
:where(.trace-bar) { display: flex; justify-content: flex-end; margin-bottom: 4px; }
:where(.trace-bar:empty) { display: none; }
:where(.trace-deck) { display: inline-flex; flex: none; overflow: hidden;
  border: 1px solid rgb(128 128 128 / 0.5); border-radius: 999px; background: var(--trace-surface, #fff); }
:where(.trace-deck[hidden]) { display: none; }
:where(.trace-deck button) { display: grid; place-items: center; width: 28px; height: 22px; padding: 0;
  border: 0; background: none; color: inherit; cursor: pointer; }
:where(.trace-deck button + button) { border-left: 1px solid rgb(128 128 128 / 0.35); }
:where(.trace-deck button:disabled) { opacity: 0.35; cursor: default; }
:where(.trace-playhead, .trace-playhead-mark, .trace-hover, .trace-hover-label) {
  position: absolute; pointer-events: none; }
:where(.trace-playhead) { top: 0; bottom: 0; width: 2px; margin-left: -1px; background: var(--trace-playhead, ${PLAYHEAD}); }
:where(.trace-playhead-mark) { width: ${MARK_PX}px; height: ${MARK_PX}px; box-sizing: border-box; border-radius: 50%;
  border: 1.5px solid var(--trace-surface, #fff); background: var(--trace-playhead, ${PLAYHEAD});
  transform: translate(-50%, -50%); }
:where(.trace-hover) { top: 0; bottom: 0; width: 1px; background: currentColor; opacity: 0.3; }
:where(.trace-hover-label) { top: ${HINT_TOP}px; padding: 1px 4px; border-radius: 3px; font-size: 11px;
  white-space: nowrap; background: var(--trace-surface, #fff); }
@media (pointer: coarse) {
  :where(.trace-deck button) { width: 40px; height: 32px; }
}`;

/** The icons of the deck, drawn in the text color. */
const ICON = {
  first: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><rect x="1" y="1" width="2" height="10" fill="currentColor"/><path d="M11 1 4 6l7 5z" fill="currentColor"/></svg>',
  play: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1l9 5-9 5z" fill="currentColor"/></svg>',
  pause: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><rect x="2" y="1" width="3" height="10" fill="currentColor"/><rect x="7" y="1" width="3" height="10" fill="currentColor"/></svg>',
  latest: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M1 1l7 5-7 5z" fill="currentColor"/><rect x="9" y="1" width="2" height="10" fill="currentColor"/></svg>',
};

/**
 * The colors of the plot, from the host's style sheet: the text of the axes
 * in the element's color, and the line, the grid and the fill of the points
 * from --trace-line, --trace-grid and --trace-surface, so that the plot
 * follows the host's palette and its light and dark schemes.
 * @param {HTMLElement} el
 */
function colorsOf(el) {
  const style = getComputedStyle(el);
  const custom = (/** @type {string} */ name) => style.getPropertyValue(name).trim();
  const text = style.color || "#333";
  return {
    text,
    line: custom("--trace-line") || LINE,
    grid: custom("--trace-grid") || "rgb(128 128 128 / 0.25)",
    surface: custom("--trace-surface") || "#fff",
  };
}

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const box = document.createElement("div");
  box.className = "trace";
  // The row's title, under the plot; not in compact form.
  const message = document.createElement("p");
  message.className = "note";
  // The message with no row, over the empty plot, so that the widget keeps
  // its height.
  const empty = document.createElement("p");
  empty.className = "trace-empty note";
  /** @param {string} cls @param {string} label */
  const button = (cls, label) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = cls;
    b.setAttribute("aria-label", label);
    b.title = label;
    return b;
  };
  // The deck of the playhead, above the plot: go to the first point, replay
  // or pause, and go to the latest point.
  const first = button("trace-first", "Go to the first point");
  first.innerHTML = ICON.first;
  const play = button("trace-play", "Replay");
  const latest = button("trace-latest", "Go to the latest point");
  latest.innerHTML = ICON.latest;
  const deck = document.createElement("div");
  deck.className = "trace-deck";
  deck.setAttribute("role", "group");
  deck.setAttribute("aria-label", "Playhead");
  deck.append(first, play, latest);
  const bar = document.createElement("div");
  bar.className = "trace-bar";
  bar.append(deck);
  const style = document.createElement("style");
  style.textContent = STYLE;
  el.replaceChildren(style, bar, box, message);
  // The plot takes the keys of the playhead while it has focus.
  box.tabIndex = 0;
  /** @type {Map<string, Row>} */
  let rows = new Map();
  /** @type {Plot|null} */
  let plot = null;
  /** The row drawn, with its key, or null. @type {{key: string, row: Row}|null} */
  let shownRow = null;
  /**
   * In the plot's overlay: the playhead's line and the solid mark on its
   * point, and the faint line and the label of the point under the pointer.
   */
  const line = document.createElement("div");
  line.className = "trace-playhead";
  const mark = document.createElement("div");
  mark.className = "trace-playhead-mark";
  const ghost = document.createElement("div");
  ghost.className = "trace-hover";
  const ghostLabel = document.createElement("div");
  ghostLabel.className = "trace-hover-label";
  ghost.hidden = ghostLabel.hidden = true;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let replaying;
  /** Whether a press on the plot scrubs the playhead. */
  let scrubbing = false;
  /** The last cell hovered; a hover that leaves every cell keeps it. @type {string|null} */
  let hovered = null;
  /** The selected cell, which the row follows while it is set. @type {string|null} */
  let selected = null;
  /** The key of the row last drawn, so that a new row fades in. @type {string|null} */
  let drawnKey = null;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let dwell;
  /** The text color the plot was drawn in, to tell when the scheme changes. */
  let lastText = "";

  const load = () => {
    /** @type {Record<string, Row>} */
    const series = model.get("series") ?? {};
    rows = new Map(Object.entries(series).map(([k, r]) =>
      [k, { x: [...r.x], y: [...r.y], title: r.title }]));
  };
  /** The time of one step of a replay, in ms. */
  const stepMs = () => {
    const s = Number(model.get("step") ?? STEP_MS);
    return Number.isFinite(s) && s >= 0 ? s : STEP_MS;
  };
  /** The playhead's point in the row shown, or null when it follows the latest point. */
  const playheadIndex = () => {
    const p = model.get("playhead");
    if (!p || !shownRow || p.key !== shownRow.key) return null;
    const k = shownRow.row.x.indexOf(p.x);
    return k < 0 ? null : k;
  };
  /**
   * A y value as text, with a true minus sign: a whole number from a size
   * of WHOLE_FROM, where decimals tell a reader little, else two decimals.
   * @param {number|null|undefined} y
   */
  const valueText = (y) => (typeof y === "number" && Number.isFinite(y)
    ? (Math.abs(y) >= WHOLE_FROM ? Math.round(y).toFixed(0) : y.toFixed(2)).replace("-", "−") : "none");
  /** Point k of the row shown as text: its value and its x, with the x label. @param {number} k */
  const pointText = (k) => {
    const row = /** @type {{row: Row}} */ (shownRow).row;
    const unit = model.get("labels")?.x;
    return `${valueText(row.y[k])} at ${row.x[k].toLocaleString()}${unit ? ` ${unit}` : ""}`;
  };
  /**
   * Show the state of the deck.  Each button is off where it would do
   * nothing: go to the first point on the first point, and go to the latest
   * point while the playhead follows it, which shows that it does.
   */
  const updateDeck = () => {
    const n = shownRow?.row.x.length ?? 0;
    const held = playheadIndex();
    deck.hidden = n === 0;
    first.disabled = n === 0 || held === 0;
    latest.disabled = n === 0 || held === null;
    play.disabled = n < 2;
    latest.title = latest.disabled ? "Following the latest point" : "Go to the latest point";
    latest.setAttribute("aria-label", latest.title);
    const pausing = replaying !== undefined;
    play.innerHTML = pausing ? ICON.pause : ICON.play;
    const label = pausing ? "Pause" : held === null ? "Replay from the first point" : "Replay from the playhead";
    play.setAttribute("aria-label", label);
    play.title = label;
  };
  /**
   * Put the playhead on its point: the playhead's point, or the last point
   * when it follows the latest point.  With no points it is hidden.
   */
  const place = () => {
    const held = playheadIndex();
    const n = shownRow?.row.x.length ?? 0;
    const k = held ?? n - 1;
    line.hidden = mark.hidden = plot === null || n === 0;
    el.dataset.playhead = held === null ? "" : String(held);
    updateDeck();
    if (plot === null || n === 0 || !shownRow) return;
    const x = plot.valToPos(shownRow.row.x[k], "x");
    line.style.left = `${x}px`;
    const y = shownRow.row.y[k];
    mark.hidden = typeof y !== "number" || !Number.isFinite(y);
    if (!mark.hidden) {
      mark.style.left = `${x}px`;
      mark.style.top = `${plot.valToPos(/** @type {number} */ (y), "y")}px`;
    }
  };
  /**
   * Show the faint line and the label of a point under the pointer, or hide
   * them with null.  The label sits on the side of the line toward the
   * middle of the plot, so that it stays inside the plot.
   * @param {number|null} k
   */
  const hint = (k) => {
    ghost.hidden = ghostLabel.hidden = k === null || plot === null || !shownRow;
    if (ghost.hidden || k === null || !plot || !shownRow) return;
    const x = plot.valToPos(shownRow.row.x[k], "x");
    ghost.style.left = ghostLabel.style.left = `${x}px`;
    ghostLabel.textContent = pointText(k);
    const middle = plot.valToPos((shownRow.row.x[0] + /** @type {number} */ (shownRow.row.x.at(-1))) / 2, "x");
    ghostLabel.style.transform = x > middle ? "translateX(calc(-100% - 4px))" : "translateX(4px)";
  };
  /**
   * Move the playhead to a point of the row shown and save it to the model.
   * The last point, like null, follows the latest point.
   * @param {number|null} k
   */
  const setPlayhead = (k) => {
    const last = shownRow ? shownRow.row.x.length - 1 : -1;
    const value = shownRow && k !== null && k < last ? { key: shownRow.key, x: shownRow.row.x[k] } : null;
    if (JSON.stringify(model.get("playhead") ?? null) !== JSON.stringify(value)) {
      model.set("playhead", value);
      model.save_changes();
    }
    place();
  };
  const stopReplay = () => {
    clearTimeout(replaying);
    replaying = undefined;
    updateDeck();
  };
  /**
   * Play the row from point k: the playhead moves to each later point, one
   * step each stepMs, and then follows the latest point.  A point whose tree
   * is the tree before it takes its step too, so the playhead moves through
   * the checkpoints at an even pace and the tree holds still where it does
   * not change.
   * @param {number} k
   */
  const replayFrom = (k) => {
    stopReplay();
    if (!shownRow) return;
    const steps = shownRow.row.x.map((_x, j) => j).filter((j) => j > k);
    setPlayhead(k);
    const step = () => {
      const next = steps.shift();
      replaying = undefined;
      if (next !== undefined) {
        setPlayhead(steps.length ? next : null);
        if (steps.length) replaying = setTimeout(step, stepMs());
      }
      updateDeck();
    };
    if (steps.length) replaying = setTimeout(step, stepMs());
    updateDeck();
  };
  first.addEventListener("click", () => { stopReplay(); setPlayhead(0); });
  // Play from the playhead, or from the first point when the playhead
  // follows the latest point, as a player that has reached the end starts
  // again.
  play.addEventListener("click", () => {
    if (replaying !== undefined) { stopReplay(); return; }
    replayFrom(playheadIndex() ?? 0);
  });
  latest.addEventListener("click", () => { stopReplay(); setPlayhead(null); });
  /** The point of the row shown nearest a pointer event over the plot. @param {PointerEvent|MouseEvent} event */
  const indexAt = (event) => {
    const over = /** @type {Plot} */ (plot).over;
    const left = over.getBoundingClientRect().left;
    return nearest(/** @type {{row: Row}} */ (shownRow).row.x, /** @type {Plot} */ (plot).posToVal(event.clientX - left, "x"));
  };
  /**
   * The playhead's handlers on the plot's overlay: a press puts the playhead
   * on the nearest point and a drag scrubs it; a double click replays from
   * the point.
   * @param {HTMLElement} over
   */
  const listen = (over) => {
    // A sideways drag with a finger scrubs; a vertical one scrolls the page.
    over.style.touchAction = "pan-y";
    over.style.cursor = "grab";
    const release = () => {
      scrubbing = false;
      over.style.cursor = "grab";
    };
    over.addEventListener("pointerdown", (event) => {
      if (event.button > 0 || !shownRow?.row.x.length) return;
      stopReplay();
      scrubbing = true;
      over.style.cursor = "grabbing";
      try { over.setPointerCapture(event.pointerId); } catch { /* a pointer that is not active */ }
      hint(null);
      setPlayhead(indexAt(event));
    });
    // Before a press, the pointer shows the point that a press would take.
    over.addEventListener("pointermove", (event) => {
      if (!shownRow?.row.x.length) return;
      if (scrubbing) setPlayhead(indexAt(event));
      else if (event.pointerType !== "touch") hint(indexAt(event));
    });
    over.addEventListener("pointerleave", () => hint(null));
    over.addEventListener("pointerup", release);
    over.addEventListener("pointercancel", release);
    over.addEventListener("dblclick", (event) => {
      if (shownRow?.row.x.length) replayFrom(indexAt(event));
    });
  };
  /**
   * The playhead's keys while the plot has focus: the arrows move it to the
   * point of the last or the next change, Home to the first point, End or
   * Escape to the latest point, and Enter or the space bar replays from it
   * or pauses.
   * @param {KeyboardEvent} event
   */
  const onKey = (event) => {
    if (!shownRow?.row.x.length) return;
    const points = changes(shownRow.row.y);
    const k = playheadIndex() ?? shownRow.row.x.length - 1;
    if (event.key === "ArrowLeft") {
      stopReplay();
      setPlayhead(points.filter((j) => j < k).at(-1) ?? 0);
    } else if (event.key === "ArrowRight") {
      stopReplay();
      setPlayhead(points.find((j) => j > k) ?? null);
    } else if (event.key === "Home") {
      stopReplay();
      setPlayhead(0);
    } else if (event.key === "Enter" || event.key === " ") {
      if (replaying !== undefined) stopReplay();
      else replayFrom(playheadIndex() ?? 0);
    } else if (event.key === "End" || event.key === "Escape") {
      stopReplay();
      setPlayhead(null);
    } else return;
    event.preventDefault();
  };
  box.addEventListener("keydown", onKey);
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
    // A playhead belongs to one row; a new row returns it to the latest point.
    const head = model.get("playhead");
    if (head && head.key !== key) {
      stopReplay();
      model.set("playhead", null);
      model.save_changes();
    }
    // With nothing to show, an empty plot of the same size keeps the place,
    // so that the widget does not change height, and the empty message
    // shows over it.
    const row = key === null ? { x: [], y: [] } : /** @type {Row} */ (rows.get(key));
    shownRow = key === null ? null : { key, row };
    const compact = model.get("compact") === true;
    el.dataset.length = String(row.x.length);
    empty.textContent = key === null ? model.get("empty") ?? "" : "";
    empty.hidden = key !== null;
    message.textContent = key !== null && !compact ? row.title ?? "" : "";
    const labels = model.get("labels") ?? { x: "", y: "" };
    // A host can render the widget before it lays it out, when its width is
    // still 0; the plot then takes a default width until the host resizes it.
    const width = box.clientWidth ? Math.max(240, box.clientWidth) : DEFAULT_WIDTH;
    const height = compact ? 120 : 180;
    el.dataset.width = String(width);
    el.dataset.height = String(height);
    const colors = colorsOf(el);
    lastText = colors.text;
    const axis = { stroke: colors.text, grid: { stroke: colors.grid, width: 1 }, ticks: { stroke: colors.grid, width: 1 } };
    plot = new uPlot({
      width, height,
      scales: { x: { time: false } },
      axes: compact ? [{ ...axis, size: 30 }, { ...axis, size: 64 }]
        : [{ ...axis, label: labels.x }, { ...axis, label: labels.y, size: 70 }],
      series: [{}, { stroke: colors.line, width: 1.5, points: { stroke: colors.line, fill: colors.surface } }],
      legend: { show: false },
      // A drag moves the playhead; it does not zoom.  The playhead and the
      // faint line of the point under the pointer take the place of uPlot's
      // cross hair and its mark on the point under the pointer.
      cursor: { drag: { x: false, y: false }, x: false, y: false, points: { show: false } },
      // uPlot sets its scales after it is made, so the playhead takes its
      // place when the plot draws.
      hooks: { draw: [() => place()] },
    }, [row.x, row.y], box);
    plot.over.append(ghost, ghostLabel, line, mark);
    box.append(empty);
    hint(null);
    listen(plot.over);
    place();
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
  // A change of the host's color scheme, which a page makes by an attribute
  // or a class on the document, draws the plot again in the new colors.
  const scheme = typeof MutationObserver === "undefined" ? null : new MutationObserver(() => {
    if (getComputedStyle(el).color !== lastText) draw();
  });
  for (const node of [document.documentElement, document.body]) {
    if (node) scheme?.observe(node, { attributes: true });
  }
  model.on("change:series", onSeries);
  model.on("change:fallback", draw);
  model.on("change:compact", draw);
  model.on("change:playhead", place);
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
    scheme?.disconnect();
    clearTimeout(dwell);
    model.off("change:series", onSeries);
    model.off("change:fallback", draw);
    model.off("change:compact", draw);
    model.off("change:playhead", place);
    stopReplay();
    box.removeEventListener("keydown", onKey);
    model.off("msg:custom", onMessage);
    plot?.destroy();
  };
}

export default { render };
