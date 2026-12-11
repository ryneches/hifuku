// Values on a triangular grid in barycentric coordinates (a ternary heat
// map), as an anywidget front-end module.  A point of the plane is
// X = P3 + l1 (P1 - P3) + l2 (P2 - P3), with barycentric coordinates
// (l1, l2), and cell (i, j) covers l1 in [origin + i cell, origin + (i + 1)
// cell) and l2 likewise.  The key of cell (i, j) is the string "i,j".  The
// model contract is in README.md.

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

/** @param {number[]} values */
function minOf(values) {
  let m = Infinity;
  for (const v of values) if (v < m) m = v;
  return m;
}

/** @param {number[]} values */
function maxOf(values) {
  let m = -Infinity;
  for (const v of values) if (v > m) m = v;
  return m;
}

/**
 * The triangle turned about its centroid so that its longest side is
 * horizontal and the third vertex is above it.  A rotation moves every
 * point of the plane with the vertices, so each cell keeps its barycentric
 * coordinates and its place in the triangle; only the drawing turns.
 * @param {number[][]} vertices  P1, P2, P3 in the plane
 * @returns {number[][]}
 */
export function onLongestSide(vertices) {
  const sides = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
  const length = (/** @type {number[]} */ s) =>
    Math.hypot(vertices[s[1]][0] - vertices[s[0]][0], vertices[s[1]][1] - vertices[s[0]][1]);
  const [p, q, r] = sides.reduce((a, b) => (length(b) > length(a) ? b : a));
  const cx = (vertices[0][0] + vertices[1][0] + vertices[2][0]) / 3;
  const cy = (vertices[0][1] + vertices[1][1] + vertices[2][1]) / 3;
  const angle = Math.atan2(vertices[q][1] - vertices[p][1], vertices[q][0] - vertices[p][0]);
  /** @param {number} theta */
  const turn = (theta) => vertices.map(([x, y]) => {
    const dx = x - cx, dy = y - cy;
    return [cx + dx * Math.cos(theta) - dy * Math.sin(theta), cy + dx * Math.sin(theta) + dy * Math.cos(theta)];
  });
  const level = turn(-angle);
  // The third vertex below the base: a half turn puts it above.
  return level[r][1] >= level[p][1] ? level : turn(Math.PI - angle);
}

/**
 * The geometry of a triangle and its cell grid.
 * @param {number[][]} vertices  P1, P2, P3 in the plane
 * @param {number} origin
 * @param {number} cell
 */
function simplexGeometry(vertices, origin, cell) {
  const [p1, p2, p3] = vertices;
  const a = [p1[0] - p3[0], p1[1] - p3[1]];
  const b = [p2[0] - p3[0], p2[1] - p3[1]];
  const det = a[0] * b[1] - a[1] * b[0];
  /** @param {number} l1 @param {number} l2 */
  const point = (l1, l2) => [p3[0] + l1 * a[0] + l2 * b[0], p3[1] + l1 * a[1] + l2 * b[1]];
  return {
    vertices,
    point,
    /** The four corners of cell (i, j). @param {number} i @param {number} j */
    corners(i, j) {
      const l1 = origin + i * cell, l2 = origin + j * cell;
      return [point(l1, l2), point(l1 + cell, l2), point(l1 + cell, l2 + cell), point(l1, l2 + cell)];
    },
    /** @param {number} i @param {number} j */
    center(i, j) {
      return point(origin + (i + 0.5) * cell, origin + (j + 0.5) * cell);
    },
    /** The cell of a point of the plane. @param {number} x @param {number} y */
    cellOfPoint(x, y) {
      const dx = x - p3[0], dy = y - p3[1];
      const l1 = (dx * b[1] - dy * b[0]) / det;
      const l2 = (a[0] * dy - a[1] * dx) / det;
      return [Math.floor((l1 - origin) / cell), Math.floor((l2 - origin) / cell)];
    },
  };
}

/**
 * The lightness of a color that a canvas gives as its fillStyle, "#rrggbb"
 * or "rgb(a)(r, g, b...)", from 0 for black to 1 for white (the mean of the
 * channels).  An unread color counts as dark.
 * @param {string} color
 */
function lightness(color) {
  const hex = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i.exec(color);
  const rgb = /rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/.exec(color);
  const channels = hex ? hex.slice(1).map((h) => parseInt(h, 16)) : rgb ? rgb.slice(1).map(Number) : [0, 0, 0];
  return (channels[0] + channels[1] + channels[2]) / (3 * 255);
}

/** Stops of a sequential color scale, low to high (viridis). */
const STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

/** @param {number} t  in [0, 1] */
function color(t) {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const k = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - k;
  const c = STOPS[k].map((v, n) => Math.round(v + f * (STOPS[k + 1][n] - v)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/**
 * The numbers of a binary field, from any form a host gives it in.
 * @template {Int32ArrayConstructor|Float32ArrayConstructor} T
 * @param {any} value
 * @param {T} Type
 * @returns {InstanceType<T>}
 */
function numbers(value, Type) {
  if (value instanceof Type) return /** @type {any} */ (value);
  if (value instanceof DataView) {
    const buffer = /** @type {ArrayBuffer} */ (value.buffer);
    return /** @type {any} */ (new Type(buffer, value.byteOffset, value.byteLength / Type.BYTES_PER_ELEMENT));
  }
  if (value instanceof ArrayBuffer) return /** @type {any} */ (new Type(value));
  return /** @type {any} */ (Type.from(value ?? []));
}

/** The drawing size of the chart, in CSS pixels. */
const WIDTH = 720;
const HEIGHT = 620;
/** The outline colors of the hovered and the selected cell. */
const OUTLINE = "#e4572e";
/** The margin of the empty chart around the triangle, as a fraction of its size. */
const MARGIN = 0.25;
/** The automatic gap: none for cells smaller than this many pixels across. */
const GAP_FROM = 12;
/** The automatic gap for larger cells: this fraction of a cell, in these bounds. */
const GAP_FRACTION = 0.05, GAP_MIN = 1, GAP_MAX = 2;
/** The distance of an anchor label from its vertex, in CSS pixels. */
const LABEL_GAP = 6;

/**
 * The drawing of a triangle and its cells on a canvas.  It draws in CSS
 * pixels of a WIDTH x HEIGHT drawing, on a buffer of devicePixelRatio device
 * pixels for each, so that the chart is sharp on a screen of high density.
 * A host that shows the canvas larger than the drawing gets a buffer that
 * grows with it (fitBuffer).
 */
class View {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.ratio = Math.max(1, Number(globalThis.devicePixelRatio) || 1);
    canvas.width = Math.round(WIDTH * this.ratio);
    canvas.height = Math.round(HEIGHT * this.ratio);
    /** @type {ReturnType<typeof simplexGeometry>|null} */
    this.geometry = null;
    /** @type {string[]} */
    this.labels = [];
    /** @type {Map<string, number>} */
    this.values = new Map();
    /** @type {string|null} */
    this.hover = null;
    /** @type {string|null} */
    this.selected = null;
    this.cell = NaN;
    /** The gap field: a number of CSS pixels, or "auto". @type {number|"auto"} */
    this.gap = "auto";
    /** The region of the plane in view, which only grows. @type {{x0: number, x1: number, y0: number, y1: number}|null} */
    this.bounds = null;
    /** The geometry field last taken, so that an unchanged one keeps the view. */
    this.geometryText = "";
  }

  /**
   * Take the geometry field.  A field without three vertices (null, or the
   * empty object that a notebook host gives before the geometry is set)
   * draws nothing.  A new geometry starts the view again from the triangle
   * and its margin.
   * @param {{vertices?: number[][], origin?: number, cell?: number, labels?: string[]}|null} g
   */
  setGeometry(g) {
    const text = JSON.stringify(g ?? null);
    if (text === this.geometryText) return;
    this.geometryText = text;
    const ok = Array.isArray(g?.vertices) && g.vertices.length === 3;
    // A geometry with no cell side (null) is a triangle with no grid yet.
    this.cell = g?.cell === null || g?.cell === undefined ? NaN : Number(g.cell);
    this.geometry = ok ? simplexGeometry(onLongestSide(/** @type {number[][]} */ (g?.vertices)),
      Number(g?.origin ?? 0), this.cell) : null;
    this.labels = ok ? g?.labels ?? [] : [];
    this.bounds = null;
    if (!this.geometry) return;
    const xs = this.geometry.vertices.map((p) => p[0]), ys = this.geometry.vertices.map((p) => p[1]);
    const x0 = minOf(xs), x1 = maxOf(xs), y0 = minOf(ys), y1 = maxOf(ys);
    const mx = MARGIN * (x1 - x0), my = MARGIN * (y1 - y0);
    this.bounds = { x0: x0 - mx, x1: x1 + mx, y0: y0 - my, y1: y1 + my };
  }

  /** @param {Int32Array} cells @param {Float32Array} values */
  setValues(cells, values) {
    this.values = new Map();
    const n = Math.min(values.length, Math.floor(cells.length / 2));
    for (let k = 0; k < n; k++) {
      if (!Number.isNaN(values[k])) this.values.set(`${cells[2 * k]},${cells[2 * k + 1]}`, values[k]);
    }
    // The view grows to hold every cell, and does not shrink, so that the
    // chart does not move as a survey goes on.
    const b = this.bounds, g = this.geometry;
    if (!b || !g || !Number.isFinite(this.cell)) return;
    for (const key of this.values.keys()) {
      const [i, j] = key.split(",").map(Number);
      for (const [x, y] of g.corners(i, j)) {
        b.x0 = Math.min(b.x0, x); b.x1 = Math.max(b.x1, x);
        b.y0 = Math.min(b.y0, y); b.y1 = Math.max(b.y1, y);
      }
    }
  }

  /**
   * The gap between cells, in CSS pixels: the gap field, or, for "auto",
   * none for small cells and a part of the cell for large ones.
   */
  gapPixels() {
    if (typeof this.gap === "number") return Math.max(0, this.gap);
    const g = this.geometry;
    if (!g || !Number.isFinite(this.cell)) return 0;
    const { to } = this.frame();
    const [a, b, , d] = g.corners(0, 0).map(to);
    const across = Math.min(Math.hypot(b[0] - a[0], b[1] - a[1]), Math.hypot(d[0] - a[0], d[1] - a[1]));
    if (!(across >= GAP_FROM)) return 0;
    return Math.min(GAP_MAX, Math.max(GAP_MIN, GAP_FRACTION * across));
  }

  /**
   * The corners of cell (i, j) on the canvas, each side moved half the gap
   * toward the cell's inside, at right angles to it.  The gap between two
   * cells is then centered on their grid line, so a side of the triangle
   * that lies on a grid line lies in the middle of the gaps.
   * @param {number} i
   * @param {number} j
   * @param {number} gap  in CSS pixels
   * @param {(p: number[]) => number[]} to  the plane to the canvas
   */
  insetCorners(i, j, gap, to) {
    const g = /** @type {ReturnType<typeof simplexGeometry>} */ (this.geometry);
    const c = g.corners(i, j).map(to);
    if (!(gap > 0)) return c;
    const a = [c[1][0] - c[0][0], c[1][1] - c[0][1]];      // along l1
    const b = [c[3][0] - c[0][0], c[3][1] - c[0][1]];      // along l2
    const area = Math.abs(a[0] * b[1] - a[1] * b[0]);
    if (!(area > 0)) return c;
    // The sides along b are area / |b| apart, the sides along a area / |a|.
    const fa = Math.min(0.45, (gap / 2) * Math.hypot(b[0], b[1]) / area);
    const fb = Math.min(0.45, (gap / 2) * Math.hypot(a[0], a[1]) / area);
    /** @param {number[]} p @param {number} sa @param {number} sb */
    const move = (p, sa, sb) => [p[0] + sa * fa * a[0] + sb * fb * b[0], p[1] + sa * fa * a[1] + sb * fb * b[1]];
    return [move(c[0], 1, 1), move(c[1], -1, 1), move(c[2], -1, -1), move(c[3], 1, -1)];
  }

  /**
   * Where each anchor label goes, outside the triangle.  When the triangle's
   * base is horizontal, the labels of its two ends are centered below them
   * and the apex label above it; else each label is out from the triangle's
   * center along the line through its vertex.
   * @returns {{x: number, y: number, baseline: CanvasTextBaseline}[]}
   */
  labelPlaces() {
    const g = /** @type {ReturnType<typeof simplexGeometry>} */ (this.geometry);
    const { to } = this.frame();
    const v = g.vertices.map(to);
    const level = (/** @type {number} */ p, /** @type {number} */ q) => Math.abs(v[p][1] - v[q][1]) < 0.5;
    for (const [p, q, r] of [[0, 1, 2], [1, 2, 0], [0, 2, 1]]) {
      // A horizontal base, with the apex above it on the canvas.
      if (level(p, q) && v[r][1] < v[p][1]) {
        const places = [];
        places[p] = { x: v[p][0], y: v[p][1] + LABEL_GAP, baseline: /** @type {CanvasTextBaseline} */ ("top") };
        places[q] = { x: v[q][0], y: v[q][1] + LABEL_GAP, baseline: /** @type {CanvasTextBaseline} */ ("top") };
        places[r] = { x: v[r][0], y: v[r][1] - LABEL_GAP, baseline: /** @type {CanvasTextBaseline} */ ("bottom") };
        return places;
      }
    }
    const cx = (v[0][0] + v[1][0] + v[2][0]) / 3, cy = (v[0][1] + v[1][1] + v[2][1]) / 3;
    return v.map(([x, y]) => {
      const d = Math.hypot(x - cx, y - cy) || 1;
      return { x: x + (2 * LABEL_GAP * (x - cx)) / d, y: y + (2 * LABEL_GAP * (y - cy)) / d,
        baseline: /** @type {CanvasTextBaseline} */ ("middle") };
    });
  }

  /**
   * Size the buffer to the canvas as shown: devicePixelRatio device pixels
   * for each CSS pixel, and more where the canvas is shown wider than the
   * drawing.  True when the buffer changed, which clears it.
   */
  fitBuffer() {
    const shown = this.canvas.clientWidth || WIDTH;
    const ratio = Math.max(1, Number(globalThis.devicePixelRatio) || 1) * Math.max(1, shown / WIDTH);
    const width = Math.round(WIDTH * ratio), height = Math.round(HEIGHT * ratio);
    if (width === this.canvas.width && height === this.canvas.height) return false;
    this.ratio = ratio;
    this.canvas.width = width;
    this.canvas.height = height;
    return true;
  }

  /** The pixels of the canvas as laid out to the drawing's CSS pixels. */
  scale() {
    return this.canvas.clientWidth ? WIDTH / this.canvas.clientWidth : 1;
  }

  /** The transform from the plane to the canvas, fitted to the region in view. */
  frame() {
    const { x0, x1, y0, y1 } = /** @type {NonNullable<View["bounds"]>} */ (this.bounds);
    const width = WIDTH, height = HEIGHT;
    const pad = 20;
    const s = Math.min((width - 2 * pad) / (x1 - x0 || 1), (height - 2 * pad) / (y1 - y0 || 1));
    const ox = (width - s * (x1 - x0)) / 2, oy = (height - s * (y1 - y0)) / 2;
    return {
      /** @param {number[]} p */
      to: (p) => [ox + s * (p[0] - x0), height - (oy + s * (p[1] - y0))],
      /** @param {number} cx @param {number} cy */
      from: (cx, cy) => [(cx - ox) / s + x0, (height - cy - oy) / s + y0],
    };
  }

  draw() {
    const ctx = /** @type {CanvasRenderingContext2D} */ (this.canvas.getContext("2d"));
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    ctx.clearRect(0, 0, WIDTH, HEIGHT);
    const g = this.geometry;
    if (!g) return;
    const { to } = this.frame();
    const vs = [...this.values.values()];
    const low = minOf(vs), span = maxOf(vs) - low || 1;
    /** @param {number[][]} corners */
    const path = (corners) => {
      ctx.beginPath();
      corners.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
    };
    // With a gap, each cell shrinks toward its center; with none, a hairline
    // in the cell's own color closes the seams that antialiasing leaves.
    const gap = this.gapPixels();
    for (const [key, v] of this.values) {
      const [i, j] = key.split(",").map(Number);
      path(this.insetCorners(i, j, gap, to));
      ctx.fillStyle = color((v - low) / span);
      ctx.fill();
      if (gap === 0) {
        ctx.lineWidth = 0.6;
        ctx.strokeStyle = ctx.fillStyle;
        ctx.stroke();
      }
    }
    // The hovered cell has a thin outline; the selected one a thick outline
    // with a white edge inside, which shows on the dark colors too.
    if (this.hover !== null && this.hover !== this.selected && this.values.has(this.hover)) {
      const [i, j] = this.hover.split(",").map(Number);
      path(g.corners(i, j).map(to));
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = OUTLINE;
      ctx.stroke();
    }
    if (this.selected !== null && this.values.has(this.selected)) {
      const [i, j] = this.selected.split(",").map(Number);
      path(g.corners(i, j).map(to));
      ctx.lineWidth = 3;
      ctx.strokeStyle = OUTLINE;
      ctx.stroke();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
    const corners = g.vertices.map(to);
    path(corners);
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#888";
    ctx.stroke();
    const style = getComputedStyle(this.canvas);
    ctx.fillStyle = style.color || "#333";
    // Each label outside the triangle, with a halo of the background so that
    // cells under it do not hide it: the host's --simplex-halo, or else a
    // light halo for dark text and a dark one for light text.
    const text = ctx.fillStyle;
    const halo = style.getPropertyValue("--simplex-halo").trim()
      || (lightness(text) > 0.5 ? "rgb(0 0 0 / 0.75)" : "rgb(255 255 255 / 0.85)");
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    ctx.lineJoin = "round";
    const places = this.labelPlaces();
    this.labels.forEach((name, k) => {
      const at = places[k];
      if (!at) return;
      ctx.textBaseline = at.baseline;
      ctx.lineWidth = 3;
      ctx.strokeStyle = halo;
      ctx.strokeText(name, at.x, at.y);
      ctx.fillStyle = text;
      ctx.fillText(name, at.x, at.y);
    });
  }

  /**
   * The cell under a position in CSS pixels from the canvas's content box.
   * @param {number} cssX
   * @param {number} cssY
   * @returns {[number, number]|null}
   */
  cellAt(cssX, cssY) {
    if (!this.geometry || !Number.isFinite(this.cell)) return null;
    const s = this.scale();
    const [x, y] = this.frame().from(cssX * s, cssY * s);
    return /** @type {[number, number]} */ (this.geometry.cellOfPoint(x, y));
  }

  /**
   * A point of the plane in CSS pixels from the canvas's content box.
   * @param {number[]} point
   */
  toCss(point) {
    const s = this.scale();
    const [x, y] = this.frame().to(point);
    return [x / s, y / s];
  }
}

/** The view of each canvas that render made. */
const views = new WeakMap();

/**
 * The drawing state of a canvas that this module rendered, or undefined.
 * Tests and a host's own code can read it: its geometry, its values by key,
 * and its pixel mapping (cellAt, toCss).
 * @param {HTMLCanvasElement} canvas
 */
function viewOf(canvas) {
  return views.get(canvas);
}

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const canvas = document.createElement("canvas");
  canvas.className = "simplex";
  // The canvas fits the width of its host, up to its drawing size, and keeps
  // its shape; a host's style sheet can still change this.
  canvas.style.width = "100%";
  canvas.style.maxWidth = `${WIDTH}px`;
  canvas.style.height = "auto";
  // Focusable, so that Escape can clear the selection.
  canvas.tabIndex = 0;
  el.replaceChildren(canvas);
  const view = new View(canvas);
  views.set(canvas, view);
  const link = channel(model.get("group"));
  const read = () => {
    const gap = model.get("gap");
    view.gap = typeof gap === "number" ? gap : "auto";
    view.setGeometry(model.get("geometry"));
    view.setValues(numbers(model.get("cells"), Int32Array), numbers(model.get("values"), Float32Array));
    view.draw();
  };
  /** @param {MouseEvent} event */
  const keyAt = (event) => {
    const r = canvas.getBoundingClientRect();
    const cell = view.cellAt(event.clientX - r.left - canvas.clientLeft, event.clientY - r.top - canvas.clientTop);
    if (!cell) return null;
    const key = `${cell[0]},${cell[1]}`;
    return view.values.has(key) ? key : null;
  };
  /** @type {string|null} */
  let last = null;
  /** @param {MouseEvent} event */
  const onMove = (event) => {
    const key = keyAt(event);
    if (key === last) return;
    last = key;
    link.publish({ kind: "hover", key });
  };
  /** Select a cell, or clear the selection with null. @param {string|null} key */
  const select = (key) => {
    model.set("selected", key);
    model.save_changes();
    link.publish({ kind: "select", key });
  };
  /** @param {MouseEvent} event */
  const onClick = (event) => {
    const key = keyAt(event);
    // A click on the selected cell, or where there is no cell, clears the
    // selection; a click on another cell selects it.
    if (key === null || key === view.selected) {
      if (view.selected !== null) select(null);
    } else {
      select(key);
    }
  };
  /** @param {KeyboardEvent} event */
  const onKey = (event) => {
    if (event.key === "Escape" && view.selected !== null) select(null);
  };
  const off = link.subscribe((event) => {
    if (event.kind === "hover") view.hover = event.key;
    else view.selected = event.key;
    view.draw();
  });
  read();
  const fields = ["geometry", "cells", "values", "gap"];
  for (const f of fields) model.on(`change:${f}`, read);
  canvas.addEventListener("mousemove", onMove);
  canvas.addEventListener("click", onClick);
  canvas.addEventListener("keydown", onKey);
  // A canvas shown at a new size gets a buffer for that size, and is drawn
  // again.
  const resized = typeof ResizeObserver === "undefined" ? null
    : new ResizeObserver(() => { if (view.fitBuffer()) view.draw(); });
  resized?.observe(canvas);
  return () => {
    resized?.disconnect();
    off();
    for (const f of fields) model.off(`change:${f}`, read);
    canvas.removeEventListener("mousemove", onMove);
    canvas.removeEventListener("click", onClick);
    canvas.removeEventListener("keydown", onKey);
  };
}

export default { render };
export { simplexGeometry, viewOf };
