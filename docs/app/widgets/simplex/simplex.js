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

/**
 * Shepard's density radius, as hifuku.utils.density_radius: pi r^2 = 7 A / N,
 * so that about seven points fall within it.
 * @param {number} n
 * @param {number} area
 */
export function densityRadius(n, area) {
  return Math.sqrt((7 * area) / (Math.PI * Math.max(Math.trunc(n), 1)));
}

/**
 * n values from start to stop, as numpy.linspace.
 * @param {number} start
 * @param {number} stop
 * @param {number} n
 */
export function linspace(start, stop, n) {
  const out = new Float64Array(n);
  const step = (stop - start) / (n - 1);
  for (let k = 0; k < n; k++) out[k] = start + k * step;
  if (n > 1) out[n - 1] = stop;
  return out;
}

/**
 * Wendland's compactly supported C2 function (1 - r)^4 (4 r + 1) on [0, 1]
 * and zero beyond, as hifuku.utils.wendland_weight.  Derived in
 * docs/theory/algebra/wendland1995rbf-shepard1968-smoothed-surface.py.
 * @param {number} r  the distance over the support
 */
export function wendlandWeight(r) {
  const inside = Math.max(0, 1 - r);
  return inside ** 4 * (4 * r + 1);
}

/**
 * A smoothed surface of scattered values on the grid of xs by ys, as
 * hifuku.utils.wendland_grid: each grid point is Shepard's normalized average
 * of the samples within support of it, weighted by Wendland's C2 function of
 * the distance over the support.  It smooths the values rather than passing
 * through them.  The result is row by row (ys) of columns (xs), NaN where no
 * sample lies within the support.
 * @param {number[][]} points  [x, y] of each sample
 * @param {ArrayLike<number>} values
 * @param {Float64Array} xs
 * @param {Float64Array} ys
 * @param {number} support
 */
export function wendlandGrid(points, values, xs, ys, support) {
  const out = new Float64Array(xs.length * ys.length).fill(NaN);
  if (points.length === 0 || !(support > 0)) return out;
  /** @type {Map<string, number[]>} */
  const buckets = new Map();
  points.forEach(([x, y], k) => {
    const key = `${Math.floor(x / support)},${Math.floor(y / support)}`;
    const list = buckets.get(key);
    if (list) list.push(k); else buckets.set(key, [k]);
  });
  for (let row = 0; row < ys.length; row++) {
    const y = ys[row];
    for (let col = 0; col < xs.length; col++) {
      const x = xs[col];
      const bx = Math.floor(x / support), by = Math.floor(y / support);
      let sw = 0, swv = 0;
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (const k of buckets.get(`${bx + dx},${by + dy}`) ?? []) {
            const d = Math.hypot(points[k][0] - x, points[k][1] - y);
            if (d > support) continue;
            const w = wendlandWeight(d / support);
            sw += w;
            swv += w * values[k];
          }
        }
      }
      if (sw > 0) out[row * xs.length + col] = swv / sw;
    }
  }
  return out;
}

/** The grid side of the contour view's field, as hifuku's Archive.surface. */
const CONTOUR_GRID = 200;
/** The number of bands of the contour view, between the lowest and the highest elite. */
const CONTOUR_BANDS = 12;

/** Stops of a sequential color scale, low to high (viridis). */
const STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];

/** The color of t on the scale, as [r, g, b]. @param {number} t  in [0, 1] */
function rgbOf(t) {
  const x = Math.min(1, Math.max(0, t)) * (STOPS.length - 1);
  const k = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - k;
  return STOPS[k].map((v, n) => Math.round(v + f * (STOPS[k + 1][n] - v)));
}

/** @param {number} t  in [0, 1] */
function color(t) {
  const c = rgbOf(t);
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

/**
 * The color scale is one row, so that it fits the margin of the home view:
 * the label at the left, then the bar, with the ticks under it.  The length
 * of the bar, the side padding, the font size of the ticks and of the
 * label, and the height of the scale, in CSS pixels.
 */
const SCALE_BAR = 150, SCALE_PAD = 8, SCALE_FONT = 10, SCALE_LABEL_FONT = 11, SCALE_HEIGHT = 28;
/** The top of the bar and its thickness, and the baseline of the tick labels, in CSS pixels. */
const SCALE_BAR_TOP = 6, SCALE_BAR_THICK = 6, SCALE_TICK_BASE = 25;
/** The scale's default distance from the bottom edge, in CSS pixels. */
const SCALE_OFFSET = 4;
/** The width of a character, as a fraction of the font size, for the test of overlap and the label's width. */
const SCALE_CHAR = 0.62;
/** The least space between two tick labels, in CSS pixels. */
const SCALE_GAP = 6;

/**
 * Round values from low to high for the ticks of a color scale `length`
 * pixels long: the multiples, within [low, high], of a step of 1, 2 or 5
 * times a power of ten.  The step is the smallest at which the labels do not
 * touch: two ticks are at least the widest label apart, at `charWidth`
 * pixels a character, plus `gap`.  The text of each tick has the decimals of
 * the step and no more, with a minus sign for a negative value.  A range of
 * one value has one tick, with two decimals.
 * @param {number} low @param {number} high
 * @param {number} [length] @param {number} [charWidth] @param {number} [gap]
 * @returns {{value: number, text: string}[]}
 */
export function niceTicks(low, high, length = SCALE_BAR, charWidth = SCALE_FONT * SCALE_CHAR, gap = SCALE_GAP) {
  if (!(Number.isFinite(low) && Number.isFinite(high))) return [];
  if (!(high > low)) return [{ value: low, text: tickText(low, 2) }];
  const span = high - low;
  /** @type {{value: number, text: string}[]} */
  let best = [];
  let power = 10 ** Math.ceil(Math.log10(span));
  // The steps, largest first: each power of ten, then half and a fifth of
  // it, down to the first whose labels would touch.
  for (let k = 0; k < 64; k++) {
    for (const f of [1, 0.5, 0.2]) {
      const step = power * f;
      const first = Math.ceil(low / step - 1e-9), last = Math.floor(high / step + 1e-9);
      const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
      const ticks = Array.from({ length: Math.max(0, last - first + 1) }, (_, n) => {
        const value = (first + n) * step;
        return { value, text: tickText(value, decimals) };
      });
      const widest = Math.max(0, ...ticks.map((t) => t.text.length)) * charWidth;
      if (ticks.length > 1 && (length * step) / span < widest + gap) return best;
      if (ticks.length) best = ticks;
    }
    power /= 10;
  }
  return best;
}

/**
 * A tick value with a fixed number of decimals and a true minus sign.
 * @param {number} value @param {number} decimals
 */
function tickText(value, decimals) {
  const text = Math.abs(value).toFixed(decimals);
  return value < 0 && Number(text) !== 0 ? `−${text}` : text;
}

/**
 * The numbers of a binary field, from any form a host gives it in.
 * @template {Int32ArrayConstructor|Float32ArrayConstructor|Float64ArrayConstructor} T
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

/**
 * The size of the chart, in CSS pixels, before it is shown, and its greatest
 * width while the host does not set one.
 */
const WIDTH = 720;
const HEIGHT = 620;
/** The least and the greatest height of the drawing, as a fraction of its width. */
const ASPECT_MIN = 0.25, ASPECT_MAX = 4;
/** The outline colors of the hovered and the selected cell. */
const OUTLINE = "#e4572e";
/**
 * The home view holds the triangle grown outward by this many niches on
 * each side: a barycentric coordinate down to -CHART_REACH_CELLS cells.  The
 * shipped synthetic surveys place no elite deeper than 2 niches outside the
 * triangle.  A filled niche beyond it grows the view.
 */
const CHART_REACH_CELLS = 3;
/**
 * On a drawing narrower than NARROW_PX CSS pixels, such as a phone held
 * upright, the home view holds the triangle grown by CHART_REACH_NARROW_CELLS
 * niches, so that the chart is larger.  The shipped synthetic surveys place
 * no elite deeper than that.
 */
const CHART_REACH_NARROW_CELLS = 2, NARROW_PX = 480;
/**
 * The margin around the home view at its top and bottom, and at its sides,
 * in CSS pixels.  The top and the bottom hold what a host lays over the
 * chart's edges, such as the color scale; the sides hold only a little
 * room, as the anchor labels are inside the home view.
 */
const CHART_MARGIN_PX = 28, CHART_SIDE_MARGIN_PX = 12;
/** The least and the greatest zoom, against the home view. */
const ZOOM_MIN = 0.5, ZOOM_MAX = 64;
/** The zoom of one press of a zoom button or key, and the pan of one arrow key, in CSS pixels. */
const ZOOM_STEP = 1.5, PAN_STEP = 48;
/** The zoom of a wheel, per pixel of its delta. */
const WHEEL_ZOOM = 0.002;
/** A press that moves farther than this, in CSS pixels, pans the chart and is not a click. */
const DRAG_PX = 4;
/** How long after the last pan or zoom the contour map is drawn again at the new scale. */
const CONTOUR_SETTLE_MS = 150;
/**
 * How far the contour map reaches past each edge of the buffer, as a part of
 * the buffer's width and height: a pan of up to this part of the view, or a
 * zoom out by up to 1 + 2 times it, shows the map until it is drawn again.
 */
const CONTOUR_MARGIN = 0.5;
/** The radius of a pin, and how near a click must come to one, in CSS pixels. */
const PIN_RADIUS = 3.5, PIN_HIT = 8;
/**
 * The display modes of the anchor frame, in the order a click on its button
 * gives them: hidden, the anchors' points, the points with the anchors'
 * names, and those with the triangle.  An anchor sits at a vertex of the
 * triangle, as its barycentric coordinates are those of the vertex.
 */
const FRAME_MODES = ["hidden", "points", "labeled", "full"];
/** @type {Record<string, string>} */
const FRAME_MODE_NAMES = { hidden: "hidden", points: "shown", labeled: "shown with names",
  full: "shown with names and the triangle" };
/**
 * The look of the anchor frame, which marks the chart's reference and not
 * data, as the axes of a plot do: the text color at a lower opacity, the
 * triangle dashed and stopping short of each anchor, and each anchor a ring.
 * Sizes are in CSS pixels.
 */
const FRAME_LINE_ALPHA = 0.4, FRAME_MARK_ALPHA = 0.75, FRAME_DASH = [4, 4];
const FRAME_MARK_RADIUS = 4, FRAME_MARK_WIDTH = 1.25, FRAME_GAP = 6, FRAME_FONT_PX = 11;
/** The layer id of the anchors' points as pins: pin {layer: FRAME_PIN, index: k} is anchor k. */
export const FRAME_PIN = "#anchors";
/**
 * The display modes of a layer of trees, in the order a click on its icon
 * cycles through them, as a map's layers cycle.
 */
const LAYER_MODES = ["hidden", "visible", "labeled", "trajectory", "labeled-trajectory"];
/** What each mode is called, for a layer icon's title. */
const LAYER_MODE_NAMES = { hidden: "hidden", visible: "shown", labeled: "shown with labels",
  trajectory: "shown as a trajectory", "labeled-trajectory": "shown as a trajectory with labels" };
/**
 * A layer of trees over the elites: its id, its label (a file's name), its
 * color, the places of its trees (lambda1, lambda2) in file order, NaN for a
 * tree with no place, and its display mode (LAYER_MODES).
 * @typedef {{id: string, label: string, color: string, points: ArrayLike<number>, mode: string}} Layer
 */
/** The automatic gap: none for cells smaller than this many pixels across. */
const GAP_FROM = 12;
/** The automatic gap for larger cells: this fraction of a cell, in these bounds. */
const GAP_FRACTION = 0.05, GAP_MIN = 1, GAP_MAX = 2;
/** The distance of an anchor label from its vertex, in CSS pixels. */
const LABEL_GAP = 6;

/**
 * The drawing of a triangle and its cells on a canvas.  It draws in the CSS
 * pixels of the canvas as shown, on a buffer of devicePixelRatio device
 * pixels for each, so that the chart is sharp on a screen of high density
 * and its lines, labels and margin have the same size on every screen.  The
 * drawing has the shape the canvas is shown at: WIDTH x HEIGHT until it is
 * shown, that shape while the canvas's height follows its buffer, and the
 * host's shape when the host sets the height (fitBuffer).
 */
class View {
  /** @param {HTMLCanvasElement} canvas */
  constructor(canvas) {
    this.canvas = canvas;
    this.ratio = Math.max(1, Number(globalThis.devicePixelRatio) || 1);
    /** The drawing size, in CSS pixels. */
    this.width = WIDTH;
    this.height = HEIGHT;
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
    /**
     * The room at each edge of the drawing that something laid over it takes,
     * in CSS pixels, such as the color scale.  The home view keeps out of it,
     * and out of CHART_MARGIN_PX where that is more.
     */
    this.insets = { top: 0, right: 0, bottom: 0, left: 0 };
    /** The reach, in niches, of the home view's region as last set. */
    this.boundsReach = CHART_REACH_CELLS;
    /** The geometry field last taken, so that an unchanged one keeps the view. */
    this.geometryText = "";
    /** The view: the filled cells, or a contour map of their values. @type {"cells"|"contour"} */
    this.mode = "cells";
    /**
     * The contour map drawn last, until the values, geometry or buffer change,
     * and the pan and zoom it was drawn at.
     * @type {HTMLCanvasElement|null}
     */
    this.contour = null;
    /** The pan and zoom the map was drawn at, and its margin in buffer pixels. @type {{k: number, dx: number, dy: number, mx: number, my: number}} */
    this.contourAt = { k: 1, dx: 0, dy: 0, mx: 0, my: 0 };
    /** The smoothed field of the values, until the values or geometry change. @type {any} */
    this.field = null;
    /**
     * The pan and zoom: the drawing of the home view, scaled by k about the
     * origin of the canvas and moved by (dx, dy) CSS pixels.
     */
    this.zoom = { k: 1, dx: 0, dy: 0 };
    /** @type {ReturnType<typeof setTimeout>|undefined} */
    this.settle = undefined;
    /** Called after each draw. @type {(() => void)|null} */
    this.onDrawn = null;
    /** The place of each cell's elite, (lambda1, lambda2), by key. @type {Map<string, number[]>} */
    this.places = new Map();
    /** The contour view's support, as a multiple of Shepard's density radius. */
    this.support = 1;
    /** Whether the elites, layer 0, are drawn. */
    this.elites = true;
    /**
     * The layers of trees over the elites, each a set of pins at the trees'
     * places (lambda1, lambda2, NaN for a tree with no place), in file order.
     * @type {Layer[]}
     */
    this.layers = [];
    /** The selected pin, by its layer's id and its index. @type {{layer: string, index: number}|null} */
    this.pin = null;
    /** The links between elites, as cell keys i0, j0, i1, j1 for each. @type {Int32Array} */
    this.links = new Int32Array(0);
    /** Whether the links are drawn. */
    this.linksShown = false;
    /** The display mode of the anchor frame (FRAME_MODES). */
    this.frameMode = "full";
  }

  /**
   * The point of a cell's elite on the chart: its place, or the cell's
   * center when its place is not known.
   * @param {string} key
   */
  elitePoint(key) {
    const g = /** @type {any} */ (this.geometry);
    const place = this.places.get(key);
    if (place) return g.point(place[0], place[1]);
    const [i, j] = key.split(",").map(Number);
    return g.center(i, j);
  }

  /**
   * Take the geometry field.  A field without three vertices (null, or the
   * empty object that a notebook host gives before the geometry is set)
   * draws nothing.  A new geometry starts the view again from the home view
   * (the triangle grown by CHART_REACH_CELLS niches), with no pan or zoom.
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
    this.contour = null;
    this.field = null;
    this.zoom = { k: 1, dx: 0, dy: 0 };
    this.resetBounds();
  }

  /** The niches by which the home view grows the triangle, for the drawing's width. */
  reachCells() {
    return this.width < NARROW_PX ? CHART_REACH_NARROW_CELLS : CHART_REACH_CELLS;
  }

  /**
   * Set the home view's region: the triangle grown outward by reachCells
   * niches, each barycentric coordinate down to -reach, and grown to hold
   * every cell with a value.  Without a grid it is the triangle itself.
   */
  resetBounds() {
    this.boundsReach = this.reachCells();
    if (!this.geometry) { this.bounds = null; return; }
    const r = Number.isFinite(this.cell) ? this.boundsReach * this.cell : 0;
    const plane = this.geometry;
    const reach = [plane.point(1 + 2 * r, -r), plane.point(-r, 1 + 2 * r), plane.point(-r, -r)];
    const xs = reach.map((p) => p[0]), ys = reach.map((p) => p[1]);
    this.bounds = { x0: minOf(xs), x1: maxOf(xs), y0: minOf(ys), y1: maxOf(ys) };
    this.growBounds();
  }

  /** Grow the home view's region to hold every cell with a value. */
  growBounds() {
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

  /** True when the view is the home view, with no pan or zoom. */
  atHome() {
    const { k, dx, dy } = this.zoom;
    return k === 1 && dx === 0 && dy === 0;
  }

  /** Return to the home view. */
  home() {
    this.zoom = { k: 1, dx: 0, dy: 0 };
  }

  /**
   * Zoom by factor f about a point of the drawing, in its CSS pixels, so that
   * the point stays where it is.  The zoom stays within ZOOM_MIN and ZOOM_MAX.
   * @param {number} f @param {number} x @param {number} y
   */
  zoomAt(f, x, y) {
    const { k, dx, dy } = this.zoom;
    const next = Math.min(ZOOM_MAX, Math.max(ZOOM_MIN, k * f));
    const s = next / k;
    this.zoom = { k: next, dx: x - s * (x - dx), dy: y - s * (y - dy) };
  }

  /** Move the drawing by (x, y) of its CSS pixels. @param {number} x @param {number} y */
  panBy(x, y) {
    this.zoom = { ...this.zoom, dx: this.zoom.dx + x, dy: this.zoom.dy + y };
  }

  /**
   * @param {Int32Array} cells
   * @param {Float32Array} values
   * @param {Float32Array} [places]  (lambda1, lambda2) of each cell's elite, in the order of cells; NaN where not known
   */
  setValues(cells, values, places = new Float32Array(0)) {
    this.values = new Map();
    this.places = new Map();
    this.contour = null;
    this.field = null;
    const n = Math.min(values.length, Math.floor(cells.length / 2));
    for (let k = 0; k < n; k++) {
      if (Number.isNaN(values[k])) continue;
      const key = `${cells[2 * k]},${cells[2 * k + 1]}`;
      this.values.set(key, values[k]);
      if (2 * k + 1 < places.length && !Number.isNaN(places[2 * k]) && !Number.isNaN(places[2 * k + 1])) {
        this.places.set(key, [places[2 * k], places[2 * k + 1]]);
      }
    }
    // The view grows to hold every cell, and does not shrink, so that the
    // chart does not move as a survey goes on.
    this.growBounds();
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
   * The contour map of the values, as a canvas of the buffer's size, or null
   * when there is nothing to contour.  The elites are a cloud of points,
   * each at its place on the chart (the places field), or at its cell's
   * center when its place is not known.  Their values are smoothed onto a
   * grid of CONTOUR_GRID by CONTOUR_GRID points by Shepard's normalized
   * average with Wendland's C2 weight (wendlandGrid, as Archive.surface with
   * method "wendland"), with a support of the support field times
   * Shepard's density radius of the area the cells span.  The grid reaches
   * the support past the outermost elites, and is masked where no elite lies
   * within it, so the map covers the union of discs of that radius around
   * the elites: it bridges empty cells inside the cloud and ends a support
   * from its edge.  The grid is read at each pixel by bilinear
   * interpolation.  A pixel takes the color of its band, one of
   * CONTOUR_BANDS equal steps from the lowest value to the highest; a pixel
   * whose band differs from the next one's is darker, which draws the
   * contour lines.  A small dot marks each elite.  The smoothed field is kept
   * until the values or the geometry change, and the map until then, or
   * until the buffer, the pan or the zoom change.
   * @returns {HTMLCanvasElement|null}
   */
  contourMap() {
    if (this.contour) return this.contour;
    const field = this.contourField();
    if (!field) return null;
    const { points, grid, x0, x1, y0, y1, n, low, span, supported } = field;
    // The map reaches CONTOUR_MARGIN of the buffer past each edge, so that
    // a pan or a zoom out, which moves this map until it settles, shows the
    // map there and not empty space.
    const mx = Math.round(CONTOUR_MARGIN * this.canvas.width), my = Math.round(CONTOUR_MARGIN * this.canvas.height);
    const width = this.canvas.width + 2 * mx, height = this.canvas.height + 2 * my;
    const { from } = this.frame();
    const band = new Int16Array(width * height).fill(-1);
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const [x, y] = from((col - mx + 0.5) / this.ratio, (row - my + 0.5) / this.ratio);
        const u = ((x - x0) / (x1 - x0)) * (n - 1), v = ((y - y0) / (y1 - y0)) * (n - 1);
        if (!(u >= 0 && v >= 0 && u <= n - 1 && v <= n - 1)) continue;
        const i = Math.min(n - 2, Math.floor(u)), j = Math.min(n - 2, Math.floor(v));
        const fu = u - i, fv = v - j;
        const corner = [grid[j * n + i], grid[j * n + i + 1], grid[(j + 1) * n + i], grid[(j + 1) * n + i + 1]];
        const weight = [(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv];
        const valid = corner.map((value) => !Number.isNaN(value));
        const all = valid.every(Boolean);
        // Inside the support every corner has a value.  At its edge, where
        // some corners are masked, the pixel is in the map when an elite
        // lies within the radius of it, and takes the bilinear average of
        // the corners that have a value; this keeps the edge a smooth arc.
        if (!all && (!valid.some(Boolean) || !supported(x, y))) continue;
        let sum = 0, total = 0;
        for (let k = 0; k < 4; k++) {
          if (!valid[k]) continue;
          sum += weight[k] * corner[k];
          total += weight[k];
        }
        if (!(total > 0)) continue;
        const value = sum / total;
        band[row * width + col] = Math.min(CONTOUR_BANDS - 1, Math.max(0, Math.floor(((value - low) / span) * CONTOUR_BANDS)));
      }
    }
    const colors = Array.from({ length: CONTOUR_BANDS }, (_, k) => rgbOf((k + 0.5) / CONTOUR_BANDS));
    const map = document.createElement("canvas");
    map.width = width;
    map.height = height;
    const ctx = /** @type {CanvasRenderingContext2D} */ (map.getContext("2d"));
    const image = ctx.createImageData(width, height);
    for (let p = 0; p < band.length; p++) {
      const k = band[p];
      if (k < 0) continue;
      const col = p % width;
      const right = col + 1 < width ? band[p + 1] : k, below = p + width < band.length ? band[p + width] : k;
      const edge = (right >= 0 && right !== k) || (below >= 0 && below !== k);
      const [r, gr, bl] = colors[k];
      const shade = edge ? 0.55 : 1;
      image.data[4 * p] = r * shade;
      image.data[4 * p + 1] = gr * shade;
      image.data[4 * p + 2] = bl * shade;
      image.data[4 * p + 3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    // A dot at each elite, so that the map shows where its values come from.
    const { to } = this.frame();
    ctx.setTransform(this.ratio, 0, 0, this.ratio, mx, my);
    ctx.fillStyle = "rgb(0 0 0 / 0.55)";
    ctx.strokeStyle = "rgb(255 255 255 / 0.6)";
    ctx.lineWidth = 0.6;
    for (const point of points) {
      const [x, y] = to(point);
      ctx.beginPath();
      ctx.arc(x, y, 1.6, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
    this.contour = map;
    this.contourAt = { ...this.zoom, mx, my };
    return map;
  }

  /**
   * The smoothed field of the values in the plane, for contourMap, or null
   * when there is nothing to contour.
   */
  contourField() {
    if (this.field) return this.field;
    const g = this.geometry;
    if (!g || this.values.size < 3 || !Number.isFinite(this.cell)) return null;
    const keys = [...this.values.keys()];
    // Each elite at its place on the chart, or at its cell's center when its
    // place is not known.
    const points = keys.map((key) => this.elitePoint(key));
    const vals = keys.map((key) => /** @type {number} */ (this.values.get(key)));
    // The support: the support factor times Shepard's density radius over
    // the area that the filled cells span (the box of their corners), so that
    // a row of cells has an area too.
    const corners = keys.flatMap((key) => {
      const [i, j] = key.split(",").map(Number);
      return g.corners(i, j);
    });
    const cx = corners.map((p) => p[0]), cy = corners.map((p) => p[1]);
    const support = this.support
      * densityRadius(points.length, (maxOf(cx) - minOf(cx)) * (maxOf(cy) - minOf(cy)));
    if (!(support > 0)) return null;
    // The grid reaches the support past the outermost elites, so that the
    // field ends where the support ends, not at a box.
    const px = points.map((p) => p[0]), py = points.map((p) => p[1]);
    const x0 = minOf(px) - support, x1 = maxOf(px) + support;
    const y0 = minOf(py) - support, y1 = maxOf(py) + support;
    const n = CONTOUR_GRID;
    const grid = wendlandGrid(points, vals, linspace(x0, x1, n), linspace(y0, y1, n), support);
    const low = minOf(vals), span = maxOf(vals) - low || 1;
    // The elites in buckets of side support, for the test at the edge of the
    // support in contourMap.
    /** @type {Map<string, number[][]>} */
    const buckets = new Map();
    for (const p of points) {
      const key = `${Math.floor(p[0] / support)},${Math.floor(p[1] / support)}`;
      const list = buckets.get(key);
      if (list) list.push(p); else buckets.set(key, [p]);
    }
    /**
     * True when an elite lies within the support of (x, y).  The weight is
     * zero at the support itself, so the test is strict.
     * @param {number} x @param {number} y
     */
    const supported = (x, y) => {
      const bx = Math.floor(x / support), by = Math.floor(y / support);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (const p of buckets.get(`${bx + dx},${by + dy}`) ?? []) {
            if (Math.hypot(p[0] - x, p[1] - y) < support) return true;
          }
        }
      }
      return false;
    };
    this.field = { points, grid, x0, x1, y0, y1, n, low, span, supported };
    return this.field;
  }

  /**
   * Size the drawing and its buffer to the canvas as shown: the drawing to
   * the canvas's CSS pixels, and the buffer to devicePixelRatio device pixels
   * for each.  The drawing takes the shape of the canvas as shown, within
   * ASPECT_MIN and ASPECT_MAX, or keeps its shape while the canvas has no
   * height yet.  A change of less than a pixel is not taken, so that a height
   * that follows the buffer keeps its shape.  True when the buffer changed,
   * which clears it.
   */
  fitBuffer() {
    const shownWidth = this.canvas.clientWidth, shownHeight = this.canvas.clientHeight;
    if (shownWidth > 0) {
      const aspect = shownHeight > 0 ? Math.min(ASPECT_MAX, Math.max(ASPECT_MIN, shownHeight / shownWidth))
        : this.height / this.width;
      if (Math.abs(shownWidth - this.width) >= 1 || Math.abs(shownWidth * aspect - this.height) >= 1) {
        this.width = Math.round(shownWidth);
        this.height = Math.round(this.width * aspect);
      }
    }
    // A width across NARROW_PX changes the home view's reach.
    if (this.reachCells() !== this.boundsReach) this.resetBounds();
    const ratio = Math.max(1, Number(globalThis.devicePixelRatio) || 1);
    const width = Math.round(this.width * ratio), height = Math.round(this.height * ratio);
    if (width === this.canvas.width && height === this.canvas.height) return false;
    this.ratio = ratio;
    this.canvas.width = width;
    this.canvas.height = height;
    this.contour = null;
    return true;
  }

  /** The pixels of the canvas as laid out to the drawing's CSS pixels. */
  scale() {
    return this.canvas.clientWidth ? this.width / this.canvas.clientWidth : 1;
  }

  /**
   * The transform from the plane to the canvas: the home view fitted to the
   * drawing within CHART_MARGIN_PX of its edges, or within the insets where
   * they are more, and centered in the room between them; then the pan and
   * zoom.
   */
  frame() {
    const { x0, x1, y0, y1 } = /** @type {NonNullable<View["bounds"]>} */ (this.bounds);
    const width = this.width, height = this.height;
    const left = Math.max(CHART_SIDE_MARGIN_PX, this.insets.left);
    const right = Math.max(CHART_SIDE_MARGIN_PX, this.insets.right);
    const top = Math.max(CHART_MARGIN_PX, this.insets.top), bottom = Math.max(CHART_MARGIN_PX, this.insets.bottom);
    const s = Math.max(0, Math.min((width - left - right) / (x1 - x0 || 1), (height - top - bottom) / (y1 - y0 || 1)));
    // oy is from the bottom edge, as the plane's y grows upward.
    const ox = left + (width - left - right - s * (x1 - x0)) / 2;
    const oy = bottom + (height - top - bottom - s * (y1 - y0)) / 2;
    const { k, dx, dy } = this.zoom;
    return {
      /** @param {number[]} p */
      to: (p) => [k * (ox + s * (p[0] - x0)) + dx, k * (height - (oy + s * (p[1] - y0))) + dy],
      /** @param {number} cx @param {number} cy */
      from: (cx, cy) => {
        const hx = (cx - dx) / k, hy = (cy - dy) / k;
        return [(hx - ox) / s + x0, (height - hy - oy) / s + y0];
      },
    };
  }

  /**
   * Draw the contour map again at the pan and zoom of the view, once they
   * have been still for CONTOUR_SETTLE_MS.  Until then draw() moves and
   * scales the map last drawn.
   */
  settleContour() {
    clearTimeout(this.settle);
    if (this.mode !== "contour") return;
    this.settle = setTimeout(() => {
      this.contour = null;
      this.draw();
    }, CONTOUR_SETTLE_MS);
  }

  /** Draw the chart, then call onDrawn, which a host part such as the color scale follows. */
  draw() {
    this.paint();
    this.onDrawn?.();
  }

  /**
   * The range of the color scale: the lowest value and the span to the
   * highest, as draw and contourMap map values to colors.  A span of zero
   * counts as 1.  Null with no values.
   */
  range() {
    if (this.values.size === 0) return null;
    const vs = [...this.values.values()];
    const low = minOf(vs);
    return { low, high: maxOf(vs), span: maxOf(vs) - low || 1 };
  }

  paint() {
    const ctx = /** @type {CanvasRenderingContext2D} */ (this.canvas.getContext("2d"));
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    ctx.clearRect(0, 0, this.width, this.height);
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
    if (!this.elites) {
      // The elites' layer is hidden: no cells and no contour map.
    } else if (this.mode === "contour") {
      // The contour map, drawn once for each set of values, size of the
      // canvas, and pan and zoom, and then copied.  A map drawn at another
      // pan and zoom is moved and scaled to this one, until settleContour
      // draws it again.
      const map = this.contourMap();
      if (map) {
        const was = this.contourAt, now = this.zoom;
        const f = now.k / was.k;
        ctx.save();
        ctx.setTransform(f, 0, 0, f, this.ratio * (now.dx - f * was.dx), this.ratio * (now.dy - f * was.dy));
        // The map's margin lies outside the buffer, past each edge.
        ctx.drawImage(map, -was.mx, -was.my);
        ctx.restore();
      }
    } else {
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
    }
    // The hovered cell has a thin outline; the selected one a thick outline
    // with a white edge inside, which shows on the dark colors too.
    if (this.elites && this.hover !== null && this.hover !== this.selected && this.values.has(this.hover)) {
      const [i, j] = this.hover.split(",").map(Number);
      path(g.corners(i, j).map(to));
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = OUTLINE;
      ctx.stroke();
    }
    if (this.elites && this.selected !== null && this.values.has(this.selected)) {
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
    if (this.frameMode === "full") this.paintTriangle(ctx, corners);
    this.paintLinks(ctx, to);
    this.paintLayers(ctx, to);
    this.paintFrame(ctx, corners);
  }

  /**
   * Draw the frame's triangle under the elites' links and the layers: each
   * side dashed, in the text color at FRAME_LINE_ALPHA, and stopping
   * FRAME_GAP short of the ring of each anchor at its ends.
   * @param {CanvasRenderingContext2D} ctx @param {number[][]} corners  the vertices on the canvas
   */
  paintTriangle(ctx, corners) {
    const s = this.scale();
    const gap = (FRAME_MARK_RADIUS + FRAME_GAP) * s;
    ctx.save();
    ctx.beginPath();
    for (let k = 0; k < 3; k++) {
      const a = corners[k], b = corners[(k + 1) % 3];
      const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
      if (length <= 2 * gap) continue;
      const ux = (b[0] - a[0]) / length, uy = (b[1] - a[1]) / length;
      ctx.moveTo(a[0] + gap * ux, a[1] + gap * uy);
      ctx.lineTo(b[0] - gap * ux, b[1] - gap * uy);
    }
    ctx.setLineDash(FRAME_DASH.map((d) => d * s));
    ctx.lineWidth = s;
    ctx.strokeStyle = getComputedStyle(this.canvas).color || "#333";
    ctx.globalAlpha = FRAME_LINE_ALPHA;
    ctx.stroke();
    ctx.restore();
  }

  /**
   * Draw the anchors of the frame over the layers, as its mode asks: each
   * anchor a ring at its vertex, and its name outside the triangle, both in
   * the text color at FRAME_MARK_ALPHA.  Each has a halo of the background
   * so that cells under it do not hide it: the host's --simplex-halo, or
   * else a light halo for dark text and a dark one for light text.  The
   * selected anchor has a ring of the outline color.
   * @param {CanvasRenderingContext2D} ctx @param {number[][]} corners  the vertices on the canvas
   */
  paintFrame(ctx, corners) {
    if (this.frameMode === "hidden") return;
    const s = this.scale();
    const style = getComputedStyle(this.canvas);
    const text = style.color || "#333";
    const halo = style.getPropertyValue("--simplex-halo").trim()
      || (lightness(text) > 0.5 ? "rgb(0 0 0 / 0.75)" : "rgb(255 255 255 / 0.85)");
    const r = FRAME_MARK_RADIUS * s;
    ctx.save();
    corners.forEach(([x, y], k) => {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.globalAlpha = 1;
      ctx.lineWidth = FRAME_MARK_WIDTH * s + 2 * s;
      ctx.strokeStyle = halo;
      ctx.stroke();
      ctx.globalAlpha = FRAME_MARK_ALPHA;
      ctx.lineWidth = FRAME_MARK_WIDTH * s;
      ctx.strokeStyle = text;
      ctx.stroke();
      if (this.pin && this.pin.layer === FRAME_PIN && this.pin.index === k) {
        ctx.beginPath();
        ctx.arc(x, y, r + 3 * s, 0, 2 * Math.PI);
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2 * s;
        ctx.strokeStyle = OUTLINE;
        ctx.stroke();
      }
    });
    if (this.frameMode !== "points") {
      ctx.font = `${FRAME_FONT_PX * s}px sans-serif`;
      ctx.textAlign = "center";
      ctx.lineJoin = "round";
      const places = this.labelPlaces();
      this.labels.forEach((name, k) => {
        const at = places[k];
        if (!at) return;
        ctx.textBaseline = at.baseline;
        ctx.globalAlpha = 1;
        ctx.lineWidth = 3 * s;
        ctx.strokeStyle = halo;
        ctx.strokeText(name, at.x, at.y);
        ctx.globalAlpha = FRAME_MARK_ALPHA;
        ctx.fillStyle = text;
        ctx.fillText(name, at.x, at.y);
      });
    }
    ctx.restore();
  }

  /**
   * The canvas points of a layer's pins, null for a tree with no place.
   * @param {Layer} layer @param {(p: number[]) => number[]} to
   */
  pinPoints(layer, to) {
    const g = /** @type {any} */ (this.geometry);
    const n = Math.floor(layer.points.length / 2);
    return Array.from({ length: n }, (_, k) => {
      const l1 = layer.points[2 * k], l2 = layer.points[2 * k + 1];
      return Number.isFinite(l1) && Number.isFinite(l2) ? to(g.point(l1, l2)) : null;
    });
  }

  /**
   * Draw the links between elites, while they are shown and the elites are:
   * a line from each elite's point to the other's, in the text color with a
   * halo, under the layers.  A link whose end has no value is not drawn.
   * @param {CanvasRenderingContext2D} ctx @param {(p: number[]) => number[]} to
   */
  paintLinks(ctx, to) {
    if (!this.linksShown || !this.elites || this.links.length < 4) return;
    const s = this.scale();
    const style = getComputedStyle(this.canvas);
    const text = style.color || "#333";
    const halo = style.getPropertyValue("--simplex-halo").trim()
      || (lightness(text) > 0.5 ? "rgb(0 0 0 / 0.75)" : "rgb(255 255 255 / 0.85)");
    ctx.beginPath();
    for (let k = 0; k + 3 < this.links.length; k += 4) {
      const a = `${this.links[k]},${this.links[k + 1]}`;
      const b = `${this.links[k + 2]},${this.links[k + 3]}`;
      if (!this.values.has(a) || !this.values.has(b)) continue;
      const p = to(this.elitePoint(a)), q = to(this.elitePoint(b));
      ctx.moveTo(p[0], p[1]);
      ctx.lineTo(q[0], q[1]);
    }
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineWidth = 2.5 * s;
    ctx.strokeStyle = halo;
    ctx.stroke();
    ctx.lineWidth = 1 * s;
    ctx.strokeStyle = text;
    ctx.stroke();
    ctx.restore();
  }

  /**
   * Draw the layers of trees over the elites: each visible layer's pins, a
   * trajectory through them in file order where its mode asks for one (broken
   * at a tree with no place), and each pin's rank in the file where its mode
   * asks for labels.  The selected pin has a ring.
   * @param {CanvasRenderingContext2D} ctx @param {(p: number[]) => number[]} to
   */
  paintLayers(ctx, to) {
    const s = this.scale();
    const r = PIN_RADIUS * s;
    const style = getComputedStyle(this.canvas);
    const text = style.color || "#333";
    const halo = style.getPropertyValue("--simplex-halo").trim()
      || (lightness(text) > 0.5 ? "rgb(0 0 0 / 0.75)" : "rgb(255 255 255 / 0.85)");
    for (const layer of this.layers) {
      if (!LAYER_MODES.includes(layer.mode) || layer.mode === "hidden") continue;
      const points = this.pinPoints(layer, to);
      if (layer.mode === "trajectory" || layer.mode === "labeled-trajectory") {
        ctx.save();
        ctx.strokeStyle = layer.color;
        ctx.globalAlpha = 0.7;
        ctx.lineWidth = 1.5 * s;
        ctx.lineJoin = "round";
        ctx.beginPath();
        let open = false;
        for (const p of points) {
          if (!p) {
            open = false;
            continue;
          }
          if (open) ctx.lineTo(p[0], p[1]);
          else ctx.moveTo(p[0], p[1]);
          open = true;
        }
        ctx.stroke();
        ctx.restore();
      }
      points.forEach((p, k) => {
        if (!p) return;
        ctx.beginPath();
        ctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
        ctx.fillStyle = layer.color;
        ctx.fill();
        ctx.lineWidth = s;
        ctx.strokeStyle = halo;
        ctx.stroke();
        if (this.pin && this.pin.layer === layer.id && this.pin.index === k) {
          ctx.beginPath();
          ctx.arc(p[0], p[1], r + 3 * s, 0, 2 * Math.PI);
          ctx.lineWidth = 2 * s;
          ctx.strokeStyle = OUTLINE;
          ctx.stroke();
        }
      });
      if (layer.mode === "labeled" || layer.mode === "labeled-trajectory") {
        ctx.font = `${10 * s}px sans-serif`;
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.lineJoin = "round";
        points.forEach((p, k) => {
          if (!p) return;
          const x = p[0] + r + 2 * s, y = p[1] - r;
          ctx.lineWidth = 3 * s;
          ctx.strokeStyle = halo;
          ctx.strokeText(String(k + 1), x, y);
          ctx.fillStyle = text;
          ctx.fillText(String(k + 1), x, y);
        });
      }
    }
  }

  /**
   * The pin under a position in CSS pixels from the canvas's content box,
   * the nearest within PIN_HIT pixels, of the layers drawn last first; or null.
   * @param {number} cssX @param {number} cssY
   * @returns {{layer: string, index: number}|null}
   */
  pinAt(cssX, cssY) {
    if (!this.geometry) return null;
    const g = this.geometry;
    let best = null;
    let bestDistance = PIN_HIT;
    // The anchors are drawn last, so they come first.
    if (this.frameMode !== "hidden") {
      g.vertices.forEach((/** @type {number[]} */ v, /** @type {number} */ k) => {
        const [x, y] = this.toCss(v);
        const d = Math.hypot(x - cssX, y - cssY);
        if (d <= bestDistance) {
          bestDistance = d;
          best = { layer: FRAME_PIN, index: k };
        }
      });
      if (best) return best;
    }
    for (let i = this.layers.length - 1; i >= 0; i--) {
      const layer = this.layers[i];
      if (!LAYER_MODES.includes(layer.mode) || layer.mode === "hidden") continue;
      const n = Math.floor(layer.points.length / 2);
      for (let k = 0; k < n; k++) {
        const l1 = layer.points[2 * k], l2 = layer.points[2 * k + 1];
        if (!Number.isFinite(l1) || !Number.isFinite(l2)) continue;
        const [x, y] = this.toCss(g.point(l1, l2));
        const d = Math.hypot(x - cssX, y - cssY);
        if (d <= bestDistance) {
          bestDistance = d;
          best = { layer: layer.id, index: k };
        }
      }
      if (best) return best;
    }
    return null;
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

/**
 * The default look of the frame around the canvas and of the zoom buttons.
 * Each rule is inside :where(), so it has no specificity, and any rule of a
 * host's style sheet overrides it.  On a coarse pointer (a touch screen) the
 * buttons are larger, and only the fit button shows, as a pinch zooms; at
 * the home view, where it does nothing, it is hidden, so that it does not
 * cover the corner of the chart.  The color scale is SCALE_OFFSET from the
 * bottom edge, in the home view's margin.
 */
const STYLE = `
:where(.simplex-frame) { position: relative; width: 100%; max-width: ${WIDTH}px; }
:where(.simplex-zoom) { position: absolute; right: 8px; bottom: 8px; display: flex; flex-direction: column;
  border: 1px solid rgb(128 128 128 / 0.5); border-radius: 5px; overflow: hidden; background: Canvas; }
:where(.simplex-zoom button) { display: grid; place-items: center; width: 28px; height: 28px; padding: 0;
  border: 0; background: none; color: inherit; font: inherit; font-size: 16px; line-height: 1; cursor: pointer; }
:where(.simplex-zoom button + button) { border-top: 1px solid rgb(128 128 128 / 0.5); }
:where(.simplex-zoom button:disabled) { opacity: 0.4; cursor: default; }
:where(.simplex-layers) { position: absolute; right: 8px; top: 8px; display: flex; flex-direction: column;
  border: 1px solid rgb(128 128 128 / 0.5); border-radius: 5px; overflow: hidden; background: Canvas; }
:where(.simplex-layers[hidden]) { display: none; }
:where(.simplex-layers button) { display: grid; place-items: center; width: 28px; height: 28px; padding: 0;
  border: 0; background: none; color: inherit; cursor: pointer; }
:where(.simplex-layers button + button) { border-top: 1px solid rgb(128 128 128 / 0.5); }
:where(.simplex-scale) { position: absolute; left: 8px; bottom: ${SCALE_OFFSET}px; border-radius: 5px;
  pointer-events: none; background: color-mix(in srgb, Canvas 85%, transparent); font-family: sans-serif; }
@media (pointer: coarse) {
  :where(.simplex-zoom button, .simplex-layers button) { width: 40px; height: 40px; }
  :where(.simplex-zoom [data-zoom="in"], .simplex-zoom [data-zoom="out"]) { display: none; }
  :where(.simplex-zoom:has([data-zoom="fit"]:disabled)) { display: none; }
}`;

const SVG_NS = "http://www.w3.org/2000/svg";
/** The number of color stops of the continuous bar. */
const SCALE_STOPS = 24;
/** A number for the id of each color scale's gradient, unique in the page. */
let scaleCount = 0;

/**
 * Draw the color scale of the view into svg: the label, a bar of the color
 * scale from the lowest value to the highest (continuous for the cells, the
 * CONTOUR_BANDS bands for the contour view), a labeled tick at each round
 * value (niceTicks), and a mark at the value of the selected cell, or else
 * the hovered one.  A mark of the model for that cell gives the value to
 * mark in place of the cell's own, for example its value at an earlier
 * time.  With no values, or with the label false, the scale is hidden.
 * @param {SVGSVGElement} svg
 * @param {View} view
 * @param {string|false} label
 * @param {string} gradient  the id of the bar's gradient
 * @param {{key: string, value: number}|null} [mark]
 */
function drawScale(svg, view, label, gradient, mark = null) {
  const range = view.range();
  if (label === false || !range) {
    svg.style.display = "none";
    return;
  }
  svg.style.display = "";
  const { low, high, span } = range;
  svg.setAttribute("aria-label", `Color scale of ${label}, from ${tickText(low, 2)} to ${tickText(high, 2)}.`);
  const top = SCALE_BAR_TOP, bar = SCALE_BAR_THICK;
  // The bar starts after the label; the last tick label can reach past the
  // bar's end by half its width.
  const start = SCALE_PAD + Math.ceil(label.length * SCALE_LABEL_FONT * SCALE_CHAR) + 8;
  const width = start + SCALE_BAR + SCALE_PAD + 16, height = SCALE_HEIGHT;
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.dataset.barStart = String(start);
  svg.dataset.barEnd = String(start + SCALE_BAR);
  /** @param {number} v */
  const xOf = (v) => start + SCALE_BAR * (high > low ? (v - low) / span : 0.5);
  /** @param {string} name @param {Record<string, string|number>} attrs */
  const node = (name, attrs) => {
    const n = document.createElementNS(SVG_NS, name);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
    return n;
  };
  const parts = [];
  const title = node("text", { x: SCALE_PAD, y: top + bar + 1, "font-size": SCALE_LABEL_FONT, fill: "currentColor" });
  title.textContent = label;
  parts.push(title);
  if (view.mode === "contour") {
    for (let k = 0; k < CONTOUR_BANDS; k++) {
      parts.push(node("rect", { x: start + (SCALE_BAR * k) / CONTOUR_BANDS, y: top,
        width: SCALE_BAR / CONTOUR_BANDS + 0.5, height: bar, fill: color((k + 0.5) / CONTOUR_BANDS) }));
    }
  } else {
    const defs = node("defs", {});
    const grad = node("linearGradient", { id: gradient });
    for (let k = 0; k <= SCALE_STOPS; k++) {
      grad.append(node("stop", { offset: k / SCALE_STOPS, "stop-color": color(k / SCALE_STOPS) }));
    }
    defs.append(grad);
    parts.push(defs, node("rect", { x: start, y: top, width: SCALE_BAR, height: bar, fill: `url(#${gradient})` }));
  }
  for (const t of niceTicks(low, high)) {
    const x = xOf(t.value);
    parts.push(node("line", { x1: x, x2: x, y1: top + bar, y2: top + bar + 3, stroke: "currentColor", "stroke-width": 1 }));
    const text = node("text", { x, y: SCALE_TICK_BASE, "font-size": SCALE_FONT, "text-anchor": "middle",
      fill: "currentColor" });
    text.textContent = t.text;
    parts.push(text);
  }
  // The mark of the selected cell's value, or else the hovered cell's.
  const key = view.selected !== null && view.values.has(view.selected) ? view.selected
    : view.hover !== null && view.values.has(view.hover) ? view.hover : null;
  if (key !== null) {
    const value = mark && mark.key === key && Number.isFinite(mark.value) ? mark.value
      : /** @type {number} */ (view.values.get(key));
    const x = xOf(Math.min(high, Math.max(low, value)));
    parts.push(node("path", { d: `M${x - 4},${top - 5}h8l-4,5z`, fill: OUTLINE }));
    parts.push(node("line", { x1: x, x2: x, y1: top, y2: top + bar, stroke: OUTLINE, "stroke-width": 2 }));
  }
  svg.replaceChildren(...parts);
}

/**
 * The icon of a layer's button, which shows its display mode: a faint ring
 * when hidden, a dot when shown, two dots joined for a trajectory, and a
 * small 1 where labels show.  The elites' icon is a small grid of cells.
 * @param {string} color @param {string} mode @param {boolean} [elites]
 */
function layerIcon(color, mode, elites = false) {
  const hidden = mode === "hidden";
  const fill = hidden ? "none" : color;
  const stroke = hidden ? "currentColor" : color;
  const opacity = hidden ? ' opacity="0.45"' : "";
  let body;
  if (elites) {
    body = [[3, 3], [9, 3], [3, 9], [9, 9]].map(([x, y]) =>
      `<rect x="${x}" y="${y}" width="5" height="5" rx="1" fill="${hidden ? "none" : "currentColor"}" ` +
      `stroke="currentColor" stroke-width="1"/>`).join("");
  } else if (mode === "trajectory" || mode === "labeled-trajectory") {
    body = `<path d="M4 12 L12 5" stroke="${stroke}" stroke-width="1.6"/>` +
      `<circle cx="4" cy="12" r="2.6" fill="${fill}" stroke="${stroke}"/>` +
      `<circle cx="12" cy="5" r="2.6" fill="${fill}" stroke="${stroke}"/>`;
  } else {
    body = `<circle cx="7" cy="9" r="3.6" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`;
  }
  if (mode === "labeled" || mode === "labeled-trajectory") {
    body += '<text x="12.5" y="7" font-size="6.5" font-family="sans-serif" fill="currentColor" ' +
      'text-anchor="middle">1</text>';
  }
  return `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" aria-hidden="true"${opacity}>${body}</svg>`;
}

/**
 * The icon of the anchor frame's button, which shows its mode: three
 * squares at the corners of a triangle, with a mark for the names and the
 * triangle's sides where the mode shows them; faint when hidden.
 * @param {string} mode
 */
function frameIcon(mode) {
  const hidden = mode === "hidden";
  const corners = [[2.5, 13], [13.5, 13], [8, 3.5]];
  let body = mode === "full"
    ? '<path d="M2.5 13 L13.5 13 L8 3.5 Z" stroke="currentColor" stroke-width="1" opacity="0.6"/>' : "";
  body += corners.map(([x, y]) =>
    `<rect x="${x - 1.8}" y="${y - 1.8}" width="3.6" height="3.6" fill="${hidden ? "none" : "currentColor"}" ` +
    'stroke="currentColor" stroke-width="0.8"/>').join("");
  if (mode === "labeled" || mode === "full") {
    body += '<path d="M10.5 2.5 H15 M10.5 4.8 H14" stroke="currentColor" stroke-width="0.9"/>';
  }
  const opacity = hidden ? ' opacity="0.45"' : "";
  return `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" aria-hidden="true"${opacity}>${body}</svg>`;
}

/**
 * The icon of the links' button: three dots joined by two lines, faint when
 * the links are hidden.
 * @param {boolean} shown
 */
function linksIcon(shown) {
  const opacity = shown ? "" : ' opacity="0.45"';
  const fill = shown ? "currentColor" : "none";
  return `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" aria-hidden="true"${opacity}>` +
    '<path d="M3 12 L8 4 L13 11" stroke="currentColor" stroke-width="1.4"/>' +
    [[3, 12], [8, 4], [13, 11]].map(([x, y]) =>
      `<circle cx="${x}" cy="${y}" r="2" fill="${fill}" stroke="currentColor" stroke-width="1"/>`).join("") +
    "</svg>";
}

/**
 * The layers of a model's layers field, each checked: a layer needs an id
 * and its points; a mode outside LAYER_MODES is "visible".
 * @param {any} value
 * @returns {Layer[]}
 */
function layersOf(value) {
  if (!Array.isArray(value)) return [];
  return value.filter((l) => l && typeof l.id === "string" && l.points).map((l) => ({
    id: l.id, label: String(l.label ?? l.id), color: String(l.color ?? "#555"),
    points: numbers(l.points, Float64Array), mode: LAYER_MODES.includes(l.mode) ? l.mode : "visible",
  }));
}

/** The icon of the fit button: four corners of a frame. */
const FIT_ICON = '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" '
  + 'stroke-width="1.6" aria-hidden="true"><path d="M2 6V2h4M10 2h4v4M14 10v4h-4M6 14H2v-4"/></svg>';

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const canvas = document.createElement("canvas");
  canvas.className = "simplex";
  // The canvas fits the width of its host, up to its drawing size, and keeps
  // its shape; a host's style sheet can still change this.
  canvas.style.width = "100%";
  canvas.style.maxWidth = `${WIDTH}px`;
  canvas.style.height = "auto";
  // The widget pans and zooms on touch, so the browser must not scroll or
  // zoom the page under a finger on the chart.
  canvas.style.touchAction = "none";
  // Focusable, so that Escape can clear the selection and the keys can pan
  // and zoom.
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Chart. Drag to pan, wheel or pinch to zoom; keys + and - zoom, 0 fits, arrows pan.");
  const style = document.createElement("style");
  style.textContent = STYLE;
  /** @param {string} name @param {string} label @param {string} html */
  const button = (name, label, html) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.zoom = name;
    b.title = label;
    b.setAttribute("aria-label", label);
    b.innerHTML = html;
    return b;
  };
  const zoomIn = button("in", "Zoom in", "+");
  const zoomOut = button("out", "Zoom out", "−");
  const fit = button("fit", "Fit the chart", FIT_ICON);
  const controls = document.createElement("div");
  controls.className = "simplex-zoom";
  controls.setAttribute("role", "group");
  controls.setAttribute("aria-label", "Zoom");
  controls.append(zoomIn, zoomOut, fit);
  const scale = /** @type {SVGSVGElement} */ (/** @type {unknown} */ (document.createElementNS(SVG_NS, "svg")));
  scale.setAttribute("class", "simplex-scale");
  scale.setAttribute("role", "img");
  const gradient = `simplex-scale-${++scaleCount}`;
  // The layers: one button for the elites, layer 0, and one for each layer
  // of trees, each of which cycles its layer's display mode.
  const layerPill = document.createElement("div");
  layerPill.className = "simplex-layers";
  layerPill.setAttribute("role", "group");
  layerPill.setAttribute("aria-label", "Layers");
  const frame = document.createElement("div");
  frame.className = "simplex-frame";
  frame.append(canvas, scale, controls, layerPill);
  el.replaceChildren(style, frame);
  const view = new View(canvas);
  // The color scale follows every drawing: its range, its view and the
  // value of the selected or hovered cell, or the model's mark for it.
  const drawTheScale = () => {
    const label = model.get("scale");
    drawScale(scale, view, label === false ? false : typeof label === "string" ? label : "value", gradient,
      model.get("mark") ?? null);
  };
  view.onDrawn = drawTheScale;
  model.on("change:mark", drawTheScale);
  views.set(canvas, view);
  const link = channel(model.get("group"));
  const read = () => {
    const gap = model.get("gap");
    view.gap = typeof gap === "number" ? gap : "auto";
    view.mode = model.get("mode") === "contour" ? "contour" : "cells";
    view.setGeometry(model.get("geometry"));
    const support = model.get("support");
    view.support = typeof support === "number" && support > 0 ? support : 1;
    view.setValues(numbers(model.get("cells"), Int32Array), numbers(model.get("values"), Float32Array),
      numbers(model.get("places"), Float32Array));
    takeLayers();
    // The home view keeps out of the color scale's row at the bottom, from
    // before the first values come, so that the chart does not move then.
    const offset = parseFloat(getComputedStyle(scale).bottom);
    view.insets.bottom = model.get("scale") === false ? 0
      : SCALE_HEIGHT + (Number.isFinite(offset) ? offset : SCALE_OFFSET) + 2;
    fit.disabled = view.atHome();
    view.draw();
  };
  /** Take the elites' visibility, the layers and the selected pin from the model. */
  function takeLayers() {
    view.elites = model.get("elites") !== false;
    view.layers = layersOf(model.get("layers"));
    const pin = model.get("pin");
    view.pin = pin && typeof pin.layer === "string" && Number.isInteger(pin.index) ? pin : null;
    view.links = numbers(model.get("links"), Int32Array);
    view.linksShown = model.get("links_shown") === true;
    const frame = model.get("frame");
    view.frameMode = FRAME_MODES.includes(frame) ? frame : "full";
    drawLayerPill();
  }
  /** A change of the layers alone: no new values, so no new contour map. */
  const readLayers = () => {
    takeLayers();
    view.draw();
  };
  /** The buttons of the layers' pill, made again whenever the layers change. */
  function drawLayerPill() {
    const layers = view.layers;
    const hasLinks = view.links.length >= 4;
    // The frame's button shows whenever there is a chart.
    layerPill.hidden = !view.geometry;
    /**
     * @param {string} title @param {string} html @param {() => void} act
     */
    const make = (title, html, act) => {
      const b = document.createElement("button");
      b.type = "button";
      b.title = title;
      b.setAttribute("aria-label", title);
      b.innerHTML = html;
      // As a zoom button: the click acts and goes no further.
      b.addEventListener("click", (event) => {
        event.stopPropagation();
        act();
      });
      return b;
    };
    const elitesMode = view.elites ? "visible" : "hidden";
    const buttons = [make(`Elites, ${view.elites ? "shown" : "hidden"}`, layerIcon("", elitesMode, true), () => {
      model.set("elites", !view.elites);
      model.save_changes();
    })];
    buttons.push(make(`Anchors, ${FRAME_MODE_NAMES[view.frameMode]}`, frameIcon(view.frameMode), () => {
      const next = FRAME_MODES[(FRAME_MODES.indexOf(view.frameMode) + 1) % FRAME_MODES.length];
      // A hidden anchor cannot stay selected.
      if (next === "hidden" && view.pin?.layer === FRAME_PIN) model.set("pin", null);
      model.set("frame", next);
      model.save_changes();
    }));
    if (hasLinks) {
      const label = String(model.get("links_label") || "Links");
      buttons.push(make(`${label}, ${view.linksShown ? "shown" : "hidden"}`, linksIcon(view.linksShown), () => {
        model.set("links_shown", !view.linksShown);
        model.save_changes();
      }));
    }
    layers.forEach((layer, i) => {
      buttons.push(make(`${layer.label}, ${LAYER_MODE_NAMES[/** @type {keyof LAYER_MODE_NAMES} */ (layer.mode)]}`,
        layerIcon(layer.color, layer.mode), () => {
          const next = LAYER_MODES[(LAYER_MODES.indexOf(layer.mode) + 1) % LAYER_MODES.length];
          const all = /** @type {any[]} */ (model.get("layers"));
          model.set("layers", all.map((l, k) => (k === i ? { ...l, mode: next } : l)));
          model.save_changes();
        }));
    });
    layerPill.replaceChildren(...buttons);
  }
  /** @param {MouseEvent} event */
  const keyAt = (event) => {
    if (!view.elites) return null;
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
  /**
   * A point of the client area in the drawing's CSS pixels.
   * @param {number} clientX @param {number} clientY
   */
  const drawingAt = (clientX, clientY) => {
    const r = canvas.getBoundingClientRect();
    const s = view.scale();
    return [(clientX - r.left - canvas.clientLeft) * s, (clientY - r.top - canvas.clientTop) * s];
  };
  /** After a pan or a zoom: draw, and let the contour map settle. */
  const moved = () => {
    fit.disabled = view.atHome();
    view.draw();
    view.settleContour();
  };
  /** The pointers pressed on the canvas, by id, at their last client position. @type {Map<number, number[]>} */
  const pressed = new Map();
  /** How far the pointer has moved since it was pressed, in client pixels. */
  let travel = 0;
  /** True once a press has moved farther than DRAG_PX, so that its click is not a click. */
  let panned = false;
  /** @param {PointerEvent} event */
  const onDown = (event) => {
    if (event.pointerType === "mouse" && event.button !== 0) return;
    if (pressed.size === 0) {
      travel = 0;
      panned = false;
    }
    pressed.set(event.pointerId, [event.clientX, event.clientY]);
    // The canvas keeps the pointer while it is pressed, so a pan goes on
    // past its edge.  A pointer that the browser does not hold throws.
    try { canvas.setPointerCapture?.(event.pointerId); } catch { /* no capture */ }
  };
  /**
   * One pointer pans the chart once it has moved DRAG_PX.  Two pointers pan
   * by the move of their midpoint and zoom by the change of their distance,
   * about the midpoint.
   * @param {PointerEvent} event
   */
  const onDrag = (event) => {
    const was = pressed.get(event.pointerId);
    if (!was) return;
    const s = view.scale();
    if (pressed.size === 1) {
      const ddx = event.clientX - was[0], ddy = event.clientY - was[1];
      pressed.set(event.pointerId, [event.clientX, event.clientY]);
      travel += Math.hypot(ddx, ddy);
      if (!panned && travel <= DRAG_PX) return;
      // The move up to DRAG_PX is not lost: the first pan takes all of it.
      if (!panned) {
        panned = true;
        canvas.style.cursor = "grabbing";
      }
      view.panBy(ddx * s, ddy * s);
      moved();
      return;
    }
    const [a, b] = [...pressed.values()];
    const before = { x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2, d: Math.hypot(a[0] - b[0], a[1] - b[1]) };
    pressed.set(event.pointerId, [event.clientX, event.clientY]);
    const [c, d] = [...pressed.values()];
    const after = { x: (c[0] + d[0]) / 2, y: (c[1] + d[1]) / 2, d: Math.hypot(c[0] - d[0], c[1] - d[1]) };
    panned = true;
    view.panBy((after.x - before.x) * s, (after.y - before.y) * s);
    if (before.d > 0 && after.d > 0) {
      const [x, y] = drawingAt(after.x, after.y);
      view.zoomAt(after.d / before.d, x, y);
    }
    moved();
  };
  /** @param {PointerEvent} event */
  const onUp = (event) => {
    pressed.delete(event.pointerId);
    if (pressed.size === 0) canvas.style.cursor = "";
  };
  /** The wheel zooms about the pointer. @param {WheelEvent} event */
  const onWheel = (event) => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? view.height : 1;
    const [x, y] = drawingAt(event.clientX, event.clientY);
    view.zoomAt(Math.exp(-event.deltaY * unit * WHEEL_ZOOM), x, y);
    moved();
  };
  /** @param {number} f */
  const zoomBy = (f) => {
    view.zoomAt(f, view.width / 2, view.height / 2);
    moved();
  };
  const goHome = () => {
    view.home();
    moved();
  };
  /**
   * A press of a zoom button acts and goes no further, so that a host that
   * clears the selection on a click beside the chart does not.
   * @param {() => void} act
   */
  const onButton = (act) => (/** @type {MouseEvent} */ event) => {
    event.stopPropagation();
    act();
  };
  const onZoomIn = onButton(() => zoomBy(ZOOM_STEP));
  const onZoomOut = onButton(() => zoomBy(1 / ZOOM_STEP));
  const onFit = onButton(goHome);
  /** @param {MouseEvent} event */
  const onClick = (event) => {
    // The release of a pan is not a click.
    if (panned) {
      panned = false;
      event.stopPropagation();
      return;
    }
    // A click on a pin selects it, over any cell under it; a click on the
    // selected pin clears it.
    const r = canvas.getBoundingClientRect();
    const pin = view.pinAt(event.clientX - r.left - canvas.clientLeft, event.clientY - r.top - canvas.clientTop);
    if (pin) {
      const same = view.pin && view.pin.layer === pin.layer && view.pin.index === pin.index;
      // The cell selection is cleared first, so that a host that clears the
      // pin with the selection keeps the new pin.
      if (!same && view.selected !== null) select(null);
      model.set("pin", same ? null : pin);
      model.save_changes();
      return;
    }
    const key = keyAt(event);
    // A click on the selected cell, or where there is no cell, clears the
    // selection; a click on another cell selects it.
    if (key === null || key === view.selected) {
      if (view.selected !== null) select(null);
    } else {
      select(key);
    }
    if (key !== null && view.pin) {
      model.set("pin", null);
      model.save_changes();
    }
  };
  /** @param {KeyboardEvent} event */
  const onKey = (event) => {
    if (event.key === "Escape" && view.selected !== null) select(null);
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    /** @type {Record<string, () => void>} */
    const keys = {
      "+": () => zoomBy(ZOOM_STEP), "=": () => zoomBy(ZOOM_STEP),
      "-": () => zoomBy(1 / ZOOM_STEP), "_": () => zoomBy(1 / ZOOM_STEP),
      "0": goHome,
      ArrowLeft: () => { view.panBy(PAN_STEP, 0); moved(); },
      ArrowRight: () => { view.panBy(-PAN_STEP, 0); moved(); },
      ArrowUp: () => { view.panBy(0, PAN_STEP); moved(); },
      ArrowDown: () => { view.panBy(0, -PAN_STEP); moved(); },
    };
    const act = keys[event.key];
    if (!act) return;
    event.preventDefault();
    act();
  };
  const off = link.subscribe((event) => {
    if (event.kind === "hover") view.hover = event.key;
    else view.selected = event.key;
    view.draw();
  });
  read();
  const fields = ["geometry", "cells", "values", "places", "gap", "mode", "support", "scale"];
  for (const f of fields) model.on(`change:${f}`, read);
  const layerFields = ["elites", "layers", "pin", "links", "links_shown", "links_label", "frame"];
  for (const f of layerFields) model.on(`change:${f}`, readLayers);
  canvas.addEventListener("mousemove", onMove);
  canvas.addEventListener("click", onClick);
  canvas.addEventListener("keydown", onKey);
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onDrag);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  zoomIn.addEventListener("click", onZoomIn);
  zoomOut.addEventListener("click", onZoomOut);
  fit.addEventListener("click", onFit);
  // A canvas shown at a new size gets a buffer for that size, and is drawn
  // again.
  const resized = typeof ResizeObserver === "undefined" ? null
    : new ResizeObserver(() => { if (view.fitBuffer()) view.draw(); });
  resized?.observe(canvas);
  return () => {
    resized?.disconnect();
    off();
    for (const f of fields) model.off(`change:${f}`, read);
    for (const f of layerFields) model.off(`change:${f}`, readLayers);
    model.off("change:mark", drawTheScale);
    canvas.removeEventListener("mousemove", onMove);
    canvas.removeEventListener("click", onClick);
    canvas.removeEventListener("keydown", onKey);
    canvas.removeEventListener("pointerdown", onDown);
    canvas.removeEventListener("pointermove", onDrag);
    canvas.removeEventListener("pointerup", onUp);
    canvas.removeEventListener("pointercancel", onUp);
    canvas.removeEventListener("wheel", onWheel);
    zoomIn.removeEventListener("click", onZoomIn);
    zoomOut.removeEventListener("click", onZoomOut);
    fit.removeEventListener("click", onFit);
    clearTimeout(view.settle);
  };
}

export default { render };
export { simplexGeometry, viewOf, color as sequentialColor };
