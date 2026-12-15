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
    /** The view: the filled cells, or a contour map of their values. @type {"cells"|"contour"} */
    this.mode = "cells";
    /** The contour map drawn last, until the values, geometry or buffer change. @type {HTMLCanvasElement|null} */
    this.contour = null;
    /** The place of each cell's elite, (lambda1, lambda2), by key. @type {Map<string, number[]>} */
    this.places = new Map();
    /** The contour view's support, as a multiple of Shepard's density radius. */
    this.support = 1;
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
    this.contour = null;
    if (!this.geometry) return;
    const xs = this.geometry.vertices.map((p) => p[0]), ys = this.geometry.vertices.map((p) => p[1]);
    const x0 = minOf(xs), x1 = maxOf(xs), y0 = minOf(ys), y1 = maxOf(ys);
    const mx = MARGIN * (x1 - x0), my = MARGIN * (y1 - y0);
    this.bounds = { x0: x0 - mx, x1: x1 + mx, y0: y0 - my, y1: y1 + my };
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
   * contour lines.  A small dot marks each elite.  The map is kept until the
   * values, the geometry or the buffer change.
   * @returns {HTMLCanvasElement|null}
   */
  contourMap() {
    if (this.contour) return this.contour;
    const g = this.geometry;
    if (!g || this.values.size < 3 || !Number.isFinite(this.cell)) return null;
    const keys = [...this.values.keys()];
    // Each elite at its place on the chart, or at its cell's center when its
    // place is not known.
    const points = keys.map((key) => {
      const place = this.places.get(key);
      if (place) return g.point(place[0], place[1]);
      const [i, j] = key.split(",").map(Number);
      return g.center(i, j);
    });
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
    const width = this.canvas.width, height = this.canvas.height;
    const { from } = this.frame();
    // The elites in buckets of side support, for the test at the edge of the
    // support below.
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
    const band = new Int16Array(width * height).fill(-1);
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < width; col++) {
        const [x, y] = from((col + 0.5) / this.ratio, (row + 0.5) / this.ratio);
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
    ctx.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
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
    return map;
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
    this.contour = null;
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
    if (this.mode === "contour") {
      // The contour map, drawn once for each set of values and size of the
      // canvas, and then copied.
      const map = this.contourMap();
      if (map) {
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.drawImage(map, 0, 0);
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
    view.mode = model.get("mode") === "contour" ? "contour" : "cells";
    view.setGeometry(model.get("geometry"));
    const support = model.get("support");
    view.support = typeof support === "number" && support > 0 ? support : 1;
    view.setValues(numbers(model.get("cells"), Int32Array), numbers(model.get("values"), Float32Array),
      numbers(model.get("places"), Float32Array));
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
  const fields = ["geometry", "cells", "values", "places", "gap", "mode", "support"];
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
