import { maxOf, minOf } from "../numeric.js";

// The chart: the anchor triangle and the niches of the archive on it.
// A point of the chart is X = P3 + l1 (P1 - P3) + l2 (P2 - P3), with the
// barycentric coordinates (l1, l2) of anchor_triangle.barycentric, and niche
// (i, j) covers l1 in [origin + i cell, origin + (i + 1) cell) and l2
// likewise, as archive.EliteArchive.niche_of.

/**
 * The geometry of a chart and its niche grid.
 * @param {number[][]} vertices  P1, P2, P3 in the plane
 * @param {number} origin
 * @param {number} cell
 */
export function chartGeometry(vertices, origin, cell) {
  const [p1, p2, p3] = vertices;
  const a = [p1[0] - p3[0], p1[1] - p3[1]];
  const b = [p2[0] - p3[0], p2[1] - p3[1]];
  const det = a[0] * b[1] - a[1] * b[0];
  /** @param {number} l1 @param {number} l2 */
  const point = (l1, l2) => [p3[0] + l1 * a[0] + l2 * b[0], p3[1] + l1 * a[1] + l2 * b[1]];
  return {
    vertices,
    point,
    /** The four corners of niche (i, j). @param {number} i @param {number} j */
    corners(i, j) {
      const l1 = origin + i * cell, l2 = origin + j * cell;
      return [point(l1, l2), point(l1 + cell, l2), point(l1 + cell, l2 + cell), point(l1, l2 + cell)];
    },
    /** @param {number} i @param {number} j */
    center(i, j) {
      return point(origin + (i + 0.5) * cell, origin + (j + 0.5) * cell);
    },
    /** The niche of a point of the plane. @param {number} x @param {number} y */
    nicheOfPoint(x, y) {
      const dx = x - p3[0], dy = y - p3[1];
      const l1 = (dx * b[1] - dy * b[0]) / det;
      const l2 = (a[0] * dy - a[1] * dx) / det;
      return [Math.floor((l1 - origin) / cell), Math.floor((l2 - origin) / cell)];
    },
  };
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
 * The chart view on a canvas: the triangle, its anchors, and the niches.
 */
export class ChartView {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {any} framework
   * @param {any} task
   */
  constructor(canvas, framework, task) {
    this.canvas = canvas;
    this.framework = framework;
    this.task = task;
    this.geometry = chartGeometry(framework.chart.vertices, task.params.origin, task.params.cell);
    /** @type {Map<string, number>} */
    this.values = new Map();
    /** @type {[number, number]|null} */
    this.hover = null;
    this.low = Infinity;
    this.high = -Infinity;
  }

  /**
   * Take a checkpoint's map: the log-likelihood of every filled niche.
   * @param {{r0: number, c0: number, rows: number, cols: number, values: Float64Array}} map
   */
  update(map) {
    const nOff = this.task.grid.n_off;
    this.values.clear();
    for (let r = 0; r < map.rows; r++) {
      for (let c = 0; c < map.cols; c++) {
        const v = map.values[r * map.cols + c];
        if (Number.isNaN(v)) continue;
        this.values.set(`${map.r0 + r - nOff},${map.c0 + c - nOff}`, v);
        if (v < this.low) this.low = v;
        if (v > this.high) this.high = v;
      }
    }
    this.draw();
  }

  /** The transform from the plane to the canvas, fitted to the triangle and the niches. */
  frame() {
    const pts = [...this.geometry.vertices];
    for (const key of this.values.keys()) {
      const [i, j] = key.split(",").map(Number);
      pts.push(...this.geometry.corners(i, j));
    }
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
    const x0 = minOf(xs), x1 = maxOf(xs), y0 = minOf(ys), y1 = maxOf(ys);
    const { width, height } = this.canvas;
    const pad = 40;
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
    const { to } = this.frame();
    const g = this.geometry;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const span = this.high - this.low || 1;
    for (const [key, v] of this.values) {
      const [i, j] = key.split(",").map(Number);
      const corners = g.corners(i, j).map(to);
      ctx.beginPath();
      corners.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = color((v - this.low) / span);
      ctx.fill();
    }
    if (this.hover) {
      const corners = g.corners(...this.hover).map(to);
      ctx.beginPath();
      corners.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#e4572e";
      ctx.stroke();
    }
    const vs = g.vertices.map(to);
    ctx.beginPath();
    vs.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#888";
    ctx.stroke();
    ctx.fillStyle = getComputedStyle(this.canvas).color || "#333";
    ctx.font = "12px sans-serif";
    ctx.textAlign = "center";
    this.framework.chart.anchors.forEach((/** @type {string} */ name, /** @type {number} */ k) => {
      ctx.fillText(name, vs[k][0], vs[k][1] - 8);
    });
  }

  /**
   * The niche under a position in the canvas, in CSS pixels from its content
   * box (a pointer event's offsetX and offsetY), so the border is not counted.
   * @param {number} cssX
   * @param {number} cssY
   * @returns {[number, number]}
   */
  nicheAt(cssX, cssY) {
    const scale = this.canvas.width / this.canvas.clientWidth;
    const [x, y] = this.frame().from(cssX * scale, cssY * scale);
    return /** @type {[number, number]} */ (this.geometry.nicheOfPoint(x, y));
  }

  /** @param {number} i @param {number} j */
  valueAt(i, j) {
    return this.values.get(`${i},${j}`);
  }
}
