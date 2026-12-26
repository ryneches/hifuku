// The schematic figure of the preparation popup (prepare.js): the anchor
// tree of each gene, drawn small as it is built, as the row and column
// labels of the matrix of anchor pairs; a dot in each cell of the upper
// triangle as its pair is measured, colored by the pair's quality; and a
// strip of triangle glyphs, one for each candidate triple of anchors,
// colored by its triangle quality Q as its genes are measured, with the
// chosen charts outlined at the end.  The figure is a schematic for a
// reader, not a readout: it has no axes and no numbers, and the popup's step
// lines carry the numbers.
//
// The figure is legible in three tiers, by the count of genes and the width
// of the canvas:
//
// - both: up to BOTH_EDGES_MAX_GENES genes, the trees label both edges;
// - top: up to TOP_EDGE_MAX_GENES genes, the trees label the top edge only,
//   smaller, and the dots shrink with the cell;
// - plain: more genes, or a canvas too narrow for the labels of its tier:
//   the trees show as a strip that fills during the tree step, and the
//   matrix is a plain grid of colored cells.
import { equalAngleLayout } from "./widgets/tree/tree.js";

/** The most genes whose trees label both edges of the matrix. */
export const BOTH_EDGES_MAX_GENES = 12;
/** The most genes whose trees label the top edge of the matrix. */
export const TOP_EDGE_MAX_GENES = 30;
/** The least side of a cell, in CSS pixels, at which a tree labels a row and a column. */
export const BOTH_EDGES_CELL_MIN_PX = 24;
/** The least width of a cell, in CSS pixels, at which a tree labels a column. */
export const TOP_EDGE_CELL_MIN_PX = 12;
/** The largest side of a cell, in CSS pixels. */
const CELL_MAX_PX = 44;
/** The largest side of the matrix with its labels, in CSS pixels. */
const MATRIX_MAX_PX = 360;
/** The radius of a dot, as a fraction of the cell's side. */
const DOT_RADIUS = 0.34;
/** The height that the strip of trees of the plain tier aims at, and the least and largest side of a tree in it, in CSS pixels. */
const STRIP_HEIGHT_PX = 72, STRIP_TREE_MIN_PX = 8, STRIP_TREE_MAX_PX = 28;
/** The height that the strip of triples aims at, and the least and largest side of a glyph, in CSS pixels. */
const PLACEMENT_HEIGHT_PX = 84, GLYPH_MIN_PX = 3, GLYPH_MAX_PX = 16;
/** The space between the parts of the figure, in CSS pixels. */
const GAP_PX = 10;
/** The width of the canvas when the page gives it none, as before layout, in CSS pixels. */
const FALLBACK_WIDTH_PX = 320;
/** The opacity of the empty cells and glyphs, and of a quality that is not a number. */
const FAINT = 0.08, NEUTRAL = 0.35;

/** @typedef {import("./charts.js").StepEvent} StepEvent */
/** @typedef {"both"|"top"|"plain"} Tier */
/**
 * The places of the figure's parts, in CSS pixels.  n is the count of genes
 * of the matrix.  strip is the height of the strip of trees (plain tier),
 * stripTree the side of a tree in it and stripPerRow the trees in a row.
 * left and top are the widths of the bands of tree labels at the left of
 * the matrix and above it.  x0 is the left edge of the figure's block.
 * cell is the side of a cell.  triples is the count of triples, glyph the
 * side of a glyph and perRow the glyphs in a row.  height is the height of
 * the whole figure.
 * @typedef {{tier: Tier, n: number, width: number, x0: number, strip: number, stripTree: number,
 *   stripPerRow: number, left: number, top: number, cell: number, matrixY: number, triples: number,
 *   glyph: number, perRow: number, placementY: number, height: number}} FigureLayout
 */

/**
 * The tier of the figure for a count of genes on a canvas of a width.
 * @param {number} n @param {number} width  in CSS pixels
 * @returns {Tier}
 */
export function tierOf(n, width) {
  if (n > TOP_EDGE_MAX_GENES) return "plain";
  const side = Math.min(width, MATRIX_MAX_PX);
  if (n <= BOTH_EDGES_MAX_GENES) return side / (n + 1) >= BOTH_EDGES_CELL_MIN_PX ? "both" : "plain";
  return side / n >= TOP_EDGE_CELL_MIN_PX ? "top" : "plain";
}

/** The count of triples a < b < c of n anchors. @param {number} n */
const triplesOf = (n) => (n < 3 ? 0 : (n * (n - 1) * (n - 2)) / 6);

/**
 * The side of the squares of count items that fill a width in rows, aimed
 * at a height, between a least and a largest side.
 * @param {number} count @param {number} width @param {number} height @param {number} least @param {number} most
 */
const sideOf = (count, width, height, least, most) =>
  Math.max(least, Math.min(most, Math.floor(Math.sqrt((width * height) / Math.max(count, 1)))));

/**
 * The layout of the figure for n genes and their triples on a canvas of a width.
 * @param {number} n @param {number} triples @param {number} width  in CSS pixels
 * @returns {FigureLayout}
 */
export function layoutOf(n, triples, width) {
  const tier = tierOf(n, width);
  const side = Math.min(width, MATRIX_MAX_PX);
  const count = Math.max(n, 1);
  let cell, left = 0, top = 0, strip = 0, stripTree = 0, stripPerRow = 0;
  if (tier === "both") {
    cell = Math.min(CELL_MAX_PX, Math.floor(side / (count + 1)));
    left = top = cell;
  } else if (tier === "top") {
    cell = Math.min(CELL_MAX_PX, Math.floor(side / count));
    top = cell;
  } else {
    cell = Math.min(CELL_MAX_PX, side / count);
    stripTree = sideOf(count, width, STRIP_HEIGHT_PX, STRIP_TREE_MIN_PX, STRIP_TREE_MAX_PX);
    stripPerRow = Math.max(1, Math.floor(width / stripTree));
    strip = n === 0 ? 0 : Math.ceil(n / stripPerRow) * stripTree;
  }
  const block = left + cell * count;
  const x0 = Math.max(0, Math.floor((width - block) / 2));
  const matrixY = strip + (strip > 0 ? GAP_PX : 0);
  const glyph = sideOf(triples, width, PLACEMENT_HEIGHT_PX, GLYPH_MIN_PX, GLYPH_MAX_PX);
  const perRow = Math.max(1, Math.floor(width / glyph));
  const placementY = matrixY + top + cell * count + GAP_PX;
  const height = Math.ceil(placementY + (triples === 0 ? 0 : Math.ceil(triples / perRow) * glyph));
  return { tier, n, width, x0, strip, stripTree, stripPerRow, left, top, cell, matrixY, triples, glyph, perRow,
    placementY, height };
}

/**
 * The segments of a tree's equal-angle layout (widgets/tree), scaled into
 * the unit square and centered, as x0, y0, x1, y1 for each edge.
 * @param {string} newick
 * @returns {Float32Array}
 */
function treeSegments(newick) {
  const { nodes, edges } = equalAngleLayout(newick);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const { x, y } of nodes) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x);
    y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const span = Math.max(x1 - x0, y1 - y0, 1e-12);
  const ox = (1 - (x1 - x0) / span) / 2 - x0 / span, oy = (1 - (y1 - y0) / span) / 2 - y0 / span;
  const out = new Float32Array(4 * edges.length);
  edges.forEach(([p, c], k) => {
    out.set([nodes[p].x / span + ox, nodes[p].y / span + oy, nodes[c].x / span + ox, nodes[c].y / span + oy], 4 * k);
  });
  return out;
}

/**
 * Make the figure on a canvas.  palette gives the color of a quality t in
 * [0, 1] on the chart's sequential scale.  reset starts a chart search of a
 * count of candidate genes; tree, pool, pair, triple and chosen take the
 * search's steps (StepEvent); resize lays the figure out again for the
 * canvas's width.  The figure draws at most once in a frame.
 * @param {HTMLCanvasElement} canvas
 * @param {{palette: (t: number) => string}} options
 */
export function createPrepFigure(canvas, { palette }) {
  /** The count of candidate genes of the search. */
  let genes = 0;
  /** The segments of each gene's tree, by its label, in the order the trees came. @type {Map<string, Float32Array>} */
  const trees = new Map();
  /** The labels of the pool, which index the pairs and the triples, or null before the pool. @type {string[]|null} */
  let labels = null;
  /** The quality of each pair i < j, at i * n + j; NaN where it has none. */
  let pairs = new Float64Array(0);
  /** Whether each pair is measured. */
  let pairSet = new Uint8Array(0);
  /** The quality Q of each triple, by its column. */
  let triples = new Float64Array(0);
  /** Whether each triple is measured. */
  let tripleSet = new Uint8Array(0);
  /** The columns of the chosen charts. @type {Set<number>} */
  let chosen = new Set();
  /** @type {FigureLayout} */
  let layout = layoutOf(0, 0, FALLBACK_WIDTH_PX);
  let pending = false;

  /** The count of genes of the matrix: the pool's, or the candidates' before it. */
  const count = () => labels?.length ?? genes;
  /** The labels of the rows: the pool's, or the trees in the order they came. */
  const rows = () => labels ?? [...trees.keys()];
  const width = () => canvas.clientWidth || canvas.parentElement?.clientWidth || FALLBACK_WIDTH_PX;
  /** The color of a quality, or null for one that is not a number. @param {number} q */
  const colorOf = (q) => (Number.isFinite(q) ? palette(Math.min(1, Math.max(0, q))) : null);

  // The canvas carries its tier, for the page's styles and checks.
  const relayout = () => {
    layout = layoutOf(count(), labels ? triples.length : triplesOf(genes), width());
    canvas.dataset.tier = layout.tier;
  };

  /** Draw the figure in the next frame. */
  const schedule = () => {
    if (pending) return;
    pending = true;
    const frame = globalThis.requestAnimationFrame ?? ((/** @type {() => void} */ f) => setTimeout(f, 0));
    frame(() => {
      pending = false;
      draw();
    });
  };

  /** The 2D context of the canvas, or null where the browser gives none. */
  const context = () => {
    try {
      return canvas.getContext("2d");
    } catch {
      return null;
    }
  };

  function draw() {
    const ctx = context();
    if (!ctx) return;
    const dpr = globalThis.devicePixelRatio || 1;
    const { width: w, height: h } = layout;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.height = `${h}px`;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const ink = getComputedStyle(canvas).color || "#000";
    const names = rows();
    const n = layout.n;
    /** Draw a tree in a square. @param {string} label @param {number} x @param {number} y @param {number} s */
    const tree = (label, x, y, s) => {
      const seg = trees.get(label);
      if (!seg || s < 4) return;
      const pad = Math.max(1, s * 0.12), k = s - 2 * pad;
      ctx.beginPath();
      for (let i = 0; i < seg.length; i += 4) {
        ctx.moveTo(x + pad + k * seg[i], y + pad + k * seg[i + 1]);
        ctx.lineTo(x + pad + k * seg[i + 2], y + pad + k * seg[i + 3]);
      }
      ctx.stroke();
    };
    const { x0, left, top, cell, matrixY, stripTree, stripPerRow } = layout;
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.85;
    if (layout.tier === "plain") {
      // The strip of trees, centered while it is one row.
      const sx = Math.floor((layout.width - Math.min(names.length, stripPerRow) * stripTree) / 2);
      names.forEach((label, i) => tree(label, sx + (i % stripPerRow) * stripTree,
        Math.floor(i / stripPerRow) * stripTree, stripTree));
    } else {
      // The tree of each gene above its column, and beside its row when the
      // tier labels both edges.
      names.slice(0, n).forEach((label, i) => {
        tree(label, x0 + left + i * cell, matrixY, cell);
        if (left > 0) tree(label, x0, matrixY + top + i * cell, cell);
      });
    }
    // The matrix: the cells of the upper triangle, faint, then the pairs
    // measured.
    const mx = x0 + left, my = matrixY + top;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const x = mx + j * cell, y = my + i * cell;
        const set = pairSet[i * n + j] === 1;
        const color = set ? colorOf(pairs[i * n + j]) : null;
        if (layout.tier === "plain") {
          ctx.globalAlpha = set ? (color ? 1 : NEUTRAL) : FAINT;
          ctx.fillStyle = color ?? ink;
          ctx.fillRect(x, y, Math.max(cell, 1), Math.max(cell, 1));
        } else {
          ctx.globalAlpha = FAINT;
          ctx.fillStyle = ink;
          ctx.fillRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
          if (!set) continue;
          ctx.globalAlpha = color ? 1 : NEUTRAL;
          ctx.fillStyle = color ?? ink;
          ctx.beginPath();
          ctx.arc(x + cell / 2, y + cell / 2, Math.max(1.5, DOT_RADIUS * cell), 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    // The strip of triples.
    const g = layout.glyph;
    const inset = g >= 6 ? 1 : 0;
    // Centered while it is one row, and wrapped after.
    const gx = Math.floor((layout.width - Math.min(layout.triples, layout.perRow) * g) / 2);
    for (let t = 0; t < layout.triples; t++) {
      const x = gx + (t % layout.perRow) * g, y = layout.placementY + Math.floor(t / layout.perRow) * g;
      const set = tripleSet[t] === 1;
      const color = set ? colorOf(triples[t]) : null;
      ctx.globalAlpha = set ? (color ? 1 : NEUTRAL) : FAINT;
      ctx.fillStyle = color ?? ink;
      ctx.beginPath();
      ctx.moveTo(x + g / 2, y + inset);
      ctx.lineTo(x + g - inset, y + g - inset);
      ctx.lineTo(x + inset, y + g - inset);
      ctx.closePath();
      ctx.fill();
      if (chosen.has(t)) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = ink;
        ctx.lineWidth = g >= 8 ? 1.5 : 1;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }

  return {
    /** Start a chart search of a count of candidate genes. @param {number} geneCount */
    reset(geneCount) {
      genes = geneCount;
      trees.clear();
      labels = null;
      pairs = new Float64Array(0);
      pairSet = new Uint8Array(0);
      triples = new Float64Array(0);
      tripleSet = new Uint8Array(0);
      chosen = new Set();
      relayout();
      schedule();
    },
    /** A gene's tree. @param {Extract<StepEvent, {kind: "tree"}>} event */
    tree(event) {
      try {
        trees.set(event.label, treeSegments(event.newick));
      } catch {
        // A tree that the layout cannot read shows as an empty label.
        trees.set(event.label, new Float32Array(0));
      }
      schedule();
    },
    /**
     * The pool of a chart search, whose labels index the pairs and the
     * triples that follow.  A new pool clears them.
     * @param {Extract<StepEvent, {kind: "pool"}>} event
     */
    pool(event) {
      labels = [...event.labels];
      const n = labels.length;
      pairs = new Float64Array(n * n).fill(Number.NaN);
      pairSet = new Uint8Array(n * n);
      triples = new Float64Array(triplesOf(n)).fill(Number.NaN);
      tripleSet = new Uint8Array(triplesOf(n));
      chosen = new Set();
      relayout();
      schedule();
    },
    /** An anchor pair measured. @param {Extract<StepEvent, {kind: "pair"}>} event */
    pair({ i, j, quality }) {
      const n = labels?.length ?? 0;
      const [a, b] = i < j ? [i, j] : [j, i];
      if (a === b || b >= n) return;
      pairs[a * n + b] = quality;
      pairSet[a * n + b] = 1;
      schedule();
    },
    /** A triple of anchors measured. @param {Extract<StepEvent, {kind: "triple"}>} event */
    triple({ column, quality }) {
      if (column < 0 || column >= triples.length) return;
      triples[column] = quality;
      tripleSet[column] = 1;
      schedule();
    },
    /** The charts chosen, which the strip outlines. @param {Extract<StepEvent, {kind: "chosen"}>} event */
    chosen(event) {
      chosen = new Set(event.columns.filter((c) => Number.isInteger(c)));
      schedule();
    },
    /** Lay the figure out again for the canvas's width. */
    resize() {
      relayout();
      schedule();
    },
    /** The tier of the figure. */
    get tier() { return layout.tier; },
    /** The layout of the figure. */
    get layout() { return layout; },
    /** The labels of the matrix's rows, in their order. */
    rowLabels: () => rows().slice(0, layout.n),
    /**
     * The color of the dot of the cell at row i and column j: the palette's
     * color of the pair's quality, neutral for a pair with no quality, and
     * null for an empty cell.
     * @param {number} i @param {number} j
     */
    cellColor(i, j) {
      const n = labels?.length ?? 0;
      if (i >= j || j >= n || pairSet[i * n + j] !== 1) return null;
      return colorOf(pairs[i * n + j]) ?? "neutral";
    },
    /** The glyph of each triple: its color, or null before it is measured, and whether it is chosen. */
    glyphs: () => Array.from(triples, (q, t) => ({ color: tripleSet[t] === 1 ? colorOf(q) ?? "neutral" : null,
      chosen: chosen.has(t) })),
  };
}
