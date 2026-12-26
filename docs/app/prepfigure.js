// The schematic figure of the preparation popup (prepare.js): the matrix of
// anchor pairs, turned 45 degrees so that its diagonal lies along the bottom
// and its upper triangle rises above it, with the anchor tree of each gene,
// drawn small as it is built, below its place on the diagonal; a dot in each
// cell of the triangle as its pair is measured, colored by the pair's
// quality; and a strip of triangle glyphs, one for each candidate triple of
// anchors, colored by its triangle quality Q as its genes are measured, with
// the chosen charts outlined at the end.  The cell of the pair (i, j) lies
// above the point midway between genes i and j, at a height that grows with
// j - i.  The figure is a schematic for a reader, not a readout: it has no
// axes and no numbers, and the popup's step lines carry the numbers.
//
// The figure is legible in two tiers, by the count of genes and the width
// of the canvas:
//
// - labeled: up to LABELED_MAX_GENES genes, when each gene has at least
//   LABEL_CELL_MIN_PX along the diagonal, the trees stand below the diagonal;
// - plain: more genes, or a canvas too narrow for the labels: the trees show
//   as a strip that fills during the tree step, and the triangle is a plain
//   grid of colored cells.
//
// The figure has a bounded size and draws a bounded count of shapes in a
// frame, whatever the count of genes.  Above MATRIX_CELLS_MAX genes, each
// cell of the plain matrix stands for a block of genes on each side, and
// shows the best quality of the pairs in the block.  Above
// PLACEMENT_GLYPHS_MAX triples, each glyph stands for a group of
// consecutive triples, shows the best quality Q in the group, and is
// outlined when the group holds a chosen chart.
import { equalAngleLayout } from "./widgets/tree/tree.js";

/** The most genes whose trees stand below the diagonal of the matrix. */
export const LABELED_MAX_GENES = 30;
/** The least width of a gene along the diagonal, in CSS pixels, at which its tree stands below it. */
export const LABEL_CELL_MIN_PX = 12;
/** The most cells on a side of the matrix; above it, a cell stands for a block of genes. */
export const MATRIX_CELLS_MAX = 120;
/** The most glyphs in the strip of triples; above it, a glyph stands for a group of triples. */
export const PLACEMENT_GLYPHS_MAX = 2048;
/** The largest width of a gene along the diagonal, in CSS pixels. */
const CELL_MAX_PX = 44;
/** The largest width of the diagonal, in CSS pixels. */
const MATRIX_MAX_PX = 432;
/** The radius of a dot, as a fraction of the width of a cell (a square turned 45 degrees, measured corner to corner). */
const DOT_RADIUS = 0.24;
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
/** @typedef {"labeled"|"plain"} Tier */
/**
 * The places of the figure's parts, in CSS pixels.  n is the count of genes
 * of the matrix.  strip is the height of the strip of trees (plain tier),
 * stripTree the side of a tree in it and stripPerRow the trees in a row.
 * x0 is the left end of the diagonal.  block is the count of genes on each
 * side of a cell, cells the count of cells on a side of the matrix, and cell
 * the width of a cell along the diagonal, corner to corner.  diagonal is 1
 * when the cells of the diagonal are left out (each cell stands for one
 * gene) and 0 when they are drawn.  matrixY is the top of the triangle,
 * base the line of the diagonal, and label the height of the band of trees
 * below it (labeled tier).  triples is the count of triples, group the count
 * of triples of a glyph, glyphs the count of glyphs, glyph the side of a
 * glyph and perRow the glyphs in a row.  height is the height of the whole
 * figure.
 * @typedef {{tier: Tier, n: number, width: number, x0: number, strip: number, stripTree: number,
 *   stripPerRow: number, block: number, cells: number, cell: number, diagonal: number, matrixY: number,
 *   base: number, label: number, triples: number, group: number, glyphs: number, glyph: number,
 *   perRow: number, placementY: number, height: number}} FigureLayout
 */

/**
 * The tier of the figure for a count of genes on a canvas of a width.
 * @param {number} n @param {number} width  in CSS pixels
 * @returns {Tier}
 */
export function tierOf(n, width) {
  if (n > LABELED_MAX_GENES) return "plain";
  return Math.min(width, MATRIX_MAX_PX) / Math.max(n, 1) >= LABEL_CELL_MIN_PX ? "labeled" : "plain";
}

/** The count of triples a < b < c of n anchors. @param {number} n */
const triplesOf = (n) => (n < 3 ? 0 : (n * (n - 1) * (n - 2)) / 6);

/**
 * The count of genes on each side of a cell of the matrix of n genes, and
 * the count of cells on a side.
 * @param {number} n
 */
function blocksOf(n) {
  const block = Math.max(1, Math.ceil(n / MATRIX_CELLS_MAX));
  return { block, cells: Math.ceil(n / block) };
}

/**
 * The count of triples of a glyph, and the count of glyphs, for a count of triples.
 * @param {number} triples
 */
function groupsOf(triples) {
  const group = Math.max(1, Math.ceil(triples / PLACEMENT_GLYPHS_MAX));
  return { group, glyphs: Math.ceil(triples / group) };
}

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
  // The labeled tier has at most LABELED_MAX_GENES genes, thus one gene on
  // each side of a cell.
  const { block, cells } = blocksOf(Math.max(n, 1));
  const diagonal = block > 1 ? 0 : 1;
  let cell, label = 0, strip = 0, stripTree = 0, stripPerRow = 0;
  if (tier === "labeled") {
    cell = Math.min(CELL_MAX_PX, Math.floor(side / cells));
    label = cell;
  } else {
    cell = Math.min(CELL_MAX_PX, side / cells);
    stripTree = sideOf(Math.max(n, 1), width, STRIP_HEIGHT_PX, STRIP_TREE_MIN_PX, STRIP_TREE_MAX_PX);
    stripPerRow = Math.max(1, Math.floor(width / stripTree));
    strip = n === 0 ? 0 : Math.ceil(n / stripPerRow) * stripTree;
  }
  const x0 = Math.max(0, Math.floor((width - cell * cells) / 2));
  const matrixY = strip + (strip > 0 ? GAP_PX : 0);
  // The triangle's height: half a cell for each row of cells, and half a
  // cell for the top corner of the highest.
  const base = matrixY + ((cells - diagonal + 1) * cell) / 2;
  const { group, glyphs } = groupsOf(triples);
  const glyph = sideOf(glyphs, width, PLACEMENT_HEIGHT_PX, GLYPH_MIN_PX, GLYPH_MAX_PX);
  const perRow = Math.max(1, Math.floor(width / glyph));
  const placementY = Math.ceil(base + label + GAP_PX);
  const height = Math.ceil(placementY + (glyphs === 0 ? 0 : Math.ceil(glyphs / perRow) * glyph));
  return { tier, n, width, x0, strip, stripTree, stripPerRow, block, cells, cell, diagonal, matrixY, base, label,
    triples, group, glyphs, glyph, perRow, placementY, height };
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
  /** The count of genes on each side of a cell, and the count of cells on a side of the matrix. */
  let blocks = blocksOf(0);
  /** The best quality of the pairs measured in each cell, at row * cells + column; NaN where it has none. */
  let cellBest = new Float64Array(0);
  /** Whether each cell holds a pair measured. */
  let cellSet = new Uint8Array(0);
  /** The count of triples of the pool. */
  let tripleCount = 0;
  /** The count of triples of a glyph, and the count of glyphs. */
  let groups = groupsOf(0);
  /** The best quality Q of the triples measured in each glyph's group; NaN where it has none. */
  let glyphBest = new Float64Array(0);
  /** Whether each glyph's group holds a triple measured. */
  let glyphSet = new Uint8Array(0);
  /** The glyphs whose groups hold a chosen chart. @type {Set<number>} */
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
  /**
   * Keep the best of the qualities of a bin: the largest number.
   * @param {Float64Array} best @param {number} k @param {number} q
   */
  const keepBest = (best, k, q) => {
    if (Number.isFinite(q) && !(best[k] >= q)) best[k] = q;
  };

  // The canvas carries its tier, for the page's styles and checks.
  const relayout = () => {
    layout = layoutOf(count(), labels ? tripleCount : triplesOf(genes), width());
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
    const { x0, cell, base, stripTree, stripPerRow, cells, diagonal } = layout;
    ctx.strokeStyle = ink;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.85;
    if (layout.tier === "plain") {
      // The strip of trees, centered while it is one row.
      const sx = Math.floor((layout.width - Math.min(names.length, stripPerRow) * stripTree) / 2);
      names.forEach((label, i) => tree(label, sx + (i % stripPerRow) * stripTree,
        Math.floor(i / stripPerRow) * stripTree, stripTree));
    } else {
      // The tree of each gene below its place on the diagonal.
      names.slice(0, n).forEach((label, i) => tree(label, x0 + i * cell, base, cell));
    }
    // The matrix: the cells of the upper triangle, faint, then the pairs
    // measured.  A cell on the diagonal holds pairs when it stands for a
    // block of more than one gene.  The cell of (i, j) is a square turned 45
    // degrees, centered above the point midway between i and j.
    /** Trace the outline of the cell centered at (cx, cy), r from its center to a corner. @param {number} cx @param {number} cy @param {number} r */
    const diamond = (cx, cy, r) => {
      ctx.beginPath();
      ctx.moveTo(cx, cy - r);
      ctx.lineTo(cx + r, cy);
      ctx.lineTo(cx, cy + r);
      ctx.lineTo(cx - r, cy);
      ctx.closePath();
    };
    const half = cell / 2;
    for (let i = 0; i < cells; i++) {
      for (let j = i + diagonal; j < cells; j++) {
        const cx = x0 + (i + j + 1) * half, cy = base - (j - i + 1 - diagonal) * half;
        const set = cellSet[i * cells + j] === 1;
        const color = set ? colorOf(cellBest[i * cells + j]) : null;
        if (layout.tier === "plain") {
          ctx.globalAlpha = set ? (color ? 1 : NEUTRAL) : FAINT;
          ctx.fillStyle = color ?? ink;
          diamond(cx, cy, Math.max(half, 0.5));
          ctx.fill();
        } else {
          ctx.globalAlpha = FAINT;
          ctx.fillStyle = ink;
          diamond(cx, cy, half - 0.7);
          ctx.fill();
          if (!set) continue;
          ctx.globalAlpha = color ? 1 : NEUTRAL;
          ctx.fillStyle = color ?? ink;
          ctx.beginPath();
          ctx.arc(cx, cy, Math.max(1.5, DOT_RADIUS * cell), 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
    // The strip of triples, one glyph for each group of triples.
    const g = layout.glyph;
    const inset = g >= 6 ? 1 : 0;
    // Centered while it is one row, and wrapped after.
    const gx = Math.floor((layout.width - Math.min(layout.glyphs, layout.perRow) * g) / 2);
    for (let t = 0; t < layout.glyphs; t++) {
      const x = gx + (t % layout.perRow) * g, y = layout.placementY + Math.floor(t / layout.perRow) * g;
      const set = glyphSet[t] === 1;
      const color = set ? colorOf(glyphBest[t]) : null;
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
      blocks = blocksOf(0);
      cellBest = new Float64Array(0);
      cellSet = new Uint8Array(0);
      tripleCount = 0;
      groups = groupsOf(0);
      glyphBest = new Float64Array(0);
      glyphSet = new Uint8Array(0);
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
      blocks = blocksOf(n);
      cellBest = new Float64Array(blocks.cells * blocks.cells).fill(Number.NaN);
      cellSet = new Uint8Array(blocks.cells * blocks.cells);
      tripleCount = triplesOf(n);
      groups = groupsOf(tripleCount);
      glyphBest = new Float64Array(groups.glyphs).fill(Number.NaN);
      glyphSet = new Uint8Array(groups.glyphs);
      chosen = new Set();
      relayout();
      schedule();
    },
    /**
     * An anchor pair measured, which fills the cell of its block.
     * @param {Extract<StepEvent, {kind: "pair"}>} event
     */
    pair({ i, j, quality }) {
      const n = labels?.length ?? 0;
      const [a, b] = i < j ? [i, j] : [j, i];
      if (a === b || b >= n) return;
      const k = Math.floor(a / blocks.block) * blocks.cells + Math.floor(b / blocks.block);
      keepBest(cellBest, k, quality);
      cellSet[k] = 1;
      schedule();
    },
    /**
     * A triple of anchors measured, which fills the glyph of its group.
     * @param {Extract<StepEvent, {kind: "triple"}>} event
     */
    triple({ column, quality }) {
      if (!(column >= 0 && column < tripleCount)) return;
      const t = Math.floor(column / groups.group);
      keepBest(glyphBest, t, quality);
      glyphSet[t] = 1;
      schedule();
    },
    /**
     * The charts chosen, whose glyphs the strip outlines.
     * @param {Extract<StepEvent, {kind: "chosen"}>} event
     */
    chosen(event) {
      chosen = new Set(event.columns.filter((c) => Number.isInteger(c) && c >= 0 && c < tripleCount)
        .map((c) => Math.floor(c / groups.group)));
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
     * The color of the cell at row i and column j of the matrix: the
     * palette's color of the best quality of its pairs, neutral for pairs
     * with no quality, and null for an empty cell.
     * @param {number} i @param {number} j
     */
    cellColor(i, j) {
      const { cells } = blocks;
      if (i > j || (i === j && blocks.block === 1) || j >= cells || cellSet[i * cells + j] !== 1) return null;
      return colorOf(cellBest[i * cells + j]) ?? "neutral";
    },
    /**
     * Each glyph: the color of the best quality Q of its group, or null
     * before a triple of the group is measured, and whether the group holds
     * a chosen chart.
     */
    glyphs: () => Array.from(glyphBest, (q, t) => ({ color: glyphSet[t] === 1 ? colorOf(q) ?? "neutral" : null,
      chosen: chosen.has(t) })),
  };
}
