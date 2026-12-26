// @vitest-environment happy-dom
// The schematic figure of the preparation popup (docs/app/prepfigure.js):
// its legibility tiers, and the state that the build's steps fill.  The
// drawing itself needs a 2D context, which happy-dom does not give; the
// tests read the layout and the state that the drawing reads.
import { describe, expect, test } from "vitest";
import { createPrepFigure, LABELED_MAX_GENES, layoutOf, MATRIX_CELLS_MAX, PLACEMENT_GLYPHS_MAX,
  tierOf } from "../../docs/app/prepfigure.js";

/**
 * The bound on the figure's height, in CSS pixels, for a canvas of the
 * smoke test's width.  The browsers' limit on the side of a canvas is
 * near 32,768 device pixels, far above it at any device pixel ratio.
 */
const FIGURE_HEIGHT_BOUND_PX = 720;
/** The width of the figure in the smoke test, in CSS pixels. */
const SMOKE_WIDTH_PX = 432;

/** The count of triples a < b < c of n anchors. @param {number} n */
const triplesOf = (n) => (n * (n - 1) * (n - 2)) / 6;

/** A canvas whose CSS width is the given width, as a laid-out page gives it. @param {number} width */
function canvasOf(width) {
  const canvas = document.createElement("canvas");
  Object.defineProperty(canvas, "clientWidth", { value: width });
  document.body.append(canvas);
  return canvas;
}

/** A palette that names the quality it is given. @param {number} t */
const palette = (t) => `q${t.toFixed(2)}`;

/** The labels of n genes. @param {number} n */
const labelsOf = (n) => Array.from({ length: n }, (_, i) => `g${i + 1}`);

/**
 * A figure of n genes, with the tree of each, on a canvas of a width.
 * @param {number} n @param {number} width
 */
function filled(n, width) {
  const figure = createPrepFigure(canvasOf(width), { palette });
  figure.resize();
  figure.reset(n);
  labelsOf(n).forEach((label, index) => figure.tree({ kind: "tree", index, label, newick: "(a:1,b:1,(c:1,d:1):1);" }));
  figure.pool({ kind: "pool", labels: labelsOf(n), taxa: 4 });
  return figure;
}

describe("the legibility tiers of the figure", () => {
  test("the figure takes the tier for 8, 20 and 40 genes, and for a narrow canvas", () => {
    expect(LABELED_MAX_GENES).toBe(30);
    expect(filled(8, 480).tier).toBe("labeled");
    expect(filled(20, 480).tier).toBe("labeled");
    expect(filled(40, 480).tier).toBe("plain");
    // Too narrow for the tree labels that 20 genes would have.
    expect(filled(20, 150).tier).toBe("plain");
    // The tier follows the canvas when it resizes.
    expect([tierOf(30, 480), tierOf(31, 2000), tierOf(8, 90)]).toEqual(["labeled", "plain", "plain"]);
  });

  test("the trees stand below the diagonal, or show as a strip above the triangle", () => {
    const labeled = filled(8, 480).layout;
    expect(labeled.label).toBe(labeled.cell);
    expect(labeled.strip).toBe(0);
    const plain = filled(40, 480).layout;
    expect(plain.label).toBe(0);
    expect(plain.strip).toBeGreaterThan(0);
    expect(plain.matrixY).toBeGreaterThan(plain.strip);
    // The diagonal and the strips fit the canvas.
    for (const layout of [labeled, filled(20, 480).layout, plain]) {
      expect(layout.x0 + layout.cell * layout.cells).toBeLessThanOrEqual(480);
      expect(layout.perRow * layout.glyph).toBeLessThanOrEqual(480);
    }
  });

  test("the matrix turned 45 degrees is half as tall as it is wide", () => {
    // Without the diagonal, n genes make n - 1 rows of cells, each half a
    // cell above the last, and the top cell's upper corner half a cell more.
    for (const n of [8, 20]) {
      const layout = filled(n, 480).layout;
      expect(layout.diagonal).toBe(1);
      expect(layout.base - layout.matrixY).toBe((n * layout.cell) / 2);
    }
    // With blocks, the diagonal cells are drawn, and they add half a cell.
    const blocked = layoutOf(200, 0, 480);
    expect(blocked.diagonal).toBe(0);
    expect(blocked.base - blocked.matrixY).toBeCloseTo(((blocked.cells + 1) * blocked.cell) / 2);
  });
});

describe("the state that the steps fill", () => {
  test("pairs fill the upper triangle only, with the palette's color of their quality", () => {
    const figure = filled(4, 480);
    figure.pair({ kind: "pair", i: 0, j: 2, quality: 0.5 });
    figure.pair({ kind: "pair", i: 1, j: 3, quality: Number.NaN });
    expect(figure.cellColor(0, 2)).toBe("q0.50");
    // A pair with no quality has a neutral dot; the diagonal and the lower
    // triangle stay empty, and a pair not yet measured has no dot.
    expect(figure.cellColor(1, 3)).toBe("neutral");
    expect(figure.cellColor(2, 0)).toBeNull();
    expect(figure.cellColor(1, 1)).toBeNull();
    expect(figure.cellColor(0, 1)).toBeNull();
  });

  test("triples fill the placement strip, and the chosen ones are marked at the end", () => {
    const figure = filled(4, 480);
    expect(figure.layout.triples).toBe(4);
    figure.triple({ kind: "triple", column: 1, anchors: [0, 1, 3], quality: 0.8 });
    figure.chosen({ kind: "chosen", columns: [1] });
    expect(figure.glyphs()).toEqual([
      { color: null, chosen: false }, { color: "q0.80", chosen: true },
      { color: null, chosen: false }, { color: null, chosen: false }]);
  });

  test("above the cap of glyphs, a glyph shows the best quality of a group of triples", () => {
    // 30 genes have 4,060 triples, so each glyph stands for two of them.
    const figure = filled(30, 480);
    expect(figure.layout.glyphs).toBe(2030);
    figure.triple({ kind: "triple", column: 4, anchors: [0, 1, 6], quality: 0.7 });
    figure.triple({ kind: "triple", column: 5, anchors: [0, 1, 7], quality: 0.3 });
    figure.triple({ kind: "triple", column: 6, anchors: [0, 1, 8], quality: Number.NaN });
    figure.chosen({ kind: "chosen", columns: [5] });
    expect(figure.glyphs().slice(0, 4)).toEqual([
      { color: null, chosen: false }, { color: null, chosen: false },
      { color: "q0.70", chosen: true }, { color: "neutral", chosen: false }]);
  });

  test("above the cap of cells, a cell of the matrix shows the best quality of a block of pairs", () => {
    // 200 genes make a grid of 100 cells on a side, each a block of 2 by 2 genes.
    const figure = filled(200, 480);
    expect(figure.layout.cells).toBe(100);
    figure.pair({ kind: "pair", i: 0, j: 3, quality: 0.4 });
    figure.pair({ kind: "pair", i: 1, j: 2, quality: 0.6 });
    figure.pair({ kind: "pair", i: 0, j: 1, quality: 0.2 });
    expect(figure.cellColor(0, 1)).toBe("q0.60");
    // A block on the diagonal holds the pairs inside it.
    expect(figure.cellColor(0, 0)).toBe("q0.20");
    expect(figure.cellColor(1, 0)).toBeNull();
  });

  test("a new pool, as the quartet rebuild after unplaced genes makes, clears the pairs and the triples", () => {
    const figure = filled(5, 480);
    figure.pair({ kind: "pair", i: 0, j: 1, quality: 0.9 });
    figure.pool({ kind: "pool", labels: ["g1", "g2", "g4", "g5"], taxa: 4 });
    expect(figure.layout.n).toBe(4);
    expect(figure.cellColor(0, 1)).toBeNull();
    // The rows match the trees by label, not by their index among the trees built.
    expect(figure.rowLabels()).toEqual(["g1", "g2", "g4", "g5"]);
  });
});

describe("the size of the figure for large data sets", () => {
  /**
   * A 2D context that counts the shapes that it fills, for a canvas whose
   * browser gives none in the tests.
   */
  const countingContext = () => {
    const counts = { fills: 0 };
    const ctx = new Proxy({}, {
      get: (_target, name) => (name === "fill" || name === "fillRect" ? () => { counts.fills += 1; } : () => {}),
      set: () => true,
    });
    return { ctx, counts };
  };

  test("for 100 and 200 genes the canvas stays within a bound, and each frame fills a bounded count of shapes",
    async () => {
      const { ctx, counts } = countingContext();
      for (const n of [100, 200]) {
        const layout = layoutOf(n, triplesOf(n), SMOKE_WIDTH_PX);
        expect(layout.glyphs).toBeLessThanOrEqual(PLACEMENT_GLYPHS_MAX);
        expect(layout.cells).toBeLessThanOrEqual(MATRIX_CELLS_MAX);
        expect(layout.height).toBeLessThanOrEqual(FIGURE_HEIGHT_BOUND_PX);
        const canvas = canvasOf(SMOKE_WIDTH_PX);
        Object.defineProperty(canvas, "getContext", { value: () => ctx });
        const figure = createPrepFigure(canvas, { palette });
        figure.reset(n);
        figure.pool({ kind: "pool", labels: labelsOf(n), taxa: 4 });
        figure.triple({ kind: "triple", column: 0, anchors: [0, 1, 2], quality: 0.5 });
        counts.fills = 0;
        await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
        // One fill for each glyph and each cell of the upper triangle and
        // its diagonal, at most.
        expect(counts.fills).toBeGreaterThan(0);
        const cellsDrawn = (MATRIX_CELLS_MAX * (MATRIX_CELLS_MAX + 1)) / 2;
        expect(counts.fills).toBeLessThanOrEqual(PLACEMENT_GLYPHS_MAX + cellsDrawn);
        const dpr = globalThis.devicePixelRatio || 1;
        expect(canvas.height).toBeLessThanOrEqual(Math.round(FIGURE_HEIGHT_BOUND_PX * dpr));
      }
    });
});
