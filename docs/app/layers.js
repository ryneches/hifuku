// The layers of trees that a reader drops on the chart: each file of one or
// more Newick trees is a layer, drawn over the elites (layer 0) as pins at
// the trees' places.  This module reads a file into a layer and places its
// trees on a chart; main.js keeps the layers and gives them to the chart.
import { readNewick, splitNewick } from "@hifuku/phylo/newick.js";
import { pyStrip } from "@hifuku/phylo/text.js";
import { locateTree } from "./chart.js";
import { LAYER_NOTE } from "./support.js";

/** @typedef {import("@hifuku/phylo/tree.js").Tree} Tree */
/** @typedef {ReturnType<typeof import("./inputs.js").prepareFramework>} Prepared */

/**
 * The colors of the layers, in the order the layers come, and again after
 * the last.  They are apart from the chart's color scale (viridis: purple,
 * blue, green, yellow), so that a pin shows on any cell.
 */
export const LAYER_COLORS = ["#d62728", "#ff7f0e", "#e377c2", "#8c564b", "#f5f5f5", "#000000"];

/**
 * A layer of the trees in a file: its id, its label (the file's name), its
 * color, its display mode, and each tree's Newick text and tree, or the
 * reason it could not be read.
 * @typedef {{id: string, label: string, color: string, mode: string,
 *   trees: {text: string, tree: Tree|null, error: string|null}[]}} LayerSource
 */

/**
 * The layer of a file's trees.  The layer's id is its label, made unique
 * among the ids already taken by a count.
 * @param {string} name  the file's name
 * @param {string} text  the file's text
 * @param {Set<string>} taken  the ids of the layers there are
 * @returns {LayerSource}
 */
export function layerFromText(name, text, taken) {
  let id = name;
  for (let k = 2; taken.has(id); k++) id = `${name} (${k})`;
  return {
    id, label: id, color: LAYER_COLORS[taken.size % LAYER_COLORS.length], mode: "visible",
    trees: splitNewick(text).map((t) => {
      try {
        return { text: pyStrip(t), tree: readNewick(t).tree, error: null };
      } catch (err) {
        return { text: pyStrip(t), tree: null, error: /** @type {Error} */ (err).message };
      }
    }),
  };
}

/**
 * The places of a layer's trees on a chart, (lambda1, lambda2) pairs in file
 * order, NaN for a tree with no place, and the reason each such tree has
 * none, by its index.  On a chart of the quartet metric, no tree has a
 * place (support.js).
 * @param {LayerSource} layer @param {Prepared} prepared
 * @returns {{points: Float64Array, missing: Map<number, string>}}
 */
export function placeLayer(layer, prepared) {
  const points = new Float64Array(2 * layer.trees.length).fill(NaN);
  /** @type {Map<number, string>} */
  const missing = new Map();
  layer.trees.forEach((t, k) => {
    if (t.tree === null) {
      missing.set(k, `it could not be read: ${t.error}`);
      return;
    }
    if (prepared.metric.quartet) {
      missing.set(k, LAYER_NOTE);
      return;
    }
    const place = locateTree(t.tree, prepared.anchors, prepared.chart.vertices, prepared.metric);
    if ("error" in place) {
      missing.set(k, place.error);
      return;
    }
    points[2 * k] = place.lambda[0];
    points[2 * k + 1] = place.lambda[1];
  });
  return { points, missing };
}

/**
 * The key under which a pin's tree goes to the tree widget and the linked
 * selection, and back.  An elite's key is "i,j", so the two never meet.
 * @param {string} layer @param {number} index
 */
export function pinKey(layer, index) {
  return `pin/${index}/${layer}`;
}

/** @param {string|null} key @returns {{layer: string, index: number}|null} */
export function pinOfKey(key) {
  const m = key === null ? null : /^pin\/(\d+)\/(.*)$/s.exec(key);
  return m ? { layer: m[2], index: Number(m[1]) } : null;
}

/**
 * Whether a file's text looks like Newick: its first character, past blank
 * space and bracketed comments, is "(".  A comment can come first, as the
 * rooting comments [&R] and [&U] that some programs write before a tree.
 * @param {string} text
 */
export function looksLikeNewick(text) {
  let rest = pyStrip(text.slice(0, 4096));
  while (rest.startsWith("[")) {
    const end = rest.indexOf("]");
    if (end < 0) return false;
    rest = pyStrip(rest.slice(end + 1));
  }
  return rest.startsWith("(");
}
