// A tree's packed state, as the pool holds it, written as Newick.
// Mirrors hifuku.walk_state.tree_from_state and hifuku.tree_io.as_newick.

import { formatG17 } from "@hifuku/exact/format.js";

const QUOTE = new Set(["(", ")", "[", "]", ",", ":", ";", "'", " ", "\t", "\n", "\r"]);

/**
 * A Newick label, single-quoted when it holds a character a reader would
 * misparse, as tree_io._quote_label.
 * @param {string} name
 */
const quote = (name) =>
  name && [...name].some((c) => QUOTE.has(c)) ? `'${name.replaceAll("'", "''")}'` : name;

/**
 * The Newick of a packed state.  The state holds the parent, the left child,
 * the right child and the edge length of every node, nNodes floats each.
 * The root is node nNodes - 1 and has no length.  The leaves are nodes 0 to
 * nLeaves - 1, named by canon.  The walk takes the left child first.
 * @param {Float32Array} state
 * @param {string[]} canon
 * @param {number} nNodes
 * @param {number} nLeaves
 * @returns {string}
 */
export function stateToNewick(state, canon, nNodes, nLeaves) {
  const left = (/** @type {number} */ v) => Math.round(state[nNodes + v]);
  const right = (/** @type {number} */ v) => Math.round(state[2 * nNodes + v]);
  const length = (/** @type {number} */ v) =>
    v === nNodes - 1 ? "" : ":" + formatG17(state[3 * nNodes + v]);
  const name = (/** @type {number} */ v) => quote(v < nLeaves ? canon[v] : "");
  /** @type {string[]} */
  const out = [];
  /** @type {[number, number][]} */
  const stack = [[nNodes - 1, 0]];
  while (stack.length) {
    const top = stack[stack.length - 1];
    const [v, phase] = top;
    if (left(v) === -1) {
      stack.pop();
      out.push(name(v) + length(v));
    } else if (phase === 0) {
      out.push("(");
      top[1] = 1;
      stack.push([left(v), 0]);
    } else if (phase === 1) {
      out.push(",");
      top[1] = 2;
      stack.push([right(v), 0]);
    } else {
      stack.pop();
      out.push(")" + name(v) + length(v));
    }
  }
  return out.join("") + ";";
}
