// A Newick reader that gives the trees of hifuku.tree_io.read_tree: the same
// nodes, numbered alike, with the same labels and lengths.
//
// The reader works on the UTF-8 bytes of the text, as _read_newick_arrays
// does.  At each position it tries, in order, a single-quoted label, a
// structural character, an unquoted label, a length and a bracketed comment,
// and it skips a byte that none of them matches.  An open bracket starts a
// child of the current node, a comma a sibling, and a close bracket returns
// to the parent.  A label or a length replaces any earlier one on the same
// node.  A node with more than two children becomes a chain that nests to the
// right, with zero-length edges.  Nodes are numbered in left-first pre-order:
// leaves first, then internal nodes, then the root last.
//
// Ref: quarimo (iterative parser pattern; leaves-first array layout).
// Ref: minh2020iqtree2 (zero-length branch convention for polytomies).

import { formatG17 } from "@hifuku/exact/format.js";
import { pyStrip } from "./text.js";

/** @typedef {import("./tree.js").Tree} Tree */

const QUOTE = 39, OPEN = 40, CLOSE = 41, COMMA = 44, SEMI = 59;
const COLON = 58, LBRACKET = 91, RBRACKET = 93;
const PLUS = 43, MINUS = 45, POINT = 46, UPPER_E = 69, LOWER_E = 101;

/** Python's s.rstrip(";"). @param {string} s */
const rstripSemi = (s) => s.replace(/;+$/, "");

/** @param {number} c */
const isDigit = (c) => c >= 48 && c <= 57;

/** True for a byte an unquoted label cannot hold: (),;:[] @param {number} c */
const stopsUnquoted = (c) =>
  c === OPEN || c === CLOSE || c === COMMA || c === SEMI || c === COLON || c === LBRACKET || c === RBRACKET;

/**
 * The index of the quote that closes a quoted label opened at p, or -1, as
 * tree_io._quoted_label_end: a run of an odd number of quotes ends the label
 * at its last quote; a run of an even number is escaped quotes.  When the
 * text ends before an odd run, the label ends one quote before the end of the
 * last even run.
 * @param {Uint8Array} buf @param {number} p
 */
function quotedLabelEnd(buf, p) {
  const n = buf.length;
  let fallback = -1;
  let q = p + 1;
  while (q < n) {
    if (buf[q] !== QUOTE) {
      q += 1;
      continue;
    }
    let r = q;
    while (r < n && buf[r] === QUOTE) r += 1;
    const run = r - q;
    if (run % 2 === 1) return q + run - 1;
    fallback = q + run - 2;
    q = r;
  }
  return fallback;
}

/**
 * The end of the length whose colon is at p, or -1 when none follows, as
 * tree_io._length_end: :[+-]?\d*\.?\d+([eE][+-]?\d+)?
 * @param {Uint8Array} buf @param {number} p
 */
function lengthEnd(buf, p) {
  const n = buf.length;
  let q = p + 1;
  if (q < n && (buf[q] === PLUS || buf[q] === MINUS)) q += 1;
  const start = q;
  while (q < n && isDigit(buf[q])) q += 1;
  if (q + 1 < n && buf[q] === POINT && isDigit(buf[q + 1])) {
    q += 1;
    while (q < n && isDigit(buf[q])) q += 1;
  } else if (q === start) {
    return -1;
  }
  if (q < n && (buf[q] === UPPER_E || buf[q] === LOWER_E)) {
    let e = q + 1;
    if (e < n && (buf[e] === PLUS || buf[e] === MINUS)) e += 1;
    if (e < n && isDigit(buf[e])) {
      while (e < n && isDigit(buf[e])) e += 1;
      q = e;
    }
  }
  return q;
}

/**
 * The node arrays and the label and length spans of the bytes, as
 * tree_io._read_newick_arrays.
 * @param {Uint8Array} buf
 */
function readArrays(buf) {
  const n = buf.length;
  let cap = 1;
  for (let i = 0; i < n; i++) if (buf[i] === OPEN || buf[i] === COMMA) cap += 2;
  const firstChild = new Int32Array(cap).fill(-1);
  const nextSibling = new Int32Array(cap).fill(-1);
  const lastChild = new Int32Array(cap).fill(-1);
  const nChildren = new Int32Array(cap);
  const labelA = new Int32Array(cap).fill(-1);
  const labelB = new Int32Array(cap).fill(-1);
  const labelQuoted = new Uint8Array(cap);
  const lengthA = new Int32Array(cap).fill(-1);
  const lengthB = new Int32Array(cap).fill(-1);
  const zeroEdge = new Uint8Array(cap);
  const stack = new Int32Array(cap);

  let count = 1;
  let current = 0;
  let top = 0;
  let p = 0;
  while (p < n) {
    const c = buf[p];
    if (c === QUOTE) {
      const e = quotedLabelEnd(buf, p);
      if (e >= 0) {
        labelA[current] = p;
        labelB[current] = e + 1;
        labelQuoted[current] = 1;
        p = e + 1;
        continue;
      }
    }
    if (c === OPEN) {
      stack[top++] = current;
      const child = count++;
      if (nChildren[current] === 0) firstChild[current] = child;
      else nextSibling[lastChild[current]] = child;
      lastChild[current] = child;
      nChildren[current] += 1;
      current = child;
      p += 1;
    } else if (c === CLOSE) {
      if (top > 0) current = stack[--top];
      p += 1;
    } else if (c === COMMA) {
      if (top > 0) {
        const owner = stack[top - 1];
        const sibling = count++;
        nextSibling[lastChild[owner]] = sibling;
        lastChild[owner] = sibling;
        nChildren[owner] += 1;
        current = sibling;
      }
      p += 1;
    } else if (c === SEMI) {
      p += 1;
    } else if (!stopsUnquoted(c)) {
      let q = p;
      while (q < n && !stopsUnquoted(buf[q])) q += 1;
      labelA[current] = p;
      labelB[current] = q;
      labelQuoted[current] = c === QUOTE ? 1 : 0;
      p = q;
    } else if (c === COLON) {
      const e = lengthEnd(buf, p);
      if (e >= 0) {
        lengthA[current] = p + 1;
        lengthB[current] = e;
        p = e;
      } else {
        p += 1;
      }
    } else if (c === LBRACKET) {
      let q = p + 1;
      while (q < n && buf[q] !== RBRACKET) q += 1;
      p = q < n ? q + 1 : p + 1;
    } else {
      p += 1;
    }
  }

  // Split each polytomy: children c0 to ck become c0 and N(c1, N(c2, ...)).
  let hadPolytomy = false;
  const kids = new Int32Array(cap);
  const nParsed = count;
  for (let v = 0; v < nParsed; v++) {
    const k = nChildren[v];
    if (k <= 2) continue;
    hadPolytomy = true;
    let c = firstChild[v];
    for (let i = 0; i < k; i++) {
      kids[i] = c;
      c = nextSibling[c];
    }
    let right = kids[k - 1];
    for (let i = k - 2; i > 0; i--) {
      const node = count++;
      zeroEdge[node] = 1;
      firstChild[node] = kids[i];
      nextSibling[kids[i]] = right;
      nextSibling[right] = -1;
      lastChild[node] = right;
      nChildren[node] = 2;
      right = node;
    }
    firstChild[v] = kids[0];
    nextSibling[kids[0]] = right;
    nextSibling[right] = -1;
    lastChild[v] = right;
    nChildren[v] = 2;
  }

  // Left-first pre-order: leaves in the order met, internal nodes likewise.
  const leaves = new Int32Array(count);
  const internals = new Int32Array(count);
  let nLeaves = 0;
  let nInternal = 0;
  const walk = new Int32Array(count);
  walk[0] = 0;
  let t = 1;
  while (t > 0) {
    const v = walk[--t];
    if (nChildren[v] === 0) leaves[nLeaves++] = v;
    else if (v !== 0) internals[nInternal++] = v;
    const k = nChildren[v];
    let c = firstChild[v];
    for (let i = 0; i < k; i++) {
      kids[i] = c;
      c = nextSibling[c];
    }
    for (let i = k - 1; i >= 0; i--) walk[t++] = kids[i];
  }

  const nNodes = nLeaves + nInternal + 1;
  const index = new Int32Array(count).fill(-1);
  for (let i = 0; i < nLeaves; i++) index[leaves[i]] = i;
  for (let i = 0; i < nInternal; i++) index[internals[i]] = nLeaves + i;
  index[0] = nNodes - 1;

  const out = {
    parent: new Array(nNodes).fill(-1), left: new Array(nNodes).fill(-1), right: new Array(nNodes).fill(-1),
    labelA: new Array(nNodes).fill(-1), labelB: new Array(nNodes).fill(-1), quoted: new Array(nNodes).fill(0),
    lengthA: new Array(nNodes).fill(-1), lengthB: new Array(nNodes).fill(-1), zero: new Array(nNodes).fill(0),
    nLeaves, hadPolytomy, error: false,
  };
  // The root is placed last.  A root with no children is also a leaf, so it is
  // placed twice, and the second placement is the one that holds.
  for (let part = 0; part < 3; part++) {
    const m = part === 0 ? nLeaves : part === 1 ? nInternal : 1;
    for (let j = 0; j < m; j++) {
      const v = part === 0 ? leaves[j] : part === 1 ? internals[j] : 0;
      const i = index[v];
      out.labelA[i] = labelA[v];
      out.labelB[i] = labelB[v];
      out.quoted[i] = labelQuoted[v];
      out.lengthA[i] = lengthA[v];
      out.lengthB[i] = lengthB[v];
      out.zero[i] = zeroEdge[v];
      if (nChildren[v] === 0) continue;
      if (nChildren[v] === 1) {
        out.error = true;
        continue;
      }
      const lc = index[firstChild[v]];
      const rc = index[nextSibling[firstChild[v]]];
      out.left[i] = lc;
      out.right[i] = rc;
      out.parent[lc] = i;
      out.parent[rc] = i;
    }
  }
  return out;
}

// ignoreBOM keeps a U+FEFF at the start of a span, which Python keeps; by
// default a TextDecoder drops it.
const DECODER = new TextDecoder("utf-8", { ignoreBOM: true });

/**
 * The tree of a Newick text, as tree_io.read_tree makes it.  The text loses
 * the whitespace at its ends and its trailing semicolons, twice, as read_tree
 * and _parse_newick each strip it.  A quoted label loses its quotes and has
 * each doubled quote made single; a label loses the whitespace at its ends,
 * as Python's str.strip removes it; a length is the nearest double to its
 * decimal, as Python's float gives.  A node with one child is refused.
 *
 * @param {string} text
 * @returns {{tree: Tree, labels: string[], hadPolytomy: boolean}}
 *   tree, whose names are the leaves'; labels, the label of every node, an
 *   empty string where there is none; hadPolytomy, whether a node with more
 *   than two children was split.
 */
export function readNewick(text) {
  const body = rstripSemi(pyStrip(rstripSemi(pyStrip(text))));
  const buf = new TextEncoder().encode(body);
  const a = readArrays(buf);
  if (a.error) throw new Error("a Newick node has one child, and a node in this layout has none or two");
  const nNodes = a.parent.length;
  const labels = new Array(nNodes).fill("");
  const edge = new Array(nNodes).fill(NaN);
  for (let i = 0; i < nNodes; i++) {
    if (a.labelA[i] >= 0) {
      let label = DECODER.decode(buf.subarray(a.labelA[i], a.labelB[i]));
      if (a.quoted[i]) label = Array.from(label).slice(1, -1).join("").replaceAll("''", "'");
      labels[i] = pyStrip(label);
    }
    if (a.zero[i]) edge[i] = 0;
    if (a.lengthA[i] >= 0) edge[i] = Number(DECODER.decode(buf.subarray(a.lengthA[i], a.lengthB[i])));
  }
  edge[nNodes - 1] = NaN;
  return {
    tree: { nLeaves: a.nLeaves, nNodes, names: labels.slice(0, a.nLeaves), parent: a.parent,
            left: a.left, right: a.right, edge },
    labels, hadPolytomy: a.hadPolytomy,
  };
}

const QUOTE_CHARS = new Set(["(", ")", "[", "]", ",", ":", ";", "'", " ", "\t", "\n", "\r"]);

/**
 * A Newick label, single-quoted when it holds a character a reader would
 * misparse, with a quote doubled, as tree_io._quote_label.
 * @param {string} name
 */
export function quoteLabel(name) {
  return name && Array.from(name).some((c) => QUOTE_CHARS.has(c)) ? `'${name.replaceAll("'", "''")}'` : name;
}

/**
 * A tree as Newick text, as HifukuTree.as_newick writes it: the walk from
 * the root, left child first (tree_io._newick_events); each leaf's label;
 * each length as Python's format(x, ".17g"), left out where it is not
 * finite (the root's); and the trailing semicolon.  Internal nodes carry
 * the labels given, none when absent.
 * @param {Tree} tree
 * @param {string[]} [labels]  the label of every node; the leaves' names when absent
 * @returns {string}
 */
export function writeNewick(tree, labels) {
  const name = (/** @type {number} */ v) =>
    quoteLabel(labels ? labels[v] : v < tree.nLeaves ? tree.names[v] : "");
  const length = (/** @type {number} */ v) => (Number.isFinite(tree.edge[v]) ? `:${formatG17(tree.edge[v])}` : "");
  /** @type {string[]} */
  const out = [];
  /** @type {[number, number][]} */
  const stack = [[tree.nNodes - 1, 0]];
  while (stack.length) {
    const top = stack[stack.length - 1];
    const v = top[0];
    if (tree.left[v] === -1) {
      stack.pop();
      out.push(name(v) + length(v));
    } else if (top[1] === 0) {
      out.push("(");
      top[1] = 1;
      stack.push([tree.left[v], 0]);
    } else if (top[1] === 1) {
      out.push(",");
      top[1] = 2;
      stack.push([tree.right[v], 0]);
    } else {
      stack.pop();
      out.push(")" + name(v) + length(v));
    }
  }
  return `${out.join("")};`;
}

/**
 * The texts of the trees in a file that holds one or more Newick trees.
 *
 * Two styles are common, and both are read.  Trees end with a semicolon, as
 * the format asks, wherever the lines break: the text splits at each
 * semicolon outside a quoted label ('...', with '' for a quote) and outside a
 * comment ([...]); a last tree without its semicolon counts too.  Or there is
 * no such semicolon at all, and each line that is not blank holds one tree.
 * @param {string} text
 * @returns {string[]}
 */
export function splitNewick(text) {
  /** @type {string[]} */
  const trees = [];
  let start = 0;
  let quoted = false;
  let comment = false;
  let ended = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (comment) {
      if (c === "]") comment = false;
    } else if (c === "'") {
      quoted = !quoted;
    } else if (!quoted && c === "[") {
      comment = true;
    } else if (!quoted && c === ";") {
      trees.push(text.slice(start, i + 1));
      start = i + 1;
      ended = true;
    }
  }
  if (!ended) return text.split(/\r\n|\r|\n/).filter((line) => pyStrip(line) !== "");
  const rest = text.slice(start);
  if (pyStrip(rest) !== "") trees.push(rest);
  return trees.filter((t) => pyStrip(rstripSemi(pyStrip(t))) !== "");
}

/**
 * Every tree of a file of one or more Newick trees (splitNewick), each read
 * as readNewick reads it, in the order of the file.  A tree that cannot be
 * read is given with its error, in its place, so that the order still says
 * which tree of the file it was.
 * @param {string} text
 * @returns {({tree: Tree, labels: string[], hadPolytomy: boolean} | {error: string})[]}
 */
export function readNewickSet(text) {
  return splitNewick(text).map((t) => {
    try {
      return readNewick(t);
    } catch (err) {
      return { error: /** @type {Error} */ (err).message };
    }
  });
}
