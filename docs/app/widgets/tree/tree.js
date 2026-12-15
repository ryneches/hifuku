// An unrooted tree drawn from Newick by the equal-angle algorithm, as an
// anywidget front-end module.  Felsenstein (2004), Inferring Phylogenies,
// chapter 34: each subtree gets an arc of the circle in proportion to its
// leaf count, and each edge points at the middle of its subtree's arc, drawn
// at its branch length.  The tree shown follows the select events of the
// widget's group.  The model contract is in README.md.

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

/** @typedef {{name: string, length: number, children: TreeNode[]}} TreeNode */

/**
 * Read a Newick string: labels plain or single-quoted (a quote doubled
 * inside), and each length after a colon.
 * @param {string} text
 * @returns {TreeNode}
 */
function parseNewick(text) {
  let at = 0;
  const peek = () => text[at];
  const label = () => {
    if (peek() === "'") {
      let out = "";
      at++;
      for (;;) {
        if (text[at] === "'" && text[at + 1] === "'") { out += "'"; at += 2; }
        else if (text[at] === "'") { at++; return out; }
        else if (at >= text.length) throw new Error("a quoted Newick label has no closing quote");
        else out += text[at++];
      }
    }
    const start = at;
    while (at < text.length && !"(),:;".includes(text[at])) at++;
    return text.slice(start, at).trim();
  };
  const length = () => {
    if (peek() !== ":") return 0;
    at++;
    const start = at;
    while (at < text.length && !"(),;".includes(text[at])) at++;
    const field = text.slice(start, at).trim();
    const value = Number(field);
    if (field === "" || !Number.isFinite(value)) {
      throw new Error(`a branch length is not a number: '${field}' at ${start}`);
    }
    return value;
  };
  /** @returns {TreeNode} */
  const node = () => {
    /** @type {TreeNode[]} */
    const children = [];
    if (peek() === "(") {
      at++;
      children.push(node());
      while (peek() === ",") { at++; children.push(node()); }
      if (peek() !== ")") throw new Error(`a Newick string misses a ')' at ${at}`);
      at++;
    }
    const name = label();
    return { name, length: length(), children };
  };
  const root = node();
  const rest = text.slice(at).trim();
  if (rest !== "" && rest !== ";") throw new Error(`a Newick string has text after the end of the tree, at ${at}`);
  return root;
}

/**
 * The equal-angle layout.  nodes[0] is the root, at the origin; each edge is
 * [parent index, child index], and a child's length is its branch length.
 * @param {string} newick
 * @returns {{nodes: {x: number, y: number, name: string, length: number, angle: number}[], edges: [number, number][]}}
 */
function equalAngleLayout(newick) {
  const root = parseNewick(newick);
  /** @type {Map<TreeNode, number>} */
  const leafCount = new Map();
  /** @type {(n: TreeNode) => number} */
  const count = (n) => {
    /** @type {number} */
    const c = n.children.length
      ? n.children.reduce((/** @type {number} */ s, k) => s + count(k), 0) : 1;
    leafCount.set(n, c);
    return c;
  };
  count(root);
  /** @type {{x: number, y: number, name: string, length: number, angle: number}[]} */
  const nodes = [{ x: 0, y: 0, name: root.name, length: 0, angle: 0 }];
  /** @type {[number, number][]} */
  const edges = [];
  /**
   * @param {TreeNode} n
   * @param {number} index
   * @param {number} from
   * @param {number} span
   */
  const place = (n, index, from, span) => {
    let start = from;
    for (const child of n.children) {
      const share = span * /** @type {number} */ (leafCount.get(child)) /
        /** @type {number} */ (leafCount.get(n));
      const angle = start + share / 2;
      const parent = nodes[index];
      const k = nodes.length;
      nodes.push({ x: parent.x + child.length * Math.cos(angle),
                   y: parent.y + child.length * Math.sin(angle),
                   name: child.children.length ? "" : child.name, length: child.length, angle });
      edges.push([index, k]);
      place(child, k, start, share);
      start += share;
    }
  };
  place(root, 0, 0, 2 * Math.PI);
  return { nodes, edges };
}

/**
 * The convex hull of points, counterclockwise, by Andrew's monotone chain.
 * @param {{x: number, y: number}[]} points
 * @returns {{x: number, y: number}[]}
 */
function convexHull(points) {
  const p = [...points].sort((a, b) => a.x - b.x || a.y - b.y);
  if (p.length < 3) return p;
  /** @type {(o: {x: number, y: number}, a: {x: number, y: number}, b: {x: number, y: number}) => number} */
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  /** @type {{x: number, y: number}[]} */
  const lower = [], upper = [];
  for (const q of p) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
    lower.push(q);
  }
  for (let i = p.length - 1; i >= 0; i--) {
    const q = p[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
    upper.push(q);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/**
 * The width and height of the bounding box of points turned by theta.
 * @param {{x: number, y: number}[]} points
 * @param {number} theta
 */
function boxAt(points, theta) {
  const c = Math.cos(theta), s = Math.sin(theta);
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const { x, y } of points) {
    const u = c * x - s * y, v = s * x + c * y;
    if (u < x0) x0 = u;
    if (u > x1) x1 = u;
    if (v < y0) y0 = v;
    if (v > y1) y1 = v;
  }
  return { w: x1 - x0, h: y1 - y0 };
}

/** The angles of the scan that finds where the width and the height bind equally. */
const TURN_SCAN = 256;

/**
 * The turn of the points that fits them in a box of width and height at
 * the largest scale, min(width / w, height / h) for the turned box (w, h).
 * In a box wider than it is tall, this is the turn of least height.
 *
 * Between two angles where a side of the hull is parallel to an axis, each
 * extent is a positive sinusoid of the turn, so it has no minimum inside the
 * interval.  The best scale is then at such an angle, or where the two terms
 * are equal.  The function tries both kinds of angle, and of turns that give
 * the same scale it keeps the smallest, so a tree that needs no turn gets
 * none.  A turn by pi gives the same box, so the result is in (-pi/2, pi/2].
 * @param {{x: number, y: number}[]} points
 * @param {number} width
 * @param {number} height
 * @returns {number}
 */
function bestTurn(points, width, height) {
  const hull = convexHull(points);
  if (hull.length < 2 || !(width > 0) || !(height > 0)) return 0;
  const scale = (/** @type {number} */ t) => {
    const { w, h } = boxAt(hull, t);
    return Math.min(width / Math.max(w, 1e-12), height / Math.max(h, 1e-12));
  };
  const turns = [0];
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    const phi = Math.atan2(b.y - a.y, b.x - a.x);
    turns.push(-phi, Math.PI / 2 - phi);
  }
  // The difference of the two terms changes sign where they are equal.
  const gap = (/** @type {number} */ t) => {
    const { w, h } = boxAt(hull, t);
    return width * h - height * w;
  };
  let t0 = -Math.PI / 2, g0 = gap(t0);
  for (let i = 1; i <= TURN_SCAN; i++) {
    const t1 = -Math.PI / 2 + (Math.PI * i) / TURN_SCAN, g1 = gap(t1);
    if (g0 === 0) turns.push(t0);
    else if (g0 * g1 < 0) {
      let lo = t0, hi = t1, glo = g0;
      for (let j = 0; j < 50; j++) {
        const mid = (lo + hi) / 2, gm = gap(mid);
        if (glo * gm <= 0) hi = mid;
        else { lo = mid; glo = gm; }
      }
      turns.push((lo + hi) / 2);
    }
    t0 = t1;
    g0 = g1;
  }
  const wrap = (/** @type {number} */ t) => {
    let u = t % Math.PI;
    if (u <= -Math.PI / 2) u += Math.PI;
    if (u > Math.PI / 2) u -= Math.PI;
    return u;
  };
  let best = 0, bestScale = scale(0);
  for (const raw of turns) {
    const t = wrap(raw), k = scale(t);
    if (k > bestScale * (1 + 1e-9) || (k >= bestScale * (1 - 1e-9) && Math.abs(t) < Math.abs(best))) {
      best = t;
      bestScale = Math.max(k, bestScale);
    }
  }
  return best;
}

const SVG = "http://www.w3.org/2000/svg";

/** The tree's line width and label size, in CSS pixels, for every tree. */
const STROKE = 1.25, FONT = 11;
/** The drawing size when the SVG element is not laid out yet. */
const FALLBACK = 400;

/** The separator of the leaf names in a clade key, and the mark that makes a repeated key unique. */
const NAME_SEP = "\u0000", REPEAT = "\u0001";

/**
 * A key for each node of a layout that is the same in every tree on the
 * same leaves.  The tree is rooted at its leaf of least name, the reference
 * leaf.  A leaf's key is its name.  Another node's key is the sorted names
 * of the leaves on its side of the edge toward the reference leaf, so two
 * trees give a node the same key when they have the same split on that
 * edge.  A node of degree 2 has the clade of its one child; of two nodes
 * with one key, the one nearer the reference leaf gets a mark.
 * @param {{name: string}[]} nodes
 * @param {[number, number][]} edges
 * @returns {{keys: string[], up: Int32Array, depth: Int32Array}}
 *   up[i] is the next node toward the reference leaf, or -1 at that leaf.
 */
function cladeKeys(nodes, edges) {
  const n = nodes.length;
  /** @type {number[][]} */
  const adjacent = Array.from({ length: n }, () => []);
  for (const [p, c] of edges) { adjacent[p].push(c); adjacent[c].push(p); }
  const isLeaf = (/** @type {number} */ i) => adjacent[i].length <= 1;
  let ref = 0;
  for (let i = 0; i < n; i++) {
    if (isLeaf(i) && nodes[i].name && (!isLeaf(ref) || !nodes[ref].name || nodes[i].name < nodes[ref].name)) ref = i;
  }
  const up = new Int32Array(n).fill(-1), depth = new Int32Array(n);
  const order = [ref];
  const seen = new Uint8Array(n);
  seen[ref] = 1;
  for (let k = 0; k < order.length; k++) {
    const v = order[k];
    for (const w of adjacent[v]) {
      if (seen[w]) continue;
      seen[w] = 1;
      up[w] = v;
      depth[w] = depth[v] + 1;
      order.push(w);
    }
  }
  /** @type {string[][]} */
  const below = new Array(n);
  const keys = new Array(n);
  const taken = new Set();
  // From the leaves inward, so that a leaf keeps its plain name.
  for (let k = order.length - 1; k >= 0; k--) {
    const v = order[k];
    let key;
    if (v === ref || isLeaf(v)) {
      below[v] = [nodes[v].name || `#${v}`];
      key = below[v][0];
    } else {
      below[v] = adjacent[v].filter((w) => up[w] === v).flatMap((w) => below[w]);
      key = [...below[v]].sort().join(NAME_SEP);
    }
    while (taken.has(key)) key += REPEAT;
    taken.add(key);
    keys[v] = key;
  }
  return { keys, up, depth };
}

/** The leaf names of a clade key. @param {string} key */
const namesOf = (key) => key.replace(/\u0001+$/, "").split(NAME_SEP);

/**
 * @typedef {{x: number, y: number, angle: number, name: string}} Spot
 * @typedef {{spots: Map<string, Spot>, parent: Map<string, string>, depth: Map<string, number>,
 *   leaves: Map<string, string>, labels: boolean, width: number, height: number}} Frame
 *   A tree placed in a width by height box of pixels: each node's spot and
 *   the parent and depth of each key toward the reference leaf, and the key
 *   of each leaf name.
 */

/**
 * The four placements of a drawing that keep its bounding box: as it is,
 * turned by pi, and mirrored left to right or top to bottom, about the
 * center of a width by height box.
 * @type {((s: Spot, w: number, h: number) => Spot)[]}
 */
const SAME_BOX = [
  (s) => s,
  (s, w, h) => ({ ...s, x: w - s.x, y: h - s.y, angle: s.angle + Math.PI }),
  (s, w) => ({ ...s, x: w - s.x, angle: Math.PI - s.angle }),
  (s, w, h) => ({ ...s, y: h - s.y, angle: -s.angle }),
];

/** The room, in CSS pixels, around a line end. */
const LINE_END = 2 * STROKE + 4;
/**
 * The gap between a leaf and its label, and the reach of a label above and
 * below its leaf, in CSS pixels.  The reach is the same both ways, so a
 * drawing mirrored top to bottom (SAME_BOX) still fits.
 */
const LABEL_GAP = 0.3 * FONT, LABEL_REACH = 0.6 * FONT;
/** The average width of a character, as a fraction of the font size, when the text cannot be measured. */
const CHAR_WIDTH = 0.6;
/** The smallest scale of a fit, as a fraction of the scale without labels, when the labels cannot fit. */
const FIT_FLOOR = 0.2;
/** The steps of the bisection that finds the scale of a fit. */
const FIT_STEPS = 50;

/** @param {string} name */
const guessWidth = (name) => name.length * FONT * CHAR_WIDTH;

/**
 * The largest scale k at which points (xs, ys), each with a fixed reach in
 * pixels to the left, right, top and bottom, fit a width by height box, and
 * the offsets that center them.  The extent of the points at scale k,
 * max(k x + right) - min(k x - left), grows with k, so a bisection finds k.
 * When the reach alone does not fit, k is FIT_FLOOR of the scale without
 * reach, so that the tree stays in view and the labels run over the edge.
 * @param {number[]} xs
 * @param {number[]} ys
 * @param {{left: number, right: number, up: number, down: number}[]} reach
 * @param {number} width
 * @param {number} height
 */
function fitWithReach(xs, ys, reach, width, height) {
  const span = (/** @type {number} */ k) => {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    xs.forEach((x, i) => {
      const r = reach[i], y = ys[i];
      x0 = Math.min(x0, k * x - r.left); x1 = Math.max(x1, k * x + r.right);
      y0 = Math.min(y0, k * y - r.up); y1 = Math.max(y1, k * y + r.down);
    });
    return { x0, x1, y0, y1 };
  };
  const fits = (/** @type {number} */ k) => {
    const b = span(k);
    return b.x1 - b.x0 <= width && b.y1 - b.y0 <= height;
  };
  const w = Math.max(maxOf(xs) - minOf(xs), 1e-9), h = Math.max(maxOf(ys) - minOf(ys), 1e-9);
  const most = Math.max(0, Math.min(width / w, height / h));
  let lo = 0, hi = most;
  for (let i = 0; i < FIT_STEPS; i++) {
    const mid = (lo + hi) / 2;
    if (fits(mid)) lo = mid;
    else hi = mid;
  }
  const k = fits(0) ? lo : FIT_FLOOR * most;
  const b = span(k);
  return { k, ox: (width - (b.x1 - b.x0)) / 2 - b.x0, oy: (height - (b.y1 - b.y0)) / 2 - b.y0 };
}

/**
 * A tree placed in a width by height box in CSS pixels, turned to fit at
 * the largest scale (bestTurn).  The fit leaves room for each leaf's label
 * on the side of the leaf away from the tree, as wide as measure gives,
 * and for the line ends.  With a previous frame, the placement of
 * SAME_BOX that puts the shared leaves nearest their places in it, so
 * that a new tree keeps the orientation of the last one.
 * @param {string} newick
 * @param {number} width
 * @param {number} height
 * @param {boolean} labels
 * @param {Frame|null} [previous]
 * @param {(name: string) => number} [measure] the width of a label in CSS pixels
 * @returns {Frame}
 */
function frameOf(newick, width, height, labels, previous = null, measure = guessWidth) {
  const layout = equalAngleLayout(newick);
  const { keys, up, depth } = cladeKeys(layout.nodes, layout.edges);
  const inner = new Set(layout.edges.map(([p]) => p));
  const isLabeled = (/** @type {number} */ i) => labels && Boolean(layout.nodes[i].name) && !inner.has(i);
  const widths = layout.nodes.map((n, i) => (isLabeled(i) ? measure(n.name) : 0));
  // The turn sees the room less a margin for the widest labels at the
  // sides and a line of text at the top and bottom.
  const side = labels ? Math.min(LABEL_GAP + maxOf(widths), width / 4) : LINE_END;
  const turn = bestTurn(layout.nodes, width - 2 * side, height - 2 * (labels ? LABEL_REACH : LINE_END));
  const c = Math.cos(turn), s = Math.sin(turn);
  const xs = layout.nodes.map((n) => c * n.x - s * n.y), ys = layout.nodes.map((n) => s * n.x + c * n.y);
  const reach = layout.nodes.map((n, i) => {
    if (!isLabeled(i)) return { left: LINE_END, right: LINE_END, up: LINE_END, down: LINE_END };
    const out = LABEL_GAP + widths[i];
    const right = Math.cos(n.angle + turn) >= 0;
    return { left: right ? LINE_END : out, right: right ? out : LINE_END,
      up: Math.max(LINE_END, LABEL_REACH), down: Math.max(LINE_END, LABEL_REACH) };
  });
  const { k, ox, oy } = fitWithReach(xs, ys, reach, width, height);
  /** @type {Spot[]} */
  let spots = layout.nodes.map((n, i) => ({ x: ox + k * xs[i], y: oy + k * ys[i], angle: n.angle + turn, name: n.name }));
  if (previous) {
    let best = Infinity, chosen = spots;
    for (const place of SAME_BOX) {
      const placed = spots.map((p) => place(p, width, height));
      let cost = 0;
      placed.forEach((p, i) => {
        const was = p.name ? previous.spots.get(previous.leaves.get(p.name) ?? "") : undefined;
        if (was) cost += (p.x - was.x) ** 2 + (p.y - was.y) ** 2;
      });
      if (cost < best - 1e-9) { best = cost; chosen = placed; }
    }
    spots = chosen;
  }
  /** @type {Frame} */
  const frame = { spots: new Map(), parent: new Map(), depth: new Map(), leaves: new Map(), labels, width, height };
  keys.forEach((key, i) => {
    frame.spots.set(key, spots[i]);
    frame.depth.set(key, depth[i]);
    if (up[i] >= 0) frame.parent.set(key, keys[up[i]]);
    if (layout.nodes[i].name && !inner.has(i)) frame.leaves.set(layout.nodes[i].name, key);
  });
  return frame;
}

/**
 * The spot of the smallest clade of a frame that holds every leaf of a key:
 * the meeting point of their paths toward the reference leaf.  Null when
 * the frame lacks one of the leaves.
 * @param {Frame} frame
 * @param {string} key
 * @returns {Spot|null}
 */
function meetingSpot(frame, key) {
  /** @type {string|undefined} */
  let a;
  for (const name of namesOf(key)) {
    let b = frame.leaves.get(name);
    if (b === undefined) return null;
    if (a === undefined) { a = b; continue; }
    const d = (/** @type {string} */ x) => /** @type {number} */ (frame.depth.get(x));
    const step = (/** @type {string} */ x) => /** @type {string} */ (frame.parent.get(x));
    while (d(a) > d(b)) a = step(a);
    while (d(b) > d(a)) b = step(b);
    while (a !== b) { a = step(a); b = step(b); }
  }
  return a === undefined ? null : /** @type {Spot} */ (frame.spots.get(a));
}

/**
 * @typedef {{from: Spot, to: Spot}} Path
 * @typedef {{parent: Path, child: Path, change: -1|0|1}} SceneEdge
 *   change is 0 for an edge of both trees, -1 for an edge of the first
 *   tree only, and 1 for an edge of the second tree only.
 * @typedef {{name: string, path: Path, change: -1|0|1}} SceneLabel
 * @typedef {{edges: SceneEdge[], labels: SceneLabel[], paths: Map<string, Path>, to: Frame}} Scene
 */

/**
 * The scene of a transition from one frame to another.  A node of both
 * trees moves from its spot in the first to its spot in the second.  A
 * node of the first tree only moves to the smallest clade of the second
 * tree that holds its leaves, and a node of the second tree only comes from
 * the smallest clade of the first that holds its leaves.  An edge is a
 * split, named by the key of its child: an edge of both trees moves with
 * its ends, from its parent in the first tree to its parent in the second,
 * and an edge of one tree fades out or in.
 * @param {Frame} a
 * @param {Frame} b
 * @returns {Scene}
 */
function sceneOf(a, b) {
  /** @type {Map<string, Path>} */
  const paths = new Map();
  const path = (/** @type {string} */ key) => {
    let p = paths.get(key);
    if (!p) {
      const sa = a.spots.get(key), sb = b.spots.get(key);
      const from = sa ?? meetingSpot(a, key) ?? /** @type {Spot} */ (sb);
      const to = sb ?? meetingSpot(b, key) ?? /** @type {Spot} */ (sa);
      p = { from, to };
      paths.set(key, p);
    }
    return p;
  };
  /** @type {SceneEdge[]} */
  const edges = [];
  for (const [child, parent] of a.parent) {
    const then = b.parent.get(child);
    edges.push(then === undefined ? { parent: path(parent), child: path(child), change: -1 }
      : { parent: { from: path(parent).from, to: path(then).to }, child: path(child), change: 0 });
  }
  for (const [child, parent] of b.parent) {
    if (!a.parent.has(child)) edges.push({ parent: path(parent), child: path(child), change: 1 });
  }
  /** @type {SceneLabel[]} */
  const labels = [];
  if (b.labels) {
    for (const [name, key] of b.leaves) {
      const was = a.leaves.get(name);
      labels.push({ name, path: was === undefined || was === key ? path(key) : { from: path(was).from, to: path(key).to },
        change: was === undefined ? 1 : 0 });
    }
    for (const [name, key] of a.leaves) if (!b.leaves.has(name)) labels.push({ name, path: path(key), change: -1 });
  }
  return { edges, labels, paths, to: b };
}

/** The color of the changes in a transition, unless a host sets --tree-change. */
const CHANGE = "#e4572e";
/** The width of the band of color under a changed edge, in CSS pixels. */
const CHANGE_WIDTH = 4.5;

/**
 * Make the SVG elements of a scene in an element of a width by height box,
 * and return a function that draws the scene at a point e of the
 * transition, from 0 to 1.
 * @param {SVGSVGElement} svg
 * @param {Scene} scene
 * @param {number} width
 * @param {number} height
 * @returns {(e: number) => void}
 */
function stage(svg, scene, width, height) {
  const title = svg.querySelector("title");
  svg.replaceChildren(...(title ? [title] : []));
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const line = (/** @type {string} */ cls) => {
    const el = document.createElementNS(SVG, "line");
    el.setAttribute("stroke-linecap", "round");
    el.setAttribute("class", cls);
    return el;
  };
  // The bands of color go under every edge.
  const bands = scene.edges.map((edge) => {
    if (edge.change === 0) return null;
    const band = line("change");
    band.setAttribute("stroke-width", String(CHANGE_WIDTH));
    band.style.stroke = `var(--tree-change, ${CHANGE})`;
    svg.append(band);
    return band;
  });
  const lines = scene.edges.map(() => {
    const edge = line("edge");
    edge.setAttribute("stroke-width", String(STROKE));
    edge.setAttribute("stroke", "currentColor");
    svg.append(edge);
    return edge;
  });
  const texts = scene.labels.map((label) => {
    const text = document.createElementNS(SVG, "text");
    text.setAttribute("font-size", String(FONT));
    text.setAttribute("fill", "currentColor");
    text.setAttribute("font-family", "sans-serif");
    text.textContent = label.name;
    svg.append(text);
    return text;
  });
  const at = (/** @type {Path} */ p, /** @type {number} */ e) =>
    [p.from.x + (p.to.x - p.from.x) * e, p.from.y + (p.to.y - p.from.y) * e];
  const shown = (/** @type {-1|0|1} */ change, /** @type {number} */ e) => (change === 0 ? 1 : change > 0 ? e : 1 - e);
  return (e) => {
    const glow = Math.sin(Math.PI * e);
    scene.edges.forEach((edge, i) => {
      const [x1, y1] = at(edge.parent, e), [x2, y2] = at(edge.child, e);
      for (const el of [lines[i], bands[i]]) {
        if (!el) continue;
        el.setAttribute("x1", String(x1));
        el.setAttribute("y1", String(y1));
        el.setAttribute("x2", String(x2));
        el.setAttribute("y2", String(y2));
      }
      if (edge.change !== 0) lines[i].setAttribute("opacity", String(shown(edge.change, e)));
      bands[i]?.setAttribute("opacity", String(glow));
    });
    scene.labels.forEach((label, i) => {
      const [x, y] = at(label.path, e);
      const angle = e < 0.5 ? label.path.from.angle : label.path.to.angle;
      const right = Math.cos(angle) >= 0;
      texts[i].setAttribute("x", String(x + (right ? 1 : -1) * LABEL_GAP));
      texts[i].setAttribute("y", String(y + FONT * 0.35));
      texts[i].setAttribute("text-anchor", right ? "start" : "end");
      if (label.change !== 0) texts[i].setAttribute("opacity", String(shown(label.change, e)));
    });
  };
}

/** Ease a transition in and out, by a cubic. @param {number} t */
const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);

/**
 * The frame that a scene shows at point e: the second tree's keys, at the
 * spots the scene draws them, so that a new transition can start where an
 * unfinished one is.
 * @param {Scene} scene
 * @param {number} e
 * @returns {Frame}
 */
function frozen(scene, e) {
  const spots = new Map();
  for (const [key, spot] of scene.to.spots) {
    const p = scene.paths.get(key);
    spots.set(key, p ? { ...spot, x: p.from.x + (p.to.x - p.from.x) * e, y: p.from.y + (p.to.y - p.from.y) * e } : spot);
  }
  return { ...scene.to, spots };
}

/** How long the pointer rests on an item before the tree follows it. */
const DWELL_MS = 80;
/** How long the pointer rests on an item before its missing tree is requested. */
const REST_MS = 150;
/** The longest time and the farthest distance, in CSS pixels, between the two taps of a double tap. */
const DOUBLE_TAP_MS = 400, DOUBLE_TAP_PX = 24;
/** The length of a transition between two trees when the model does not set one, and its bounds, in ms. */
const TRANSITION_MS = 600, TRANSITION_MIN_MS = 100, TRANSITION_MAX_MS = 6000;
/** The drag, in CSS pixels, that halves (to the right) or doubles (to the left) the length of a transition. */
const SPEED_DOUBLING_PX = 80;
/** The movement, in CSS pixels, past which a press is a drag and not a tap. */
const DRAG_PX = 4;
/** The most redraws in a row that a check of the element's size can start. */
const MAX_CORRECTIONS = 3;

/** Whether the reader asks for reduced motion. */
const reducedMotion = () => globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true;

/**
 * Save text as a file: a link to a Blob of the text, clicked and let go.
 * @param {string} text
 * @param {string} name
 */
function saveText(text, name) {
  const href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const link = document.createElement("a");
  link.href = href;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 0);
}

/**
 * Fade an element in after its content changes.  Under reduced motion the
 * fade is shorter and starts from part of the opacity; a fade moves nothing.
 * @param {HTMLElement} el
 */
function fadeIn(el) {
  const reduce = reducedMotion();
  el.animate?.([{ opacity: reduce ? 0.4 : 0 }, { opacity: 1 }],
    { duration: reduce ? 120 : 180, easing: "ease-out" });
}

/**
 * A trees entry as a Newick string and a caption.
 * @param {string|{newick: string, caption?: string}|undefined} entry
 */
const asEntry = (entry) => (typeof entry === "string" ? { newick: entry, caption: "" } : entry);

/** @param {{model: any, el: HTMLElement}} args */
function render({ model, el }) {
  const svg = /** @type {SVGSVGElement} */ (/** @type {unknown} */ (document.createElementNS(SVG, "svg")));
  svg.setAttribute("class", "tree");
  // The widget sets its own size and colors, so a host without a style sheet
  // shows it; a host's style sheet can still change them.
  svg.style.width = "100%";
  svg.style.aspectRatio = "1";
  // A double tap saves the tree, so it must not zoom the page, and a
  // sideways drag sets the speed of the transitions, so it must not pan it.
  svg.style.touchAction = "pan-y pinch-zoom";
  const note = document.createElement("p");
  note.className = "note";
  /** The text of the note, which a drag replaces while it goes on. */
  let noteText = "Hover over an item to see its tree; click it to keep it.";
  const say = (/** @type {string} */ text) => { noteText = text; note.textContent = text; };
  note.textContent = noteText;
  el.replaceChildren(note, svg);
  /** The last item hovered; a hover that leaves every item keeps it. @type {string|null} */
  let hovered = null;
  /** The selected item, which the tree follows while it is set. @type {string|null} */
  let selected = null;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let resting;
  /** @type {ReturnType<typeof setTimeout>|undefined} */
  let dwell;
  /** The item whose tree was last drawn, so that a new tree fades in. @type {string|null} */
  let drawnKey = null;
  /** The Newick string last drawn, so that a new tree of the same item moves in. @type {string|null} */
  let drawnNewick = null;
  /** The frame drawn, or the end of the transition that goes on. @type {Frame|null} */
  let current = null;
  /** The last transition, which a drag that sets the speed plays again. @type {{from: Frame, to: Frame}|null} */
  let lastPair = null;
  /** @type {{scene: Scene, e: number, frame: number}|null} */
  let moving = null;
  const drawingSize = () => [svg.clientWidth || FALLBACK, svg.clientHeight || FALLBACK];
  /** A 2D context that measures label widths, or null where there is no canvas. */
  let ruler = /** @type {CanvasRenderingContext2D|null|undefined} */ (undefined);
  /** The width of a label in CSS pixels, in the drawing's font. @param {string} name */
  const measure = (name) => {
    if (ruler === undefined) {
      try { ruler = document.createElement("canvas").getContext("2d"); } catch { ruler = null; }
    }
    if (!ruler || typeof ruler.measureText !== "function") return guessWidth(name);
    ruler.font = `${FONT}px ${getComputedStyle(svg).fontFamily || "sans-serif"}`;
    const width = ruler.measureText(name).width;
    return Number.isFinite(width) && width > 0 ? width : guessWidth(name);
  };
  /** The length of a transition in ms; 0 turns the transitions off. */
  const duration = () => {
    const d = Number(model.get("duration") ?? TRANSITION_MS);
    return Number.isFinite(d) && d >= 0 ? d : TRANSITION_MS;
  };
  const stop = () => {
    if (moving) cancelAnimationFrame(moving.frame);
    moving = null;
  };
  /** @type {number|undefined} */
  let sizeCheck;
  /** The redraws in a row that a size check started. */
  let corrections = 0;
  /**
   * Check the size of the element at the next frame, and draw again if it
   * is not the size of the drawing.  A host can change the element's size
   * after the drawing measured it and before the next layout, in the same
   * task: a ResizeObserver then sees no change, because it compares sizes
   * at layouts only.  At most MAX_CORRECTIONS redraws in a row, so that a
   * size that depends on the drawing cannot start a loop.
   */
  const checkSize = () => {
    cancelAnimationFrame(sizeCheck ?? 0);
    sizeCheck = requestAnimationFrame(() => {
      const drawn = moving?.scene.to ?? current;
      const [w, h] = drawingSize();
      if (!drawn || (drawn.width === w && drawn.height === h)) { corrections = 0; return; }
      if (++corrections > MAX_CORRECTIONS) return;
      show();
    });
  };
  /**
   * Draw a frame at once.  The view box is the box that the frame was placed
   * in, so that a drawing made for another size scales to fit rather than
   * runs over the edge.
   * @param {Frame} frame
   */
  const still = (frame) => {
    stop();
    stage(svg, sceneOf(frame, frame), frame.width, frame.height)(1);
    current = frame;
    checkSize();
  };
  /** Move from one frame to another over the transition's length. @param {Frame} from @param {Frame} to */
  const play = (from, to) => {
    stop();
    const scene = sceneOf(from, to);
    const paint = stage(svg, scene, to.width, to.height);
    paint(0);
    checkSize();
    lastPair = { from, to };
    current = to;
    const length = duration();
    let start = -1;
    const m = { scene, e: 0, frame: 0 };
    /** @param {number} now */
    const tick = (now) => {
      if (moving !== m) return;
      if (start < 0) start = now;
      const t = Math.min(1, (now - start) / length);
      m.e = ease(t);
      paint(m.e);
      if (t < 1) m.frame = requestAnimationFrame(tick);
      else still(to);
    };
    moving = m;
    m.frame = requestAnimationFrame(tick);
  };
  /**
   * The trees that came as tree messages.  A new value of the field trees
   * replaces them.
   * @type {Map<string, string|{newick: string, caption?: string}>}
   */
  let sent = new Map();
  /** The item whose tree is shown: the selected one, else the last hovered. */
  const shownKey = () => selected ?? hovered;
  /** Name the double tap in the drawing's tooltip, unless the download is off. */
  const tip = () => {
    svg.querySelector("title")?.remove();
    if (model.get("download") === false) return;
    const title = document.createElementNS(SVG, "title");
    title.textContent = "Double-click or double-tap to save this tree as a Newick file.";
    svg.prepend(title);
  };

  /**
   * Draw the tree of the shown item.  A tree that the model does not hold is
   * requested at once, or, for a hover, once the pointer has rested on the
   * item for REST_MS, so that a pointer moving across the chart does not ask
   * for every tree on its way.
   * @param {boolean} [wait]
   */
  const show = (wait = false) => {
    clearTimeout(resting);
    const shown = shownKey();
    if (shown === null) return;
    const entry = asEntry(sent.get(shown) ?? model.get("trees")?.[shown]);
    if (!entry) {
      // The last tree stays until the new one comes, so that the new one
      // can move in from it.
      say("Reading the tree...");
      const ask = () => {
        if (shownKey() !== shown || model.get("requested") === shown) return;
        model.set("requested", shown);
        model.save_changes();
      };
      // The rest began DWELL_MS before a hover took effect.
      if (wait) resting = setTimeout(ask, REST_MS - DWELL_MS);
      else ask();
      return;
    }
    try {
      if (!entry.newick) throw new Error("the entry has no Newick string");
      // The caption first: its lines change the room that the drawing gets.
      say(entry.caption ?? "");
      tip();
      const [w, h] = drawingSize();
      const labels = model.get("labels") !== false;
      const fresh = shown !== drawnKey || entry.newick !== drawnNewick;
      const target = moving?.scene.to;
      // The same tree again, at the size and with the labels of the
      // transition that goes on, for example after a click selects the item
      // whose tree is moving in: the transition goes on.
      if (!fresh && target && target.width === w && target.height === h && target.labels === labels) return;
      const from = moving ? frozen(moving.scene, moving.e) : current;
      const next = frameOf(entry.newick, w, h, labels, from, measure);
      // A new tree moves in from the last one, and so does the same tree
      // when a new size or a change of the labels comes during a transition.
      // Otherwise a new size or a change of the labels draws the tree again
      // at once.
      if (from && (fresh || moving) && duration() > 0 && !reducedMotion()) play(from, next);
      else {
        still(next);
        if (shown !== drawnKey) fadeIn(el);
      }
      drawnKey = shown;
      drawnNewick = entry.newick;
    } catch (error) {
      stop();
      current = null;
      drawnKey = drawnNewick = null;
      svg.replaceChildren();
      say(entry.caption ||
        `The tree could not be read: ${error instanceof Error ? error.message : String(error)}`);
    }
  };
  const onTrees = () => {
    sent = new Map();
    show();
  };
  const onLabels = () => show();
  /** The time and place of the last tap, while it can begin a double tap. @type {{t: number, x: number, y: number}|null} */
  let lastTap = null;
  /**
   * A second tap soon after a first, and near it, saves the tree shown as a
   * Newick file.  Pointer events serve the mouse, the pen and touch alike.
   * @param {PointerEvent} event
   */
  const onTap = (event) => {
    const now = Date.now();
    const first = lastTap;
    lastTap = { t: now, x: event.clientX, y: event.clientY };
    if (!first || now - first.t > DOUBLE_TAP_MS
      || Math.hypot(event.clientX - first.x, event.clientY - first.y) > DOUBLE_TAP_PX) return;
    lastTap = null;
    const stem = model.get("download");
    const shown = shownKey();
    if (stem === false || shown === null) return;
    const entry = asEntry(sent.get(shown) ?? model.get("trees")?.[shown]);
    if (!entry?.newick) return;
    const name = `${typeof stem === "string" && stem ? stem : "tree"}-${shown.replace(/[^\w.-]+/g, "_")}.nwk`;
    saveText(`${entry.newick.trim()}\n`, name);
  };
  /** A press on the drawing, while it lasts. @type {{x: number, from: number, dragging: boolean}|null} */
  let press = null;
  /** @param {PointerEvent} event */
  const onDown = (event) => {
    if (event.button > 0) return;
    press = { x: event.clientX, from: Math.max(duration(), TRANSITION_MIN_MS), dragging: false };
  };
  /**
   * A sideways drag sets the length of the transitions: each
   * SPEED_DOUBLING_PX to the right halves it, and to the left doubles it.
   * The note shows the length while the drag goes on.
   * @param {PointerEvent} event
   */
  const onMove = (event) => {
    if (!press) return;
    const dx = event.clientX - press.x;
    if (!press.dragging && Math.abs(dx) <= DRAG_PX) return;
    if (!press.dragging) {
      press.dragging = true;
      try { svg.setPointerCapture(event.pointerId); } catch { /* a pointer that is not active */ }
    }
    const length = Math.round(Math.min(TRANSITION_MAX_MS, Math.max(TRANSITION_MIN_MS,
      press.from * 2 ** (-dx / SPEED_DOUBLING_PX))));
    model.set("duration", length);
    note.textContent = `Transition ${(length / 1000).toFixed(2)} s: drag left for slower, right for faster.`;
  };
  /**
   * The end of a press: a tap, or the end of a drag, which saves the new
   * length and plays the last transition again at it.
   * @param {PointerEvent} event
   */
  const onUp = (event) => {
    const was = press;
    press = null;
    if (!was?.dragging) { onTap(event); return; }
    lastTap = null;
    model.save_changes();
    note.textContent = noteText;
    if (lastPair && !reducedMotion()) play(lastPair.from, lastPair.to);
  };
  const onCancel = () => {
    if (press?.dragging) note.textContent = noteText;
    press = null;
  };
  svg.addEventListener("pointerdown", onDown);
  svg.addEventListener("pointermove", onMove);
  svg.addEventListener("pointerup", onUp);
  svg.addEventListener("pointercancel", onCancel);
  /** @param {any} msg */
  const onMessage = (msg) => {
    if (msg?.kind !== "tree") return;
    sent.set(msg.key, msg.entry);
    if (msg.key === shownKey()) show();
  };
  model.on("change:trees", onTrees);
  model.on("change:labels", onLabels);
  model.on("change:download", tip);
  model.on("msg:custom", onMessage);
  // The drawing is in pixels, so it is drawn again when the element's size
  // is not the size it was drawn for.  The comparison is with the drawing,
  // not with the size last observed: the element can change size and change
  // back to that size between two observations, after the drawing took the
  // size between.
  const resize = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => {
    const drawn = moving?.scene.to ?? current;
    const [w, h] = drawingSize();
    if (drawn && (drawn.width !== w || drawn.height !== h)) show();
  });
  resize?.observe(svg);
  const off = channel(model.get("group")).subscribe((event) => {
    // A hover takes effect once the pointer has rested for DWELL_MS; a
    // selection at once.
    if (event.kind === "hover") {
      clearTimeout(dwell);
      clearTimeout(resting);
      const key = event.key;
      if (key === null) return;
      dwell = setTimeout(() => {
        if (key === hovered) return;
        hovered = key;
        if (selected === null) show(true);
      }, DWELL_MS);
    } else if (event.key !== selected) {
      selected = event.key;
      show();
    }
  });
  return () => {
    off();
    clearTimeout(resting);
    clearTimeout(dwell);
    resize?.disconnect();
    cancelAnimationFrame(sizeCheck ?? 0);
    model.off("change:trees", onTrees);
    model.off("change:labels", onLabels);
    model.off("change:download", tip);
    model.off("msg:custom", onMessage);
    stop();
    svg.removeEventListener("pointerdown", onDown);
    svg.removeEventListener("pointermove", onMove);
    svg.removeEventListener("pointerup", onUp);
    svg.removeEventListener("pointercancel", onCancel);
  };
}

export default { render };
export { parseNewick, equalAngleLayout, bestTurn, cladeKeys, fitWithReach, frameOf, sceneOf };
