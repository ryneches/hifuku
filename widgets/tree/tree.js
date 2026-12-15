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

/**
 * Draw a tree into an SVG element, fitted to the element's size in CSS
 * pixels, with the leaf labels when labels is true.  The drawing is in
 * pixels, not scaled to fit, so every tree has the same line width and
 * label size.
 * @param {SVGSVGElement} svg
 * @param {string} newick
 * @param {boolean} labels
 */
function draw(svg, newick, labels) {
  const layout = equalAngleLayout(newick);
  const edges = layout.edges;
  const cw = svg.clientWidth || FALLBACK, ch = svg.clientHeight || FALLBACK;
  // Room at the sides for the labels, or for the line ends without them.
  const pad = labels ? 5 * FONT : 2 * STROKE + 4;
  // Turn the tree to fill the room at the largest scale.
  const turn = bestTurn(layout.nodes, cw - 2 * pad, ch - 2 * pad);
  const c = Math.cos(turn), s = Math.sin(turn);
  const nodes = layout.nodes.map((n) => ({ ...n, x: c * n.x - s * n.y, y: s * n.x + c * n.y, angle: n.angle + turn }));
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const w = Math.max(maxOf(xs) - minOf(xs), 1e-9), h = Math.max(maxOf(ys) - minOf(ys), 1e-9);
  const k = Math.max(0, Math.min((cw - 2 * pad) / w, (ch - 2 * pad) / h));
  const ox = (cw - k * w) / 2 - k * minOf(xs), oy = (ch - k * h) / 2 - k * minOf(ys);
  const px = (/** @type {number} */ x) => String(ox + k * x);
  const py = (/** @type {number} */ y) => String(oy + k * y);
  svg.replaceChildren();
  svg.setAttribute("viewBox", `0 0 ${cw} ${ch}`);
  for (const [p, c] of edges) {
    const line = document.createElementNS(SVG, "line");
    line.setAttribute("x1", px(nodes[p].x));
    line.setAttribute("y1", py(nodes[p].y));
    line.setAttribute("x2", px(nodes[c].x));
    line.setAttribute("y2", py(nodes[c].y));
    line.setAttribute("stroke-width", String(STROKE));
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("stroke-linecap", "round");
    line.setAttribute("class", "edge");
    svg.append(line);
  }
  const size = FONT;
  for (const n of nodes) {
    if (!labels || !n.name) continue;
    const text = document.createElementNS(SVG, "text");
    const right = Math.cos(n.angle) >= 0;
    text.setAttribute("x", String(ox + k * n.x + (right ? 1 : -1) * size * 0.3));
    text.setAttribute("y", String(oy + k * n.y + size * 0.35));
    text.setAttribute("font-size", String(size));
    text.setAttribute("text-anchor", right ? "start" : "end");
    text.setAttribute("fill", "currentColor");
    text.setAttribute("font-family", "sans-serif");
    text.textContent = n.name;
    svg.append(text);
  }
}

/** How long the pointer rests on an item before the tree follows it. */
const DWELL_MS = 80;
/** How long the pointer rests on an item before its missing tree is requested. */
const REST_MS = 150;
/** The longest time and the farthest distance, in CSS pixels, between the two taps of a double tap. */
const DOUBLE_TAP_MS = 400, DOUBLE_TAP_PX = 24;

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
  const reduce = globalThis.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true;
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
  // A double tap saves the tree, so it must not zoom the page.
  svg.style.touchAction = "manipulation";
  const note = document.createElement("p");
  note.className = "note";
  note.textContent = "Hover over an item to see its tree; click it to keep it.";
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
      note.textContent = "Reading the tree...";
      svg.replaceChildren();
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
      draw(svg, entry.newick, model.get("labels") !== false);
      tip();
      note.textContent = entry.caption ?? "";
      if (shown !== drawnKey) {
        drawnKey = shown;
        fadeIn(el);
      }
    } catch (error) {
      svg.replaceChildren();
      note.textContent = entry.caption ||
        `The tree could not be read: ${error instanceof Error ? error.message : String(error)}`;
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
  svg.addEventListener("pointerup", onTap);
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
  // changes.
  let size = [svg.clientWidth, svg.clientHeight].join("x");
  const resize = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => {
    const now = [svg.clientWidth, svg.clientHeight].join("x");
    if (now === size) return;
    size = now;
    show();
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
    model.off("change:trees", onTrees);
    model.off("change:labels", onLabels);
    model.off("change:download", tip);
    model.off("msg:custom", onMessage);
    svg.removeEventListener("pointerup", onTap);
  };
}

export default { render };
export { parseNewick, equalAngleLayout, bestTurn };
