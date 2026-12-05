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

const SVG = "http://www.w3.org/2000/svg";

/**
 * Draw a tree into an SVG element, scaled to its width and height, with the
 * leaf labels when labels is true.
 * @param {SVGSVGElement} svg
 * @param {string} newick
 * @param {boolean} labels
 */
function draw(svg, newick, labels) {
  const { nodes, edges } = equalAngleLayout(newick);
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const pad = 0.18 * Math.max(maxOf(xs) - minOf(xs), maxOf(ys) - minOf(ys), 1e-9);
  const x0 = minOf(xs) - pad, y0 = minOf(ys) - pad;
  const w = maxOf(xs) - x0 + pad, h = maxOf(ys) - y0 + pad;
  svg.replaceChildren();
  svg.setAttribute("viewBox", `${x0} ${y0} ${w} ${h}`);
  const stroke = Math.max(w, h) / 400;
  for (const [p, c] of edges) {
    const line = document.createElementNS(SVG, "line");
    line.setAttribute("x1", String(nodes[p].x));
    line.setAttribute("y1", String(nodes[p].y));
    line.setAttribute("x2", String(nodes[c].x));
    line.setAttribute("y2", String(nodes[c].y));
    line.setAttribute("stroke-width", String(stroke));
    line.setAttribute("stroke", "currentColor");
    line.setAttribute("class", "edge");
    svg.append(line);
  }
  const size = Math.max(w, h) / 45;
  for (const n of nodes) {
    if (!labels || !n.name) continue;
    const text = document.createElementNS(SVG, "text");
    const right = Math.cos(n.angle) >= 0;
    text.setAttribute("x", String(n.x + (right ? 1 : -1) * size * 0.3));
    text.setAttribute("y", String(n.y + size * 0.35));
    text.setAttribute("font-size", String(size));
    text.setAttribute("text-anchor", right ? "start" : "end");
    text.setAttribute("fill", "currentColor");
    text.setAttribute("font-family", "sans-serif");
    text.textContent = n.name;
    svg.append(text);
  }
}

/** How long the pointer rests on an item before its missing tree is requested. */
const REST_MS = 150;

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
  /**
   * The trees that came as tree messages.  A new value of the field trees
   * replaces them.
   * @type {Map<string, string|{newick: string, caption?: string}>}
   */
  let sent = new Map();
  /** The item whose tree is shown: the selected one, else the last hovered. */
  const shownKey = () => selected ?? hovered;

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
      if (wait) resting = setTimeout(ask, REST_MS);
      else ask();
      return;
    }
    try {
      if (!entry.newick) throw new Error("the entry has no Newick string");
      draw(svg, entry.newick, model.get("labels") !== false);
      note.textContent = entry.caption ?? "";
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
  /** @param {any} msg */
  const onMessage = (msg) => {
    if (msg?.kind !== "tree") return;
    sent.set(msg.key, msg.entry);
    if (msg.key === shownKey()) show();
  };
  model.on("change:trees", onTrees);
  model.on("change:labels", onLabels);
  model.on("msg:custom", onMessage);
  const off = channel(model.get("group")).subscribe((event) => {
    if (event.kind === "hover") {
      if (event.key === null || event.key === hovered) return;
      hovered = event.key;
      if (selected === null) show(true);
    } else if (event.key !== selected) {
      selected = event.key;
      show();
    }
  });
  return () => {
    off();
    clearTimeout(resting);
    model.off("change:trees", onTrees);
    model.off("change:labels", onLabels);
    model.off("msg:custom", onMessage);
  };
}

export default { render };
export { parseNewick, equalAngleLayout };
