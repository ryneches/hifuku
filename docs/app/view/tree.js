// An unrooted tree, drawn by the equal-angle algorithm.
// Felsenstein (2004), Inferring Phylogenies, chapter 34: each subtree gets an
// arc of the circle in proportion to its leaf count, and each edge points at
// the middle of its subtree's arc, drawn at its branch length.

/** @typedef {{name: string, length: number, children: TreeNode[]}} TreeNode */

/**
 * Read a Newick string as Hifuku writes it: labels plain or single-quoted
 * (a quote doubled inside), and each length after a colon.
 * @param {string} text
 * @returns {TreeNode}
 */
export function parseNewick(text) {
  let at = 0;
  const peek = () => text[at];
  const label = () => {
    if (peek() === "'") {
      let out = "";
      at++;
      for (;;) {
        if (text[at] === "'" && text[at + 1] === "'") { out += "'"; at += 2; }
        else if (text[at] === "'") { at++; return out; }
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
    return Number(text.slice(start, at));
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
  return node();
}

/**
 * The equal-angle layout.  nodes[0] is the root, at the origin; each edge is
 * [parent index, child index], and a child's length is its branch length.
 * @param {string} newick
 * @returns {{nodes: {x: number, y: number, name: string, length: number, angle: number}[], edges: [number, number][]}}
 */
export function equalAngleLayout(newick) {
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
 * Draw a tree into an SVG element, scaled to its width and height.
 * @param {SVGSVGElement} svg
 * @param {string} newick
 */
export function drawTree(svg, newick) {
  const { nodes, edges } = equalAngleLayout(newick);
  const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
  const pad = 0.18 * Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1e-9);
  const x0 = Math.min(...xs) - pad, y0 = Math.min(...ys) - pad;
  const w = Math.max(...xs) - x0 + pad, h = Math.max(...ys) - y0 + pad;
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
    line.setAttribute("class", "edge");
    svg.append(line);
  }
  const size = Math.max(w, h) / 45;
  for (const n of nodes) {
    if (!n.name) continue;
    const text = document.createElementNS(SVG, "text");
    const right = Math.cos(n.angle) >= 0;
    text.setAttribute("x", String(n.x + (right ? 1 : -1) * size * 0.3));
    text.setAttribute("y", String(n.y + size * 0.35));
    text.setAttribute("font-size", String(size));
    text.setAttribute("text-anchor", right ? "start" : "end");
    text.textContent = n.name;
    svg.append(text);
  }
}
