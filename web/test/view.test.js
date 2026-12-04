import { expect, test } from "vitest";
import { equalAngleLayout, parseNewick } from "../../docs/app/view/tree.js";
import { chartGeometry } from "../../docs/app/view/chart.js";

test("the equal-angle layout places every leaf, and an edge's length is its branch length", () => {
  const { nodes, edges } = equalAngleLayout("((a:1,b:2):0.5,(c:1,d:1):0.5,e:3);");
  const leaves = nodes.filter((n) => n.name);
  expect(leaves.map((n) => n.name).sort()).toEqual(["a", "b", "c", "d", "e"]);
  const e = /** @type {{x: number, y: number}} */ (nodes.find((n) => n.name === "e"));
  const root = nodes[0];
  expect(Math.hypot(e.x - root.x, e.y - root.y)).toBeCloseTo(3, 10);
  expect(edges.length).toBe(nodes.length - 1);
  for (const [p, c] of edges) {
    const length = Math.hypot(nodes[c].x - nodes[p].x, nodes[c].y - nodes[p].y);
    expect(length).toBeCloseTo(nodes[c].length, 10);
  }
});

test("a quoted label with a quote reads back as written", () => {
  const tree = parseNewick("('it''s here':1,b:2,c:3);");
  expect(tree.children.map((c) => c.name)).toEqual(["it's here", "b", "c"]);
});

test("a niche maps to the plane and back", () => {
  const g = chartGeometry([[0, 0], [1, 0], [0.5, 0.8]], 0.0, 0.1);
  for (const [i, j] of [[0, 0], [3, 2], [-1, 4], [5, -2]]) {
    const [cx, cy] = g.center(i, j);
    expect(g.nicheOfPoint(cx, cy)).toEqual([i, j]);
  }
});
