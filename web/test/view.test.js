import { expect, test } from "vitest";
import { chartGeometry } from "../../docs/app/view/chart.js";

test("a niche maps to the plane and back", () => {
  const g = chartGeometry([[0, 0], [1, 0], [0.5, 0.8]], 0.0, 0.1);
  for (const [i, j] of [[0, 0], [3, 2], [-1, 4], [5, -2]]) {
    const [cx, cy] = g.center(i, j);
    expect(g.nicheOfPoint(cx, cy)).toEqual([i, j]);
  }
});
