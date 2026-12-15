# simplex

Values on a triangular grid in barycentric coordinates: a ternary heat
map. A point of the plane is

    X = P3 + l1 (P1 - P3) + l2 (P2 - P3)

with barycentric coordinates `(l1, l2)`. Cell `(i, j)` covers `l1` in
`[origin + i cell, origin + (i + 1) cell)`, and `l2` in the same way. The
grid has no edge, so a cell can be outside the triangle. A sequential
color scale (viridis) maps each value to a color between the lowest and
the highest value shown.

The key of cell `(i, j)` is the string `"i,j"`. Other widgets in the group
use this key to find their data for the cell.

## Model contract

| Field | Direction | Content |
|---|---|---|
| `geometry` | read | `{ vertices, origin, cell, labels }`: the vertices P1, P2 and P3 as `[x, y]`, the grid, and a label for each vertex |
| `cells` | read | the cells that have a value, as int32 pairs `i0, j0, i1, j1, ...` |
| `values` | read | the value of each cell, as float32, in the order of `cells`; a NaN value is not drawn |
| `mode` | read | `"cells"` to fill each cell with its value, or `"contour"` for a contour map of the values; cells when the field is missing |
| `selected` | write | the key of the cell last clicked, or null |
| `gap` | read | the gap between cells in CSS pixels, or `"auto"` (also when missing): no gap for cells under 12 pixels across, else 5% of a cell, between 1 and 2 pixels. Each side of a cell moves half the gap inward, at right angles to it, so a gap is centered on its grid line |
| `group` | read | the name of the linked-selection group |

`cells` and `values` can be an `Int32Array` and a `Float32Array`, an
`ArrayBuffer`, or a `DataView`, which is what an anywidget host gives for
binary data. The byte order is little-endian.

A `geometry` with a `cell` of null draws the triangle and its labels with
no grid, for example before the grid of a survey is known. A `geometry`
without three vertices draws nothing.

The canvas fits the width of its host, up to its drawing size of 720 by
620 pixels, and keeps its shape. A host's style sheet can change this.

| Event | Direction | When |
|---|---|---|
| `hover` | publish | the pointer moves into a cell that has a value (its key), or out of one (null) |
| `select` | publish | a click on a cell that has a value selects it (its key); a click on the selected cell, a click where there is no cell, or Escape while the chart has focus clears the selection (null) |
| `hover` | read | outline the cell of the event's key, thin |
| `select` | read | outline the cell of the event's key, thick, with a white line inside; null removes the outline |

The canvas draws in CSS pixels on a buffer of `devicePixelRatio` device
pixels for each, so the chart is sharp on a screen of high density. When a
host shows the canvas wider than its drawing size, the buffer grows with it,
so the chart is sharp at any size.

The contour view takes the filled cells as a cloud of points. It
interpolates their values, at the cell centers, onto a grid of 200 by 200
points by Shepard's method, as `hifuku.utils.shepard_grid` and
`Archive.surface` do (`shepardGrid`), with Shepard's density radius of the
area the cells span. The map covers the points within that radius of a
cell, so it bridges empty cells inside the cloud and ends in arcs a radius
from its edge. It draws twelve bands of the color scale between the lowest
and the highest value, with a darker line between bands, and a dot at each
cell's center. The map is drawn again only when the values, the geometry or
the size of the canvas change, so a hover does not recompute it.

The triangle is drawn with its longest side as a horizontal base and the
third vertex above it, whatever the orientation of the vertices given. The
drawing turns the plane about the triangle's centroid, so each cell keeps
its place in the triangle (`onLongestSide`).

The vertex labels are outside the triangle. When the triangle has a
horizontal base, the labels of its two ends are centered below them and the
apex label is above it; otherwise each label is out from the triangle's
center along the line through its vertex.

The view shows the triangle with a margin of a quarter of its size on each
side. It grows to hold cells outside that region, and does not shrink, so
the chart does not move as cells arrive. A new `geometry` starts the view
again.

## On a static page

```js
import { createModel, mount } from "../host.js";
import simplex from "./simplex.js";

const model = createModel({
  geometry: { vertices: [[0, 0], [1, 0], [0.5, 0.87]], origin: 0, cell: 0.1, labels: ["A", "B", "C"] },
  cells: Int32Array.from([1, 2, 3, 3]), values: Float32Array.from([0.4, 0.9]),
  selected: null, group: "main",
});
await mount(simplex, document.getElementById("chart"), model);
```

The module also exports `simplexGeometry(vertices, origin, cell)`,
`onLongestSide(vertices)`, and
`viewOf(canvas)`, which gives the drawing state of a canvas that the
module rendered: its geometry, its values by key, and its mapping from
pixels to cells (`cellAt`, `toCss`).
