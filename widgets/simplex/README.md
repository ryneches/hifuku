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
| `places` | read | the place `(l1, l2)` of each cell's elite in the cell, as float32 pairs in the order of `cells`; NaN, or a missing field, for the cell's center |
| `scale` | read | the label of the color scale; `"value"` when the field is missing; false hides the scale |
| `mark` | read | `{ key, value }`: while the scale marks the cell of `key`, it marks `value` in place of the cell's own value, for example the cell's value at an earlier time; null or missing for the cell's own value |
| `support` | read | the support of the contour view's smoothed surface, as a multiple of Shepard's density radius; 1 when the field is missing |
| `mode` | read | `"cells"` to fill each cell with its value, or `"contour"` for a contour map of the values; cells when the field is missing |
| `selected` | write | the key of the cell last clicked, or null |
| `gap` | read | the gap between cells in CSS pixels, or `"auto"` (also when missing): no gap for cells under 12 pixels across, else 5% of a cell, between 1 and 2 pixels. Each side of a cell moves half the gap inward, at right angles to it, so a gap is centered on its grid line |
| `group` | read | the name of the linked-selection group |
| `elites` | read, write | false hides the cells or the contour map, layer 0, and the pointer then finds no cell; true or missing shows them. The elites' button in the layers' pill writes it |
| `layers` | read, write | the layers of trees over the elites, in drawing order: each `{ id, label, color, points, mode }`, with `points` the place `(l1, l2)` of each tree in file order as pairs, NaN for a tree with no place, and `mode` one of `"hidden"`, `"visible"`, `"labeled"`, `"trajectory"`, `"labeled-trajectory"`. A layer's button writes its next mode |
| `pin` | read, write | `{ layer, index }`: the selected pin, by its layer's `id` and its index in the layer; null for none |
| `links` | read | links between elites, as int32 cell keys `i0, j0, i1, j1` for each link, for example the edges of a minimum spanning tree; empty or missing for none |
| `links_label` | read | the name of the links, for their button; `"Links"` when the field is missing |
| `links_shown` | read, write | true draws the links; false or missing hides them. The links' button in the layers' pill writes it |
| `frame` | read, write | the display mode of the anchor frame: `"hidden"`, `"points"`, `"labeled"` or `"full"`; `"full"` when missing or unknown. The anchors' button in the layers' pill writes it |

`cells` and `values` can be an `Int32Array` and a `Float32Array`, an
`ArrayBuffer`, or a `DataView`, which is what an anywidget host gives for
binary data. The byte order is little-endian.

A `geometry` with a `cell` of null draws the triangle and its labels with
no grid, for example before the grid of a survey is known. A `geometry`
without three vertices draws nothing.

The canvas fits the width of its host, up to 720 pixels, with the shape
720 by 620. A host's style sheet can change this: a host that sets the
canvas's height gets a drawing of that shape, between a quarter of its
width and four times its width.

| Event | Direction | When |
|---|---|---|
| `hover` | publish | the pointer moves into a cell that has a value (its key), or out of one (null) |
| `select` | publish | a click on a cell that has a value selects it (its key); a click on the selected cell, a click where there is no cell, or Escape while the chart has focus clears the selection (null) |
| `hover` | read | outline the cell of the event's key, thin |
| `select` | read | outline the cell of the event's key, thick, with a white line inside; null removes the outline |

The canvas draws in the CSS pixels of the canvas as shown, on a buffer of
`devicePixelRatio` device pixels for each, so the chart is sharp on a
screen of high density, and its lines, labels and margin have the same size
on a phone as on a desktop.

The contour view takes the elites as a cloud of points, each at its place
(`places`), or at its cell's center when its place is not known. It smooths
their values onto a grid of 200 by 200 points by Shepard's normalized
average with Wendland's C2 weight, as `hifuku.utils.wendland_grid` and
`Archive.surface(method="wendland")` do (`wendlandGrid`), with a support of
`support` times Shepard's density radius of the area the cells span. The
map covers the points within the support of an elite, so it bridges empty
cells inside the cloud and ends in arcs at its edge. It draws twelve bands
of the color scale between the lowest and the highest value, with a darker
line between bands, and a dot at each elite. The smoothed field is computed
again only when the values or the geometry change, and the map only when
they, the size of the canvas, or the pan and zoom change, so a hover does
not recompute it.

The triangle is drawn with its longest side as a horizontal base and the
third vertex above it, whatever the orientation of the vertices given. The
drawing turns the plane about the triangle's centroid, so each cell keeps
its place in the triangle (`onLongestSide`).

The vertex labels are outside the triangle. When the triangle has a
horizontal base, the labels of its two ends are centered below them and the
apex label is above it; otherwise each label is out from the triangle's
center along the line through its vertex.

The home view holds the triangle grown outward by 3 cells on each side
(each barycentric coordinate down to -3 cells), or by 2 cells on a drawing
narrower than 480 CSS pixels, such as a phone held upright, so that the
chart is larger there; a width across 480 pixels sets the region again.
It has a margin of 12 CSS
pixels at the sides and 28 at the top and the bottom. At the bottom, while
the color scale is on, it keeps out of the scale's row: 28 pixels, the
scale's distance from the edge, and 2 to spare. The row is kept from before
the first values come, so that the chart does not move then. The anchor
labels are inside the home view, and a host's overlays at the top corners,
such as a name or a switch, fall beside the triangle's apex, where there
are no cells. The home view grows to hold cells outside that region, and
does not shrink, so the chart does not move as cells arrive. A new
`geometry` starts the view again.

## Color scale

The color scale, in the chart's bottom left corner, is one row, 28 pixels
tall, so that it fits the home view's bottom margin: the `scale` label at
the left, then a bar of 150 pixels of the colors from the lowest value to
the highest, continuous for the cells and the twelve bands of the contour
view, with its ticks under it. Its ticks are at round values (`niceTicks`):
multiples of a step of 1, 2 or 5 times a power of ten, the smallest step at
which two labels on the bar are at least the widest label plus 6 pixels
apart. Each label has the decimals of
the step and a true minus sign, so a range of -1571.3 to -1561.2 has ticks
at −1570 and −1565. A mark on the bar shows the value of the selected
cell, or else the hovered one, or the `mark` field's value for that cell,
held to the bar's range. The scale is an SVG element of class
`simplex-scale`, and it is hidden while there are no values.

## Layers

The elites are layer 0. Each entry of `layers` is a further layer of trees,
drawn over the elites in order, each tree as a dot of radius 3.5 CSS pixels
in the layer's color with an edge of the halo color. A layer in a trajectory
mode also has a line through its trees in file order; the line breaks at a
tree with no place. A layer in a labeled mode shows each tree's rank in its
file, from 1, beside its dot. The selected pin has a ring of the outline
color.

The layers' pill, of class `simplex-layers`, is in the upper right corner
and is hidden while there is no chart. It has a button for the elites, one
for the anchor frame, one for the links while there are links, and one for
each layer, whose icon shows the layer's mode. A click on a layer's
button gives the layer its next mode, in the order hidden, visible, labeled,
trajectory, labeled trajectory, and then hidden again.

A click within 8 CSS pixels of a pin of a visible layer selects the nearest
such pin, of the last layer drawn first, before any cell under it, and
clears the cell selection. A click on the selected pin clears it. A click
that selects a cell clears the selected pin.

## The anchor frame

The three anchor trees fix the chart. Each anchor sits at a vertex of the
triangle, as its barycentric coordinates are those of the vertex. The
anchor frame is the anchors' points, their names (the `labels` of
`geometry`) and the triangle. It marks the chart's reference, not data, as
the axes of a plot do, so it is drawn quietly, in the text color at a lower
opacity. Each anchor is a ring of radius 4 CSS pixels at 75% opacity, with a
halo. Its name is outside the triangle, at 11 pixels and the same opacity,
with a halo. The triangle is dashed, at 40% opacity and 1 pixel, under the
links and the layers. Each side stops 6 pixels short of the ring at each
end. The rings and the names are drawn over the layers.

A click on the anchors' button gives the frame its next mode, in the order
hidden, points, labeled (the points and the names), full (the points, the
names and the triangle), and then hidden again. The frame starts full.

While the points show, a click within 8 CSS pixels of one selects it as a
pin, before any pin of a layer or any cell: `pin` is
`{ layer: "#anchors", index: k }` for anchor `k`, in the order of the
vertices. The module exports the id as `FRAME_PIN`. A host shows the
anchor's tree for it. Hiding the frame clears the selected anchor.

## Links

`links` joins pairs of elites with lines. Each line goes from one elite's
place to the other's, or to a cell's center where the place is not known,
in the text color with a halo, over the elites and under the layers of
trees. A link with an end in a cell that has no value is not drawn, so
links made from an earlier set of cells stay correct as cells arrive. The
links are drawn only while `links_shown` is true and the elites are shown.

While `links` holds a link, the layers' pill shows, after the elites'
button, a button named by `links_label` that shows or hides them.

A host draws the minimum spanning tree of the elites' exact tree
distances with it. Where the chart keeps those distances, the tree's
edges are short and join neighbors on the chart. Where the chart
distorts them, long edges cross the chart (Smith 2022).

## Pan and zoom

| Input | Effect |
|---|---|
| wheel, or a two-finger pinch on a trackpad | zoom about the pointer |
| drag of more than 4 pixels | pan; the release is not a click |
| one finger | pan |
| two fingers | pinch to zoom about their midpoint, and pan with it |
| `+` or `=`, `-` or `_` | zoom in or out by 1.5 about the center, while the chart has focus |
| `0` | return to the home view |
| arrow keys | pan by 48 pixels |
| buttons in the corner | zoom in, zoom out, and fit (return to the home view; off at the home view) |

The zoom is between 0.5 and 64 times the home view. The canvas has
`touch-action: none`, so a finger on the chart pans it and does not scroll
the page. On a coarse pointer (a touch screen) the buttons are larger and
only the fit button shows, and only away from the home view, so that at
the home view nothing covers the chart's bottom right corner.

While a pan or a zoom goes on, the contour view moves and scales the map
last drawn, and draws it again sharp 150 ms after the last change. The map
reaches half the canvas's width and height past each edge, so a pan of up
to half the view, or a zoom out by up to 2, shows the map and not empty
space before it is drawn again.

The frame around the canvas has the class `simplex-frame`, and the buttons
are in `.simplex-zoom`, as `button[data-zoom="in"]`, `"out"` and `"fit"`.
Their default styles have no specificity (`:where()`), so any rule of a
host's style sheet overrides them.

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
