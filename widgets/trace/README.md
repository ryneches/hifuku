# trace

A line plot of one row at a time, drawn with uPlot. The widget shows the
row of the selected key of its group, or, with no selection, the row of
the last key hovered. A hover that leaves every key keeps the row shown.
A hover takes effect once the pointer has rested on a key for 80 ms, so a
pointer that crosses a chart does not flick through every row; a selection
takes effect at once. A new row fades in over 180 ms, or, under
`prefers-reduced-motion`, over 120 ms from part of its opacity.

## Model contract

| Field | Direction | Content |
|---|---|---|
| `series` | read | an object from key to a row `{ x, y, title }`, where `x` and `y` are arrays of the same length and `title` is optional |
| `fallback` | read | the key of the row to show when the hovered key has no row or nothing is hovered, or null |
| `labels` | read | the axis labels `{ x, y }` |
| `empty` | read | the message to show when there is no row to show |
| `compact` | read | a smaller plot without axis labels, with one line of text in place of the title: the row's title, its last y value and its number of points; false when the field is missing |
| `group` | read | the name of the linked-selection group |

| Event or message | Direction | Effect |
|---|---|---|
| `hover` event | read | show the row of the event's key, unless a key is selected |
| `select` event | read | show the row of the event's key until the selection changes; null clears the selection |
| `{ kind: "extend", points }` custom message | read | add each `[key, x, y]` point to the end of the row of its key, and make the row when the key is new |

Each row has its own `x` values, so rows can have different lengths and
different x positions. The `extend` message lets the code that feeds the
widget add points without sending all rows again. A row's `title` shows
under the plot.

With no row to show, the widget draws an empty plot of the same size, so
that it keeps its height. The plot takes the width of its host, and is
drawn again when that width changes. A host that renders the widget before it lays it out gives it a
width of 0; the plot is then 480 pixels wide until the host resizes it.

The axes take the text color of the widget's element. The host's style
sheet can set the line (`--trace-line`), the grid (`--trace-grid`) and the
fill of the points (`--trace-surface`); without them the line is blue, the
grid a light gray and the points white. A change of an attribute or a class
on the document, as a host makes when it changes its color scheme, draws the
plot again in the new colors.

## uPlot

`trace.js` imports `./vendor/uPlot.esm.js` (MIT license; see
`vendor/VENDOR.md`). A host that loads one module for each widget must
join the two files into one. Hifuku's Python loader does this. A page
also loads `vendor/uPlot.min.css`.

## On a static page

```js
import { createModel, mount } from "../host.js";
import trace from "./trace.js";

const model = createModel({ series: { a: { x: [1, 2, 3], y: [5, 3, 4] } }, fallback: "a",
  labels: { x: "step", y: "value" }, empty: "Hover over an item.", group: "main" });
await mount(trace, document.getElementById("trace"), model);
model.receive({ kind: "extend", points: [["a", 4, 6]] });
```
