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
| `compact` | read | a smaller plot without axis labels and without the title under it, for a host that names the row itself; false when the field is missing |
| `playhead` | read and write | `{ key, x }`: a point of the row shown, or null to follow the latest point |
| `step` | read | the time of one step of a replay, in ms; 600 when the field is missing |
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

With no row to show, the widget draws an empty plot of the same size, with
the `empty` message over it (`.trace-empty`), so that it keeps its height.
The plot takes the width of its host, and is
drawn again when that width changes. A host that renders the widget before it lays it out gives it a
width of 0; the plot is then 480 pixels wide until the host resizes it.

The axes take the text color of the widget's element. The host's style
sheet can set the line (`--trace-line`), the grid (`--trace-grid`) and the
fill of the points (`--trace-surface`); without them the line is blue, the
grid a light gray and the points white. A change of an attribute or a class
on the document, as a host makes when it changes its color scheme, draws the
plot again in the new colors.

## Playhead

The playhead works as the playhead of a player of a live stream. It is
always on a point of the row shown: a vertical line, and the point drawn
solid in the playhead's color (`--trace-playhead`, or `#e4572e`), where the
other points are open. By default it follows the latest point: it is on
the last point, and it moves on as points are added. Moved back, it stays
on its point. The widget writes it to `playhead` as `{ key, x }`, or null
while it follows the latest point, and the code that feeds the widget reads
it, for example to show the state of the row's item at that point. A
playhead put on the last point follows the latest point.

A deck of three buttons, as on a tape deck, is a pill (`.trace-deck`) in
a bar above the plot, at its right (`.trace-bar`), where it covers no
data. A host can move the deck's element elsewhere, for example into its
own heading; the deck keeps working there, and the empty bar is hidden.
Its buttons:

- rewind (`.trace-first`): the playhead goes to the first point;
- play or pause (`.trace-play`): replay from the playhead, or from the
  first point while the playhead follows the latest point; during a
  replay, pause it;
- fast forward (`.trace-latest`): the playhead follows the latest point.

A button is off where it would do nothing: rewind on the first point, and
fast forward while the playhead follows the latest point. With no row the
deck is hidden. uPlot's cross hair is off: the playhead and the faint line
under the pointer take its place.

| Input | Effect |
|---|---|
| pointer over the plot, before a press | a faint line and a label show the value and the x of the point that a press would take |
| press on the plot | the playhead goes to the point nearest the pointer in x |
| drag | the playhead follows the pointer from point to point |
| double click | replay from the nearest point |
| Left or Right arrow, while the plot has focus | the playhead goes to the last or the next point where the value changes; past the last change, it follows the latest point |
| Home | the first point |
| Enter or space | replay from the playhead, or from the first point, or pause a replay |
| End or Escape | stop a replay, and follow the latest point |

A replay moves the playhead from its point to each later point, one step
each `step` ms, and ends on the latest point. A point whose value is the
value before it takes its step too, so the playhead moves through the
checkpoints at an even pace, and the tree holds still where it does not
change. A press or a key stops it. A drag
does not zoom the plot. The plot's overlay has a grab cursor and
`touch-action: pan-y`, so a sideways drag with a finger scrubs and a
vertical one scrolls the page. The label names the x with the `labels`
field's x label. It gives a value of size 100 or more as a whole number,
where the decimals tell a reader little, and a smaller one to two
decimals, with a true minus sign.

A playhead belongs to one row: when the row shown changes to another key,
the widget sets `playhead` to null. A playhead set from outside the widget
moves the line.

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
