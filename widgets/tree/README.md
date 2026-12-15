# tree

An unrooted tree drawn from Newick in the equal-angle layout (Felsenstein
2004, *Inferring Phylogenies*, chapter 34). Each subtree gets an arc of the
circle in proportion to its leaf count. Each edge points at the middle of
the arc of its subtree, and its length is its branch length.

The widget shows the tree of the selected key of its group, or, with no
selection, the tree of the last key hovered. A hover that leaves every key
keeps the tree shown. A hover takes effect once the pointer has rested on a
key for 80 ms; a selection takes effect at once. A new tree fades in over
180 ms, or, under `prefers-reduced-motion`, over 120 ms from part of its
opacity.

## Model contract

| Field | Direction | Content |
|---|---|---|
| `trees` | read | an object from key to a Newick string, or to `{ newick, caption }` |
| `requested` | write | the key of a tree that the widget needs and does not have, or null |
| `labels` | read | show the leaf labels; true when the field is missing |
| `download` | read | the stem of the name of a saved tree; `"tree"` when the field is missing; false turns the double tap off |
| `group` | read | the name of the linked-selection group |

| Event or message | Direction | Effect |
|---|---|---|
| `hover` event | read | show the tree of the event's key, unless a key is selected |
| `select` event | read | show the tree of the event's key until the selection changes; null clears the selection |
| `{ kind: "tree", key, entry }` custom message | read | add one entry, without a new value of `trees` |

When the widget has no entry for the key it shows, it sets `requested` to
the key: at once for a selection, and for a hover only after the pointer
has rested on the key for 150 ms, so that a pointer moving across a chart
does not ask for every tree on its way. The code that feeds the widget then gives the entry, as a `tree`
message or in a new value of `trees`, and the widget draws it. The code
that feeds the widget can set `requested` back to null after it answers,
so that the widget can ask for the same key again. A new value of `trees`
replaces the entries that came as messages.

A double click or a double tap on the drawing saves the tree shown as a
Newick file, `<download>-<key>.nwk`, with each run of characters other
than letters, digits, `.` and `-` in the key written as `_`: key `3,-1`
gives `tree-3_-1.nwk`. The two taps must be at most 400 ms and 24 CSS
pixels apart. The drawing has `touch-action: manipulation`, so the double
tap does not zoom the page, and its tooltip names the gesture.

A `caption` shows above the tree. When the Newick string is empty or does
not parse, the widget shows the caption, or else a message that gives the
reason.

The widget sets its own width, stroke and label color, so a host without
a style sheet shows it. A host's style sheet can change them.

## Newick

Labels are plain or in single quotes, with a quote in a quoted label
written twice. A branch length follows a colon and must be a finite number.
Only white space and one `;` can follow the tree. Only the leaves get
labels in the drawing.

The widget draws in CSS pixels, fitted to the size of its SVG element, so
every tree has 1.25-pixel lines and 11-pixel labels whatever its shape. It
draws again when the element's size changes.

An unrooted tree has no preferred direction, so the widget turns the
layout to fit the element at the largest scale (`bestTurn`). In an element
wider than it is tall, this is the turn of least height. Between two turns
where a side of the layout's convex hull is parallel to an axis, the width
and the height of the turned layout are positive sinusoids of the turn,
with no minimum inside the interval. The best turn is then at such a turn,
or where the width and the height limit the scale equally. The widget tries
both kinds, and of equal turns it keeps the smallest. A leaf label stays
upright and is on the side of its leaf away from the tree.

## On a static page

```js
import { createModel, mount } from "../host.js";
import tree from "./tree.js";

const model = createModel({ trees: { a: "((x:1,y:2):0.5,z:1);" }, requested: null, group: "main" });
await mount(tree, document.getElementById("tree"), model);
```

The module also exports `parseNewick(text)`, `equalAngleLayout(newick)`,
and `bestTurn(points, width, height)`, the turn in radians, in
(-pi/2, pi/2], that fits the points in a box of that width and height at
the largest scale.
