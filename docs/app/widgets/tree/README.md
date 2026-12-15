# tree

An unrooted tree drawn from Newick in the equal-angle layout (Felsenstein
2004, *Inferring Phylogenies*, chapter 34). Each subtree gets an arc of the
circle in proportion to its leaf count. Each edge points at the middle of
the arc of its subtree, and its length is its branch length.

The widget shows the tree of the selected key of its group, or, with no
selection, the tree of the last key hovered. A hover that leaves every key
keeps the tree shown. A hover takes effect once the pointer has rested on a
key for 80 ms; a selection takes effect at once. A new tree moves in from
the last one (see Transitions). The first tree, and a new tree drawn
without a transition, fades in over 180 ms, or, under
`prefers-reduced-motion`, over 120 ms from part of its opacity.

## Model contract

| Field | Direction | Content |
|---|---|---|
| `trees` | read | an object from key to a Newick string, or to `{ newick, caption }` |
| `requested` | write | the key of a tree that the widget needs and does not have, or null |
| `labels` | read | show the leaf labels; true when the field is missing |
| `download` | read | the stem of the name of a saved tree; `"tree"` when the field is missing; false turns the double tap off |
| `duration` | read and write | the length of a transition between two trees in ms; 600 when the field is missing; 0 turns the transitions off. A drag on the drawing sets it |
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
pixels apart. The drawing's `touch-action` leaves out the double-tap zoom,
so the double tap does not zoom the page, and its tooltip names the
gesture.

## Transitions

When the tree shown changes, to the tree of another key or to a new tree
for the same key, the drawing moves from the last tree to the new one over
`duration` ms, eased in and out. A new size or a change of `labels` draws
the tree again at once. While the widget waits for a tree that it
requested, it keeps the last tree, so that the new one can move in from it.

The widget matches the two trees by their splits (`cladeKeys`). It roots
each tree at the leaf of least name. A leaf's key is its name, and another
node's key is the sorted names of the leaves on its side of the edge toward
that leaf. An edge is named by the key of its child, so two trees share an
edge when they share its split, whatever the roots of their Newick strings.
In the transition (`sceneOf`):

- A node of both trees moves from its place in the first drawing to its
  place in the second.
- A node of one tree only moves to, or comes from, the smallest clade of
  the other tree that holds its leaves.
- An edge of both trees moves with its ends.
- An edge of the first tree only fades out, and an edge of the second tree
  only fades in. A band of color (`--tree-change`, or `#e4572e`) under each
  of these edges rises and falls as sin(pi e) over the transition, e from
  0 to 1.

A new tree is turned to fit (`bestTurn`), and of the four placements with
the same bounding box (as it is, turned by pi, or mirrored either way), the
widget takes the one that puts the shared leaves nearest their last places
(`frameOf`). A change that comes during a transition starts from the
places drawn at that moment. Under `prefers-reduced-motion`, or with a
`duration` of 0, the new tree is drawn at once and fades in.

A drag on the drawing to the right makes the transitions faster, and to
the left slower: each 80 CSS pixels halves or doubles `duration`, between
100 ms and 6 s. The note above the tree shows the length during the drag.
At the end of the drag the widget saves `duration` to the model and plays
the last transition again at the new length. A press that moves 4 pixels
or less is a tap. The drawing has `touch-action: pan-y pinch-zoom`, so a
sideways drag with a finger reaches the widget, and a vertical one still
scrolls the page.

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
draws again when the element's size is not the size of the drawing: when a
`ResizeObserver` reports a change, and at the frame after each drawing. The
second check finds a change that a host makes in the same task as the
drawing, after the drawing measured the element, which a `ResizeObserver`
does not report. The view box is the size that the drawing was made for.

An unrooted tree has no preferred direction, so the widget turns the
layout to fit the element at the largest scale (`bestTurn`). In an element
wider than it is tall, this is the turn of least height. Between two turns
where a side of the layout's convex hull is parallel to an axis, the width
and the height of the turned layout are positive sinusoids of the turn,
with no minimum inside the interval. The best turn is then at such a turn,
or where the width and the height limit the scale equally. The widget tries
both kinds, and of equal turns it keeps the smallest. A leaf label stays
upright and is on the side of its leaf away from the tree.

The fit leaves room for each label where the label is (`fitWithReach`).
Each leaf reaches past its point by its label's width and a gap of 3.3
pixels on its label's side, and by 6.6 pixels above and below. Every other
point reaches 6.5 pixels each way, for the line ends. The scale is the
largest at which every point and its reach fit the element. The widget
measures a label's width in the element's font with a canvas, or takes 0.6
of the font size for each character where there is no canvas. The turn
sees the element less the widest label at each side, up to a quarter of
the width, and less a line of text at the top and bottom. When the labels
cannot fit at any scale, the scale is a fifth of the scale without them,
and the labels run over the edge.

## On a static page

```js
import { createModel, mount } from "../host.js";
import tree from "./tree.js";

const model = createModel({ trees: { a: "((x:1,y:2):0.5,z:1);" }, requested: null, group: "main" });
await mount(tree, document.getElementById("tree"), model);
```

The module also exports `parseNewick(text)`, `equalAngleLayout(newick)`,
`bestTurn(points, width, height)`, the turn in radians, in (-pi/2, pi/2],
that fits the points in a box of that width and height at the largest
scale, `cladeKeys(nodes, edges)`, `fitWithReach(xs, ys, reach, width,
height)`, `frameOf(newick, width, height, labels, previous, measure)`, and
`sceneOf(first, second)`.
