# Linked view widgets

This folder holds three widgets. Each widget is an anywidget front-end
module (AFM): an ES module whose default export has a `render({ model, el })`
function. Any anywidget host can show these widgets: Jupyter, JupyterLab,
VS Code and marimo. A static web page can show them through `host.js`.

| Widget | What it draws |
|---|---|
| [`simplex/`](simplex/README.md) | values on a triangular grid in barycentric coordinates (a ternary heat map) |
| [`trace/`](trace/README.md) | a line plot of one row at a time |
| [`tree/`](tree/README.md) | an unrooted tree from Newick, in the equal-angle layout |

The README of each widget gives its model contract: the fields that it
reads, the fields that it writes and the events that it publishes or reads.

## Linked selection

Widgets with the same `group` field share hover and select events in the
page. An event is `{ kind: "hover" | "select", key }`, where `key` is a
string or null. Only the simplex widget gives a key a meaning (a cell). The
other widgets use a key only to find their data.

The events do not go through the host. Thus a hover in a notebook gets an
answer while the kernel is busy, for example while a cell runs a long
computation.

`link.js` holds the convention. Each widget module has a copy of the block
between `// link begin` and `// link end`, so that the module has no
imports. All copies use one registry on `globalThis`. A test of each widget
makes sure that its copy is identical to `link.js`.

A host that puts each output in a frame of its own (Google Colab) gives the
frames different globals. The widgets are not linked there.

## A widget on a static page

`host.js` gives a page the model that a widget expects. The page's code
sets the fields of the model, as Python does in a notebook:

```js
import { createModel, mount } from "./host.js";
import tree from "./tree/tree.js";

const model = createModel({ trees: { a: "(x:1,y:1,z:1);" }, requested: null, group: "main" });
await mount(tree, document.getElementById("tree"), model);
```

`model.receive(msg)` sends a custom message to the widget, and
`model.onMessage(fn)` gets the messages that the widget sends.
