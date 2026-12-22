"""Three linked widgets: a ternary heat map, a trace plot and a tree.

These widgets do not know what a survey is.  Their front ends are the
modules in ``widgets/`` at the root of the repository, and the README of
each module gives its fields.  Widgets with the same ``group`` share hover
and select events in the page, with no round trip to the kernel.  Thus the
widgets stay linked while a cell runs.

This module imports nothing from Hifuku except the module loader, so that
it can move to a package of its own.
"""
from __future__ import annotations

import anywidget
import numpy as np
import traitlets

from ._modules import module_css, module_source


class Simplex(anywidget.AnyWidget):
    """Values on a triangular grid in barycentric coordinates.

    ``geometry`` holds the three vertices, the grid origin, the cell side
    and a label for each vertex.  The key of cell ``(i, j)`` is the string
    ``"i,j"``.  ``selected`` is the key of the cell that the user clicked
    last.  ``links`` joins pairs of cells with lines, which a button of the
    chart shows and hides (``links_shown``).  ``frame`` is the display mode
    of the anchor frame, which another button cycles: ``"hidden"``,
    ``"points"`` (each anchor at its vertex), ``"labeled"`` (with the
    anchors' names) or ``"full"`` (with the triangle too).
    """

    _esm = module_source("simplex")
    geometry = traitlets.Dict().tag(sync=True)
    cells = traitlets.Bytes(b"").tag(sync=True)
    values = traitlets.Bytes(b"").tag(sync=True)
    places = traitlets.Bytes(b"").tag(sync=True)
    selected = traitlets.Unicode(None, allow_none=True).tag(sync=True)
    group = traitlets.Unicode("").tag(sync=True)
    links = traitlets.Bytes(b"").tag(sync=True)
    links_label = traitlets.Unicode("Links").tag(sync=True)
    links_shown = traitlets.Bool(False).tag(sync=True)
    frame = traitlets.Enum(["hidden", "points", "labeled", "full"], "full").tag(sync=True)

    def set_cells(self, ij, values, places=None) -> None:
        """Show ``values`` in the cells ``ij``.

        ``ij`` is an integer array of shape ``(n, 2)``, and ``values`` has
        one value for each cell.  A NaN value is not drawn.  ``places``, of
        shape ``(n, 2)``, is the place ``(l1, l2)`` of each cell's elite;
        NaN, or no ``places``, puts it at the cell's center.
        """
        ij = np.asarray(ij, dtype="<i4").reshape(-1, 2)
        values = np.asarray(values, dtype="<f4").ravel()
        if len(ij) != len(values):
            raise ValueError(f"{len(ij)} cells and {len(values)} values")
        if places is None:
            placed = b""
        else:
            places = np.asarray(places, dtype="<f4").reshape(-1, 2)
            if len(places) != len(ij):
                raise ValueError(f"{len(ij)} cells and {len(places)} places")
            placed = places.tobytes()
        with self.hold_sync():
            self.cells = ij.tobytes()
            self.values = values.tobytes()
            self.places = placed

    def set_links(self, pairs, label=None) -> None:
        """Join pairs of cells with lines.

        ``pairs`` is an integer array of shape ``(n, 2, 2)``: for each link,
        the cell ``(i, j)`` of each end.  ``label`` names the links on their
        button.
        """
        pairs = np.asarray(pairs, dtype="<i4").reshape(-1, 4)
        with self.hold_sync():
            self.links = pairs.tobytes()
            if label is not None:
                self.links_label = str(label)


class Trace(anywidget.AnyWidget):
    """A line plot of the row of the hovered key.

    ``series`` maps a key to a row ``{"x": [...], "y": [...]}`` with an
    optional ``"title"``.  ``fallback`` is the key of the row to show when
    the hovered key has no row.
    """

    _esm = module_source("trace")
    _css = module_css("trace")
    series = traitlets.Dict().tag(sync=True)
    fallback = traitlets.Unicode(None, allow_none=True).tag(sync=True)
    labels = traitlets.Dict({"x": "", "y": ""}).tag(sync=True)
    empty = traitlets.Unicode("").tag(sync=True)
    #: A smaller plot, with one line of text in place of the title.
    compact = traitlets.Bool(False).tag(sync=True)
    group = traitlets.Unicode("").tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._rows = {}

    def add(self, points) -> list:
        """Add each ``(key, x, y)`` point to the row of its key, and return
        the points as lists.  Nothing goes to the page until :meth:`sync`."""
        points = [[str(k), x, y] for k, x, y in points]
        for key, x, y in points:
            row = self._rows.setdefault(key, {"x": [], "y": []})
            row["x"].append(x)
            row["y"].append(y)
        return points

    def extend(self, points) -> None:
        """Add each ``(key, x, y)`` point to the row of its key, and send
        the points to the page.

        The page adds the points to the rows that it shows.  ``series`` does
        not change until :meth:`sync`, so the rows are not all sent again.
        """
        self.send({"kind": "extend", "points": self.add(points)})

    def last_x(self, key):
        """Return the last x of the row of ``key``, or None."""
        row = self._rows.get(str(key))
        return row["x"][-1] if row and row["x"] else None

    def clear(self) -> None:
        """Remove every row, here and on the page."""
        self._rows = {}
        self.series = {}

    def set_row(self, key, x, y, title="") -> None:
        """Replace the row of ``key``.  :meth:`sync` sends it."""
        row = {"x": list(x), "y": list(y)}
        if title:
            row["title"] = title
        self._rows[str(key)] = row

    def sync(self) -> None:
        """Set ``series`` from the rows that this widget keeps, so that a new
        display of the widget shows all of them."""
        self.series = {k: dict(v, x=list(v["x"]), y=list(v["y"]))
                       for k, v in self._rows.items()}


class Tree(anywidget.AnyWidget):
    """An unrooted tree, from Newick, for the selected key.

    When the page has no tree for the selected key, it sets ``requested``
    to the key.  The code that feeds the widget then calls :meth:`add`.
    """

    _esm = module_source("tree")
    trees = traitlets.Dict().tag(sync=True)
    requested = traitlets.Unicode(None, allow_none=True).tag(sync=True)
    #: Show the leaf labels.
    labels = traitlets.Bool(True).tag(sync=True)
    group = traitlets.Unicode("").tag(sync=True)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._trees = {}

    def add(self, key, newick, caption="") -> None:
        """Send the page the tree of ``key``, with a caption, and keep it.

        Only this tree goes to the page.  ``trees`` does not change until
        :meth:`sync`, so the other trees are not sent again.
        """
        entry = {"newick": newick, "caption": caption}
        self._trees[str(key)] = entry
        self.send({"kind": "tree", "key": str(key), "entry": entry})

    def entry(self, key):
        """Return the tree entry of ``key`` that this widget keeps, or None."""
        return self._trees.get(str(key))

    def sync(self) -> None:
        """Set ``trees`` from the trees that this widget keeps, so that a new
        display of the widget has all of them."""
        self.trees = dict(self._trees)

    def clear(self) -> None:
        """Remove every tree, here and on the page."""
        self._trees = {}
        self.trees = {}
