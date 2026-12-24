"""One notebook view of a survey, live or stored: its chart, a trace and a
tree, linked."""
from __future__ import annotations

import uuid

import numpy as np

from hifuku.digest import AB_INITIO

from .generic import Simplex, Trace, Tree

#: The survey-level rows of a stored survey, by the column of the record's
#: history that holds them.
_HISTORY_ROWS = {"best log-likelihood": 2, "niches filled": 1}

#: The task of a live view before its first checkpoint.
_NO_TASK = object()


def _key(i, j) -> str:
    return f"{int(i)},{int(j)}"


class SurveyView:
    """The chart, the trace and the tree of one gene on one chart.

    ``source`` is a :class:`~hifuku.survey_io.SurveyRun` for a live run, or
    a :class:`~hifuku.survey_io.Survey` for a stored one.  For a live run,
    show the view in one cell and give it as the monitor in the next::

        view = SurveyView(run, gene="geneB")
        view

        run.execute(task, monitor=view)

    The view shows only the tasks of its gene and chart.  A new task of the
    gene starts the view again.

    A hover on the chart shows the niche's trace, and a click shows its
    tree.  A live run adds a trace point when a niche is new or its
    log-likelihood changes, and a point at the last checkpoint.  A stored
    survey has a trace point for each segment of its chain of records, and
    the survey-level rows of its history at each checkpoint.  When the
    survey holds more than one chain for the gene (replicate runs), ``run``
    names the run id or the label of the run whose chain to show.

    With ``mst=True`` the chart has a button that draws the minimum spanning
    tree of the elites' exact tree distances over them, and
    :attr:`mst_extension` holds Smith's extension factor of the chart.  The
    tree is computed when the elites' trees are known: for a stored survey
    when the view is made, and for a live run at the last checkpoint.
    :meth:`show_mst` computes it again.
    """

    def __init__(self, source, gene, chart=0, *, run=None, group=None, mst=False):
        self.source, self.gene, self.chart_index, self.run = source, gene, chart, run
        self.mst = mst
        #: Smith's minimum spanning tree extension factor of the chart, or
        #: None before the tree is computed.  See
        #: :func:`hifuku.fidelity.mst_extension`.
        self.mst_extension = None
        # The page of a JupyterLab window holds the outputs of every notebook
        # in it, and the channels are global to the page, so a group name must
        # not repeat across kernels.
        group = group or f"hifuku-survey-{uuid.uuid4().hex}"
        framework_chart = source.framework.charts[chart]
        tri = framework_chart.triangle
        self._vertices = [[float(v) for v in np.asarray(p).ravel()[:2]]
                          for p in (tri.P1, tri.P2, tri.P3)]
        self._labels = [str(a) for a in framework_chart.anchors]
        self.chart = Simplex(geometry={}, group=group)
        self.trace = Trace(group=group, labels={"x": "variations", "y": "log-likelihood"},
                           empty="Hover over a niche to see how its best log-likelihood rose.")
        self.tree = Tree(group=group)
        self.tree.observe(self._answer, names="requested")
        self._task = _NO_TASK
        self._last = {}
        # The triangle and its labels show before the first checkpoint; the
        # grid (origin and cell side) comes with it.
        self._set_geometry(0.0, None)
        self._stored = hasattr(source, "records")
        if self._stored:
            self._replay()

    def _set_geometry(self, origin, cell) -> None:
        """Set the chart's geometry.  A cell side of None draws the triangle
        with no grid."""
        self.chart.geometry = {"vertices": self._vertices, "origin": float(origin),
                               "cell": None if cell is None else float(cell),
                               "labels": self._labels}

    def _start(self, task, grid) -> None:
        """Start the view again for a new task of its gene."""
        self._task = task
        self._last = {}
        self._set_geometry(*grid)
        self.trace.clear()
        self.tree.clear()
        self.tree.requested = None

    def __call__(self, iters, elite_ij, elite_logL, grid, final, task=None):
        """Show one checkpoint of a live run.  This is the monitor."""
        if task is not None and (task.chart, task.gene) != (self.chart_index, self.gene):
            return
        if self._task is _NO_TASK or (task is not None and task is not self._task):
            self._start(task, grid)
        self.chart.set_cells(elite_ij, elite_logL)
        points = []
        for (i, j), v in zip(elite_ij, elite_logL):
            key, v = _key(i, j), float(v)
            if self._last.get(key) != v:
                points.append((key, int(iters), v))
                self._last[key] = v
        if points:
            self.trace.extend(points)
        if final:
            self.trace.add([(key, int(iters), v) for key, v in self._last.items()
                            if self.trace.last_x(key) != int(iters)])
            self.sync()
            if self.mst and self._archive() is not None:
                self.show_mst()

    def show_mst(self) -> float:
        """Draw the minimum spanning tree of the elites' exact tree distances.

        The chart's elites move to their places, so that each line ends at
        its elite.  Returns the extension factor, which
        :attr:`mst_extension` also holds.

        For the quartet metric, the distances are those of the quartet
        sample on the taxa that every elite holds
        (:func:`hifuku.ordination.cloud_sample`), the distances that the
        chart fidelity uses.  The elites' positions are those that the
        anchor distances on the placement taxa of the gene give, as in
        :func:`hifuku.fidelity.measure_record`.

        Raises
        ------
        ValueError
            The elites' trees are not known yet: a live run before its end.
        """
        from hifuku.fidelity import (minimum_spanning_tree, minimum_spanning_tree_of_distances,
                                     mst_extension)
        from hifuku.metric import QuartetMetric
        from hifuku.ordination import cloud_sample, split_coordinates

        record = self._record()
        if record is None:
            raise ValueError("the elites' trees are known after the run ends")
        archive = record.archive
        keys = list(archive.elites)
        trees = [archive.tree_at(key) for key in keys]
        lam1, lam2, logL, _z = archive.points(coords="barycentric")
        # The chart's own metric: a live run has no survey-wide one, and the
        # coordinates read only its weight w.
        framework = self.source.framework
        metric = framework.charts[self.chart_index].triangle.tree_metric
        if isinstance(metric, QuartetMetric):
            on_sample = metric.with_sample(cloud_sample(trees, metric))
            i, j = np.triu_indices(len(trees), k=1)
            D = np.zeros((len(trees), len(trees)), dtype=np.float64)
            if len(i):
                D[i, j] = D[j, i] = on_sample.pair_distance_function(trees)(
                    np.column_stack([i, j]))
            edges = minimum_spanning_tree_of_distances(D)
            anchors = framework.anchors_on_placement_taxa(record.chart, record.gene,
                                                          n=record.quartet_n)
            x, y, _logL, _z = archive.points(coords="cartesian", anchors=anchors)
            V = None
        else:
            V = split_coordinates(trees, metric)
            edges = minimum_spanning_tree(V)
            x, y, _logL, _z = archive.points(coords="cartesian")
        ij = np.array(keys, dtype=np.int64).reshape(-1, 2)
        self.chart.set_cells(ij, logL, places=np.column_stack([lam1, lam2]))
        self.chart.set_links(np.stack([ij[edges[:, 0]], ij[edges[:, 1]]], axis=1),
                             label="Minimum spanning tree")
        self.mst_extension = mst_extension(V, np.column_stack([x, y]), edges=edges)
        return self.mst_extension

    def sync(self) -> None:
        """Set the trace rows and the trees that the view keeps on its
        widgets, so that a display of the widgets holds all of them.

        The view does this at the last checkpoint of a run and when it is
        displayed.  Call it after a run that stopped before its last
        checkpoint, for example after an interrupt.
        """
        self.trace.sync()
        self.tree.sync()

    def _record(self):
        """The record that answers a tree request, or None before a live
        run ends."""
        if self._stored:
            return self._chain()[-1]
        return self.source.record(self.chart_index, self.gene)

    def _archive(self):
        """The archive of :meth:`_record`, or None."""
        record = self._record()
        return None if record is None else record.archive

    def _answer(self, change) -> None:
        key = change["new"]
        if key is None:
            return
        try:
            i, j = (int(x) for x in key.split(","))
            archive = self._archive()
            if archive is None:
                self.tree.add(key, "", caption=f"The tree of niche ({i}, {j}) can be read "
                                               "after the run ends.")
            elif (elite := archive.elites.get((i, j))) is None:
                self.tree.add(key, "", caption=f"Niche ({i}, {j}) has no elite.")
            else:
                self.tree.add(key, archive.newick_at((i, j)),
                              caption=f"The elite of niche ({i}, {j}), "
                                      f"log-likelihood {elite.logL:.2f}.")
        except Exception as error:      # an observer's exception is not shown
            self.tree.add(key, "", caption=f"The tree could not be read: {error}")
        finally:
            # A cleared request lets the page ask for the same key again.
            self.tree.requested = None

    def _chain(self) -> list:
        """The records of this gene and chart, from the first segment on."""
        by_run, label_of = {}, {}
        for run, rec in self.source.records():
            if rec.gene == self.gene and rec.chart == self.chart_index:
                by_run[run.run_id] = rec
                label_of[run.run_id] = getattr(run, "label", "") or run.run_id
        if not by_run:
            raise KeyError(f"no survey of {self.gene!r} on chart {self.chart_index}")
        if self.run is not None:
            ends = [rid for rid in by_run if self.run in (rid, label_of[rid])]
            if not ends:
                raise KeyError(f"no run {self.run!r} surveyed {self.gene!r} on chart "
                               f"{self.chart_index}; the runs are "
                               f"{sorted(label_of.values())}")
        else:
            parents = {rec.parent for rec in by_run.values()}
            ends = [rid for rid in by_run if rid not in parents]
            if len(ends) != 1:
                raise ValueError(f"{len(ends)} chains of records end in the survey of "
                                 f"{self.gene!r} on chart {self.chart_index}, at the runs "
                                 f"{sorted(label_of[rid] for rid in ends)}; name one with run=")
        chain, rid = [], ends[0]
        while rid in by_run:
            chain.append(by_run[rid])
            rid = by_run[rid].parent
            if rid == AB_INITIO:
                break
        return chain[::-1]

    def _replay(self) -> None:
        chain = self._chain()
        last = chain[-1]
        self._set_geometry(last.archive.origin, last.archive.cell)
        cells = list(last.archive.elites.items())
        self.chart.set_cells(np.array([k for k, _ in cells], dtype=np.int64).reshape(-1, 2),
                             np.array([e.logL for _, e in cells], dtype=np.float64))
        for rec in chain:
            if len(rec.history) == 0:       # a record with no checkpoint
                continue
            x = int(rec.history[-1, 0])
            self.trace.add([(_key(*k), x, float(e.logL)) for k, e in rec.archive.elites.items()])
        for name, column in _HISTORY_ROWS.items():
            self.trace.set_row(name, last.history[:, 0].astype(int).tolist(),
                               last.history[:, column].astype(float).tolist(), title=name)
        self.trace.sync()
        self.trace.fallback = "best log-likelihood"
        if self.mst:
            self.show_mst()

    def display(self):
        """Return the three widgets, laid out as the browser page lays them
        out: the chart on the left, and the trace above the tree on the
        right.  The widgets hold every trace point and tree that the view
        keeps, so a view displayed again during a run is complete."""
        self.sync()
        try:
            import marimo as mo
            in_marimo = mo.running_in_notebook()
        except ImportError:
            in_marimo = False
        if in_marimo:
            return mo.hstack([mo.ui.anywidget(self.chart),
                              mo.vstack([mo.ui.anywidget(self.trace),
                                         mo.ui.anywidget(self.tree)])],
                             widths=[3, 2])
        import ipywidgets
        box = ipywidgets.HBox([self.chart, ipywidgets.VBox([self.trace, self.tree])])
        box.add_class("hifuku-survey-view")
        return box

    def _display_(self):
        """marimo shows the view as the last expression of a cell."""
        return self.display()

    def _ipython_display_(self):
        """Jupyter shows the view as the last expression of a cell."""
        from IPython.display import display
        display(self.display())
