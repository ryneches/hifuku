"""One notebook view of a survey, live or stored: its chart, a trace and a
tree, linked."""
from __future__ import annotations

import itertools

import numpy as np

from hifuku.digest import AB_INITIO

from .generic import Simplex, Trace, Tree

_GROUPS = itertools.count()

#: The survey-level rows of a stored survey, by the column of the record's
#: history that holds them.
_HISTORY_ROWS = {"best log-likelihood": 2, "niches filled": 1}


def _key(i, j) -> str:
    return f"{int(i)},{int(j)}"


class SurveyView:
    """The chart, the trace and the tree of one gene on one chart.

    ``source`` is a :class:`~hifuku.survey_io.SurveyRun` for a live run, or
    a :class:`~hifuku.survey_io.Survey` for a stored one.  For a live run,
    give the view as the monitor::

        view = SurveyView(run, gene="geneB")
        view.display()
        run.execute(task, monitor=view)

    A hover on the chart shows the niche's trace, and a click shows its
    tree.  A live run has a trace point for each checkpoint.  A stored
    survey has a trace point for each segment of its chain of records, and
    the survey-level rows of its history at each checkpoint.
    """

    def __init__(self, source, gene, chart=0, *, group=None):
        self.source, self.gene, self.chart_index = source, gene, chart
        group = group or f"hifuku-survey-{next(_GROUPS)}"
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
        self._stored = hasattr(source, "records")
        if self._stored:
            self._replay()

    def _set_geometry(self, origin, cell) -> None:
        self.chart.geometry = {"vertices": self._vertices, "origin": float(origin),
                               "cell": float(cell), "labels": self._labels}

    def __call__(self, iters, elite_ij, elite_logL, grid, final):
        """Show one checkpoint of a live run.  This is the monitor."""
        if not self.chart.geometry:
            self._set_geometry(*grid)
        self.chart.set_cells(elite_ij, elite_logL)
        self.trace.extend([(_key(i, j), int(iters), float(v))
                           for (i, j), v in zip(elite_ij, elite_logL)])
        if final:
            self.trace.sync()

    def _archive(self):
        """The archive that answers a tree request, or None before a live
        run ends."""
        if self._stored:
            return self._chain()[-1].archive
        record = self.source.record(self.chart_index, self.gene)
        return None if record is None else record.archive

    def _answer(self, change) -> None:
        key = change["new"]
        if key is None:
            return
        i, j = (int(x) for x in key.split(","))
        archive = self._archive()
        if archive is None:
            self.tree.add(key, "", caption=f"The tree of niche ({i}, {j}) can be read "
                                           "after the run ends.")
            return
        elite = archive.elites.get((i, j))
        if elite is None:
            self.tree.add(key, "", caption=f"Niche ({i}, {j}) has no elite.")
            return
        self.tree.add(key, archive.newick_at((i, j)),
                      caption=f"The elite of niche ({i}, {j}), log-likelihood {elite.logL:.2f}.")

    def _chain(self) -> list:
        """The records of this gene and chart, from the first segment on."""
        by_run = {}
        for run, rec in self.source.records():
            if rec.gene == self.gene and rec.chart == self.chart_index:
                by_run[run.run_id] = rec
        if not by_run:
            raise KeyError(f"no survey of {self.gene!r} on chart {self.chart_index}")
        parents = {rec.parent for rec in by_run.values()}
        ends = [rid for rid in by_run if rid not in parents]
        if len(ends) != 1:
            raise ValueError(f"{len(ends)} chains of records end in the survey of "
                             f"{self.gene!r} on chart {self.chart_index}; "
                             "a SurveyView shows one")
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
            x = int(rec.history[-1, 0])
            self.trace.extend([(_key(*k), x, float(e.logL)) for k, e in rec.archive.elites.items()])
        for name, column in _HISTORY_ROWS.items():
            self.trace.set_row(name, last.history[:, 0].astype(int).tolist(),
                               last.history[:, column].astype(float).tolist(), title=name)
        self.trace.sync()
        self.trace.fallback = "best log-likelihood"

    def display(self):
        """Return the three widgets, laid out as the browser page lays them
        out: the chart on the left, and the trace above the tree on the
        right."""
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
