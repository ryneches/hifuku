# Notebook Views

`SurveyView` shows one gene of a survey in a notebook: the chart with its
elites, the trace of a niche, and the tree of a niche. It works in Jupyter,
JupyterLab, VS Code and marimo. These are the same views as on the page
[Try It in Your Browser](../app.md).

```
pip install 'hifuku[notebook]'
```

## A live run

Show the view in one cell. In the next cell, give it as the monitor of a
run. The chart fills while the second cell runs.

```python
from hifuku.widgets import SurveyView

view = SurveyView(run, gene="geneB", chart=0)      # run is a SurveyRun
view
```

```python
run.execute(task, monitor=view)
```

The view shows only the tasks of its gene and chart, so one monitor can
watch a loop over all the tasks of a run. A new task of the gene starts
the view again.

## A stored survey

```python
view = SurveyView(survey, gene="geneB", chart=0)   # survey is a Survey
view
```

When the survey holds more than one chain of records for the gene, for
example replicate runs, name one with `run=`, a run id or label.

## What the views show

- Hover over a niche to see the trace of its best log-likelihood and the
  tree of its elite. A live run adds a trace point when the niche is new or
  its log-likelihood changes, and a point at the last checkpoint. A stored
  survey has a point for each segment of the chain of records of the gene.
  A survey that ran in one segment has one point for each niche.
- Before any niche is hovered, the trace of a stored survey shows the best
  log-likelihood of the survey at each checkpoint.
- Click a niche to keep it: the trace and the tree follow it until you
  click it again, click where there is no niche, or press Escape with the
  chart in focus. During a live run, a tree can be read after the run ends.

The view sends the page only what changes. It sets the full trace rows and
trees on its widgets at the last checkpoint of a run and when it is
displayed. After a run that stops early, for example at an interrupt, call
`view.sync()` so that a new display of the widgets is complete.

`view.chart`, `view.trace` and `view.tree` are the widgets themselves, so
that you can put them in a layout of your own. The widgets of one view
share hover and select events in the page, so a hover gets an answer while
the kernel is busy.

The widgets are in `widgets/` at the root of the repository, and they know
nothing of surveys. `hifuku.widgets.generic` holds their Python classes.

::: hifuku.widgets.SurveyView

::: hifuku.widgets.generic.Simplex

::: hifuku.widgets.generic.Trace

::: hifuku.widgets.generic.Tree
