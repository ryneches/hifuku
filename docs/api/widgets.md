# Notebook Views

`SurveyView` shows one gene of a survey in a notebook: the chart with its
elites, the trace of a niche, and the tree of a niche. It works in Jupyter,
JupyterLab, VS Code and marimo. These are the same views as on the page
[Try It in Your Browser](../app.md).

```
pip install 'hifuku[notebook]'
```

## A live run

Give the view as the monitor of a run. The chart fills while the cell runs.

```python
from hifuku.widgets import SurveyView

view = SurveyView(run, gene="geneB", chart=0)      # run is a SurveyRun
view.display()
run.execute(task, monitor=view)
```

## A stored survey

```python
view = SurveyView(survey, gene="geneB", chart=0)   # survey is a Survey
view.display()
```

## What the views show

- Hover over a niche to see the trace of its best log-likelihood. A live
  run has a point for each checkpoint. A stored survey has a point for each
  segment of the chain of records of the gene. A survey that ran in one
  segment has one point for each niche.
- With no niche under the pointer, the trace of a stored survey shows the
  best log-likelihood of the survey at each checkpoint.
- Click a niche to see the tree of its elite. During a live run, the tree
  can be read after the run ends.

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
