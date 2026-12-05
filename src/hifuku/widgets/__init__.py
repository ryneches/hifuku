"""Notebook views of a survey: the chart, a trace and a tree, linked.

The widgets need the optional extra ``hifuku[notebook]``.
"""
try:
    import anywidget  # noqa: F401
except ImportError as error:
    raise ImportError("hifuku.widgets needs the notebook extra: "
                      "pip install 'hifuku[notebook]'") from error

from .survey_view import SurveyView

__all__ = ["SurveyView"]
