"""The widget modules, read from the package or from the repository.

An installed wheel holds the modules in ``hifuku/widgets/static``.  An
editable install reads them from ``widgets/`` at the root of the
repository.
"""
from __future__ import annotations

from pathlib import Path

_UPLOT_IMPORT = 'import uPlotModule from "./vendor/uPlot.esm.js";'
_UPLOT_EXPORT = "export { uPlot as default };"


def widget_dir() -> Path:
    """Return the folder that holds the widget modules."""
    packaged = Path(__file__).resolve().parent / "static"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[3] / "widgets"


def module_source(name: str) -> str:
    """Return the text of one widget module, as one module with no imports.

    The trace module imports uPlot.  This function joins the two texts: it
    puts the source of uPlot in place of the import, inside a function, so
    that no name of uPlot is a name of the trace module.
    """
    folder = widget_dir() / name
    text = (folder / f"{name}.js").read_text(encoding="utf-8")
    if name != "trace":
        return text
    uplot = (folder / "vendor" / "uPlot.esm.js").read_text(encoding="utf-8")
    if _UPLOT_IMPORT not in text or _UPLOT_EXPORT not in uplot:
        raise ValueError("the trace module or its uPlot does not have the "
                         "import and the export that the loader replaces")
    body = uplot.replace(_UPLOT_EXPORT, "return uPlot;")
    return text.replace(_UPLOT_IMPORT, f"const uPlotModule = (() => {{\n{body}\n}})();")


def module_css(name: str) -> str:
    """Return the style sheet of one widget module: uPlot's for the trace,
    and an empty string for the others."""
    if name != "trace":
        return ""
    return (widget_dir() / "trace" / "vendor" / "uPlot.min.css").read_text(encoding="utf-8")
