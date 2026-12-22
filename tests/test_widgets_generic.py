"""The generic widgets: their fields, without a browser."""
import ast
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("anywidget")

from hifuku.widgets.generic import Simplex, Trace, Tree  # noqa: E402


def test_simplex_cells_and_values_are_little_endian_binary():
    w = Simplex(geometry={"vertices": [[0, 0], [1, 0], [0, 1]], "origin": 0.0,
                          "cell": 0.1, "labels": ["a", "b", "c"]}, group="g")
    w.set_cells(np.array([[1, 2], [3, 4]]), np.array([-1.5, -2.5]))
    assert np.frombuffer(w.cells, dtype="<i4").tolist() == [1, 2, 3, 4]
    assert np.frombuffer(w.values, dtype="<f4").tolist() == [-1.5, -2.5]


def test_simplex_refuses_cells_and_values_of_different_lengths():
    w = Simplex(group="g")
    with pytest.raises(ValueError, match="2 cells and 1 values"):
        w.set_cells(np.array([[1, 2], [3, 4]]), np.array([-1.5]))


def test_simplex_places_links_and_frame():
    w = Simplex(group="g")
    assert w.frame == "full" and not w.links_shown
    w.set_cells(np.array([[1, 2], [3, 4]]), np.array([-1.5, -2.5]),
                places=np.array([[0.25, 0.5], [np.nan, np.nan]]))
    assert np.frombuffer(w.places, dtype="<f4")[:2].tolist() == [0.25, 0.5]
    w.set_links(np.array([[[1, 2], [3, 4]]]), label="Minimum spanning tree")
    assert np.frombuffer(w.links, dtype="<i4").tolist() == [1, 2, 3, 4]
    assert w.links_label == "Minimum spanning tree"
    w.frame = "points"
    with pytest.raises(Exception):
        w.frame = "triangle"


def test_trace_extend_sends_the_points_and_sync_keeps_them():
    w = Trace(group="g", labels={"x": "x", "y": "y"}, empty="")
    sent = []
    w.send = lambda content, buffers=None: sent.append(content)
    w.extend([("a", 1, -3.0), ("a", 2, -2.0), ("b", 2, -9.0)])
    assert sent == [{"kind": "extend", "points": [["a", 1, -3.0], ["a", 2, -2.0], ["b", 2, -9.0]]}]
    w.sync()
    assert w.series["a"] == {"x": [1, 2], "y": [-3.0, -2.0]}
    assert w.series["b"] == {"x": [2], "y": [-9.0]}


def test_trace_set_row_replaces_a_row_with_its_title():
    w = Trace(group="g")
    w.set_row("best", [1, 2], [-5.0, -4.0], title="best log-likelihood")
    w.sync()
    assert w.series["best"] == {"x": [1, 2], "y": [-5.0, -4.0], "title": "best log-likelihood"}


def test_tree_add_sends_one_tree_and_sync_sets_them_all():
    w = Tree(group="g")
    sent = []
    w.send = lambda content, buffers=None: sent.append(content)
    w.add("1,2", "(a:1,b:1,c:1);", caption="the elite")
    entry = {"newick": "(a:1,b:1,c:1);", "caption": "the elite"}
    assert sent == [{"kind": "tree", "key": "1,2", "entry": entry}]
    assert w.entry("1,2") == entry
    assert w.trees == {}
    w.sync()
    assert w.trees == {"1,2": entry}
    w.clear()
    assert w.trees == {} and w.entry("1,2") is None


def test_the_tree_shows_labels_and_the_trace_is_full_size_by_default():
    assert Tree(group="g").labels is True
    assert Trace(group="g").compact is False


def test_the_generic_module_imports_nothing_from_hifuku_but_its_modules():
    path = Path(__file__).resolve().parents[1] / "src/hifuku/widgets/generic.py"
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            names.add(("." * node.level) + node.module)
        elif isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
    hifuku = {n for n in names if n.startswith("hifuku") or n.startswith(".")}
    assert hifuku <= {"hifuku.widgets._modules", "._modules"}, hifuku
