"""The conformance fixtures of @hifuku/phylo are the ones the references write now."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _writer():
    spec = importlib.util.spec_from_file_location(
        "hifuku_phylo_conformance", ROOT / "scripts" / "phylo_conformance.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_WRITER = _writer()


def test_the_package_holds_every_fixture_and_no_other():
    have = {p.name for p in _WRITER.TARGET.glob("*.json")}
    assert have == set(_WRITER.FIXTURES), "run python scripts/phylo_conformance.py"


def _data(text: str) -> dict:
    """A fixture without its record of the Python and numpy versions that
    wrote it, which differ from one test environment to another."""
    value = json.loads(text)
    value.pop("reference")
    return value


def _same_apart_from(committed: dict, current: dict, keys, where: str):
    """Assert that two records have the same keys, and equal values apart
    from ``keys``."""
    assert committed.keys() == current.keys(), where
    for key in committed.keys() - set(keys):
        assert committed[key] == current[key], f"{where}[{key!r}]"


#: The sample size of the anchor scale constant in scripts/phylo_conformance.py.
_WRITER_ANCHOR_N = 2000


def _tree(text: str):
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    return read_tree(text, TaxonTable(), from_string=True)


def _two_readings(n_quartets, d, edges, rho, k_error):
    """The bound of two float64 readings of a quartet distance d, as
    scripts/phylo_conformance.py forms it, with the error of k."""
    from hifuku.precision import quartet_distance_error
    first = quartet_distance_error(n_quartets, "float64", d, edges, rho, k_error=k_error)
    return first + quartet_distance_error(n_quartets, "float64", d + first, edges, rho,
                                          k_error=k_error)


def _agree_quartet(committed, current, where):
    """The quartet fixture.

    The columns and the mean total lengths s come from fixed-order
    additions and divisions in compiled loops, so they must be equal.  The
    scale constant k uses the library exp and log, so two readings agree
    within quartet_scale_constant_error.  Each scaled length x is k times a
    quotient that both readings compute alike, so x is equal if k is, and
    within product_reading_error of k's bound if k is not.  Each distance d
    agrees within its bound from quartet_distance_error for two float64
    readings.  If k differs, the bound also carries the error of k.  The
    stored bound is a tolerance, not a result.  Thus the test requires that
    each reading's d lies within the bound of the other reading.
    """
    from hifuku.metric.quartet import QuartetSample
    from hifuku.precision import product_reading_error, quartet_scale_constant_error
    _same_apart_from(committed, current, ("table", "distances"), where)
    a, b = committed["table"], current["table"]
    _same_apart_from(a, b, ("k", "x"), f"{where}['table']")
    sizes = []
    for text in a["anchors"]:
        anchor = _tree(text)
        sample = QuartetSample(list(range(anchor.n_leaves)), n=_WRITER_ANCHOR_N)
        sizes.append((sample.quartets.shape[0], anchor.n_nodes - 1))
    k_error = quartet_scale_constant_error(sizes, "float64", a["k"])
    assert abs(b["k"] - a["k"]) <= k_error * a["k"], f"{where}['table']['k']"
    if b["k"] == a["k"]:
        assert b["x"] == a["x"], f"{where}['table']['x']"
    else:
        relative = product_reading_error(k_error)
        assert np.all(np.abs(np.array(b["x"]) - np.array(a["x"]))
                      <= relative * np.abs(np.array(a["x"]))), f"{where}['table']['x']"
    assert len(committed["distances"]) == len(current["distances"]), where
    for i, (p, q) in enumerate(zip(committed["distances"], current["distances"])):
        record = f"{where}['distances'][{i}]"
        _same_apart_from(p, q, ("k", "d", "bound"), record)
        assert q["k"] == b["k"] and p["k"] == a["k"], record
        if q["k"] == p["k"]:
            bounds = (p["bound"], q["bound"])
        else:
            edges = max(_tree(p["a"]).n_nodes, _tree(p["b"]).n_nodes) - 1
            bounds = tuple(_two_readings(p["n_quartets"], d, edges, p["rho"], k_error)
                           for d in (p["d"], q["d"]))
        assert abs(p["d"] - q["d"]) <= min(bounds), f"{record}['d']"


def _tree_length(P, edges):
    """The length of the spanning tree ``edges`` of the rows of ``P``.
    Fails if ``edges`` does not join every row into one tree."""
    pairs = np.array(edges).reshape(-1, 2)
    assert len(pairs) == len(P) - 1
    root = list(range(len(P)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for i, j in pairs:
        ri, rj = find(int(i)), find(int(j))
        assert ri != rj, "the edges hold a cycle"
        root[ri] = rj
    return float(np.linalg.norm(P[pairs[:, 0]] - P[pairs[:, 1]], axis=1).sum())


def _agree_treespace(committed, current, where):
    """The tree-space fixture.

    The coordinates agree within twice split_coordinate_error, relative to
    each coordinate.  The map adds 0.01 sin(3 i) or 0.01 cos(5 i) to two
    coordinates, with the library error HOST_TRIG_ERROR, an assumption and
    not a derived value.  Where distances tie, a reading can select another
    minimum spanning tree.  The edges then agree if they form a spanning
    tree whose length on the committed coordinates is the committed length,
    within the change that the distance errors permit.  The extension factor
    agrees within twice the bound of one reading of the ratio of two tree
    lengths, for the edges of the current reading.
    """
    from hifuku.fidelity import minimum_spanning_tree, mst_extension
    from hifuku.precision import (HOST_TRIG_ERROR, UNIT_ROUNDOFF, addition_error,
                                  coordinate_distance_error, ratio_error,
                                  split_coordinate_error, tree_length_error)
    from tests.tolerances import two_readings
    u = UNIT_ROUNDOFF["float64"]
    _same_apart_from(committed, current, ("cases",), where)
    assert len(committed["cases"]) == len(current["cases"]), where
    for i, (a, b) in enumerate(zip(committed["cases"], current["cases"])):
        case = f"{where}['cases'][{i}]"
        _same_apart_from(a, b, ("coords", "xy", "edges", "extension"), case)
        n, width = len(a["trees"]), a["width"]
        V = np.array(a["coords"]).reshape(n, width)
        eps = split_coordinate_error(max(width // 2, 1))
        assert np.all(np.abs(np.array(b["coords"]) - np.array(a["coords"]))
                      <= two_readings(eps / (1 - eps) * np.abs(np.array(a["coords"])))), \
            f"{case}['coords']"

        xy = np.array(a["xy"]).reshape(n, 2)
        offset_error = (HOST_TRIG_ERROR + u + HOST_TRIG_ERROR * u) * 0.01 * (1 + u)
        element = np.array([[addition_error(eps * abs(v) / (1 - eps), offset_error, t)
                             for v, t in zip(rv, rt)] for rv, rt in zip(V[:, :2], xy)])
        assert np.all(np.abs(np.array(b["xy"]).reshape(n, 2) - xy) <= two_readings(element)), \
            f"{case}['xy']"

        tree_error = coordinate_distance_error(V, eps)
        edges = np.array(b["edges"]).reshape(-1, 2)
        if a["edges"] != b["edges"]:
            committed_length = _tree_length(V, a["edges"])
            current_length = _tree_length(V, b["edges"])
            allowed = (2 * (n - 1) * tree_error
                       + tree_length_error(n - 1, tree_error, committed_length)
                       + tree_length_error(n - 1, tree_error, current_length))
            assert abs(current_length - committed_length) <= allowed, f"{case}['edges']"
            expected = mst_extension(None, xy, edges=edges)
        else:
            expected = a["extension"]
        chart_error = coordinate_distance_error(xy, 0.0, math.sqrt(2.0) * float(element.max()))
        on_map = _tree_length(xy, edges)
        own = _tree_length(xy, minimum_spanning_tree(xy))
        bound = ratio_error(on_map, tree_length_error(n - 1, chart_error, on_map),
                            own, tree_length_error(n - 1, chart_error, own))
        assert abs(b["extension"] - expected) <= two_readings(bound), f"{case}['extension']"


@pytest.mark.parametrize("name", sorted(_WRITER.FIXTURES))
def test_a_fixture_is_current(name):
    """A committed fixture holds what the Python references compute now.

    The quartet and tree-space fixtures hold values of the library exp, log,
    sine and cosine, and sums in an order that can differ between numpy
    versions and between platforms.  Those two fixtures agree within the
    bounds of _agree_quartet and _agree_treespace.  The other fixtures must
    be equal.

    Derived in
    docs/theory/algebra/higham2002accuracy-venna2001neighborhood-record-measure-rounding.py
    and docs/theory/algebra/higham2002accuracy-quartet-host-quality.py.
    """
    committed = _data((_WRITER.TARGET / name).read_text())
    current = _data(_WRITER.text_of(name))
    where = f"{name} differs (run python scripts/phylo_conformance.py)"
    if name == "quartet.json":
        _agree_quartet(committed, current, where)
    elif name == "treespace.json":
        _agree_treespace(committed, current, where)
    else:
        assert committed == current, where
