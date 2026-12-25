"""The conformance fixtures of @hifuku/phylo are the ones the references write now."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hifuku.constants import UNIT_ROUNDOFF
from hifuku.precision import _gamma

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


def _orders(k: int) -> float:
    """The relative difference that two orders of a float64 sum of ``k``
    terms can give: twice gamma_k.  Ref: higham2002accuracy (Lemma 3.1)."""
    return 2 * _gamma(k, UNIT_ROUNDOFF["float64"])


def _agree(committed, current, rel, where):
    """Assert that two fixture values agree: keys, strings, integers and
    booleans exactly, a float to ``rel`` relative, and a list of numbers that
    holds a float to ``rel`` of its largest magnitude, so that a value near
    zero is compared on the scale of its list."""
    assert type(committed) is type(current), where
    if isinstance(committed, dict):
        assert committed.keys() == current.keys(), where
        for key in committed:
            _agree(committed[key], current[key], rel, f"{where}[{key!r}]")
    elif isinstance(committed, list):
        assert len(committed) == len(current), where
        if committed and all(type(v) in (int, float) for v in committed) \
                and any(type(v) is float for v in committed):
            a, b = np.array(committed, dtype=float), np.array(current, dtype=float)
            assert np.all(np.abs(a - b) <= rel * np.abs(a).max()), where
        else:
            for i, (a, b) in enumerate(zip(committed, current)):
                _agree(a, b, rel, f"{where}[{i}]")
    elif isinstance(committed, float):
        assert math.isclose(committed, current, rel_tol=rel, abs_tol=0.0), where
    else:
        assert committed == current, where


def _agree_quartet(committed, current, where):
    """The quartet fixture.  Each distance d agrees within its bound, which
    precision.quartet_distance_error gives for two float64 readings.  Every
    other float is a sum over the quartets of a sample, or a function of
    such a sum, so it agrees to two orders of the largest sample."""
    rel = _orders(max([c["n_quartets"] for c in committed["distances"]]
                      + [len(committed["table"]["rows"])]))
    assert len(committed["distances"]) == len(current["distances"]), where
    for i, (a, b) in enumerate(zip(committed["distances"], current["distances"])):
        assert abs(a["d"] - b["d"]) <= a["bound"], f"{where}['distances'][{i}]['d']"
        b["d"] = a["d"]
    _agree(committed, current, rel, where)


def _spanning_length(coords, width, edges):
    """The length of the spanning tree ``edges`` of the points ``coords``.
    Fails if ``edges`` does not join every point into one tree."""
    P = np.array(coords).reshape(-1, width)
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
    """The tree-space fixture.  The floats of a cloud of n trees at width W
    are sums of at most n W terms of the coordinates, so they agree to two
    orders of n W.  Where distances tie, the last bits of the coordinates
    can select another minimum spanning tree.  The edges then agree if they
    form a spanning tree of the same length on the committed coordinates,
    and the extension factor must be that of the current edges."""
    from hifuku.fidelity import mst_extension
    assert committed.keys() == current.keys(), where
    _agree(committed["taxa"], current["taxa"], 0.0, f"{where}['taxa']")
    assert len(committed["cases"]) == len(current["cases"]), where
    for i, (a, b) in enumerate(zip(committed["cases"], current["cases"])):
        case = f"{where}['cases'][{i}]"
        rel = _orders(len(a["trees"]) * a["width"])
        if a["edges"] != b["edges"]:
            assert math.isclose(_spanning_length(a["coords"], a["width"], b["edges"]),
                                _spanning_length(a["coords"], a["width"], a["edges"]),
                                rel_tol=rel, abs_tol=0.0), f"{case}['edges']"
            xy = np.array(a["xy"]).reshape(-1, 2)
            expected = mst_extension(None, xy, edges=np.array(b["edges"]).reshape(-1, 2))
            assert math.isclose(b["extension"], expected, rel_tol=rel, abs_tol=0.0), \
                f"{case}['extension']"
            b = dict(b, edges=a["edges"], extension=a["extension"])
        _agree(a, b, rel, case)


@pytest.mark.parametrize("name", sorted(_WRITER.FIXTURES))
def test_a_fixture_is_current(name):
    """A committed fixture holds what the Python references compute now.

    The quartet and tree-space fixtures hold float64 sums of numpy and libm
    values (sin, cos, log), whose last bits differ between numpy versions
    and between platforms.  Those two agree within the bounds of
    _agree_quartet and _agree_treespace.  The other fixtures must be equal.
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
