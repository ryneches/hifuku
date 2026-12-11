"""Two stored quantities are compared at the coarser of the precisions they carry.

The device and the host compute some quantities at different precisions, and a
record says which precision each of its quantities has.  A comparison takes the
coarser of the two, because the finer one cannot show a difference the coarser
one could not resolve.  A comparison that cannot find a precision refuses to
proceed, because a guessed precision is a guessed tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest

from hifuku.precision import coarser, shared_precision


def test_float32_is_coarser_than_float64():
    assert coarser("float32", "float64") == "float32"
    assert coarser("float64", "float32") == "float32"


def test_two_equal_precisions_give_that_precision():
    assert coarser("float64", "float64") == "float64"
    assert coarser("float32", "float32") == "float32"


@pytest.mark.parametrize("missing", ["", None])
def test_an_unrecorded_precision_is_refused(missing):
    with pytest.raises(ValueError, match="unrecorded"):
        coarser(missing, "float32")
    with pytest.raises(ValueError, match="unrecorded"):
        coarser("float64", missing)


def test_an_unknown_float_type_is_refused():
    with pytest.raises(ValueError, match="float16"):
        coarser("float16", "float64")


def test_two_records_compare_at_the_coarser_precision(framework):
    from tests.conftest import make_record

    device = make_record(framework, "gA")
    device.precision = {"logL": "float32", "z": "float32", "edge_len": "float32"}
    host = make_record(framework, "gA")
    host.precision = {"logL": "float32", "z": "float64", "edge_len": "float64"}
    assert shared_precision(device, host, "z") == "float32"
    assert shared_precision(host, host, "edge_len") == "float64"


def test_a_record_without_a_precision_is_named_when_it_is_refused(framework):
    """The error says which record lacks it, so a reader knows which file to
    rewrite."""
    from tests.conftest import make_record

    recorded = make_record(framework, "gA")
    recorded.precision = {"z": "float32"}
    unrecorded = make_record(framework, "gB")
    with pytest.raises(ValueError, match="gB"):
        shared_precision(recorded, unrecorded, "z")


@pytest.fixture(scope="module")
def chart_and_tree():
    """A tree a few moves from an anchor, read on the eight-taxon chart."""

    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import _set_global_leaf_indices, _vary
    from hifuku.nj import nj_tree
    from hifuku.params import ArchiveParams
    from hifuku.taxa import TaxonTable

    from tests.fixture_inputs import SYNTHETIC_2D as data
    tt = TaxonTable()
    alns = {g: load_alignment(str(data / f"gene{g}.fasta"), tt) for g in "ABC"}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in "ABC")
    triangle = AnchorTriangle.from_anchors(r1, r2, r3)
    rng = np.random.default_rng(2)
    tree = r1
    mix = ArchiveParams().move_thresholds
    for _ in range(12):
        child, _kind = _vary(tree, tt, rng, 0.05, 0.2, mix)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            tree = child
    return tree, triangle, tt


def test_a_float32_side_widens_the_residual_tolerance(chart_and_tree):
    from hifuku.precision import z_squared_tolerance

    tree, triangle, tt = chart_and_tree
    _z2, host_host = z_squared_tolerance(tree, triangle, tt, "float64", "float64")
    _z2, device_host = z_squared_tolerance(tree, triangle, tt, "float32",
                                           "float64")
    _z2, device_device = z_squared_tolerance(tree, triangle, tt, "float32",
                                             "float32")
    assert 0.0 < host_host < device_host <= device_device


def test_the_host_reading_is_within_the_host_tolerance(chart_and_tree):
    """The host engine places a tree through its metric, which returns
    distances, so it squares them again before the closed form."""
    from hifuku.archive import locate_tree
    from hifuku.precision import z_squared_tolerance

    tree, triangle, tt = chart_and_tree
    z2, bound = z_squared_tolerance(tree, triangle, tt, "float64", "float64")
    _lam1, _lam2, z_host = locate_tree(tree, tt, triangle)
    assert abs(z_host * z_host - z2) <= bound


def test_the_residual_tolerance_refuses_an_unrecorded_precision(chart_and_tree):
    from hifuku.precision import z_squared_tolerance

    tree, triangle, tt = chart_and_tree
    with pytest.raises(ValueError, match="unrecorded"):
        z_squared_tolerance(tree, triangle, tt, "", "float64")


def test_the_anchor_snap_lies_far_below_a_branch_slide():
    """The snap bounds rounding, which is near 1e-13, and stays a factor of
    20 or more below the length term of one branch slide of one standard
    deviation, about sigma^2 / (2 n), up to 3000 taxa."""
    from hifuku.constants import DEFAULT_SIGMA_SLIDE
    from hifuku.precision import anchor_snap
    c0, c1 = anchor_snap()
    assert 0.0 < c0 < 1e-12 and 0.0 < c1 < 1e-13
    for taxa in (8, 64, 1024, 3000):
        n = 2 * taxa - 3
        assert DEFAULT_SIGMA_SLIDE ** 2 / (2 * n) > 20 * (c0 + c1 * n)


def test_the_snapped_cosine_reads_an_anchor_and_nothing_else():
    from hifuku.precision import anchor_snap, snapped_cosine
    c0, c1 = anchor_snap()
    n = 13
    near = 1.0 - 0.5 * (c0 + c1 * n)
    assert snapped_cosine(near, 0.0, n) == 1.0
    assert snapped_cosine(near, 2.0, n) == near
    assert snapped_cosine(1.0 - 1e-6, 0.0, n) == 1.0 - 1e-6
    assert snapped_cosine(1.0 + 1e-12, 2.0, n) == 1.0


def test_the_host_reads_a_scaled_anchor_as_the_anchor(three_gene_anchors):
    """The metric is scale free, so an anchor with every branch scaled is at
    distance zero from it, and the host places it at the vertex."""
    from hifuku.archive import _set_global_leaf_indices, locate_tree
    from hifuku.walk_state import VERTICES
    s = three_gene_anchors
    for t in (s["r1"], s["r2"], s["r3"]):
        _set_global_leaf_indices(t, s["tt"])
    import dataclasses
    scaled = dataclasses.replace(s["r1"], edge_len=s["r1"].edge_len * 1.37)
    lam1, lam2, z = locate_tree(scaled, s["tt"], s["triangle"])
    assert (lam1, lam2, z) == (*VERTICES[0], 0.0)
