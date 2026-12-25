"""Two stored quantities are compared at the coarser of the precisions they carry.

The device and the host compute some quantities at different precisions, and a
record says which precision each of its quantities has.  A comparison takes the
coarser of the two, because the finer one cannot show a difference the coarser
one could not resolve.  A comparison that cannot find a precision refuses to
proceed, because a guessed precision is a guessed tolerance.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from hifuku.precision import coarser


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


def test_the_restriction_bound_is_refused_where_it_does_not_hold():
    """2 gamma_m holds when m (m - 2) u <= 2.  m = 2^27 is inside that limit
    and m = 2^28 is outside it."""
    from hifuku.precision import quartet_restriction_error
    assert quartet_restriction_error(2 ** 27) > 0.0
    with pytest.raises(ValueError, match="n \\(n - 2\\) u"):
        quartet_restriction_error(2 ** 28)


def test_the_quartet_exp_bounds_are_refused_outside_the_exp_domain():
    """The distribution, baseline and floor bounds use HOST_EXP_ERROR, which
    holds only for 0 <= x <= HOST_EXP_DOMAIN."""
    from hifuku.precision import (HOST_EXP_DOMAIN, quartet_baseline_difference_error,
                                  quartet_distribution_difference_error)
    assert quartet_baseline_difference_error(100, 0.0, 1.0, HOST_EXP_DOMAIN) > 0.0
    with pytest.raises(ValueError, match="HOST_EXP_ERROR"):
        quartet_baseline_difference_error(100, 0.0, 1.0, 2.0 * HOST_EXP_DOMAIN)
    assert quartet_distribution_difference_error(100, HOST_EXP_DOMAIN) > 0.0
    with pytest.raises(ValueError, match="HOST_EXP_ERROR"):
        quartet_distribution_difference_error(100, 2.0 * HOST_EXP_DOMAIN)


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


# -- the host bounds of k_F, the quality and the floor ----------------------------
#
# Each bound is on two float64 readings of one quantity.  The tests compare it
# with two numpy evaluations of the quantity in different summation orders.
# Such a bound usually exceeds the difference by orders of magnitude, so the
# tests check that it covers the difference and do not tighten it.

def _seeded_pair(n_taxa=14, n_quartets=600, k=1.7):
    """The sample, topologies and scaled lengths of two random trees."""
    from hifuku.constants import QUARTET_SALT
    from hifuku.metric import quartet as qm
    from hifuku.taxa import TaxonTable
    from tests.test_precision_quartet import global_taxa, path_edges, random_tree
    rng = np.random.default_rng(20261224)
    table = TaxonTable()
    a = random_tree(n_taxa, rng, table)
    b = random_tree(n_taxa, rng, table)
    taxa = tuple(global_taxa(a))
    quartets = qm._sample_rows(taxa, n_quartets, QUARTET_SALT)
    out = {"quartets": quartets, "n_taxa": len(taxa), "edges": path_edges(a, b)}
    for name, tree in (("1", a), ("2", b)):
        top, central, pendant = qm.quartet_columns(tree, quartets)
        out["top" + name] = top
        out["x" + name] = qm.scaled_lengths(central, pendant, k)
    return out


def _sequential_sum(values):
    """The sum of ``values`` added one by one from the last to the first."""
    return float(np.cumsum(np.asarray(values, dtype=np.float64)[::-1])[-1])


def test_the_scale_constant_bound_is_positive_and_grows_with_the_sample():
    from hifuku.precision import quartet_scale_constant_error
    small = quartet_scale_constant_error([(1000, 97)] * 5, "float64", 2.5)
    large = quartet_scale_constant_error([(16384, 97)] * 5, "float64", 2.5)
    longer = quartet_scale_constant_error([(16384, 400)] * 5, "float64", 2.5)
    assert 0.0 < small < large < longer < 1e-9
    assert math.isfinite(longer)


def test_the_scale_constant_bound_covers_two_summation_orders():
    from hifuku.precision import QUARTET_X_STAR, quartet_scale_constant_error
    rng = np.random.default_rng(1013)
    n, edges = 4096, 60
    logs_a, logs_b = [], []
    for _anchor in range(6):
        central = rng.exponential(0.05, n) * (rng.random(n) < 0.8)
        pendant = rng.exponential(0.3, n)
        s_a, c_a = np.sum(central + pendant) / n, np.sum(central) / n
        s_b, c_b = _sequential_sum(central + pendant) / n, _sequential_sum(central) / n
        logs_a.append(math.log(s_a / c_a))
        logs_b.append(math.log(s_b / c_b))
    k_a = QUARTET_X_STAR * math.exp(math.fsum(logs_a) / len(logs_a))
    k_b = QUARTET_X_STAR * math.exp(_sequential_sum(logs_b) / len(logs_b))
    bound = quartet_scale_constant_error([(n, edges)] * 6, "float64", k_a)
    assert abs(k_a - k_b) <= 0.5 * bound * k_a


def test_the_mean_length_bounds_cover_two_summation_orders():
    from hifuku.precision import (quartet_mean_central_length_error,
                                  quartet_mean_total_length_error)
    rng = np.random.default_rng(1014)
    n, edges = 16384, 80
    central = rng.exponential(0.05, n)
    pendant = rng.exponential(0.3, n)
    s_a, s_b = np.sum(central + pendant) / n, _sequential_sum(central + pendant) / n
    c_a, c_b = np.sum(central) / n, _sequential_sum(central) / n
    s_bound = quartet_mean_total_length_error(n, edges, "float64")
    c_bound = quartet_mean_central_length_error(n, edges, "float64")
    assert abs(s_a - s_b) <= 0.5 * s_bound * s_a
    assert abs(c_a - c_b) <= 0.5 * c_bound * c_a
    assert 0.0 < c_bound <= s_bound < quartet_mean_total_length_error(2 * n, edges, "float64")


def test_the_quality_bound_is_positive_and_grows_with_the_sample_and_k():
    from hifuku.precision import quartet_quality_error
    small = quartet_quality_error(1000, "float64", 0.05, 0.3, 97, 0.0)
    large = quartet_quality_error(16384, "float64", 0.05, 0.3, 97, 0.0)
    with_k = quartet_quality_error(16384, "float64", 0.05, 0.3, 97, 1e-12)
    assert 0.0 < small < large < with_k < 1e-6
    assert quartet_quality_error(16384, "float64", 0.05, 0.0, 97, 0.0) == 0.0


def test_the_quality_bound_covers_two_summation_orders():
    from hifuku.metric import quartet as qm
    from hifuku.precision import quartet_quality_error
    p = _seeded_pair()
    n = p["quartets"].shape[0]
    div = np.empty(n)
    qm._divergences_kernel(p["top1"], p["x1"], p["top2"], p["x2"], div)
    shape_a, shape_b = float(qm._serial_mean(div)), _sequential_sum(div) / n
    base_a = qm.unrelated_baseline(p["x1"], p["x2"])
    u1, w1 = np.unique(p["x1"], return_counts=True)
    u2, w2 = np.unique(p["x2"], return_counts=True)
    o1, b1 = qm._baseline_distribution(u1[::-1].copy())
    o2, b2 = qm._baseline_distribution(u2[::-1].copy())
    base_b = qm._baseline_kernel(o1, b1, w1[::-1].astype(float), o2, b2,
                                 w2[::-1].astype(float)) / float(n * n)
    q_a, q_b = 1.0 - shape_a / base_a, 1.0 - shape_b / base_b
    bound = quartet_quality_error(n, "float64", shape_a, base_a, p["edges"], 0.0)
    assert 0.0 < q_a < 1.0
    assert abs(q_a - q_b) <= 0.5 * bound


def _reordered_floor(p, bins):
    """The floor of the seeded pair with its sums in other orders.

    The groups, H and M are those of the floor.  The trace is formed as
    Delta' (M1 Delta) and added by math.fsum, the sum of V_quartet and the
    rows of E0 run backward, and E0 adds its values in reversed order.  The
    Cantelli step takes one square root of (1 - delta)/delta V / E0^2.  So
    the rounding changes, and each quartet keeps its group, which is the
    condition of the bound.
    """
    from hifuku.constants import QUARTET_QUALITY_DELTA
    from hifuku.metric import quartet as qm
    f = qm._floor_parts(p["quartets"], p["n_taxa"], p["top1"], p["x1"], p["top2"], p["x2"])
    scale_1, scale_2 = f.scales()
    m_1, g_1 = qm._pair_gram(f.pair_index, f.n_pairs, f.top1, f.x1, scale_1, bins, f.values1)
    m_2, g_2 = qm._pair_gram(f.pair_index, f.n_pairs, f.top2, f.x2, scale_2, bins, f.values2)
    contrast = qm._group_contrast(g_1, g_2)
    trace = math.fsum(((contrast.T @ (m_1 @ contrast)) * m_2).ravel())
    v_pair = 9.0 / 8.0 * trace / (f.m * (f.m - 3))

    def v_quartet(w_rows, d_rows, w_cols, d_cols):
        first, second = qm._row_moments_kernel(d_rows[0], d_rows[1], d_cols[0], d_cols[1],
                                               w_cols.astype(float))
        return _sequential_sum(w_rows * np.maximum(second - first * first, 0.0)) / (f.n * f.n)

    v_q = max(v_quartet(f.w1, f.d1, f.w2, f.d2), v_quartet(f.w2, f.d2, f.w1, f.d1))
    u1, w1 = np.unique(p["x1"], return_counts=True)
    u2, w2 = np.unique(p["x2"], return_counts=True)
    o1, b1 = qm._baseline_distribution(u1[::-1].copy())
    o2, b2 = qm._baseline_distribution(u2[::-1].copy())
    base = qm._baseline_kernel(o1, b1, w1[::-1].astype(float), o2, b2,
                               w2[::-1].astype(float)) / float(f.n * f.n)
    ratio = (1.0 - QUARTET_QUALITY_DELTA) / QUARTET_QUALITY_DELTA
    return math.sqrt(ratio * (v_pair + v_q) / (base * base))


@pytest.mark.parametrize("bins", [2048, 8])
def test_the_floor_bound_covers_two_summation_orders(bins):
    """At 2048 groups each distinct length is one group; at 8 the floor
    groups the lengths by quantiles."""
    from hifuku.metric import quartet as qm
    from hifuku.precision import quartet_floor_error
    p = _seeded_pair()
    base = qm.unrelated_baseline(p["x1"], p["x2"])
    args = (p["quartets"], p["n_taxa"], p["top1"], p["x1"], p["top2"], p["x2"])
    floor_a = qm.quality_floor(*args, base, bins=bins)
    floor_b = _reordered_floor(p, bins)
    bound = quartet_floor_error(*args, base, "float64", p["edges"], 0.0, bins)
    assert 0.0 < bound < 1e-3 * floor_a
    assert floor_a != floor_b
    assert abs(floor_a - floor_b) <= 0.5 * bound


def test_the_floor_bound_grows_with_the_path_and_k():
    from hifuku.metric import quartet as qm
    from hifuku.precision import quartet_floor_error
    p = _seeded_pair()
    base = qm.unrelated_baseline(p["x1"], p["x2"])
    args = (p["quartets"], p["n_taxa"], p["top1"], p["x1"], p["top2"], p["x2"], base,
            "float64")
    short = quartet_floor_error(*args, p["edges"], 0.0, 2048)
    long_ = quartet_floor_error(*args, 4 * p["edges"], 0.0, 2048)
    with_k = quartet_floor_error(*args, 4 * p["edges"], 1e-12, 2048)
    assert 0.0 < short < long_ < with_k
    assert math.isfinite(with_k)


@pytest.mark.parametrize("bins", [2048, 8])
def test_the_length_groups_are_the_groups_of_the_floor(bins):
    from hifuku.metric import quartet as qm
    p = _seeded_pair()
    labels = qm.length_groups(p["top1"], p["x1"], bins)
    resolved = p["top1"] >= 0
    assert labels.shape == p["x1"].shape
    assert np.all(labels[~resolved] == -1)
    group, lengths = qm._length_groups(p["x1"], resolved, bins)
    assert np.array_equal(labels[resolved], group)
    assert labels.max() < min(bins, lengths.shape[0])
