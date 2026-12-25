"""The bounds of the WGSL engine's chart placement."""


import math

import numpy as np
import pytest

# z_squared_tolerance of the float32 and float64 kinds, recorded before the
# float-float kind was added: (tree, kinds) -> bound.  Adding a kind must not
# move them.
_RECORDED = {
    ("r1", "float32", "float64"): 5.96047769092125e-08,
    ("r2", "float64", "float64"): 6.465114130275742e-15,
    ("r3", "float32", "float32"): 6.231586240279801e-07,
    ("random", "float32", "float64"): 9.444642600956379e-08,
    ("random", "float64", "float64"): 2.9146288338879594e-15,
}


@pytest.fixture(scope="module")
def chart_trees(three_gene_anchors):
    from hifuku.synthetic_trees import ordered_random_newick
    from hifuku.tree_io import read_tree
    s = three_gene_anchors
    labels = list(s["r1"].leaf_labels)
    random = read_tree(ordered_random_newick(labels, np.random.default_rng(4)), s["tt"],
                       from_string=True)
    return s, {"r1": s["r1"], "r2": s["r2"], "r3": s["r3"], "random": random}


def test_the_existing_kinds_keep_their_bounds(chart_trees):
    from hifuku.precision import z_squared_tolerance
    s, trees = chart_trees
    for (name, first, second), bound in _RECORDED.items():
        _z2, got = z_squared_tolerance(trees[name], s["triangle"], s["tt"], first, second)
        assert got == pytest.approx(bound, rel=1e-12), (name, first, second)


def test_float_float_lies_between_float32_and_float64():
    from hifuku.precision import coarser
    assert coarser("float-float", "float64") == "float-float"
    assert coarser("float32", "float-float") == "float32"


def test_a_float_float_reading_is_bounded_by_its_float32_inputs(chart_trees):
    # Both devices add the runs in float32 and read the anchors' lengths in
    # float32, which sets their bounds; float-float arithmetic does not recover
    # those digits, so its bound lies within a small fraction of float32's and
    # far above float64's.
    from hifuku.precision import z_squared_tolerance
    s, trees = chart_trees
    for tree in trees.values():
        _z, ff = z_squared_tolerance(tree, s["triangle"], s["tt"], "float-float", "float64")
        _z, f32 = z_squared_tolerance(tree, s["triangle"], s["tt"], "float32", "float64")
        _z, f64 = z_squared_tolerance(tree, s["triangle"], s["tt"], "float64", "float64")
        assert 1000 * f64 < ff < f32 * (1 + 1e-4)


def test_the_rsqrt_bound_is_far_below_float32_rounding():
    from hifuku.precision import ff_rsqrt_error
    assert ff_rsqrt_error() < 1e-12


def test_the_newton_step_count_meets_its_condition():
    # From the worst start the specification allows (inverseSqrt within 2 ULP),
    # one step fewer leaves an exact-arithmetic error of at least 2^-48 and the
    # chosen count brings it below.  A device whose inverseSqrt is more accurate
    # cannot show this, so the count is checked here.
    from hifuku.constants import FF_RSQRT_NEWTON_STEPS
    from hifuku.precision import FLOAT32_UNIT_ROUNDOFF as u
    # 2 ULP of a result near 1 is 4u, and the start lies within 2 ULP.
    e = (1 + 4 * u * math.sqrt(2)) * (1 + u * (1 + 4 * u)) - 1
    errors = [e]
    for _ in range(FF_RSQRT_NEWTON_STEPS):
        e = 1.5 * e * e + 0.5 * e ** 3
        errors.append(e)
    assert errors[-2] >= 2.0 ** -48 > errors[-1]
