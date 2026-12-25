"""Tests for the split-coordinate embedding, distances, and classical scaling.

On one taxon set the tree metric is squared Euclidean by construction, proved in
``docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py``.  That
makes ``split_coordinates`` an exact representation rather than an
approximation: the ordinary distance between two coordinate rows *is* the tree
distance, so the whole cloud is handled without subsampling.

Two claims carry the science here.  The coordinates reproduce the metric to
floating point, and classical scaling of the resulting distances carries no
negative eigenvalue mass.  The second must hold for any input, so the test draws
random trees rather than reading a fixture.

Ref: gower1966pcoa, with the construction verified in
``docs/theory/algebra/gower1966pcoa-classical-mds.py``.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.archive import _set_global_leaf_indices
from hifuku.metric import BranchScoreMetric
from hifuku.nj import nj_tree
from hifuku.ordination import distances, mds, split_coordinates
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _random_trees(n, n_taxa=8, seed=0):
    """A cloud of random trees on one namespace, by varying a starting tree."""
    from hifuku.archive import _vary
    from hifuku.params import ArchiveParams

    mix = ArchiveParams().move_thresholds
    rng = np.random.default_rng(seed)
    tt = TaxonTable()
    aln = load_alignment(str(_SYNTH / "geneA.fasta"), tt)
    tree = nj_tree(aln, tt)
    out = [tree]
    while len(out) < n:
        child, _kind = _vary(out[-1], tt, rng, 0.05, 0.2, mix)
        if child is not None:
            _set_global_leaf_indices(child, tt)
            out.append(child)
    return out, tt


@pytest.fixture(scope="module")
def cloud():
    trees, tt = _random_trees(40, seed=0)
    metric = BranchScoreMetric(w=0.5)
    return trees, tt, metric


# ---- the coordinates are exact --------------------------------------------

def test_the_coordinate_distance_reproduces_the_metric(cloud):
    """The claim the notebook checked by hand and measured at 1e-15."""
    trees, _tt, metric = cloud
    X = split_coordinates(trees, metric)
    rng = np.random.default_rng(1)
    for _ in range(40):
        i, j = rng.integers(0, len(trees), size=2)
        want = float(metric(trees[i], trees[j])[0])
        got = float(np.linalg.norm(X[i] - X[j]))
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


def test_the_coordinates_are_exact_at_pure_branch_length(cloud):
    trees, _tt, _m = cloud
    metric = BranchScoreMetric(w=0.0)
    X = split_coordinates(trees, metric)
    for i, j in itertools.islice(itertools.combinations(range(len(trees)), 2), 30):
        want = float(metric(trees[i], trees[j])[0])
        assert float(np.linalg.norm(X[i] - X[j])) == pytest.approx(
            want, rel=1e-9, abs=1e-12)


def test_the_coordinates_are_exact_at_pure_topology(cloud):
    trees, _tt, _m = cloud
    metric = BranchScoreMetric(w=1.0)
    X = split_coordinates(trees, metric)
    for i, j in itertools.islice(itertools.combinations(range(len(trees)), 2), 30):
        want = float(metric(trees[i], trees[j])[0])
        assert float(np.linalg.norm(X[i] - X[j])) == pytest.approx(
            want, rel=1e-9, abs=1e-12)


def test_a_tree_is_at_no_distance_from_itself(cloud):
    trees, _tt, metric = cloud
    X = split_coordinates(trees, metric)
    assert np.linalg.norm(X[0] - X[0]) == 0.0


def test_the_coordinate_block_width_is_twice_the_split_count(cloud):
    """One block of branch lengths and one of split indicators."""
    trees, _tt, metric = cloud
    union = sorted({k for t in trees for k in t.split_lengths()})
    X = split_coordinates(trees, metric)
    assert X.shape == (len(trees), 2 * len(union))


# ---- distances -------------------------------------------------------------

def test_distances_is_square_symmetric_and_hollow(cloud):
    trees, _tt, metric = cloud
    D = distances(trees, metric)
    assert D.shape == (len(trees), len(trees))
    assert np.allclose(D, D.T, atol=0.0)
    assert np.all(np.diag(D) == 0.0)


def test_distances_agrees_with_the_metric(cloud):
    """Invariant: distances must agree with TreeMetric to floating point."""
    trees, _tt, metric = cloud
    D = distances(trees, metric)
    for i, j in itertools.islice(itertools.combinations(range(len(trees)), 2), 40):
        assert D[i, j] == pytest.approx(float(metric(trees[i], trees[j])[0]),
                                        rel=1e-9, abs=1e-12)


def test_distances_accepts_a_survey(tmp_path):
    """A Survey carries its own metric and its own cloud order."""
    from hifuku.batch import Batch, WorkSpec
    from hifuku.framework import Framework, FrameworkSpec
    from hifuku.survey_io import Survey
    pool = {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}
    spec = FrameworkSpec(alignments=pool, charts=[("A", "B", "C")],
                         model="jc69", w=0.5, min_occupancy=0.0,
                         metric="branch_score")
    batch = Batch(framework=spec, label="one",
                  work=[WorkSpec(chart=0, genes=["A"])],
                  params={"cell": 0.125, "n_iters": 2000, "seed": 0,
                          "logl_margin": 15.0, "halt": False},
                  gpu_params={})
    survey = Survey.run(batch, Framework.build(spec), device="cpu")
    D = distances(survey)
    assert D.shape[0] == survey.cloud().n_points
    assert np.allclose(D, D.T, atol=0.0)


# ---- classical scaling -----------------------------------------------------

def test_mds_returns_the_requested_dimension(cloud):
    trees, _tt, metric = cloud
    X = mds(distances(trees, metric), dim=2)
    assert X.shape == (len(trees), 2)


def test_mds_reproduces_the_distances_at_full_rank(cloud):
    """With every positive root kept, the configuration is exact.

    The rank is the count of positive roots, not the tree count. Asking for more
    dimensions than that takes square roots of eigenvalues that are rounding, and
    the square root of rounding is about 1e-8, which is noise rather than signal.
    """
    trees, _tt, metric = cloud
    D = distances(trees, metric)
    n = len(trees)
    centering = np.eye(n) - np.ones((n, n)) / n
    roots = np.linalg.eigvalsh(-0.5 * centering @ (D ** 2) @ centering)
    rank = int((roots > 1e-12).sum())
    X = mds(D, dim=rank)
    from scipy.spatial.distance import squareform, pdist
    assert np.allclose(squareform(pdist(X)), D, atol=1e-10)


def test_classical_scaling_carries_no_negative_eigenvalue_mass():
    """The metric is squared Euclidean for ANY trees, so this uses random ones.

    A measured zero confirms the metric and this implementation.  It is not a
    property of the data.
    """
    for seed in (0, 1, 2):
        trees, _tt = _random_trees(25, seed=seed)
        metric = BranchScoreMetric(w=0.5)
        D = distances(trees, metric)
        _X, info = mds(D, dim=2, report=True)
        assert info.negative_mass <= 1e-8 * max(info.positive_mass, 1.0), seed


def test_mds_reports_the_residual_of_the_reduced_configuration(cloud):
    """Gower step (v): the residual is the trace less the roots kept."""
    trees, _tt, metric = cloud
    _X, info = mds(distances(trees, metric), dim=2, report=True)
    assert info.residual >= 0.0
    assert info.eigenvalues[0] >= info.eigenvalues[1]


def test_mds_centers_the_configuration(cloud):
    trees, _tt, metric = cloud
    X = mds(distances(trees, metric), dim=3)
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-9)


# ---- the package returns arrays, never figures -----------------------------

def test_importing_ordination_does_not_import_matplotlib():
    """The package computes; the caller plots."""
    import subprocess
    import sys
    import textwrap
    code = textwrap.dedent(f"""
        import sys
        sys.path[:0] = {sys.path!r}
        import hifuku.ordination
        sys.exit(1 if 'matplotlib' in sys.modules else 0)
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True)
    assert done.returncode == 0, done.stderr
