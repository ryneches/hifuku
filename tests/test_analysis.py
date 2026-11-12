from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hifuku import analysis

RUN = Path(__file__).parents[1] / "datasets/move-mix/explore-20261102T060226Z"
needs_run = pytest.mark.skipif(not RUN.exists(), reason="run not present")


@needs_run
def test_load_takes_files_directories_globs_and_mixtures():
    files = sorted(RUN.glob("*.h5"))
    by_dir = analysis.load(RUN)
    by_glob = analysis.load(str(RUN / "*m0*.h5"))
    mixed = analysis.load(files[0], str(RUN / "*m1*.h5"))
    assert set(by_dir) == set(files)
    assert all("m0" in p.name for p in by_glob)
    assert files[0] in mixed and len(mixed) > 1


def test_load_refuses_a_path_that_matches_nothing(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.load(tmp_path / "missing.h5")


@needs_run
def test_run_chain_follows_parent_links_not_labels():
    survey = analysis.load(sorted(RUN.glob("*.h5"))[0]).popitem()[1]
    chain = analysis.run_chain(survey)
    assert len(chain) > 1
    for parent, child in zip(chain, chain[1:]):
        assert child.surveys[0].parent == parent.run_id


@needs_run
def test_qd_history_rises_and_beta_is_nan_where_undecided():
    survey = analysis.load(sorted(RUN.glob("*.h5"))[0]).popitem()[1]
    v, q, beta = analysis.qd_history(survey)
    assert np.all(np.diff(q) >= -1e-9)
    assert np.isnan(beta[0])


def test_the_hypsometric_curve_is_best_first():
    arch = SimpleNamespace(elites={(0, 0): SimpleNamespace(logL=-3.0),
                                   (0, 1): SimpleNamespace(logL=-1.0)})
    assert list(analysis.hypsometric_curve(arch)) == [-1.0, -3.0]


def test_explored_edge_traces_a_square_and_fills_its_hole():
    anchors = SimpleNamespace(P1=np.array([1.0, 0.0]), P2=np.array([0.0, 1.0]),
                              P3=np.array([0.0, 0.0]))
    elites = {(i, j): SimpleNamespace(logL=0.0)
              for i in range(3) for j in range(3) if (i, j) != (1, 1)}
    arch = SimpleNamespace(elites=elites, origin=0.0, cell=0.1)
    lines = analysis.explored_edge(arch, anchors)
    assert len(lines) == 1
    x, y = lines[0]
    # The outline runs along the cell edges of a 3 by 3 block, 0.3 wide.
    assert np.isclose(x.min(), 0.0) and np.isclose(x.max(), 0.3)
    assert np.isclose(y.min(), 0.0) and np.isclose(y.max(), 0.3)
    assert np.isclose(x[0], x[-1]) and np.isclose(y[0], y[-1])
    # The empty middle niche is filled, so no line passes near it.
    assert np.hypot(x - 0.15, y - 0.15).min() > 0.1
