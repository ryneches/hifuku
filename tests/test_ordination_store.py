"""Tests for storing ordinations in the survey file.

An ordination is expensive and its inputs are easy to lose.  Keeping it in the
survey file means a figure can be redrawn without recomputing a multi-minute
embedding, and without the reader tracking a seed by hand.

The rows of an embedding line up with ``Survey.cloud()`` by position and nothing
else.  A survey that gains a chart and is saved again would silently misalign a
stored embedding against the cloud it came from, so the file records how many
points it had and a digest of their identities.  A mismatch raises rather than
returning a wrong figure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hifuku.ordination import distances, faithfulness, mds
from hifuku.survey_io import (
    ChartSpec,
    Ordination,
    Survey,
    SurveyPlan,
    SurveyRun,
)

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _plan(genes=("A", "B")):
    pool = {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}
    return SurveyPlan(
        sequence_alignments=pool,
        charts=[ChartSpec(anchors=("A", "B", "C"), genes=list(genes))],
        model="jc69",
        params={"cell": 0.2, "n_iters": 1500, "seed": 0, "logl_margin": 12.0,
                "converge": False})


@pytest.fixture(scope="module")
def survey():
    return Survey.run(_plan(), device="cpu")


# ---- the collection --------------------------------------------------------

def test_a_fresh_survey_has_no_ordinations(survey):
    """Running none is a normal result, not an error."""
    assert survey.ordinations == []


def test_an_ordination_can_be_added_and_looked_up(survey):
    s = Survey.run(_plan(), device="cpu")
    X = mds(distances(s), dim=2)
    s.add_ordination(X, label="classical", method="mds")
    assert len(s.ordinations) == 1
    assert s.ordination("classical").method == "mds"


def test_a_missing_label_raises(survey):
    with pytest.raises(KeyError, match="nope"):
        survey.ordination("nope")


def test_the_added_ordination_records_the_cloud_it_came_from():
    s = Survey.run(_plan(), device="cpu")
    X = mds(distances(s), dim=2)
    o = s.add_ordination(X, label="a", method="mds")
    assert isinstance(o, Ordination)
    assert o.n_points == len(s.cloud())
    assert o.cloud_digest


def test_an_embedding_of_the_wrong_length_is_refused():
    s = Survey.run(_plan(), device="cpu")
    with pytest.raises(ValueError, match="rows"):
        s.add_ordination(np.zeros((3, 2)), label="a", method="mds")


# ---- the round trip --------------------------------------------------------

def test_two_ordinations_survive_a_round_trip(tmp_path):
    s = Survey.run(_plan(), device="cpu")
    D = distances(s)
    s.add_ordination(mds(D, dim=2), label="classical", method="mds",
                     params={"dim": 2})
    s.add_ordination(mds(D, dim=2) * 2.0, label="scaled", method="mds",
                     params={"dim": 2, "scale": 2.0})
    out = tmp_path / "s.h5"
    s.save(out)

    back = Survey.load(out)
    assert [o.label for o in back.ordinations] == ["classical", "scaled"]
    assert back.ordination("scaled").params["scale"] == 2.0
    assert np.allclose(back.ordination("classical").X,
                       s.ordination("classical").X)


def test_a_survey_with_no_ordinations_survives_a_round_trip(tmp_path):
    s = Survey.run(_plan(), device="cpu")
    out = tmp_path / "s.h5"
    s.save(out)
    assert Survey.load(out).ordinations == []


def test_the_faithfulness_of_an_ordination_survives(tmp_path):
    s = Survey.run(_plan(), device="cpu")
    D = distances(s)
    X = mds(D, dim=2)
    # The neighborhood size is scaled to how many elites the survey found, which
    # is incidental here.  This checks that the score survives storage, not that
    # a search of this length covers a given number of niches.
    k = max(1, D.shape[0] // 3)
    s.add_ordination(X, label="classical", method="mds",
                     faithfulness=faithfulness(D, X, k=k))
    out = tmp_path / "s.h5"
    s.save(out)

    f = Survey.load(out).ordination("classical").faithfulness
    want = faithfulness(D, X, k=k)
    assert f.k == want.k
    assert f.trustworthiness == pytest.approx(want.trustworthiness)
    assert f.continuity == pytest.approx(want.continuity)
    assert f.ideal_rank == pytest.approx(want.ideal_rank)
    assert f.false_neighbor_rate == pytest.approx(want.false_neighbor_rate)
    assert np.allclose(f.neighbor_rank, want.neighbor_rank)


def test_an_ordination_without_faithfulness_survives(tmp_path):
    s = Survey.run(_plan(), device="cpu")
    s.add_ordination(mds(distances(s), dim=2), label="bare", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)
    assert Survey.load(out).ordination("bare").faithfulness is None


# ---- the version -----------------------------------------------------------

def test_save_writes_the_current_version(tmp_path):
    """A writer stamps the version it writes, and reads it back.

    Named for the claim rather than for the number, so that a version bump
    changes one constant instead of a test name that then lies.
    """
    import h5py
    from hifuku.survey_io import _SCHEMA_VERSION
    s = Survey.run(_plan(), device="cpu")
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION


def test_a_version_two_file_loads_with_an_empty_collection(tmp_path):
    """The cached files the notebooks read are v2; breaking them breaks the work."""
    import h5py
    s = Survey.run(_plan(), device="cpu")
    out = tmp_path / "v2.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        f.attrs["schema_version"] = 2
        del f["ordinations"]

    back = Survey.load(out)
    assert back.ordinations == []
    assert back.charts[0].genes == ["A", "B"]


def test_an_unknown_version_still_raises(tmp_path):
    import h5py
    s = Survey.run(_plan(), device="cpu")
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        f.attrs["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        Survey.load(out)


# ---- row alignment ---------------------------------------------------------

def test_an_ordination_stored_against_a_different_cloud_raises(tmp_path):
    """A survey that gains a chart must not return misaligned rows."""
    s = Survey.run(_plan(), device="cpu")
    s.add_ordination(mds(distances(s), dim=2), label="classical", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)

    # Rewrite the digest to something the cloud cannot produce.
    import h5py
    with h5py.File(out, "r+") as f:
        f["ordinations/0"].attrs["cloud_digest"] = "0" * 64

    with pytest.raises(ValueError, match="cloud"):
        Survey.load(out)


def test_a_point_count_that_does_not_match_raises(tmp_path):
    import h5py
    s = Survey.run(_plan(), device="cpu")
    s.add_ordination(mds(distances(s), dim=2), label="classical", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        f["ordinations/0"].attrs["n_points"] = 7
    with pytest.raises(ValueError, match="cloud"):
        Survey.load(out)


def test_the_digest_follows_the_cloud_identities_not_the_values():
    """Two runs of one plan give one digest, because the niches are the same."""
    a = Survey.run(_plan(), device="cpu")
    b = Survey.run(_plan(), device="cpu")
    assert a.cloud_digest() == b.cloud_digest()


def test_the_digest_changes_when_a_chart_is_added():
    one = Survey.run(_plan(), device="cpu")
    two = Survey.run(
        SurveyPlan(
            sequence_alignments={g: str(_SYNTH / f"gene{g}.fasta")
                                 for g in ("A", "B", "C")},
            charts=[ChartSpec(anchors=("A", "B", "C"), genes=["A", "B"]),
                    ChartSpec(anchors=("B", "C", "A"), genes=["C"])],
            model="jc69",
            params={"cell": 0.2, "n_iters": 1500, "seed": 0,
                    "logl_margin": 12.0, "converge": False}),
        device="cpu")
    assert one.cloud_digest() != two.cloud_digest()
