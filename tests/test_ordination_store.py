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


import numpy as np
import pytest

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.ordination import distances, faithfulness, mds
from hifuku.survey_io import Ordination, Survey, SurveyRun

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.scheduling import shared_object  # noqa: E402

pytestmark = pytest.mark.skipif(not (_SYNTH / "geneA.fasta").exists(),
                                reason="synthetic dataset absent")


def _spec():
    pool = {g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")}
    return FrameworkSpec(alignments=pool, charts=[("A", "B", "C")],
                         model="jc69", w=0.5, min_occupancy=0.0,
                         metric="branch_score")


def _batch(genes=("A", "B"), spec=None):
    return Batch(framework=spec or _spec(), label="one",
                 work=[WorkSpec(chart=0, genes=list(genes))],
                 params={"cell": 0.2, "n_iters": 1500, "seed": 0,
                         "logl_margin": 12.0, "halt": False},
                 gpu_params={})


def _survey(genes=("A", "B")):
    spec = _spec()
    return Survey.run(_batch(genes, spec), Framework.build(spec), device="cpu")


@pytest.fixture
def survey(tmp_path_factory):
    """A survey of genes A and B, run once per suite run.  Each test gets its
    own copy, so an ordination that one test adds does not reach another."""
    return shared_object(tmp_path_factory, "test_ordination_store-survey", _survey)


# ---- the collection --------------------------------------------------------

def test_a_fresh_survey_has_no_ordinations(survey):
    """Running none is a normal result, not an error."""
    assert survey.ordinations == []


def test_an_ordination_can_be_added_and_looked_up(survey):
    s = survey
    X = mds(distances(s), dim=2)
    s.add_ordination(X, label="classical", method="mds")
    assert len(s.ordinations) == 1
    assert s.ordination("classical").method == "mds"


def test_a_missing_label_raises(survey):
    with pytest.raises(KeyError, match="nope"):
        survey.ordination("nope")


def test_the_added_ordination_records_the_cloud_it_came_from(survey):
    s = survey
    X = mds(distances(s), dim=2)
    o = s.add_ordination(X, label="a", method="mds")
    assert isinstance(o, Ordination)
    assert o.n_points == s.cloud().n_points
    assert o.cloud == s.cloud().label
    assert o.cloud_digest


def test_an_embedding_of_the_wrong_length_is_refused(survey):
    s = survey
    with pytest.raises(ValueError, match="rows"):
        s.add_ordination(np.zeros((3, 2)), label="a", method="mds")


# ---- the round trip --------------------------------------------------------

def test_two_ordinations_survive_a_round_trip(survey, tmp_path):
    s = survey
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


def test_a_survey_with_no_ordinations_survives_a_round_trip(survey, tmp_path):
    s = survey
    out = tmp_path / "s.h5"
    s.save(out)
    assert Survey.load(out).ordinations == []


def test_the_faithfulness_of_an_ordination_survives(survey, tmp_path):
    s = survey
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


def test_an_ordination_without_faithfulness_survives(survey, tmp_path):
    s = survey
    s.add_ordination(mds(distances(s), dim=2), label="bare", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)
    assert Survey.load(out).ordination("bare").faithfulness is None


# ---- the version -----------------------------------------------------------

def test_save_writes_the_current_version(survey, tmp_path):
    """A writer stamps the version it writes, and reads it back.

    Named for the claim rather than for the number, so that a version bump
    changes one constant instead of a test name that then lies.
    """
    import h5py
    from hifuku.survey_io import _SCHEMA_VERSION
    s = survey
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r") as f:
        assert int(f.attrs["schema_version"]) == _SCHEMA_VERSION


def test_a_file_holding_no_ordinations_loads(survey, tmp_path):
    """Running none is a normal result, so the group may be empty."""
    import h5py
    s = survey
    out = tmp_path / "bare.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        del f["ordinations"]

    back = Survey.load(out)
    assert back.ordinations == []
    assert {rec.gene for _run, rec in back.records()} == {"A", "B"}


def test_an_earlier_version_is_refused_by_number(survey, tmp_path):
    """A file written before the framework existed cannot be read as one."""
    import h5py
    s = survey
    out = tmp_path / "v2.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        f.attrs["schema_version"] = 2
    with pytest.raises(ValueError, match="schema version 2"):
        Survey.load(out)


def test_an_unknown_version_still_raises(survey, tmp_path):
    import h5py
    s = survey
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        f.attrs["schema_version"] = 99
    with pytest.raises(ValueError, match="schema version 99"):
        Survey.load(out)


# ---- row alignment ---------------------------------------------------------

def test_an_ordination_stored_against_a_different_cloud_raises(survey, tmp_path):
    """Rows must not be read against points they do not describe."""
    import h5py
    s = survey
    s.add_ordination(mds(distances(s), dim=2), label="classical", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)

    # Rewrite the digest to something the cloud cannot produce.
    with h5py.File(out, "r+") as f:
        label = list(f["clouds"])[0]
        f[f"clouds/{label}"].attrs["cloud_digest"] = "0" * 64

    back = Survey.load(out)                       # the file still opens
    with pytest.raises(ValueError, match="points have moved"):
        back.ordination_matrix("classical")


def test_an_ordination_naming_a_cloud_that_is_gone_raises(survey, tmp_path):
    import h5py
    s = survey
    s.add_ordination(mds(distances(s), dim=2), label="classical", method="mds")
    out = tmp_path / "s.h5"
    s.save(out)
    with h5py.File(out, "r+") as f:
        del f["clouds"][list(f["clouds"])[0]]
    with pytest.raises(ValueError, match="does not hold"):
        Survey.load(out).ordination_matrix("classical")


@pytest.mark.milestone
def test_the_digest_is_stable_for_one_survey(survey):
    """It covers which niches were filled, not what landed in them.  A digest
    that changed between two reads would also fail the round-trip tests."""
    s = survey
    assert s.cloud().cloud_digest == s.cloud().cloud_digest


def test_two_runs_of_one_batch_give_different_clouds():
    """A cloud is a set of runs, so two runs are two clouds.

    This is the case that used to collide. Two runs of one batch fill the same
    niches with different trees, and an embedding built over one of them does
    not describe the other.
    """
    assert _survey().cloud().cloud_digest != _survey().cloud().cloud_digest


def test_the_cloud_grows_when_a_chart_is_added():
    one = _survey()
    spec = FrameworkSpec(
        alignments={g: str(_SYNTH / f"gene{g}.fasta") for g in ("A", "B", "C")},
        charts=[("A", "B", "C"), ("B", "C", "A")],
        model="jc69", w=0.5, min_occupancy=0.0, metric="branch_score")
    batch = Batch(framework=spec, label="two",
                  work=[WorkSpec(chart=0, genes=["A", "B"]),
                        WorkSpec(chart=1, genes=["C"])],
                  params={"cell": 0.2, "n_iters": 1500, "seed": 0,
                          "logl_margin": 12.0, "halt": False},
                  gpu_params={})
    two = Survey.run(batch, Framework.build(spec), device="cpu")
    assert one.cloud().cloud_digest != two.cloud().cloud_digest
    assert two.cloud().n_points > one.cloud().n_points
