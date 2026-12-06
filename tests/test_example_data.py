"""The example data distributed with hifuku: intact, and read and written by
this commit.

The example data are stored surveys, not part of hifuku itself: the synthetic
three-gene survey in ``datasets/reference-surveys/`` and the NCLDV surveys in
``surveys/move-mix/`` when a machine holds them.  They take more than a few
minutes to make again, so these tests run only with ``pytest --datasets``, in
CI and before a release is tagged.  The default suite tests the same behavior
on small surveys that it makes itself (``tests/small_surveys.py``).

The tests check that every record still matches its seal, that this commit
reads each file and writes it to a new file that reads back with the same
records, that the analysis functions read the surveys, and that a stored leg
replays.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from hifuku import analysis
from hifuku.replay import replay_record
from hifuku.survey_io import Survey

pytestmark = pytest.mark.datasets

try:
    from numba import cuda
    _CUDA_OK = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA_OK = False

#: The synthetic survey, which the repository holds.  Its records are of
#: schema 15 and store the retired fields ``legacy_qd_halt`` and
#: ``legacy_binning`` as False.  It is small, so every file of it is checked.
SYNTHETIC = (Path(__file__).parents[1] / "datasets" / "reference-surveys"
             / "explore-20261120T063308Z")

#: The NCLDV survey.  It holds sixty files, so one file of each gene is checked.
RUNS = Path(__file__).parents[1] / "surveys" / "move-mix"
NCLDV = "explore-20261124T041851Z"
NCLDV_FILES = ("capsid-polinto__m1-s0.h5", "vltf3__m1-s0.h5",
               "primase__m1-s0.h5", "rnapol2__m1-s0.h5")


def _copied(name, tmp_path):
    """A copy of a synthetic file, opened.  The original is never written."""
    source = SYNTHETIC / name
    path = tmp_path / source.name
    shutil.copy(source, path)
    return Survey.load(path)


def _seals(survey) -> dict:
    return {(run.label, record.gene, record.chart): record.seal
            for run in survey.runs for record in run.surveys}


# ---- integrity -----------------------------------------------------------------

def test_every_synthetic_file_verifies():
    files = sorted(SYNTHETIC.glob("*.h5"))
    assert files, f"{SYNTHETIC} holds no survey files"
    for f in files:
        assert Survey.load(f).verify() == [], f.name


@pytest.mark.parametrize("name", NCLDV_FILES)
def test_one_ncldv_file_of_each_gene_verifies(name):
    path = RUNS / NCLDV / name
    if not path.exists():
        pytest.skip(f"{NCLDV}/{name} is not present on this machine")
    assert Survey.load(path).verify() == []


# ---- read and write -------------------------------------------------------------

def test_every_synthetic_file_is_written_again_with_the_same_records(tmp_path):
    for f in sorted(SYNTHETIC.glob("*.h5")):
        survey = Survey.load(f)
        out = tmp_path / f.name
        survey.save(out)
        again = Survey.load(out)
        assert again.verify() == [], f.name
        assert _seals(again) == _seals(survey), f.name


def test_the_analysis_functions_read_files_directories_globs_and_mixtures():
    files = sorted(SYNTHETIC.glob("*.h5"))
    by_dir = analysis.load(SYNTHETIC)
    by_glob = analysis.load(str(SYNTHETIC / "*m0*.h5"))
    mixed = analysis.load(files[0], str(SYNTHETIC / "*m1*.h5"))
    assert set(by_dir) == set(files)
    assert all("m0" in p.name for p in by_glob)
    assert files[0] in mixed and len(mixed) > 1


def test_a_stored_run_chain_follows_parent_links():
    survey = analysis.load(sorted(SYNTHETIC.glob("*.h5"))[0]).popitem()[1]
    chain = analysis.run_chain(survey)
    assert len(chain) > 1
    for parent, child in zip(chain, chain[1:]):
        assert child.surveys[0].parent == parent.run_id


def test_a_stored_qd_history_rises():
    survey = analysis.load(sorted(SYNTHETIC.glob("*.h5"))[0]).popitem()[1]
    _v, q, beta = analysis.qd_history(survey)
    assert np.all(np.diff(q) >= -1e-9)
    assert np.isnan(beta[0])


# ---- replay -----------------------------------------------------------------------

#: The CUDA records of SYNTHETIC were made by a peel that multiplied each node's
#: partials by a float32 reciprocal of the largest one.  The CUDA walk's peel
#: rescales by a power of two, so those records do not replay bit for bit until
#: the survey is made again.  Only the replay's comparison may fail: an error
#: while the file loads or the replay runs is a failure of its own.
_REMAKE = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="the synthetic example survey was made before the CUDA walk rescaled "
           "by a power of two; it is to be made again")


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
@_REMAKE
def test_a_record_that_stores_the_retired_fields_replays(tmp_path):
    survey = _copied("geneB__m0-s0.h5", tmp_path)
    run = survey.run_by_label("geneB__m0-s0-L1")
    record = run.surveys[0]
    assert record.params["legacy_qd_halt"] is False
    assert record.gpu_params["legacy_binning"] is False
    # The segment ends before the QD-score rule can halt, so the driver warns.
    with pytest.warns(RuntimeWarning):
        replayed = replay_record(survey, run.label, record.gene)
    assert replayed.matches


@pytest.mark.skipif(not _CUDA_OK, reason="CUDA required")
@_REMAKE
def test_a_record_that_halted_replays_its_halt(tmp_path):
    """The QD-score rule stops the replay at the checkpoint the record states."""
    survey = _copied("geneB__m0-s0.h5", tmp_path)
    run = survey.run_by_label("geneB__m0-s0-L6")
    record = run.surveys[0]
    assert record.converged
    assert replay_record(survey, run.label, record.gene).matches
