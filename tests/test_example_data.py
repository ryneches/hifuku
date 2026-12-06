"""The example data distributed with hifuku: intact, and read and written by
this commit.

The example data are stored surveys, not part of hifuku itself: the synthetic
three-gene survey in ``datasets/reference-surveys/``, and the NCLDV surveys in
``surveys/move-mix/`` and ``surveys/ncldv-ordination/`` when a machine holds
them.  They take more than a few minutes to make again, so these tests run only
with ``pytest --datasets``, in CI and before a release is tagged.  The default
suite tests the same behavior on small surveys that it makes itself
(``tests/small_surveys.py``).

For each file, the tests check that every record still matches its seal, and
that this commit reads the file and writes it to a new file that reads back
with the same runs, records and contents.  They also check that the analysis
functions read the synthetic survey, and that its stored legs replay.  A file
that a machine does not hold is skipped; the synthetic files are in the
repository, so they are always tested.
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

SURVEYS = Path(__file__).parents[1] / "surveys"

#: The NCLDV move-mix survey holds a hundred files, so one file of each gene is
#: checked.  The ordination survey holds a chart file per chart and the
#: ordination file; one chart file and the ordination file are checked.
NCLDV_FILES = tuple(
    SURVEYS / "move-mix" / "explore-20261124T041851Z" / name
    for name in ("capsid-polinto__m1-s0.h5", "vltf3__m1-s0.h5",
                 "primase__m1-s0.h5", "rnapol2__m1-s0.h5")
) + tuple(
    SURVEYS / "ncldv-ordination" / "20261127T075548Z" / name
    for name in ("chart0.h5", "ncldv_ordination.h5"))

#: Every example file: the synthetic ones by name, so that a missing one fails.
EXAMPLE_FILES = tuple(sorted(SYNTHETIC.glob("*.h5"))) + NCLDV_FILES


def _id(path: Path) -> str:
    return f"{path.parent.name}/{path.name}"


def _present(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{_id(path)} is not present on this machine")
    return path


def _copied(name, tmp_path):
    """A copy of a synthetic file, opened.  The original is never written."""
    source = SYNTHETIC / name
    path = tmp_path / source.name
    shutil.copy(source, path)
    return Survey.load(path)


def _records(survey) -> dict:
    """Each record's seal, by the id of its run, its gene and its chart."""
    return {(run.run_id, record.gene, record.chart): record.seal
            for run in survey.runs for record in run.surveys}


# ---- integrity -----------------------------------------------------------------

ROOT = Path(__file__).parents[1]

#: The READMEs beside the inputs of the example surveys, which hold their
#: manifests.
MANIFEST_READMES = (ROOT / "datasets" / "synthetic_2d" / "README.md",
                    ROOT / "datasets" / "ncldv_markers" / "README.md")


def _segments(stem: str, tokens) -> list:
    """Run labels from segment tokens: ``L1-L<k>`` is ``<stem>-L1`` to
    ``<stem>-L<k>``, and any other token ``t`` is ``<stem>-t``."""
    labels = []
    for token in tokens:
        if token.startswith("L1-L"):
            labels += [f"{stem}-L{k}" for k in range(1, int(token[4:]) + 1)]
        else:
            labels.append(f"{stem}-{token}")
    return labels


def _manifests() -> dict:
    """Every manifest: for each folder, by its path from the repository root,
    each file's path in it and its runs, as {label: set of genes}.

    A ``manifest-segments`` line is a file, its one gene and its segment
    tokens; a ``manifest-runs`` line is a file and its runs as
    ``label:gene,gene``.
    """
    out = {}
    for readme in MANIFEST_READMES:
        text = readme.read_text(encoding="utf-8")
        for kind in ("manifest-segments", "manifest-runs"):
            for part in text.split(f"```{kind} ")[1:]:
                head, block = part.split("\n", 1)
                block = block.split("```", 1)[0]
                files = {}
                for line in block.strip().splitlines():
                    name, *fields = line.split()
                    if kind == "manifest-segments":
                        gene, *tokens = fields
                        stem = Path(name).stem
                        files[name] = {label: {gene} for label in _segments(stem, tokens)}
                    else:
                        files[name] = {label: set(genes.split(","))
                                       for label, genes in (f.rsplit(":", 1) for f in fields)}
                out[head.strip()] = files
    return out


def _holdings(path: Path) -> dict:
    """The runs of a survey file, as {label: set of genes}."""
    survey = Survey.load(path, verify=False)
    return {run.label: {r.gene for r in run.surveys} for run in survey.runs}


def test_every_example_survey_has_a_manifest():
    assert {"datasets/reference-surveys/explore-20261120T063308Z",
            "surveys/move-mix/explore-20261124T041851Z",
            "surveys/ncldv-ordination"} <= set(_manifests())


@pytest.mark.parametrize("folder", sorted(_manifests()))
def test_an_example_survey_holds_what_its_manifest_lists(folder):
    """The folder holds exactly the files listed, and each file holds exactly
    the runs and genes listed.  The synthetic survey is in the repository; a
    survey under surveys/ is skipped where a machine does not hold it."""
    manifest = _manifests()[folder]
    root = ROOT / folder
    if not root.exists():
        if folder.startswith("surveys/"):
            pytest.skip(f"{folder} is not present on this machine")
        pytest.fail(f"{folder} is missing")
    assert sorted(str(p.relative_to(root)) for p in root.rglob("*.h5")) == sorted(manifest)
    for name, runs in manifest.items():
        assert _holdings(root / name) == runs, name


@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=_id)
def test_every_record_matches_its_seal(path):
    assert Survey.load(_present(path)).verify() == []


# ---- read and write -------------------------------------------------------------

@pytest.mark.parametrize("path", EXAMPLE_FILES, ids=_id)
def test_a_file_is_written_again_with_the_same_contents(path, tmp_path):
    survey = Survey.load(_present(path))
    out = tmp_path / path.name
    survey.save(out)
    again = Survey.load(out)
    assert again.verify() == []
    assert [r.run_id for r in again.runs] == [r.run_id for r in survey.runs]
    assert _records(again) == _records(survey)
    assert again.index().equals(survey.index())
    assert len(again.clouds) == len(survey.clouds)
    assert len(again.ordinations) == len(survey.ordinations)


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
