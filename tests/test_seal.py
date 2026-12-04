"""Every existing survey record verifies against the seal it was written with.

These tests hold the records on disk to that: every file of the synthetic
move-mix run, and one file of each gene of the NCLDV move-mix run.  Both runs
are of schema 15, and their records store the retired parameter fields as
False.  The run data is only read here.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hifuku.survey_io import Survey

DATA = Path(__file__).parent / "data"
RUNS = Path(__file__).parents[1] / "surveys" / "move-mix"

#: The synthetic run, which the repository holds.  It is small, so every file
#: of it is checked.
SYNTHETIC = (Path(__file__).parents[1] / "datasets" / "reference-surveys"
             / "explore-20261120T063308Z")

#: The NCLDV run.  It holds sixty files, so one file of each gene is checked.
NCLDV = "explore-20261124T041851Z"
NCLDV_FILES = ("capsid-polinto__m1-s0.h5", "vltf3__m1-s0.h5",
               "primase__m1-s0.h5", "rnapol2__m1-s0.h5")


def _verified(path: Path) -> list:
    return Survey.load(path).verify()


def test_a_schema_11_file_is_refused_with_the_commit_that_reads_it():
    """A file written before this build is not read, and the refusal says
    where it can be read."""
    with pytest.raises(ValueError, match="schema version 11.*08b855182747"):
        Survey.load(DATA / "schema11_record.h5")


def test_every_synthetic_move_mix_file_still_verifies():
    files = sorted(SYNTHETIC.glob("*.h5"))
    assert files, f"{SYNTHETIC} holds no survey files"
    for f in files:
        assert _verified(f) == [], f.name


@pytest.mark.parametrize("name", NCLDV_FILES)
def test_one_ncldv_move_mix_file_of_each_gene_still_verifies(name):
    path = RUNS / NCLDV / name
    if not path.exists():
        pytest.skip(f"{NCLDV}/{name} is not present on this machine")
    assert _verified(path) == []


def test_a_task_digest_changes_with_the_halt_rule_and_tau():
    from hifuku.digest import task_digest
    from hifuku.params import DIGESTED_FIELDS, ArchiveParams
    common = dict(framework_digest="f",
                  anchors=[("a", "1"), ("b", "2"), ("c", "3")],
                  gene=("g", "4"), model="lg", metric_w=0.5,
                  digested=DIGESTED_FIELDS)
    d0 = task_digest(params=ArchiveParams(), **common)
    d1 = task_digest(params=ArchiveParams(qd_tau=0.2), **common)
    d2 = task_digest(params=ArchiveParams(halt_rule="rate"), **common)
    assert len({d0, d1, d2}) == 3
