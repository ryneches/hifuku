"""Every existing survey record verifies against the seal it was written with.

The task digest of a record hashes the parameter names of the record's own
schema.  These tests hold the records on disk to that: the schema-11 fixture,
every file of the synthetic move-mix run, and one file of each gene of the
NCLDV move-mix run.  The run data is only read here.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hifuku.survey_io import Survey

DATA = Path(__file__).parent / "data"
RUNS = Path(__file__).parents[1] / "datasets" / "move-mix"

#: The synthetic run.  It is small, so every file of it is checked.
SYNTHETIC = "explore-20261102T060226Z"

#: The NCLDV run.  It holds sixty files, so one file of each gene is checked.
NCLDV = "explore-20261102T065035Z"
NCLDV_FILES = ("capsid-polinto__m1-s0.h5", "vltf3__m1-s0.h5",
               "primase__m1-s0.h5", "rnapol2__m1-s0.h5")


def _verified(path: Path) -> list:
    return Survey.load(path).verify()


def test_the_schema_11_fixture_still_verifies():
    assert _verified(DATA / "schema11_record.h5") == []


def test_every_synthetic_move_mix_file_still_verifies():
    files = sorted((RUNS / SYNTHETIC).glob("*.h5"))
    if not files:
        pytest.skip(f"{SYNTHETIC} is not present on this machine")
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
    from hifuku.params import DIGESTED_FIELDS_V13, ArchiveParams
    common = dict(framework_digest="f",
                  anchors=[("a", "1"), ("b", "2"), ("c", "3")],
                  gene=("g", "4"), model="lg", metric_w=0.5,
                  digested=DIGESTED_FIELDS_V13)
    d0 = task_digest(params=ArchiveParams(), **common)
    d1 = task_digest(params=ArchiveParams(qd_tau=0.2), **common)
    d2 = task_digest(params=ArchiveParams(halt_rule="rate"), **common)
    assert len({d0, d1, d2}) == 3


def test_a_schema_12_digest_hashes_the_names_it_was_sealed_with():
    """A rate-rule parameter enters a schema-12 digest under its stored name."""
    from hifuku.digest import task_digest
    from hifuku.params import DIGESTED_FIELDS_V12, ArchiveParams
    common = dict(framework_digest="f",
                  anchors=[("a", "1"), ("b", "2"), ("c", "3")],
                  gene=("g", "4"), model="lg", metric_w=0.5,
                  digested=DIGESTED_FIELDS_V12)
    d0 = task_digest(params=ArchiveParams(halt_rule="rate"), **common)
    d1 = task_digest(params=ArchiveParams(halt_rule="rate", rate_window=7),
                     **common)
    assert d0 != d1
