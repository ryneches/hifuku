"""Seals, task digests and the refusal of files this build does not read.

The stored example surveys have tests of their own in
``tests/test_example_data.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from hifuku.survey_io import Survey

DATA = Path(__file__).parent / "data"


def test_a_schema_11_file_is_refused_with_the_commit_that_reads_it():
    """A file written before this build is not read, and the refusal says
    where it can be read."""
    with pytest.raises(ValueError, match="schema version 11.*08b855182747"):
        Survey.load(DATA / "schema11_record.h5")


def test_a_small_survey_file_verifies(synthetic_spec, framework, tmp_path):
    from tests.small_surveys import sealed_legs
    survey = sealed_legs(synthetic_spec, framework, tmp_path / "p.h5", 2)
    assert survey.verify() == []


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
