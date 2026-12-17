"""Seals, task digests and the refusal of files this build does not read.

The stored example surveys have tests of their own in
``tests/test_example_data.py``.
"""
from __future__ import annotations

import pytest

from hifuku.survey_io import Survey


def test_a_schema_11_file_is_refused_with_the_commit_that_reads_it(schema11_record):
    """A file written before this build is not read, and the refusal says
    where it can be read."""
    with pytest.raises(ValueError, match="schema version 11.*08b855182747"):
        Survey.load(schema11_record)


def test_a_small_survey_file_verifies(synthetic_spec, framework, tmp_path):
    from tests.small_surveys import sealed_legs
    survey = sealed_legs(synthetic_spec, framework, tmp_path / "p.h5", 2)
    assert survey.verify() == []


def test_a_task_digest_changes_with_the_halt_rule_but_not_with_tau_or_the_budget():
    """The halt rule decides what a survey looks for; tau and the budget only
    how long it runs, which the record holds as outcomes."""
    from hifuku.digest import task_digest
    from hifuku.params import DIGESTED_FIELDS, ArchiveParams
    common = dict(framework_digest="f",
                  anchors=[("a", "1"), ("b", "2"), ("c", "3")],
                  gene=("g", "4"), model="lg", metric_w=0.5,
                  digested=DIGESTED_FIELDS)
    d0 = task_digest(params=ArchiveParams(), **common)
    d1 = task_digest(params=ArchiveParams(qd_tau=0.2), **common)
    d2 = task_digest(params=ArchiveParams(n_iters=123456), **common)
    d3 = task_digest(params=ArchiveParams(halt_rule="rate"), **common)
    assert d0 == d1 == d2
    assert d3 != d0
