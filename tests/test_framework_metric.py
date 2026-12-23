"""The metric choice of a framework, and what the digests do with it.

A framework written before the choice existed is a branch-score framework, and
its digests do not change.  A quartet framework digests its quartet parameters
too, so two frameworks that differ in any of them are two frameworks.
"""
import json
import math
from pathlib import Path

import h5py
import pytest

from hifuku.constants import (QUARTET_N, QUARTET_RHO, QUARTET_SALT,
                              QUARTET_X_STAR)
from hifuku.digest import framework_digest, task_digest
from hifuku.framework import Framework
from hifuku.metric import BranchScoreMetric, QuartetMetric
from hifuku.params import DIGESTED_FIELDS, ArchiveParams

STORED = (Path(__file__).resolve().parents[1] / "studies" / "schematic-toy"
          / "results_survey" / "20261217T065127Z" / "schematic.h5")


def _quartet(framework, **change):
    values = dict(metric="quartet", quartet_k=2.5, quartet_n=QUARTET_N,
                  quartet_salt=QUARTET_SALT, quartet_rho=QUARTET_RHO)
    values.update(change)
    for name, value in values.items():
        setattr(framework, name, value)
    return framework


def _roundtrip(framework, tmp_path):
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        framework.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        return Framework.read(f["framework"])


def test_a_stored_framework_opens_as_branch_score_with_its_digest():
    with h5py.File(STORED, "r") as f:
        framework = Framework.read(f["framework"])
        stored = f["framework"].attrs["digest"]
    assert framework.metric == "branch_score"
    assert framework.digest() == stored
    assert isinstance(framework.tree_metric(), BranchScoreMetric)


def test_stored_task_digests_are_unchanged():
    with h5py.File(STORED, "r") as f:
        framework = Framework.read(f["framework"])
        digest = framework.digest()
        checked = 0
        for run in f["runs"].values():
            for survey in run["surveys"].values():
                a = survey.attrs
                chart = framework.charts[int(a["chart"])]
                anchors = [(x, framework.alignment(x).alignment_sha256)
                           for x in chart.anchors]
                got = task_digest(
                    framework_digest=digest, anchors=anchors,
                    gene=(str(a["gene"]),
                          framework.alignment(str(a["gene"])).alignment_sha256),
                    model=framework.model, metric_w=framework.metric_w,
                    params=ArchiveParams.from_record(
                        json.loads(a["task_params"])),
                    digested=DIGESTED_FIELDS,
                    parent=str(a["parent"]), parent_seal=str(a["parent_seal"]))
                assert got == a["task_digest"]
                checked += 1
    assert checked > 0


def test_a_quartet_framework_survives_a_file(framework, tmp_path):
    _quartet(framework, quartet_k=2.5, quartet_rho=0.25)
    again = _roundtrip(framework, tmp_path)
    assert again.metric == "quartet"
    assert (again.quartet_k, again.quartet_n, again.quartet_salt,
            again.quartet_rho) == (2.5, QUARTET_N, QUARTET_SALT, 0.25)
    assert again.digest() == framework.digest()
    metric = again.tree_metric()
    assert isinstance(metric, QuartetMetric)
    assert (metric.k, metric.rho, metric.n, metric.salt) == (
        2.5, 0.25, QUARTET_N, QUARTET_SALT)


def test_a_branch_score_framework_is_not_changed_by_the_quartet_fields(framework):
    before = framework.digest()
    framework.quartet_k = 7.0
    framework.quartet_rho = 0.5
    assert framework.digest() == before
    assert framework.tree_metric().w == framework.metric_w


@pytest.mark.parametrize("change", [dict(quartet_n=1024),
                                    dict(quartet_salt=QUARTET_SALT + 1),
                                    dict(quartet_k=2.6),
                                    dict(quartet_rho=0.5)])
def test_quartet_digests_follow_each_parameter(framework, change):
    base = _quartet(framework).digest()
    assert framework.digest() == base
    assert _quartet(framework, **change).digest() != base


def test_the_quartet_digest_follows_the_scaled_length_constant(framework,
                                                               monkeypatch):
    base = _quartet(framework).digest()
    import hifuku.framework as module
    monkeypatch.setattr(module, "QUARTET_X_STAR", QUARTET_X_STAR + 0.01)
    assert framework.digest() != base


def test_quartet_and_branch_score_digests_differ(framework):
    plain = framework.digest()
    assert _quartet(framework).digest() != plain


def test_task_digest_follows_the_metric():
    kwargs = dict(framework_digest="f" * 64, anchors=[("a", "0" * 64)],
                  gene=("g", "1" * 64), model="jc69", metric_w=0.5,
                  params=ArchiveParams(), digested=DIGESTED_FIELDS)
    plain = task_digest(**kwargs)
    assert task_digest(**kwargs, metric="branch_score", quartet=None) == plain
    parts = (QUARTET_N, QUARTET_SALT, QUARTET_X_STAR, 2.5, QUARTET_RHO)
    quartet = task_digest(**kwargs, metric="quartet", quartet=parts)
    assert quartet != plain
    changed = (QUARTET_N, QUARTET_SALT, QUARTET_X_STAR, 2.6, QUARTET_RHO)
    assert task_digest(**kwargs, metric="quartet", quartet=changed) != quartet


def test_framework_digest_without_quartet_parts_is_refused():
    with pytest.raises(ValueError, match="quartet"):
        framework_digest(taxa=["a"], alignments=[], charts=[], model="jc69",
                         metric_w=0.5, metric="quartet", quartet=None)


@pytest.mark.parametrize("k", [None, 0.0, -1.0, math.nan, math.inf])
def test_a_quartet_framework_needs_a_usable_scale_constant(framework, tmp_path, k):
    with pytest.raises(ValueError, match="scale constant"):
        Framework(taxon_table=framework.taxon_table,
                  alignments=framework.alignments, charts=framework.charts,
                  model=framework.model, metric="quartet", quartet_k=k)
    framework.metric = "quartet"
    framework.quartet_k = k
    with h5py.File(tmp_path / "f.h5", "w") as f:
        with pytest.raises(ValueError, match="scale constant"):
            framework.write(f.create_group("framework"))


def test_an_unknown_metric_is_refused(framework):
    with pytest.raises(ValueError, match="metric"):
        Framework(taxon_table=framework.taxon_table,
                  alignments=framework.alignments, charts=framework.charts,
                  metric="euclid")
