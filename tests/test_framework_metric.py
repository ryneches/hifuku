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


def test_the_quartet_digest_follows_the_stored_scaled_length(framework):
    base = _quartet(framework).digest()
    framework.quartet_x_star = QUARTET_X_STAR + 0.01
    assert framework.digest() != base


def test_a_file_built_with_another_scaled_length_is_refused_by_name(
        framework, tmp_path, monkeypatch):
    _quartet(framework)
    path = tmp_path / "f.h5"
    with h5py.File(path, "w") as f:
        framework.write(f.create_group("framework"))
    with h5py.File(path, "r") as f:
        assert f["framework"].attrs["quartet_x_star"] == QUARTET_X_STAR
    import hifuku.framework as module
    other = QUARTET_X_STAR + 0.01
    monkeypatch.setattr(module, "QUARTET_X_STAR", other)
    with h5py.File(path, "r") as f:
        with pytest.raises(ValueError, match="scale constant") as caught:
            Framework.read(f["framework"])
    assert repr(QUARTET_X_STAR) in str(caught.value)
    assert repr(other) in str(caught.value)
    # The digest of the stored value is the one the file records.
    with h5py.File(path, "r") as f:
        assert framework.digest() == f["framework"].attrs["digest"]


def test_a_64_bit_salt_survives_a_file(framework, tmp_path):
    _quartet(framework, quartet_salt=2**64 - 1)
    again = _roundtrip(framework, tmp_path)
    assert again.quartet_salt == 2**64 - 1
    assert again.digest() == framework.digest()


def test_a_read_quartet_framework_charts_use_the_quartet_metric(framework,
                                                                tmp_path):
    _quartet(framework)
    again = _roundtrip(framework, tmp_path)
    for chart in again.charts:
        assert isinstance(chart.triangle.tree_metric, QuartetMetric)


def test_a_survey_of_a_quartet_framework_measures_with_the_quartet_metric(
        framework):
    from hifuku.survey_io import Survey
    _quartet(framework)
    survey = Survey(framework=framework, runs=[])
    assert isinstance(survey.metric, QuartetMetric)


@pytest.mark.parametrize("change", [dict(quartet_n=0), dict(quartet_n=1.5),
                                    dict(quartet_rho=-0.1),
                                    dict(quartet_rho=1.5),
                                    dict(quartet_rho=math.nan)])
def test_quartet_sample_size_and_rate_weight_are_checked(framework, change):
    _quartet(framework, **change)
    with pytest.raises(ValueError):
        framework.check_metric()


@pytest.mark.parametrize("slot", [2, 3, 4])
def test_the_digests_refuse_non_finite_quartet_values(slot):
    parts = [QUARTET_N, QUARTET_SALT, QUARTET_X_STAR, 2.5, QUARTET_RHO]
    parts[slot] = math.nan
    with pytest.raises(ValueError, match="finite"):
        framework_digest(taxa=["a"], alignments=[], charts=[], model="jc69",
                         metric_w=0.5, metric="quartet", quartet=tuple(parts))
    with pytest.raises(ValueError, match="finite"):
        task_digest(framework_digest="f" * 64, anchors=[], gene=("g", "1"),
                    model="jc69", metric_w=0.5, params=ArchiveParams(),
                    digested=DIGESTED_FIELDS, metric="quartet",
                    quartet=tuple(parts))


def test_explain_mismatch_names_the_metric_and_quartet_parameters(framework):
    from copy import copy
    from hifuku.framework import explain_mismatch
    a = _quartet(copy(framework))
    b = _quartet(copy(framework), quartet_k=3.0)
    assert "quartet_k: 2.5 against 3.0" in explain_mismatch(a, b)
    c = copy(framework)
    c.metric = "branch_score"
    assert "branch_score" in explain_mismatch(a, c)


class _Stub:
    """A chart stand-in that holds a quartet metric."""
    tree_metric = QuartetMetric(k=2.5)


def test_the_branch_score_guard_refuses_a_quartet_metric():
    from hifuku.metric import require_branch_score_metric
    require_branch_score_metric(BranchScoreMetric(w=0.5), "a test")
    with pytest.raises(NotImplementedError, match="a test"):
        require_branch_score_metric(QuartetMetric(k=2.5), "a test")


def test_split_coordinates_refuse_a_quartet_metric():
    from hifuku.ordination import split_coordinates
    with pytest.raises(NotImplementedError, match="split_coordinates"):
        split_coordinates([], QuartetMetric(k=2.5))


def test_the_wgsl_chart_data_refuses_a_quartet_chart():
    from hifuku.wgsl.placement import chart_data
    with pytest.raises(NotImplementedError, match="WGSL"):
        chart_data(None, (), triangle=_Stub())


@pytest.mark.parametrize("name", ["evaluate_gpu", "walk_gpu"])
def test_the_cuda_walk_entry_points_refuse_a_quartet_chart(name):
    """The guard runs before any device work, so no device is needed."""
    pytest.importorskip("numba.cuda")
    import hifuku.gpu_walk as gpu_walk
    call = getattr(gpu_walk, name)
    with pytest.raises(NotImplementedError, match="CUDA walk"):
        if name == "walk_gpu":
            call([], None, 1, None, None, None, None, None, _Stub(), None, None)
        else:
            call([], None, None, None, None, None, _Stub(), None)


def test_the_precision_checks_refuse_a_quartet_chart():
    from hifuku.precision import lambda_tolerance, z_squared_tolerance
    for function in (z_squared_tolerance, lambda_tolerance):
        with pytest.raises(NotImplementedError, match="precision"):
            function(None, _Stub(), None, "float32", "float64")


def test_the_cell_resonance_refuses_a_quartet_chart():
    from hifuku.anchor_triangle import resonant_cell
    with pytest.raises(NotImplementedError, match="resonance"):
        resonant_cell(_Stub(), None, None)


def test_the_cpu_backend_refuses_a_quartet_chart():
    from types import SimpleNamespace
    from hifuku.cpu_backend import CpuBackend
    ctx = SimpleNamespace(start_trees=[object()], triangle=_Stub())
    with pytest.raises(NotImplementedError, match="CPU"):
        CpuBackend().prepare(ctx, None)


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
