"""The record of a release check, and the check that the release workflow makes."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

JUNIT = """\
<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="6">
 <testcase classname="tests.test_a" name="test_ok"/>
 <testcase classname="tests.test_a" name="test_variant">
  <skipped type="pytest.skip" message="this device does not support fast-fma: fma not fused"/>
 </testcase>
 <testcase classname="tests.test_a" name="test_cuda">
  <skipped type="pytest.skip" message="CUDA not available">tests/test_a.py:3: CUDA not available</skipped>
 </testcase>
 <testcase classname="tests.test_a" name="test_wgsl">
  <skipped type="pytest.skip" message="needs a WebGPU device"/>
 </testcase>
 <testcase classname="tests.test_b" name="test_data">
  <skipped type="pytest.skip" message="GTDB archaeal markers absent"/>
 </testcase>
 <testcase classname="tests.test_b" name="test_bad"><failure message="assert 0"/></testcase>
</testsuite></testsuites>
"""


@pytest.fixture(scope="module")
def release():
    spec = importlib.util.spec_from_file_location(
        "hifuku_release_record", ROOT / "scripts" / "release_record.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_only_a_variant_that_the_device_does_not_support_is_an_accepted_skip(release, tmp_path):
    """The release machine must have CUDA and WebGPU, so a skip for a missing
    device or adapter is refused, as is a skip for missing data."""
    path = tmp_path / "python.xml"
    path.write_text(JUNIT)
    counts = release.python_counts(path)
    assert (counts["tests"], counts["passed"], counts["failed"], counts["skipped"]) == (6, 1, 1, 4)
    assert counts["refused_skips"] == {"CUDA not available": 1,
                                       "GTDB archaeal markers absent": 1,
                                       "needs a WebGPU device": 1}


def test_a_skip_for_a_missing_cuda_device_fails_the_run(release, tmp_path):
    path = tmp_path / "python.xml"
    path.write_text(JUNIT.replace('<testcase classname="tests.test_b" name="test_bad">'
                                  '<failure message="assert 0"/></testcase>', ""))
    counts = release.python_counts(path)
    assert counts["failed"] == 0 and "CUDA not available" in counts["refused_skips"]
    assert not release.make_record("abc", counts, 0, _web(), 0)["passed"]


def _python(**changes):
    return {"tests": 3, "passed": 2, "failed": 0, "errors": 0, "skipped": 1,
            "skip_reasons": {"this device does not support fast-fma: no": 1},
            "refused_skips": {}, **changes}


def _web(**changes):
    return {"tests": 4, "passed": 4, "failed": 0, "skipped": 0, **changes}


def test_a_run_passes_only_with_no_failure_and_only_accepted_skips(release):
    assert release.make_record("abc", _python(), 0, _web(), 0)["passed"] is True
    assert not release.make_record("abc", _python(), 0, _web(), 1)["passed"]
    assert not release.make_record(
        "abc", _python(refused_skips={"data absent": 1}), 0, _web(), 0)["passed"]
    # With every group on, a browser test skips only if a group is left off.
    assert not release.make_record("abc", _python(), 0, _web(skipped=1), 0)["passed"]


def test_the_release_needs_a_passing_record_of_the_tagged_commit(release):
    record = release.make_record("abc", _python(), 0, _web(), 0)
    record["machine"]["gpus"] = ["NVIDIA GB10, 580.0"]
    passing = json.dumps(record)
    assert release.check("abc", passing)[0]
    ok, reason = release.check("abc", None)
    assert not ok and "release_check.sh" in reason
    assert not release.check("def", passing)[0]
    failing = json.dumps(release.make_record("abc", _python(), 1, _web(), 0))
    assert not release.check("abc", failing)[0]
    assert not release.check("abc", "not json")[0]
    # A record that names no GPU was not made on a CUDA machine.
    record["machine"]["gpus"] = []
    assert not release.check("abc", json.dumps(record))[0]
