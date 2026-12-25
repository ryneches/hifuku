"""The record of a release check, and the check that the release workflow makes."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

JUNIT = """\
<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest" tests="5">
 <testcase classname="tests.test_a" name="test_ok"/>
 <testcase classname="tests.test_a" name="test_cuda">
  <skipped type="pytest.skip" message="CUDA required">tests/test_a.py:3: CUDA required</skipped>
 </testcase>
 <testcase classname="tests.test_a" name="test_variant">
  <skipped type="pytest.skip" message="this device does not support int-split: no"/>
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


def test_a_skip_for_a_missing_device_is_told_apart_from_other_skips(release, tmp_path):
    path = tmp_path / "python.xml"
    path.write_text(JUNIT)
    counts = release.python_counts(path)
    assert (counts["tests"], counts["passed"], counts["failed"], counts["skipped"]) == (5, 1, 1, 3)
    assert counts["skips_not_for_a_device"] == {"GTDB archaeal markers absent": 1}


def _python(**changes):
    return {"tests": 3, "passed": 2, "failed": 0, "errors": 0, "skipped": 1,
            "skip_reasons": {"CUDA required": 1}, "skips_not_for_a_device": {}, **changes}


def _web(**changes):
    return {"tests": 4, "passed": 4, "failed": 0, "skipped": 0, **changes}


def test_a_run_passes_only_with_no_failure_and_only_device_skips(release):
    assert release.make_record("abc", _python(), 0, _web(), 0)["passed"] is True
    assert not release.make_record("abc", _python(), 0, _web(), 1)["passed"]
    assert not release.make_record(
        "abc", _python(skips_not_for_a_device={"data absent": 1}), 0, _web(), 0)["passed"]
    # With every group on, a browser test skips only if a group is left off.
    assert not release.make_record("abc", _python(), 0, _web(skipped=1), 0)["passed"]


def test_the_release_needs_a_passing_record_of_the_tagged_commit(release):
    passing = json.dumps(release.make_record("abc", _python(), 0, _web(), 0))
    assert release.check("abc", passing)[0]
    ok, reason = release.check("abc", None)
    assert not ok and "release_check.sh" in reason
    assert not release.check("def", passing)[0]
    failing = json.dumps(release.make_record("abc", _python(), 1, _web(), 0))
    assert not release.check("abc", failing)[0]
    assert not release.check("abc", "not json")[0]
