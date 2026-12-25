"""The test-cost tables, read from pytest durations, vitest JSON and coverage contexts."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

DURATIONS = """\
============================== slowest durations ===============================
12.50s call     tests/test_a.py::test_slow[case one]
4.00s setup    tests/test_a.py::test_slow[case one]
3.00s call     tests/test_b.py::TestThing::test_x
0.50s teardown tests/test_b.py::TestThing::test_x
1.25s call     tests/test_a.py::test_quick

(120 durations < 0.005s hidden.  Use -vv to show these durations.)
3 passed in 20.00s
"""


@pytest.fixture(scope="module")
def costs():
    spec = importlib.util.spec_from_file_location(
        "hifuku_test_costs", ROOT / "scripts" / "test_costs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_durations_are_read_by_test_and_phase(costs):
    tests = costs.read_durations(DURATIONS)
    slow = tests["tests/test_a.py::test_slow[case one]"]
    assert (slow.call, slow.setup, slow.teardown) == (12.5, 4.0, 0.0)
    assert slow.total == 16.5
    assert tests["tests/test_b.py::TestThing::test_x"].teardown == 0.5
    assert set(tests) == {"tests/test_a.py::test_slow[case one]",
                          "tests/test_b.py::TestThing::test_x",
                          "tests/test_a.py::test_quick"}


def test_files_sum_their_tests(costs):
    files = costs.by_file(costs.read_durations(DURATIONS))
    assert [f.name for f in files] == ["tests/test_a.py", "tests/test_b.py"]
    first = files[0]
    assert (first.call, first.setup, first.tests) == (13.75, 4.0, 2)


def test_the_durations_file_holds_the_seconds_of_each_test(costs, tmp_path):
    durations = tmp_path / "durations.txt"
    durations.write_text(DURATIONS)
    out = tmp_path / "durations.json"
    costs.main([str(durations), "--write-durations", str(out)])
    assert json.loads(out.read_text()) == {
        "tests/test_a.py::test_quick": 1.25,
        "tests/test_a.py::test_slow[case one]": 16.5,
        "tests/test_b.py::TestThing::test_x": 3.5}


def test_several_durations_files_keep_the_larger_time_of_each_test(costs, tmp_path):
    cpu = tmp_path / "cpu.txt"
    cpu.write_text(DURATIONS)
    gpu = tmp_path / "gpu.txt"
    gpu.write_text("2.00s call     tests/test_a.py::test_quick\n"
                   "9.00s call     tests/test_c.py::test_device\n")
    out = tmp_path / "durations.json"
    costs.main([str(cpu), str(gpu), "--write-durations", str(out)])
    assert json.loads(out.read_text()) == {
        "tests/test_a.py::test_quick": 2.0,
        "tests/test_a.py::test_slow[case one]": 16.5,
        "tests/test_b.py::TestThing::test_x": 3.5,
        "tests/test_c.py::test_device": 9.0}


def test_vitest_tests_and_files_are_read_in_seconds(costs):
    report = {"testResults": [
        {"name": "/x/web/test/a.test.js", "startTime": 1000, "endTime": 3500,
         "assertionResults": [
             {"fullName": "a draws", "duration": 2000.0},
             {"fullName": "a skips", "duration": None}]},
        {"name": "/x/web/test/b.test.js", "startTime": 0, "endTime": 100,
         "assertionResults": [{"fullName": "b draws", "duration": 50.0}]}]}
    tests, files = costs.read_vitest(json.dumps(report), root="/x/web/")
    assert tests["test/a.test.js > a draws"].call == 2.0
    assert tests["test/a.test.js > a skips"].call == 0.0
    assert [(f.name, f.wall, f.call, f.tests) for f in files] == [
        ("test/a.test.js", 2.5, 2.0, 2), ("test/b.test.js", 0.1, 0.05, 1)]


def test_unique_lines_count_only_lines_no_outside_test_covers(costs, tmp_path):
    coverage = pytest.importorskip("coverage")
    data = coverage.CoverageData(basename=str(tmp_path / ".coverage"))
    source = str(tmp_path / "mod.py")
    for context, lines in [
            ("tests/t.py::test_big|run", [1, 2, 3, 4]),
            ("tests/t.py::test_big|setup", [5]),
            ("tests/t.py::test_other_big|run", [3, 6]),
            ("tests/t.py::test_cheap|run", [1]),
            ("", [7])]:
        data.set_context(context)
        data.add_lines({source: dict.fromkeys(lines)})
    data.write()
    unique = costs.unique_lines(
        str(tmp_path / ".coverage"),
        ["tests/t.py::test_big", "tests/t.py::test_other_big"])
    assert unique == {"tests/t.py::test_big": {"covered": 5, "unique": 4, "alone": 3},
                      "tests/t.py::test_other_big": {"covered": 2, "unique": 2, "alone": 1}}
