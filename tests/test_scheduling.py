"""The order in which the suite hands tests to its workers, and the fixtures
that a whole run builds once."""
import os

import pytest

from tests.scheduling import copy_of, longest_first, shared_folder, shared_object

A = "tests/test_a.py"
B = "tests/test_b.py"


def test_a_lone_process_runs_the_longest_group_first_and_unrecorded_tests_last():
    ids = [f"{A}::test_short", f"{A}::test_new", f"{B}::test_long",
           f"{B}::test_medium", f"{A}::test_middling"]
    seconds = {f"{A}::test_short": 1.0, f"{A}::test_middling": 5.0,
               f"{B}::test_long": 30.0, f"{B}::test_medium": 2.0}
    order = [ids[i] for i in longest_first(ids, seconds, workers=1)]
    assert order == [f"{B}::test_long", f"{B}::test_medium",
                     f"{A}::test_middling", f"{A}::test_short", f"{A}::test_new"]


def test_the_tests_of_a_class_stay_together_inside_their_file():
    ids = [f"{A}::TestX::test_one", f"{A}::test_free", f"{A}::TestX::test_two"]
    seconds = {f"{A}::TestX::test_one": 1.0, f"{A}::test_free": 3.0,
               f"{A}::TestX::test_two": 2.0}
    order = [ids[i] for i in longest_first(ids, seconds, workers=1)]
    assert order == [f"{A}::test_free", f"{A}::TestX::test_two",
                     f"{A}::TestX::test_one"]


def test_the_parameters_of_a_test_do_not_split_its_name():
    ids = [f"{A}::test_p[x::y]", f"{A}::test_p[z]"]
    seconds = {f"{A}::test_p[x::y]": 1.0, f"{A}::test_p[z]": 2.0}
    assert longest_first(ids, seconds, workers=1) == [1, 0]


def test_each_worker_starts_with_one_of_the_longest_tests():
    """The work-stealing scheduler gives each worker a run of the queue, the
    later workers one more test where the count does not divide."""
    ids = [f"{A}::test_{n}" for n in range(10)]
    seconds = {nodeid: float(n) for n, nodeid in enumerate(ids)}
    order = longest_first(ids, seconds, workers=4)
    assert sorted(order) == list(range(10))
    sizes = [2, 2, 3, 3]
    runs, start = [], 0
    for size in sizes:
        runs.append(order[start:start + size])
        start += size
    assert sorted(run[0] for run in runs) == [6, 7, 8, 9]
    for run in runs:
        assert run == sorted(run, reverse=True)


def test_a_shared_folder_is_built_once_and_each_copy_stands_alone(
        tmp_path_factory, tmp_path, request):
    key = f"scheduling-{request.node.name}-{os.getpid()}"
    calls = []

    def build(folder):
        calls.append(folder)
        (folder / "data.txt").write_text("built")

    first = shared_folder(tmp_path_factory, key, build)
    again = shared_folder(tmp_path_factory, key, build)
    assert first == again and len(calls) == 1
    mine = copy_of(first, tmp_path / "mine")
    (mine / "data.txt").write_text("changed")
    assert (first / "data.txt").read_text() == "built"


def test_a_shared_object_is_built_once_and_each_caller_gets_its_own(
        tmp_path_factory, request):
    key = f"scheduling-{request.node.name}-{os.getpid()}"
    calls = []

    def build():
        calls.append(1)
        return {"values": [1, 2, 3]}

    first = shared_object(tmp_path_factory, key, build)
    first["values"].append(4)
    second = shared_object(tmp_path_factory, key, build)
    assert second == {"values": [1, 2, 3]} and len(calls) == 1


def test_a_failed_build_leaves_nothing_behind(tmp_path_factory, request):
    key = f"scheduling-{request.node.name}-{os.getpid()}"

    def broken(folder):
        (folder / "half.txt").write_text("half")
        raise RuntimeError("no")

    with pytest.raises(RuntimeError):
        shared_folder(tmp_path_factory, key, broken)
    built = shared_folder(tmp_path_factory, key,
                          lambda folder: (folder / "whole.txt").write_text("whole"))
    assert sorted(p.name for p in built.iterdir()) == ["whole.txt"]
