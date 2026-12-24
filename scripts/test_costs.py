"""Tabulate what each test costs, from pytest durations and vitest JSON.

Reads the output of ``pytest --durations=0`` and, optionally, the JSON report
of ``vitest run --reporter=json``, and prints Markdown tables of cost per file
and per test.  Call, setup and teardown time are kept apart, because a costly
fixture is shared by the tests that use it while a costly call is not::

    python scripts/test_costs.py durations.txt --vitest vitest.json \\
        --vitest-root web/ --top-files 20 --top-tests 30

With ``--write-durations tests/durations.json``, it also writes the total
seconds of each test to that file.  The test suite reads it to queue the
longest tests first (see ``tests/scheduling.py``).  A test that the durations
output does not name, because it took less than the display threshold, is
not in the file, and the suite queues it last.  Give the durations of a run
without CUDA and of a run on a GPU, so that the file names the tests that
each run skips::

    python scripts/test_costs.py cpu.txt gpu.txt \\
        --write-durations tests/durations.json

With several durations files, each test takes its cost from the run in which
it cost the most, for the tables and for the durations file.

With ``--coverage``, it also reads a coverage database recorded with
``pytest --cov=hifuku --cov-context=test`` over the whole suite, and reports,
for each of the ``--expensive`` most costly tests, the lines it covers
("covered"), the lines it covers that no test outside that costly set covers
("unique"), and the lines that no other test covers at all ("alone").  Lines
covered only at import time carry the empty context and count as covered by a
test outside the set.

Times in a durations file come from the run that wrote it, so they depend on
the machine, the number of workers and the device.  The tables say nothing
about which run that was; record it beside them.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)s\s+(call|setup|teardown)\s+(\S.*?)\s*$")


@dataclass
class PhaseCost:
    """The time one test spent in each phase, in seconds."""

    call: float = 0.0
    setup: float = 0.0
    teardown: float = 0.0

    @property
    def total(self) -> float:
        return self.call + self.setup + self.teardown


@dataclass
class FileCost:
    """The summed cost of the tests in one file, in seconds.

    ``wall`` is the elapsed time of the file as a whole, where the runner
    reports it (vitest does, pytest does not), else zero.
    """

    name: str
    call: float = 0.0
    setup: float = 0.0
    teardown: float = 0.0
    tests: int = 0
    wall: float = 0.0

    @property
    def total(self) -> float:
        return self.call + self.setup + self.teardown


def read_durations(text: str) -> dict[str, PhaseCost]:
    """Return the cost of each test named in ``pytest --durations=0`` output.

    Durations below the pytest display threshold are not in the output, so a
    test that is absent cost less than that threshold in every phase.
    """
    tests: dict[str, PhaseCost] = defaultdict(PhaseCost)
    for line in text.splitlines():
        match = _DURATION.match(line)
        if match:
            seconds, phase, nodeid = match.groups()
            setattr(tests[nodeid], phase, getattr(tests[nodeid], phase) + float(seconds))
    return dict(tests)


def _file_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


def by_file(tests: dict[str, PhaseCost]) -> list[FileCost]:
    """Sum the tests of each file; most costly file first."""
    files: dict[str, FileCost] = {}
    for nodeid, cost in tests.items():
        name = _file_of(nodeid)
        entry = files.setdefault(name, FileCost(name))
        entry.call += cost.call
        entry.setup += cost.setup
        entry.teardown += cost.teardown
        entry.tests += 1
    return sorted(files.values(), key=lambda f: (-f.total, f.name))


def read_vitest(text: str, root: str = "") -> tuple[dict[str, PhaseCost], list[FileCost]]:
    """Return the tests and files of a vitest JSON report, times in seconds.

    A test is named ``<file> > <full name>``, with ``root`` removed from the
    front of the file path.  A test with no duration (one that was skipped)
    costs zero.  Files come most costly first, by wall time.
    """
    report = json.loads(text)
    tests: dict[str, PhaseCost] = {}
    files = []
    for result in report["testResults"]:
        name = result["name"]
        if root and name.startswith(root):
            name = name[len(root):]
        entry = FileCost(name, wall=(result["endTime"] - result["startTime"]) / 1000.0)
        for assertion in result["assertionResults"]:
            seconds = (assertion.get("duration") or 0.0) / 1000.0
            tests[f"{name} > {assertion['fullName']}"] = PhaseCost(call=seconds)
            entry.call += seconds
            entry.tests += 1
        files.append(entry)
    files.sort(key=lambda f: (-f.wall, f.name))
    return tests, files


def most_costly(tests: dict[str, PhaseCost], count: int) -> list[str]:
    """Return the ``count`` tests of highest total cost, most costly first."""
    ranked = sorted(tests, key=lambda nodeid: (-tests[nodeid].total, nodeid))
    return ranked[:count]


def unique_lines(coverage_file: str, costly: list[str]) -> dict[str, dict[str, int]]:
    """Count, for each costly test, the lines it covers that others do not.

    ``coverage_file`` is a coverage database with test contexts, as
    ``pytest-cov --cov-context=test`` writes them (``<node id>|<phase>``).
    All phases of a test count as that test.  For each test in ``costly``
    the result gives ``covered``, the lines it covers; ``unique``, those
    that no test outside ``costly`` covers; and ``alone``, those that no
    other test at all covers.  Each count is summed over all measured files.
    """
    import coverage

    data = coverage.CoverageData(basename=coverage_file)
    data.read()
    costly_set = set(costly)
    counts = {nodeid: {"covered": 0, "unique": 0, "alone": 0} for nodeid in costly}
    for source in data.measured_files():
        for contexts in data.contexts_by_lineno(source).values():
            owners = {context.split("|", 1)[0] for context in contexts}
            inside = owners & costly_set
            if not inside:
                continue
            outside = bool(owners - costly_set)
            for nodeid in inside:
                counts[nodeid]["covered"] += 1
                if not outside:
                    counts[nodeid]["unique"] += 1
                    if len(inside) == 1:
                        counts[nodeid]["alone"] += 1
    return counts


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _s(seconds: float) -> str:
    return f"{seconds:.2f}"


def file_table(files: list[FileCost], count: int, wall: bool = False) -> str:
    """Return a Markdown table of the ``count`` most costly files."""
    header = ["file", "tests", "call s", "setup s", "teardown s", "total s"]
    rows = [[f.name, str(f.tests), _s(f.call), _s(f.setup), _s(f.teardown), _s(f.total)]
            for f in files[:count]]
    if wall:
        header = ["file", "tests", "test time s", "file wall s"]
        rows = [[f.name, str(f.tests), _s(f.call), _s(f.wall)] for f in files[:count]]
    return _table(header, rows)


def per_test_table(tests: dict[str, PhaseCost], count: int) -> str:
    """Return a Markdown table of the ``count`` most costly tests."""
    rows = [[f"`{nodeid}`", _s(tests[nodeid].call), _s(tests[nodeid].setup),
             _s(tests[nodeid].total)] for nodeid in most_costly(tests, count)]
    return _table(["test", "call s", "setup s", "total s"], rows)


def most_costly_run(runs) -> dict[str, PhaseCost]:
    """Merge the costs of several runs.  Each test takes its cost from the run
    in which its total was largest.

    A run without CUDA skips the device tests, and a run on a GPU makes the
    WGSL tests on llvmpipe look cheap, so neither run alone ranks every test.
    """
    merged: dict[str, PhaseCost] = {}
    for run in runs:
        for nodeid, cost in run.items():
            if nodeid not in merged or cost.total > merged[nodeid].total:
                merged[nodeid] = cost
    return merged


def seconds_by_test(tests: dict[str, PhaseCost]) -> dict[str, float]:
    """Return the total seconds of each test, to two decimal places, which is
    the precision of the pytest durations report."""
    return {nodeid: round(cost.total, 2) for nodeid, cost in tests.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("durations", type=Path, nargs="+",
                        help="pytest --durations=0 output; with several files, "
                             "each test takes the run in which it cost the most")
    parser.add_argument("--vitest", type=Path, help="vitest --reporter=json output")
    parser.add_argument("--vitest-root", default="",
                        help="prefix to remove from vitest file paths")
    parser.add_argument("--top-files", type=int, default=20)
    parser.add_argument("--top-tests", type=int, default=30)
    parser.add_argument("--coverage", type=Path,
                        help="coverage database recorded with test contexts")
    parser.add_argument("--expensive", type=int, default=60,
                        help="how many of the most costly tests to report coverage for")
    parser.add_argument("--write-durations", type=Path, metavar="JSON",
                        help="also write the seconds of each test to this file, "
                             "which the suite reads to queue the longest tests first")
    args = parser.parse_args(argv)

    tests = most_costly_run(read_durations(path.read_text()) for path in args.durations)
    if args.write_durations:
        args.write_durations.write_text(
            json.dumps(seconds_by_test(tests), indent=1, sort_keys=True) + "\n")
    files = by_file(tests)
    total = sum(cost.total for cost in tests.values())
    print(f"## Python: {len(tests)} tests listed, {total:.1f} test-seconds\n")
    print(file_table(files, args.top_files) + "\n")
    print(per_test_table(tests, args.top_tests) + "\n")

    if args.vitest:
        web_tests, web_files = read_vitest(args.vitest.read_text(), args.vitest_root)
        web_total = sum(cost.total for cost in web_tests.values())
        print(f"## Web: {len(web_tests)} tests, {web_total:.1f} test-seconds\n")
        print(file_table(web_files, args.top_files, wall=True) + "\n")
        print(per_test_table(web_tests, args.top_tests) + "\n")

    if args.coverage:
        costly = most_costly(tests, args.expensive)
        counts = unique_lines(str(args.coverage), costly)
        rows = [[f"`{nodeid}`", _s(tests[nodeid].total), str(counts[nodeid]["covered"]),
                 str(counts[nodeid]["unique"]), str(counts[nodeid]["alone"])]
                for nodeid in costly]
        print(f"## Coverage of the {len(costly)} most costly Python tests\n")
        print(_table(["test", "total s", "covered", "unique", "alone"], rows) + "\n")


if __name__ == "__main__":
    main()
