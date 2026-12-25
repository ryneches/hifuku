"""Write and check the record of a release check.

``scripts/release_check.sh`` runs every test group on a machine with a CUDA
device and calls ``write`` to make the record of the run: the commit, the date,
the machine, the test counts and whether the run passed.  The script keeps the
record as a git note on the commit, in the notes ref ``release-checks``.  The
release workflow calls ``check`` with the tagged commit, and fails if that
commit has no record or its record did not pass.

    python scripts/release_record.py write --commit SHA \\
        --python-xml python.xml --python-exit 0 --web-json web.json --web-exit 0
    python scripts/release_record.py check SHA

A run passes when both suites exit with status 0 and no test fails.  Each
Python skip must also be of one kind: the device of the machine does not
support a float-float variant.  The release machine must have a CUDA device,
a WebGPU adapter and the study data, so a skip for any of these that is
missing fails the run.  The browser tests skip only for an optional group
that is off, so with every group on, a skipped browser test fails the run.
``check`` also refuses a record that names no GPU.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

#: The git notes ref that holds the records.
NOTES_REF = "release-checks"

#: The one skip reason that a release check accepts: the device is present
#: and does not support a float-float variant (tests/wgsl_support.py).
ACCEPTED_SKIP = re.compile(r"^this device does not support \S+")


def python_counts(xml_path: Path) -> dict:
    """Return the counts of a pytest JUnit XML report, with each skip reason."""
    root = ET.parse(xml_path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    counts = Counter()
    reasons: Counter = Counter()
    for suite in suites:
        for case in suite.iter("testcase"):
            counts["tests"] += 1
            if case.find("failure") is not None:
                counts["failed"] += 1
            elif case.find("error") is not None:
                counts["errors"] += 1
            elif (skipped := case.find("skipped")) is not None:
                counts["skipped"] += 1
                reasons[_reason(skipped.get("message", ""))] += 1
            else:
                counts["passed"] += 1
    refused = {r: n for r, n in reasons.items() if not ACCEPTED_SKIP.match(r)}
    return {"tests": counts["tests"], "passed": counts["passed"],
            "failed": counts["failed"], "errors": counts["errors"],
            "skipped": counts["skipped"], "skip_reasons": dict(sorted(reasons.items())),
            "refused_skips": dict(sorted(refused.items()))}


def _reason(message: str) -> str:
    """The reason of a skip message, without the location that pytest adds."""
    return re.sub(r"^.*?:\d+: ", "", message.strip())


def web_counts(json_path: Path) -> dict:
    """Return the counts of a vitest JSON report."""
    report = json.loads(json_path.read_text())
    return {"tests": report["numTotalTests"], "passed": report["numPassedTests"],
            "failed": report["numFailedTests"],
            "skipped": report["numPendingTests"] + report.get("numTodoTests", 0)}


def machine() -> dict:
    """The machine that ran the check: system, processor and GPUs.  The host
    name is left out, because the record is published with the repository."""
    gpus = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             check=True).stdout
        gpus = [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        pass
    return {"system": platform.platform(), "machine": platform.machine(),
            "python": platform.python_version(), "gpus": gpus}


def make_record(commit: str, python: dict, python_exit: int, web: dict, web_exit: int) -> dict:
    """Return the record of one release check."""
    passed = (python_exit == 0 and web_exit == 0
              and python["failed"] == 0 and python["errors"] == 0
              and not python["refused_skips"]
              and web["failed"] == 0 and web["skipped"] == 0)
    return {"commit": commit,
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "machine": machine(),
            "python": {**python, "exit": python_exit},
            "web": {**web, "exit": web_exit},
            "passed": passed}


def check(commit: str, note: str | None) -> tuple[bool, str]:
    """Whether ``note``, the record kept on ``commit``, is a passing record of
    that commit, and the reason."""
    if note is None:
        return False, (f"commit {commit} has no release check record; run "
                       f"scripts/release_check.sh on a machine with a CUDA device, "
                       f"then git push origin refs/notes/{NOTES_REF}")
    try:
        record = json.loads(note)
    except ValueError:
        return False, f"the record of commit {commit} is not JSON"
    if record.get("commit") != commit:
        return False, f"the record on commit {commit} names commit {record.get('commit')}"
    if record.get("passed") is not True:
        return False, f"the release check of commit {commit} did not pass: {note}"
    if not record.get("machine", {}).get("gpus"):
        return False, f"the record of commit {commit} names no GPU: {note}"
    return True, (f"the release check of commit {commit} passed on {record['date']}: "
                  f"Python {record['python']['passed']} passed, "
                  f"{record['python']['skipped']} skipped; "
                  f"web {record['web']['passed']} passed")


def _note(commit: str) -> str | None:
    result = subprocess.run(["git", "notes", f"--ref={NOTES_REF}", "show", commit],
                            capture_output=True, text=True)
    return result.stdout if result.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    write = sub.add_parser("write", help="print the record of a run as JSON")
    write.add_argument("--commit", required=True)
    write.add_argument("--python-xml", type=Path, required=True)
    write.add_argument("--python-exit", type=int, required=True)
    write.add_argument("--web-json", type=Path, required=True)
    write.add_argument("--web-exit", type=int, required=True)
    verify = sub.add_parser("check", help="exit with 1 unless COMMIT has a passing record")
    verify.add_argument("commit")
    args = parser.parse_args(argv)

    if args.command == "write":
        record = make_record(args.commit, python_counts(args.python_xml), args.python_exit,
                             web_counts(args.web_json), args.web_exit)
        print(json.dumps(record, indent=1))
        return 0
    ok, reason = check(args.commit, _note(args.commit))
    print(reason)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
