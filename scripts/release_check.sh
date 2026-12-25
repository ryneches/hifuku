#!/usr/bin/env bash
# Run every test group before a release, and record the result on the commit.
#
# Run this on a machine with a CUDA device, in the checkout that holds the
# study results (studies/*/results_*, the GTDB download included), at the
# commit to release, with no uncommitted change to a tracked file.  A fresh
# clone or a worktree does not hold the study results, and their tests then
# skip, which fails the run.
#
# The script writes the browser export on this machine's device, then runs
# the Python suite with every optional group and the example data
# (pytest --optional=all --datasets) and the browser suite with every group
# (HIFUKU_OPTIONAL=all).  It keeps the record of the run as a git note on the
# commit, in the notes ref release-checks, and prints it:
#
#   {"commit": ..., "date": ..., "machine": {...},
#    "python": {"tests", "passed", "failed", "errors", "skipped",
#               "skip_reasons", ...}, "web": {...}, "passed": true}
#
# The run passes when no test fails and each skip is for a float-float
# variant that the device does not support (scripts/release_record.py).  A
# skip for a missing CUDA device, WebGPU adapter or study data fails it.
# The release workflow (.github/workflows/release.yml) refuses to publish a
# tag whose commit has no passing record.  Push the record before you
# publish the release:
#
#   git fetch origin refs/notes/release-checks:refs/notes/release-checks
#   scripts/release_check.sh
#   git push origin refs/notes/release-checks
#
# PYTEST_WORKERS sets the pytest-xdist worker count (default: auto, one for
# each CPU).  The script exits with status 1 if the run did not pass.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}

# Refuse a tree whose tracked files differ from the commit.  The record names
# the commit, so the tests must run on the files of that commit.
refuse_changes() {
    local changed
    changed=$(git status --porcelain --untracked-files=no)
    if [ -n "$changed" ]; then
        echo "These tracked files differ from commit $(git rev-parse --short HEAD) $1:" >&2
        echo "$changed" >&2
        echo "Commit them, or put them aside with git stash, then run the check again." >&2
        exit 1
    fi
}

refuse_changes "before the check"
if ! "$PYTHON" -c "import sys; from numba import cuda; sys.exit(not cuda.is_available())"; then
    echo "No CUDA device is available.  The release check runs the CUDA tests," >&2
    echo "so run it on a machine with a CUDA device." >&2
    exit 1
fi

commit=$(git rev-parse HEAD)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

# The browser tests compare with fixtures that this device writes.
make sync fixtures export web/node_modules PYTHON="$PYTHON"
# sync and fixtures write committed files again.  If they give other bytes,
# the commit holds stale generated files, and the tests would not run on it.
refuse_changes "after make sync fixtures"

set +e
"$PYTHON" -m pytest -q -n "${PYTEST_WORKERS:-auto}" --optional=all --datasets -rs \
    --junitxml="$out/python.xml"
python_exit=$?
(cd web && npm run check && HIFUKU_OPTIONAL=all npx vitest run \
    --reporter=default --reporter=json --outputFile.json="$out/web.json")
web_exit=$?
set -e

if [ ! -s "$out/web.json" ]; then
    # The type check failed, so vitest did not run: record no browser tests.
    echo '{"numTotalTests": 0, "numPassedTests": 0, "numFailedTests": 0,' \
         '"numPendingTests": 0}' > "$out/web.json"
fi

"$PYTHON" scripts/release_record.py write --commit "$commit" \
    --python-xml "$out/python.xml" --python-exit "$python_exit" \
    --web-json "$out/web.json" --web-exit "$web_exit" > "$out/record.json"
git notes --ref=release-checks add --force --file="$out/record.json" "$commit"

cat "$out/record.json"
echo
if "$PYTHON" scripts/release_record.py check "$commit"; then
    echo "Push the record: git push origin refs/notes/release-checks"
else
    exit 1
fi
