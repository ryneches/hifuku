#!/usr/bin/env bash
# Run every test group before a release, and record the result on the commit.
#
# Run this on a machine with a CUDA device, from a clean checkout of the
# commit to release.  It writes the browser export on this machine's device,
# then runs the Python suite with every optional group and the example data
# (pytest --optional=all --datasets) and the browser suite with every group
# (HIFUKU_OPTIONAL=all).  It keeps the record of the run as a git note on the
# commit, in the notes ref release-checks, and prints it:
#
#   {"commit": ..., "date": ..., "machine": {...},
#    "python": {"tests", "passed", "failed", "errors", "skipped",
#               "skip_reasons", ...}, "web": {...}, "passed": true}
#
# The run passes when no test fails and every skipped test skipped for a
# missing or unsupported device (scripts/release_record.py).  The release
# workflow (.github/workflows/release.yml) refuses to publish a tag whose
# commit has no passing record.  Push the record before you publish the
# release:
#
#   scripts/release_check.sh
#   git push origin refs/notes/release-checks
#
# PYTEST_WORKERS sets the pytest-xdist worker count (default: auto, one for
# each CPU).  The script exits with status 1 if the run did not pass.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON=${PYTHON:-python}

if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "The checkout has changes that are not committed.  The record names a" >&2
    echo "commit, so run the check on a clean checkout of that commit." >&2
    exit 1
fi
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
