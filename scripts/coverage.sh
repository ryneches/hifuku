#!/usr/bin/env bash
# Full coverage run on this machine, with the GPU included.
#
# This runs the whole test suite with the default coverage config in
# pyproject.toml, which measures the device modules too.  Run it on a machine
# with a CUDA GPU: the device tests then execute, so the host-side device code
# is covered.  The @cuda.jit kernel bodies are compiled rather than interpreted,
# so coverage cannot see inside them; the number reflects the host-side code.
#
# Without a GPU the device tests skip and their modules read as uncovered.  Use
# CI (which uses .coveragerc.ci) for the CPU-only number instead.
#
# With CODECOV_TOKEN set and the Codecov CLI installed, this uploads the report
# under the "gpu" flag, so Codecov combines it with the "cpu" flag from CI.
#
#   pip install codecov-cli
#   CODECOV_TOKEN=... scripts/coverage.sh
#
# Any extra arguments pass through to pytest, for example a path or -k filter.
set -euo pipefail

cd "$(dirname "$0")/.."

pytest -q --cov=hifuku --cov-report=xml --cov-report=term-missing "$@"

echo
echo "Wrote coverage.xml with the host-side device code included."

if [ -z "${CODECOV_TOKEN:-}" ]; then
    echo "Set CODECOV_TOKEN to upload the full report to Codecov under the gpu flag."
    exit 0
fi

if ! command -v codecovcli >/dev/null 2>&1; then
    echo "Install the Codecov CLI to upload: pip install codecov-cli"
    exit 0
fi

codecovcli upload-process --flag gpu --file coverage.xml
