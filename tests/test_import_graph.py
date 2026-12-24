"""Every module imports on its own, in a fresh interpreter.

A package with an import cycle still works whenever some other module happens to
be imported first, because that ordering builds the modules in an order the
cycle tolerates. The test suite supplies such an ordering, so a cycle can sit in
the package for a long time and surface only when somebody imports the wrong
module first: a script, a notebook, a profiler, or a benchmark harness.

``hifuku.chain_tree`` defines the split values a chain carries, and
``hifuku.metric`` reads them, so ``metric.device`` imports from ``chain_tree``
and the dependency between the two runs one way. ``chain_tree`` needs the
metric's reference tables while a survey is prepared, which is long after
import, so it reaches for them inside the function that uses them rather than at
module scope. A module-scope import there closes the loop: importing
``hifuku.chain_tree`` first runs ``hifuku.metric.__init__``, which imports
``metric.device``, which asks a half-built ``chain_tree`` for values it has yet
to define.

Each module is imported in a subprocess, because an import inside this process
would find the package already built by the imports at the top of the suite,
which is the ordering that hides the fault.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

#: Every module a caller might reasonably import first.  A module that only
#: makes sense after another is still listed, because the point is that no
#: ordering is required.
MODULES = [
    "hifuku",
    "hifuku.alignment",
    "hifuku.anchor_triangle",
    "hifuku.archive",
    "hifuku.backend",
    "hifuku.batch",
    "hifuku.chain_tree",
    "hifuku.constants",
    "hifuku.cpu_backend",
    "hifuku.digest",
    "hifuku.driver",
    "hifuku.framework",
    "hifuku.merge",
    "hifuku.metric",
    "hifuku.metric.branch_score",
    "hifuku.metric.device",
    "hifuku.metric.quartet",
    "hifuku.metric.splits",
    "hifuku.nj",
    "hifuku.ordination",
    "hifuku.params",
    "hifuku.pruning",
    "hifuku.substitution",
    "hifuku.taxa",
    "hifuku.tree_io",
]


@pytest.mark.parametrize("module", MODULES)
def test_it_imports_first(module):
    """No module requires another to have been imported before it."""
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (
        f"importing {module} first fails:\n{done.stderr[-2000:]}")
