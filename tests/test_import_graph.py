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

The imports run in a subprocess, because an import inside this process would
find the package already built by the imports at the top of the suite, which
is the ordering that hides the fault.  The default test imports every module
in one subprocess and forgets the package before each import.  The nested
group imports each module in a subprocess of its own.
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
    "hifuku.precision",
    "hifuku.precision.assumptions",
    "hifuku.precision.bounds",
    "hifuku.precision.formats",
    "hifuku.precision.metric",
    "hifuku.precision.model",
    "hifuku.pruning",
    "hifuku.substitution",
    "hifuku.taxa",
    "hifuku.tree_io",
]


#: Run in one fresh interpreter: before each import, forget every hifuku
#: module, so that the import builds the package from that module.  Numpy,
#: numba and h5py stay loaded, which is most of the cost of a fresh
#: interpreter.
_EACH_FIRST = """
import sys, traceback
failed = []
for module in sys.argv[1:]:
    for name in [n for n in sys.modules if n == "hifuku" or n.startswith("hifuku.")]:
        del sys.modules[name]
    try:
        __import__(module)
    except Exception:
        failed.append(module + ":\\n" + traceback.format_exc()[-2000:])
print("\\n".join(failed))
sys.exit(1 if failed else 0)
"""


def test_each_module_imports_first():
    """No module requires another to have been imported before it."""
    done = subprocess.run(
        [sys.executable, "-c", _EACH_FIRST, *MODULES],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (
        f"these modules fail when imported first:\n{done.stdout}{done.stderr[-2000:]}")


@pytest.mark.nested
@pytest.mark.parametrize("module", MODULES)
def test_it_imports_first(module):
    """No module requires another to have been imported before it, each in
    an interpreter of its own.  test_each_module_imports_first checks the
    same imports in one interpreter.  This form also isolates each import
    from the side effects of the imports before it."""
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, (
        f"importing {module} first fails:\n{done.stderr[-2000:]}")


#: Run in a fresh interpreter: import the constants and the precision package,
#: and print every GPU module that the imports loaded.
_GPU_MODULES = """
import sys
import hifuku.constants, hifuku.precision
gpu = sorted(n for n in sys.modules
             if n == "wgpu" or n.startswith("wgpu.") or n.startswith("numba.cuda")
             or (n.startswith("hifuku.") and n.split(".")[1] in ("wgsl", "gpu_backend",
                                                                  "gpu_pruning", "chain_tree")))
print("\\n".join(gpu))
"""


def test_the_tolerances_import_without_the_gpu_dependencies():
    """A test reads its tolerances from hifuku.constants and hifuku.precision
    on a machine with no GPU and no GPU packages, so neither may load one."""
    done = subprocess.run([sys.executable, "-c", _GPU_MODULES],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "", f"GPU modules loaded:\n{done.stdout}"
