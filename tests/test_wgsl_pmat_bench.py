"""The transition matrix benchmark times only the rebuild."""
import importlib.util
import pathlib

import numpy as np

from tests.wgsl_support import needs_device

pytestmark = needs_device

_SCRIPT = pathlib.Path(__file__).parent.parent / "scripts" / "wgsl_pmat_bench.py"


def _bench():
    spec = importlib.util.spec_from_file_location("wgsl_pmat_bench", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_first_row_leaves_out_the_arithmetic_probes(monkeypatch):
    # The first rebuild in a process chooses the arithmetic by running probe
    # kernels.  The reported times must come from the rebuild's own records.
    import hifuku.wgsl.likelihood as likelihood
    from hifuku.substitution import jc69
    from hifuku.wgsl.device import profiling
    monkeypatch.setattr(likelihood, "_CHOSEN", {})
    with profiling() as records:
        compile_s, run_s = _bench().wgsl_time(jc69(), np.full(3, 0.1, np.float32), 2)
    rebuilds = [r for r in records if r.name == "transition matrices"]
    assert len(rebuilds) == 3
    assert compile_s == rebuilds[0].compile_s
    assert run_s == min(r.run_s for r in rebuilds[1:])
