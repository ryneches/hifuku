"""The pieces of the browser export: limits, the recorder, and the files."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from tests.wgsl_support import device_reason

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(device_reason() is not None,
                                reason=device_reason() or "")


def test_limited_caps_every_limit_and_restores_them():
    from hifuku.wgsl import device
    before = (device.storage_limit(), device.buffer_limit(), device.workgroup_limit())
    with device.limited(storage=1024, buffer=2048, workgroups=7):
        assert device.storage_limit() == min(1024, before[0])
        assert device.buffer_limit() == min(2048, before[1])
        assert device.workgroup_limit() == min(7, before[2])
    assert (device.storage_limit(), device.buffer_limit(),
            device.workgroup_limit()) == before


def test_grid_splits_at_the_limited_workgroup_count():
    from hifuku.wgsl import device
    from hifuku.wgsl.resident import Resident
    r = Resident()
    with device.limited(workgroups=10):
        assert r.grid(25) == (10, 3)


def test_recording_logs_allocations_writes_and_runs_in_words():
    from hifuku.wgsl.resident import Resident, recording
    r = Resident()
    with recording() as log:
        r.alloc("a", np.uint32, (8,), fill=3)
        r.alloc("b", np.int64, (3,))
        r.write("b", np.array([5, -1], np.int64), 1)
    kinds = [op[0] for op in log]
    assert kinds == ["alloc", "run", "alloc", "write"]
    assert log[0] == ("alloc", "a", 8)
    assert log[2] == ("alloc", "b", 6)
    name, offset, words = log[3][1:]
    assert (name, offset) == ("b", 2)
    assert words.dtype == np.uint32 and words.size == 4
    code, groups, bindings, needs_runtime, step = log[1][1][0]
    assert bindings[0] == "a" and step == "fill" and not needs_runtime
    r.release()


def test_nothing_is_logged_outside_recording():
    from hifuku.wgsl.resident import Resident, recording
    r = Resident()
    with recording() as log:
        pass
    r.alloc("c", np.uint32, (4,))
    assert log == []
    r.release()


def _exporter():
    spec = importlib.util.spec_from_file_location(
        "hifuku_web_export", ROOT / "scripts" / "web_export.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: Fixtures that hold what a GPU computed.  Another device can round
#: differently, so they are compared with tolerances by the JavaScript tests,
#: not byte for byte here.
_DEVICE_FIXTURES = {"pass.json", "newick.json", "survey.json"}


@pytest.mark.slow
def test_the_committed_export_is_what_the_code_writes(tmp_path):
    """A change to Hifuku that changes a kernel or a framework must be
    exported again, and this fails until it is."""
    import sys

    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.wgsl.device import buffer_limit, storage_limit, workgroup_limit
    # The export holds host float results (eigenvectors of the rate matrix,
    # the chart's inverse, seed log-likelihoods).  numpy on macOS uses another
    # linear algebra library, which can round one of them in its last place,
    # so the files are compared on Linux, where they are written.
    if not sys.platform.startswith("linux"):
        pytest.skip("the export is written and compared on Linux; another "
                    "platform's linear algebra can round a value differently")
    own = {"storage": storage_limit(), "buffer": buffer_limit(),
           "workgroups": workgroup_limit()}
    short = {k: v for k, v in own.items() if v < WEBGPU_DEFAULT_LIMITS[k]}
    if short:
        pytest.skip(f"this device's limits {short} are below the WebGPU defaults that "
                    f"the export is sized to, so it cannot reproduce the export")
    _exporter().main(["--app", str(tmp_path / "app"),
                      "--fixtures", str(tmp_path / "fixtures")])
    for kind, fresh, committed in (
            ("app", tmp_path / "app", ROOT / "docs" / "app" / "data"),
            ("fixtures", tmp_path / "fixtures", ROOT / "web" / "fixtures")):
        names = sorted(p.relative_to(fresh) for p in fresh.rglob("*.json"))
        assert names == sorted(p.relative_to(committed)
                               for p in committed.rglob("*.json")), kind
        for name in names:
            if name.name in _DEVICE_FIXTURES:
                continue
            assert (fresh / name).read_text() == (committed / name).read_text(), \
                f"{kind}/{name} is out of date; run python scripts/web_export.py"


def test_every_kernel_source_matches_its_digest():
    paths = list((ROOT / "docs" / "app" / "data" / "examples").rglob("kernels-*.json"))
    assert paths
    for path in paths:
        data = json.loads(path.read_text())
        for digest, source in data["sources"].items():
            assert hashlib.sha256(source.encode()).hexdigest() == digest, path
