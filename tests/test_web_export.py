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


#: The files that the application page and its tests read.  The export is
#: not in the repository: CI writes it before it builds the site and before
#: it runs the JavaScript tests, so it is always made from the code at hand.
_PAGE_FILES = {"probe.json", "profile.json", "bench.json", "examples/synthetic_2d/framework.json",
               "examples/ncldv_markers/framework.json"}
_FIXTURES = {"numeric.json", "rng.json", "landscape.json", "halt.json",
             "pass.json", "newick.json", "survey.json"}


@pytest.mark.slow
def test_the_export_writes_every_file_the_page_and_its_tests_read(tmp_path):
    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.wgsl.device import buffer_limit, storage_limit, workgroup_limit
    own = {"storage": storage_limit(), "buffer": buffer_limit(),
           "workgroups": workgroup_limit()}
    short = {k: v for k, v in own.items() if v < WEBGPU_DEFAULT_LIMITS[k]}
    if short:
        pytest.skip(f"this device's limits {short} are below the WebGPU defaults "
                    f"that the export is sized to")
    app, fixtures = tmp_path / "app", tmp_path / "fixtures"
    _exporter().main(["--app", str(app), "--fixtures", str(fixtures)])
    written = {p.relative_to(app).as_posix() for p in app.rglob("*.json")}
    assert _PAGE_FILES <= written, sorted(_PAGE_FILES - written)
    for example in ("synthetic_2d", "ncldv_markers"):
        kernels = [n for n in written if n.startswith(f"examples/{example}/kernels-")]
        assert kernels, f"no kernel file for {example}"
    assert {p.name for p in fixtures.glob("*.json")} == _FIXTURES
    # Each kernel source matches the digest it is stored under; the page
    # refuses a source that does not.
    for path in app.rglob("kernels-*.json"):
        data = json.loads(path.read_text())
        wrong = [d for d, source in data["sources"].items()
                 if hashlib.sha256(source.encode()).hexdigest() != d]
        assert not wrong, f"{path.name}: {len(wrong)} sources do not match their digests"
