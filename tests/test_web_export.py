"""The pieces of the browser export: limits, the recorder, and the files."""
import numpy as np
import pytest

from tests.wgsl_support import device_reason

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
