"""run_kernel reuses a compiled pipeline and records where its time goes."""
import numpy as np

from tests.wgsl_support import needs_device

pytestmark = needs_device

DOUBLE = """
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    out[gid.x] = values[gid.x] * 2.0;
}
"""


def test_a_second_call_with_the_same_source_reuses_the_pipeline():
    from hifuku.wgsl.device import clear_pipeline_cache, profiling, run_kernel
    clear_pipeline_cache()
    values = np.arange(4, dtype=np.float32)
    with profiling() as records:
        run_kernel(DOUBLE, [values], 16, 1, name="double")
        raw = run_kernel(DOUBLE, [values], 16, 1, name="double")
    assert [r.compiled for r in records] == [True, False]
    assert np.frombuffer(raw, dtype=np.float32).tolist() == [0.0, 2.0, 4.0, 6.0]


def test_a_record_names_the_kernel_and_times_each_phase():
    from hifuku.wgsl.device import profiling, run_kernel
    with profiling() as records:
        run_kernel(DOUBLE, [np.ones(4, dtype=np.float32)], 16, 1, name="double")
    (record,) = records
    assert record.name == "double"
    assert record.compile_s >= 0.0 and record.upload_s >= 0.0 and record.run_s > 0.0


def test_an_inner_profiling_passes_its_records_to_the_outer_one():
    from hifuku.wgsl.device import profiling, run_kernel
    values = np.ones(4, dtype=np.float32)
    with profiling() as outer:
        run_kernel(DOUBLE, [values], 16, 1, name="first")
        with profiling() as inner:
            run_kernel(DOUBLE, [values], 16, 1, name="second")
    assert [r.name for r in inner] == ["second"]
    assert [r.name for r in outer] == ["first", "second"]


def test_a_pipeline_is_not_reused_on_another_device(monkeypatch):
    import hifuku.wgsl.device as device
    values = np.ones(4, dtype=np.float32)
    device.run_kernel(DOUBLE, [values], 16, 1)
    other = device.default_device().adapter.request_device_sync()
    monkeypatch.setattr(device, "_DEVICE", other)
    with device.profiling() as records:
        raw = device.run_kernel(DOUBLE, [values], 16, 1)
    assert records[0].compiled
    assert np.frombuffer(raw, dtype=np.float32).tolist() == [2.0] * 4


def test_the_cache_keeps_at_most_its_bound(monkeypatch):
    import hifuku.wgsl.device as device
    monkeypatch.setattr(device, "WGSL_PIPELINE_CACHE_SIZE", 3)
    device.clear_pipeline_cache()
    values = np.ones(4, dtype=np.float32)
    sources = [DOUBLE.replace("2.0", f"{k}.0") for k in range(5)]
    for code in sources:
        device.run_kernel(code, [values], 16, 1)
    assert device.cached_pipeline_count() == 3
    with device.profiling() as records:
        device.run_kernel(sources[-1], [values], 16, 1)     # recent: kept
        device.run_kernel(sources[0], [values], 16, 1)      # oldest: evicted
    assert [r.compiled for r in records] == [False, True]


def test_no_records_are_kept_outside_profiling():
    from hifuku.wgsl.device import profiling, run_kernel
    run_kernel(DOUBLE, [np.ones(4, dtype=np.float32)], 16, 1)
    with profiling() as records:
        pass
    assert records == []
