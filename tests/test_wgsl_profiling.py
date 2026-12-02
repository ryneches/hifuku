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


def test_no_records_are_kept_outside_profiling():
    from hifuku.wgsl.device import profiling, run_kernel
    run_kernel(DOUBLE, [np.ones(4, dtype=np.float32)], 16, 1)
    with profiling() as records:
        pass
    assert records == []
