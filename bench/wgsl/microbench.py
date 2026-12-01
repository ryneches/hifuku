"""The cost and accuracy of float-float addition under each TwoSum defense.

Each thread adds K pseudo-random float32 terms of varied magnitude and sign,
generated on the device by a PCG hash so that memory traffic does not hide the
arithmetic.  The host repeats the hash for a sample of threads and compares
each float-float sum with math.fsum of the same terms.  A float-float sum that
works keeps a relative error near 2^-44; one whose TwoSum the compiler has
broken falls to float32 accuracy, near 2^-24.
"""
import math
import os
import platform
import time

import numpy as np
import wgpu

from ff_wgsl import RUNTIME, SUM_MODES, helpers, touch

device = wgpu.utils.get_default_device()
info = device.adapter.info
software = info["adapter_type"] == "CPU"
usage = wgpu.BufferUsage.STORAGE
THREADS = 1 << (12 if software else 16)
K = 256 if software else 1024
REPEAT = 2 if software else 5
CHECK = 256

HASH = """
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}
// A float32 term: 24 random bits, a sign, and a scale from 2^-8 to 2^7.
fn term(t: u32, k: u32) -> f32 {
    let h = pcg(t * 1024u + k);
    let m = f32(h >> 8u) * 5.9604645e-8;
    let sgn = select(1.0, -1.0, (h & 16u) != 0u);
    return sgn * ldexp(m, i32(h & 15u) - 8);
}
"""


def pcg(v):
    s = (v * np.uint32(747796405) + np.uint32(2891336453)).astype(np.uint32)
    w = (((s >> ((s >> np.uint32(28)) + np.uint32(4))) ^ s) * np.uint32(277803737)).astype(np.uint32)
    return (w >> np.uint32(22)) ^ w


def terms(t):
    with np.errstate(over="ignore"):
        h = pcg(np.uint32(t) * np.uint32(1024) + np.arange(K, dtype=np.uint32))
    m = (h >> np.uint32(8)).astype(np.float32) * np.float32(5.9604645e-8)
    sgn = np.where((h & np.uint32(16)) != 0, np.float32(-1.0), np.float32(1.0))
    return (sgn * np.ldexp(m, (h & np.uint32(15)).astype(np.int32) - 8)).astype(np.float32)


def kernel(mode):
    if mode == "float32":
        body = "var s: f32 = 0.0; for (var k: u32 = 0u; k < KU; k = k + 1u) { s = s + term(t, k); } out[t] = vec2<f32>(s, 0.0);"
        head, tch = "", ""
    else:
        body = ("var s = vec2<f32>(0.0, 0.0); for (var k: u32 = 0u; k < KU; k = k + 1u) "
                "{ s = ff_add(s, vec2<f32>(term(t, k), 0.0)); } out[t] = s;")
        head, tch = helpers(mode, "split"), touch(mode)
    return head + HASH + f"""
const KU: u32 = {K}u;
@group(0) @binding(0) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    {tch}
    let t = gid.x;
    {body}
}}"""


ref = np.array([math.fsum(terms(t).astype(np.float64).tolist()) for t in range(CHECK)])
lines = [f"### `{platform.system()} {platform.machine()}`: {info['device']} "
         f"({info['backend_type']}, {info['adapter_type']})", "",
         f"**Float-float addition: {THREADS:,} threads, {K} terms each**", "",
         "| TwoSum | largest relative error | ms per call | time relative to float32 |",
         "| - | -: | -: | -: |"]
base = None
for mode in ("float32",) + SUM_MODES:
    code = kernel(mode)
    try:
        pl = device.create_compute_pipeline(layout="auto", compute={
            "module": device.create_shader_module(code=code), "entry_point": "main"})
    except Exception as exc:
        lines.append(f"| {mode} | failed to compile: {type(exc).__name__} | | |")
        continue
    bufs = {0: device.create_buffer(size=8 * THREADS, usage=usage | wgpu.BufferUsage.COPY_SRC)}
    if "binding(7)" in code:
        bufs[7] = device.create_buffer_with_data(data=RUNTIME, usage=usage)
    bind = device.create_bind_group(layout=pl.get_bind_group_layout(0), entries=[
        {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in bufs.items()])

    def once():
        enc = device.create_command_encoder()
        for _ in range(REPEAT):
            cp = enc.begin_compute_pass(); cp.set_pipeline(pl); cp.set_bind_group(0, bind)
            cp.dispatch_workgroups(THREADS // 64); cp.end()
        device.queue.submit([enc.finish()])
        return device.queue.read_buffer(bufs[0])
    once()
    best = math.inf
    for _ in range(3):
        t0 = time.perf_counter(); raw = once(); best = min(best, time.perf_counter() - t0)
    ms = 1e3 * best / REPEAT
    r = np.frombuffer(raw, dtype=np.float32).reshape(THREADS, 2)[:CHECK].astype(np.float64)
    err = np.abs((r[:, 0] + r[:, 1]) - ref) / np.abs(ref)
    base = ms if mode == "float32" else base
    lines.append(f"| {mode} | {err.max():.1e} | {ms:.3f} | {ms / base:.1f}x |")

text = "\n".join(lines) + "\n"
print(text)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(text + "\n")
