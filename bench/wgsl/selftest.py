"""Check, on the device that runs it, the floating-point primitives that a
float-float (double-single) WGSL kernel relies on.

Each error-free transformation must return the rounded result and its exact
error: a + b == s + e, or a * b == p + e, with no rounding.  Exactness is
checked with math.fsum, which is exact, so the check does not depend on the
precision of the host's long double.  The built-in log is checked for its
error in units in the last place (ULP), and for bias.
"""
import math
import os
import platform

import numpy as np
import wgpu

from ff_wgsl import RUNTIME, SUM_MODES, helpers, touch

device = wgpu.utils.get_default_device()
info = device.adapter.info
usage = wgpu.BufferUsage.STORAGE
N = 1 << 16

SUM_NAMES = {
    "plain": "TwoSum as written",
    "barrier": "TwoSum, barrier on three intermediates",
    "full": "TwoSum, barrier on every intermediate",
    "one": "TwoSum, times a runtime 1.0",
    "select": "TwoSum, runtime select",
    "fast": "FastTwoSum, barrier on every intermediate",
    "fast-op": "FastTwoSum, operands through the barrier before select",
    "fast-branch": "FastTwoSum, operands ordered by a branch",
    "int": "TwoSum in integers",
}
TESTS = [(SUM_NAMES[m], m, "fma", "out[p] = two_sum(a, b);", "sum") for m in SUM_MODES] + [
    ("TwoProduct with fma", "int", "fma", "out[p] = two_prod(a, b);", "prod"),
    ("TwoProduct, bit split", "int", "split", "out[p] = two_prod(a, b);", "prod"),
    ("built-in log", "int", "fma", "out[p] = vec2<f32>(log(a), 0.0);", "log"),
    ("division a / b", "int", "fma", "out[p] = vec2<f32>(a / b, 0.0);", "div"),
]

rng = np.random.default_rng(7)
mag = rng.random(N) + 0.5
a = (mag * np.exp2(rng.integers(-20, 21, N))).astype(np.float32)
b = ((rng.random(N) + 0.5) * np.exp2(rng.integers(-20, 21, N))
     * rng.choice([-1.0, 1.0], N)).astype(np.float32)
# A quarter of the pairs nearly cancel, where TwoSum is most fragile.
q = N // 4
b[:q] = (-a[:q].astype(np.float64) * (1 + rng.normal(0, 1e-6, q))).astype(np.float32)
pos = (rng.random(N) * 0.999 + 1e-3).astype(np.float32)   # inputs for log


def run(mode, prod, body, x, y):
    code = helpers(mode, prod) + f"""
@group(0) @binding(0) var<storage, read> xa: array<f32>;
@group(0) @binding(1) var<storage, read> xb: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let p = gid.x;
    {touch(mode)}
    if (p < arrayLength(&xa)) {{ let a = xa[p]; let b = xb[p]; {body} }}
}}"""
    pl = device.create_compute_pipeline(layout="auto", compute={
        "module": device.create_shader_module(code=code), "entry_point": "main"})
    bufs = {0: device.create_buffer_with_data(data=x, usage=usage),
            1: device.create_buffer_with_data(data=y, usage=usage),
            2: device.create_buffer(size=8 * N, usage=usage | wgpu.BufferUsage.COPY_SRC)}
    if "binding(7)" in code:
        bufs[7] = device.create_buffer_with_data(data=RUNTIME, usage=usage)
    bind = device.create_bind_group(layout=pl.get_bind_group_layout(0), entries=[
        {"binding": i, "resource": {"buffer": bb, "offset": 0, "size": bb.size}} for i, bb in bufs.items()])
    enc = device.create_command_encoder(); cp = enc.begin_compute_pass()
    cp.set_pipeline(pl); cp.set_bind_group(0, bind); cp.dispatch_workgroups(N // 64); cp.end()
    device.queue.submit([enc.finish()])
    return np.frombuffer(device.queue.read_buffer(bufs[2]), dtype=np.float32).reshape(N, 2)


def ulps(got, exact):
    return (got.astype(np.float64) - exact) / np.spacing(np.abs(exact).astype(np.float32)).astype(np.float64)


lines = [f"### `{platform.system()} {platform.machine()}`: {info['device']} "
         f"({info['backend_type']}, {info['adapter_type']})", "",
         "| primitive | result |", "| - | - |"]
for name, mode, prod, body, kind in TESTS:
    try:
        x, y = (pos, pos) if kind == "log" else (a, b)
        r = run(mode, prod, body, x, y)
    except Exception as exc:                      # a shader the device rejects
        lines.append(f"| {name} | failed to run: {type(exc).__name__} |")
        continue
    X, Y = x.astype(np.float64), y.astype(np.float64)
    hi, lo = r[:, 0].astype(np.float64), r[:, 1].astype(np.float64)
    if kind in ("sum", "prod"):
        exact = X + Y if kind == "sum" else X * Y           # both exact in float64 here
        terms = ([X, Y] if kind == "sum" else [exact])
        ok = np.array([math.fsum([*(t[i] for t in terms), -hi[i], -lo[i]]) == 0.0
                       for i in range(N)])
        canc = ok[:q].mean() if kind == "sum" else None
        msg = f"exact in {100 * ok.mean():.2f}% of pairs"
        if canc is not None:
            msg += f" ({100 * canc:.2f}% of nearly cancelling pairs)"
        lines.append(f"| {name} | {'**exact**' if ok.all() else '**not exact**'}: {msg} |")
    elif kind == "log":
        # WGSL bounds log by an absolute error in [0.5, 2] and in ULP outside it.
        exact = np.log(X)
        d = r[:, 0].astype(np.float64) - exact
        near = X >= 0.5
        u = ulps(r[~near, 0], exact[~near])
        lines.append(f"| {name} | in [0.5, 1]: absolute error {np.abs(d[near]).max():.1e} at most, "
                     f"mean {d[near].mean():+.1e} (bias); below 0.5: {np.abs(u).max():.2f} ULP at most, "
                     f"mean {u.mean():+.3f} ULP |")
    else:
        u = ulps(r[:, 0], X / Y)
        lines.append(f"| {name} | error {np.abs(u).max():.2f} ULP at most, "
                     f"mean {u.mean():+.3f} ULP (bias) |")

text = "\n".join(lines) + "\n"
print(text)
if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(text + "\n")
