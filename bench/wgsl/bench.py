"""Accuracy and speed of WGSL log-likelihood reductions on two workloads:

- pruning, one thread per site: Felsenstein pruning on a 32-taxon caterpillar
  tree with 20 states, power-of-two rescaling, partials in private arrays;
- pruning, one thread per site and state: the same calculation with 20
  threads per site sharing the partials in workgroup memory, the layout GPU
  likelihood libraries use.

Each variant differs only in its final stage: how the site likelihood, its
log and the sum over sites are formed.  The error is against a float64
reference computed with NumPy.  On a software adapter the sizes shrink.
"""
import math
import os
import platform
import time

import numpy as np
import wgpu

from ff_wgsl import helpers, touch

device = wgpu.utils.get_default_device()
info = device.adapter.info
software = info["adapter_type"] == "CPU"
usage = wgpu.BufferUsage.STORAGE
b_opq = device.create_buffer_with_data(data=np.zeros(1, np.uint32), usage=usage)
REPEAT = 2 if software else 10
out_lines = [f"### `{platform.system()} {platform.machine()}`: {info['device']} "
             f"({info['backend_type']}, {info['adapter_type']})"]

SUM0 = "vec4<f32>(0.0)"
FF = "return vec4<f32>(ff_add(a.xy, b.xy), 0.0, 0.0);"
F32 = "return vec4<f32>(a.x + b.x, 0.0, 0.0, 0.0);"
PROD_ID = "vec4<f32>(0.5, 0.0, 1.0, 0.0)"
PROD = "return renorm(ff_mul(a.xy, b.xy), a.z + b.z);"

# Final stages for the pruning workloads: e is the integer rescaling exponent,
# acc the float32 partials at the root, w the site weight.
STAGES = {
    "built-in log, float32 sum": (
        "barrier", "fma", "v = vec4<f32>(f32(w) * (log(site_32()) + f32(e) * LN2.x), 0.0, 0.0, 0.0);",
        SUM0, F32, False),
    "own float32 log, float-float sum": (
        "int", "fma", """let l = ff_add(vec2<f32>(log_32(site_32()), 0.0), ff_mul_f(LN2, f32(e)));
        v = vec4<f32>(ff_mul_f(l, f32(w)), 0.0, 0.0);""", SUM0, FF, False),
    "float-float log and sum, integer TwoSum": (
        "int", "fma", """let l = ff_add(log_ff(site_ff()), ff_mul_f(LN2, f32(e)));
        v = vec4<f32>(ff_mul_f(l, f32(w)), 0.0, 0.0);""", SUM0, FF, False),
    "no log, product, barrier TwoSum": (
        "barrier", "fma", """let s = renorm(site_ff(), f32(e)); var a = vec4<f32>(0.5, 0.0, 1.0, 0.0);
        for (var i: u32 = 0u; i < w; i = i + 1u) { a = renorm(ff_mul(a.xy, s.xy), a.z + s.z); }
        v = a;""", PROD_ID, PROD, True),
    "no log, product, integer TwoSum": (
        "int", "fma", """let s = renorm(site_ff(), f32(e)); var a = vec4<f32>(0.5, 0.0, 1.0, 0.0);
        for (var i: u32 = 0u; i < w; i = i + 1u) { a = renorm(ff_mul(a.xy, s.xy), a.z + s.z); }
        v = a;""", PROD_ID, PROD, True),
    "no log, product, integer TwoSum, split TwoProduct": (
        "int", "split", """let s = renorm(site_ff(), f32(e)); var a = vec4<f32>(0.5, 0.0, 1.0, 0.0);
        for (var i: u32 = 0u; i < w; i = i + 1u) { a = renorm(ff_mul(a.xy, s.xy), a.z + s.z); }
        v = a;""", PROD_ID, PROD, True),
}


def run(code, buffers, n_groups, reference, product):
    pl = device.create_compute_pipeline(
        layout="auto", compute={"module": device.create_shader_module(code=code), "entry_point": "main"})
    bs = dict(buffers)
    if "opq" in code:
        bs[7] = b_opq
    bind = device.create_bind_group(layout=pl.get_bind_group_layout(0), entries=[
        {"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in bs.items()])

    def once():
        enc = device.create_command_encoder()
        for _ in range(REPEAT):
            cp = enc.begin_compute_pass(); cp.set_pipeline(pl); cp.set_bind_group(0, bind)
            cp.dispatch_workgroups(n_groups); cp.end()
        device.queue.submit([enc.finish()])
        return device.queue.read_buffer(bs[4])
    once()
    best = math.inf
    for _ in range(3):
        t0 = time.perf_counter(); raw = once(); best = min(best, time.perf_counter() - t0)
    part = np.frombuffer(raw, dtype=np.float32).reshape(-1, 4)[:n_groups].astype(np.float64)
    if product:
        value = math.fsum((np.log(part[:, 0] + part[:, 1]) + part[:, 2] * math.log(2.0)).tolist())
    else:
        value = math.fsum(part[:, 0].tolist() + part[:, 1].tolist())
    return value - reference, 1e3 * best / REPEAT


def table(title, rows):
    out_lines.extend(["", f"**{title}**", "", "| final stage | logL error | ms per call |", "| - | -: | -: |"])
    for name, err, ms in rows:
        out_lines.append(f"| {name} | {err:+.2e} | {ms:.3f} |")


# --- pruning data -----------------------------------------------------------
S, T = 20, 32
NP = 1 << (12 if software else 16)
rng = np.random.default_rng(1)
states = rng.integers(0, S, (T, NP)).astype(np.uint32)
R1 = rng.random((S, S)); R1 /= R1.sum(1, keepdims=True)
R2 = rng.random((S, S)); R2 /= R2.sum(1, keepdims=True)
PA = (0.7 * np.eye(S) + 0.3 * R1).astype(np.float32)
PB = (0.6 * np.eye(S) + 0.4 * R2).astype(np.float32)
fr20 = rng.random(S); fr20 = (fr20 / fr20.sum()).astype(np.float32)
w2 = rng.integers(1, 5, NP).astype(np.uint32)
acc = np.eye(S)[states[0]]
for k in range(1, T):
    acc = (acc @ PA.astype(np.float64).T) * PB.astype(np.float64)[:, states[k]].T
ref_prune = math.fsum((w2 * np.log(acc @ fr20.astype(np.float64))).tolist())


def prune_buffers(n_groups):
    bs = {i: device.create_buffer_with_data(data=a, usage=usage)
          for i, a in enumerate((states.ravel(), np.concatenate([PA.ravel(), PB.ravel()]), fr20, w2))}
    bs[4] = device.create_buffer(size=16 * n_groups, usage=usage | wgpu.BufferUsage.COPY_SRC)
    return bs


DECL = f"""
@group(0) @binding(0) var<storage, read> states: array<u32>;
@group(0) @binding(1) var<storage, read> pmat: array<f32>;
@group(0) @binding(2) var<storage, read> freqs: array<f32, {S}>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<vec4<f32>>;
var<workgroup> pm: array<f32, {2 * S * S}>;
var<private> acc: array<f32, {S}>;
fn site_32() -> f32 {{
    var s: f32 = 0.0;
    for (var i: u32 = 0u; i < {S}u; i = i + 1u) {{ s = fma(freqs[i], acc[i], s); }}
    return s;
}}
fn site_ff() -> vec2<f32> {{
    var s = vec2<f32>(0.0, 0.0);
    for (var i: u32 = 0u; i < {S}u; i = i + 1u) {{ s = ff_add(s, two_prod(freqs[i], acc[i])); }}
    return s;
}}
"""

# One thread per site.
WG1 = 128
PER_SITE = DECL + f"""
var<workgroup> sh: array<vec4<f32>, {WG1}>;
fn prune(p: u32) -> i32 {{
    let n = arrayLength(&weights);
    let s0 = states[p];
    for (var i: u32 = 0u; i < {S}u; i = i + 1u) {{ acc[i] = select(0.0, 1.0, i == s0); }}
    var e: i32 = 0;
    var tmp: array<f32, {S}>;
    for (var k: u32 = 1u; k < {T}u; k = k + 1u) {{
        let st = states[k * n + p];
        var mx: f32 = 0.0;
        for (var i: u32 = 0u; i < {S}u; i = i + 1u) {{
            var t: f32 = 0.0;
            for (var j: u32 = 0u; j < {S}u; j = j + 1u) {{ t = fma(pm[i * {S}u + j], acc[j], t); }}
            tmp[i] = t * pm[{S * S}u + i * {S}u + st];
            mx = max(mx, tmp[i]);
        }}
        let fr = frexp(mx);
        for (var i: u32 = 0u; i < {S}u; i = i + 1u) {{ acc[i] = ldexp(tmp[i], -fr.exp); }}
        e = e + fr.exp;
    }}
    return e;
}}
"""


def per_site_main(mode, body, identity, combine):
    return f"""
fn combine(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {{ {combine} }}
@compute @workgroup_size({WG1})
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
    {touch(mode)}
    for (var i: u32 = lid.x; i < {2 * S * S}u; i = i + {WG1}u) {{ pm[i] = pmat[i]; }}
    workgroupBarrier();
    let p = gid.x;
    var v = {identity};
    if (p < arrayLength(&weights)) {{ let w = weights[p]; let e = prune(p); {body} }}
    sh[lid.x] = v;
    workgroupBarrier();
    for (var s: u32 = {WG1 // 2}u; s > 0u; s = s >> 1u) {{
        if (lid.x < s) {{ sh[lid.x] = combine(sh[lid.x], sh[lid.x + s]); }}
        workgroupBarrier();
    }}
    if (lid.x == 0u) {{ out[wid.x] = sh[0]; }}
}}
"""


# One thread per site and state, SPW sites per workgroup.
SPW = 8
WG2 = SPW * S
COOP = DECL + f"""
var<workgroup> accw: array<f32, {WG2}>;
var<workgroup> exw: array<i32, {SPW}>;
var<workgroup> shc: array<vec4<f32>, {SPW}>;
"""


def coop_main(mode, body, identity, combine):
    return f"""
fn combine(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {{ {combine} }}
@compute @workgroup_size({WG2})
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {{
    {touch(mode)}
    for (var i: u32 = lid.x; i < {2 * S * S}u; i = i + {WG2}u) {{ pm[i] = pmat[i]; }}
    let n = arrayLength(&weights);
    let sl = lid.x / {S}u;
    let i = lid.x % {S}u;
    let p = wid.x * {SPW}u + sl;
    accw[lid.x] = select(0.0, 1.0, i == states[p]);
    var e: i32 = 0;
    workgroupBarrier();
    for (var k: u32 = 1u; k < {T}u; k = k + 1u) {{
        let st = states[k * n + p];
        var t: f32 = 0.0;
        for (var j: u32 = 0u; j < {S}u; j = j + 1u) {{ t = fma(pm[i * {S}u + j], accw[sl * {S}u + j], t); }}
        t = t * pm[{S * S}u + i * {S}u + st];
        workgroupBarrier();
        accw[lid.x] = t;
        workgroupBarrier();
        if (i == 0u) {{
            var mx: f32 = 0.0;
            for (var j: u32 = 0u; j < {S}u; j = j + 1u) {{ mx = max(mx, accw[sl * {S}u + j]); }}
            exw[sl] = frexp(mx).exp;
        }}
        workgroupBarrier();
        let ex = exw[sl];
        accw[lid.x] = ldexp(accw[lid.x], -ex);
        e = e + ex;
        workgroupBarrier();
    }}
    if (i == 0u) {{
        for (var j: u32 = 0u; j < {S}u; j = j + 1u) {{ acc[j] = accw[sl * {S}u + j]; }}
        let w = weights[p];
        var v = {identity};
        {body}
        shc[sl] = v;
    }}
    workgroupBarrier();
    if (lid.x == 0u) {{
        var r = shc[0];
        for (var q: u32 = 1u; q < {SPW}u; q = q + 1u) {{ r = combine(r, shc[q]); }}
        out[wid.x] = r;
    }}
}}
"""


printed = 0
for title, decl, main, n_groups in (
        (f"Pruning, one thread per site: {NP:,} sites, {T} taxa, {S} states", PER_SITE, per_site_main, NP // WG1),
        (f"Pruning, one thread per site and state: {NP:,} sites, {T} taxa, {S} states", COOP, coop_main, NP // SPW)):
    rows = []
    bufs = prune_buffers(n_groups)
    for name, (mode, prod, body, ident, comb, is_prod) in STAGES.items():
        code = helpers(mode, prod) + decl + main(mode, body, ident, comb)
        try:
            err, ms = run(code, bufs, n_groups, ref_prune, is_prod)
            rows.append((name, err, ms))
        except Exception as exc:
            out_lines.append(f"\n{name}: failed, {type(exc).__name__}: {str(exc)[:200]}")
    table(title, rows)
    print("\n".join(out_lines[printed:]), flush=True)
    printed = len(out_lines)

if os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write("\n".join(out_lines) + "\n\n")
