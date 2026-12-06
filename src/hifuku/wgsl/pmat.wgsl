// Transition matrices P(t) = I + D^(-1/2) U diag(expm1(lambda t)) U^T D^(1/2)
// in float-float, one matrix per workgroup, each entry rounded to float32
// and clamped at zero.  hifuku.wgsl.pmat puts before this file the float-float
// expm1, the constants S and WORKGROUP, and the start of each array in
// `model` (MODEL_*).  `model` holds the high and low float32 parts of U,
// lambda and R_ij = sqrt(pi_j / pi_i), each from its float64 value.
// The bound is in docs/theory/algebra/joldes2017tight-higham2002accuracy-expm1.py.

@group(0) @binding(0) var<storage, read> model: array<u32>;
@group(0) @binding(1) var<storage, read> lengths: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

var<workgroup> e: array<vec2<f32>, 20>;

fn pair(hi: u32, lo: u32, k: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(model[hi + k]), bitcast<f32>(model[lo + k]));
}

// Workgroup (x, y) of an (X, Y) grid rebuilds matrix x + y X, so that a walk's
// matrices can pass the per-dimension limit of a dispatch.  A workgroup past
// the last matrix returns at once; the test is the same for every invocation
// of a workgroup, so the barrier below stays in uniform control flow.  A
// masked rebuild (hifuku.wgsl.pmat.kernel_source) also returns at once for a
// matrix that it leaves as it is, by a test of the same kind.
@compute @workgroup_size(WORKGROUP)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>,
        @builtin(local_invocation_index) lid: u32) {
    ff_prelude();
    let b = wid.x + wid.y * groups.x;
    if (b >= arrayLength(&lengths)) { return; }
    let t = lengths[b];
    if (lid < S) {
        e[lid] = ff_expm1(ff_mul_f(pair(MODEL_LAMBDA_HI, MODEL_LAMBDA_LO, lid), t));
    }
    workgroupBarrier();
    for (var idx = lid; idx < S * S; idx = idx + WORKGROUP) {
        let i = idx / S;
        let j = idx % S;
        var acc = vec2<f32>(0.0, 0.0);
        for (var l = 0u; l < S; l = l + 1u) {
            let term = ff_mul(ff_mul(pair(MODEL_U_HI, MODEL_U_LO, i * S + l), e[l]),
                              pair(MODEL_U_HI, MODEL_U_LO, j * S + l));
            acc = ff_add(acc, term);
        }
        var v = ff_mul(acc, pair(MODEL_R_HI, MODEL_R_LO, idx));
        if (i == j) { v = ff_add(v, vec2<f32>(1.0, 0.0)); }
        out[b * S * S + idx] = max(v.x, 0.0);
    }
}
