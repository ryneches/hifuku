// The product of site likelihoods raised to their weights, in float-float.
// The host puts a float-float library, WORKGROUP (u32) and FF_LOW_PART_MIN
// (f32) before this source.  Each invocation raises one normalized site value
// m 2^E, m in [1/2, 1), to its weight by the right-to-left binary method; the
// workgroup multiplies its powers together by a tree reduction and writes one
// product.  Every value is a high part in [1/2, 1), a low part and an integer
// exponent.  A low part below FF_LOW_PART_MIN becomes zero, which keeps every
// operand of TwoSum and TwoProduct in the domain on which they are exact; see
// docs/theory/algebra/joldes2017tight-higham2002accuracy-weighted-product.py.
// Ref: joldes2017tight; muller2022formalization;
// knuth1997seminumerical (section 4.6.3, Algorithm A).

struct Part {
    hi: f32,
    lo: f32,
    exponent: i32,
    unused: i32,
}

@group(0) @binding(0) var<storage, read> sites: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> shape: array<u32>;
@group(0) @binding(3) var<storage, read_write> groups: array<Part>;

var<workgroup> group_hi: array<f32, WORKGROUP>;
var<workgroup> group_lo: array<f32, WORKGROUP>;
var<workgroup> group_exponent: array<i32, WORKGROUP>;

fn keep(m: vec2<f32>, exponent: i32) -> Part {
    let parts = frexp(m.x);
    var low = ldexp(m.y, -parts.exp);
    if (abs(low) < FF_LOW_PART_MIN) {
        low = 0.0;
    }
    return Part(parts.fract, low, exponent + parts.exp, 0);
}

fn times(a: Part, b: Part) -> Part {
    return keep(ff_mul(vec2<f32>(a.hi, a.lo), vec2<f32>(b.hi, b.lo)), a.exponent + b.exponent);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
    ff_prelude();
    var acc = Part(0.5, 0.0, 1, 0);
    if (gid.x < shape[0]) {
        let site = sites[gid.x];
        var base = Part(site.x, 0.0, i32(site.y), 0);
        var w = weights[gid.x];
        loop {
            if (w == 0u) { break; }
            if ((w & 1u) == 1u) { acc = times(acc, base); }
            w = w >> 1u;
            if (w == 0u) { break; }
            base = times(base, base);
        }
    }
    group_hi[lid] = acc.hi;
    group_lo[lid] = acc.lo;
    group_exponent[lid] = acc.exponent;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride = stride / 2u) {
        if (lid < stride) {
            let c = times(Part(group_hi[lid], group_lo[lid], group_exponent[lid], 0),
                          Part(group_hi[lid + stride], group_lo[lid + stride],
                               group_exponent[lid + stride], 0));
            group_hi[lid] = c.hi;
            group_lo[lid] = c.lo;
            group_exponent[lid] = c.exponent;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        groups[wid.x] = Part(group_hi[0], group_lo[0], group_exponent[0], 0);
    }
}
