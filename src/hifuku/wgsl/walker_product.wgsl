// The log-likelihood fitness of each walker, from its site values, one
// workgroup per walker.  hifuku.wgsl.walker puts before this source a
// float-float library, fitness.wgsl with its constants, and these constants:
// N_PATTERNS, WORKGROUP (u32) and FF_LOW_PART_MIN (f32), and the offsets of
// the packed inputs.
//
// walker_peel.wgsl writes the site value m 2^E of each pattern.  Invocation lid
// takes patterns lid, lid + WORKGROUP, ...  It raises each site value to the
// pattern's weight by the right-to-left binary method and multiplies the power
// into its running product, in float-float, as product.wgsl does.  The
// workgroup reduces the running products by a tree, and invocation 0 writes
// the product and the fitness fl32(log(h) + E ln 2).  The bound is in
// docs/theory/algebra/joldes2017tight-higham2002accuracy-walker-fitness.py.
// Ref: joldes2017tight; muller2022formalization; knuth1997seminumerical
// (section 4.6.3, Algorithm A); w3c2026wgsl (section 15.7.4.1, log).

struct Part {
    hi: f32,
    lo: f32,
    exponent: i32,
    flag: u32,
}

struct WalkerOut {
    hi: f32,
    lo: f32,
    exponent: i32,
    flag: u32,
    fitness: f32,
    unused0: u32,
    unused1: u32,
    unused2: u32,
}

// The packed inputs of the peel; only the weights, from INPUT_WEIGHTS, are read.
@group(0) @binding(0) var<storage, read> inputs: array<u32>;
// params[0] is the number of rows per walker, K, and params[1] the row k:
// walker w reads row w K + k of `sites`.
@group(0) @binding(1) var<storage, read> params: array<u32>;
// Four words per (row, pattern), as walker_peel.wgsl writes them.
@group(0) @binding(2) var<storage, read> sites: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<WalkerOut>;

var<workgroup> group_hi: array<f32, WORKGROUP>;
var<workgroup> group_lo: array<f32, WORKGROUP>;
var<workgroup> group_exponent: array<i32, WORKGROUP>;
var<workgroup> group_flag: array<u32, WORKGROUP>;

// A value with its high part brought to [1/2, 1), and a low part below
// FF_LOW_PART_MIN set to zero.  An exponent past EXPONENT_LIMIT sets the flag.
fn keep(m: vec2<f32>, exponent: i32, flag: u32) -> Part {
    let parts = frexp(m.x);
    var low = ldexp(m.y, -parts.exp);
    if (abs(low) < FF_LOW_PART_MIN) {
        low = 0.0;
    }
    let e = exponent + parts.exp;
    return Part(parts.fract, low, e, flag | select(0u, 1u, past_limit(e)));
}

fn times(a: Part, b: Part) -> Part {
    return keep(ff_mul(vec2<f32>(a.hi, a.lo), vec2<f32>(b.hi, b.lo)),
                a.exponent + b.exponent, a.flag | b.flag);
}

fn site_at(row: u32, p: u32) -> Part {
    let at = 4u * (row * N_PATTERNS + p);
    return Part(bitcast<f32>(sites[at]), bitcast<f32>(sites[at + 1u]),
                bitcast<i32>(sites[at + 2u]), sites[at + 3u]);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
    ff_prelude();
    let w = wid.x;
    let row = w * params[0] + params[1];
    var acc = Part(0.5, 0.0, 1, 0u);
    // Every invocation runs the same number of rounds and skips a pattern
    // past the end inside the loop, as the peel does.
    for (var round = 0u; round < (N_PATTERNS + WORKGROUP - 1u) / WORKGROUP; round = round + 1u) {
        let p = round * WORKGROUP + lid;
        if (p >= N_PATTERNS) { continue; }
        var base = site_at(row, p);
        var weight = inputs[INPUT_WEIGHTS + p];
        loop {
            if (weight == 0u) { break; }
            if ((weight & 1u) == 1u) { acc = times(acc, base); }
            weight = weight >> 1u;
            if (weight == 0u) { break; }
            base = times(base, base);
        }
    }
    group_hi[lid] = acc.hi;
    group_lo[lid] = acc.lo;
    group_exponent[lid] = acc.exponent;
    group_flag[lid] = acc.flag;
    workgroupBarrier();
    for (var stride = WORKGROUP / 2u; stride > 0u; stride = stride / 2u) {
        if (lid < stride) {
            let c = times(Part(group_hi[lid], group_lo[lid], group_exponent[lid], group_flag[lid]),
                          Part(group_hi[lid + stride], group_lo[lid + stride],
                               group_exponent[lid + stride], group_flag[lid + stride]));
            group_hi[lid] = c.hi;
            group_lo[lid] = c.lo;
            group_exponent[lid] = c.exponent;
            group_flag[lid] = c.flag;
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let e = group_exponent[0];
        out[w] = WalkerOut(group_hi[0], group_lo[0], e, group_flag[0],
                           fitness_of(group_hi[0], e), 0u, 0u, 0u);
    }
}
