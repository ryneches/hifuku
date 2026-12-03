// Each walker read against the three anchors and placed on the chart, one
// workgroup per walker, as the CUDA walk does it (masked_sweep_device,
// restricted_root_children_device, masked_parts_strided_device,
// normalized_s_sq_device, _barycentric_device and niche_of_device).
// hifuku.wgsl.placement puts before this source the float-float library with
// ff_rsqrt, the u64 and split libraries, and the constants N_LEAVES, N_NODES,
// WORKGROUP, OUT_STRIDE (u32), N_REF<k> (i32), the start of each packed table
// (DATA_KEYS<k>, DATA_LENGTHS<k>, DATA_LEAVES<k>), and the chart: C<k>, T<k>
// and S_COUNT<k> per anchor, ONE_MINUS_W, A_INV<i>, MBARY<i>, RHS_OFF<i>,
// P3_<i>, BIN_ORIGIN, INV_CELL, BIN_OFFSET, N_GRID, SINK, Z_FLOOR and PLACE,
// which is false when only the parts are wanted.
//
// A walker's state is the archive's flat row of 4 N_NODES float32 values,
// with the root at node N_NODES - 1, and its post-order comes from the
// traversal kernel.  For each anchor, invocation 0 fills the masked clade value
// and the float32 run length of every node and finds the restricted root; the
// invocations take the edges in strides and add A = sum l^2 and B = sum l l_ref
// in float-float, and the shared and split counts; invocation 0 adds the
// invocations' parts in invocation order.
// The bound is in docs/theory/algebra/higham2002accuracy-kuhner1994-residual-rounding.py.
// Ref: kuhner1994branch; robinson1981rf.

@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> states: array<f32>;
@group(0) @binding(2) var<storage, read> orders: array<i32>;      // (walker, row, 3)
@group(0) @binding(3) var<storage, read_write> out: array<u32>;   // OUT_STRIDE words per walker
@group(0) @binding(4) var<storage, read_write> scratch: array<u32>; // clade (2) and run (1) per node

var<workgroup> part_a: array<vec2<f32>, WORKGROUP>;
var<workgroup> part_b: array<vec2<f32>, WORKGROUP>;
var<workgroup> part_shared: array<i32, WORKGROUP>;
var<workgroup> part_split: array<i32, WORKGROUP>;
var<workgroup> seat: vec2<i32>;
var<workgroup> full_value: vec2<u32>;

fn link(w: u32, block: u32, node: u32) -> i32 {
    return i32(round(states[(w * 4u + block) * N_NODES + node]));
}

fn edge_length(w: u32, node: u32) -> f32 {
    // The root has no edge; its length in the state is not read.
    return select(states[(w * 4u + 3u) * N_NODES + node], 0.0, node == N_NODES - 1u);
}

fn slot(w: u32, node: u32) -> u32 {
    return (w * N_NODES + node) * 3u;
}

fn clade(w: u32, node: u32) -> vec2<u32> {
    let at = slot(w, node);
    return vec2<u32>(scratch[at], scratch[at + 1u]);
}

fn run(w: u32, node: u32) -> f32 {
    return bitcast<f32>(scratch[slot(w, node) + 2u]);
}

fn set_node(w: u32, node: u32, value: vec2<u32>, length: f32) {
    let at = slot(w, node);
    scratch[at] = value.x;
    scratch[at + 1u] = value.y;
    scratch[at + 2u] = bitcast<u32>(length);
}

fn is_zero(x: vec2<u32>) -> bool {
    return x.x == 0u && x.y == 0u;
}

// The chart constants of anchor k: C, the anchor's squared split-length sum;
// T = w / rf_max (zero when rf_max <= 0); the split count 2 n_shared - 3.
fn anchor_c(k: u32) -> vec2<f32> {
    if (k == 0u) { return C0; }
    if (k == 1u) { return C1; }
    return C2;
}

fn anchor_t(k: u32) -> vec2<f32> {
    if (k == 0u) { return T0; }
    if (k == 1u) { return T1; }
    return T2;
}

fn anchor_count(k: u32) -> i32 {
    if (k == 0u) { return S_COUNT0; }
    if (k == 1u) { return S_COUNT1; }
    return S_COUNT2;
}

// The squared distance (1 - w)(1 - min(1, B / sqrt(A C))) + w rf / rf_max,
// clamped at zero, as normalized_s_sq_device forms it, in float-float with
// the cosine B rsqrt(A) rsqrt(C).
fn squared_distance(k: u32, a: vec2<f32>, b: vec2<f32>, n_shared: i32) -> vec2<f32> {
    let c = anchor_c(k);
    var cosine = vec2<f32>(0.0, 0.0);
    if (a.x > 0.0 && c.x > 0.0) {
        cosine = ff_mul(ff_mul(b, ff_rsqrt(a)), ff_rsqrt(c));
    }
    if (cosine.x > 1.0 || (cosine.x == 1.0 && cosine.y > 0.0)) {
        cosine = vec2<f32>(1.0, 0.0);
    }
    let rf = 2 * anchor_count(k) - 2 * n_shared;
    var s2 = ff_add(ff_mul(ONE_MINUS_W, ff_add(vec2<f32>(1.0, 0.0), -cosine)),
                    ff_mul_f(anchor_t(k), f32(rf)));
    if (s2.x < 0.0 || (s2.x == 0.0 && s2.y < 0.0)) {
        s2 = vec2<f32>(0.0, 0.0);
    }
    return s2;
}

fn table(k: u32) -> vec4<u32> {
    // keys, lengths, leaves, count
    if (k == 0u) { return vec4<u32>(DATA_KEYS0, DATA_LENGTHS0, DATA_LEAVES0, u32(N_REF0)); }
    if (k == 1u) { return vec4<u32>(DATA_KEYS1, DATA_LENGTHS1, DATA_LEAVES1, u32(N_REF1)); }
    return vec4<u32>(DATA_KEYS2, DATA_LENGTHS2, DATA_LEAVES2, u32(N_REF2));
}

// The masked sweep and the restricted root of walker w against anchor k.
// Invocation 0.
fn sweep(w: u32, k: u32) {
    let t = table(k);
    for (var i = 0u; i < N_LEAVES; i = i + 1u) {
        set_node(w, i, vec2<u32>(data[t.z + 2u * i], data[t.z + 2u * i + 1u]), edge_length(w, i));
    }
    let first = w * (N_LEAVES - 1u) * 3u;
    for (var i = 0u; i < N_LEAVES - 1u; i = i + 1u) {
        let v = u32(orders[first + 3u * i]);
        let l = u32(orders[first + 3u * i + 1u]);
        let r = u32(orders[first + 3u * i + 2u]);
        let x_l = clade(w, l);
        let x_r = clade(w, r);
        let x = combine_leaf_values(x_l, x_r);
        var below = 0.0;
        if (!is_zero(x_l) && u64_eq(x_l, x)) {
            below = run(w, l);
        } else if (!is_zero(x_r) && u64_eq(x_r, x)) {
            below = run(w, r);
        }
        set_node(w, v, x, edge_length(w, v) + below);
    }
    let full = clade(w, N_NODES - 1u);
    var at = N_NODES - 1u;
    loop {
        if (at < N_LEAVES) { break; }
        let lc = u32(link(w, 1u, at));
        let rc = u32(link(w, 2u, at));
        if (u64_eq(clade(w, lc), full)) {
            at = lc;
        } else if (u64_eq(clade(w, rc), full)) {
            at = rc;
        } else {
            break;
        }
    }
    seat = vec2<i32>(link(w, 1u, at), link(w, 2u, at));
    full_value = full;
}

// The parts of walker w against anchor k, written to its output row.
fn read_anchor(w: u32, k: u32, lid: u32) {
    if (lid == 0u) { sweep(w, k); }
    // The sweep writes the storage scratch, which every invocation then
    // reads; workgroupBarrier orders only workgroup memory (seat, full_value),
    // so storageBarrier orders the scratch (w3c2026wgsl, section 14.5).
    workgroupBarrier();
    storageBarrier();
    let t = table(k);
    let full = full_value;
    let rc1 = u32(seat.x);
    let rc2 = u32(seat.y);
    var a = vec2<f32>(0.0, 0.0);
    var b = vec2<f32>(0.0, 0.0);
    var n_shared = 0i;
    var n_split = 0i;
    // Every invocation runs the same number of rounds (see walker_peel.wgsl).
    for (var round = 0u; round < (N_NODES - 1u + WORKGROUP - 1u) / WORKGROUP; round = round + 1u) {
        let v = round * WORKGROUP + lid;
        if (v >= N_NODES - 1u) { continue; }
        let x = clade(w, v);
        if (is_zero(x) || u64_eq(x, full)) { continue; }
        let p = link(w, 0u, v);
        if (p >= 0 && u64_eq(clade(w, u32(p)), x)) { continue; }   // the run continues above
        if (v == rc2) { continue; }                                 // merged into rc1
        var length = vec2<f32>(run(w, v), 0.0);
        if (v == rc1) { length = ff_add(length, vec2<f32>(run(w, rc2), 0.0)); }
        let key = split_key(x, full);
        a = ff_add(a, ff_mul(length, length));
        n_split = n_split + 1;
        let idx = ref_index(key, t.x, i32(t.w));
        if (idx >= 0) {
            b = ff_add(b, ff_mul_f(length, bitcast<f32>(data[t.y + u32(idx)])));
            n_shared = n_shared + 1;
        }
    }
    part_a[lid] = a;
    part_b[lid] = b;
    part_shared[lid] = n_shared;
    part_split[lid] = n_split;
    workgroupBarrier();
    if (lid == 0u) {
        var a_total = vec2<f32>(0.0, 0.0);
        var b_total = vec2<f32>(0.0, 0.0);
        var shared_total = 0i;
        var split_total = 0i;
        for (var i = 0u; i < WORKGROUP; i = i + 1u) {
            a_total = ff_add(a_total, part_a[i]);
            b_total = ff_add(b_total, part_b[i]);
            shared_total = shared_total + part_shared[i];
            split_total = split_total + part_split[i];
        }
        let row = w * OUT_STRIDE + 8u * k;
        out[row] = bitcast<u32>(a_total.x);
        out[row + 1u] = bitcast<u32>(a_total.y);
        out[row + 2u] = bitcast<u32>(b_total.x);
        out[row + 3u] = bitcast<u32>(b_total.y);
        out[row + 4u] = bitcast<u32>(shared_total);
        out[row + 5u] = bitcast<u32>(split_total);
        if (PLACE) {
            let s2 = squared_distance(k, a_total, b_total, shared_total);
            out[row + 6u] = bitcast<u32>(s2.x);
            out[row + 7u] = bitcast<u32>(s2.y);
        }
    }
    // The next anchor's sweep overwrites the scratch that every invocation
    // read above.
    workgroupBarrier();
    storageBarrier();
}

fn ff_sub(x: vec2<f32>, y: vec2<f32>) -> vec2<f32> {
    return ff_add(x, -y);
}

// floor() of a float-float value: the high part's floor, one lower when the
// high part is an integer and the low part is negative.
fn ff_floor(q: vec2<f32>) -> i32 {
    var f = floor(q.x);
    if (f == q.x && q.y < 0.0) {
        f = f - 1.0;
    }
    return i32(f);
}

fn read_pair(w: u32, word: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(out[w * OUT_STRIDE + word]),
                     bitcast<f32>(out[w * OUT_STRIDE + word + 1u]));
}

// The barycentric coordinates, z and the niche of walker w, as
// _barycentric_device and niche_of_device form them, in float-float.  The
// first anchor is at the origin of the chart.  Invocation 0.
fn place(w: u32) {
    let s1 = read_pair(w, 6u);
    let s2 = read_pair(w, 14u);
    let s3 = read_pair(w, 22u);
    let rhs0 = ff_sub(RHS_OFF0, ff_sub(s2, s1));
    let rhs1 = ff_sub(RHS_OFF1, ff_sub(s3, s1));
    let xu = ff_add(ff_mul(A_INV0, rhs0), ff_mul(A_INV1, rhs1));
    let xv = ff_add(ff_mul(A_INV2, rhs0), ff_mul(A_INV3, rhs1));
    let dxu = ff_sub(xu, P3_0);
    let dxv = ff_sub(xv, P3_1);
    let lam1 = ff_add(ff_mul(MBARY0, dxu), ff_mul(MBARY1, dxv));
    let lam2 = ff_add(ff_mul(MBARY2, dxu), ff_mul(MBARY3, dxv));
    let neg_c = -ff_sub(ff_add(ff_mul(xu, xu), ff_mul(xv, xv)), s1);
    // Below 2^-60, z is returned as zero; the bound carries 2^-60 in z^2.
    var z = vec2<f32>(0.0, 0.0);
    if (neg_c.x >= Z_FLOOR) {
        z = ff_mul(neg_c, ff_rsqrt(neg_c));
    }
    let i = ff_floor(ff_mul(ff_sub(lam1, BIN_ORIGIN), INV_CELL)) + BIN_OFFSET;
    let j = ff_floor(ff_mul(ff_sub(lam2, BIN_ORIGIN), INV_CELL)) + BIN_OFFSET;
    var niche = SINK;
    if (i >= 0 && i < N_GRID && j >= 0 && j < N_GRID) {
        niche = i * N_GRID + j;
    }
    let row = w * OUT_STRIDE + 24u;
    out[row] = bitcast<u32>(lam1.x);
    out[row + 1u] = bitcast<u32>(lam1.y);
    out[row + 2u] = bitcast<u32>(lam2.x);
    out[row + 3u] = bitcast<u32>(lam2.y);
    out[row + 4u] = bitcast<u32>(z.x);
    out[row + 5u] = bitcast<u32>(z.y);
    out[row + 6u] = bitcast<u32>(niche);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
    ff_prelude();
    for (var k = 0u; k < 3u; k = k + 1u) {
        read_anchor(wid.x, k, lid);
    }
    if (PLACE && lid == 0u) {
        place(wid.x);
    }
}
