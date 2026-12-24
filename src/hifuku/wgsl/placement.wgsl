// Each walker read against the three anchors and placed on the chart, one
// workgroup per walker, as the CUDA walk does it (masked_sweep_device,
// restricted_root_children_device, masked_parts_strided_device,
// normalized_s_sq_device, _barycentric_device and niche_of_device).
// hifuku.wgsl.placement puts before this source the float-float library with
// ff_rsqrt, the u64 and split libraries, and the constants N_LEAVES, N_NODES,
// WORKGROUP, OUT_STRIDE, OUT_PLACE (u32), N_REF<k> (i32), the start of each packed table
// (DATA_KEYS<k>, DATA_LENGTHS<k>, DATA_LEAVES<k>), and the chart: C<k>, T<k>
// and S_COUNT<k> per anchor, ONE_MINUS_W, A_INV<i>, MBARY<i>, RHS_OFF<i>,
// P3_<i>, BIN_ORIGIN, INV_CELL, BIN_OFFSET, N_GRID, SINK, VERTEX_NICHE<k> and PLACE,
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
//
// hifuku.wgsl.placement assembles the kernel from the sections of this file.
// The section branch_score holds the bindings, the branch-score parts and the
// entry point of the branch-score placement.  The section place holds the
// placement from the three squared distances, which the quartet placement
// (quartet.wgsl, section placement) also calls.  It reads and writes the
// binding `out` of the kernel that includes it.

// @section branch_score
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

// The squared distance of a walker to anchor k, from its parts and the shared
// split count (placement_math.wgsl).
fn squared_distance(k: u32, a: vec2<f32>, b: vec2<f32>, shared_count: i32) -> vec2<f32> {
    return squared_distance_of(a, b, anchor_c(k), anchor_t(k), ONE_MINUS_W,
                               anchor_count(k), shared_count);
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
    // Every invocation runs the same number of rounds (see walker_product.wgsl).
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

// @section place
fn read_pair(w: u32, word: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(out[w * OUT_STRIDE + word]),
                     bitcast<f32>(out[w * OUT_STRIDE + word + 1u]));
}

// The barycentric coordinates, z and the niche of walker w, by the closed form
// of _barycentric_device in float-float.  The first anchor is at the origin
// of the chart.  The niche is floor((lambda - origin) / cell) as in
// niche_of_device, except that the quotient is a product by the float64
// value of 1 / cell split into two parts; the two differ only for a quotient
// within about 2^-48 relative of an integer, which is a point at a cell edge.
//
// A squared distance of zero to anchor k places the walker at vertex k
// exactly, with z zero, as anchor_triangle.barycentric_from_squared does, and
// in the niche VERTEX_NICHE<k>, which the host bins by its own arithmetic: a
// vertex lies on cell edges, where the product above can differ from the
// host's division.  Invocation 0.
fn ff_is_zero(x: vec2<f32>) -> bool {
    return (bitcast<u32>(x.x) & 0x7FFFFFFFu) == 0u && (bitcast<u32>(x.y) & 0x7FFFFFFFu) == 0u;
}

fn place(w: u32) {
    let s1 = read_pair(w, 6u);
    let s2 = read_pair(w, 14u);
    let s3 = read_pair(w, 22u);
    var lam1 = vec2<f32>(0.0, 0.0);
    var lam2 = vec2<f32>(0.0, 0.0);
    var z = vec2<f32>(0.0, 0.0);
    var niche = SINK;
    if (ff_is_zero(s1)) {
        lam1 = vec2<f32>(1.0, 0.0);
        niche = VERTEX_NICHE0;
    } else if (ff_is_zero(s2)) {
        lam2 = vec2<f32>(1.0, 0.0);
        niche = VERTEX_NICHE1;
    } else if (ff_is_zero(s3)) {
        niche = VERTEX_NICHE2;
    } else {
        let rhs0 = ff_sub(RHS_OFF0, ff_sub(s2, s1));
        let rhs1 = ff_sub(RHS_OFF1, ff_sub(s3, s1));
        let xu = ff_add(ff_mul(A_INV0, rhs0), ff_mul(A_INV1, rhs1));
        let xv = ff_add(ff_mul(A_INV2, rhs0), ff_mul(A_INV3, rhs1));
        let dxu = ff_sub(xu, P3_0);
        let dxv = ff_sub(xv, P3_1);
        lam1 = ff_add(ff_mul(MBARY0, dxu), ff_mul(MBARY1, dxv));
        lam2 = ff_add(ff_mul(MBARY2, dxu), ff_mul(MBARY3, dxv));
        z = residual_z(-ff_sub(ff_add(ff_mul(xu, xu), ff_mul(xv, xv)), s1));
        let i = ff_floor(ff_mul(ff_sub(lam1, BIN_ORIGIN), INV_CELL)) + BIN_OFFSET;
        let j = ff_floor(ff_mul(ff_sub(lam2, BIN_ORIGIN), INV_CELL)) + BIN_OFFSET;
        if (i >= 0 && i < N_GRID && j >= 0 && j < N_GRID) {
            niche = i * N_GRID + j;
        }
    }
    let row = w * OUT_STRIDE + OUT_PLACE;
    out[row] = bitcast<u32>(lam1.x);
    out[row + 1u] = bitcast<u32>(lam1.y);
    out[row + 2u] = bitcast<u32>(lam2.x);
    out[row + 3u] = bitcast<u32>(lam2.y);
    out[row + 4u] = bitcast<u32>(z.x);
    out[row + 5u] = bitcast<u32>(z.y);
    out[row + 6u] = bitcast<u32>(niche);
}
