// The quartet distance from each walker to the three anchors of a chart, in
// two dispatches, as the CUDA walk computes it in one kernel
// (hifuku.metric.quartet_device).  hifuku/wgsl/placement.py assembles each
// kernel from the sections of this file.
//
// - The column dispatch (section columns) reads each quartet of the placement
//   sample of the gene from the walker's tree, by the parent walk, one column
//   for each invocation.  It writes the topology, the central length c_q and
//   the total length c_q + p_q of each column to `cols`.
// - The placement dispatch (section placement) adds the totals to s_T, the
//   mean total quartet length of the walker, forms the scaled lengths
//   x_q = (k / s_T) c_q, adds the Jensen-Shannon divergences against each
//   anchor, and places the walker with the squared distances
//   d^2 = (1 - rho) d_shape^2 + rho H^2.
//
// The pair dispatch (section pairs, assembled by hifuku/wgsl/pairs.py) adds
// the divergences of two trees of a set to each other, for each listed pair,
// from columns that the host reads.
//
// The anchors do not change during a survey, so the host computes the
// topology and the scaled length of each quartet of each anchor once
// (QuartetMetric.anchor_table).  A packed data buffer holds them, with the
// leaf node of each taxon of each quartet: DATA_LEAVES (u32, 4 N_QUARTETS),
// DATA_ANCHOR_TOP (i32, 3 N_QUARTETS) and DATA_ANCHOR_X (f32, 3 N_QUARTETS).
//
// The buffer `cols` holds three planes of N_QUARTETS words for each walker:
// cols[(3 w + f) N_QUARTETS + q], with f = 0 for the topology (i32, -1 when
// c_q = 0), f = 1 for c_q and f = 2 for c_q + p_q (f32).
//
// Every step is float32, with the WGSL functions log and exp, whose accuracy
// the float32 bound of hifuku.precision.quartet_squared_distance_error takes
// from the WGSL specification.  Each sum over the sample has a fixed order:
// invocation i adds the terms i, i + WORKGROUP, i + 2 WORKGROUP, ... in a
// chain, and a tree of log2 WORKGROUP levels adds the partial sums.  So two
// runs give the same bits, and the reduction depth of the bound is
// hifuku.precision.quartet_reduction_depth of N_QUARTETS and WORKGROUP.
// Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
// Ref: lin1991divergence (Eq. 4.1, the Jensen-Shannon divergence in bits).
// Ref: w3c2026wgsl (section 15.7.4.1, the accuracy of the built-in functions).

// @section divergence
// The divergence of one quartet.  The including kernel defines K_SCALE,
// THIRD and INV_TWO_LN2 (f32), each rounded to float32 once.

// a log(2a / (a + b)), the device form of one divergence term.  The term is
// exactly zero when a is zero or equal to b.  WGSL does not make the quotient
// of a value by itself exactly 1, nor log(1) exactly 0 (log has an absolute
// error of 2^-21 near 1), so the kernel returns zero for a == b without the
// quotient.  Then a tree read against a table of its own terms is at distance
// zero, as on the CUDA engine, whose division and log are exact there.
fn quartet_term(a: f32, b: f32) -> f32 {
    if (a == 0.0 || a == b) { return 0.0; }
    return a * log((a + a) / (a + b));
}

// The probability of type t of a quartet of topology `top` whose two other
// types each get `other`.  An unresolved quartet (top < 0) is uniform.
fn quartet_entry(top: i32, other: f32, t: i32) -> f32 {
    if (top < 0) { return THIRD; }
    if (t == top) { return 1.0 - (other + other); }
    return other;
}

// The Jensen-Shannon divergence in bits of one quartet.  t1 and t2 are the
// topologies of the two trees, and o1 and o2 are e^-x / 3.  A negative sum
// from rounding gives zero, as on the host.
fn quartet_jsd(t1: i32, o1: f32, t2: i32, o2: f32) -> f32 {
    var total = 0.0;
    for (var t = 0; t < 3; t = t + 1) {
        let p = quartet_entry(t1, o1, t);
        let r = quartet_entry(t2, o2, t);
        total = total + quartet_term(p, r) + quartet_term(r, p);
    }
    return max(0.0, total * INV_TWO_LN2);
}

// k / s, the factor that gives the scaled length x = (k / s) c of each
// column, or zero when s is zero (every c is then zero).  One division per
// walker replaces one per column.  WGSL lets a compiler regroup k (c / s),
// so the factor is explicit, and every kernel that calls this function
// gets the same x from the same c and s.  The rounding bound covers this
// order (docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py,
// section 1a).
fn length_scale(s: f32) -> f32 {
    if (s == 0.0) { return 0.0; }
    return K_SCALE / s;
}

// e^-x / 3, the probability of each type that is not the type of the tree.
fn other_probability(x: f32) -> f32 {
    return exp(-x) / 3.0;
}

// @section pairs
// The shape term d_shape^2 of the quartet distance of each listed pair of
// trees, one workgroup per pair.  The including kernel puts the section
// divergence before this section, and defines N_QUARTETS and WORKGROUP (u32).
// WORKGROUP is a power of two.
//
// The trees come in two blocks, A and B.  The buffer of a block holds two
// planes of N_QUARTETS words for each tree: cols[(2 t + f) N_QUARTETS + q],
// with f = 0 for the topology (i32, -1 when c_q = 0) and f = 1 for c_q (f32).
// Its s buffer holds the float32 mean total quartet length s_T of each tree.
// Pair g is (pairs[g].x in block A, pairs[g].y in block B), and its shape
// term goes to out[g].  The workgroups form a grid of any shape; a workgroup
// past the end of the list returns.
//
// The scaled lengths x_q = (k / s_T) c_q and the probabilities e^-x / 3 are
// computed here, in the order of the placement section.  The sum over the
// sample has the fixed order of the placement section, so its reduction
// depth is hifuku.precision.quartet_reduction_depth of N_QUARTETS and
// WORKGROUP.

@group(0) @binding(0) var<storage, read> cols_a: array<u32>;
@group(0) @binding(1) var<storage, read> cols_b: array<u32>;
@group(0) @binding(2) var<storage, read> s_a: array<f32>;
@group(0) @binding(3) var<storage, read> s_b: array<f32>;
@group(0) @binding(4) var<storage, read> pairs: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

var<workgroup> partial_jsd: array<f32, WORKGROUP>;

// The sum of each invocation's `value` over the workgroup, by the tree of
// total_of of the placement section.  Invocation 0 gets the sum.
fn pair_total_of(lid: u32, value: f32) -> f32 {
    partial_jsd[lid] = value;
    workgroupBarrier();
    for (var s = WORKGROUP / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { partial_jsd[lid] = partial_jsd[lid] + partial_jsd[lid + s]; }
        workgroupBarrier();
    }
    return partial_jsd[0];
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let g = wid.x + wid.y * groups.x;
    // Every invocation of a workgroup takes the same branch, so the barriers
    // of pair_total_of are in uniform control flow.
    if (g >= arrayLength(&pairs)) { return; }
    let pair = pairs[g];
    let a = 2u * pair.x * N_QUARTETS;
    let b = 2u * pair.y * N_QUARTETS;
    let scale_a = length_scale(s_a[pair.x]);
    let scale_b = length_scale(s_b[pair.y]);
    var acc = 0.0;
    for (var q = lid; q < N_QUARTETS; q = q + WORKGROUP) {
        let o1 = other_probability(scale_a * bitcast<f32>(cols_a[a + N_QUARTETS + q]));
        let o2 = other_probability(scale_b * bitcast<f32>(cols_b[b + N_QUARTETS + q]));
        acc = acc + quartet_jsd(bitcast<i32>(cols_a[a + q]), o1,
                                bitcast<i32>(cols_b[b + q]), o2);
    }
    let total = pair_total_of(lid, acc);
    if (lid == 0u) {
        out[g] = total / f32(N_QUARTETS);
    }
}

// @section columns
// One walker for each COLUMN_GROUPS workgroups.  Invocation lid of group g
// takes the columns g WORKGROUP + lid, then every COLUMN_GROUPS WORKGROUP
// columns after it.  The including kernel defines N_LEAVES, N_NODES,
// N_INNER = N_LEAVES - 1, N_QUARTETS, WALKERS, COLUMN_GROUPS, WORKGROUP and
// DATA_LEAVES (u32).
//
// A walker's state is the archive's flat row of 4 N_NODES float32 values,
// with the root at node N_NODES - 1.  Its post-order of internal nodes comes
// from the traversal kernel, which runs after each move, so the post-order is
// that of the tree after the move.

@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> states: array<f32>;
@group(0) @binding(2) var<storage, read> orders: array<i32>;      // (walker, row, 3)
@group(0) @binding(3) var<storage, read_write> cols: array<u32>;

// The row of each internal node in the walker's post-order.
var<workgroup> pos: array<i32, N_INNER>;

fn qleaf(r: u32, q: u32) -> u32 {
    return data[DATA_LEAVES + r * N_QUARTETS + q];
}

fn parent_of(w: u32, v: u32) -> u32 {
    return u32(round(states[w * 4u * N_NODES + v]));
}

fn length_of(w: u32, v: u32) -> f32 {
    return states[(w * 4u + 3u) * N_NODES + v];
}

fn fill_pos(w: u32, lid: u32) {
    let first = w * N_INNER * 3u;
    for (var i = lid; i < N_INNER; i = i + WORKGROUP) {
        pos[u32(orders[first + 3u * i]) - N_LEAVES] = i32(i);
    }
    workgroupBarrier();
}

// The topology code of a 4-bit value with two bits set, as
// hifuku.metric.quartet._TOPOLOGY_OF_PAIR gives it: 0 for ab|cd, 1 for ac|bd
// and 2 for ad|bc.  A pair and its complement give the same code.
fn pair_code(mask: u32) -> i32 {
    if (mask == 3u || mask == 12u) { return 0; }
    if (mask == 5u || mask == 10u) { return 1; }
    return 2;
}

// The parent walk of column q of walker w.  Slot j holds the node that the
// climb from leaf j has reached, and key j is -1 for a leaf or the row of the
// node in the post-order.  The slot with the smallest key holds a node that
// no other slot is below, so each leaf of the quartet below that node is at
// the node, and the mask of those leaves is the value of the node in the
// postorder pass.  The length of the edge above the node adds to the central
// length when the mask has two bits, and to the pendant length otherwise.
// The slots at the node then move to its parent.  The climb stops when the
// four slots meet (mask 15), so it never reads the edge of the root.
fn climb(w: u32, q: u32) {
    var v = array<u32, 4>(qleaf(0u, q), qleaf(1u, q), qleaf(2u, q), qleaf(3u, q));
    var k = array<i32, 4>(-1, -1, -1, -1);
    var top = -1;
    var central = 0.0;
    var pendant = 0.0;
    loop {
        var low = v[0];
        var kmin = k[0];
        for (var j = 1u; j < 4u; j = j + 1u) {
            if (k[j] < kmin) { low = v[j]; kmin = k[j]; }
        }
        var mask = 0u;
        for (var j = 0u; j < 4u; j = j + 1u) {
            if (v[j] == low) { mask = mask | (1u << j); }
        }
        if (mask == 15u) { break; }
        let e = length_of(w, low);
        if (countOneBits(mask) == 2u) {
            central = central + e;
            top = pair_code(mask);
        } else {
            pendant = pendant + e;
        }
        let up = parent_of(w, low);
        let ku = pos[up - N_LEAVES];
        for (var j = 0u; j < 4u; j = j + 1u) {
            if (v[j] == low) { v[j] = up; k[j] = ku; }
        }
    }
    let at = 3u * w * N_QUARTETS + q;
    cols[at] = bitcast<u32>(select(top, -1, central == 0.0));
    cols[at + N_QUARTETS] = bitcast<u32>(central);
    cols[at + 2u * N_QUARTETS] = bitcast<u32>(central + pendant);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    let g = wid.x + wid.y * groups.x;
    // Every invocation of a workgroup takes the same branch, so the barrier
    // in fill_pos is in uniform control flow.
    if (g >= WALKERS * COLUMN_GROUPS) { return; }
    let w = g / COLUMN_GROUPS;
    fill_pos(w, lid);
    for (var q = (g % COLUMN_GROUPS) * WORKGROUP + lid; q < N_QUARTETS;
         q = q + COLUMN_GROUPS * WORKGROUP) {
        climb(w, q);
    }
}

// @section placement
// One workgroup per walker.  The including kernel puts before this section
// the section divergence, the section place of placement.wgsl and its
// constants, and defines N_QUARTETS, WORKGROUP, OUT_STRIDE, OUT_PLACE,
// OUT_MEAN_LENGTH, DATA_ANCHOR_TOP, DATA_ANCHOR_X (u32), RHO and
// ANCHOR_S0, ANCHOR_S1, ANCHOR_S2 (f32), the mean total quartet length of
// each anchor on the sample.  WORKGROUP is a power of two.
//
// The squared distance to anchor k goes to the words 8 k + 6 and 8 k + 7 of
// the walker's output, as a float-float pair with a zero low part, where the
// branch-score placement writes its own; s_T goes to word OUT_MEAN_LENGTH.

@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> cols: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;   // OUT_STRIDE words per walker

var<workgroup> partial_total: array<f32, WORKGROUP>;
var<workgroup> partial_jsd: array<vec3<f32>, WORKGROUP>;

// The sum of each invocation's `value` over the workgroup, by a tree in a
// fixed order.  Every invocation gets the sum.
fn total_of(lid: u32, value: f32) -> f32 {
    partial_total[lid] = value;
    workgroupBarrier();
    for (var s = WORKGROUP / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { partial_total[lid] = partial_total[lid] + partial_total[lid + s]; }
        workgroupBarrier();
    }
    return partial_total[0];
}

// The three sums of each invocation's `value` over the workgroup, by the
// same tree.  Each component is a separate float32 sum.  Invocation 0 gets
// the sums.
fn jsd_totals_of(lid: u32, value: vec3<f32>) -> vec3<f32> {
    partial_jsd[lid] = value;
    workgroupBarrier();
    for (var s = WORKGROUP / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { partial_jsd[lid] = partial_jsd[lid] + partial_jsd[lid + s]; }
        workgroupBarrier();
    }
    return partial_jsd[0];
}

fn anchor_s(a: u32) -> f32 {
    if (a == 0u) { return ANCHOR_S0; }
    if (a == 1u) { return ANCHOR_S1; }
    return ANCHOR_S2;
}

// The squared distances of walker w to the three anchors, written to its
// output row by invocation 0, with s_T.
fn quartet_distances(w: u32, lid: u32) {
    let base = 3u * w * N_QUARTETS;
    var t = 0.0;
    for (var q = lid; q < N_QUARTETS; q = q + WORKGROUP) {
        t = t + bitcast<f32>(cols[base + 2u * N_QUARTETS + q]);
    }
    let n = f32(N_QUARTETS);
    let s = total_of(lid, t) / n;
    let scale = length_scale(s);
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    for (var q = lid; q < N_QUARTETS; q = q + WORKGROUP) {
        let t1 = bitcast<i32>(cols[base + q]);
        let o1 = other_probability(scale * bitcast<f32>(cols[base + N_QUARTETS + q]));
        acc.x = acc.x + quartet_jsd(t1, o1, bitcast<i32>(data[DATA_ANCHOR_TOP + q]),
            other_probability(bitcast<f32>(data[DATA_ANCHOR_X + q])));
        acc.y = acc.y + quartet_jsd(t1, o1, bitcast<i32>(data[DATA_ANCHOR_TOP + N_QUARTETS + q]),
            other_probability(bitcast<f32>(data[DATA_ANCHOR_X + N_QUARTETS + q])));
        acc.z = acc.z + quartet_jsd(t1, o1,
            bitcast<i32>(data[DATA_ANCHOR_TOP + 2u * N_QUARTETS + q]),
            other_probability(bitcast<f32>(data[DATA_ANCHOR_X + 2u * N_QUARTETS + q])));
    }
    let sums = jsd_totals_of(lid, acc);
    if (lid == 0u) {
        for (var a = 0u; a < 3u; a = a + 1u) {
            let shape = sums[a] / n;
            let s2 = anchor_s(a);
            let both = s + s2;
            var rate = 0.0;
            if (both != 0.0) {
                let diff = sqrt(s) - sqrt(s2);
                rate = min(diff * diff / both, 1.0);
            }
            let row = w * OUT_STRIDE + 8u * a;
            out[row + 6u] = bitcast<u32>((1.0 - RHO) * shape + RHO * rate);
            out[row + 7u] = 0u;
        }
        out[w * OUT_STRIDE + OUT_MEAN_LENGTH] = bitcast<u32>(s);
    }
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>) {
    ff_prelude();
    quartet_distances(wid.x, lid);
    if (PLACE && lid == 0u) {
        place(wid.x);
    }
}
