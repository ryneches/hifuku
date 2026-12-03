// The walk's moves, one invocation per walker, K steps in sequence, as thread 0
// of the CUDA walk applies them (the move block of walk_kernel in
// hifuku.gpu_walk, and _select_prune_device, _mark_pruned_subtree_device,
// _select_graft_marked_device, spr_device_2d, nni_device_2d,
// branch_slide_device_2d, branch_scale_device_2d and
// _rebuild_node_order_dfs_device in hifuku.chain_tree).  hifuku.wgsl.moves puts
// before this source the draws (draws.wgsl), the u64 and xoroshiro libraries,
// and the constants N_LEAVES, N_NODES, K_STEPS, WORKGROUP, SCRATCH, OUT_STRIDE (u32),
// SPR_T, NNI_T, SLIDE_T, SIGMA, NNI_LEFT (f32) and MIN_SPLIT (float-float).
//
// A walker's state is the archive's flat row; the root stays at node
// N_NODES - 1, as spr_device_2d keeps it.  Each walker owns OUT_STRIDE words
// of the output: for each step, its state in its own numbering (4 N_NODES
// float32 words) and eight words: the move kind (0 SPR, 1 NNI, 2 slide,
// 3 scale), the count of changed edges (3, or -1 when every edge changed),
// three changed nodes (-1 for none), the flags below and two unused words;
// then the generator state after the last step (four words).

@group(0) @binding(0) var<storage, read> states: array<f32>;
@group(0) @binding(1) var<storage, read> rng_in: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read_write> scratch: array<i32>;

// Flags of a step, for instrumentation and tests.
const REFUSED: i32 = 1;        // a prune-regraft that left the tree unchanged
const ROOT_CHILD: i32 = 2;     // the pruned node's parent was the root
const ONTO_SIBLING: i32 = 4;   // the graft edge was the pruned node's sibling's
const HALF_FLOOR: i32 = 8;     // the graft's half edge was raised to MIN_SPLIT

// Offsets of the per-walker scratch rows, in words.
const PARENT: u32 = 0u;
const LEFT: u32 = N_NODES;
const RIGHT: u32 = 2u * N_NODES;
const EDGE: u32 = 3u * N_NODES;
const COUNT: u32 = 4u * N_NODES;
const BELOW: u32 = 5u * N_NODES;
const STACK: u32 = 6u * N_NODES;
const ORDER: u32 = 8u * N_NODES;

var<private> base: u32;

fn parent_of(v: i32) -> i32 { return scratch[base + PARENT + u32(v)]; }
fn left_of(v: i32) -> i32 { return scratch[base + LEFT + u32(v)]; }
fn right_of(v: i32) -> i32 { return scratch[base + RIGHT + u32(v)]; }
fn set_parent(v: i32, p: i32) { scratch[base + PARENT + u32(v)] = p; }
fn set_left(v: i32, c: i32) { scratch[base + LEFT + u32(v)] = c; }
fn set_right(v: i32, c: i32) { scratch[base + RIGHT + u32(v)] = c; }
fn edge(v: i32) -> f32 { return bitcast<f32>(scratch[base + EDGE + u32(v)]); }
fn set_edge(v: i32, x: f32) { scratch[base + EDGE + u32(v)] = bitcast<i32>(x); }
fn count_of(v: i32) -> i32 { return scratch[base + COUNT + u32(v)]; }
fn order_at(i: u32, j: u32) -> i32 { return scratch[base + ORDER + 3u * i + j]; }

// The post-order of the depth-first search (_rebuild_node_order_dfs_device)
// and the leaf count of every node.
fn rebuild() {
    scratch[base + STACK] = i32(N_NODES) - 1;
    scratch[base + STACK + 1u] = 0;
    var top = 1u;
    var row = 0u;
    loop {
        if (top == 0u) { break; }
        top = top - 1u;
        let nd = scratch[base + STACK + 2u * top];
        let ph = scratch[base + STACK + 2u * top + 1u];
        if (ph == 1) {
            scratch[base + ORDER + 3u * row] = nd;
            scratch[base + ORDER + 3u * row + 1u] = left_of(nd);
            scratch[base + ORDER + 3u * row + 2u] = right_of(nd);
            row = row + 1u;
        } else {
            scratch[base + STACK + 2u * top + 1u] = 1;
            top = top + 1u;
            let rc = right_of(nd);
            let lc = left_of(nd);
            if (rc >= i32(N_LEAVES)) {
                scratch[base + STACK + 2u * top] = rc;
                scratch[base + STACK + 2u * top + 1u] = 0;
                top = top + 1u;
            }
            if (lc >= i32(N_LEAVES)) {
                scratch[base + STACK + 2u * top] = lc;
                scratch[base + STACK + 2u * top + 1u] = 0;
                top = top + 1u;
            }
        }
    }
    for (var k = 0u; k < N_LEAVES; k = k + 1u) {
        scratch[base + COUNT + k] = 1;
    }
    for (var i = 0u; i < N_LEAVES - 1u; i = i + 1u) {
        let nd = order_at(i, 0u);
        scratch[base + COUNT + u32(nd)] = count_of(order_at(i, 1u)) + count_of(order_at(i, 2u));
    }
}

fn prunable(v: i32) -> bool {
    return parent_of(v) != -1 && count_of(v) <= i32(N_LEAVES) - 2;
}

// The index a uniform draw names among n_valid choices, as the CUDA walk
// forms it in float32.
fn chosen_index(n_valid: i32, u: f32) -> i32 {
    var chosen = i32(f32(n_valid) * u);
    if (chosen >= n_valid) { chosen = n_valid - 1; }
    return chosen;
}

fn select_prune(u: f32) -> i32 {
    var n_valid = 0;
    for (var v = 0; v < i32(N_NODES); v = v + 1) {
        if (prunable(v)) { n_valid = n_valid + 1; }
    }
    if (n_valid == 0) { return -1; }
    let chosen = chosen_index(n_valid, u);
    var seen = 0;
    for (var v = 0; v < i32(N_NODES); v = v + 1) {
        if (prunable(v)) {
            if (seen == chosen) { return v; }
            seen = seen + 1;
        }
    }
    return -1;
}

fn mark_pruned(prune: i32) {
    for (var v = 0u; v < N_NODES; v = v + 1u) {
        scratch[base + BELOW + v] = 0;
    }
    for (var i = i32(N_LEAVES) - 2; i >= 0; i = i - 1) {
        let v = order_at(u32(i), 0u);
        var flag = 0;
        if (v == prune || scratch[base + BELOW + u32(v)] == 1) { flag = 1; }
        scratch[base + BELOW + u32(order_at(u32(i), 1u))] = flag;
        scratch[base + BELOW + u32(order_at(u32(i), 2u))] = flag;
    }
}

fn graftable(g: i32, prune: i32, prune_par: i32, prune_par_is_root: bool) -> bool {
    if (parent_of(g) == -1) { return false; }
    if (g == prune || g == prune_par) { return false; }
    if (prune_par_is_root && parent_of(g) == prune_par) { return false; }
    if (scratch[base + BELOW + u32(g)] == 1) { return false; }
    return true;
}

fn select_graft(u: f32, prune: i32) -> i32 {
    let prune_par = parent_of(prune);
    let prune_par_is_root = parent_of(prune_par) == -1;
    var n_valid = 0;
    for (var g = 0; g < i32(N_NODES); g = g + 1) {
        if (graftable(g, prune, prune_par, prune_par_is_root)) { n_valid = n_valid + 1; }
    }
    if (n_valid == 0) { return -1; }
    let chosen = chosen_index(n_valid, u);
    var seen = 0;
    for (var g = 0; g < i32(N_NODES); g = g + 1) {
        if (graftable(g, prune, prune_par, prune_par_is_root)) {
            if (seen == chosen) { return g; }
            seen = seen + 1;
        }
    }
    return -1;
}

// The half of a split edge, raised to MIN_SPLIT, as spr_device_2d forms it in
// float64.  The sum of two float32 values is exact in float-float, and halving
// is exact, so the comparison with MIN_SPLIT sees the exact half, and the
// rounded half, fl32(sum) / 2, equals CUDA's fl32(fl64(sum) / 2)
// (figueroa1995double, Theorem 1).  Returns the float32 half and whether the
// floor applied.
fn half_edge(a: f32, b: f32) -> vec2<f32> {
    let s = ff_two_sum(a, b);
    let half = vec2<f32>(s.x * 0.5, s.y * 0.5);
    if (half.x < MIN_SPLIT.x || (half.x == MIN_SPLIT.x && half.y < MIN_SPLIT.y)) {
        return vec2<f32>(MIN_SPLIT.x, 1.0);
    }
    return vec2<f32>(half.x, 0.0);
}

// The prune-regraft of spr_device_2d.  Returns the flags; writes the changed
// nodes into `changed`.
fn spr(prune: i32, graft: i32, changed: ptr<function, vec3<i32>>) -> i32 {
    *changed = vec3<i32>(-1, -1, -1);
    let prune_par = parent_of(prune);
    if (prune_par == -1) { return REFUSED; }
    let prune_gpar = parent_of(prune_par);
    if (parent_of(graft) == -1 || graft == prune || graft == prune_par) { return REFUSED; }
    var k = parent_of(graft);
    loop {
        if (k == -1) { break; }
        if (k == prune) { return REFUSED; }
        k = parent_of(k);
    }
    var prune_sib = left_of(prune_par);
    if (prune_sib == prune) { prune_sib = right_of(prune_par); }
    let prune_par_is_root = prune_gpar == -1;
    var flags = 0;
    if (prune_par_is_root) {
        flags = flags | ROOT_CHILD;
        if (prune_sib < i32(N_LEAVES) || graft == prune_sib) { return REFUSED | ROOT_CHILD; }
    }
    let e_pp = edge(prune_par);
    let e_ps = edge(prune_sib);
    let graft_par = parent_of(graft);
    let e_gc = edge(graft);
    var new_node: i32;
    var actual_graft_par: i32;
    var half: vec2<f32>;
    if (prune_par_is_root) {
        let sib_l = left_of(prune_sib);
        let sib_r = right_of(prune_sib);
        set_left(prune_par, sib_l);
        set_right(prune_par, sib_r);
        set_parent(sib_l, prune_par);
        set_parent(sib_r, prune_par);
        set_edge(prune_par, 0.0);
        new_node = prune_sib;
        actual_graft_par = select(graft_par, prune_par, graft_par == prune_sib);
        half = half_edge(e_gc, 0.0);
    } else {
        if (left_of(prune_gpar) == prune_par) { set_left(prune_gpar, prune_sib); }
        else { set_right(prune_gpar, prune_sib); }
        set_parent(prune_sib, prune_gpar);
        // CUDA's fl32 of the float64 sum equals the float32 sum rounded once
        // (figueroa1995double, Theorem 1), on a device that breaks ties to even;
        // docs/theory/algebra/figueroa1995double-merged-length.py.
        set_edge(prune_sib, e_pp + e_ps);
        new_node = prune_par;
        actual_graft_par = select(graft_par, prune_gpar, graft_par == prune_par);
        if (graft == prune_sib) {
            flags = flags | ONTO_SIBLING;
            half = half_edge(e_pp, e_ps);
        } else {
            half = half_edge(e_gc, 0.0);
        }
    }
    if (half.y == 1.0) { flags = flags | HALF_FLOOR; }
    set_edge(graft, half.x);
    set_edge(new_node, half.x);
    set_left(new_node, graft);
    set_right(new_node, prune);
    set_parent(new_node, actual_graft_par);
    set_parent(graft, new_node);
    set_parent(prune, new_node);
    if (left_of(actual_graft_par) == graft) { set_left(actual_graft_par, new_node); }
    else { set_right(actual_graft_par, new_node); }
    *changed = vec3<i32>(prune_sib, graft, new_node);
    rebuild();
    return flags;
}

// The interchange of nni_device_2d at node u.
fn nni(u: i32, swap_left: bool) {
    let p = parent_of(u);
    let a_node = select(right_of(u), left_of(u), swap_left);
    let lc_p = left_of(p);
    let c_node = select(lc_p, right_of(p), lc_p == u);
    set_parent(a_node, p);
    set_parent(c_node, u);
    if (left_of(p) == c_node) { set_left(p, a_node); } else { set_right(p, a_node); }
    if (swap_left) { set_left(u, c_node); } else { set_right(u, c_node); }
    rebuild();
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    ff_prelude();
    let m = gid.x;
    if (m >= arrayLength(&rng_in)) { return; }
    base = m * SCRATCH;
    let row = m * 4u * N_NODES;
    for (var v = 0u; v < N_NODES; v = v + 1u) {
        scratch[base + PARENT + v] = i32(round(states[row + v]));
        scratch[base + LEFT + v] = i32(round(states[row + N_NODES + v]));
        scratch[base + RIGHT + v] = i32(round(states[row + 2u * N_NODES + v]));
        scratch[base + EDGE + v] = bitcast<i32>(states[row + 3u * N_NODES + v]);
    }
    rebuild();
    let s = rng_in[m];
    var rng = Xoroshiro(s.xy, s.zw);
    for (var step = 0u; step < K_STEPS; step = step + 1u) {
        var kind = 0;
        var n_changed = 3;
        var changed = vec3<i32>(-1, -1, -1);
        var flags = 0;
        let u_move = uniform_f32(&rng);
        if (u_move < SPR_T) {
            kind = 0;
            let u_prune = uniform_f32(&rng);
            let u_graft = uniform_f32(&rng);
            let prune = select_prune(u_prune);
            var graft = -1;
            if (prune >= 0) {
                mark_pruned(prune);
                graft = select_graft(u_graft, prune);
            }
            if (graft >= 0) {
                flags = spr(prune, graft, &changed);
            } else {
                flags = REFUSED;
            }
        } else if (u_move < NNI_T) {
            kind = 1;
            let u_idx = uniform_f32(&rng);
            let n_non_root = i32(N_LEAVES) - 2;
            var u_node = i32(N_LEAVES) + i32(f32(n_non_root) * u_idx);
            if (u_node >= i32(N_NODES) - 1) { u_node = i32(N_NODES) - 2; }
            let u_swap = uniform_f32(&rng);
            nni(u_node, u_swap < NNI_LEFT);
        } else if (u_move < SLIDE_T) {
            kind = 2;
            let u_idx = uniform_f32(&rng);
            let n_non_root = i32(N_NODES) - 1;
            var k = i32(f32(n_non_root) * u_idx);
            if (k >= n_non_root) { k = n_non_root - 1; }
            let u1 = uniform_f32(&rng);
            let u2 = uniform_f32(&rng);
            let delta = normal_f32(u1, u2) * SIGMA;
            // CUDA's fl32 of the float64 sum, reflected at zero: one float32
            // rounding gives the same bits (figueroa1995double, Theorems 1 and
            // 2), and rounding to nearest with ties to even is symmetric, so the
            // sign test and the negation commute with it.
            set_edge(k, abs(edge(k) + delta));
            changed = vec3<i32>(k, -1, -1);
        } else {
            kind = 3;
            let c = scale_factor(uniform_f32(&rng));
            for (var v = 0; v < i32(N_NODES); v = v + 1) {
                let el = edge(v);
                if (el > 0.0) { set_edge(v, el * c); }
            }
            n_changed = -1;
        }
        let out_row = m * OUT_STRIDE + step * (4u * N_NODES + 8u);
        for (var v = 0u; v < N_NODES; v = v + 1u) {
            out[out_row + v] = bitcast<u32>(f32(scratch[base + PARENT + v]));
            out[out_row + N_NODES + v] = bitcast<u32>(f32(scratch[base + LEFT + v]));
            out[out_row + 2u * N_NODES + v] = bitcast<u32>(f32(scratch[base + RIGHT + v]));
            out[out_row + 3u * N_NODES + v] = bitcast<u32>(edge(i32(v)));
        }
        let info = out_row + 4u * N_NODES;
        out[info] = bitcast<u32>(kind);
        out[info + 1u] = bitcast<u32>(n_changed);
        out[info + 2u] = bitcast<u32>(changed.x);
        out[info + 3u] = bitcast<u32>(changed.y);
        out[info + 4u] = bitcast<u32>(changed.z);
        out[info + 5u] = bitcast<u32>(flags);
    }
    let tail = m * OUT_STRIDE + K_STEPS * (4u * N_NODES + 8u);
    out[tail] = rng.s0.x;
    out[tail + 1u] = rng.s0.y;
    out[tail + 2u] = rng.s1.x;
    out[tail + 3u] = rng.s1.y;
}
