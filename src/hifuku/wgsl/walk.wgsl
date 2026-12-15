// The kernels that join the stages of a walk on the device: they load each
// walker's parent from the elite pool, carry a moved tree and its generator
// back into the walker, gather the edge lengths for the matrix rebuild, and
// write each step's candidate into the pool's candidate buffers in the form
// and with the flags of the CUDA walk (walk_kernel and _write_flat in
// hifuku.gpu_walk).  Each section below is one kernel; hifuku/wgsl/walk.py
// puts the constants and the bindings of the section before it.
//
// A walker's state is the pool's flat row of N4 = 4 N_NODES float32 values,
// with the root at node N_NODES - 1.  params[0] is the walker count M.

// @section common
fn invocation(id: vec3<u32>, groups: vec3<u32>) -> u32 {
    return id.x + id.y * groups.x * WORKGROUP;
}

// @section load_parents
// Invocation i copies word i % N4 of walker i / N4's parent, and word 0 also
// its fitness.
fn load_parents(i: u32) {
    let m = i / N4;
    if (m >= params[0]) { return; }
    let word = i % N4;
    let slot = u32(slots[m]);
    states[m * N4 + word] = pool_state[slot * N4 + word];
    if (word == 0u) {
        parent_fit[m] = bitcast<f32>(pool[P_FIT + slot]);
    }
}

// @section commit
// The move kernel writes the moved tree and the generator to its output row;
// invocation i carries word i % N4 of walker i / N4 back into the walker, and
// words 0 to 3 also carry the generator.
fn commit(i: u32) {
    let m = i / N4;
    if (m >= params[0]) { return; }
    let word = i % N4;
    states[m * N4 + word] = bitcast<f32>(moves_out[m * MOVE_STRIDE + word]);
    if (word < 4u) {
        rng[4u * m + word] = moves_out[m * MOVE_STRIDE + MOVE_TAIL + word];
    }
}

// @section lengths
// The length of each edge, for the matrix rebuild.  The root has no edge, and
// its matrix, which no peel reads, is built for the length zero.
fn lengths(i: u32) {
    let m = i / N_NODES;
    if (m >= params[0]) { return; }
    let node = i % N_NODES;
    var t = 0.0;
    if (node != N_NODES - 1u) { t = states[m * N4 + 3u * N_NODES + node]; }
    edge_lengths[i] = t;
}

// @section rebuild_flags
// For node i % N_NODES of walker i / N_NODES, after the lengths of this step:
// the matrix is rebuilt when the length of its edge differs, as bits, from the
// length at the step before.  The node's word in the peel state
// (walker_peel.wgsl) is set to 1, to keep its partials; the dirty kernel then
// sets it to 0 for each internal node to peel, and a leaf is always kept.
// params: M, and 1 at the first step of a pass, which rebuilds everything.
fn rebuild_flags(i: u32) {
    let m = i / N_NODES;
    if (m >= params[0]) { return; }
    let v = i % N_NODES;
    let t = edge_lengths[i];
    let changed = params[1] == 1u || bitcast<u32>(t) != bitcast<u32>(prev_lengths[i]);
    rebuild[i] = select(0u, 1u, changed);
    prev_lengths[i] = t;
    peel_state[m * PEEL_BLOCK + v] = 1;
}

// @section dirty
// For row i % (N_LEAVES - 1) of the post-order of walker i / (N_LEAVES - 1),
// after the rebuild flags of this step: which internal nodes to peel.  An
// internal node is peeled when its children differ from the step before, or
// when the matrix of a child is rebuilt, or when a child is peeled; that is,
// when the first test holds for some internal node of its subtree.  So each
// invocation tests its own node, and when the test holds it clears the keep
// flag of the node and of each ancestor, along the parent links of the
// walker's state.  It stops at a flag already cleared, because the invocation
// that cleared it clears the rest of the path.  The flags compare node
// indices, so they hold however a move numbers its nodes.  A node's word in
// the peel state is 1 when it keeps its partials and 0 when it is peeled.
// params: M, and 1 at the first step of a pass, which peels everything.
//
// The scheme holds because prev_lengths and prev_children describe what
// walk_pmat, walk_partials and the peel state hold: only the rebuild and the
// peel write those buffers, and they write exactly what this kernel and
// rebuild_flags flag.  The first step of a pass sets every flag, because the
// history of a newly allocated walk is zeros, which would match an edge of
// length zero.
fn dirty(i: u32) {
    let m = i / (N_LEAVES - 1u);
    if (m >= params[0]) { return; }
    let base = m * N_NODES;
    let keep = m * PEEL_BLOCK;
    let o = i * 3u;
    let node = u32(orders[o]);
    let l = u32(orders[o + 1u]);
    let r = u32(orders[o + 2u]);
    let at = 2u * (base + node);
    let local = params[1] == 1u || orders[o + 1u] != prev_children[at]
                || orders[o + 2u] != prev_children[at + 1u]
                || rebuild[base + l] == 1u || rebuild[base + r] == 1u;
    prev_children[at] = orders[o + 1u];
    prev_children[at + 1u] = orders[o + 2u];
    if (!local) { return; }
    // A path to the root holds fewer than N_NODES nodes.  The walk stops at a
    // node it has cleared before, so parent links that form a cycle end it
    // too; the bound and the range check of the parent index guard links
    // that are not a tree in other ways.
    var v = node;
    for (var hop = 0u; hop < N_NODES; hop = hop + 1u) {
        if (atomicExchange(&peel_state[keep + v], 0) == 0) { break; }
        let parent = i32(round(states[m * N4 + v]));
        if (parent < 0 || u32(parent) >= N_NODES) { break; }
        v = u32(parent);
    }
}

// @section canon
// The canonical index of each node: a leaf keeps its own, and an internal node
// takes N_LEAVES plus its row in the post-order, so that the root is
// N_NODES - 1.  The post-order names every internal node once.
fn canon(i: u32) {
    let m = i / N_NODES;
    if (m >= params[0]) { return; }
    let v = i % N_NODES;
    if (v < N_LEAVES) {
        canon_of[i] = i32(v);
        return;
    }
    let row = v - N_LEAVES;
    let node = u32(orders[(m * (N_LEAVES - 1u) + row) * 3u]);
    canon_of[m * N_NODES + node] = i32(v);
}

// @section write_state
// Node v of walker m written at its canonical index into candidate row
// m K + step, with its links renumbered.  params: M, K, step.
fn renumbered(m: u32, link: f32) -> f32 {
    let v = i32(round(link));
    if (v < 0) { return -1.0; }
    return f32(canon_of[m * N_NODES + u32(v)]);
}

fn write_state(i: u32) {
    let m = i / N_NODES;
    if (m >= params[0]) { return; }
    let v = i % N_NODES;
    let c = u32(canon_of[i]);
    let from_row = m * N4;
    let to_row = (m * params[1] + params[2]) * N4;
    cand_state[to_row + c] = renumbered(m, states[from_row + v]);
    cand_state[to_row + N_NODES + c] = renumbered(m, states[from_row + N_NODES + v]);
    cand_state[to_row + 2u * N_NODES + c] = renumbered(m, states[from_row + 2u * N_NODES + v]);
    cand_state[to_row + 3u * N_NODES + c] = states[from_row + 3u * N_NODES + v];
}

// @section write_scalars
// The niche, fitness, residual, move kind, flag and parent fitness of walker
// m's candidate at row m K + step.  params: M, K, step, whether a floor
// applies, and the smallest float32 at or above the floor.
//
// As in the CUDA walk, a candidate off the chart or below the floor carries
// EMPTY_FITNESS, so that it cannot win a niche, and the flag is 1 off the
// chart, 3 for a fitness that is not finite, 2 below the floor and 0
// otherwise.  A peel whose exponent passed its limit has no fitness; it counts
// as not finite and carries EMPTY_FITNESS.  The comparisons read the bits or
// the ordered words, because WGSL lets an implementation assume that a float
// comparison sees no NaN and no infinity.
fn write_scalars(m: u32) {
    if (m >= params[0]) { return; }
    let row = m * params[1] + params[2];
    let niche = bitcast<i32>(place_out[m * PLACE_STRIDE + PLACE_NICHE]);
    let fit = bitcast<f32>(peel_out[m * PEEL_STRIDE + PEEL_FITNESS]);
    let overflow = peel_out[m * PEEL_STRIDE + PEEL_FLAG] != 0u;
    let bits = bitcast<u32>(fit);
    let is_nan = (bits & 0x7FFFFFFFu) > 0x7F800000u;
    let finite = (bits & 0x7F800000u) != 0x7F800000u;
    let off_chart = niche == SINK;
    let below = params[3] == 1u && !is_nan
        && ordered_u32(fit) < ordered_u32(bitcast<f32>(params[4]));
    var flag = 0u;
    if (off_chart) {
        flag = 1u;
    } else if (overflow || !finite) {
        flag = 3u;
    } else if (below) {
        flag = 2u;
    }
    var kept = fit;
    if (off_chart || below || overflow) { kept = bitcast<f32>(EMPTY_BITS); }
    cand[C_NICHE + row] = bitcast<u32>(niche);
    cand[C_FIT + row] = bitcast<u32>(kept);
    // The place: the six words of lambda1, lambda2 and z, which placement
    // writes in that order.
    for (var w = 0u; w < 6u; w++) {
        cand[C_PLACE + 6u * row + w] = place_out[m * PLACE_STRIDE + PLACE_LAMBDA1 + w];
    }
    cand[C_MOVE + row] = moves_out[m * MOVE_STRIDE + N4];
    cand[C_FLAG + row] = flag;
    cand[C_PARENT_FIT + row] = bitcast<u32>(parent_fit[m]);
}
