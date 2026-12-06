// The site value of each pattern of each walker, one workgroup per walker and
// block of WORKGROUP patterns.  hifuku.wgsl.walker puts before this source
// exponent_limit.wgsl with its constant, and these constants: N_STATES,
// N_LEAVES, N_NODES, N_INNER, N_PATTERNS, PEEL_BLOCK, BLOCKS, WORKGROUP (u32),
// AMINO (bool), FF_LOW_PART_MIN (f32), FLOOR (a float-float mantissa in
// [1/2, 1)) and FLOOR_EXPONENT (i32).
//
// Invocation lid of a block peels one pattern of the walker's post-order as
// pruning.wgsl does: float32 partials, scaled by a power of two after each
// internal node, with an integer exponent.  Each node reads its children's
// partials once and writes its own once.  It writes the site value m 2^E of
// the pattern, normalized, to the walker's row of `sites`;
// walker_product.wgsl raises each to its weight and multiplies them.  The
// workgroups of one walker run apart, so a walker that peels every node
// does not hold back the others.
// Ref: felsenstein1981pruning; w3c2026wgsl.

struct Part {
    hi: f32,
    lo: f32,
    exponent: i32,
    flag: u32,
}

// The tip codes (leaf * N_PATTERNS + pattern), the weights and the state
// frequencies, packed (hifuku.wgsl.packing), starting at INPUT_CODES,
// INPUT_WEIGHTS and INPUT_FREQS.
@group(0) @binding(0) var<storage, read> inputs: array<u32>;
// The post-orders, (walker, row, 3), root last.  The kernel takes the number
// of walkers from the length of this binding, so it must hold exactly the
// walkers that `sites`, `partials` and `peel_state` hold.
@group(0) @binding(1) var<storage, read> orders: array<i32>;
@group(0) @binding(2) var<storage, read> pmat: array<f32>;      // ((walker, node, s), x)
// Four words per (walker, pattern): the high part, the low part, the exponent
// and the flag of the site value, as a Part.
@group(0) @binding(3) var<storage, read_write> sites: array<u32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
// A block of PEEL_BLOCK words per walker.  Word `node` is 1 when the node keeps
// the partials and the subtree exponent that the buffers already hold, and 0
// when the peel computes them; a buffer of zeros peels every node.  The words
// after N_NODES hold, for each non-root internal node and pattern, the sum of
// the rescale exponents of the node's subtree.  One buffer holds both, because
// a browser allows 8 storage buffers to a shader stage.
@group(0) @binding(5) var<storage, read_write> peel_state: array<i32>;

fn tip(leaf: u32, s: u32, p: u32) -> f32 {
    let code = inputs[INPUT_CODES + leaf * N_PATTERNS + p];
    if (AMINO) {
        return select(0.0, 1.0, code == s || code == 20u);
    }
    return f32((code >> s) & 1u);
}

fn partial_at(w: u32, node: u32, s: u32, p: u32) -> u32 {
    return ((w * N_INNER + node - N_LEAVES) * N_STATES + s) * N_PATTERNS + p;
}

fn sub_at(w: u32, node: u32, p: u32) -> u32 {
    return w * PEEL_BLOCK + N_NODES + (node - N_LEAVES) * N_PATTERNS + p;
}

// The sum of the rescale exponents of node's subtree; zero for a leaf.
fn sub_exp(w: u32, node: u32, p: u32) -> i32 {
    if (node < N_LEAVES) { return 0; }
    return peel_state[sub_at(w, node, p)];
}

fn value(w: u32, node: u32, s: u32, p: u32) -> f32 {
    if (node < N_LEAVES) {
        return tip(node, s, p);
    }
    return partials[partial_at(w, node, s, p)];
}

// The S partials of a child: the tip states of a leaf, or the stored partials.
fn load(w: u32, node: u32, p: u32, dst: ptr<function, array<f32, N_STATES>>) {
    for (var x = 0u; x < N_STATES; x = x + 1u) {
        (*dst)[x] = value(w, node, x, p);
    }
}

// Element s of P(t) for the edge above node, times the partials v of node,
// summed over the states of node in increasing order.
fn edge(w: u32, node: u32, s: u32, v: ptr<function, array<f32, N_STATES>>) -> f32 {
    let row = ((w * N_NODES + node) * N_STATES + s) * N_STATES;
    var sum = 0.0;
    for (var x = 0u; x < N_STATES; x = x + 1u) {
        sum = sum + pmat[row + x] * (*v)[x];
    }
    return sum;
}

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

// The site value of pattern p, normalized, or the floor when it is zero.
// Each internal node reads the partials of its two children once, forms its S
// products, scales them by the power of two of the largest (exact for normal
// results), and writes each partial once.  A node with no positive product
// stores its products as they are.  A node whose word in peel_state is 1 keeps the
// partials and the subtree exponent of the step before.  Each node stores the
// sum of the exponents of its subtree; integer sums are exact and do not
// depend on order, so the root's sum equals a running sum over every node.
fn site(w: u32, p: u32) -> Part {
    let first = w * (N_LEAVES - 1u) * 3u;
    var left_partials: array<f32, N_STATES>;
    var right_partials: array<f32, N_STATES>;
    var products: array<f32, N_STATES>;
    for (var i = 0u; i < N_LEAVES - 2u; i = i + 1u) {
        let node = u32(orders[first + 3u * i]);
        let left = u32(orders[first + 3u * i + 1u]);
        let right = u32(orders[first + 3u * i + 2u]);
        // The flag is the same for every invocation of the workgroup, which
        // peels one walker, so control flow stays uniform.
        if (peel_state[w * PEEL_BLOCK + node] == 1) { continue; }
        load(w, left, p, &left_partials);
        load(w, right, p, &right_partials);
        var largest = 0.0;
        for (var s = 0u; s < N_STATES; s = s + 1u) {
            products[s] = edge(w, left, s, &left_partials) * edge(w, right, s, &right_partials);
            largest = max(largest, products[s]);
        }
        var shift: i32 = 0;
        if (largest > 0.0) {
            shift = frexp(largest).exp;
            for (var s = 0u; s < N_STATES; s = s + 1u) {
                partials[partial_at(w, node, s, p)] = ldexp(products[s], -shift);
            }
        } else {
            for (var s = 0u; s < N_STATES; s = s + 1u) {
                partials[partial_at(w, node, s, p)] = products[s];
            }
        }
        peel_state[sub_at(w, node, p)] = shift + sub_exp(w, left, p) + sub_exp(w, right, p);
    }
    let root = first + 3u * (N_LEAVES - 2u);
    let left = u32(orders[root + 1u]);
    let right = u32(orders[root + 2u]);
    let exponent = sub_exp(w, left, p) + sub_exp(w, right, p);
    load(w, left, p, &left_partials);
    load(w, right, p, &right_partials);
    var total = 0.0;
    for (var s = 0u; s < N_STATES; s = s + 1u) {
        total = total + bitcast<f32>(inputs[INPUT_FREQS + s])
                        * (edge(w, left, s, &left_partials) * edge(w, right, s, &right_partials));
    }
    if (total > 0.0) {
        return keep(vec2<f32>(total, 0.0), exponent, 0u);
    }
    // The floor of the scaled value, as the host applies it to the
    // per-pattern kernel's output.
    return keep(FLOOR, FLOOR_EXPONENT + exponent, 0u);
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(local_invocation_index) lid: u32,
        @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) groups: vec3<u32>) {
    // Workgroup g of an (X, Y) grid peels block g % BLOCKS of WORKGROUP
    // patterns of walker g / BLOCKS.  A workgroup past the last block returns
    // at once; the test is the same for every invocation of a workgroup.
    let g = wid.x + wid.y * groups.x;
    let walkers = arrayLength(&orders) / ((N_LEAVES - 1u) * 3u);
    if (g >= walkers * BLOCKS) { return; }
    let w = g / BLOCKS;
    let block = g % BLOCKS;
    // The loop runs one round, and skips a pattern past the end inside it.
    // Mesa's llvmpipe (LLVM 20.1.2) crashes when a whole group of its vector
    // lanes skips a loop that calls site().
    for (var round = block; round < block + 1u; round = round + 1u) {
        let p = round * WORKGROUP + lid;
        if (p >= N_PATTERNS) { continue; }
        let value = site(w, p);
        let at = 4u * (w * N_PATTERNS + p);
        sites[at] = bitcast<u32>(value.hi);
        sites[at + 1u] = bitcast<u32>(value.lo);
        sites[at + 2u] = bitcast<u32>(value.exponent);
        sites[at + 3u] = value.flag;
    }
}
