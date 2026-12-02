// Felsenstein pruning, one invocation per site pattern.  The host puts these
// constants before this source: N_STATES and N_LEAVES (u32), AMINO (bool),
// and WORKGROUP (u32).
//
// Partials are f32.  After each internal node the values are scaled by a
// power of two so that the largest lies in [0.5, 1).  The scaling is exact,
// and its exponent is an integer, so the log-scale needs no float64.
// Ref: felsenstein1981pruning.

@group(0) @binding(0) var<storage, read> codes: array<u32>;      // leaf * n + pattern
@group(0) @binding(1) var<storage, read> order: array<u32>;      // node, left, right; root last
@group(0) @binding(2) var<storage, read> pmat: array<f32>;       // (node * S + s) * S + x
@group(0) @binding(3) var<storage, read> freqs: array<f32>;
@group(0) @binding(4) var<storage, read> shape: array<u32>;      // patterns, inner nodes
@group(0) @binding(5) var<storage, read_write> site: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> partials: array<f32>;

fn tip(leaf: u32, s: u32, p: u32, n: u32) -> f32 {
    let code = codes[leaf * n + p];
    if (AMINO) {
        return select(0.0, 1.0, code == s || code == 20u);
    }
    return f32((code >> s) & 1u);
}

fn value(node: u32, s: u32, p: u32, n: u32) -> f32 {
    if (node < N_LEAVES) {
        return tip(node, s, p, n);
    }
    return partials[((node - N_LEAVES) * N_STATES + s) * n + p];
}

// Element s of P(t) times the partial of node, for the edge above node.
fn edge(node: u32, s: u32, p: u32, n: u32) -> f32 {
    let row = (node * N_STATES + s) * N_STATES;
    var sum = 0.0;
    for (var x = 0u; x < N_STATES; x = x + 1u) {
        sum = sum + pmat[row + x] * value(node, x, p, n);
    }
    return sum;
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = shape[0];
    let inner = shape[1];
    let p = gid.x;
    if (p >= n) {
        return;
    }
    var exponent: i32 = 0;
    for (var i = 0u; i < inner; i = i + 1u) {
        let node = order[3u * i];
        let base = (node - N_LEAVES) * N_STATES;
        var largest = 0.0;
        for (var s = 0u; s < N_STATES; s = s + 1u) {
            let product = edge(order[3u * i + 1u], s, p, n) * edge(order[3u * i + 2u], s, p, n);
            partials[(base + s) * n + p] = product;
            largest = max(largest, product);
        }
        if (largest > 0.0) {
            let parts = frexp(largest);
            for (var s = 0u; s < N_STATES; s = s + 1u) {
                let at = (base + s) * n + p;
                partials[at] = ldexp(partials[at], -parts.exp);
            }
            exponent = exponent + parts.exp;
        }
    }
    let left = order[3u * inner + 1u];
    let right = order[3u * inner + 2u];
    var total = 0.0;
    for (var s = 0u; s < N_STATES; s = s + 1u) {
        total = total + freqs[s] * (edge(left, s, p, n) * edge(right, s, p, n));
    }
    site[p] = vec2<f32>(total, f32(exponent));
}
