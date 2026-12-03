// The post-order of each walker's tree, one invocation per walker, by the
// iterative depth-first search of the CUDA walk (_rebuild_node_order_dfs_device
// in hifuku.chain_tree), so that both engines visit nodes in the same order.
// hifuku.wgsl.walker puts the constants N_NODES, N_LEAVES and WORKGROUP before
// this source.
//
// A walker's state is the archive's flat row of 4 N_NODES float32 values:
// parent, left child, right child and edge length of each node, with -1 for
// none.  The root is node N_NODES - 1.  Each output row is (node, left, right),
// non-root internal nodes first and the root last.

@group(0) @binding(0) var<storage, read> states: array<f32>;
@group(0) @binding(1) var<storage, read_write> orders: array<i32>;
@group(0) @binding(2) var<storage, read_write> stacks: array<i32>;

// An index stored as a float32 integer; round() is exact on integers.
fn link(m: u32, block: u32, node: i32) -> i32 {
    return i32(round(states[(m * 4u + block) * N_NODES + u32(node)]));
}

@compute @workgroup_size(WORKGROUP)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let m = gid.x;
    if (m >= arrayLength(&states) / (4u * N_NODES)) {
        return;
    }
    // Node and phase of each stack entry, side by side.  A binary tree pushes
    // each internal node once to descend and once to emit, so N_NODES entries
    // suffice.
    let base = m * 2u * N_NODES;
    stacks[base] = i32(N_NODES) - 1;
    stacks[base + 1u] = 0;
    var top = 1u;
    var row = m * (N_LEAVES - 1u) * 3u;
    loop {
        if (top == 0u) { break; }
        top = top - 1u;
        let node = stacks[base + 2u * top];
        let phase = stacks[base + 2u * top + 1u];
        let left = link(m, 1u, node);
        let right = link(m, 2u, node);
        if (phase == 1) {
            orders[row] = node;
            orders[row + 1u] = left;
            orders[row + 2u] = right;
            row = row + 3u;
        } else {
            // Emit after the children; push the right child first so that the
            // left one is visited first.
            stacks[base + 2u * top + 1u] = 1;
            top = top + 1u;
            if (right >= i32(N_LEAVES)) {
                stacks[base + 2u * top] = right;
                stacks[base + 2u * top + 1u] = 0;
                top = top + 1u;
            }
            if (left >= i32(N_LEAVES)) {
                stacks[base + 2u * top] = left;
                stacks[base + 2u * top + 1u] = 0;
                top = top + 1u;
            }
        }
    }
}
