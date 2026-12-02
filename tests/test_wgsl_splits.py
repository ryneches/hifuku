"""Split values, keys and the sorted-key search agree with the host and CUDA."""
import numpy as np
import pytest

from tests.wgsl_support import needs_device

pytestmark = needs_device

LEAVES = """
@group(0) @binding(0) var<storage, read> index: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < arrayLength(&index)) { out[gid.x] = leaf_value(index[gid.x]); }
}
"""

SEARCH = """
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < QUERY_COUNTu) {
        let q = vec2<u32>(data[IN_QUERY + 2u * gid.x], data[IN_QUERY + 2u * gid.x + 1u]);
        out[gid.x] = ref_index(q, IN_TABLE, TABLE_COUNT);
    }
}
"""


def _search(table, queries):
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    from hifuku.wgsl.packing import pack, wgsl_offsets
    packed = pack({"table": np.asarray(table, dtype=np.uint64),
                   "query": np.asarray(queries, dtype=np.uint64)})
    code = (library("split_search") + wgsl_offsets(packed, "IN")
            + SEARCH.replace("QUERY_COUNT", str(len(queries)))
                    .replace("TABLE_COUNT", f"{len(table)}i"))
    raw = run_kernel(code, [packed.words], 4 * max(len(queries), 1),
                     max(1, -(-len(queries) // 64)))
    return np.frombuffer(raw, dtype=np.int32)[:len(queries)].tolist()


def test_leaf_values_equal_the_host():
    from hifuku.tree_io import leaf_value
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    index = np.array(list(range(5000)) + [2**31 - 1, 2**32 - 1], dtype=np.uint32)
    raw = run_kernel(library("splits") + LEAVES, [index], 8 * index.size, -(-index.size // 64))
    got = [int(x) for x in np.frombuffer(raw, dtype=np.uint64)]
    assert got == [leaf_value(int(g)) for g in index]


def test_split_keys_of_a_tree_equal_the_host():
    # Every clade value and key of a random tree, from leaf values combined in
    # post-order on the device, against the host's HifukuTree.
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.synthetic_trees import random_newick
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree
    from hifuku.wgsl.device import run_kernel
    from hifuku.wgsl.library import library
    table = TaxonTable()
    tree = read_tree(random_newick(60, seed=4), table, from_string=True)
    _set_global_leaf_indices(tree, table)
    order = np.array([(k, tree.left_child[k], tree.right_child[k], 0)
                      for k in list(tree.node_order) + [tree.root]], dtype=np.uint32)
    code = library("splits") + f"""
@group(0) @binding(0) var<storage, read> leaves: array<u32>;
@group(0) @binding(1) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(1)
fn main() {{
    for (var i = 0u; i < {tree.n_leaves}u; i = i + 1u) {{ out[i] = leaf_value(leaves[i]); }}
    for (var i = 0u; i < arrayLength(&order); i = i + 1u) {{
        let o = order[i];
        out[o.x] = combine_leaf_values(out[o.y], out[o.z]);
    }}
    let full = out[{tree.root}u];
    for (var v = 0u; v < {tree.n_nodes}u; v = v + 1u) {{
        out[{tree.n_nodes}u + v] = split_key(out[v], full);
    }}
}}
"""
    leaves = tree.global_leaf_indices.astype(np.uint32)
    raw = run_kernel(code, [leaves, order], 16 * tree.n_nodes, 1)
    got = [int(x) for x in np.frombuffer(raw, dtype=np.uint64)]
    full = tree.full_value()
    for v in range(tree.n_nodes):
        assert got[v] == tree.clade_value(v)
        assert got[tree.n_nodes + v] == tree.split_key(v, full)


def test_search_finds_every_key_and_refuses_absent_ones():
    rng = np.random.default_rng(1)
    table = np.unique(rng.integers(0, 2**63, 300, dtype=np.uint64) * np.uint64(2))
    absent = table + np.uint64(1)
    queries = np.concatenate([table, absent])
    want = list(range(len(table))) + [-1] * len(absent)
    assert _search(table, queries) == want


def test_search_of_absent_keys_and_small_tables():
    assert _search([], [5, 0]) == [-1, -1]
    assert _search([7], [7, 6, 8]) == [0, -1, -1]
    big = 2**64 - 1
    assert _search([0, 2**32, big], [0, 2**32, big, 2**32 - 1, 1]) == [0, 1, 2, -1, -1]


def test_search_equals_the_cuda_engines():
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("CUDA required")
    from hifuku.metric.device import ref_index_device
    rng = np.random.default_rng(2)
    table = np.unique(rng.integers(0, 2**63, 500, dtype=np.uint64))
    queries = np.concatenate([table[::3], rng.integers(0, 2**63, 200, dtype=np.uint64)])

    @cuda.jit
    def search(table, queries, out, n):
        i = cuda.grid(1)
        if i < queries.size:
            out[i] = ref_index_device(queries[i], table, n)

    out = cuda.device_array(queries.size, dtype=np.int32)
    search[-(-queries.size // 64), 64](cuda.to_device(table), cuda.to_device(queries),
                                       out, np.int32(table.size))
    assert _search(table, queries) == out.copy_to_host().tolist()
