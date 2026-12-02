"""Time the WGSL survey primitives at the sizes a survey reaches.

Three kernels, each with one invocation per walker:

- ``draws``: each walker draws 1024 xoroshiro128+ words;
- ``keys``: each walker computes the leaf values and the clade value of every
  node of one tree of n taxa, by a post-order pass, as a walk step keys its
  splits;
- ``search``: each walker looks up 2n keys in a sorted table of 2n - 3 keys,
  the size of an anchor's split table.

Each kernel folds its results into one word per walker by exclusive or, so
the copy back to the host is small and the time is the work.  Where CUDA is
present, the same work runs in a small Numba kernel built from the CUDA
engine's own device functions, for comparison.

Usage
-----
    python scripts/wgsl_primitives_bench.py
    python scripts/wgsl_primitives_bench.py --walkers 256 --taxa 256 --repeats 9

Reading the result
------------------
``compile_ms`` is the first call, which builds the pipeline.  ``run_ms`` runs
from the submission of the dispatch to the end of the read of the output, and
is the shortest of ``--repeats`` later calls, which a preemption of the host
does not lengthen.  ``rate`` is draws, keys or searches per second.

``cuda_ms`` is the launch and a synchronize, with no copy back to the host, so
it leaves out the submission and the read that ``run_ms`` holds.  Those cost
about 0.3 ms on an NVIDIA GB10, so the two columns compare only where the work
is much larger than that.  A time taken on one adapter does not compare with
one taken on another.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

DRAWS = """
@group(0) @binding(0) var<storage, read> states: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= arrayLength(&states)) { return; }
    let w = states[gid.x];
    var state = Xoroshiro(w.xy, w.zw);
    var acc = vec2<u32>(0u);
    for (var k = 0u; k < 1024u; k = k + 1u) { acc = acc ^ xoroshiro_next(&state); }
    out[gid.x] = acc;
}
"""

KEYS = """
@group(0) @binding(0) var<storage, read> leaves: array<u32>;
@group(0) @binding(1) var<storage, read> order: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> clade: array<vec2<u32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= WALKERSu) { return; }
    let base = gid.x * NODESu;
    var acc = vec2<u32>(0u);
    for (var i = 0u; i < LEAVESu; i = i + 1u) { clade[base + i] = leaf_value(leaves[i]); }
    for (var i = 0u; i < arrayLength(&order); i = i + 1u) {
        let o = order[i];
        let c = combine_leaf_values(clade[base + o.y], clade[base + o.z]);
        clade[base + o.x] = c;
        acc = acc ^ c;
    }
    out[gid.x] = acc;
}
"""

SEARCH = """
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= WALKERSu) { return; }
    var acc = 0i;
    for (var q = 0u; q < QUERIESu; q = q + 1u) {
        let at = IN_QUERY + 2u * ((gid.x * 7919u + q) % QUERIESu);
        acc = acc ^ ref_index(vec2<u32>(data[at], data[at + 1u]), IN_TABLE, TABLE_SIZEi);
    }
    out[gid.x] = acc;
}
"""


def _tree(n_taxa, seed=0):
    table = TaxonTable()
    tree = read_tree(random_newick(n_taxa, seed), table, from_string=True)
    from hifuku.archive import _set_global_leaf_indices
    _set_global_leaf_indices(tree, table)
    order = np.array([(k, tree.left_child[k], tree.right_child[k], 0)
                      for k in list(tree.node_order) + [tree.root]], dtype=np.uint32)
    return tree, order


def _key_table(n_taxa, seed=0):
    rng = np.random.default_rng(seed)
    table = np.unique(rng.integers(0, 2**63, 2 * n_taxa - 3, dtype=np.uint64))
    queries = np.concatenate([table, table[: 3] + np.uint64(1)])[: 2 * n_taxa]
    return table, queries


def _wgsl_time(code, inputs, out_nbytes, workgroups, repeats, scratch=()):
    from hifuku.wgsl.device import clear_pipeline_cache, profiling, run_kernel
    clear_pipeline_cache()
    with profiling() as records:
        for _ in range(repeats + 1):
            run_kernel(code, inputs, out_nbytes, workgroups, scratch=scratch)
    return records[0].compile_s, min(r.run_s for r in records[1:])


def wgsl_rows(walkers, taxa, repeats):
    from hifuku.wgsl.library import library
    from hifuku.wgsl.packing import pack, wgsl_offsets
    from hifuku.wgsl.xoroshiro import initial_states
    groups = -(-walkers // 64)
    rows = []
    states = initial_states(walkers, 1).view(np.uint32).reshape(-1, 4)
    compile_s, run_s = _wgsl_time(library("xoroshiro") + DRAWS, [states], 8 * walkers,
                                  groups, repeats)
    rows.append(("draws", walkers, 1024 * walkers, compile_s, run_s))
    for n in taxa:
        tree, order = _tree(n)
        code = (library("splits") + KEYS).replace("WALKERS", str(walkers)) \
            .replace("NODES", str(tree.n_nodes)).replace("LEAVES", str(tree.n_leaves))
        compile_s, run_s = _wgsl_time(
            code, [tree.global_leaf_indices.astype(np.uint32), order], 8 * walkers, groups,
            repeats, scratch=[8 * walkers * tree.n_nodes])
        rows.append((f"keys n={n}", walkers, walkers * tree.n_nodes, compile_s, run_s))
        table, queries = _key_table(n)
        packed = pack({"table": table, "query": queries})
        code = (library("split_search") + wgsl_offsets(packed, "IN") + SEARCH) \
            .replace("WALKERS", str(walkers)).replace("QUERIES", str(len(queries))) \
            .replace("TABLE_SIZE", str(len(table)))
        compile_s, run_s = _wgsl_time(code, [packed.words], 4 * walkers, groups, repeats)
        rows.append((f"search n={n}", walkers, walkers * len(queries), compile_s, run_s))
    return rows


def cuda_rows(walkers, taxa, repeats):
    try:
        from numba import cuda
        if not cuda.is_available():
            return []
    except Exception:
        return []
    import numba
    from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_next

    from hifuku.chain_tree import combine_leaf_values_device, leaf_value_device
    from hifuku.metric.device import ref_index_device

    @cuda.jit
    def draws(states, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.uint64(0)
            for _ in range(1024):
                acc ^= xoroshiro128p_next(states, m)
            out[m] = acc

    @cuda.jit
    def keys(leaves, order, clade, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.uint64(0)
            for i in range(leaves.size):
                clade[m, i] = leaf_value_device(numba.int32(leaves[i]))
            for i in range(order.shape[0]):
                c = combine_leaf_values_device(clade[m, order[i, 1]], clade[m, order[i, 2]])
                clade[m, order[i, 0]] = c
                acc ^= c
            out[m] = acc

    @cuda.jit
    def search(table, queries, out):
        m = cuda.grid(1)
        if m < out.size:
            acc = numba.int32(0)
            n = queries.size
            for q in range(n):
                acc ^= ref_index_device(queries[(m * 7919 + q) % n], table,
                                        numba.int32(table.size))
            out[m] = acc

    def timed(launch):
        launch()
        cuda.synchronize()
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            launch()
            cuda.synchronize()
            best = min(best, time.perf_counter() - start)
        return best

    groups = -(-walkers // 64)
    rows = []
    states = create_xoroshiro128p_states(walkers, seed=1)
    out = cuda.device_array(walkers, dtype=np.uint64)
    rows.append(("draws", walkers, 1024 * walkers, timed(lambda: draws[groups, 64](states, out))))
    for n in taxa:
        tree, order = _tree(n)
        leaves = cuda.to_device(tree.global_leaf_indices.astype(np.int32))
        d_order = cuda.to_device(order.astype(np.int32))
        clade = cuda.device_array((walkers, tree.n_nodes), dtype=np.uint64)
        rows.append((f"keys n={n}", walkers, walkers * tree.n_nodes,
                     timed(lambda: keys[groups, 64](leaves, d_order, clade, out))))
        table, queries = _key_table(n)
        d_table, d_queries = cuda.to_device(table), cuda.to_device(queries)
        found = cuda.device_array(walkers, dtype=np.int32)
        rows.append((f"search n={n}", walkers, walkers * len(queries),
                     timed(lambda: search[groups, 64](d_table, d_queries, found))))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--walkers", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--taxa", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    print(f"adapter: {adapter_summary()}")
    print(f"{'kernel':16s} {'walkers':>7s} {'compile_ms':>10s} {'run_ms':>9s} "
          f"{'rate/s':>10s} {'cuda_ms':>9s}")
    for walkers in args.walkers:
        cuda = {name: t for name, _w, _n, t in cuda_rows(walkers, args.taxa, args.repeats)}
        for name, w, work, compile_s, run_s in wgsl_rows(walkers, args.taxa, args.repeats):
            c = f"{1000 * cuda[name]:9.3f}" if name in cuda else f"{'-':>9s}"
            print(f"{name:16s} {w:7d} {1000 * compile_s:10.1f} {1000 * run_s:9.3f} "
                  f"{work / run_s:10.3g} {c}")


if __name__ == "__main__":
    main()
