"""Time the metric block of the walk kernel on its own, at 512 taxa.

The whole kernel is dominated by the transition-matrix rebuild and the peel, so
a change to the metric moves the total by a few percent and is hard to read
there. This runs the metric block alone, in the shapes it has taken, and reports
microseconds per launch over ``M`` walkers. Divide by ``M`` for the per-variation
figure that ``walk_kernel_bench.py`` reports for the whole kernel.

    fill_only   one post-order clade fill on thread 0
    unmasked    that fill plus the block-strided three-anchor parts loop, which
                is the reader from before a chart could hold anchors covering
                different taxa
    sweep_x3    three masked sweeps on thread 0, no parts loop
    serial      three masked_parts_device calls on thread 0, sweep and parts
                together
    strided     what the walk kernel runs: a serial sweep per anchor, then the
                parts loop strided across the block

Two differences carry the argument. ``serial`` less ``sweep_x3`` is the parts
loop with no stride, and ``strided`` less ``sweep_x3`` is the same loop with
one. The gap between them is what a stride is worth, and it is large: the loop
walks every node and pays a binary search over the anchor's reference table for
each one.

``fill_only`` against ``sweep_x3`` is what masking costs, being two more
traversals and the run-length bookkeeping.

Usage
-----
    python scripts/metric_block_bench.py

The trees are synthetic and seeded, so two runs measure the same work. The
kernel is sensitive to ptxas register allocation, so a measurement is comparable
only against another taken on the same GPU.
"""
import time

import numba
import numpy as np
from numba import cuda

from hifuku.chain_tree import (
    _build_node_order,
    fill_clade_value_device,
    masked_sweep_device,
)
from hifuku.metric.device import (
    branch_score_parts_device,
    masked_parts_device,
    masked_parts_strided_device,
    restricted_root_children_device,
)
from hifuku.metric.splits import build_split_ref
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

BLOCK = 128
M = 128
N_TAXA = 512
REPEAT = 20


def _random_newick(labels, rng):
    nodes = [f"{x}:{rng.uniform(0.05, 0.5):.6f}" for x in labels]
    while len(nodes) > 1:
        i = rng.integers(0, len(nodes) - 1)
        a, b = nodes.pop(i), nodes.pop(i)
        nodes.insert(i, f"({a},{b}):{rng.uniform(0.05, 0.5):.6f}")
    return nodes[0].rsplit(":", 1)[0] + ";"


@cuda.jit
def k_fill_only(order, lc, rc, edge, glidx, cv, n_leaves, n_nodes, out):
    m = cuda.blockIdx.x
    if cuda.threadIdx.x == 0:
        fill_clade_value_device(m, order, numba.int32(n_leaves),
                                numba.int32(n_nodes), glidx, cv)
        out[m] = numba.float64(cv[m, n_nodes - 1] & numba.uint64(1))


@cuda.jit
def k_unmasked(order, lc, rc, edge, glidx, cv,
               rh1, rl1, rh2, rl2, rh3, rl3, n_ref,
               n_leaves, n_nodes, out):
    m = cuda.blockIdx.x
    ti = cuda.threadIdx.x
    nt = cuda.blockDim.x
    if ti == 0:
        fill_clade_value_device(m, order, numba.int32(n_leaves),
                                numba.int32(n_nodes), glidx, cv)
    cuda.syncthreads()
    A, B1, B2, B3, c1, c2, c3 = branch_score_parts_device(
        ti, nt, m, lc, rc, edge, numba.int32(n_nodes), cv,
        rh1, rl1, rh2, rl2, rh3, rl3, numba.int32(n_ref))
    if ti == 0:
        out[m] = A + B1 + B2 + B3 + numba.float64(c1 + c2 + c3)


@cuda.jit
def k_sweep_x3(order, edge, lv1, lv2, lv3, cv, run, n_leaves, n_nodes, out):
    m = cuda.blockIdx.x
    if cuda.threadIdx.x == 0:
        masked_sweep_device(m, order, edge, lv1, numba.int32(n_leaves), cv, run)
        acc = numba.float64(run[m, n_nodes - 1])
        masked_sweep_device(m, order, edge, lv2, numba.int32(n_leaves), cv, run)
        acc += numba.float64(run[m, n_nodes - 1])
        masked_sweep_device(m, order, edge, lv3, numba.int32(n_leaves), cv, run)
        out[m] = acc + numba.float64(run[m, n_nodes - 1])


@cuda.jit
def k_serial(order, parent, lc, rc, edge, lv1, lv2, lv3, cv, run,
               rh1, rl1, rh2, rl2, rh3, rl3, n_ref,
               n_leaves, n_nodes, out):
    m = cuda.blockIdx.x
    if cuda.threadIdx.x == 0:
        A1, B1, s1, _ = masked_parts_device(
            m, order, parent, lc, rc, edge, lv1, cv, run,
            rh1, rl1, numba.int32(n_ref), numba.int32(n_leaves),
            numba.int32(n_nodes))
        A2, B2, s2, _ = masked_parts_device(
            m, order, parent, lc, rc, edge, lv2, cv, run,
            rh2, rl2, numba.int32(n_ref), numba.int32(n_leaves),
            numba.int32(n_nodes))
        A3, B3, s3, _ = masked_parts_device(
            m, order, parent, lc, rc, edge, lv3, cv, run,
            rh3, rl3, numba.int32(n_ref), numba.int32(n_leaves),
            numba.int32(n_nodes))
        out[m] = A1 + A2 + A3 + B1 + B2 + B3 + numba.float64(s1 + s2 + s3)


@cuda.jit
def k_strided(order, parent, lc, rc, edge, lv1, lv2, lv3, cv, run,
              rh1, rl1, rh2, rl2, rh3, rl3, n_ref,
              n_leaves, n_nodes, out):
    """What the walk kernel now does: serial sweep, strided parts, per anchor."""
    m = cuda.blockIdx.x
    ti = cuda.threadIdx.x
    nt = cuda.blockDim.x
    sparts = cuda.shared.array((2, BLOCK), numba.float64)
    scount = cuda.shared.array(1, numba.int32)
    sseat = cuda.shared.array(2, numba.int32)
    ssq = cuda.shared.array(3, numba.float64)

    for k in range(3):
        if ti == 0:
            if k == 0:
                masked_sweep_device(m, order, edge, lv1,
                                    numba.int32(n_leaves), cv, run)
            elif k == 1:
                masked_sweep_device(m, order, edge, lv2,
                                    numba.int32(n_leaves), cv, run)
            else:
                masked_sweep_device(m, order, edge, lv3,
                                    numba.int32(n_leaves), cv, run)
            r1, r2 = restricted_root_children_device(
                m, lc, rc, cv, numba.int32(n_leaves), numba.int32(n_nodes))
            sseat[0] = r1
            sseat[1] = r2
            scount[0] = numba.int32(0)
        cuda.syncthreads()

        full_k = cv[m, numba.int32(n_nodes) - numba.int32(1)]
        if k == 0:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, nt, m, parent, cv, run, full_k, sseat[0], sseat[1],
                rh1, rl1, numba.int32(n_ref), numba.int32(n_nodes))
        elif k == 1:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, nt, m, parent, cv, run, full_k, sseat[0], sseat[1],
                rh2, rl2, numba.int32(n_ref), numba.int32(n_nodes))
        else:
            a_p, b_p, c_p, _n = masked_parts_strided_device(
                ti, nt, m, parent, cv, run, full_k, sseat[0], sseat[1],
                rh3, rl3, numba.int32(n_ref), numba.int32(n_nodes))
        sparts[0, ti] = a_p
        sparts[1, ti] = b_p
        cuda.atomic.add(scount, 0, c_p)
        cuda.syncthreads()

        if ti == 0:
            A_k = numba.float64(0.0)
            B_k = numba.float64(0.0)
            for _t in range(BLOCK):
                A_k += sparts[0, _t]
                B_k += sparts[1, _t]
            ssq[k] = A_k + B_k + numba.float64(scount[0])
        cuda.syncthreads()

    if ti == 0:
        out[m] = ssq[0] + ssq[1] + ssq[2]


def main():
    rng = np.random.default_rng(0)
    tt = TaxonTable()
    labels = [f"t{i:04d}" for i in range(N_TAXA)]
    walk = read_tree(_random_newick(labels, rng), tt, from_string=True)
    anchors = [read_tree(_random_newick(labels, rng), tt, from_string=True)
               for _ in range(3)]
    for t in (walk, *anchors):
        g = np.full(t.n_nodes, -1, dtype=np.int32)
        for i in range(t.n_leaves):
            g[i] = tt.index_of(t.names[i])
        t.global_leaf_indices = g

    n_nodes, n_leaves = walk.n_nodes, walk.n_leaves
    order, _pos = _build_node_order(walk)
    refs = [build_split_ref(a) for a in anchors]
    n_ref = len(refs[0].ref_hashes)

    def tile(a):
        return cuda.to_device(np.tile(a, (M, 1)).copy())

    d = dict(
        order=cuda.to_device(np.tile(order, (M, 1, 1)).copy()),
        parent=tile(walk.parent.astype(np.int32)),
        lc=tile(walk.left_child.astype(np.int32)),
        rc=tile(walk.right_child.astype(np.int32)),
        edge=tile(np.where(np.isfinite(walk.edge_len),
                           walk.edge_len, 0.0).astype(np.float32)),
        glidx=cuda.to_device(walk.global_leaf_indices[:n_leaves]
                             .astype(np.int32)),
        cv=cuda.to_device(np.zeros((M, n_nodes), dtype=np.uint64)),
        run=cuda.to_device(np.zeros((M, n_nodes), dtype=np.float32)),
        out=cuda.to_device(np.zeros(M, dtype=np.float64)),
    )
    lv = [cuda.to_device(walk.masked_leaf_values(walk.leaf_labels))
          for _ in range(3)]
    rh = [cuda.to_device(r.ref_hashes) for r in refs]
    rl = [cuda.to_device(r.ref_lengths) for r in refs]

    def timeit(fn):
        fn()
        cuda.synchronize()
        ts = []
        for _ in range(REPEAT):
            cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                fn()
            cuda.synchronize()
            ts.append((time.perf_counter() - t0) / 10 * 1e6)
        return float(np.median(ts))

    shapes = {
        "fill_only": lambda: k_fill_only[M, BLOCK](
            d["order"], d["lc"], d["rc"], d["edge"], d["glidx"], d["cv"],
            n_leaves, n_nodes, d["out"]),
        "unmasked": lambda: k_unmasked[M, BLOCK](
            d["order"], d["lc"], d["rc"], d["edge"], d["glidx"], d["cv"],
            rh[0], rl[0], rh[1], rl[1], rh[2], rl[2], n_ref,
            n_leaves, n_nodes, d["out"]),
        "sweep_x3": lambda: k_sweep_x3[M, BLOCK](
            d["order"], d["edge"], lv[0], lv[1], lv[2], d["cv"], d["run"],
            n_leaves, n_nodes, d["out"]),
        "serial": lambda: k_serial[M, BLOCK](
            d["order"], d["parent"], d["lc"], d["rc"], d["edge"],
            lv[0], lv[1], lv[2], d["cv"], d["run"],
            rh[0], rl[0], rh[1], rl[1], rh[2], rl[2], n_ref,
            n_leaves, n_nodes, d["out"]),
        "strided": lambda: k_strided[M, BLOCK](
            d["order"], d["parent"], d["lc"], d["rc"], d["edge"],
            lv[0], lv[1], lv[2], d["cv"], d["run"],
            rh[0], rl[0], rh[1], rl[1], rh[2], rl[2], n_ref,
            n_leaves, n_nodes, d["out"]),
    }

    print(f"taxa={N_TAXA} nodes={n_nodes} walkers={M} block={BLOCK}")
    got = {name: timeit(fn) for name, fn in shapes.items()}
    print()
    print(f"  {'shape':10s} {'us/launch':>10s} {'us/variation':>13s}")
    for name, us in got.items():
        print(f"  {name:10s} {us:10.1f} {us / M:13.3f}")

    print()
    print("  what each difference isolates, per variation:")
    print(f"    masking, being two more traversals   "
          f"{(got['sweep_x3'] - got['fill_only']) / M:8.3f}")
    print(f"    the parts loop with no stride        "
          f"{(got['serial'] - got['sweep_x3']) / M:8.3f}")
    print(f"    the parts loop with one              "
          f"{(got['strided'] - got['sweep_x3']) / M:8.3f}")
    print()
    print(f"    the block before masking             {got['unmasked'] / M:8.3f}")
    print(f"    the block as it runs now             {got['strided'] / M:8.3f}")
    print(f"    what masking costs the block         "
          f"{(got['strided'] - got['unmasked']) / M:8.3f}")


if __name__ == "__main__":
    main()
