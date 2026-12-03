"""Time the WGSL walker placement at the sizes a survey reaches.

For each number of walkers and tree size, the script builds random walker
trees and three random anchor trees on one taxon set, and times the two
kernels that :func:`hifuku.wgsl.placement.walker_placement` runs: the walker
orders and the placement, which reads each walker against the three anchors
and places it on the chart.

Where CUDA is present, ``cuda_ms`` is the CUDA engine's seed-evaluation kernel
(``evaluate_gpu``) on the same trees: the launch and a synchronize, with no
host preparation and no copy.  That kernel also orders each tree, rebuilds its
transition matrices and peels a likelihood, which the WGSL placement does not.
The script gives it a DNA alignment of 50 patterns, so that the peel takes a
small share of its time.

Usage
-----
    python scripts/wgsl_placement_bench.py
    python scripts/wgsl_placement_bench.py --walkers 256 --taxa 64 --repeats 5

Reading the result
------------------
Each WGSL column runs from the submission of the dispatch to the end of the
read of the output, and is the shortest of ``--repeats`` calls after one
warm-up; the arithmetic is chosen before the timing.  A time taken on one
adapter does not compare with one taken on another.
"""
from __future__ import annotations

import argparse
import pathlib
import tempfile

import numpy as np

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import _set_global_leaf_indices
from hifuku.gpu_walk import _canon_leaf_names, _relabel_to, canonical_flat, flatten_host
from hifuku.substitution import jc69
from hifuku.synthetic_trees import ordered_random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

KERNELS = {"walker orders": "orders", "walker placement": "placement"}


def case(walkers, taxa, folder, seed=0):
    """Walker states, walker trees, anchors, triangle, alignment and table."""
    rng = np.random.default_rng(seed)
    table = TaxonTable()
    labels = [f"t{i}" for i in range(taxa)]
    trees = [read_tree(ordered_random_newick(labels, rng), table, from_string=True)
             for _ in range(walkers + 3)]
    for t in trees:
        _set_global_leaf_indices(t, table)
    walking, anchors = trees[:walkers], trees[walkers:]
    canon = _canon_leaf_names(walking[0], table)
    ctrees = [_relabel_to(t, canon, table) for t in walking]
    for t in ctrees:
        _set_global_leaf_indices(t, table)
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in ctrees])
    rows = ["".join(rng.choice(list("ACGT"), 50)) for _ in range(taxa)]
    fasta = folder / f"placement{taxa}.fasta"
    fasta.write_text("".join(f">{name}\n{row}\n" for name, row in zip(labels, rows)))
    alignment = load_alignment(str(fasta), table)
    return states, ctrees, anchors, AnchorTriangle.from_anchors(*anchors), alignment, table


def wgsl_times(states, chart, repeats):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.placement import walker_placement
    arithmetic = choose_arithmetic()
    walker_placement(states, chart, arithmetic)
    best = {}
    for _ in range(repeats):
        with profiling() as records:
            walker_placement(states, chart, arithmetic)
        call = {}
        for r in records:
            if r.name in KERNELS:
                call[KERNELS[r.name]] = call.get(KERNELS[r.name], 0.0) + r.run_s
        for key, value in call.items():
            best[key] = min(best.get(key, float("inf")), value)
    return best


def cuda_time(ctrees, anchors, triangle, alignment, table, repeats):
    """The shortest seed-evaluation kernel on the walker trees, or None."""
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
        return None
    import hifuku.gpu_walk as gpu_walk
    # The script's own folder is on the path when it runs.
    from wgsl_walker_bench import _TimedLaunch
    times = []
    real = gpu_walk._eval_kernel_for
    gpu_walk._eval_kernel_for = lambda n: _TimedLaunch(real(n), times)
    try:
        for _ in range(repeats + 1):
            gpu_walk.evaluate_gpu(ctrees, *anchors, alignment, jc69(), triangle, table)
    finally:
        gpu_walk._eval_kernel_for = real
    return min(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--walkers", type=int, nargs="+", default=[256, 1024])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    from hifuku.wgsl.placement import chart_data
    print(f"adapter: {adapter_summary()}")
    print(f"{'walkers':>7s} {'taxa':>5s} {'orders_ms':>9s} {'placement_ms':>12s} "
          f"{'total_ms':>9s} {'cuda_ms':>9s}")
    with tempfile.TemporaryDirectory() as name:
        folder = pathlib.Path(name)
        for walkers in args.walkers:
            for taxa in args.taxa:
                states, ctrees, anchors, triangle, aln, table = case(walkers, taxa, folder)
                chart = chart_data(ctrees[0], anchors, triangle)
                t = wgsl_times(states, chart, args.repeats)
                c = cuda_time(ctrees, anchors, triangle, aln, table, args.repeats)
                c = f"{1000 * c:9.1f}" if c is not None else f"{'-':>9s}"
                print(f"{walkers:7d} {taxa:5d} {1000 * t['orders']:9.2f} "
                      f"{1000 * t['placement']:12.1f} {1000 * sum(t.values()):9.1f} {c}")


if __name__ == "__main__":
    main()
