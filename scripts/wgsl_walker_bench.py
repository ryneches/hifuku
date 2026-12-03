"""Time the WGSL walker fitness at the sizes a survey reaches.

For each number of states (4: JC69, 20: LG), number of walkers and tree size,
the script builds random walker trees on one taxon table and a random
alignment of ``--patterns`` distinct columns.  It times the three kernels that
:func:`hifuku.wgsl.walker.walker_fitness` runs: the post-order of each walker
(``orders``), the float-float transition matrices of every edge
(``matrices``) and the peel with the product and the fitness (``peel``).
Walkers whose partials do not fit one storage binding go in several
dispatches, and each column sums the dispatches of one call.

Where CUDA is present, ``cuda_ms`` is the CUDA engine's seed-evaluation
kernel (``evaluate_gpu``) on the same trees: the launch and a synchronize,
with no host preparation and no copy.  That kernel orders each tree, rebuilds
every matrix and peels it, as the three WGSL kernels do, and it also places
each tree on the chart, which the WGSL kernels do not.

Usage
-----
    python scripts/wgsl_walker_bench.py
    python scripts/wgsl_walker_bench.py --walkers 256 --taxa 64 --repeats 5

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
import time

import numpy as np

from hifuku.alignment import load_alignment
from hifuku.gpu_walk import _canon_leaf_names, _relabel_to, canonical_flat, flatten_host
from hifuku.pruning import _leaf_rows
from hifuku.substitution import jc69, lg
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

MODELS = {4: (jc69, "ACGT"), 20: (lg, "ACDEFGHIKLMNPQRSTVWY")}
KERNELS = {"walker orders": "orders", "transition matrices": "matrices",
           "walker peel": "peel"}


def case(n_states, walkers, taxa, patterns, folder, seed=0):
    """Walker states, leaf rows, alignment, model, trees and taxon table."""
    make, symbols = MODELS[n_states]
    rng = np.random.default_rng(seed)
    rows = ["".join(rng.choice(list(symbols), patterns)) for _ in range(taxa)]
    fasta = folder / f"bench{n_states}_{taxa}.fasta"
    fasta.write_text("".join(f">t{i}\n{row}\n" for i, row in enumerate(rows)))
    table = TaxonTable()
    trees = [read_tree(random_newick(taxa, seed + k), table, from_string=True)
             for k in range(walkers + 3)]
    alignment = load_alignment(str(fasta), table)
    model = make()
    canon = _canon_leaf_names(trees[0], table)
    walking = [_relabel_to(t, canon, table) for t in trees[:walkers]]
    states = np.stack([canonical_flat(flatten_host(t.parent, t.left_child, t.right_child,
                                                   t.edge_len, t.n_nodes),
                                      t.n_nodes, t.n_leaves) for t in walking])
    return (states, _leaf_rows(walking[0], alignment, model), alignment, model,
            trees, table)


def wgsl_times(states, rows, alignment, model, repeats):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.walker import walker_fitness
    arithmetic = choose_arithmetic()
    walker_fitness(states, rows, alignment, model, arithmetic)
    best = {}
    for _ in range(repeats):
        with profiling() as records:
            walker_fitness(states, rows, alignment, model, arithmetic)
        call = {}
        for r in records:
            if r.name in KERNELS:
                call[KERNELS[r.name]] = call.get(KERNELS[r.name], 0.0) + r.run_s
        for key, value in call.items():
            best[key] = min(best.get(key, float("inf")), value)
    return best


class _TimedLaunch:
    """A CUDA kernel whose launches record their time, with a synchronize."""

    def __init__(self, kernel, times):
        self.kernel, self.times = kernel, times

    def __getitem__(self, config):
        from numba import cuda
        launch = self.kernel[config]

        def timed(*args):
            cuda.synchronize()
            start = time.perf_counter()
            launch(*args)
            cuda.synchronize()
            self.times.append(time.perf_counter() - start)
        return timed


def cuda_time(trees, alignment, model, table, walkers, repeats):
    """The shortest seed-evaluation kernel on the walker trees, or None."""
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
        return None
    import hifuku.gpu_walk as gpu_walk
    from hifuku.anchor_triangle import AnchorTriangle
    anchors = trees[walkers:walkers + 3]
    triangle = AnchorTriangle.from_anchors(*anchors)
    times = []
    real = gpu_walk._eval_kernel_for
    gpu_walk._eval_kernel_for = lambda n: _TimedLaunch(real(n), times)
    try:
        for _ in range(repeats + 1):
            gpu_walk.evaluate_gpu(trees[:walkers], *anchors, alignment, model, triangle, table)
    finally:
        gpu_walk._eval_kernel_for = real
    return min(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states", type=int, nargs="+", default=[4, 20], choices=[4, 20])
    parser.add_argument("--walkers", type=int, nargs="+", default=[256, 1024])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--patterns", type=int, default=500)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    print(f"adapter: {adapter_summary()}")
    print(f"{'states':>6s} {'walkers':>7s} {'taxa':>5s} {'orders_ms':>9s} {'matrices_ms':>11s} "
          f"{'peel_ms':>9s} {'total_ms':>9s} {'cuda_ms':>9s}")
    with tempfile.TemporaryDirectory() as name:
        folder = pathlib.Path(name)
        for S in args.states:
            for walkers in args.walkers:
                for taxa in args.taxa:
                    states, rows, aln, model, trees, table = case(S, walkers, taxa,
                                                                  args.patterns, folder)
                    t = wgsl_times(states, rows, aln, model, args.repeats)
                    c = cuda_time(trees, aln, model, table, walkers, args.repeats)
                    c = f"{1000 * c:9.1f}" if c is not None else f"{'-':>9s}"
                    print(f"{S:6d} {walkers:7d} {taxa:5d} {1000 * t['orders']:9.2f} "
                          f"{1000 * t['matrices']:11.1f} {1000 * t['peel']:9.1f} "
                          f"{1000 * sum(t.values()):9.1f} {c}")


if __name__ == "__main__":
    main()
