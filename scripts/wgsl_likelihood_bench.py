"""Time the CPU, CUDA and WGSL likelihood engines on the same trees.

Each engine computes the total log-likelihood of a random tree and a random
alignment.  The trees and the alignments are synthetic and seeded, so two runs
measure the same work.  Each time is the shortest of ``--repeats`` full calls,
after one call that compiles the kernels.  A full call includes the uploads,
and for WGSL the creation of the pipelines, because the stateless entry points
of both device engines allocate per call.

Usage
-----
    python scripts/wgsl_likelihood_bench.py
    python scripts/wgsl_likelihood_bench.py --taxa 64 256 --repeats 9

Reading the result
------------------
The shortest of several calls is the time that a preemption of the host did
not lengthen.  The WGSL column depends on the adapter and on the float-float
variant that the self-test chose, which the first line prints.  A time taken
on one adapter is not comparable to one taken on another.
"""
from __future__ import annotations

import argparse
import pathlib
import tempfile
import time

import numpy as np

from hifuku.alignment import load_alignment
from hifuku.pruning import log_likelihood as cpu_log_likelihood
from hifuku.substitution import gtr, lg
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

SYMBOLS = {"DNA": "ACGT", "AA": "ACDEFGHIKLMNPQRSTVWY"}
MODELS = {"DNA": lambda: gtr(np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8]),
                             np.array([0.3, 0.2, 0.25, 0.25])),
          "AA": lg}


def random_newick(n_leaves, seed):
    """A random rooted binary tree with branch lengths in [0.01, 0.9]."""
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{rng.uniform(0.01, 0.9):.6g}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{rng.uniform(0.01, 0.9):.6g}")
    return pool[0].rsplit(":", 1)[0] + ";"


def random_case(directory, n_taxa, n_sites, seq_type, seed):
    """A random tree, and an alignment of ``n_sites`` distinct-looking columns."""
    rng = np.random.default_rng(seed + 1)
    rows = ["".join(rng.choice(list(SYMBOLS[seq_type]), n_sites)) for _ in range(n_taxa)]
    fasta = pathlib.Path(directory) / f"bench{seed}.fasta"
    fasta.write_text("".join(f">t{i}\n{row}\n" for i, row in enumerate(rows)))
    table = TaxonTable()
    tree = read_tree(random_newick(n_taxa, seed), table, from_string=True)
    return tree, load_alignment(str(fasta), table)


def shortest(call, repeats):
    """The shortest elapsed time of ``repeats`` calls, in milliseconds."""
    call()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return 1000.0 * best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--sites", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    from hifuku.wgsl.likelihood import choose_arithmetic, log_likelihood
    arithmetic = choose_arithmetic()
    try:
        from numba import cuda
        from hifuku.gpu_pruning import log_likelihood_gpu
        has_cuda = cuda.is_available()
    except Exception:
        has_cuda = False

    print(f"adapter: {adapter_summary()}   variant: {arithmetic}")
    print(f"{'states':>6} {'taxa':>5} {'patterns':>8} {'cpu_ms':>9} {'cuda_ms':>9} {'wgsl_ms':>9}")
    with tempfile.TemporaryDirectory() as directory:
        for seq_type in ("DNA", "AA"):
            model = MODELS[seq_type]()
            for n_taxa in args.taxa:
                tree, aln = random_case(directory, n_taxa, args.sites, seq_type, seed=n_taxa)
                cpu = shortest(lambda: cpu_log_likelihood(tree, aln, model), args.repeats)
                device = (f"{shortest(lambda: log_likelihood_gpu(tree, aln, model), args.repeats):9.2f}"
                          if has_cuda else f"{'-':>9}")
                wgsl = shortest(lambda: log_likelihood(tree, aln, model, arithmetic=arithmetic),
                                args.repeats)
                print(f"{model.n_states:6d} {n_taxa:5d} {aln.patterns.shape[1]:8d} "
                      f"{cpu:9.2f} {device} {wgsl:9.2f}")


if __name__ == "__main__":
    main()
