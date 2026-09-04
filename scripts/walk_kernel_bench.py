"""Time the device walk kernel, in microseconds per candidate variation.

The walk kernel is the hot path of a GPU survey. This measures it directly
rather than through a survey, because a survey's run-to-run spread is about
7 percent and cannot resolve a change smaller than that. The trees and the
alignment here are synthetic and seeded, so two runs measure the same work.

Usage
-----
    python scripts/walk_kernel_bench.py
    python scripts/walk_kernel_bench.py --taxa 256 --patterns 200
    python scripts/walk_kernel_bench.py --restricted

By default the three anchors carry the same taxa as the surveyed gene, so the
metric reads every leaf and the measurement covers the common case.
``--restricted`` drops taxa from each anchor instead, which is the case where
the walking tree is read against three different subsets of its own leaves.

Reading the result
------------------
Report the median. The spread line says how much the run-to-run noise was, and
a difference smaller than that spread is not a measurement. Raise ``--passes``
to trade wall time for a tighter spread.

The kernel is sensitive to ptxas register allocation, up to 24 percent, and
``constants._WALK_MAX_REGISTERS`` is pinned so that measurements of other
changes stay comparable. A measurement taken on another GPU is not comparable
to one taken here.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from numba import cuda

from hifuku.alignment import Alignment, AlignmentIndex
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.backend import RunContext
from hifuku.constants import _WALK_MAX_REGISTERS
from hifuku.gpu_backend import CudaBackend
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import lg
from hifuku.taxa import TaxonTable


def _alignment(rng, labels, taxon_table, n_patterns):
    """A random amino-acid alignment over ``labels``, one column per pattern."""
    patterns = rng.integers(0, 20, size=(len(labels), n_patterns)).astype(np.uint8)
    weights = np.ones(n_patterns, dtype=np.int32)
    index = AlignmentIndex(taxon_table, list(labels))
    return Alignment(seq_type="AA", index=index, patterns=patterns,
                     weights=weights, n_sites=int(weights.sum()))


def _anchor_labels(labels, k, restricted):
    """The taxa anchor ``k`` carries.

    With ``restricted``, each anchor drops a different tenth of the taxa, so the
    three share no common set and every pair still shares most of it.
    """
    if not restricted:
        return list(labels)
    n = len(labels)
    drop = set(range(k, n, 10))
    return [lbl for i, lbl in enumerate(labels) if i not in drop]


def measure(n_taxa, n_patterns, n_walkers, n_passes, n_repeat, restricted):
    rng = np.random.default_rng(0)
    taxon_table = TaxonTable()
    labels = [f"t{i:04d}" for i in range(n_taxa)]

    gene_alignment = _alignment(rng, labels, taxon_table, n_patterns)
    gene_tree = nj_tree(gene_alignment, taxon_table)
    anchors = []
    for k in range(3):
        sub = _anchor_labels(labels, k, restricted)
        anchors.append(nj_tree(_alignment(rng, sub, taxon_table, n_patterns),
                               taxon_table))

    triangle = AnchorTriangle.from_anchors(*anchors)
    ctx = RunContext(anchors=tuple(anchors), alignment=gene_alignment,
                     model=lg(), start_trees=[gene_tree], triangle=triangle,
                     taxon_table=taxon_table)

    backend = CudaBackend()
    params = ArchiveParams.resolve(backend.caps.defaults, dict(
        cell=0.1, n_iters=4096, seed=0, logl_margin=25.0,
        checkpoint_every=1024, converge=False, n_walkers=n_walkers))
    handle = backend.prepare(ctx, params)
    backend.seed(handle)

    keys = backend.read_keys(handle, 0)
    if keys.size == 0:
        raise SystemExit("the seeded archive is empty, so there is nothing to "
                         "walk from")

    # Many passes inside one timed region, so the launch overhead does not
    # dominate and the spread stays small enough to resolve a few percent.
    per_region = params.n_walkers * params.walk_steps * n_passes
    floor = -1e30

    # One untimed region, so the kernel is compiled and the caches are warm.
    backend.submit_batch(handle, keys, per_region, floor)
    backend.sync()

    times = []
    for _ in range(n_repeat):
        cuda.synchronize()
        started = time.perf_counter()
        backend.submit_batch(handle, keys, per_region, floor)
        backend.sync()
        times.append((time.perf_counter() - started) / per_region * 1e6)
    return np.array(times), params, anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--taxa", type=int, default=512)
    parser.add_argument("--patterns", type=int, default=101)
    parser.add_argument("--walkers", type=int, default=128)
    parser.add_argument("--passes", type=int, default=32,
                        help="device passes inside one timed region")
    parser.add_argument("--repeat", type=int, default=12,
                        help="timed regions, one measurement each")
    parser.add_argument("--restricted", action="store_true",
                        help="give each anchor its own taxon subset")
    parser.add_argument("--resources", action="store_true",
                        help="also report registers, shared memory and spill")
    args = parser.parse_args()

    times, params, anchors = measure(
        args.taxa, args.patterns, args.walkers, args.passes, args.repeat,
        args.restricted)

    leaves = " ".join(str(a.n_leaves) for a in anchors)
    print(f"taxa={args.taxa} patterns={args.patterns} "
          f"walkers={params.n_walkers} K={params.walk_steps} "
          f"anchor leaves: {leaves}")
    print(f"  median {np.median(times):8.2f} us per variation")
    print(f"  mean   {np.mean(times):8.2f} +/- {np.std(times):.2f}")
    print(f"  min    {np.min(times):8.2f}   max {np.max(times):8.2f}")
    spread = (np.max(times) - np.min(times)) / np.median(times) * 100
    print(f"  spread {spread:.1f}% of the median")

    if args.resources:
        # What ptxas gave the kernel.  A change that moves the time without
        # moving these is not an allocation effect, which is worth knowing
        # before reaching for the register cap.
        from hifuku.gpu_walk import _walk_kernel_for
        k = _walk_kernel_for(20)
        one = lambda d: next(iter(d.values()))          # noqa: E731
        print(f"  registers/thread {one(k.get_regs_per_thread()):6d}"
              f"   (capped at {_WALK_MAX_REGISTERS})")
        print(f"  shared/block     {one(k.get_shared_mem_per_block()):6d} bytes")
        print(f"  local/thread     {one(k.get_local_mem_per_thread()):6d} bytes"
              f"   (spill)")


if __name__ == "__main__":
    main()
