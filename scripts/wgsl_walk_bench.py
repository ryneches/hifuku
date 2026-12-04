"""Time a survey pass of walkers on a WebGPU device against the CUDA walk.

For each walker count and taxon count, the script builds random walker trees,
a random DNA alignment and three random anchors on one taxon set, puts the
walkers in a WGSL elite pool as parents, and times one pass of ``--steps``
steps with the default move mix: the walk, the placement and the move tally,
in one submission.  It then runs the same pass with every dispatch in a
submission of its own and reports the longest one, with its stage: a browser
or Windows stops a GPU task that runs for about two seconds.

Where CUDA is present, ``cuda_walk_ms`` is the CUDA walk kernel on the same
parents and steps (``walk_gpu``), the launch and a synchronize only; its
placement and tally add about 0.2 to 1.6 ms (``scripts/wgsl_archive_bench.py``).

Usage
-----
    python scripts/wgsl_walk_bench.py
    python scripts/wgsl_walk_bench.py --walkers 256 --taxa 64 --steps 8

Reading the result
------------------
``pass_ms`` runs from the submission to the end of the device work, and is
the shortest of ``--repeats`` passes after one warm-up.  ``longest_ms`` is
host time from a dispatch's own submission to the end of its work, so it
includes about a millisecond of submission and wait: it is an upper bound on
the dispatch, which suits the check against the two-second limit.  Every WGSL step
rebuilds every transition matrix and peels the whole tree, where the CUDA
walk rebuilds the changed edges only.  A time taken on one adapter does not
compare with one taken on another.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wgsl_walker_bench import case  # noqa: E402

from hifuku.params import ArchiveParams  # noqa: E402

_CELL, _EXTENT = 0.02, 4.0


def _setup(walkers, taxa, patterns, steps, folder):
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.walk_state import canon_leaf_names, device_grid, relabel_to
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.walk import WgslWalk

    states, _rows, alignment, model, trees, table = case(4, walkers, taxa, patterns, folder)
    anchors = trees[walkers:walkers + 3]
    for t in trees:
        _set_global_leaf_indices(t, table)
    walk_tree = relabel_to(trees[0], canon_leaf_names(trees[0], table), table)
    triangle = AnchorTriangle.from_anchors(*anchors)
    _n_off, _n_side, _lo, sink = device_grid(_CELL, 0.0, _EXTENT)
    arch = WgslArchive(n_niche=sink + 1, capacity=walkers * (steps + 1) + 8,
                       state_dim=states.shape[1], n_cand=walkers * steps)
    arch.place_candidates(np.arange(walkers, dtype=np.int32),
                          np.full(walkers, -1.0e6, np.float32), states,
                          np.zeros(walkers), sink=sink)
    by_niche = dict(zip(arch.read("niche", 0, walkers).tolist(), range(walkers)))
    slots = np.array([by_niche[m] for m in range(walkers)], dtype=np.int32)
    walk = WgslWalk(arch, walk_tree, anchors, triangle, alignment, model, ArchiveParams(),
                    walkers, steps, _CELL, 0.0, _EXTENT)
    return walk, slots, trees, anchors, triangle, alignment, model, table


def wgsl_time(walk, slots, repeats, seed):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.xoroshiro import initial_states

    niches = np.arange(walk.M, dtype=np.int32)
    best = float("inf")
    for attempt in range(repeats + 1):
        walk.set_rng(initial_states(walk.M, seed))
        with profiling() as records:
            walk.run_pass(slots, niches)
        if attempt > 0:                 # the first pass is the warm-up
            best = min(best, records[0].run_s)
    walk.set_rng(initial_states(walk.M, seed))
    longest, stage = 0.0, ""
    with profiling() as records:
        for step in walk.pass_steps(slots, niches, float("-inf"), float("-inf"),
                                    float("inf")):
            walk.resident.run([step])
    for r in records:
        if r.run_s > longest:
            longest, stage = r.run_s, r.name
    return 1e3 * best, 1e3 * longest, stage


def cuda_time(trees, walkers, anchors, triangle, alignment, model, table, steps,
              repeats, seed):
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - no CUDA of any kind
        return None
    import hifuku.gpu_walk as gpu_walk
    from hifuku.wgsl.xoroshiro import initial_states

    times = []
    real = gpu_walk._walk_kernel_for

    class Timed:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, config):
            launch = self.kernel[config]

            def timed(*args):
                cuda.synchronize()
                start = time.perf_counter()
                launch(*args)
                cuda.synchronize()
                times.append(time.perf_counter() - start)
            return timed

    gpu_walk._walk_kernel_for = lambda n: Timed(real(n))
    try:
        for _ in range(repeats + 1):
            gpu_walk.walk_gpu(trees[:walkers], initial_states(walkers, seed), steps,
                              *anchors, alignment, model, triangle, table,
                              ArchiveParams(), _CELL, 0.0, _EXTENT)
    finally:
        gpu_walk._walk_kernel_for = real
    return 1e3 * min(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--walkers", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--patterns", type=int, default=200)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    print(f"# adapter: {adapter_summary()}; {args.patterns} DNA patterns, "
          f"{args.steps} steps")
    print(f"{'walkers':>7} {'taxa':>5} {'pass_ms':>9} {'longest_ms':>11} "
          f"{'stage':>12} {'cuda_walk_ms':>13}")
    with tempfile.TemporaryDirectory() as tmp:
        folder = pathlib.Path(tmp)
        for taxa in args.taxa:
            for walkers in args.walkers:
                walk, slots, trees, anchors, triangle, aln, model, table = _setup(
                    walkers, taxa, args.patterns, args.steps, folder)
                pass_ms, longest, stage = wgsl_time(walk, slots, args.repeats, args.seed)
                c = cuda_time(trees, walkers, anchors, triangle, aln, model, table,
                              args.steps, args.repeats, args.seed)
                cuda_col = f"{c:13.2f}" if c is not None else f"{'-':>13}"
                print(f"{walkers:7d} {taxa:5d} {pass_ms:9.2f} {longest:11.2f} "
                      f"{stage:>12} {cuda_col}")


if __name__ == "__main__":
    main()
