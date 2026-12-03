"""Time the WGSL walker moves at the sizes a survey reaches.

For each number of walkers and tree size, the script builds random walker
trees and three random anchors on one taxon set, and times
:func:`hifuku.wgsl.moves.walk_moves` for ``--steps`` steps with the default move
mix.  Walkers whose output does not fit one storage binding go in several
dispatches, and the column sums the dispatches of one call.

Where CUDA is present, ``cuda_ms`` is the CUDA engine's walk kernel
(``walk_gpu``) for the same steps, the launch and a synchronize only.  That
kernel also rebuilds the transition matrices, peels a likelihood of 50 DNA
patterns and places every candidate on the chart, which the WGSL move kernel
does not, so the two columns do not compare as like for like.

Usage
-----
    python scripts/wgsl_moves_bench.py
    python scripts/wgsl_moves_bench.py --walkers 256 --taxa 64 --steps 8

Reading the result
------------------
``moves_ms`` runs from the submission of the dispatch to the end of the read
of the output, and is the shortest of ``--repeats`` calls after one warm-up;
the arithmetic is chosen before the timing.  A time taken on one adapter does
not compare with one taken on another.
"""
from __future__ import annotations

import argparse
import pathlib
import tempfile

from hifuku.params import ArchiveParams


def wgsl_time(states, rng, steps, params, repeats):
    from hifuku.wgsl.device import profiling
    from hifuku.wgsl.likelihood import choose_arithmetic
    from hifuku.wgsl.moves import walk_moves
    arithmetic = choose_arithmetic()
    walk_moves(states, rng, steps, params, arithmetic)
    best = float("inf")
    for _ in range(repeats):
        with profiling() as records:
            walk_moves(states, rng, steps, params, arithmetic)
        best = min(best, sum(r.run_s for r in records if r.name == "walker moves"))
    return best


def cuda_time(ctrees, anchors, triangle, alignment, table, rng, steps, params, repeats):
    """The shortest walk kernel on the walker trees, or None without CUDA."""
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
        return None
    import hifuku.gpu_walk as gpu_walk
    from hifuku.substitution import jc69
    from wgsl_walker_bench import _TimedLaunch
    times = []
    real = gpu_walk._walk_kernel_for
    gpu_walk._walk_kernel_for = lambda n: _TimedLaunch(real(n), times)
    try:
        for _ in range(repeats + 1):
            gpu_walk.walk_gpu(ctrees, rng, steps, *anchors, alignment, jc69(), triangle,
                              table, params)
    finally:
        gpu_walk._walk_kernel_for = real
    return min(times[1:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--walkers", type=int, nargs="+", default=[256, 4096])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 512])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    from hifuku.wgsl.xoroshiro import initial_states
    from wgsl_placement_bench import case
    params = ArchiveParams()
    print(f"adapter: {adapter_summary()}")
    print(f"{'walkers':>7s} {'taxa':>5s} {'steps':>5s} {'moves_ms':>9s} {'cuda_ms':>9s}")
    with tempfile.TemporaryDirectory() as name:
        folder = pathlib.Path(name)
        for walkers in args.walkers:
            for taxa in args.taxa:
                states, ctrees, anchors, triangle, aln, table = case(walkers, taxa, folder)
                rng = initial_states(walkers, 1)
                t = wgsl_time(states, rng, args.steps, params, args.repeats)
                c = cuda_time(ctrees, anchors, triangle, aln, table, rng, args.steps, params,
                              args.repeats)
                c = f"{1000 * c:9.1f}" if c is not None else f"{'-':>9s}"
                print(f"{walkers:7d} {taxa:5d} {args.steps:5d} {1000 * t:9.1f} {c}")


if __name__ == "__main__":
    main()
