"""Time the WGSL transition matrix rebuild at the sizes a survey reaches.

The rebuild computes P(t) in float-float by the expm1 form, one workgroup per
matrix (hifuku.wgsl.pmat).  The default numbers of matrices are:

- 3: the edges one SPR move of one walker changes;
- 510 and 8190: every edge of a tree of 256 or 4096 taxa, as a branch scale
  changes them;
- 3072: one SPR move of each of 1024 walkers.

Each runs for 4 states (JC69) and 20 states (LG), with edge lengths drawn
from [0.01, 0.9].  Where CUDA is present, the same matrices are rebuilt by
the CUDA engine's own device function, _recompute_p_mat_device, in float64,
with one thread per matrix.

Usage
-----
    python scripts/wgsl_pmat_bench.py
    python scripts/wgsl_pmat_bench.py --matrices 3 8190 --repeats 9

Reading the result
------------------
``compile_ms`` is the first call, which builds the pipeline.  ``run_ms`` runs
from the submission of the dispatch to the end of the read of the output, and
is the shortest of ``--repeats`` later calls, which a preemption of the host
does not lengthen.  ``rate`` is matrices per second.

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

from hifuku.substitution import jc69, lg

MODELS = {4: jc69, 20: lg}


def _lengths(count, seed=0):
    return np.random.default_rng(seed).uniform(0.01, 0.9, count).astype(np.float32)


def wgsl_time(model, lengths, repeats):
    from hifuku.wgsl.device import clear_pipeline_cache, profiling
    from hifuku.wgsl.pmat import transition_matrices_ff
    from hifuku.wgsl.likelihood import choose_arithmetic
    # The first choice in a process runs probe kernels; run them before timing.
    choose_arithmetic()
    clear_pipeline_cache()
    with profiling() as records:
        for _ in range(repeats + 1):
            transition_matrices_ff(model, lengths)
    records = [r for r in records if r.name == "transition matrices"]
    # A count above workgroup_limit() takes several dispatches, each a record.
    per_call = len(records) // (repeats + 1)
    calls = [records[k:k + per_call] for k in range(0, len(records), per_call)]
    compile_s = sum(r.compile_s for r in calls[0])
    return compile_s, min(sum(r.run_s for r in call) for call in calls[1:])


def cuda_time(model, lengths, repeats):
    """The shortest rebuild by the CUDA engine, or None without CUDA."""
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
        return None
    from hifuku.gpu_walk import _recompute_p_mat_device

    @cuda.jit
    def rebuild(edge_len, P, U, eigvals, inv_sqrt_pi, sqrt_pi, n_states):
        k = cuda.grid(1)
        if k < edge_len.shape[1]:
            _recompute_p_mat_device(0, k, edge_len, P, U, eigvals,
                                    inv_sqrt_pi, sqrt_pi, n_states)

    S, B = model.n_states, lengths.size
    args = (cuda.to_device(lengths.reshape(1, B)),
            cuda.device_array((1, B, S, S), dtype=np.float32),
            cuda.to_device(model.U), cuda.to_device(model.eigvals),
            cuda.to_device(model.inv_sqrt_pi), cuda.to_device(model.sqrt_pi), S)
    groups = -(-B // 64)
    rebuild[groups, 64](*args)
    cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        rebuild[groups, 64](*args)
        cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrices", type=int, nargs="+", default=[3, 510, 3072, 8190])
    parser.add_argument("--states", type=int, nargs="+", default=[4, 20], choices=[4, 20])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    print(f"adapter: {adapter_summary()}")
    print(f"{'states':>6s} {'matrices':>8s} {'compile_ms':>10s} {'run_ms':>9s} "
          f"{'rate/s':>10s} {'cuda_ms':>9s}")
    for S in args.states:
        model = MODELS[S]()
        for count in args.matrices:
            lengths = _lengths(count)
            compile_s, run_s = wgsl_time(model, lengths, args.repeats)
            c = cuda_time(model, lengths, args.repeats)
            c = f"{1000 * c:9.3f}" if c is not None else f"{'-':>9s}"
            print(f"{S:6d} {count:8d} {1000 * compile_s:10.1f} {1000 * run_s:9.3f} "
                  f"{count / run_s:10.3g} {c}")


if __name__ == "__main__":
    main()
