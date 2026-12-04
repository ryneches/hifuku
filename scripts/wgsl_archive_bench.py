"""Time the WGSL elite pool at the sizes a survey reaches.

For each batch size and taxon count, the script fills a pool with random
candidates over several batches, and then times one more placement and one
move tally.  The candidates fall on a few thousand cells, so most of them meet
an occupied slot, as they do in a survey.

Where CUDA is present, ``cuda_place_ms`` and ``cuda_tally_ms`` are the same
operations of :mod:`hifuku.gpu_archive` on the same batches, the launches and a
synchronize.

Usage
-----
    python scripts/wgsl_archive_bench.py
    python scripts/wgsl_archive_bench.py --batches 512 4096 --taxa 1024

Reading the result
------------------
``place_ms`` runs from the submission of the seven placement dispatches to
the end of the device work.  ``upload_ms`` is the upload of the batch, to the
end of its copy to the device; WebGPU applies a buffer write at the next
submission, so the script submits an empty one to finish the copy.  ``tally_ms`` is the tally submission.  Each is the shortest
of ``--repeats`` calls after one warm-up.  A time taken on one adapter does
not compare with one taken on another.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

_CELLS = 4096


def _batch(rng, n, state_dim):
    niches = rng.integers(0, _CELLS, n).astype(np.int32)
    fits = (-5000.0 + rng.standard_normal(n) * 20.0).astype(np.float32)
    states = rng.standard_normal((n, state_dim)).astype(np.float32)
    zs = rng.uniform(0.0, 0.3, n)
    moves = rng.integers(0, 4, n).astype(np.int32)
    flags = np.zeros(n, np.int32)
    return niches, fits, states, zs, moves, flags


def wgsl_time(n, state_dim, repeats, seed):
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.device import profiling

    rng = np.random.default_rng(seed)
    arch = WgslArchive(n_niche=_CELLS + 1, capacity=_CELLS, state_dim=state_dim,
                       n_cand=n)
    place = tally = upload = float("inf")
    for _ in range(repeats + 1):
        niches, fits, states, zs, moves, flags = _batch(rng, n, state_dim)
        start = time.perf_counter()
        arch.write_candidates(niches, fits, states, zs)
        # A buffer write is applied at the next submission, so an empty one
        # completes the upload here rather than inside the placement.
        queue = arch.resident.device.queue
        queue.submit([])
        queue.on_submitted_work_done_sync()
        uploaded = time.perf_counter() - start
        with profiling() as records:
            arch.place(_CELLS)
            arch.tally_moves(moves, flags, fits, niches[: n // 4], 4, 64,
                             -4900.0, 20.0)
        upload = min(upload, uploaded)
        place = min(place, records[0].run_s)
        tally = min(tally, records[1].run_s)
    return 1e3 * upload, 1e3 * place, 1e3 * tally


def cuda_time(n, state_dim, repeats, seed):
    try:
        from numba import cuda
        if not cuda.is_available():
            return None
    except Exception:  # noqa: BLE001 - no CUDA of any kind
        return None
    from hifuku import gpu_archive as ga

    rng = np.random.default_rng(seed)
    dev = ga.new_device_archive(_CELLS + 1, _CELLS, state_dim)
    slot = cuda.device_array(n, np.int32)
    out = cuda.device_array(n, np.int32)
    gain = cuda.device_array(n, np.int64)
    place = tally = float("inf")
    for _ in range(repeats + 1):
        niches, fits, states, zs, moves, flags = _batch(rng, n, state_dim)
        d = [cuda.to_device(a) for a in (niches, fits, states, zs, moves, flags)]
        parent = cuda.to_device(niches[: n // 4])
        cuda.synchronize()
        start = time.perf_counter()
        ga.place_candidates(dev, d[0], d[1], d[2], d[3], slot, _CELLS,
                            cand_outcome=out, cand_gain=gain)
        cuda.synchronize()
        placed = time.perf_counter()
        ga.tally_moves[-(-n // 128), 128](
            d[4], d[5], out, gain, d[1], d[0], parent, np.int32(4), np.int32(64),
            np.float64(-4900.0), np.float64(20.0), dev["stat_moves"])
        cuda.synchronize()
        place = min(place, placed - start)
        tally = min(tally, time.perf_counter() - placed)
    return 1e3 * place, 1e3 * tally


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument("--taxa", type=int, nargs="+", default=[64, 1024])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from hifuku.wgsl.device import adapter_summary
    print(f"# adapter: {adapter_summary()}")
    print(f"{'batch':>6} {'taxa':>5} {'upload_ms':>10} {'place_ms':>9} "
          f"{'tally_ms':>9} {'cuda_place_ms':>14} {'cuda_tally_ms':>14}")
    for taxa in args.taxa:
        state_dim = 4 * (2 * taxa - 1)
        for n in args.batches:
            upload, place, tally = wgsl_time(n, state_dim, args.repeats, args.seed)
            cuda_t = cuda_time(n, state_dim, args.repeats, args.seed)
            cp, ct = (f"{cuda_t[0]:14.3f}", f"{cuda_t[1]:14.3f}") if cuda_t else (
                f"{'-':>14}", f"{'-':>14}")
            print(f"{n:6d} {taxa:5d} {upload:10.3f} {place:9.3f} {tally:9.3f} {cp} {ct}")


if __name__ == "__main__":
    main()
