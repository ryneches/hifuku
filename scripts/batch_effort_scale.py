"""Measure how the walker count of a device survey enters its QD-score curve.

The walker count M is the batch size of the survey's MAP-Elites generation:
the device draws the parents of every pass in a batch from one snapshot of
the archive, so a niche found during a batch cannot be walked from until the
next one.  Two forms bound how M can enter the QD-score curve Q(v)
(docs/theory/algebra/lim2022accelerated-soberon1993accumulation-batch-effort-scale.py):
a lag, Q(v - c(M)), which a long survey absorbs, and an effort scale,
Q(v / s(M)), which multiplies the variations to halt by s(M).

Each run surveys one problem class of ``datasets/benchmark/`` on the CUDA
engine at a stated walker count, to the same number of variations at every
M, with no halt.  The checkpoint interval is 8 M walk steps, so that 8 device
passes share each parent snapshot at every M, as in a fitted survey
(``DEVICE_PASSES_PER_CHECKPOINT``), and only the batch size changes.  The
budget is a multiple of every interval, so every run makes the same number
of variations.

Each run writes one JSON line: the settings, the survey time, and at every
checkpoint the variations, the niche count and the QD-score row (S, N, m) of
:mod:`hifuku.halt`.  The QD-score of a run depends on its offset; read every
run of a class with one offset, the lowest ``m`` of any of them, to compare
them.  A run already in the output file is not run again.

Usage
-----
    python scripts/batch_effort_scale.py OUT.jsonl \\
        --classes dna-16taxa-1000sites dna-256taxa-100sites \\
        --walkers 384 192 96 48 --seeds 0 1 2 --checkpoints 2731
"""
import argparse
import dataclasses
import importlib.util
import json
import pathlib
import sys
import time
import warnings

_HERE = pathlib.Path(__file__).resolve().parent

#: Device passes that share one parent snapshot.  The same as a fitted survey.
PASSES_PER_SNAPSHOT = 8


def _bench():
    """The benchmark script, for its problem classes."""
    spec = importlib.util.spec_from_file_location("bench", _HERE / "bench.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench"] = module
    spec.loader.exec_module(module)
    return module


def interval(walkers: int, walk_steps: int) -> int:
    """Variations between two checkpoints at this walker count."""
    return PASSES_PER_SNAPSHOT * walkers * walk_steps


def run_one(bench, name: str, walkers: int, seed: int, budget: int) -> dict:
    """Survey class ``name`` at ``walkers`` walkers to ``budget`` variations."""
    from hifuku.driver import _resolve_cell, run_survey
    from hifuku.gpu_backend import CudaBackend
    from hifuku.params import ArchiveParams
    ctx = bench.class_context(name)
    backend = CudaBackend()
    walk_steps = int(backend.caps.defaults.get("walk_steps", 1))
    params = ArchiveParams.resolve(backend.caps.defaults, {
        "n_iters": budget, "seed": seed, "n_walkers": walkers,
        "walk_steps": walk_steps,
        "checkpoint_every": interval(walkers, walk_steps),
        "converge": False, "force_full_run": True})
    params = _resolve_cell(ctx, params)
    begun = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_survey(backend, ctx, params, monitor=False)
    seconds = time.perf_counter() - begun
    history = result.history
    qd = result.qd
    return {
        "class": name, "walkers": walkers, "seed": seed, "walk_steps": walk_steps,
        "checkpoint_every": int(params.checkpoint_every), "budget": budget,
        "variations": int(history[-1, 0]),
        "seconds": seconds,
        "phase_seconds": {k: float(v) for k, v in result.phase_seconds.items()},
        "cell": float(params.cell),
        "history": history[:, :2].tolist(),
        "qd": qd[:, :3].tolist(),
        "dropped": int(getattr(result, "n_dropped", 0) or 0),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--walkers", nargs="+", type=int, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--checkpoints", type=int, required=True,
                   help="the budget, in checkpoints of the largest walker count")
    args = p.parse_args(argv)
    bench = _bench()
    from hifuku.gpu_backend import CudaBackend
    walk_steps = int(CudaBackend().caps.defaults.get("walk_steps", 1))
    largest = interval(max(args.walkers), walk_steps)
    for m in args.walkers:
        if largest % interval(m, walk_steps):
            p.error(f"the interval at {m} walkers does not divide the one at "
                    f"{max(args.walkers)}, so the runs would not make the same "
                    f"number of variations")
    budget = args.checkpoints * largest
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["class"], r["walkers"], r["seed"], r["budget"]))
    for name in args.classes:
        for seed in args.seeds:
            for m in args.walkers:
                if (name, m, seed, budget) in done:
                    continue
                r = run_one(bench, name, m, seed, budget)
                with args.out.open("a") as f:
                    f.write(json.dumps(r) + "\n")
                rate = r["variations"] / r["phase_seconds"].get("illumination", r["seconds"])
                print(f"{name:28s} M={m:4d} seed={seed} {r['variations']:>10d} variations "
                      f"{r['seconds']:7.1f} s  {rate:9.0f} var/s  "
                      f"{int(r['history'][-1][1]):6d} niches", flush=True)


if __name__ == "__main__":
    main()
