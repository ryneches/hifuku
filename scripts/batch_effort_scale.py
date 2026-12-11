"""Measure how the walker count of a device survey changes its QD-score curve.

The walker count M is the batch size of the survey's MAP-Elites generation:
the device draws the parents of every pass in a batch from one snapshot of
the archive, so a niche found during a batch cannot be walked from until the
next one.  Two forms bound how M can change the QD-score curve Q(v)
(docs/theory/algebra/lim2022accelerated-soberon1993accumulation-batch-effort-scale.py):
a lag, Q(v - c(M)), which a long survey absorbs, and an effort scale,
Q(v / s(M)), which multiplies the variations to halt by s(M).

``run`` surveys problem classes of ``datasets/benchmark/`` on the CUDA engine
at stated walker counts, to the same number of variations at every M, with
no halt.  The checkpoint interval is 8 M walk steps, so that 8 device passes
share each parent snapshot at every M, as in a fitted survey
(``DEVICE_PASSES_PER_CHECKPOINT``), and only the batch size changes.  The
budget is a multiple of every interval, so every run makes the same number of
variations.

Each run appends one JSON line to ``batch-effort-scale.jsonl.gz`` in the
folder of its class: the settings, the device and commit, the survey time,
and at every checkpoint the variations, the niche count and the QD-score row
(S, N, m) of :mod:`hifuku.halt`.  A run already in the file is not run again.

``analyze`` reads those files and prints, per class:

- the throughput at each M;
- the variations at which the QD-score rule halts each run, at tau 0.25
  and 0.1;
- the shift in log2 v that brings the curve at 2M onto the curve at M, at
  each level of log2 v.  A constant shift is the effort scale and equals
  log2 s(2M) / s(M); a shift that shrinks is the lag;
- the same shift between seeds at one M, which is the noise floor of the
  shift between walker counts.

The QD-score of a run depends on its offset.  The analysis reads every run of
a class with one offset, the lowest ``m`` of any of them.

Usage
-----
    python scripts/batch_effort_scale.py run \\
        --classes dna-16taxa-1000sites dna-256taxa-100sites \\
        --walkers 384 192 96 48 --seeds 0 1 2 --checkpoints 2731
    python scripts/batch_effort_scale.py analyze
"""
import argparse
import datetime
import gzip
import importlib.util
import json
import pathlib
import sys
import time
import warnings
from collections import defaultdict

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
CLASSES = _HERE.parent / "datasets" / "benchmark"
FILE_NAME = "batch-effort-scale.jsonl.gz"

#: Device passes that share one parent snapshot.  The same as a fitted survey.
PASSES_PER_SNAPSHOT = 8

#: Thresholds at which the analysis applies the QD-score halting rule.
TAUS = (0.25, 0.1)

#: Levels of log2 v at which the analysis compares the curves.
LEVELS = range(13, 30)


def _bench():
    """The benchmark script, for its problem classes and its provenance."""
    spec = importlib.util.spec_from_file_location("bench", _HERE / "bench.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench"] = module
    spec.loader.exec_module(module)
    return module


def interval(walkers: int, walk_steps: int) -> int:
    """Variations between two checkpoints at this walker count."""
    return PASSES_PER_SNAPSHOT * walkers * walk_steps


def read_runs(path: pathlib.Path) -> list[dict]:
    """The runs that a file holds, or none if there is no file."""
    if not path.exists():
        return []
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


# -- run ----------------------------------------------------------------------

def run_one(bench, name: str, walkers: int, seed: int, budget: int) -> dict:
    """Survey class ``name`` at ``walkers`` walkers to ``budget`` variations."""
    from hifuku.driver import fit_survey, run_survey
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
    params = fit_survey(backend, ctx, params)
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
        "engine": "cuda", "device": bench._device_name("cuda"),
        "commit": bench._git_commit(), "dirty": bench._git_dirty(),
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "variations": int(history[-1, 0]),
        "seconds": seconds,
        "phase_seconds": {k: float(v) for k, v in result.phase_seconds.items()},
        "cell": float(params.cell),
        "history": history[:, :2].tolist(),
        "qd": qd[:, :3].tolist(),
        "dropped": int(getattr(result, "n_dropped", 0) or 0),
    }


def run(args, p):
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
    for name in args.classes:
        path = args.folder / name / FILE_NAME
        done = {(r["walkers"], r["seed"], r["budget"]) for r in read_runs(path)}
        for seed in args.seeds:
            for m in args.walkers:
                if (m, seed, budget) in done:
                    continue
                r = run_one(bench, name, m, seed, budget)
                with gzip.open(path, "at") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{name:28s} M={m:4d} seed={seed} {r['variations']:>10d} variations "
                      f"{r['seconds']:7.1f} s  {throughput(r):9.0f} var/s  "
                      f"{int(r['history'][-1][1]):6d} niches", flush=True)


# -- analyze ------------------------------------------------------------------

def throughput(r: dict) -> float:
    """Variations per second of the illumination phase of a run."""
    return r["variations"] / r["phase_seconds"].get("illumination", r["seconds"])


def series(r: dict, offset: float, every: int, key: str):
    """log2 v and log2 Q of a run, at the checkpoints that are multiples of
    ``every``, so that runs at different M share one grid.  Q is the niche
    count (``key`` "niches") or the QD-score with ``offset`` ("qd")."""
    h = np.asarray(r["history"], float)
    q = np.asarray(r["qd"], float)
    n = min(len(h), len(q))
    h, q = h[-n:], q[-n:]
    v = h[:, 0]
    y = q[:, 0] - q[:, 1] * offset if key == "qd" else h[:, 1]
    keep = (v > 0) & (np.mod(v, every) == 0)
    return np.log2(v[keep]), np.log2(np.maximum(y[keep], 1e-300))


def shift(la, ya, lb, yb, level: float) -> float:
    """log2 v at which curve B reaches the Q that curve A reaches at log2 v =
    ``level``, less ``level``.  NaN outside either curve.  Curve B is read
    through its running maximum, so that it can be inverted."""
    if not la[0] <= level <= la[-1]:
        return np.nan
    q = np.interp(level, la, ya)
    yb = np.maximum.accumulate(yb)
    if not yb[0] <= q <= yb[-1]:
        return np.nan
    return float(np.interp(q, yb, lb) - level)


def halt_at(r: dict, tau: float) -> int | None:
    """Variations at which the QD-score rule halts this run at ``tau``, or None."""
    from hifuku.halt import qd_halts
    h = np.asarray(r["history"], float)
    q = np.asarray(r["qd"], float)
    n = min(len(h), len(q))
    h, q = h[-n:], q[-n:]
    v = h[:, 0]
    for i in range(1, n):
        if qd_halts(v, q[:, 0], q[:, 1], q[:, 2], i, tau):
            return int(v[i])
    return None


def analyze_class(name: str, runs: list[dict], say=print):
    offset = min(min(np.asarray(r["qd"])[:, 2]) for r in runs)
    every = max(r["checkpoint_every"] for r in runs)
    walkers = sorted({r["walkers"] for r in runs})
    by_m = {m: sorted((r for r in runs if r["walkers"] == m), key=lambda r: r["seed"])
            for m in walkers}
    devices = sorted({str(r.get("device")) for r in runs})
    say(f"\n== {name}: {len(runs)} runs, {runs[0]['variations']} variations each, "
        f"offset {offset:.2f}, device {', '.join(devices)}")
    say("throughput, var/s (median over seeds): "
        + "  ".join(f"M={m}: {np.median([throughput(r) for r in by_m[m]]):.0f}"
                    for m in walkers))
    say("variations to halt, per seed: " + " | ".join(f"tau {t}" for t in TAUS))
    for m in walkers:
        cols = []
        for t in TAUS:
            cols.append(" ".join(f"{x:>9d}" if x else "        -"
                                 for x in (halt_at(r, t) for r in by_m[m])))
        say(f"  M={m:4d}: " + " | ".join(cols))
    for key in ("niches", "qd"):
        curves = {m: [series(r, offset, every, key) for r in by_m[m]] for m in walkers}
        mean = {}
        for m, cs in curves.items():
            n = min(len(c[0]) for c in cs)
            mean[m] = (cs[0][0][:n], np.mean([c[1][:n] for c in cs], axis=0))
        top = min(c[0][-1] for c in mean.values())
        levels = [lv for lv in LEVELS if lv <= top]
        say(f"{key}: final mean log2 Q: "
            + "  ".join(f"M={m}: {mean[m][1][-1]:.3f}" for m in walkers))
        say(f"{key}: shift log2 v(2M) - log2 v(M), at log2 v(M) = "
            + " ".join(f"{lv:>5d}" for lv in levels))
        for m in walkers:
            if 2 * m in mean:
                s = [shift(*mean[m], *mean[2 * m], lv) for lv in levels]
                say(f"  M={m:4d} -> {2 * m:4d}:{'':27s}"
                    + " ".join(f"{x:+5.2f}" for x in s))
        say(f"{key}: seed spread, sd of the shift between seeds at one M")
        for m in walkers:
            sd = []
            for lv in levels:
                vals = [shift(*a, *b, lv) for i, a in enumerate(curves[m])
                        for j, b in enumerate(curves[m]) if i != j]
                vals = [x for x in vals if np.isfinite(x)]
                sd.append(np.std(vals) if vals else np.nan)
            say(f"  M={m:4d}:{'':37s}" + " ".join(f"{x:5.2f}" for x in sd))


def analyze(args, p):
    names = args.classes or sorted(d.name for d in args.folder.iterdir()
                                   if (d / FILE_NAME).exists())
    if not names:
        p.error(f"no {FILE_NAME} under {args.folder}")
    for name in names:
        runs = read_runs(args.folder / name / FILE_NAME)
        if runs:
            analyze_class(name, runs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--folder", type=pathlib.Path, default=CLASSES,
                   help="the folder of the problem classes")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="survey classes at stated walker counts")
    r.add_argument("--classes", nargs="+", required=True)
    r.add_argument("--walkers", nargs="+", type=int, required=True)
    r.add_argument("--seeds", nargs="+", type=int, default=[0])
    r.add_argument("--checkpoints", type=int, required=True,
                   help="the budget, in checkpoints of the largest walker count")
    r.set_defaults(func=run)
    a = sub.add_parser("analyze", help="compare the curves at different walker counts")
    a.add_argument("--classes", nargs="*", help="default: every class with runs")
    a.set_defaults(func=analyze)
    args = p.parse_args(argv)
    args.func(args, p)


if __name__ == "__main__":
    main()
