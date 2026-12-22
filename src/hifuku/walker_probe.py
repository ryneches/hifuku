"""Choose a device survey's walker count by timing survey passes.

A device fit bounds the walker count by what the device can hold: memory, the
size of one binding, the waves of resident walkers, and ``ARCHIVE_WALK_M``.
Throughput does not always rise up to that bound.  It levels off gradually as
the device's throughput limits are reached, and it can fall again when the
walkers' working set outgrows the device's caches and address translation
(Volkov 2016, §6.7), which no device query reports.  So the fit times passes
instead of predicting them.

The probe times survey passes at the bound and at each halving of it, down to
``WALKER_PROBE_SMALLEST``, and keeps the smallest count whose pass throughput
is at least ``WALKER_PROBE_FRACTION`` of the best measured.  Fewer walkers cost
the survey only throughput: the walker count does not change the QD-score
curve of a survey against its variations (the study ``studies/batch-effort-scale/``),
and the memory the walkers do not take goes to the elite pool.

A sweep costs a few seconds to tens of seconds, so its result is cached on
disk under :func:`cache_dir`, for the device, the version of Hifuku, the state
count and the walk steps.  One result serves genes of other taxon and pattern
counts too: genes whose size (:func:`walker_size`) is within
``WALKER_PROBE_BUCKET_OCTAVES`` octaves of its own.  Between two results the
knee is interpolated on log-log axes; from one, it is scaled by
``WALKER_PROBE_KNEE_EXPONENT`` (:func:`estimate`).  A result serves only while
its sweep answers for the fit's bound (:func:`answers_for`), and the estimate
is never above the bound.

A sweep is merged with an earlier sweep of the same size rather than replacing
it, by keeping the highest rate measured at each count (:func:`merged`).  Other
work on the machine can only slow a pass, so a sweep taken while something else
held the device reads low at every count, and lowest at the largest counts.
Without the merge, such a sweep would hold a survey at a count below the
device's own knee for as long as the cache lived.

Ref: little1961queuing; volkov2016latency (section 3.1), derived in
docs/theory/algebra/little1961queuing-volkov2016latency-walker-knee-bucket.py.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from hifuku.constants import (WALKER_PROBE_BUCKET_OCTAVES, WALKER_PROBE_FRACTION,
                              WALKER_PROBE_KNEE_EXPONENT, WALKER_PROBE_PASSES,
                              WALKER_PROBE_SMALLEST, WALKER_PROBE_WARMUP)

#: The environment variable that names the cache folder.
CACHE_VARIABLE = "HIFUKU_CACHE_DIR"

#: The file in the cache folder that holds the probe results.
CACHE_FILE = "walker-probe.json"


def candidates(bound: int, smallest: int = WALKER_PROBE_SMALLEST) -> list[int]:
    """The walker counts a probe times, in ascending order.

    These are ``bound`` and each halving of it that is at least ``smallest``.
    A bound at or below ``smallest`` gives the bound alone.
    """
    bound = int(bound)
    counts = [bound]
    while counts[-1] // 2 >= smallest:
        counts.append(counts[-1] // 2)
    return sorted(counts)


def knee(rates: dict, fraction: float = WALKER_PROBE_FRACTION) -> int:
    """The smallest walker count whose rate is at least ``fraction`` of the
    best rate in ``rates``, a map of walker count to throughput."""
    best = max(rates.values())
    return min(m for m, r in rates.items() if r >= fraction * best)


def cache_dir() -> Path:
    """The folder of Hifuku's cached measurements.

    ``HIFUKU_CACHE_DIR`` when it is set.  Otherwise ``hifuku`` under
    ``XDG_CACHE_HOME`` or ``~/.cache`` on Linux, under ``~/Library/Caches`` on
    macOS, and under ``LOCALAPPDATA`` on Windows.
    """
    named = os.environ.get(CACHE_VARIABLE)
    if named:
        return Path(named)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "hifuku"
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / "hifuku" / "Cache"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "hifuku"


def gene_shape(ctx, params) -> dict:
    """What the cost of a pass depends on, besides the device and the walker
    count: the taxon, pattern and state counts, and the walk steps."""
    return {"taxa": int(ctx.start_trees[0].n_leaves),
            "patterns": int(ctx.alignment.patterns.shape[1]),
            "states": int(ctx.model.n_states), "walk_steps": int(params.walk_steps)}


def _version() -> str:
    try:
        from hifuku._version import __version__
        return str(__version__)
    except Exception:  # noqa: BLE001 - an uninstalled tree
        return "unknown"


def walker_size(shape: dict) -> int:
    """The size of a gene for the probe's buckets: the bytes of one walker's
    partial likelihoods (one vector of float32 per internal node but the
    root's two children, as the walk keeps them) and transition matrices (one
    per node of the rooted tree), which hold most of a walker's memory and
    most of its work.  The same on every engine, so that each engine's cache
    reads the same sizes."""
    taxa, states = int(shape["taxa"]), int(shape["states"])
    partials = max(taxa - 2, 1) * states * int(shape["patterns"])
    matrices = (2 * taxa - 1) * states * states
    return 4 * (partials + matrices)


def cache_key(engine: str, device: str, shape: dict) -> str:
    """The key of the probe results of a bucket family: the engine, the
    device, the version of Hifuku, the state count and walk steps of the
    gene, and the probe's own constants.

    The taxon and pattern counts are not in the key: they set the gene's
    size, by which :func:`estimate` chooses among the results under the key.
    The bound is not in it either.  Where memory sets it, it follows the free
    memory at the time of the fit, which changes from run to run.
    """
    return json.dumps({"engine": engine, "device": device, "hifuku": _version(),
                       "states": int(shape.get("states", 0)),
                       "walk_steps": int(shape.get("walk_steps", 0)),
                       "fraction": WALKER_PROBE_FRACTION,
                       "smallest": WALKER_PROBE_SMALLEST}, sort_keys=True)


def answers_for(point: dict, bound: int) -> bool:
    """True when a cached sweep answers for ``bound``.

    The knee belongs to the device and the gene, and the bound only limits
    it.  A sweep answers when ``bound`` is no larger than its own bound, or
    when it was fastest below its own bound.  A sweep that was fastest at its
    own bound says nothing about larger counts, which might be faster still.
    The knee need not be within ``bound``: :func:`estimate` limits its count
    to the bound.
    """
    return bound <= point["bound"] or point["fastest"] < point["bound"]


def estimate(points: list, size: int, bound: int,
             octaves: float = WALKER_PROBE_BUCKET_OCTAVES,
             exponent: float = WALKER_PROBE_KNEE_EXPONENT) -> dict | None:
    """The walker count for a gene of ``size`` from the results of other
    sweeps, or None when no result is in its bucket.

    A result serves when its size is within ``octaves`` octaves of ``size``
    and it answers for ``bound`` (:func:`answers_for`).  With serving results on
    both sides of ``size``, the knee is read off the log-log line through the
    nearest one on each side.  Otherwise the nearest result's knee is scaled
    by ``(size / its size) ** exponent``.  The count is rounded, and lies
    between 1 and ``bound``.  The return also says how the count was found
    and from which sizes.
    """
    serving = [p for p in points
               if abs(math.log2(size / p["size"])) <= octaves and answers_for(p, bound)]
    if not serving:
        return None
    below = [p for p in serving if p["size"] <= size]
    above = [p for p in serving if p["size"] >= size]
    if below and above:
        lo = max(below, key=lambda p: p["size"])
        hi = min(above, key=lambda p: p["size"])
        if lo["size"] == hi["size"]:
            knee_at, how, used = float(lo["walkers"]), "measured", [lo]
        else:
            t = math.log(size / lo["size"]) / math.log(hi["size"] / lo["size"])
            knee_at = math.exp(math.log(lo["walkers"])
                               + t * (math.log(hi["walkers"]) - math.log(lo["walkers"])))
            how, used = "interpolated", [lo, hi]
    else:
        near = min(serving, key=lambda p: abs(math.log(size / p["size"])))
        knee_at = near["walkers"] * (size / near["size"]) ** exponent
        how, used = "scaled", [near]
    walkers = int(min(bound, max(1, round(knee_at))))
    return {"walkers": walkers, "how": how, "from": [int(p["size"]) for p in used]}


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def cached(key: str) -> list:
    """The results cached under ``key``, one for each gene size swept: a
    list of dicts with the size, the knee, the bound, the fastest count and
    the rates.  Empty when there are none."""
    entry = _read(cache_dir() / CACHE_FILE).get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("points"), list):
        return []
    return [p for p in entry["points"]
            if isinstance(p, dict) and {"size", "walkers", "bound", "fastest"} <= p.keys()]


def merged(earlier: dict | None, result: dict) -> dict:
    """``result`` carrying the highest rate either sweep measured at a count.

    Other work on the machine can only slow a pass, which is why
    :func:`pass_rate` keeps the fastest of the passes it times.  The same holds
    between runs.  A sweep taken while something else held the device reads low
    at every count, and lowest at the largest counts, whose working set
    competes for the same memory and caches, so the knee it measures sits below
    the one the device would give on its own.  Replacing a sweep with such a
    reading would keep a survey at that count for as long as the cache lived.

    The highest rate ever measured at a count is therefore the best estimate of
    the rate a quiet device gives, and the knee is read off those.  A sweep that
    was bounded low still contributes the counts it did time.

    This assumes the device's own throughput does not fall.  A device made
    permanently slower, by a driver or firmware change that the cache key does
    not name, keeps a rate it can no longer reach until the cache is cleared.

    Sweeps that carry no rates are not merged: the later one stands.
    """
    if not (isinstance(earlier, dict) and earlier.get("rates")
            and result.get("rates")):
        return result
    rates = dict(earlier["rates"])
    for count, rate in result["rates"].items():
        rates[count] = max(rate, rates.get(count, rate))
    by_count = {int(count): rate for count, rate in rates.items()}
    return {**result, "rates": rates, "walkers": knee(by_count),
            "fastest": max(by_count, key=by_count.get), "bound": max(by_count)}


def store(key: str, result: dict) -> dict:
    """Add ``result``, the sweep of one gene size, to the results under ``key``,
    merged with an earlier sweep of the same size (:func:`merged`).

    The file is written to a temporary name and then renamed, so a reader
    never sees a part of it.  A cache that cannot be written is not an error:
    the next fit measures again.

    Returns the point now held for that size, which is what the fit reads,
    whether or not the cache could be written.
    """
    point = result
    path = cache_dir() / CACHE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = _read(path)
        points = cached(key)
        point = merged(next((p for p in points
                             if p["size"] == result["size"]), None), result)
        kept = [p for p in points if p["size"] != point["size"]]
        entries[key] = {"points": sorted(kept + [point], key=lambda p: p["size"])}
        temporary = path.with_name(f"{path.name}.{os.getpid()}.partial")
        temporary.write_text(json.dumps(entries, indent=1, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except OSError:
        pass
    return point


def pass_rate(backend, ctx, params, walkers: int) -> float:
    """Variations per second of one survey pass at ``walkers`` walkers.

    The survey is prepared and seeded at that count, with a budget of a few
    passes, so that its elite pool is small.  ``WALKER_PROBE_WARMUP`` passes
    are not timed.  Of the ``WALKER_PROBE_PASSES`` timed passes, the fastest
    one counts, because a pass can only be slowed by other work on the
    machine.  The survey's device memory is released before the return.
    """
    k = int(params.walk_steps)
    per_pass = walkers * k
    probe = replace(params.fitted(walkers), checkpoint_every=per_pass,
                    n_iters=per_pass * (WALKER_PROBE_WARMUP + WALKER_PROBE_PASSES + 1))
    handle = backend.prepare(ctx, probe)
    try:
        backend.seed(handle)
        backend.sync()
        keys = backend.read_keys(handle, 0)
        backend.read_stats(handle)
        best = float("inf")
        for i in range(WALKER_PROBE_WARMUP + WALKER_PROBE_PASSES):
            begun = time.perf_counter()
            backend.submit_batch(handle, keys, per_pass, float("-inf"))
            backend.sync()
            if i >= WALKER_PROBE_WARMUP:
                best = min(best, time.perf_counter() - begun)
    finally:
        backend.release(handle)
        del handle
        gc.collect()
    return per_pass / best


def probe(backend, ctx, params, bound: int, *, engine: str, device: str,
          shape: dict) -> int:
    """The walker count to run, at most ``bound``: estimated from the cached
    sweeps of genes in the same bucket (:func:`estimate`), or from a sweep of
    :func:`candidates` timed by :func:`pass_rate`, which is then cached."""
    counts = candidates(bound)
    if len(counts) == 1:
        return counts[0]
    key = cache_key(engine, device, shape)
    size = walker_size(shape)
    found = estimate(cached(key), size, bound)
    if found is not None:
        return found["walkers"]
    rates = {m: pass_rate(backend, ctx, params, m) for m in counts}
    point = store(key, {
        "size": size, "taxa": int(shape["taxa"]),
        "patterns": int(shape["patterns"]),
        "walkers": knee(rates), "bound": int(bound),
        "fastest": max(rates, key=rates.get),
        "rates": {str(m): r for m, r in rates.items()},
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    # The knee of this sweep merged with any earlier one, so a sweep taken
    # while something else held the device does not set this run's count
    # either.  The bound still limits it: it is what this device can hold now.
    return min(int(point["walkers"]), int(bound))
