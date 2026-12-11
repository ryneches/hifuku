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
disk, per device and per gene shape, under :func:`cache_dir`.  A cached result
is read again only for the same device, the same version of Hifuku and the
same gene shape, and only while its count is within the fit's bound
(:func:`still_holds`).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from hifuku.constants import (WALKER_PROBE_FRACTION, WALKER_PROBE_PASSES,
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


def cache_key(engine: str, device: str, shape: dict) -> str:
    """The key of one probe result: the engine, the device, the version of
    Hifuku, the gene shape and the probe's own constants.

    The bound is not in the key.  Where memory sets it, it follows the free
    memory at the time of the fit, which changes from run to run.
    """
    return json.dumps({"engine": engine, "device": device, "hifuku": _version(),
                       "shape": shape, "fraction": WALKER_PROBE_FRACTION,
                       "smallest": WALKER_PROBE_SMALLEST}, sort_keys=True)


def still_holds(hit: dict, bound: int) -> bool:
    """True when a cached result answers for ``bound``.

    The knee belongs to the device and the gene shape, and the bound only
    limits it.  So a cached knee holds when it is within the bound, unless
    the bound has grown past the bound of the cached sweep and that sweep was
    fastest at its own bound, where a larger count might be faster still.
    """
    if hit["walkers"] > bound:
        return False
    return bound <= hit["bound"] or hit["fastest"] < hit["bound"]


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def cached(key: str) -> dict | None:
    """The cached result for ``key``, or None."""
    return _read(cache_dir() / CACHE_FILE).get(key)


def store(key: str, result: dict) -> None:
    """Add ``result`` to the cache under ``key``.

    The file is written to a temporary name and then renamed, so a reader
    never sees a part of it.  A cache that cannot be written is not an error:
    the next fit measures again.
    """
    path = cache_dir() / CACHE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        entries = _read(path)
        entries[key] = result
        temporary = path.with_name(f"{path.name}.{os.getpid()}.partial")
        temporary.write_text(json.dumps(entries, indent=1, sort_keys=True) + "\n")
        os.replace(temporary, path)
    except OSError:
        pass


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
    """The walker count to run, at most ``bound``, from the cache or from a
    sweep of :func:`candidates` timed by :func:`pass_rate`."""
    counts = candidates(bound)
    if len(counts) == 1:
        return counts[0]
    key = cache_key(engine, device, shape)
    hit = cached(key)
    if hit is not None and still_holds(hit, bound):
        return int(hit["walkers"])
    rates = {m: pass_rate(backend, ctx, params, m) for m in counts}
    walkers = knee(rates)
    store(key, {"walkers": walkers, "bound": int(bound),
                "fastest": max(rates, key=rates.get),
                "rates": {str(m): r for m, r in rates.items()},
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return walkers
