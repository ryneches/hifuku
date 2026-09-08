"""GPU elite archive: device-resident placement (MAP-Elites Phase B, part 1).

A batch produces candidate trees, each with a niche, a fitness (log-likelihood),
and a state.  Placement merges the batch into the device archive: for each niche
the winner is the candidate whose fitness beats every other candidate and the
incumbent elite.  The winner is found with a single packed ``atomicMax`` over
``(ordered_fitness << 32) | slot``, where ``slot`` is the candidate index and a
sentinel slot stands for the incumbent, so a candidate must strictly beat the
incumbent to win and candidate ties break to the larger index.  The winner then
writes its state into the niche slot; a niche that was empty is appended to the
occupied-key list with an atomic counter.

This module carries the placement logic on a generic float state buffer so it can
be verified in isolation.  Part 2 wires the real tree state and the walk kernel.

Ref: mouret2015mapelites (the archive and the empty-or-better placement).  The
packed winner-take-all reduction is exercised in tests/test_gpu_archive.py.
"""
from __future__ import annotations

import numpy as np
import numba.cuda.libdevice as _ld
from numba import cuda, float32, float64, int32, uint32, uint64

from hifuku.constants import _N_THREADS

# Empty niches hold this fitness; it is below any real log-likelihood.
EMPTY_FITNESS = np.float32(-1.0e30)
# The incumbent's slot in the packed reduction, larger than any candidate index.
_SENTINEL_SLOT = uint32(0xFFFFFFFF)
_THREADS = _N_THREADS


def _grid(n: int) -> int:
    return (int(n) + _THREADS - 1) // _THREADS


@cuda.jit
def _fill_float32(out, value):
    """Set every element of a device array, without a host array to copy from."""
    i = cuda.grid(1)
    if i < out.size:
        out[i] = value


@cuda.jit
def _fill_int32(out, value):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = value


@cuda.jit(device=True, inline=True)
def _ordered_u32(f):
    """Monotone float32 to uint32: order-preserving over all floats.

    A NaN maps to zero, below every real value including -inf.  The bit pattern
    of a positive NaN sits above +inf, so the order-preserving map alone would
    rank it top and an atomic maximum would select it as a niche winner.  The
    host drops a NaN instead, because it loses every comparison, and the two
    engines have to agree.  ``f != f`` is true only for a NaN.
    """
    if f != f:
        return uint32(0)
    b = uint32(_ld.float_as_int(f))
    mask = uint32(0xFFFFFFFF) if (b >> uint32(31)) else uint32(0x80000000)
    return b ^ mask


@cuda.jit(device=True, inline=True)
def _pack(f, slot):
    """Pack an ordered fitness in the high 32 bits and a slot in the low 32."""
    return (uint64(_ordered_u32(f)) << uint64(32)) | uint64(slot)


@cuda.jit
def _init_niche_best(fitness, niche_best):
    """Seed each niche's packed best with the incumbent fitness at the sentinel."""
    n = cuda.grid(1)
    if n < fitness.size:
        niche_best[n] = _pack(fitness[n], _SENTINEL_SLOT)


@cuda.jit
def _reduce_winners(cand_niche, cand_fit, niche_best):
    """Packed atomicMax: the surviving low 32 bits name the winning candidate."""
    i = cuda.grid(1)
    if i < cand_niche.size:
        n = cand_niche[i]
        cuda.atomic.max(niche_best, n, _pack(cand_fit[i], uint32(i)))


@cuda.jit
def _write_winners(
    cand_niche, cand_fit, cand_state, niche_best,
    fitness, niche_state, keys, n_keys, stat_gain, stat_best,
):
    """The winning candidate for each niche writes its fitness and state.

    Exactly one candidate per niche passes the winner test, so the fitness and
    state writes do not race.  A niche that was empty is appended to the key list
    with an atomic counter.  A win to an occupied niche accumulates its gain over
    the incumbent into ``stat_gain``, and every win updates the running maximum
    fitness in ``stat_best``, so the host reads survey statistics as scalars
    without copying the fitness array.
    """
    i = cuda.grid(1)
    if i < cand_niche.size:
        n = cand_niche[i]
        if uint32(niche_best[n] & uint64(0xFFFFFFFF)) == uint32(i):
            was_empty = fitness[n] < float32(-1.0e29)
            old = fitness[n]
            cf = cand_fit[i]
            fitness[n] = cf
            for c in range(niche_state.shape[1]):
                niche_state[n, c] = cand_state[i, c]
            if was_empty:
                idx = cuda.atomic.add(n_keys, 0, int32(1))
                keys[idx] = n
            else:
                cuda.atomic.add(stat_gain, 0, float64(cf) - float64(old))
            cuda.atomic.max(stat_best, 0, float64(cf))


def new_device_archive(n_niche: int, state_dim: int):
    """Allocate an empty device archive.

    Returns a dict of device arrays: ``fitness`` (float32, EMPTY_FITNESS),
    ``state`` (float32, zeros), ``keys`` (int32), ``n_keys`` (int32 scalar), and
    ``niche_best`` (uint64 scratch for the packed reduction, reused each place).

    The state array is one flat tree per niche and is the second largest thing a
    survey allocates: at the default cell and extent over a few thousand taxa it
    reaches several gibibytes.  It is filled on the device rather than built on
    the host and copied, because the copy would hold it twice, and on a device
    that shares the host's memory both halves come from one pool.
    """
    fitness = cuda.device_array(n_niche, dtype=np.float32)
    _fill_float32[_grid(n_niche), _THREADS](fitness, float32(EMPTY_FITNESS))
    state = cuda.device_array((n_niche, state_dim), dtype=np.float32)
    _fill_float32[_grid(state.size), _THREADS](
        state.reshape(state.size), float32(0.0))
    keys = cuda.device_array(n_niche, dtype=np.int32)
    _fill_int32[_grid(n_niche), _THREADS](keys, int32(-1))
    n_keys = cuda.to_device(np.zeros(1, dtype=np.int32))
    niche_best = cuda.device_array(n_niche, dtype=np.uint64)
    stat_gain = cuda.to_device(np.zeros(1, dtype=np.float64))
    stat_best = cuda.to_device(np.full(1, -1.0e30, dtype=np.float64))
    return {"fitness": fitness, "state": state, "keys": keys, "n_keys": n_keys,
            "niche_best": niche_best, "stat_gain": stat_gain, "stat_best": stat_best}


def place_candidates(archive: dict, cand_niche, cand_fit, cand_state) -> None:
    """Merge a batch of candidates into the device archive in place.

    Parameters
    ----------
    archive : dict
        Device arrays from ``new_device_archive``.
    cand_niche : device int32 (n_cand,)
        The niche index of each candidate.
    cand_fit : device float32 (n_cand,)
        The candidate fitnesses.
    cand_state : device float32 (n_cand, state_dim)
        The candidate states, written into the niche slot on a win.
    """
    fitness = archive["fitness"]
    n_niche = fitness.size
    n_cand = cand_niche.size
    niche_best = archive["niche_best"]   # reused scratch; no per-call allocation

    _init_niche_best[_grid(n_niche), _THREADS](fitness, niche_best)
    _reduce_winners[_grid(n_cand), _THREADS](cand_niche, cand_fit, niche_best)
    _write_winners[_grid(n_cand), _THREADS](
        cand_niche, cand_fit, cand_state, niche_best,
        fitness, archive["state"], archive["keys"], archive["n_keys"],
        archive["stat_gain"], archive["stat_best"],
    )


@cuda.jit
def _reduce_min_occupied(fitness, out_min):
    """Smallest fitness over the occupied niches, accumulated into ``out_min[0]``.

    Empty niches hold ``EMPTY_FITNESS``, so a niche counts as occupied when its
    fitness is above ``-1e29``.  The running best is tracked on each placement,
    but the smallest live elite can rise as low niches improve, so the driver
    reduces the array for it rather than tracking it on placement.
    """
    i = cuda.grid(1)
    if i < fitness.size:
        f = fitness[i]
        if f > float32(-1.0e29):
            cuda.atomic.min(out_min, 0, float64(f))


def min_occupied_fitness(archive: dict) -> float:
    """Return the smallest elite fitness over the occupied niches as a host float.

    The driver pairs this with the running best to size the elite range for the
    halt.  The reduction keeps the read to one scalar instead of copying the
    whole fitness array.
    """
    fitness = archive["fitness"]
    out = cuda.to_device(np.full(1, 1.0e30, dtype=np.float64))
    _reduce_min_occupied[_grid(fitness.size), _THREADS](fitness, out)
    return float(out.copy_to_host()[0])
