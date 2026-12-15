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

import math

import numpy as np
import numba.cuda.libdevice as _ld
from numba import config, cuda, float32, float64, int32, int64, uint32, uint64

from hifuku.constants import _N_THREADS, GAIN_FIXED_BITS, MOVE_COUNTERS
from hifuku.walk_state import EMPTY_FITNESS

# Numba warns at every launch of fewer than 128 blocks, on the reasoning that a
# small grid is usually a beginner's mistake.  Here it is not.  The launches in
# this module are sized by the candidates one pass makes, a few hundred at the
# most, so a few blocks is the right shape and not a symptom.  Seeding places one
# tree and correctly uses one block.  Numba's own threshold is a stand-in for
# twice the multiprocessor count, which it does not read; the survey does read
# it, and the walk kernel, whose grid is the one that decides throughput, is
# sized to whole waves of it.  See chain_tree.walker_wave.  Left on, the warning
# puts several screens of text through every survey log and reports nothing a
# reader can act on.
config.CUDA_LOW_OCCUPANCY_WARNINGS = False

# The incumbent's slot in the packed reduction, larger than any candidate index.
_SENTINEL_SLOT = uint32(0xFFFFFFFF)
_THREADS = _N_THREADS
# One log-likelihood unit in the fixed-point gain of the move tally.
_GAIN_SCALE = float(2.0 ** GAIN_FIXED_BITS)
# The move types the walk kernel draws: prune-regraft, interchange, branch
# slide and branch scale, in that order.
N_MOVE_TYPES = 4


def _grid(n: int) -> int:
    return (int(n) + _THREADS - 1) // _THREADS


@cuda.jit
def _fill(out, value):
    """Set every element of a device array, without a host array to copy from.

    Numba compiles one version for each element type of ``out`` and type of
    ``value``.  The callers pass a value of the array's own type.
    """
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


#: A grid cell nothing has landed in yet.
_EMPTY_CELL = -1
#: A grid cell that wanted a slot when the pool was already full.  It is left
#: this way rather than released, so later passes do not keep retrying a cell
#: the archive has no room for.
_NO_ROOM = -2


@cuda.jit
def _claim_slots(cand_niche, cand_fit, slot_map, niche_of_slot, n_slots,
                 capacity, sink, dropped):
    """Give each newly reached cell one slot of the elite pool.

    The grid holds a slot id per cell, so a cell reached for the first time has
    to be given one.  A cell is claimed with a compare-and-swap from empty to
    ``_NO_ROOM``, and only the thread that wins the swap draws a slot from the
    counter.  Drawing before the swap instead would burn one slot per candidate
    that wanted the cell rather than one per cell, which at a few hundred
    candidates a pass would exhaust the pool on the first crowded niche.

    The thread that wins publishes the slot with a plain store.  The kernel that
    reads it back is a separate launch, which is the barrier that makes the
    store visible; no thread here reads another's claim.

    A candidate the log-likelihood gate rejected carries ``EMPTY_FITNESS`` and
    claims nothing.  Such a candidate ties with the empty incumbent, and the
    incumbent's sentinel outranks every candidate index, so it can never win the
    slot it would have created.  The cell would then be counted as occupied
    while its state was never written, and the next pass that drew it as a
    parent would unflatten an all-zero tree and walk it.
    """
    i = cuda.grid(1)
    if i >= cand_niche.size:
        return
    if cand_fit[i] <= float32(-1.0e29):
        return                       # gated out; cannot win a niche
    n = cand_niche[i]
    if n == sink:
        return                       # outside the allocation; never stored
    if slot_map[n] != int32(_EMPTY_CELL):
        return                       # already has a slot, or has been refused
    old = cuda.atomic.cas(slot_map, n, int32(_EMPTY_CELL), int32(_NO_ROOM))
    if old != int32(_EMPTY_CELL):
        return                       # another candidate is creating this cell
    r = cuda.atomic.add(n_slots, 0, int32(1))
    if r < capacity:
        niche_of_slot[r] = n
        slot_map[n] = int32(r)
    else:
        cuda.atomic.add(dropped, 0, int32(1))


@cuda.jit
def _resolve_slots(cand_niche, slot_map, cand_slot, sink):
    """Read each candidate's slot back, after every claim has been published."""
    i = cuda.grid(1)
    if i < cand_niche.size:
        n = cand_niche[i]
        cand_slot[i] = int32(-1) if n == sink else slot_map[n]


@cuda.jit
def _init_slot_best(cand_slot, fitness, slot_best):
    """Seed the packed best of every slot this batch touches.

    Only the touched slots, rather than a sweep of the whole pool: a pass writes
    a few hundred candidates into an archive that may hold a hundred thousand
    elites, and the sweep was the larger of the two by far.

    Several candidates for one slot write here, and they all write the same
    value, because the incumbent fitness cannot change until ``_write_winners``.
    """
    i = cuda.grid(1)
    if i < cand_slot.size:
        s = cand_slot[i]
        if s >= 0:
            slot_best[s] = _pack(fitness[s], _SENTINEL_SLOT)


@cuda.jit
def _reduce_winners(cand_slot, cand_fit, slot_best):
    """Packed atomicMax: the surviving low 32 bits name the winning candidate."""
    i = cuda.grid(1)
    if i < cand_slot.size:
        s = cand_slot[i]
        if s >= 0:
            cuda.atomic.max(slot_best, s, _pack(cand_fit[i], uint32(i)))


@cuda.jit
def _write_winners(
    cand_slot, cand_fit, cand_state, cand_place, slot_best,
    fitness, pool_state, pool_place, stat_gain, stat_best,
    cand_outcome, cand_gain,
):
    """The winning candidate for each slot writes its fitness, state and place
    (its residual and its chart coordinates).

    Exactly one candidate per slot passes the winner test, so the fitness and
    state writes do not race.  A win to an occupied slot accumulates its gain
    over the incumbent into ``stat_gain``, and every win updates the running
    maximum fitness in ``stat_best``, so the host reads survey statistics as
    scalars without copying the fitness array.

    Every candidate also writes its outcome for the move tally.
    ``cand_outcome`` is 0 when the candidate placed nothing, 1 when it filled
    an empty slot and 2 when it improved an elite.  ``cand_gain`` holds the
    improvement in units of ``2**-GAIN_FIXED_BITS`` log-likelihood, rounded
    half up, and 0 for every other outcome.

    The occupied niches are not appended here.  A slot carries the cell it was
    claimed for, so the list of them is ``niche_of_slot`` up to the slot count.
    """
    i = cuda.grid(1)
    if i < cand_slot.size:
        cand_outcome[i] = int32(0)
        cand_gain[i] = int64(0)
        s = cand_slot[i]
        if s >= 0 and uint32(slot_best[s] & uint64(0xFFFFFFFF)) == uint32(i):
            was_empty = fitness[s] < float32(-1.0e29)
            old = fitness[s]
            cf = cand_fit[i]
            fitness[s] = cf
            for c in range(3):
                pool_place[s, c] = cand_place[i, c]
            for c in range(pool_state.shape[1]):
                pool_state[s, c] = cand_state[i, c]
            if not was_empty:
                cuda.atomic.add(stat_gain, 0, float64(cf) - float64(old))
                cand_outcome[i] = int32(2)
                x = (float64(cf) - float64(old)) * _GAIN_SCALE
                cand_gain[i] = int64(math.floor(x + 0.5))
            else:
                cand_outcome[i] = int32(1)
            cuda.atomic.max(stat_best, 0, float64(cf))


@cuda.jit
def tally_moves(cand_move, cand_flag, cand_outcome, cand_gain,
                cand_parent_fit, cand_niche, parent_niche, walk_steps,
                n_side, best, top_band, stat_moves):
    """Add each candidate's outcome to the counters of its move type.

    ``parent_niche[m]`` is the niche of walker ``m``'s parent; candidate ``i``
    belongs to walker ``i // walk_steps``.  Every counter is an int64 atomic
    add, so the sums repeat exactly in any thread order.  The columns follow
    ``constants.MOVE_COUNTERS``.
    """
    i = cuda.grid(1)
    if i >= cand_move.size:
        return
    k = cand_move[i]
    flag = cand_flag[i]
    cuda.atomic.add(stat_moves, (k, 0), int64(1))
    if flag == 1:
        cuda.atomic.add(stat_moves, (k, 1), int64(1))
    elif flag == 2:
        cuda.atomic.add(stat_moves, (k, 2), int64(1))
    elif flag == 3:
        cuda.atomic.add(stat_moves, (k, 3), int64(1))
    else:
        out = cand_outcome[i]
        if out == 1:
            cuda.atomic.add(stat_moves, (k, 4), int64(1))
        elif out == 2:
            cuda.atomic.add(stat_moves, (k, 5), int64(1))
            cuda.atomic.add(stat_moves, (k, 7), cand_gain[i])
        else:
            cuda.atomic.add(stat_moves, (k, 6), int64(1))
        p = parent_niche[i // walk_steps]
        di = int64(cand_niche[i] // n_side) - int64(p // n_side)
        dj = int64(cand_niche[i] % n_side) - int64(p % n_side)
        cuda.atomic.add(stat_moves, (k, 9), di)
        cuda.atomic.add(stat_moves, (k, 10), dj)
        cuda.atomic.add(stat_moves, (k, 11), di * di)
        cuda.atomic.add(stat_moves, (k, 12), dj * dj)
        cuda.atomic.add(stat_moves, (k, 13), di * dj)
    if cand_parent_fit[i] >= best - top_band:
        cuda.atomic.add(stat_moves, (k, 8), int64(1))


def new_device_archive(n_niche: int, capacity: int, state_dim: int):
    """Allocate an empty device archive.

    The grid is an index and the pool is the store.  ``slot`` holds one int32 a
    cell, the slot its elite lives in or ``-1`` for a cell nothing has reached,
    so a cell costs four bytes whatever the taxon count.  The pool holds
    ``capacity`` elites: ``fitness``, ``state``, the ``niche`` each slot was
    claimed for, and ``slot_best``, the scratch the packed reduction reuses.

    Storing a tree per cell instead would cost 64.9 KB a cell over a few
    thousand taxa, and that cost is what used to fix how fine the grid could be.
    The trees now cost occupancy rather than grid, and refining the grid costs
    the index alone.

    Every array is filled on the device rather than built on the host and
    copied, because the copy would hold it twice, and on a device that shares
    the host's memory both halves come from one pool.
    """
    slot = cuda.device_array(n_niche, dtype=np.int32)
    _fill[_grid(n_niche), _THREADS](slot, int32(_EMPTY_CELL))
    fitness = cuda.device_array(capacity, dtype=np.float32)
    _fill[_grid(capacity), _THREADS](fitness, float32(EMPTY_FITNESS))
    state = cuda.device_array((capacity, state_dim), dtype=np.float32)
    _fill[_grid(state.size), _THREADS](state.reshape(state.size), float32(0.0))
    niche = cuda.device_array(capacity, dtype=np.int32)
    _fill[_grid(capacity), _THREADS](niche, int32(-1))
    # The place of each elite: its out-of-plane residual and its chart
    # coordinates, (z, lambda1, lambda2).  A slot's place is written when a
    # candidate first wins the slot, and a slot is read only once it is
    # occupied, so the array is not filled.
    place = cuda.device_array((capacity, 3), dtype=np.float64)
    slot_best = cuda.device_array(capacity, dtype=np.uint64)
    n_slots = cuda.to_device(np.zeros(1, dtype=np.int32))
    dropped = cuda.to_device(np.zeros(1, dtype=np.int32))
    stat_gain = cuda.to_device(np.zeros(1, dtype=np.float64))
    stat_best = cuda.to_device(np.full(1, -1.0e30, dtype=np.float64))
    # The move tally: one row per move type, one column per counter.
    stat_moves = cuda.to_device(
        np.zeros((N_MOVE_TYPES, len(MOVE_COUNTERS)), dtype=np.int64))
    return {"slot": slot, "fitness": fitness, "state": state, "niche": niche,
            "place": place,
            "slot_best": slot_best, "n_slots": n_slots, "dropped": dropped,
            "capacity": int(capacity),
            "stat_gain": stat_gain, "stat_best": stat_best,
            "stat_moves": stat_moves}


def occupied_slots(archive: dict) -> int:
    """How many slots of the pool hold an elite.

    The counter runs past the capacity when the pool fills, because a thread
    draws its slot before it learns there is no room, so the count is clamped
    here rather than at every reader.
    """
    n = int(archive["n_slots"].copy_to_host()[0])
    return min(n, archive["capacity"])


def saturated(archive: dict) -> int:
    """Niches the archive had no room for.

    Above zero, the survey reached more niches than the pool holds and the ones
    past that point were dropped.  What it found is still a survey of the region
    it covered, so a run reports this rather than failing on it.
    """
    return int(archive["dropped"].copy_to_host()[0])


def place_candidates(archive: dict, cand_niche, cand_fit, cand_state, cand_place,
                     cand_slot, sink: int = -1, cand_outcome=None,
                     cand_gain=None) -> None:
    """Merge a batch of candidates into the device archive in place.

    Four launches.  The first gives a slot to each cell the batch reaches for
    the first time; the second reads every candidate's slot back, and being a
    separate launch it is the barrier that makes the first one's stores visible.
    The last two are the packed winner-take-all, unchanged except that they are
    indexed by slot rather than by cell.

    Parameters
    ----------
    archive : dict
        Device arrays from ``new_device_archive``.
    cand_niche : device int32 (n_cand,)
        The grid cell of each candidate.
    cand_fit : device float32 (n_cand,)
        The candidate fitnesses.
    cand_state : device float32 (n_cand, state_dim)
        The candidate states, written into the pool slot on a win.
    cand_place : device float64 (n_cand, 3)
        The place of each candidate, ``(z, lambda1, lambda2)``: its
        out-of-plane residual and its chart coordinates, written into the pool
        slot on a win.
    cand_slot : device int32 (n_cand,)
        Scratch for the resolved slot of each candidate, reused each call.
    sink : int
        The cell that collects candidates outside the allocation.  These are
        never stored and never claim a slot.
    cand_outcome : device int32 (n_cand,), optional
        Receives the placement outcome of each candidate for the move tally;
        see ``_write_winners``.  When omitted, a scratch array takes it.
    cand_gain : device int64 (n_cand,), optional
        Receives the fixed-point gain of each candidate for the move tally.
        When omitted, a scratch array takes it.
    """
    n_cand = cand_niche.size
    blocks = _grid(n_cand)
    if cand_outcome is None:
        cand_outcome = cuda.device_array(n_cand, dtype=np.int32)
    if cand_gain is None:
        cand_gain = cuda.device_array(n_cand, dtype=np.int64)

    _claim_slots[blocks, _THREADS](
        cand_niche, cand_fit, archive["slot"], archive["niche"],
        archive["n_slots"], int32(archive["capacity"]), int32(sink),
        archive["dropped"])
    _resolve_slots[blocks, _THREADS](
        cand_niche, archive["slot"], cand_slot, int32(sink))
    _init_slot_best[blocks, _THREADS](
        cand_slot, archive["fitness"], archive["slot_best"])
    _reduce_winners[blocks, _THREADS](
        cand_slot, cand_fit, archive["slot_best"])
    _write_winners[blocks, _THREADS](
        cand_slot, cand_fit, cand_state, cand_place, archive["slot_best"],
        archive["fitness"], archive["state"], archive["place"],
        archive["stat_gain"], archive["stat_best"],
        cand_outcome, cand_gain,
    )


@cuda.jit
def _reduce_min_occupied(fitness, n_occupied, out_min):
    """Smallest fitness over the occupied slots, accumulated into ``out_min[0]``.

    A slot past the occupied count has never been claimed, and one inside it
    still reads ``EMPTY_FITNESS`` between its claim and its first write, so the
    fitness is tested as well as the bound.  The running best is tracked on each
    placement, but the smallest live elite can rise as low niches improve, so
    the driver reduces the array for it rather than tracking it on placement.
    """
    i = cuda.grid(1)
    if i < n_occupied:
        f = fitness[i]
        if f > float32(-1.0e29):
            cuda.atomic.min(out_min, 0, float64(f))


def min_occupied_fitness(archive: dict) -> float:
    """Return the smallest elite fitness over the occupied niches as a host float.

    The driver pairs this with the running best to size the elite range for the
    halt.  The reduction runs over the occupied slots rather than the grid, so
    it costs the survey's own size and not the resolution it was run at.
    """
    n_occupied = occupied_slots(archive)
    out = cuda.to_device(np.full(1, 1.0e30, dtype=np.float64))
    if n_occupied:
        _reduce_min_occupied[_grid(n_occupied), _THREADS](
            archive["fitness"], int32(n_occupied), out)
    return float(out.copy_to_host()[0])
