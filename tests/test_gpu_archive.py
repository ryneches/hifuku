"""Tests for the GPU archive placement (MAP-Elites Phase B, part 1).

The placement logic is verified against a CPU reference that mirrors the packed
winner-take-all exactly, including the incumbent comparison and candidate tie
breaks.  A heavy-collision case exercises the atomics for compute-sanitizer.
CUDA required; skipped otherwise.
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

if _CUDA:
    from hifuku.gpu_archive import (EMPTY_FITNESS, new_device_archive,
                                    occupied_slots, place_candidates,
                                    saturated)


class _CpuArchive:
    """Reference archive mirroring the packed placement semantics."""

    def __init__(self, n_niche, state_dim):
        self.fit = np.full(n_niche, EMPTY_FITNESS, dtype=np.float32)
        self.state = np.zeros((n_niche, state_dim), dtype=np.float32)
        self.keys = []

    def place(self, cn, cf, cs):
        cn = np.asarray(cn, dtype=np.int64)
        cf = np.asarray(cf, dtype=np.float32)
        cs = np.asarray(cs, dtype=np.float32)
        n_niche = len(self.fit)
        SENT = 1 << 62
        best_fit = self.fit.copy()
        best_idx = np.full(n_niche, SENT, dtype=np.int64)
        for i in range(len(cn)):
            n = int(cn[i])
            f = np.float32(cf[i])
            if f > best_fit[n] or (f == best_fit[n] and i > best_idx[n]):
                best_fit[n] = f
                best_idx[n] = i
        for n in range(n_niche):
            if best_idx[n] != SENT:
                was_empty = self.fit[n] < np.float32(-1e29)
                self.fit[n] = best_fit[n]
                self.state[n] = cs[best_idx[n]]
                if was_empty:
                    self.keys.append(n)


def _place(gpu, cn, cf, cs, sink=-1, places=None):
    """One placement, allocating the per-call slot scratch the archive needs.

    ``places`` holds the place of each candidate, a row ``(z, lambda1,
    lambda2)``.  A test that does not read the places leaves it out, and each
    candidate then carries zeros.
    """
    cand_slot = cuda.device_array(len(cn), dtype=np.int32)
    if places is None:
        places = np.zeros((len(cn), 3), dtype=np.float64)
    place_candidates(gpu, cuda.to_device(cn), cuda.to_device(cf),
                     cuda.to_device(cs),
                     cuda.to_device(np.asarray(places, dtype=np.float64)),
                     cand_slot, sink)


@cuda_required
def test_a_pool_slot_costs_no_more_than_the_memory_fit_counts():
    """Every array the pool holds per slot is inside ``archive_slot_bytes``.

    The fit sizes the walkers and the pool from that figure, so an array added
    to a slot without counting it would let a survey ask for more device memory
    than it has.
    """
    from hifuku.chain_tree import archive_slot_bytes
    from hifuku.walk_state import state_dim

    n_leaves, capacity = 40, 8
    gpu = new_device_archive(4, capacity, state_dim(2 * n_leaves - 1))
    per_slot = sum(v.nbytes for v in gpu.values()
                   if hasattr(v, "shape") and v.shape[0] == capacity) // capacity
    assert per_slot <= archive_slot_bytes(n_leaves)


@cuda_required
def test_a_winning_candidate_brings_its_place_into_the_pool():
    """The place (residual and chart coordinates) is stored with the elite it
    belongs to, and only a win moves it.

    Two candidates compete for niche 3 and one takes niche 5.  A later candidate
    that loses niche 3 must not replace the place of the elite it lost to.
    """
    gpu = new_device_archive(16, 16, 4)
    states = np.zeros((3, 4), dtype=np.float32)
    _place(gpu, np.array([3, 3, 5], dtype=np.int32),
           np.array([-10.0, -5.0, -7.0], dtype=np.float32), states,
           places=[(0.1, 0.31, 0.42), (0.2, 0.32, 0.43), (0.3, 0.5, 0.6)])
    _place(gpu, np.array([3], dtype=np.int32),
           np.array([-20.0], dtype=np.float32), states[:1], places=[(0.9, 0.9, 0.9)])

    n_occupied = occupied_slots(gpu)
    niche = gpu["niche"].copy_to_host()[:n_occupied]
    place = gpu["place"].copy_to_host()[:n_occupied]
    held = {int(n): tuple(float(v) for v in p) for n, p in zip(niche, place)}
    assert held == {3: (0.2, 0.32, 0.43), 5: (0.3, 0.5, 0.6)}


def _as_grid(gpu, n_niche, state_dim):
    """The pool read back as though it were indexed by cell.

    The archive stores an elite per occupied niche and the grid holds only a
    slot id, so this rebuilds the dense view the reference archive keeps.  It is
    what lets the reference stay as it was and go on pinning the placement
    semantics through a change to where the elites live.
    """
    n_occupied = occupied_slots(gpu)
    niche = gpu["niche"].copy_to_host()[:n_occupied]
    fit = gpu["fitness"].copy_to_host()[:n_occupied]
    state = gpu["state"].copy_to_host()[:n_occupied]
    grid_fit = np.full(n_niche, EMPTY_FITNESS, dtype=np.float32)
    grid_state = np.zeros((n_niche, state_dim), dtype=np.float32)
    for s in range(n_occupied):
        grid_fit[niche[s]] = fit[s]
        grid_state[niche[s]] = state[s]
    return grid_fit, grid_state, sorted(int(n) for n in niche)


def _apply(n_niche, state_dim, batches, capacity=None):
    """Apply the same batches to a GPU and a CPU archive; return both read-outs."""
    gpu = new_device_archive(n_niche, capacity or n_niche, state_dim)
    cpu = _CpuArchive(n_niche, state_dim)
    for cn, cf, cs in batches:
        cn = np.asarray(cn, dtype=np.int32)
        cf = np.asarray(cf, dtype=np.float32)
        cs = np.asarray(cs, dtype=np.float32).reshape(len(cn), state_dim)
        _place(gpu, cn, cf, cs)
        cpu.place(cn, cf, cs)
    g_fit, g_state, g_keys = _as_grid(gpu, n_niche, state_dim)
    return {
        "g_fit": g_fit,
        "g_state": g_state,
        "g_keys": g_keys,
    }, {
        "c_fit": cpu.fit,
        "c_state": cpu.state,
        "c_keys": sorted(cpu.keys),
    }


@cuda_required
class TestPlacement:
    def test_new_niches_fill(self):
        g, c = _apply(6, 2, [([0, 2, 5], [-100.0, -50.0, -80.0],
                              [[1, 1], [2, 2], [5, 5]])])
        assert np.allclose(g["g_fit"], c["c_fit"])
        assert g["g_keys"] == c["c_keys"] == [0, 2, 5]

    def test_candidate_beats_incumbent(self):
        # Fill niche 3 at -60, then a better candidate -40 replaces it.
        g, c = _apply(5, 2, [
            ([3], [-60.0], [[9, 9]]),
            ([3], [-40.0], [[7, 7]]),
        ])
        assert np.isclose(g["g_fit"][3], -40.0)
        assert np.allclose(g["g_state"][3], [7, 7])
        assert np.allclose(g["g_fit"], c["c_fit"])
        assert np.allclose(g["g_state"], c["c_state"])

    def test_incumbent_holds_when_worse(self):
        g, _ = _apply(5, 2, [
            ([3], [-40.0], [[7, 7]]),
            ([3], [-60.0], [[1, 1]]),   # worse: ignored
        ])
        assert np.isclose(g["g_fit"][3], -40.0)
        assert np.allclose(g["g_state"][3], [7, 7])

    def test_candidate_tie_breaks_to_larger_index(self):
        # Two candidates, same niche and exactly equal fitness: larger index wins.
        g, c = _apply(4, 2, [([1, 1], [-30.0, -30.0], [[3, 3], [8, 8]])])
        assert np.allclose(g["g_state"][1], [8, 8])
        assert np.allclose(g["g_state"], c["c_state"])

    def test_state_written_for_winner_only(self):
        g, c = _apply(4, 3, [([2, 2, 2], [-90.0, -20.0, -70.0],
                              [[1, 1, 1], [2, 2, 2], [3, 3, 3]])])
        assert np.allclose(g["g_state"][2], [2, 2, 2])   # the -20 winner
        assert np.allclose(g["g_state"], c["c_state"])

    def test_keys_match_filled_niches(self):
        g, c = _apply(10, 1, [
            ([0, 4, 9], [-10.0, -20.0, -30.0], [[1], [2], [3]]),
            ([4, 7], [-15.0, -40.0], [[5], [6]]),   # 4 improves, 7 is new
        ])
        assert g["g_keys"] == c["c_keys"] == [0, 4, 7, 9]


@cuda_required
class TestHeavyCollision:
    def test_many_candidates_few_niches_correct(self):
        # Thousands of candidates colliding on a few niches: the packed atomics
        # must still pick the true per-niche maximum.  Run under
        # compute-sanitizer racecheck to check the reduction and the writes.
        rng = np.random.default_rng(0)
        n_cand, n_niche, dim = 5000, 8, 4
        cn = rng.integers(0, n_niche, n_cand).astype(np.int32)
        cf = rng.uniform(-1000.0, -1.0, n_cand).astype(np.float32)
        cs = np.repeat(np.arange(n_cand, dtype=np.float32)[:, None], dim, axis=1)
        g, c = _apply(n_niche, dim, [(cn, cf, cs)])
        assert np.allclose(g["g_fit"], c["c_fit"])
        assert np.allclose(g["g_state"], c["c_state"])
        assert g["g_keys"] == c["c_keys"]


@cuda_required
class TestOneCellGetsOneSlot:
    """A cell reached for the first time is given exactly one slot.

    Many candidates of one pass can reach the same new cell at once.  If each of
    them drew a slot before finding out whether it was the one that created the
    cell, the pool would lose a slot per candidate rather than per cell, and a
    crowded niche would drain it on the first pass.  If two of them each got a
    slot, the archive would hold one cell twice and the elite in it would depend
    on which slot a later reader happened to see.
    """

    def test_a_crowded_new_cell_costs_one_slot(self):
        n_cand, dim = 2000, 4
        cn = np.zeros(n_cand, dtype=np.int32)          # every candidate, one cell
        cf = np.arange(n_cand, dtype=np.float32) * -1.0
        cs = np.repeat(np.arange(n_cand, dtype=np.float32)[:, None], dim, axis=1)
        gpu = new_device_archive(16, 16, dim)
        _place(gpu, cn, cf, cs)
        assert occupied_slots(gpu) == 1

    def test_every_occupied_cell_appears_once(self):
        rng = np.random.default_rng(3)
        n_cand, n_niche, dim = 4000, 32, 4
        cn = rng.integers(0, n_niche, n_cand).astype(np.int32)
        cf = rng.uniform(-1000.0, -1.0, n_cand).astype(np.float32)
        cs = np.repeat(np.arange(n_cand, dtype=np.float32)[:, None], dim, axis=1)
        gpu = new_device_archive(n_niche, n_niche, dim)
        _place(gpu, cn, cf, cs)
        n_occupied = occupied_slots(gpu)
        niche = gpu["niche"].copy_to_host()[:n_occupied]
        assert len(set(niche.tolist())) == len(niche)
        assert sorted(niche.tolist()) == sorted(set(cn.tolist()))

    def test_slots_are_reused_across_passes(self):
        """A cell claimed once is not claimed again by a later pass."""
        dim = 4
        cn = np.array([3, 3, 5], dtype=np.int32)
        cf = np.array([-10.0, -20.0, -30.0], dtype=np.float32)
        cs = np.zeros((3, dim), dtype=np.float32)
        gpu = new_device_archive(16, 16, dim)
        _place(gpu, cn, cf, cs)
        first = occupied_slots(gpu)
        _place(gpu, cn, cf - 1.0, cs)
        assert occupied_slots(gpu) == first == 2

    def test_a_gated_out_candidate_never_creates_a_niche(self):
        """A rejected candidate carries EMPTY_FITNESS and claims nothing.

        It would tie with the empty incumbent, and the incumbent's sentinel
        outranks every candidate index, so it could never win the slot it had
        created.  The cell would count as occupied with its state never written,
        and the next pass to draw it as a parent would unflatten an all-zero
        tree and walk it, which does not terminate.
        """
        dim = 4
        cn = np.array([1, 2, 3], dtype=np.int32)
        cf = np.full(3, EMPTY_FITNESS, dtype=np.float32)
        cs = np.zeros((3, dim), dtype=np.float32)
        gpu = new_device_archive(16, 16, dim)
        _place(gpu, cn, cf, cs)
        assert occupied_slots(gpu) == 0

    def test_a_real_candidate_beside_gated_ones_still_lands(self):
        dim = 4
        cn = np.array([1, 2, 3], dtype=np.int32)
        cf = np.array([EMPTY_FITNESS, -5.0, EMPTY_FITNESS], dtype=np.float32)
        cs = np.zeros((3, dim), dtype=np.float32)
        gpu = new_device_archive(16, 16, dim)
        _place(gpu, cn, cf, cs)
        assert occupied_slots(gpu) == 1
        assert gpu["niche"].copy_to_host()[0] == 2
        assert gpu["fitness"].copy_to_host()[0] == pytest.approx(-5.0)

    def test_every_occupied_slot_has_been_written(self):
        """No slot may be counted while its state is still the fill value.

        This is the invariant the walk kernel depends on: a parent it is handed
        has to be a tree somebody stored.
        """
        rng = np.random.default_rng(11)
        n_cand, n_niche, dim = 3000, 64, 4
        cn = rng.integers(0, n_niche, n_cand).astype(np.int32)
        cf = rng.uniform(-100.0, -1.0, n_cand).astype(np.float32)
        # Two thirds of the batch is gated out, as a live survey's is.
        cf[rng.random(n_cand) < 0.66] = EMPTY_FITNESS
        cs = np.repeat(np.arange(1, n_cand + 1, dtype=np.float32)[:, None],
                       dim, axis=1)
        gpu = new_device_archive(n_niche, n_niche, dim)
        _place(gpu, cn, cf, cs)
        n = occupied_slots(gpu)
        fit = gpu["fitness"].copy_to_host()[:n]
        state = gpu["state"].copy_to_host()[:n]
        assert n > 0
        assert (fit > EMPTY_FITNESS).all()
        assert (state != 0.0).all()          # every slot holds a real state

    def test_the_sink_never_takes_a_slot(self):
        """Candidates outside the allocation are dropped, not stored."""
        dim = 4
        sink = 15
        cn = np.array([sink, sink, 2], dtype=np.int32)
        cf = np.array([-1.0, -2.0, -3.0], dtype=np.float32)
        cs = np.zeros((3, dim), dtype=np.float32)
        gpu = new_device_archive(16, 16, dim)
        _place(gpu, cn, cf, cs, sink=sink)
        assert occupied_slots(gpu) == 1
        assert gpu["niche"].copy_to_host()[0] == 2


@cuda_required
class TestThePoolCanFill:
    """A full pool drops new niches and goes on improving the ones it holds.

    A survey that reaches more niches than the archive can hold has still
    surveyed the region it covered.  Losing hours of run to an exception is
    worse than finishing with the limit recorded, so the run continues.
    """

    def _fill(self, capacity, n_niche=64, dim=4):
        cn = np.arange(n_niche, dtype=np.int32)
        cf = -np.arange(1, n_niche + 1, dtype=np.float32)
        cs = np.repeat(np.arange(n_niche, dtype=np.float32)[:, None], dim, axis=1)
        gpu = new_device_archive(n_niche, capacity, dim)
        _place(gpu, cn, cf, cs)
        return gpu, cn, cf, cs

    def test_no_more_slots_than_the_capacity_are_handed_out(self):
        gpu, *_ = self._fill(capacity=10)
        assert occupied_slots(gpu) == 10

    def test_the_overflow_is_counted(self):
        gpu, *_ = self._fill(capacity=10)
        assert saturated(gpu) == 64 - 10

    def test_an_archive_with_room_reports_no_overflow(self):
        gpu, *_ = self._fill(capacity=64)
        assert saturated(gpu) == 0
        assert occupied_slots(gpu) == 64

    def test_a_full_pool_still_improves_the_niches_it_holds(self):
        gpu, cn, cf, cs = self._fill(capacity=10)
        held = gpu["niche"].copy_to_host()[:10].copy()
        _place(gpu, cn, cf + 100.0, cs)          # every candidate improves
        assert occupied_slots(gpu) == 10
        assert np.array_equal(gpu["niche"].copy_to_host()[:10], held)
        fit = gpu["fitness"].copy_to_host()[:10]
        for s in range(10):
            assert fit[s] == pytest.approx(-float(held[s]) - 1.0 + 100.0)


class TestPlacementDoesNotWarnAboutItsGridSize:
    """A placement grid follows the candidate count, which is a few blocks.

    Numba warns at any launch of fewer than 128 blocks. A pass makes a few
    hundred candidates, so placement launches two or three blocks and seeding
    launches one. Those are the right shapes for the work, and the warning would
    fire on every survey and name nothing to change.
    """

    def test_the_low_occupancy_warning_is_off(self):
        """Importing the module turns the warning off, with or without CUDA."""
        from numba import config

        import hifuku.gpu_archive  # noqa: F401

        assert not config.CUDA_LOW_OCCUPANCY_WARNINGS

    @cuda_required
    def test_placing_one_candidate_warns_nothing(self):
        """One seed tree is one block, which is what seeding launches."""
        import warnings

        from numba.core.errors import NumbaPerformanceWarning

        gpu = new_device_archive(64, 8, 4)
        cn = np.array([3], dtype=np.int32)
        cf = np.array([-1.0], dtype=np.float32)
        cs = np.zeros((1, 4), dtype=np.float32)
        _place(gpu, cn, cf, cs)                  # compile before the filter
        with warnings.catch_warnings():
            warnings.simplefilter("error", NumbaPerformanceWarning)
            _place(gpu, cn, cf, cs)
        assert occupied_slots(gpu) == 1
