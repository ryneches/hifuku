"""The engine-independent host logic of a device survey.

``DeviceBackend`` runs the survey bookkeeping that every device engine shares,
and calls a small set of engine methods for what the device holds.  These tests
drive it through an engine whose pool is a set of NumPy arrays, so that the
shared logic is tested on any machine.
"""
import math
import subprocess
import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from hifuku.constants import PARENT_TIER_TOP
from hifuku.device_backend import DeviceBackend, DeviceHandle
from hifuku.params import ArchiveParams
from hifuku.walk_state import EMPTY_FITNESS, tree_from_state


@dataclass(kw_only=True)
class PoolHandle(DeviceHandle):
    """A handle whose pool and counters are host arrays."""

    niche: np.ndarray
    fitness: np.ndarray
    place: np.ndarray
    state: np.ndarray
    walkers: np.ndarray
    n_slots: int = 0
    gain: float = 0.0
    best: float = float("-inf")
    moves: np.ndarray = None
    dropped: int = 0
    launches: list = None


class PoolBackend(DeviceBackend):
    """A device engine whose pool is a set of host arrays.

    ``capacity`` bounds the pool, so a test can fill it.  ``_launch`` records
    what it was given and runs no walk.
    """

    def __init__(self, capacity=64):
        from hifuku.backend import Capabilities
        super().__init__()
        self.caps = Capabilities(name="host-pool", unified_memory=True,
                                 defaults={}, can_read_trees=True)
        self.capacity = capacity

    def _allocate(self, ctx, params, common, n_restored):
        n_nodes = common["n_nodes"]
        cap = self.capacity
        return PoolHandle(
            **common,
            niche=np.full(cap, -1, dtype=np.int32),
            fitness=np.full(cap, EMPTY_FITNESS, dtype=np.float32),
            place=np.zeros((cap, 3), dtype=np.float64),
            state=np.zeros((cap, 4 * n_nodes), dtype=np.float32),
            walkers=np.arange(2 * params.n_walkers,
                              dtype=np.uint64).reshape(-1, 2),
            moves=np.zeros((4, 3), dtype=np.int64),
            launches=[])

    def _place(self, handle, niches, fits, states, places):
        sink = handle.grid[3]
        for niche, fit, state, place in zip(niches, fits, states, places):
            if niche == sink:
                continue
            held = np.flatnonzero(handle.niche[:handle.n_slots] == niche)
            if held.size:
                slot = int(held[0])
                if fit <= handle.fitness[slot]:
                    continue
                handle.gain += float(fit - handle.fitness[slot])
            elif handle.n_slots == self.capacity:
                handle.dropped += 1
                continue
            else:
                slot = handle.n_slots
                handle.n_slots += 1
                handle.niche[slot] = niche
            handle.fitness[slot] = fit
            handle.state[slot] = state
            handle.place[slot] = place
            handle.best = max(handle.best, float(fit))

    def _launch(self, handle, slots, parent_niches, logl_floor, top_band):
        handle.launches.append((slots.copy(), parent_niches.copy(),
                                logl_floor, top_band))

    def sync(self):
        pass

    def _n_slots(self, handle):
        return handle.n_slots

    def _read_pool(self, handle, name, lo, hi):
        return getattr(handle, name)[lo:hi].copy()

    def _each_state(self, handle, slots):
        for slot in slots:
            yield int(slot), handle.state[int(slot)].copy()

    def _counters(self, handle):
        return handle.gain, handle.best, handle.moves.copy()

    def _set_counters(self, handle, gain, moves):
        handle.gain = float(gain)
        if moves is not None:
            handle.moves = np.array(moves, dtype=np.int64).reshape(
                handle.moves.shape)

    def _min_occupied(self, handle):
        return float(handle.fitness[:handle.n_slots].min())

    def _dropped(self, handle):
        return handle.dropped

    def _capacity(self, handle):
        return self.capacity

    def _walker_rng(self, handle):
        return handle.walkers.copy()

    def _set_walker_rng(self, handle, words):
        handle.walkers[...] = words


def _params(**kw):
    base = dict(cell=0.05, n_iters=64, seed=7, n_walkers=4, walk_steps=2,
                checkpoint_every=8, logl_margin=30.0)
    base.update(kw)
    return ArchiveParams(**base)


@pytest.fixture
def seeded(ctx):
    backend = PoolBackend()
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    return backend, handle


def _flat(handle, i, j):
    n_off, n_side = handle.grid[0], handle.grid[1]
    return (i + n_off) * n_side + (j + n_off)


def test_the_module_loads_none_of_the_cuda_engine():
    """``hifuku.device_backend`` loads with CUDA disabled, and without the
    CUDA engine's modules.

    The archive module loads ``numba.cuda`` through the tree metric's device
    functions, which load without a device, so the check is on the engine's
    own modules.
    """
    probe = ("import sys, hifuku.device_backend; "
             "print(sorted(m for m in sys.modules if m in "
             "('hifuku.gpu_backend', 'hifuku.gpu_walk', 'hifuku.gpu_archive')))")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                         text=True, check=True, env={"NUMBA_DISABLE_CUDA": "1",
                                                     "PATH": ""})
    assert out.stdout.strip() == "[]"


def test_a_seed_lands_where_the_host_archive_puts_it(ctx, seeded):
    """The seed's niche and log-likelihood are the host's, and its tree survives."""
    from hifuku.archive import EliteArchive, locate_tree
    from hifuku.pruning import log_likelihood

    backend, handle = seeded
    seed = ctx.start_trees[0]
    lam1, lam2, _z = locate_tree(seed, ctx.taxon_table, ctx.triangle)
    key = EliteArchive(cell=0.05, origin=0.0).niche_of(lam1, lam2)
    ij, fits = backend.read_elites(handle)
    assert [tuple(r) for r in ij] == [key]
    assert fits[0] == pytest.approx(log_likelihood(seed, ctx.alignment, ctx.model),
                                    rel=1e-6)
    tree = backend.read_trees(handle)[key]
    assert log_likelihood(tree, ctx.alignment, ctx.model) == pytest.approx(
        fits[0], abs=1e-2)


def test_read_keys_returns_each_slice_sorted_and_remembers_the_slots(seeded):
    """A slice comes back in niche order, and each niche maps to its own slot."""
    backend, handle = seeded
    backend.read_keys(handle, 0)
    base = handle.n_slots
    fresh = [_flat(handle, 3, 1), _flat(handle, -2, 0), _flat(handle, 1, 1)]
    backend._place(handle, fresh, [-5.0e3] * 3,
                   [handle.state[0]] * 3, [(0.0, 0.0, 0.0)] * 3)
    seed_niche = int(handle.niche[0])
    got = backend.read_keys(handle, base)
    assert list(got) == sorted(fresh)
    # The table merges the new slice into what it held.
    assert list(handle.known_niche) == sorted(fresh + [seed_niche])
    for niche, slot in zip(handle.known_niche, handle.known_slot):
        assert handle.niche[slot] == niche


def test_a_drawn_parent_niche_reaches_the_engine_as_its_own_slot(seeded):
    """``submit_batch`` draws niches with the host generator and passes slots."""
    backend, handle = seeded
    backend._place(handle, [_flat(handle, 2, 2), _flat(handle, -1, 3)],
                   [-5.0e3] * 2, [handle.state[0]] * 2, [(0.0, 0.0, 0.0)] * 2)
    keys = backend.read_keys(handle, 0)
    expected = keys[np.random.default_rng(7).integers(0, keys.size,
                                                      size=(2, 4))]
    backend.submit_batch(handle, keys, 16, float("-inf"))
    slots, parents, _floor, _band = handle.launches[0]
    np.testing.assert_array_equal(parents, expected)
    np.testing.assert_array_equal(handle.niche[slots], parents)


def test_the_summit_band_follows_the_floor(seeded):
    """The band is a fraction of best less floor, and infinite with no gate."""
    backend, handle = seeded
    keys = backend.read_keys(handle, 0)
    backend.read_stats(handle)
    backend.submit_batch(handle, keys, 8, float("-inf"))
    backend.submit_batch(handle, keys, 8, handle.best - 10.0)
    assert handle.launches[0][3] == np.inf
    assert handle.launches[1][3] == pytest.approx(PARENT_TIER_TOP * 10.0)


def test_an_empty_key_list_launches_nothing(seeded):
    backend, handle = seeded
    backend.submit_batch(handle, np.empty(0, dtype=np.int32), 8, float("-inf"))
    assert handle.launches == []


def test_the_statistics_read_the_pool(seeded):
    """The elite range is the best less the smallest occupied fitness."""
    backend, handle = seeded
    best = handle.best
    backend._place(handle, [_flat(handle, 4, 4)], [best - 12.5],
                   [handle.state[0]], [(0.0, 0.0, 0.0)])
    stats = backend.read_stats(handle)
    assert stats.n_keys == 2
    assert stats.best == best
    assert stats.elite_range == pytest.approx(12.5)
    assert handle.last_best == best


def test_an_empty_pool_reads_minus_infinity(ctx):
    backend = PoolBackend()
    handle = backend.prepare(ctx, _params())
    stats = backend.read_stats(handle)
    assert (stats.n_keys, stats.best, stats.elite_range) == (0, float("-inf"), 0.0)


def test_finalize_warns_when_the_pool_filled(ctx):
    """A survey that reached more niches than the pool holds says so."""
    backend = PoolBackend(capacity=1)
    handle = backend.prepare(ctx, _params())
    backend.seed(handle)
    backend._place(handle, [_flat(handle, 5, 5)], [-1.0], [handle.state[0]],
                   [(0.0, 0.0, 0.0)])
    with pytest.warns(RuntimeWarning, match="elite archive filled"):
        archive = backend.finalize(handle)
    assert archive.n_dropped == 1
    assert archive.n_filled == 1


def test_finalize_warns_at_the_allocation_edge(seeded):
    backend, handle = seeded
    n_side = handle.grid[1]
    backend._place(handle, [n_side - 1], [-1.0e4], [handle.state[0]], [(0.0, 0.0, 0.0)])
    with pytest.warns(RuntimeWarning, match="allocation edge"):
        backend.finalize(handle)


def _scaled(handle, factor):
    """The seed's state with every branch length scaled, so it is distinct."""
    row = handle.state[0].copy()
    row[3 * handle.n_nodes:] *= np.float32(factor)
    return row


def test_finalize_pairs_each_elite_with_its_own_state_fitness_and_place(seeded):
    """Each elite keeps the fitness, place (residual and chart coordinates)
    and tree of its own slot; a place not known (NaN) reads back as None."""
    backend, handle = seeded
    placed = {(2, -3): (-4.0e3, (0.25, 0.41, 0.37), 2.0),
              (-1, 4): (-4.5e3, (0.75, math.nan, math.nan), 3.0)}
    for (i, j), (fit, place, factor) in placed.items():
        backend._place(handle, [_flat(handle, i, j)], [fit],
                       [_scaled(handle, factor)], [place])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        archive = backend.finalize(handle)
    assert len(archive.keys) == 3
    seed_edges = handle.state[0][3 * handle.n_nodes:]
    assert archive.elites[(2, -3)].lam == (0.41, 0.37)
    assert archive.elites[(-1, 4)].lam is None
    for key, (fit, place, factor) in placed.items():
        elite = archive.elites[key]
        assert elite.logL == pytest.approx(fit)
        assert elite.z == place[0]
        # The archive renumbers a tree, so compare the sorted lengths.
        got = np.sort(archive.tree_at(key).edge_len[np.isfinite(
            archive.tree_at(key).edge_len)])
        want = np.sort((seed_edges * np.float32(factor))[:-1])
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_finalize_counts_the_claimed_slots_once(seeded, monkeypatch):
    """Each read of the pool is a device round trip, so none is repeated."""
    backend, handle = seeded
    calls = []
    real = PoolBackend._n_slots
    monkeypatch.setattr(PoolBackend, "_n_slots",
                        lambda self, h: calls.append(1) or real(self, h))
    backend.finalize(handle)
    assert len(calls) == 1


def test_the_map_spans_the_filled_niches(seeded):
    """The map is the bounding box of the elites, NaN where a niche is empty."""
    backend, handle = seeded
    (i0, j0), = map(tuple, backend.read_elites(handle)[0])
    backend._place(handle, [_flat(handle, i0 + 2, j0 - 1)], [-4.0e3],
                   [handle.state[0]], [(0.0, 0.0, 0.0)])
    grid = backend.read_map(handle)
    assert grid.shape == (3, 2)
    assert grid[0, 1] == pytest.approx(float(handle.fitness[0]))
    assert grid[2, 0] == -4.0e3
    assert np.isnan(grid).sum() == 4


def test_a_resume_restores_the_pool_and_both_generators(ctx, seeded):
    """The elites, the host generator, the counters and the walker words."""
    backend, handle = seeded
    backend._place(handle, [_flat(handle, 2, -3)], [-4.0e3], [handle.state[0]],
                   [(0.5, 0.0, 0.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        saved = backend.finalize(handle)
    handle.rng.integers(0, 10, size=5)      # advance the host generator
    rng = backend.rng_state(handle)
    rng["device"] = rng["device"][:2] + np.uint64(100)

    fresh = backend.prepare(ctx, _params(), n_restored=len(saved.keys))
    walkers_before = fresh.walkers.copy()
    backend.resume(fresh, saved, rng, gain=3.5, moves=np.ones(12))
    assert sorted(map(tuple, backend.read_elites(fresh)[0])) == sorted(saved.keys)
    # The niche-to-slot table is filled, so the parent draw finds every elite.
    assert list(fresh.known_niche) == sorted(_flat(fresh, i, j)
                                             for i, j in saved.keys)
    for niche, slot in zip(fresh.known_niche, fresh.known_slot):
        assert fresh.niche[slot] == niche
    assert fresh.rng.bit_generator.state == rng["host"]
    np.testing.assert_array_equal(fresh.walkers[:2], rng["device"])
    np.testing.assert_array_equal(fresh.walkers[2:], walkers_before[2:])
    assert fresh.gain == 3.5
    np.testing.assert_array_equal(fresh.moves, np.ones((4, 3)))


def test_the_generator_state_is_the_host_state_and_the_walker_words(seeded):
    backend, handle = seeded
    state = backend.rng_state(handle)
    assert state["engine"] == backend.caps.name
    assert state["host"] == handle.rng.bit_generator.state
    np.testing.assert_array_equal(state["device"], handle.walkers)


def test_prepare_refuses_an_unfitted_shape(ctx):
    backend = PoolBackend()
    with pytest.raises(ValueError, match="have not been sized"):
        backend.prepare(ctx, _params(n_walkers="auto"))


def test_prepare_warns_when_parents_go_stale(ctx):
    backend = PoolBackend()
    with pytest.warns(RuntimeWarning, match="sharing one parent niche"):
        backend.prepare(ctx, _params(n_walkers=1, walk_steps=1,
                                     checkpoint_every=1 << 14))


def test_the_cuda_backend_is_a_device_backend():
    pytest.importorskip("numba.cuda")
    from numba import cuda
    if not cuda.is_available():
        pytest.skip("needs a CUDA device")
    from hifuku.backend import Backend
    from hifuku.gpu_backend import CudaBackend

    backend = CudaBackend()
    assert isinstance(backend, DeviceBackend)
    assert isinstance(backend, Backend)
    assert backend.caps.name == "numba-cuda"
    assert backend.caps.precision == {"logL": "float32", "z": "float32",
                                      "lam": "float32", "edge_len": "float32"}
