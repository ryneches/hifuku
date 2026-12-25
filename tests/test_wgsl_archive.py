"""The elite pool on a WebGPU device, against the rules of the CUDA pool.

``HostPool`` is a host model of ``hifuku.gpu_archive``: a new cell claims a
pool slot while slots remain, the incumbent elite wins every tie, and among
equal candidates the highest index wins.  Slot numbers depend on the thread
order in both device pools, so the pools are compared by niche.
"""
import math

import numpy as np
import pytest

from hifuku.constants import GAIN_FIXED_BITS, MOVE_COUNTERS
from hifuku.walk_state import EMPTY_FITNESS
from tests.wgsl_support import needs_device

pytestmark = needs_device

SDIM = 12
SINK = 400          # a 20 x 20 grid
N_SIDE = 20
SCALE = 2.0 ** GAIN_FIXED_BITS


def _ordered(f) -> int:
    f = np.float32(f)
    if np.isnan(f):
        return 0
    b = int(np.array(f).view(np.uint32))
    return b ^ (0xFFFFFFFF if b >> 31 else 0x80000000)


def _ff(z):
    hi = np.float32(z)
    return float(hi) + float(np.float32(z - float(hi)))


class HostPool:
    """The placement rules of the CUDA pool, one candidate at a time."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.slot_of = {}            # niche -> slot, or -2 when refused
        self.niche, self.fitness, self.state, self.places = [], [], [], []
        self.dropped = 0
        self.gain = 0.0
        self.best = -math.inf
        self.moves = np.zeros((4, len(MOVE_COUNTERS)), dtype=np.int64)

    def place(self, niches, fits, states, places):
        fits = np.asarray(fits, dtype=np.float32)
        for i, n in enumerate(niches):
            f = fits[i]
            if (not np.isnan(f) and f <= np.float32(-1.0e29)) or n == SINK:
                continue
            if n not in self.slot_of:
                if len(self.niche) < self.capacity:
                    self.slot_of[n] = len(self.niche)
                    self.niche.append(n)
                    self.fitness.append(np.float32(EMPTY_FITNESS))
                    self.state.append(np.zeros(SDIM, np.float32))
                    self.places.append((0.0, 0.0, 0.0))
                else:
                    self.slot_of[n] = -2
                    self.dropped += 1
        slots = [-1 if n == SINK else self.slot_of.get(n, -1) for n in niches]
        winner = {}
        for i, s in enumerate(slots):
            if s < 0:
                continue
            key = (_ordered(fits[i]), i)
            if key[0] > _ordered(self.fitness[s]) and key > winner.get(s, (-1, -1)):
                winner[s] = key
        outcome = np.zeros(len(niches), np.int32)
        gain = np.zeros(len(niches), np.int64)
        for s, (_o, i) in winner.items():
            old = self.fitness[s]
            empty = old < np.float32(-1.0e29)
            self.fitness[s] = fits[i]
            self.state[s] = np.asarray(states[i], np.float32)
            self.places[s] = tuple(_ff(v) for v in places[i])
            if empty:
                outcome[i] = 1
            else:
                outcome[i] = 2
                d = np.float64(fits[i]) - np.float64(old)
                self.gain += d
                g = math.floor(d * SCALE + 0.5)
                # Past the int64 range CUDA's conversion is undefined.
                gain[i] = g if abs(g) < 2**63 else 0
            self.best = max(self.best, float(fits[i]))
        return outcome, gain

    def tally(self, niches, moves, flags, outcome, gain, parent_fit,
              parent_niche, walk_steps, threshold):
        for i in range(len(niches)):
            k, flag = moves[i], flags[i]
            row = self.moves[k]
            row[0] += 1
            if flag in (1, 2, 3):
                row[flag] += 1
            else:
                row[{1: 4, 2: 5}.get(int(outcome[i]), 6)] += 1
                if outcome[i] == 2:
                    row[7] += gain[i]
                p = parent_niche[i // walk_steps]
                di = niches[i] // N_SIDE - p // N_SIDE
                dj = niches[i] % N_SIDE - p % N_SIDE
                row[9:14] += [di, dj, di * di, dj * dj, di * dj]
            if parent_fit[i] >= threshold:
                row[8] += 1

    def by_niche(self):
        return {n: (self.fitness[s], self.state[s], self.places[s])
                for n, s in self.slot_of.items()
                if s >= 0 and self.fitness[s] > np.float32(-1.0e29)}


def _archive(capacity, n_cand):
    from hifuku.wgsl.archive import WgslArchive
    return WgslArchive(n_niche=SINK + 1, capacity=capacity, state_dim=SDIM,
                       n_cand=n_cand)


def _device_by_niche(arch):
    n = arch.occupied_slots()
    niches = arch.read("niche", 0, n)
    fits = arch.read("fitness", 0, n)
    places = arch.read("place", 0, n)
    out = {}
    for slot, (niche, fit, place) in enumerate(zip(niches, fits, places)):
        if fit > np.float32(-1.0e29):
            out[int(niche)] = (fit, arch.read_state(slot), tuple(float(v) for v in place))
    return out


def _assert_same_pool(device, host):
    assert device.keys() == host.keys()
    for n in host:
        f, state, place = device[n]
        hf, hstate, hplace = host[n]
        assert f.tobytes() == np.float32(hf).tobytes(), n
        np.testing.assert_array_equal(state, hstate)
        assert place == hplace, n


def _batch(rng, n, gated=0.05, sink=0.05, nan=0.0):
    niches = rng.integers(0, 60, n)            # few cells, so many collide
    niches[rng.random(n) < sink] = SINK
    fits = (-1000.0 + 0.25 * rng.integers(0, 40, n)).astype(np.float32)
    fits[rng.random(n) < gated] = EMPTY_FITNESS
    fits[rng.random(n) < nan] = np.nan
    states = rng.standard_normal((n, SDIM)).astype(np.float32)
    # Each place: a residual, then chart coordinates.
    places = np.column_stack([rng.uniform(0.0, 0.3, n), rng.uniform(-0.5, 1.5, (n, 2))])
    return niches.astype(np.int32), fits, states, places


def test_random_passes_place_what_the_host_rules_place():
    rng = np.random.default_rng(11)
    arch, host = _archive(256, 96), HostPool(256)
    for _ in range(40):
        batch = _batch(rng, 96)
        outcome, gain = host.place(*batch)
        arch.place_candidates(*batch, sink=SINK)
        got_outcome, got_gain = arch.outcomes()
        np.testing.assert_array_equal(got_outcome, outcome)
        np.testing.assert_array_equal(got_gain, gain)
    _assert_same_pool(_device_by_niche(arch), host.by_niche())
    gain_total, best, _moves = arch.counters()
    assert gain_total == host.gain
    assert best == host.best
    assert arch.min_occupied_fitness() == min(f for f, _, _ in host.by_niche().values())
    assert arch.saturated() == 0


def test_a_short_batch_places_only_its_own_candidates():
    """A batch smaller than the buffer, as a seed or a resume places."""
    rng = np.random.default_rng(2)
    arch, host = _archive(64, 96), HostPool(64)
    for size in (96, 1, 7):
        batch = _batch(rng, size, gated=0.0, sink=0.0)
        host.place(*batch)
        arch.place_candidates(*batch, sink=SINK)
    _assert_same_pool(_device_by_niche(arch), host.by_niche())


def _improve(old, new):
    """Place ``old`` in fresh niches, then ``new`` over them, and return the
    fixed-point gains."""
    n = len(old)
    arch = _archive(n, n)
    niches = np.arange(n, dtype=np.int32)
    states = np.zeros((n, SDIM), np.float32)
    arch.place_candidates(niches, np.asarray(old, np.float32), states,
                          np.zeros((n, 3)), sink=SINK)
    arch.place_candidates(niches, np.asarray(new, np.float32), states,
                          np.zeros((n, 3)), sink=SINK)
    outcome, gain = arch.outcomes()
    assert (outcome == 2).all()
    return gain, arch


def test_a_gain_across_magnitudes_is_the_exact_scaled_difference():
    """A difference that float32 cannot hold, inside the exact range."""
    from fractions import Fraction
    from hifuku.precision import gain_is_exact

    rng = np.random.default_rng(13)
    old = (-rng.uniform(8.0, 3.0e6, 64)).astype(np.float32)
    new = (-rng.uniform(8.0, 1.0e3, 64)).astype(np.float32)
    new = np.maximum(new, old + np.float32(1.0))
    assert gain_is_exact(new, old).all()
    gain, arch = _improve(old, new)
    exact = [(Fraction(float(a)) - Fraction(float(b))) * 2**GAIN_FIXED_BITS
             for a, b in zip(new, old)]
    assert all(e.denominator == 1 for e in exact)
    assert [int(e) for e in exact] == list(gain)
    total = 0.0
    for a, b in zip(new, old):
        total += np.float64(a) - np.float64(b)
    assert arch.counters()[0] == total


def test_outside_the_exact_range_each_gain_is_within_one_unit():
    from fractions import Fraction
    from hifuku.precision import gain_is_exact

    rng = np.random.default_rng(17)
    old = (-rng.uniform(1.0e-3, 8.0, 64)).astype(np.float32)
    new = (old * np.float32(0.5)).astype(np.float32)
    assert not gain_is_exact(new, old).any()
    gain, _arch = _improve(old, new)
    for g, a, b in zip(gain, new, old):
        exact = (Fraction(float(a)) - Fraction(float(b))) * 2**GAIN_FIXED_BITS
        assert abs(g - exact) <= 1


def test_ties_go_to_the_incumbent_and_then_to_the_highest_index():
    arch = _archive(8, 8)
    states = np.arange(4 * SDIM, dtype=np.float32).reshape(4, SDIM)
    f = np.float32(-500.0)
    # Three equal candidates for an empty niche: the last wins.
    arch.place_candidates(np.array([3, 3, 3], np.int32), np.array([f, f, f]),
                          states[:3], np.zeros((3, 3)), sink=SINK)
    assert list(arch.outcomes()[0]) == [0, 0, 1]
    np.testing.assert_array_equal(arch.read_state(0), states[2])
    # A candidate equal to the incumbent loses to it.
    arch.place_candidates(np.array([3], np.int32), np.array([f]), states[3:],
                          np.zeros((1, 3)), sink=SINK)
    assert list(arch.outcomes()[0]) == [0]
    np.testing.assert_array_equal(arch.read_state(0), states[2])


def test_gated_sink_and_nan_candidates():
    """A gated candidate and a sink claim nothing.  A NaN claims a cell, as
    in the CUDA pool, but never wins it, so the cell stays unoccupied."""
    arch, host = _archive(8, 8), HostPool(8)
    batch = (np.array([1, SINK, 2, 2], np.int32),
             np.array([EMPTY_FITNESS, -10.0, np.nan, -20.0], np.float32),
             np.ones((4, SDIM), np.float32), np.zeros((4, 3)))
    outcome, _ = host.place(*batch)
    arch.place_candidates(*batch, sink=SINK)
    np.testing.assert_array_equal(arch.outcomes()[0], outcome)
    assert list(outcome) == [0, 0, 0, 1]
    assert arch.occupied_slots() == 1
    _assert_same_pool(_device_by_niche(arch), host.by_niche())
    nan_only = (np.array([5], np.int32), np.array([np.nan], np.float32),
                np.ones((1, SDIM), np.float32), np.zeros((1, 3)))
    arch.place_candidates(*nan_only, sink=SINK)
    assert arch.occupied_slots() == 2
    assert 5 not in _device_by_niche(arch)


def test_a_full_pool_drops_each_refused_cell_once():
    arch = _archive(4, 16)
    fits = np.full(10, -100.0, np.float32)
    states = np.ones((10, SDIM), np.float32)
    arch.place_candidates(np.arange(10, dtype=np.int32), fits, states,
                          np.zeros((10, 3)), sink=SINK)
    assert (arch.occupied_slots(), arch.saturated()) == (4, 6)
    # The refused cells come back: they are not counted again.
    arch.place_candidates(np.arange(10, dtype=np.int32), fits + 1, states,
                          np.zeros((10, 3)), sink=SINK)
    assert (arch.occupied_slots(), arch.saturated()) == (4, 6)
    assert len(_device_by_niche(arch)) == 4


def test_many_candidates_on_few_cells_claim_one_slot_each():
    """Thousands of candidates of one batch reach three new cells at once, so
    the claims of each cell race; each cell still costs one slot, and a cell
    the full pool refuses is counted once."""
    n = 4096
    niches = (np.arange(n) % 3).astype(np.int32)
    fits = (-100.0 + 0.001 * np.arange(n)).astype(np.float32)
    states = np.ones((n, SDIM), np.float32)
    for capacity, slots, dropped in ((8, 3, 0), (2, 2, 1)):
        arch = _archive(capacity, n)
        arch.place_candidates(niches, fits, states, np.zeros((n, 3)), sink=SINK)
        assert (arch.occupied_slots(), arch.saturated()) == (slots, dropped)
        claimed = [int(x) for x in arch.read("niche", 0, slots)]
        assert len(set(claimed)) == slots and set(claimed) <= {0, 1, 2}


def test_no_kernel_uses_compare_exchange():
    """Safari's WGSL compiler (WebKit) emits Metal source for
    atomicCompareExchangeWeak that some Metal compilers refuse, so the
    kernels claim a cell with atomicExchange."""
    from pathlib import Path
    import hifuku.wgsl
    def code(path):
        return "\n".join(line.split("//")[0] for line in path.read_text().splitlines())
    sources = Path(hifuku.wgsl.__file__).parent.glob("*.wgsl")
    assert [p.name for p in sources if "atomicCompareExchange" in code(p)] == []


def _threshold(best, top_band):
    from hifuku.wgsl.archive import parent_threshold
    return parent_threshold(best, top_band)


def test_the_parent_threshold_is_the_float64_comparison_in_float32():
    best, band = -1000.1, 3.3
    t = _threshold(best, band)
    below = np.nextafter(t, np.float32(-np.inf))
    assert np.float64(t) >= best - band
    assert np.float64(below) < best - band
    assert _threshold(best, np.inf) == -np.inf


def test_the_move_tally_counts_what_the_host_counts():
    rng = np.random.default_rng(8)
    K, M = 3, 32
    n = K * M
    arch, host = _archive(256, n), HostPool(256)
    for _ in range(10):
        niches, fits, states, places = _batch(rng, n)
        niches[niches == SINK] = 0
        outcome, gain = host.place(niches, fits, states, places)
        arch.place_candidates(niches, fits, states, places, sink=SINK)
        moves = rng.integers(0, 4, n).astype(np.int32)
        flags = rng.choice([0, 0, 0, 1, 2, 3], n).astype(np.int32)
        parent_niche = rng.integers(0, 60, M).astype(np.int32)
        best, band = float(host.best), 2.0
        t = _threshold(best, band)
        parent_fit = np.where(rng.random(n) < 0.3, t,
                              rng.choice(fits, n)).astype(np.float32)
        parent_fit[:4] = np.nextafter(t, np.float32(-np.inf))
        host.tally(niches, moves, flags, outcome, gain, parent_fit,
                   parent_niche, K, t)
        arch.tally_moves(moves, flags, parent_fit, parent_niche, K, N_SIDE,
                         best, band)
    np.testing.assert_array_equal(arch.counters()[2], host.moves)


def test_a_pool_past_the_binding_limit_is_refused_before_it_is_made():
    """A capacity sized from CUDA's free memory can pass the WebGPU limit on
    one binding, which a placement would only report at its first dispatch."""
    from hifuku.wgsl.archive import WgslArchive
    from hifuku.wgsl.device import storage_limit

    state_dim = 8188
    capacity = storage_limit() // (4 * state_dim) + 1
    with pytest.raises(ValueError, match=f"capacity of {capacity}"):
        WgslArchive(n_niche=SINK + 1, capacity=capacity, state_dim=state_dim,
                    n_cand=8)


def test_a_batch_whose_arrays_differ_in_length_is_refused():
    arch = _archive(8, 8)
    niches = np.arange(4, dtype=np.int32)
    with pytest.raises(ValueError, match="fitness"):
        arch.place_candidates(niches, np.zeros(3, np.float32),
                              np.zeros((4, SDIM), np.float32), np.zeros((4, 3)), sink=SINK)
    with pytest.raises(ValueError, match="state"):
        arch.place_candidates(niches, np.zeros(4, np.float32),
                              np.zeros((3, SDIM), np.float32), np.zeros((4, 3)), sink=SINK)
    arch.place_candidates(niches, np.full(4, -50.0, np.float32),
                          np.zeros((4, SDIM), np.float32), np.zeros((4, 3)), sink=SINK)
    with pytest.raises(ValueError, match="flag"):
        arch.tally_moves(np.zeros(4, np.int32), np.zeros(2, np.int32),
                         np.zeros(4, np.float32), np.zeros(2, np.int32), 2,
                         N_SIDE, -50.0, 1.0)


def test_far_outside_the_exact_range_each_gain_is_within_one_unit():
    """Gains up to 2^43 log-likelihood, where the scaled difference has a
    fractional part and the last addition rounds in float32."""
    from fractions import Fraction

    rng = np.random.default_rng(19)
    old = (-rng.uniform(1.0e9, 8.0e12, 64)).astype(np.float32)
    new = (-rng.uniform(0.01, 8.0, 64)).astype(np.float32)
    gain, _arch = _improve(old, new)
    for g, a, b in zip(gain, new, old):
        exact = (Fraction(float(a)) - Fraction(float(b))) * 2**GAIN_FIXED_BITS
        assert abs(g - exact) <= 1


def test_an_elite_exactly_at_the_gate_is_an_elite():
    """A NaN claims a cell, a candidate at exactly -1e29 fills it, and a
    better one then counts as an improvement, as in the CUDA pool, whose test
    for an empty slot is ``fitness < -1e29``."""
    arch, host = _archive(4, 4), HostPool(4)
    states = np.ones((1, SDIM), np.float32)
    for fit in (np.nan, np.float32(-1.0e29), -100.0):
        batch = (np.array([2], np.int32), np.array([fit], np.float32), states,
                 np.zeros((1, 3)))
        outcome, _ = host.place(*batch)
        arch.place_candidates(*batch, sink=SINK)
        np.testing.assert_array_equal(arch.outcomes()[0], outcome)
    assert list(outcome) == [2]


def test_infinite_fitnesses_follow_the_cuda_comparisons():
    """-inf is gated and claims nothing; +inf fills and holds its niche."""
    arch, host = _archive(8, 8), HostPool(8)
    batch = (np.array([1, 2, 2], np.int32),
             np.array([-np.inf, np.inf, -50.0], np.float32),
             np.ones((3, SDIM), np.float32), np.zeros((3, 3)))
    outcome, _ = host.place(*batch)
    arch.place_candidates(*batch, sink=SINK)
    np.testing.assert_array_equal(arch.outcomes()[0], outcome)
    assert list(outcome) == [0, 1, 0]
    assert arch.occupied_slots() == 1


def test_a_nan_or_infinite_parent_fitness_in_the_tally():
    """A NaN parent is never near the summit; -inf is near it only when every
    parent counts."""
    arch, host = _archive(8, 4), HostPool(8)
    niches = np.array([1, 2, 3, 4], np.int32)
    fits = np.full(4, -50.0, np.float32)
    batch = (niches, fits, np.ones((4, SDIM), np.float32), np.zeros((4, 3)))
    outcome, gain = host.place(*batch)
    arch.place_candidates(*batch, sink=SINK)
    parent_fit = np.array([np.nan, -np.inf, -40.0, np.inf], np.float32)
    moves, flags = np.zeros(4, np.int32), np.zeros(4, np.int32)
    parent_niche = np.array([0, 0], np.int32)
    for band in (5.0, np.inf):
        t = _threshold(-40.0, band)
        host.tally(niches, moves, flags, outcome, gain, parent_fit, parent_niche,
                   2, t)
        arch.tally_moves(moves, flags, parent_fit, parent_niche, 2, N_SIDE,
                         -40.0, band)
    np.testing.assert_array_equal(arch.counters()[2], host.moves)
    assert arch.counters()[2][0, 8] == 2 + 3


def test_a_tally_of_an_empty_batch_adds_nothing():
    arch = _archive(8, 4)
    empty = np.empty(0)
    arch.place_candidates(np.empty(0, np.int32), empty.astype(np.float32),
                          np.empty((0, SDIM), np.float32), np.empty((0, 3)), sink=SINK)
    arch.tally_moves(empty.astype(np.int32), empty.astype(np.int32),
                     empty.astype(np.float32), np.empty(0, np.int32), 2, N_SIDE,
                     -1.0, 1.0)
    assert not arch.counters()[2].any()


def test_a_grid_laid_out_in_two_dimensions_places_every_candidate(monkeypatch):
    """A batch larger than one dispatch dimension holds, simulated by a limit
    of one workgroup per dimension."""
    from hifuku.wgsl.resident import Resident

    real = Resident.grid
    monkeypatch.setattr(Resident, "grid",
                        lambda self, groups, limit=1: real(self, groups, limit))
    rng = np.random.default_rng(23)
    arch, host = _archive(256, 200), HostPool(256)
    for _ in range(5):
        batch = _batch(rng, 200)
        outcome, gain = host.place(*batch)
        arch.place_candidates(*batch, sink=SINK)
        np.testing.assert_array_equal(arch.outcomes()[0], outcome)
    _assert_same_pool(_device_by_niche(arch), host.by_niche())


def test_a_restored_gain_counter_continues_from_its_value():
    """A restored counter is rounded to the unit 2^-20, and the gains of later
    improvements add to it exactly."""
    arch = _archive(8, 4)
    niches = np.array([1], np.int32)
    states = np.ones((1, SDIM), np.float32)
    arch.place_candidates(niches, np.array([-60.0], np.float32), states,
                          np.zeros((1, 3)), sink=SINK)
    arch.set_counters(0.1)
    arch.place_candidates(niches, np.array([-50.0], np.float32), states,
                          np.zeros((1, 3)), sink=SINK)
    restored = round(0.1 * 2**GAIN_FIXED_BITS) / 2**GAIN_FIXED_BITS
    assert arch.counters()[0] == restored + 10.0


def test_the_placement_and_tally_run_as_steps_of_another_submission():
    """A walk on the device writes the candidate fields itself and runs the
    pool's placement and tally in its own submission."""
    rng = np.random.default_rng(29)
    K, M = 2, 16
    n = K * M
    arch, host = _archive(64, n), HostPool(64)
    niches, fits, states, places = _batch(rng, n, sink=0.0)
    outcome, gain = host.place(niches, fits, states, places)
    moves = rng.integers(0, 4, n).astype(np.int32)
    flags = np.zeros(n, np.int32)
    parent_fit = fits.copy()
    parent_niche = rng.integers(0, 60, M).astype(np.int32)
    host.tally(niches, moves, flags, outcome, gain, parent_fit, parent_niche, K,
               _threshold(-990.0, 3.0))
    # The fields a walk writes on the device, written here from the host.
    arch.write_candidates(niches, fits, states, places)
    arch.write_tally_fields(moves, flags, parent_fit)
    arch.resident.run(arch.placement_steps(SINK)
                      + [arch.tally_step(parent_niche, K, N_SIDE, -990.0, 3.0)])
    np.testing.assert_array_equal(arch.outcomes()[0], outcome)
    np.testing.assert_array_equal(arch.counters()[2], host.moves)
    _assert_same_pool(_device_by_niche(arch), host.by_niche())


def test_the_counters_can_be_restored():
    arch = _archive(8, 8)
    moves = np.arange(4 * len(MOVE_COUNTERS), dtype=np.int64).reshape(4, -1) - 20
    moves[0, 9] = -(2**40)
    arch.set_counters(12.5, moves)
    gain, _best, got = arch.counters()
    assert gain == 12.5
    np.testing.assert_array_equal(got, moves)


@pytest.mark.engines_agree
def test_the_pool_matches_the_cuda_pool_from_the_same_batches():
    # test_wgsl_survey.py compares the niches and trees of a whole survey
    # with the CUDA survey, and test_random_passes_place_what_the_host_rules_place
    # checks the placement on every machine.
    pytest.importorskip("numba.cuda")
    from numba import cuda
    if not cuda.is_available():
        pytest.skip("needs a CUDA device")
    from hifuku import gpu_archive as ga

    rng = np.random.default_rng(21)
    K, M = 3, 32
    n = K * M
    arch = _archive(128, n)
    dev = ga.new_device_archive(SINK + 1, 128, SDIM)
    slot = cuda.device_array(n, np.int32)
    out = cuda.device_array(n, np.int32)
    gain = cuda.device_array(n, np.int64)
    for _ in range(25):
        niches, fits, states, places = _batch(rng, n)
        # The same places in both pools.
        places = np.vectorize(_ff)(places)
        arch.place_candidates(niches, fits, states, places, sink=SINK)
        d_niche = cuda.to_device(niches)
        ga.place_candidates(dev, d_niche, cuda.to_device(fits),
                            cuda.to_device(states), cuda.to_device(places), slot,
                            SINK, cand_outcome=out, cand_gain=gain)
        np.testing.assert_array_equal(arch.outcomes()[0], out.copy_to_host())
        np.testing.assert_array_equal(arch.outcomes()[1], gain.copy_to_host())
        moves = rng.integers(0, 4, n).astype(np.int32)
        flags = rng.choice([0, 0, 1, 2, 3], n).astype(np.int32)
        parent_fit = rng.choice(fits, n).astype(np.float32)
        parent_niche = rng.integers(0, 60, M).astype(np.int32)
        best = float(dev["stat_best"].copy_to_host()[0])
        arch.tally_moves(moves, flags, parent_fit, parent_niche, K, N_SIDE,
                         best, 2.0)
        ga.tally_moves[-(-n // 128), 128](
            cuda.to_device(moves), cuda.to_device(flags), out, gain,
            cuda.to_device(parent_fit), d_niche, cuda.to_device(parent_niche),
            np.int32(K), np.int32(N_SIDE), np.float64(best), np.float64(2.0),
            dev["stat_moves"])
    n_slots = ga.occupied_slots(dev)
    cuda_pool = {}
    for s, (niche, fit, place) in enumerate(zip(dev["niche"][:n_slots].copy_to_host(),
                                                dev["fitness"][:n_slots].copy_to_host(),
                                                dev["place"][:n_slots].copy_to_host())):
        if fit > np.float32(-1.0e29):
            cuda_pool[int(niche)] = (fit, dev["state"][s].copy_to_host(),
                                     tuple(float(v) for v in place))
    _assert_same_pool(_device_by_niche(arch), cuda_pool)
    g, best, moves = arch.counters()
    assert g == float(dev["stat_gain"].copy_to_host()[0])
    assert best == float(dev["stat_best"].copy_to_host()[0])
    np.testing.assert_array_equal(moves, dev["stat_moves"].copy_to_host())
    assert arch.min_occupied_fitness() == ga.min_occupied_fitness(dev)
    assert arch.saturated() == ga.saturated(dev)
