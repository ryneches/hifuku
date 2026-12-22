"""The walker probe: the counts it times, the knee it keeps, and its cache."""
import json

import pytest

from hifuku import walker_probe
from hifuku.constants import WALKER_PROBE_FRACTION, WALKER_PROBE_SMALLEST
from hifuku.walker_probe import (answers_for, cache_dir, cache_key, cached, candidates,
                                 estimate, knee, probe, store, walker_size)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(walker_probe.CACHE_VARIABLE, str(tmp_path))
    return tmp_path


def test_the_counts_are_the_bound_and_its_halvings():
    assert candidates(384) == [12, 24, 48, 96, 192, 384]
    assert candidates(61) == [15, 30, 61]
    assert min(candidates(512)) >= WALKER_PROBE_SMALLEST


def test_a_bound_at_the_smallest_count_is_timed_alone():
    assert candidates(WALKER_PROBE_SMALLEST) == [WALKER_PROBE_SMALLEST]
    assert candidates(1) == [1]


def test_the_knee_is_the_smallest_count_near_the_best():
    # The CUDA rates of dna-256taxa-10000sites on an NVIDIA GB10: the walk
    # is fastest at 96 walkers and falls to a third at 192.
    rates = {12: 681.0, 24: 1140.0, 48: 1915.0, 96: 2293.0, 192: 735.0}
    assert knee(rates) == 96
    # A plateau: 384 is within the fraction of 512, and 192 is not.
    rates = {192: 0.85, 384: 0.95, 512: 1.0}
    assert knee(rates) == 384
    assert knee({8: 1.0, 16: WALKER_PROBE_FRACTION}) == 8


def test_the_cache_folder_follows_the_variable(cache):
    assert cache_dir() == cache


def _point(size, walkers, bound=512, fastest=None):
    return {"size": size, "walkers": walkers, "bound": bound,
            "fastest": walkers if fastest is None else fastest}


def test_the_size_is_a_walkers_partials_and_matrices():
    # 4 taxa: 2 internal partial vectors of 4 states x 10 patterns, and 7
    # matrices of 4 x 4, in float32.
    assert walker_size({"taxa": 4, "patterns": 10, "states": 4}) == 4 * (2 * 4 * 10 + 7 * 16)


def test_stored_results_are_read_back_by_size(cache):
    key = cache_key("cuda", "a device", {"states": 4, "walk_steps": 1})
    assert cached(key) == []
    store(key, _point(1000, 96))
    store(key, _point(4000, 24))
    store(key, _point(1000, 80))
    assert [(p["size"], p["walkers"]) for p in cached(key)] == [(1000, 80), (4000, 24)]
    # The taxon and pattern counts are not in the key; the device, the state
    # count and the walk steps are.
    assert cache_key("cuda", "a device", {"states": 4, "walk_steps": 1, "taxa": 9}) == key
    assert cached(cache_key("cuda", "another device", {"states": 4, "walk_steps": 1})) == []
    assert cached(cache_key("cuda", "a device", {"states": 20, "walk_steps": 1})) == []


def test_a_slower_sweep_does_not_bury_a_faster_one(cache):
    """Other work on the device only slows a pass, so the faster rate stands.

    ``pass_rate`` keeps the fastest of several passes for this reason, and the
    same holds between runs. A sweep taken while a survey held the device reads
    lower at every count, and the larger counts suffer most, so the knee it
    measures sits too low. Merging by the highest rate ever seen at each count
    keeps that sweep from burying a clean one.
    """
    key = cache_key("cuda", "a device", {"states": 4, "walk_steps": 1})
    clean = {"size": 1000, "walkers": 384, "bound": 384, "fastest": 384,
             "rates": {"96": 1.0, "192": 1.8, "384": 3.0}}
    contended = {"size": 1000, "walkers": 96, "bound": 384, "fastest": 96,
                 "rates": {"96": 0.9, "192": 0.8, "384": 0.6}}
    store(key, clean)
    store(key, contended)

    point, = cached(key)
    assert point["walkers"] == 384
    assert point["fastest"] == 384
    assert point["rates"] == {"96": 1.0, "192": 1.8, "384": 3.0}


def test_a_faster_sweep_replaces_what_a_slower_one_measured(cache):
    """A later sweep that reads higher is the cleaner measurement."""
    key = cache_key("cuda", "a device", {"states": 4, "walk_steps": 1})
    store(key, {"size": 1000, "walkers": 96, "bound": 384, "fastest": 96,
                "rates": {"96": 0.9, "192": 0.8, "384": 0.6}})
    store(key, {"size": 1000, "walkers": 384, "bound": 384, "fastest": 384,
                "rates": {"96": 1.0, "192": 1.8, "384": 3.0}})

    point, = cached(key)
    assert point["walkers"] == 384
    assert point["rates"] == {"96": 1.0, "192": 1.8, "384": 3.0}


def test_merged_rates_cover_the_counts_either_sweep_timed(cache):
    """A sweep bounded low still contributes the counts it did time."""
    key = cache_key("cuda", "a device", {"states": 4, "walk_steps": 1})
    store(key, {"size": 1000, "walkers": 192, "bound": 192, "fastest": 192,
                "rates": {"96": 1.0, "192": 2.0}})
    store(key, {"size": 1000, "walkers": 384, "bound": 384, "fastest": 384,
                "rates": {"192": 1.9, "384": 3.0}})

    point, = cached(key)
    assert point["rates"] == {"96": 1.0, "192": 2.0, "384": 3.0}
    # The bound is the largest count the merged sweep holds a rate for.
    assert point["bound"] == 384
    assert point["fastest"] == 384


def test_an_unreadable_cache_is_empty(cache):
    (cache / walker_probe.CACHE_FILE).write_text("not json")
    assert cached(cache_key("cuda", "a device", {})) == []
    store(cache_key("cuda", "a device", {}), _point(10, 1))
    assert json.loads((cache / walker_probe.CACHE_FILE).read_text())


def test_a_cached_sweep_answers_unless_the_bound_grew_past_a_rising_sweep():
    hit = _point(1000, 96, bound=192, fastest=96)
    assert answers_for(hit, 192) and answers_for(hit, 64) and answers_for(hit, 384)
    # The sweep was fastest at its own bound, so a larger bound may do better.
    rising = _point(1000, 384, bound=384, fastest=384)
    assert answers_for(rising, 384) and not answers_for(rising, 512)


def test_a_result_serves_only_within_its_bucket():
    points = [_point(1000, 96)]
    assert estimate(points, 1000, 512)["walkers"] == 96
    assert estimate(points, 2000, 512) is not None
    assert estimate(points, 2001, 512) is None
    assert estimate(points, 499, 512) is None


def test_between_two_results_the_knee_is_read_off_the_log_log_line():
    points = [_point(1000, 128), _point(4000, 32)]
    # Two octaves apart, so a bucket of two octaves holds both; 2000 is half
    # way on log axes, and the line through (1000, 128) and (4000, 32) gives 64.
    found = estimate(points, 2000, 512, octaves=2)
    assert found == {"walkers": 64, "how": "interpolated", "from": [1000, 4000]}


def test_from_one_result_the_knee_is_scaled_by_the_exponent():
    found = estimate([_point(1000, 96)], 1500, 512)
    assert found == {"walkers": 64, "how": "scaled", "from": [1000]}
    assert estimate([_point(1000, 96)], 1500, 512, exponent=0.0)["walkers"] == 96


def test_an_estimate_is_limited_to_the_bound():
    assert estimate([_point(1000, 96)], 1000, 50)["walkers"] == 50
    assert estimate([_point(2000, 2, bound=8, fastest=2)], 4000, 8)["walkers"] == 1


class _Timed:
    """Stands in for a device engine: ``pass_rate`` returns a scripted rate."""

    def __init__(self, rates):
        self.rates = rates
        self.timed = []


def test_the_probe_sweeps_once_and_then_reads_the_cache(cache, monkeypatch):
    engine = _Timed({12: 681.0, 24: 1140.0, 48: 1915.0, 96: 2293.0, 192: 735.0})

    def rate(backend, ctx, params, walkers):
        backend.timed.append(walkers)
        return backend.rates[walkers]

    monkeypatch.setattr(walker_probe, "pass_rate", rate)
    shape = {"taxa": 256, "patterns": 10000, "states": 4, "walk_steps": 1}
    assert probe(engine, None, None, 192, engine="cuda", device="d", shape=shape) == 96
    assert engine.timed == [12, 24, 48, 96, 192]
    engine.timed.clear()
    assert probe(engine, None, None, 150, engine="cuda", device="d", shape=shape) == 96
    assert engine.timed == []
    # A gene of other taxon and pattern counts in the same bucket is not timed
    # either: its knee is scaled from the measured one.
    larger = {**shape, "patterns": 14000}
    assert walker_size(larger) / walker_size(shape) < 2
    expected = round(96 * walker_size(shape) / walker_size(larger))
    assert probe(engine, None, None, 192, engine="cuda", device="d", shape=larger) == expected
    assert engine.timed == []


def test_a_bound_of_one_count_is_not_timed(cache, monkeypatch):
    monkeypatch.setattr(walker_probe, "pass_rate",
                        lambda *a: pytest.fail("a single count was timed"))
    assert probe(None, None, None, 4, engine="cuda", device="d", shape={}) == 4
