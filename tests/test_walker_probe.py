"""The walker probe: the counts it times, the knee it keeps, and its cache."""
import json

import pytest

from hifuku import walker_probe
from hifuku.constants import WALKER_PROBE_FRACTION, WALKER_PROBE_SMALLEST
from hifuku.walker_probe import (cache_dir, cache_key, cached, candidates, knee,
                                 probe, still_holds, store)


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


def test_a_stored_result_is_read_back(cache):
    key = cache_key("cuda", "a device", {"taxa": 4})
    assert cached(key) is None
    store(key, {"walkers": 96, "bound": 192, "fastest": 96})
    assert cached(key)["walkers"] == 96
    # Another device, version or shape is another key.
    assert cached(cache_key("cuda", "another device", {"taxa": 4})) is None
    assert cached(cache_key("cuda", "a device", {"taxa": 5})) is None


def test_an_unreadable_cache_is_empty(cache):
    (cache / walker_probe.CACHE_FILE).write_text("not json")
    assert cached(cache_key("cuda", "a device", {})) is None
    store(cache_key("cuda", "a device", {}), {"walkers": 1})
    assert json.loads((cache / walker_probe.CACHE_FILE).read_text())


def test_a_cached_knee_holds_within_the_bound():
    hit = {"walkers": 96, "bound": 192, "fastest": 96}
    assert still_holds(hit, 192) and still_holds(hit, 150) and still_holds(hit, 384)
    assert not still_holds(hit, 64)
    # The sweep was fastest at its own bound, so a larger bound may do better.
    rising = {"walkers": 384, "bound": 384, "fastest": 384}
    assert still_holds(rising, 384) and not still_holds(rising, 512)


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


def test_a_bound_of_one_count_is_not_timed(cache, monkeypatch):
    monkeypatch.setattr(walker_probe, "pass_rate",
                        lambda *a: pytest.fail("a single count was timed"))
    assert probe(None, None, None, 4, engine="cuda", device="d", shape={}) == 4
