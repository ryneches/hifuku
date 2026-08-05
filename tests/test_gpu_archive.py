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
    from hifuku.gpu_archive import EMPTY_FITNESS, new_device_archive, place_candidates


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


def _apply(n_niche, state_dim, batches):
    """Apply the same batches to a GPU and a CPU archive; return both read-outs."""
    gpu = new_device_archive(n_niche, state_dim)
    cpu = _CpuArchive(n_niche, state_dim)
    for cn, cf, cs in batches:
        cn = np.asarray(cn, dtype=np.int32)
        cf = np.asarray(cf, dtype=np.float32)
        cs = np.asarray(cs, dtype=np.float32).reshape(len(cn), state_dim)
        place_candidates(
            gpu, cuda.to_device(cn), cuda.to_device(cf), cuda.to_device(cs)
        )
        cpu.place(cn, cf, cs)
    n_keys = int(gpu["n_keys"].copy_to_host()[0])
    g_keys = sorted(gpu["keys"].copy_to_host()[:n_keys].tolist())
    return {
        "g_fit": gpu["fitness"].copy_to_host(),
        "g_state": gpu["state"].copy_to_host(),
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
