"""What is true of the device backend and not of the host one.

``test_backend`` holds the protocol, and runs every test in it against both
backends.  This file is the device's halo: the capabilities it declares, and the
failure modes only a device can reach.

Two claims carry most of the weight.

``gate_window`` controls the halt on this engine, so a user who tunes it sees
the halt move.  Both engines then halt on one rule, the trailing window of
``gate_window`` checkpoints, which is what gives ``gate_window``,
``coverage_eps`` and ``precision_eps`` one meaning on either engine.

The other is that nothing in the submit path synchronizes the device.  The core
suite asks whether the backend calls its own ``sync``; only here can the
question be put to ``cuda.synchronize`` itself.

CUDA required; skipped otherwise.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.backend import Capabilities, RunContext
from hifuku.driver import windowed_rates
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

pytestmark = cuda_required


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    triangle = AnchorTriangle.from_anchors(r1, r2, r3)
    return {"tt": tt, "alns": alns, "r1": r1, "r2": r2, "r3": r3,
            "triangle": triangle}


@pytest.fixture
def ctx(setup):
    s = setup
    return RunContext(anchors=(s["r1"], s["r2"], s["r3"]),
                      alignment=s["alns"]["A"], model=jc69(),
                      start_trees=[s["r1"]], triangle=s["triangle"],
                      taxon_table=s["tt"])


def _params(**kw):
    base = dict(cell=0.125, n_iters=8192, seed=0, n_walkers=64, walk_steps=1,
                checkpoint_every=512, logl_margin=15.0)
    base.update(kw)
    return ArchiveParams(**base)


def _backend():
    from hifuku.gpu_backend import CudaBackend
    return CudaBackend()


# ---- protocol conformance --------------------------------------------------
#
# That this backend satisfies the protocol is asserted in ``test_backend``,
# which runs the protocol suite over every backend.  What is left here is what
# only the device backend claims.

def test_cuda_capabilities_name_the_device():
    caps = _backend().caps
    assert isinstance(caps, Capabilities)
    assert caps.name == "numba-cuda"
    assert caps.can_read_trees is True
    assert isinstance(caps.unified_memory, bool)


def test_cuda_defaults_ask_for_many_walkers():
    from hifuku.constants import ARCHIVE_WALK_K, ARCHIVE_WALK_M
    defaults = _backend().caps.defaults
    assert defaults["n_walkers"] == ARCHIVE_WALK_M
    assert defaults["walk_steps"] == ARCHIVE_WALK_K


def test_the_default_cadence_is_eight_passes_per_checkpoint():
    """4096 variations over 512 walkers gives eight passes between checkpoints."""
    from hifuku.params import ArchiveParams
    p = ArchiveParams.resolve(_backend().caps.defaults)
    assert p.passes_per_checkpoint == 8


def test_submit_batch_does_not_synchronize_the_device(ctx, monkeypatch):
    """The driver queues the next chunk before the monitor runs.

    The core suite asks whether the backend calls its own ``sync``.  This asks
    the stronger device question, whether anything in the submit path reaches
    ``cuda.synchronize``, which would idle the device between chunks even
    though the backend never called ``sync`` itself.
    """
    b = _backend()
    h = b.prepare(ctx, _params())
    b.seed(h)
    b.sync()

    calls = []
    real = cuda.synchronize
    monkeypatch.setattr(cuda, "synchronize", lambda *a, **k: calls.append(1))
    try:
        b.submit_batch(h, b.read_keys(h, 0), 512, float("-inf"))
    finally:
        monkeypatch.setattr(cuda, "synchronize", real)
    assert calls == []


# ---- the halt, and the parameters that steer it ----------------------------

def test_gate_window_changes_the_gpu_halt():
    """A wider window requires more quiet checkpoints, so the halt moves."""
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)

    def run(gate_window):
        return run_archive_gpu(
            r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
            cell=0.125, seed=0, n_iters=200_000, logl_margin=15.0,
            gate_window=gate_window)

    short, long = run(2), run(12)
    # A longer window needs more quiet checkpoints in a row, so it halts later
    # or does not reach saturation inside the budget at all.  Either outcome
    # shows that the parameter reaches the halt.
    assert short.converged, "the short window must saturate inside the budget"
    assert not long.converged or long.halt_iter > short.halt_iter


def test_the_gpu_history_holds_windowed_rates():
    """The coverage column holds the trailing-window rate.

    Recompute the column from the filled counts in the history and compare.  The
    CPU survey stores the same quantity, and the thresholds are tuned against
    it, so the two engines can be read on one scale.
    """
    from hifuku.constants import ARCHIVE_GATE_WINDOW
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    res = run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                          cell=0.125, seed=0, n_iters=100_000, logl_margin=15.0)

    h = res.history
    n_filled = h[:, 1]
    cp_new = list(np.diff(n_filled))
    for row in range(1, h.shape[0]):
        want, _ = windowed_rates(cp_new[:row], [0.0] * row, 1.0,
                                 ARCHIVE_GATE_WINDOW, n_filled[row])
        got = h[row, 3]
        if np.isnan(want):
            assert np.isnan(got), row
        else:
            assert got == pytest.approx(want, rel=1e-9), row


def test_one_halt_rule_has_one_set_of_constants():
    """The halt reads gate_window and the two epsilons, and nothing else."""
    from hifuku import constants
    assert not hasattr(constants, "ARCHIVE_STREAM_CHECK")
    assert not hasattr(constants, "ARCHIVE_STREAM_HALT")


def test_run_archive_gpu_still_returns_an_archive_result():
    from hifuku.driver import ArchiveResult
    from hifuku.gpu_walk import run_archive_gpu
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    tri = AnchorTriangle.from_anchors(r1, r2, r3)
    res = run_archive_gpu(r1, r2, r3, alns["A"], jc69(), [r1], tri, tt,
                          cell=0.125, seed=0, n_iters=20_000, logl_margin=15.0,
                          converge=False)
    assert isinstance(res, ArchiveResult)
    assert res.archive.n_filled > 0
    assert res.history.shape[1] == 5
