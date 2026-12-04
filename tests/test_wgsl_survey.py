"""Whole surveys on a WebGPU device, against the CUDA engine.

The two engines seed one generator stream from one seed, draw parents with one
host generator, and give the same trees for the same moves.  With prune-regraft
and interchange moves only, nothing a survey decides depends on a branch
length's last bits, so the surveys reach the same niches with the same trees.
The fitnesses agree within the walker bound, and a divergence could come only
from two candidates for one niche whose fitnesses lie within that bound.

A snapshot holds the walker generators as an ``(M, 2)`` array of words on both
engines, so a snapshot of either resumes on the other.
"""
import warnings

import numpy as np
import pytest

from hifuku.params import ArchiveParams
from tests.wgsl_support import needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

pytestmark = [needs_device,
              pytest.mark.skipif(not _CUDA, reason="needs a CUDA device")]

TOPOLOGY = dict(p_move_spr=0.5, p_move_nni=0.5, p_move_slide=0.0, p_move_scale=0.0)


def _params(**kw):
    base = dict(cell=0.02, n_iters=2048, seed=11, n_walkers=32, walk_steps=4,
                checkpoint_every=512, logl_margin=30.0, force_full_run=True,
                **TOPOLOGY)
    base.update(kw)
    return ArchiveParams(**base)


def _survey(engine, ctx, params, resume=None):
    from hifuku.driver import run_survey
    from hifuku.gpu_backend import CudaBackend
    from hifuku.wgsl.backend import WgslBackend
    backend = WgslBackend() if engine == "wgsl" else CudaBackend()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_survey(backend, ctx, params, monitor=False, resume=resume)


def _assert_same(ctx, a, b):
    """The same niches and trees; each fitness within the walker bound."""
    from tests.test_wgsl_walker_likelihood import _bound, _cuda_kind
    # The order of the keys follows the pool's slots, which atomic claims hand
    # out in both engines; the set is what the survey decided.
    assert set(a.archive.keys) == set(b.archive.keys), (
        sorted(set(a.archive.keys) ^ set(b.archive.keys))[:8])
    kind = _cuda_kind()
    for key in a.archive.keys:
        assert a.archive.newick_at(key) == b.archive.newick_at(key), key
        tree = a.archive.tree_at(key)
        bound = _bound(tree, ctx.alignment, ctx.model, kind)
        assert abs(a.archive.elites[key].logL - b.archive.elites[key].logL) <= bound, key
    np.testing.assert_array_equal(a.snapshot.rng["device"], b.snapshot.rng["device"])


def test_a_topology_survey_reaches_the_cuda_survey_s_niches_and_trees(ctx):
    params = _params()
    wgsl = _survey("wgsl", ctx, params)
    cuda_ = _survey("cuda", ctx, params)
    assert wgsl.archive.n_filled > 50
    _assert_same(ctx, wgsl, cuda_)
    # Every count of the move tally is the same.  The summed gain is a
    # difference of two fitnesses per improvement, each within the walker
    # bound of the other engine's, so it differs by at most twice the bound,
    # in units of 2^-GAIN_FIXED_BITS and rounded, per improvement.
    from hifuku.constants import GAIN_FIXED_BITS, MOVE_COUNTERS
    from tests.test_wgsl_walker_likelihood import _bound, _cuda_kind
    gain = MOVE_COUNTERS.index("gain_fixed")
    improved = MOVE_COUNTERS.index("improved")
    others = [c for c in range(len(MOVE_COUNTERS)) if c != gain]
    np.testing.assert_array_equal(wgsl.moves[..., others], cuda_.moves[..., others])
    kind = _cuda_kind()
    widest = max(_bound(wgsl.archive.tree_at(k), ctx.alignment, ctx.model, kind)
                 for k in wgsl.archive.keys)
    per_improvement = 2 * widest * 2 ** GAIN_FIXED_BITS + 1
    allowed = cuda_.moves[..., improved] * per_improvement
    assert (np.abs(wgsl.moves[..., gain] - cuda_.moves[..., gain]) <= allowed).all()


def test_a_host_snapshot_is_refused_on_a_device(ctx):
    """The host engine's random state is one generator, not one per walker."""
    from hifuku.cpu_backend import CpuBackend
    from hifuku.driver import run_survey
    params = _params(n_iters=256)
    host = run_survey(CpuBackend(), ctx, params, monitor=False)
    for engine in ("wgsl", "cuda"):
        with pytest.raises(ValueError, match="written by the 'cpu' engine"):
            _survey(engine, ctx, params, resume=host.snapshot)


@pytest.mark.parametrize("first, second", [("wgsl", "cuda"), ("cuda", "wgsl")])
def test_a_snapshot_resumes_on_the_other_engine(ctx, first, second):
    """A leg on one engine, then a leg on the other, matches two legs on the
    second engine."""
    params = _params(n_iters=1024)
    leg = _survey(first, ctx, params)
    crossed = _survey(second, ctx, params, resume=leg.snapshot)
    own_leg = _survey(second, ctx, params)
    own = _survey(second, ctx, params, resume=own_leg.snapshot)
    _assert_same(ctx, crossed, own)
