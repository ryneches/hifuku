"""A fixed-seed CUDA survey, pinned so that a change to the host side of the
CUDA backend cannot change its results without a test failing.

The digests were recorded with the model's eigensystem from the shared
Jacobi method (substitution.jacobi_eigh), the chart's trilateration
constants from the closed-form inverse, an anchor tree placed at its
vertex, and the anchor snap (precision.anchor_snap).  Each of these changed
the device's results in their last bits, or an anchor tree's niche, from the
digests recorded before them, at commit ca6d9ce.  The snap moved only the
move tally: a branch scale of the anchor tree, which the metric reads as the
anchor, now lands at the vertex in place of a neighboring niche, and loses to
the elite there as before.  A survey runs two checkpoints, then a resume leg of
one more checkpoint from its snapshot.  The digest covers the final archive
(niches, log-likelihoods and residuals as float bits, and each tree's newick),
the history, the move tally and the QD-score rows of each leg, and the walker
generator states in each snapshot.

The log-likelihoods and residuals in the digest come from the device, so the
digests hold for the machine that recorded them: an NVIDIA GB10 with driver
580.196.07, CUDA 13.0 and numba 0.68.1.  On another device or toolchain the
float32 results can differ in the last places, and the digests with them.
That difference is not a change in the host logic, so record new digests
there from a commit that is known to be correct.
"""
import hashlib
import warnings

import numpy as np
import pytest

from hifuku.params import ArchiveParams

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:  # noqa: BLE001 - any failure to load CUDA means no CUDA
    _CUDA = False

pytestmark = [pytest.mark.skipif(not _CUDA, reason="needs a CUDA device"),
              pytest.mark.platform_pins]

#: The digests of each leg.
GOLDEN = {
    "first": "994c3689e36296471b4aa92fafd02dd29591aa1fb47960b48bd0e332f971f49b",
    "resumed": "33caa01fd9e56bdd0a3f78cfe62f908bbec92f7b8dae154fc585ab8a8376f4fa",
}


def _digest(result) -> str:
    h = hashlib.sha256()
    archive = result.archive
    for key in sorted(archive.keys):
        elite = archive.elites[key]
        h.update(np.asarray(key, dtype=np.int64).tobytes())
        h.update(np.float64(elite.logL).tobytes())
        h.update(np.float64(elite.z).tobytes())
        h.update(archive.newick_at(key).encode())
    for array in (result.history, result.landscape, result.moves, result.qd):
        if array is not None:
            h.update(np.ascontiguousarray(array).tobytes())
    h.update(np.ascontiguousarray(result.snapshot.rng["device"]).tobytes())
    return h.hexdigest()


def _legs(ctx):
    from hifuku.driver import run_survey
    from hifuku.gpu_backend import CudaBackend
    params = ArchiveParams(cell=0.05, n_iters=2 * 1024, seed=3, n_walkers=64, walk_steps=4,
                           checkpoint_every=1024, logl_margin=30.0, force_full_run=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = run_survey(CudaBackend(), ctx, params, monitor=False)
        resumed = run_survey(CudaBackend(), ctx,
                             ArchiveParams(**{**params.__dict__, "n_iters": 1024}),
                             monitor=False, resume=first.snapshot)
    return {"first": _digest(first), "resumed": _digest(resumed)}


def test_the_cuda_survey_is_unchanged(ctx):
    got = _legs(ctx)
    assert got == GOLDEN, got
