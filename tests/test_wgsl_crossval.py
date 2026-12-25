"""The WGSL and CUDA engines agree within the bounds their precisions give."""
import numpy as np
import pytest

from hifuku.constants import WGSL_WORKGROUP_SIZE
from hifuku.precision import (UNIT_ROUNDOFF, coarser, pruning_log_error,
                              weighted_product_log_error)
from hifuku.precision.bounds import _gamma
from hifuku.substitution import jc69, wag
from tests.likelihood_cases import MODELS as LIKELIHOOD_MODELS
from tests.likelihood_cases import random_case
from tests.wgsl_support import needs_device

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

pytestmark = [needs_device, pytest.mark.skipif(not _CUDA, reason="CUDA required")]

MODELS = {**LIKELIHOOD_MODELS, "wag": (wag, "AA")}


def _bound(tree, aln, model, patterns, kind):
    """Both engines' pruning bounds, the product bound and the CUDA sum."""
    weights = aln.weights.astype(np.float64)
    per = [2 * pruning_log_error(tree.n_leaves, model.n_states, kind, abs(x)) for x in patterns]
    summed = float(np.dot(weights, np.abs(patterns)))
    return (float(np.dot(weights, per))
            + weighted_product_log_error(aln.weights.astype(np.uint32), np.abs(patterns),
                                         WGSL_WORKGROUP_SIZE)
            + _gamma(len(patterns) + 1, UNIT_ROUNDOFF["float64"]) * summed)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n_taxa", [8, 64, 200])
def test_totals_agree_with_the_cuda_engine(tmp_path, name, n_taxa):
    from hifuku.gpu_backend import CudaBackend
    from hifuku.gpu_pruning import _build_P_mat_batch, log_likelihood_gpu
    from hifuku.wgsl.likelihood import PRECISION, log_likelihood, pattern_log_likelihoods
    make, seq_type = MODELS[name]
    model = make()
    tree, aln = random_case(tmp_path, n_taxa, 400, seq_type, seed=n_taxa)
    P = _build_P_mat_batch(tree, model)
    wgsl = log_likelihood(tree, aln, model, p_matrices=P)
    device = log_likelihood_gpu(tree, aln, model)
    kind = coarser(CudaBackend().caps.precision["logL"], PRECISION["logL"])
    patterns = pattern_log_likelihoods(tree, aln, model, p_matrices=P)
    bound = _bound(tree, aln, model, patterns, kind)
    assert abs(wgsl - device) <= bound, (wgsl, device, bound)


def test_long_branches_agree_with_the_cuda_engine(tmp_path):
    from hifuku.gpu_backend import CudaBackend
    from hifuku.gpu_pruning import _build_P_mat_batch, log_likelihood_gpu
    from hifuku.wgsl.likelihood import PRECISION, log_likelihood, pattern_log_likelihoods
    model = jc69()
    tree, aln = random_case(tmp_path, 128, 400, "DNA", seed=3, lengths=(1.0, 5.0))
    P = _build_P_mat_batch(tree, model)
    wgsl = log_likelihood(tree, aln, model, p_matrices=P)
    device = log_likelihood_gpu(tree, aln, model)
    kind = coarser(CudaBackend().caps.precision["logL"], PRECISION["logL"])
    patterns = pattern_log_likelihoods(tree, aln, model, p_matrices=P)
    assert abs(wgsl - device) <= _bound(tree, aln, model, patterns, kind)
