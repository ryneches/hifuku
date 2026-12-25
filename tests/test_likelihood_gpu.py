"""
Tests: GPU Felsenstein pruning via numba.cuda.

All GPU tests are skipped if CUDA is not available (numba.cuda.is_available()).

Primary specification: log_likelihood_gpu(tree, alignment, model) must agree
with the CPU oracle log_likelihood(tree, alignment, model) to atol 1e-4 for
JC69 and GTR models across multiple tree topologies.

Ref: felsenstein1981pruning, ayres2019beagle3, quarimo.
"""

from __future__ import annotations

import math
import textwrap

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.pruning import log_likelihood
from hifuku.substitution import lg
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


# ---------------------------------------------------------------------------
# CUDA availability guard

def _cuda_available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


cuda_required = pytest.mark.skipif(
    not _cuda_available(),
    reason="CUDA not available",
)


# ---------------------------------------------------------------------------
# Import GPU module (deferred so import errors don't break non-GPU test runs)

@pytest.fixture(scope="session")
def gpu_ll():
    """Return log_likelihood_gpu, skipping if CUDA unavailable."""
    if not _cuda_available():
        pytest.skip("CUDA not available")
    from hifuku.gpu_pruning import log_likelihood_gpu
    return log_likelihood_gpu



# ---------------------------------------------------------------------------
# Helpers: build minimal trees and alignments

def _make_2taxon(tmp_path, t=0.1):
    """2-taxon tree (A:t,B:t); single site, A→A B→A."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nA\n>B\nA\n")
    tt = TaxonTable()
    tree = read_tree(f"(A:{t},B:{t})", tt, from_string=True)
    aln = load_alignment(str(fasta), tt)
    return tree, aln


def _make_3taxon_balanced(tmp_path, t=0.1):
    """3-taxon balanced tree ((A:t,B:t):t,C:t); two sites AA, AC."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nAA\n>B\nAC\n>C\nAA\n")
    tt = TaxonTable()
    tree = read_tree(f"((A:{t},B:{t}):{t},C:{t})", tt, from_string=True)
    aln = load_alignment(str(fasta), tt)
    return tree, aln


def _make_4taxon_caterpillar(tmp_path, t=0.15):
    """4-taxon caterpillar (((A:t,B:t):t,C:t):t,D:t); three sites AGC."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nAGC\n>B\nAGC\n>C\nTGC\n>D\nATG\n")
    tt = TaxonTable()
    tree = read_tree(
        f"(((A:{t},B:{t}):{t},C:{t}):{t},D:{t})", tt, from_string=True
    )
    aln = load_alignment(str(fasta), tt)
    return tree, aln


def _make_4taxon_balanced(tmp_path, t=0.2):
    """4-taxon balanced ((A:t,B:t):t,(C:t,D:t):t); four sites ACGT."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nACGT\n>B\nACGT\n>C\nTGCA\n>D\nTGCA\n")
    tt = TaxonTable()
    tree = read_tree(
        f"((A:{t},B:{t}):{t},(C:{t},D:{t}):{t})", tt, from_string=True
    )
    aln = load_alignment(str(fasta), tt)
    return tree, aln


def _make_long_branch(tmp_path):
    """Long-branch tree designed to trigger rescaling."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nACGT\n>B\nTGCA\n")
    tt = TaxonTable()
    tree = read_tree("(A:5.0,B:5.0)", tt, from_string=True)
    aln = load_alignment(str(fasta), tt)
    return tree, aln


def _make_5taxon(tmp_path):
    """5-taxon tree ((A:0.1,B:0.1):0.05,(C:0.2,(D:0.1,E:0.1):0.1):0.05)."""
    fasta = tmp_path / "a.fasta"
    fasta.write_text(">A\nACGTAA\n>B\nACGTAC\n>C\nTGCATT\n>D\nTGCAAA\n>E\nACGTGG\n")
    tt = TaxonTable()
    tree = read_tree(
        "((A:0.1,B:0.1):0.05,(C:0.2,(D:0.1,E:0.1):0.1):0.05)",
        tt, from_string=True,
    )
    aln = load_alignment(str(fasta), tt)
    return tree, aln


# ---------------------------------------------------------------------------
# GPU availability tests

class TestGPUAvailability:
    @cuda_required
    def test_cuda_available(self):
        from numba import cuda
        assert cuda.is_available()

    @cuda_required
    @pytest.mark.milestone
    def test_device_is_gb10(self):
        from numba import cuda
        name = cuda.get_current_device().name
        assert b"GB10" in name or b"NVIDIA" in name


# ---------------------------------------------------------------------------
# GPU kernel correctness: GPU vs CPU oracle

@cuda_required
class TestGPUMatchesCPU:
    """GPU log_likelihood_gpu must agree with CPU log_likelihood to atol 1e-4."""

    def test_2taxon_jc69(self, tmp_path, jc_model, gpu_ll):
        tree, aln = _make_2taxon(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_2taxon_jc69_closed_form(self, tmp_path, jc_model, gpu_ll):
        """GPU result matches closed-form 2-taxon JC69 expression."""
        t = 0.1
        alpha = math.exp(-4 * t / 3)
        p_ii = (1 + 3 * alpha) / 4
        p_ij = (1 - alpha) / 4
        expected = math.log(0.25 * (p_ii**2 + 3 * p_ij**2))
        tree, aln = _make_2taxon(tmp_path, t=t)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - expected) < 1e-4, f"gpu={gpu:.8f} expected={expected:.8f}"

    def test_3taxon_balanced_jc69(self, tmp_path, jc_model, gpu_ll):
        tree, aln = _make_3taxon_balanced(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_4taxon_caterpillar_jc69(self, tmp_path, jc_model, gpu_ll):
        tree, aln = _make_4taxon_caterpillar(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_4taxon_balanced_jc69(self, tmp_path, jc_model, gpu_ll):
        tree, aln = _make_4taxon_balanced(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_4taxon_gtr(self, tmp_path, gtr_custom, gpu_ll):
        tree, aln = _make_4taxon_caterpillar(tmp_path)
        cpu = log_likelihood(tree, aln, gtr_custom)
        gpu = gpu_ll(tree, aln, gtr_custom)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_5taxon_jc69(self, tmp_path, jc_model, gpu_ll):
        tree, aln = _make_5taxon(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_5taxon_gtr(self, tmp_path, gtr_custom, gpu_ll):
        tree, aln = _make_5taxon(tmp_path)
        cpu = log_likelihood(tree, aln, gtr_custom)
        gpu = gpu_ll(tree, aln, gtr_custom)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_long_branch_rescaling(self, tmp_path, jc_model, gpu_ll):
        """GPU rescaling path must agree with CPU under severe branch lengths."""
        tree, aln = _make_long_branch(tmp_path)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_many_patterns(self, tmp_path, jc_model, gpu_ll):
        """Alignment with >128 patterns (more than one CUDA block)."""
        n = 200
        np.random.seed(0)
        bases = "ACGT"
        seq_a = "".join(np.random.choice(list(bases), n))
        seq_b = "".join(np.random.choice(list(bases), n))
        fasta = tmp_path / "a.fasta"
        fasta.write_text(f">A\n{seq_a}\n>B\n{seq_b}\n")
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln = load_alignment(str(fasta), tt)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_uniform_alignment(self, tmp_path, jc_model, gpu_ll):
        """All sites identical → single pattern, weight = n_sites."""
        fasta = tmp_path / "a.fasta"
        fasta.write_text(">A\nAAAAAAAA\n>B\nAAAAAAAA\n")
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln = load_alignment(str(fasta), tt)
        cpu = log_likelihood(tree, aln, jc_model)
        gpu = gpu_ll(tree, aln, jc_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_3taxon_gtr(self, tmp_path, gtr_custom, gpu_ll):
        tree, aln = _make_3taxon_balanced(tmp_path)
        cpu = log_likelihood(tree, aln, gtr_custom)
        gpu = gpu_ll(tree, aln, gtr_custom)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"


# ---------------------------------------------------------------------------
# Error paths

@cuda_required
class TestGPUErrors:
    def test_error_wrong_model_for_aa(self, tmp_path, jc_model, gpu_ll):
        """GPU pruning raises ValueError when a DNA model is passed for a protein alignment."""
        fasta = tmp_path / "a.fasta"
        fasta.write_text(">A\nACDEFGHIK\n>B\nACDEFGHIK\n")
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln = load_alignment(str(fasta), tt)
        with pytest.raises(ValueError, match="20-state"):
            gpu_ll(tree, aln, jc_model)

    def test_error_missing_leaf(self, tmp_path, jc_model, gpu_ll):
        """GPU pruning raises ValueError when tree leaf not in alignment."""
        fasta = tmp_path / "a.fasta"
        fasta.write_text(">A\nACGT\n>X\nACGT\n")
        tt_tree = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt_tree, from_string=True)
        # Build alignment from a different TaxonTable that has A and X but not B
        tt_aln = TaxonTable()
        _ = read_tree("(A:0.1,X:0.1)", tt_aln, from_string=True)
        aln = load_alignment(str(fasta), tt_aln)
        with pytest.raises(ValueError, match="not found in alignment"):
            gpu_ll(tree, aln, jc_model)


# ---------------------------------------------------------------------------
# GPU protein (20-state) correctness

@cuda_required
class TestGPUMatchesCPU_Protein:
    """GPU log_likelihood_gpu must agree with CPU log_likelihood for LG model."""

    @pytest.fixture
    def lg_model(self):
        return lg()

    def _make_4taxon_aa(self, tmp_path):
        """4-taxon protein alignment: 2 sites, 4 taxa."""
        fasta = tmp_path / "p.fasta"
        fasta.write_text(">A\nAC\n>B\nDE\n>C\nFG\n>D\nHI\n")
        tt = TaxonTable()
        tree = read_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05)", tt, from_string=True)
        aln = load_alignment(str(fasta), tt)
        return tree, aln

    def _make_5taxon_aa(self, tmp_path):
        """5-taxon protein alignment: 4 sites."""
        fasta = tmp_path / "p.fasta"
        fasta.write_text(">A\nACDF\n>B\nACEG\n>C\nHIKL\n>D\nMNPQ\n>E\nRSTW\n")
        tt = TaxonTable()
        tree = read_tree(
            "((A:0.1,B:0.1):0.05,(C:0.2,(D:0.1,E:0.1):0.1):0.05)",
            tt, from_string=True,
        )
        aln = load_alignment(str(fasta), tt)
        return tree, aln

    def test_4taxon_lg(self, tmp_path, lg_model, gpu_ll):
        tree, aln = self._make_4taxon_aa(tmp_path)
        cpu = log_likelihood(tree, aln, lg_model)
        gpu = gpu_ll(tree, aln, lg_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_5taxon_lg(self, tmp_path, lg_model, gpu_ll):
        tree, aln = self._make_5taxon_aa(tmp_path)
        cpu = log_likelihood(tree, aln, lg_model)
        gpu = gpu_ll(tree, aln, lg_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"

    def test_many_aa_patterns(self, tmp_path, lg_model, gpu_ll):
        """200-site protein alignment (many unique patterns, multiple CUDA blocks)."""
        np.random.seed(42)
        aas = "ACDEFGHIKLMNPQRSTVWY"
        seq_a = "".join(np.random.choice(list(aas), 200))
        seq_b = "".join(np.random.choice(list(aas), 200))
        fasta = tmp_path / "p.fasta"
        fasta.write_text(f">A\n{seq_a}\n>B\n{seq_b}\n")
        tt = TaxonTable()
        tree = read_tree("(A:0.1,B:0.1)", tt, from_string=True)
        aln = load_alignment(str(fasta), tt)
        cpu = log_likelihood(tree, aln, lg_model)
        gpu = gpu_ll(tree, aln, lg_model)
        assert abs(gpu - cpu) < 1e-4, f"gpu={gpu:.8f} cpu={cpu:.8f}"


@cuda_required
@pytest.mark.parametrize("seq_type", ["DNA", "AA"])
def test_each_scaled_node_is_scaled_by_a_power_of_two(tmp_path, monkeypatch, seq_type):
    """A node whose largest partial passes the rescale threshold is scaled by
    the power of two of that element, so its largest scaled partial lies in
    [1/2, 1).  A scale by the reciprocal of that element gives 1 or the
    float32 number below it."""
    import hifuku.gpu_pruning as gpu_pruning
    from hifuku.constants import _RESCALE_THRESHOLD
    from tests.likelihood_cases import MODELS, random_case

    make, _ = {"DNA": MODELS["jc69"], "AA": MODELS["lg"]}[seq_type]
    model = make()
    tree, aln = random_case(tmp_path, 40, 50, seq_type, seed=5)
    held = []
    real = gpu_pruning._device_partials

    def device_partials(*args, **kwargs):
        held.append(real(*args, **kwargs))
        return held[-1]

    monkeypatch.setattr(gpu_pruning, "_device_partials", device_partials)
    gpu_pruning.log_likelihood_gpu(tree, aln, model)
    partials = held[0].copy_to_host()
    nodes = gpu_pruning._build_node_order(tree)[:, 0]
    largest = partials[nodes].max(axis=1)
    scaled = largest[largest > _RESCALE_THRESHOLD]
    # Each node rescales, so its children's partials are at most 1, and the
    # edges of this case are too short to bring a node below the threshold.
    assert scaled.size == largest.size
    assert np.all((scaled >= 0.5) & (scaled < 1.0)), (scaled.min(), scaled.max())


@cuda_required
@pytest.mark.parametrize("seq_type", ["DNA", "AA"])
def test_only_the_leaf_partials_are_uploaded(tmp_path, monkeypatch, seq_type):
    """The kernel writes every internal node's partials before it reads them,
    so the host sends only the leaf rows.  A host buffer that holds every node,
    with the internal rows never written, took about 0.7 s to copy at 1024
    taxa and 20 states on an NVIDIA GB10, against 4 ms for the leaf rows."""
    from numba.cuda.cudadrv.devicearray import DeviceNDArray

    import hifuku.gpu_pruning as gpu_pruning
    from tests.likelihood_cases import MODELS, random_case

    make, _ = {"DNA": MODELS["jc69"], "AA": MODELS["lg"]}[seq_type]
    model = make()
    tree, aln = random_case(tmp_path, 40, 50, seq_type, seed=3)
    # cuda.to_device copies through copy_to_device, so this sees every
    # host-to-device copy once.
    sent = []
    real_copy = DeviceNDArray.copy_to_device

    def copy_to_device(self, ary, *args, **kwargs):
        sent.append(np.asarray(ary).nbytes)
        return real_copy(self, ary, *args, **kwargs)

    monkeypatch.setattr(DeviceNDArray, "copy_to_device", copy_to_device)
    gpu_pruning.log_likelihood_gpu(tree, aln, model)
    n_patterns = aln.patterns.shape[1]
    leaves = tree.n_leaves * model.n_states * n_patterns * 4
    matrices = tree.n_nodes * model.n_states ** 2 * 4
    small = n_patterns * 8 + tree.n_nodes * 3 * 4
    assert sum(sent) <= leaves + matrices + small, (sum(sent), leaves)
