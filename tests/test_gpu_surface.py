"""
Tests for GPU 2D metadynamics surface: _precompute_triangle_arrays,
_run_surface_gpu, and run_surface device dispatch.

Strategy (gate D):
  Because the GPU uses xorshift128+ and the CPU uses NumPy's PCG-64,
  step-by-step trajectory agreement is not expected.  Tests instead verify:
    - Geometry: _precompute_triangle_arrays recovers the same A_inv / Mbary_inv
      as numpy.linalg.inv; combined with barycentric() gives identical X.
    - Shapes and dtypes: all output arrays have the correct shape and dtype.
    - Statistical validity: logL is finite, z_residual >= 0, v_now >= 0 for
      non-negative-weighted surfaces, and chains actually move in (lambda1, lambda2).
    - Initial state: GPU initial logL matches CPU Felsenstein on the same tree.
    - Surface accumulation: bias surface total weight increases with w > 0 deposits.
    - Dispatch: run_surface(device='cuda') calls _run_surface_gpu; invalid device
      raises ValueError.

TestPrecomputeTriangleArrays: geometry only, no CUDA required.
TestRunSurfaceGPU*:            CUDA required; skipped if unavailable.
TestRunSurfaceDispatch:        dispatch guard only, no CUDA required.
"""
from __future__ import annotations

import math
import textwrap

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle, barycentric, validate_anchors
from hifuku.constants import DEFAULT_N_PARTICLES
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.substitution import jc69
from hifuku.surface import (
    LikelihoodSurface,
    _precompute_triangle_arrays,
    _run_surface_cpu,
    _run_surface_gpu,
    _set_glidx,
    probe_and_seed,
    run_surface,
)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree


# ---------------------------------------------------------------------------
# Helpers

def _cuda_available() -> bool:
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


cuda_required = pytest.mark.skipif(
    not _cuda_available(), reason="CUDA not available"
)


_GENE1 = textwrap.dedent("""\
    >A
    AAAAAAAAAAAAAAAAACGT
    >B
    AAAAAAAAAAAAAAAAAAGT
    >C
    GGGGGGGGGGAAAAAAACGT
    >D
    GGGGGGGGGGAAAAAAAAGT
""")

_GENE2 = textwrap.dedent("""\
    >A
    AAAAAAAAAAAAAAAAACGT
    >B
    GGGGGGGGGGAAAAAAACGT
    >C
    AAAAAAAAAAAAAAAAAAGT
    >D
    GGGGGGGGGGAAAAAAAAGT
""")

_GENE3 = textwrap.dedent("""\
    >A
    AAAAAAAAAAAAAAAAACGT
    >B
    GGGGGGGGGGAAAAAAACGT
    >C
    GGGGGGGGGGAAAAAAAAGT
    >D
    AAAAAAAAAAAAAAAAAAGT
""")


def _build_tree(newick: str, tt: TaxonTable) -> HifukuTree:
    """Build a HifukuTree, register leaves, and set global_leaf_indices."""
    tree = read_tree(newick, TaxonTable(), from_string=True)
    for lbl in tree.leaf_labels:
        tt.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = tt.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


@pytest.fixture(scope="module")
def three_gene_setup(tmp_path_factory):
    """
    Anchor trees, alignments, triangle, and taxon table for all GPU tests.

    Three genes with distinct closest-pair topologies (AB, AC, AD).
    Branch lengths chosen so B_frac >= B_FRAC_THRESHOLD for all anchor pairs.
    """
    tmp = tmp_path_factory.mktemp("gpu_surface_data")
    (tmp / "g1.fasta").write_text(_GENE1)
    (tmp / "g2.fasta").write_text(_GENE2)
    (tmp / "g3.fasta").write_text(_GENE3)

    tt = TaxonTable()
    for lbl in ("A", "B", "C", "D"):
        tt.require(lbl)

    aln1 = load_alignment(tmp / "g1.fasta", tt)
    aln2 = load_alignment(tmp / "g2.fasta", tt)
    aln3 = load_alignment(tmp / "g3.fasta", tt)
    model = jc69()

    # leaf=0.1, internal=0.05 → B_frac ≈ 0.889 >> threshold 0.35
    r1 = _build_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt)
    r2 = _build_tree("((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);", tt)
    r3 = _build_tree("((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);", tt)

    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                              dist=dist, qual=qual)

    return dict(
        tt=tt,
        aln1=aln1, aln2=aln2, aln3=aln3,
        model=model,
        r1=r1, r2=r2, r3=r3,
        triangle=triangle,
    )


def _make_flat_surface(triangle: AnchorTriangle, n_max: int = 16) -> KernelParticleSurface:
    """
    KernelParticleSurface seeded uniformly across the barycentric chart with
    all-zero weights.

    Evaluates to V=0 everywhere (weights are 0), so the MH criterion reduces
    to pure Felsenstein and chain trajectories are well-defined even with no
    probe.  Particles are spread across [0,1]x[0,1] so that deposits from
    chains starting at any anchor vertex land within h of at least one particle.
    """
    rng = np.random.default_rng(0)
    positions = rng.uniform(0.0, 1.0, size=(n_max, 2)).astype(np.float64)
    return KernelParticleSurface(positions, h=0.5)


# ---------------------------------------------------------------------------
# TestPrecomputeTriangleArrays — geometry only, no CUDA required

class TestPrecomputeTriangleArrays:
    """
    _precompute_triangle_arrays must return the row-major inverse matrices that,
    when applied step-by-step in the GPU device function, reproduce the same
    in-plane position X as the CPU barycentric() reference.
    """

    def test_A_inv_matches_linalg_inv(self, three_gene_setup):
        tri = three_gene_setup["triangle"]
        P1, P2, P3 = tri.P1, tri.P2, tri.P3
        A_mat = 2.0 * np.array([P2 - P1, P3 - P1])
        expected = np.linalg.inv(A_mat).ravel()
        A_inv, _, _, _ = _precompute_triangle_arrays(tri)
        assert np.allclose(A_inv, expected, atol=1e-14)

    def test_Mbary_inv_matches_linalg_inv(self, three_gene_setup):
        tri = three_gene_setup["triangle"]
        P1, P2, P3 = tri.P1, tri.P2, tri.P3
        M_bary = np.column_stack([P1 - P3, P2 - P3])
        expected = np.linalg.inv(M_bary).ravel()
        _, Mbary_inv, _, _ = _precompute_triangle_arrays(tri)
        assert np.allclose(Mbary_inv, expected, atol=1e-14)

    def test_rhs_off_correct(self, three_gene_setup):
        tri = three_gene_setup["triangle"]
        P1, P2, P3 = tri.P1, tri.P2, tri.P3
        expected = np.array([
            float(np.dot(P2, P2) - np.dot(P1, P1)),
            float(np.dot(P3, P3) - np.dot(P1, P1)),
        ])
        _, _, rhs_off, _ = _precompute_triangle_arrays(tri)
        assert np.allclose(rhs_off, expected, atol=1e-14)

    def test_P3_matches_triangle_P3(self, three_gene_setup):
        tri = three_gene_setup["triangle"]
        _, _, _, P3_arr = _precompute_triangle_arrays(tri)
        assert np.allclose(P3_arr, tri.P3, atol=1e-14)

    def test_round_trip_matches_cpu_barycentric(self, three_gene_setup):
        """
        Manually applying A_inv and Mbary_inv must give the same (lambda1, lambda2)
        as the CPU barycentric() reference for a range of (s1, s2, s3) inputs.
        """
        tri = three_gene_setup["triangle"]
        A_inv_flat, Mbary_inv_flat, rhs_off, P3_arr = _precompute_triangle_arrays(tri)
        A_inv = A_inv_flat.reshape(2, 2)
        Mbary_inv = Mbary_inv_flat.reshape(2, 2)

        rng = np.random.default_rng(99)
        for _ in range(10):
            s1, s2, s3 = rng.uniform(0.05, 0.5, size=3)
            # CPU reference
            lam_cpu, z_cpu = barycentric(s1, s2, s3, tri)

            # GPU device math (host-side equivalent)
            rhs = rhs_off - np.array([s2**2 - s1**2, s3**2 - s1**2])
            X = A_inv @ rhs
            lam12_gpu = Mbary_inv @ (X - P3_arr)
            c = X @ X - s1**2
            z_gpu = math.sqrt(max(0.0, -c))

            assert np.allclose(lam12_gpu, lam_cpu[:2], atol=1e-12), (
                f"lambda mismatch: cpu={lam_cpu[:2]}, gpu={lam12_gpu}"
            )
            assert abs(z_gpu - z_cpu) < 1e-12, (
                f"z mismatch: cpu={z_cpu}, gpu={z_gpu}"
            )

    def test_A_inv_is_float64(self, three_gene_setup):
        A_inv, _, _, _ = _precompute_triangle_arrays(three_gene_setup["triangle"])
        assert A_inv.dtype == np.float64

    def test_Mbary_inv_is_float64(self, three_gene_setup):
        _, Mbary_inv, _, _ = _precompute_triangle_arrays(three_gene_setup["triangle"])
        assert Mbary_inv.dtype == np.float64


# ---------------------------------------------------------------------------
# TestRunSurfaceGPUShapes — output array shapes and dtypes

@cuda_required
class TestRunSurfaceGPUShapes:
    def _run(self, three_gene_setup, n_chains=2, n_rounds=2, K=3, w=0.0):
        setup = three_gene_setup
        surface = _make_flat_surface(setup["triangle"])
        return _run_surface_gpu(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"],
            surface=surface,
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=n_chains, n_rounds=n_rounds, steps_per_round=K,
            seed=42, kT=1.0, delta_T=4.0, w=w,
        )

    def test_lambda1_shape(self, three_gene_setup):
        n_chains, n_rounds, K = 2, 2, 3
        result = self._run(three_gene_setup, n_chains=n_chains, n_rounds=n_rounds, K=K)
        assert result.lambda1.shape == (n_chains * n_rounds * K,)

    def test_lambda2_shape(self, three_gene_setup):
        n_chains, n_rounds, K = 2, 2, 3
        result = self._run(three_gene_setup, n_chains=n_chains, n_rounds=n_rounds, K=K)
        assert result.lambda2.shape == (n_chains * n_rounds * K,)

    def test_z_residual_shape(self, three_gene_setup):
        result = self._run(three_gene_setup, n_chains=2, n_rounds=2, K=3)
        assert result.z_residual.shape == (2 * 2 * 3,)

    def test_v_now_shape(self, three_gene_setup):
        result = self._run(three_gene_setup, n_chains=2, n_rounds=2, K=3)
        assert result.v_now.shape == (2 * 2 * 3,)

    def test_logL_shape(self, three_gene_setup):
        result = self._run(three_gene_setup, n_chains=2, n_rounds=2, K=3)
        assert result.logL.shape == (2 * 2 * 3,)

    def test_accepted_shape_and_dtype(self, three_gene_setup):
        result = self._run(three_gene_setup, n_chains=2, n_rounds=2, K=3)
        assert result.accepted.shape == (2 * 2 * 3,)
        assert result.accepted.dtype == bool

    def test_chain_id_shape(self, three_gene_setup):
        result = self._run(three_gene_setup, n_chains=2, n_rounds=2, K=3)
        assert result.chain_id.shape == (2 * 2 * 3,)

    def test_bias_round_positions_shape(self, three_gene_setup):
        n_rounds, N_max = 2, 16
        result = self._run(three_gene_setup, n_rounds=n_rounds)
        assert result.bias_round_positions.shape == (n_rounds + 1, N_max, 2)

    def test_bias_round_weights_shape(self, three_gene_setup):
        n_rounds, N_max = 2, 16
        result = self._run(three_gene_setup, n_rounds=n_rounds)
        assert result.bias_round_weights.shape == (n_rounds + 1, N_max)

    def test_metadata_fields(self, three_gene_setup):
        n_chains, n_rounds, K = 3, 2, 5
        result = self._run(three_gene_setup, n_chains=n_chains, n_rounds=n_rounds, K=K)
        assert result.n_chains == n_chains
        assert result.n_rounds == n_rounds
        assert result.steps_per_round == K
        assert result.h == pytest.approx(0.5)

    def test_n_samples_property(self, three_gene_setup):
        n_chains, n_rounds, K = 2, 3, 4
        result = self._run(three_gene_setup, n_chains=n_chains, n_rounds=n_rounds, K=K)
        assert result.n_samples == n_chains * n_rounds * K


# ---------------------------------------------------------------------------
# TestRunSurfaceGPUNumerics — statistical validity

@cuda_required
class TestRunSurfaceGPUNumerics:
    def _run(self, three_gene_setup, n_chains=2, n_rounds=3, K=5,
             w=0.0, delta_T=4.0):
        setup = three_gene_setup
        surface = _make_flat_surface(setup["triangle"])
        return _run_surface_gpu(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"],
            surface=surface,
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=n_chains, n_rounds=n_rounds, steps_per_round=K,
            seed=7, kT=1.0, delta_T=delta_T, w=w,
        )

    def test_logL_all_finite(self, three_gene_setup):
        result = self._run(three_gene_setup)
        assert np.all(np.isfinite(result.logL))

    def test_z_residual_nonneg(self, three_gene_setup):
        result = self._run(three_gene_setup)
        assert np.all(result.z_residual >= 0.0)

    def test_v_now_zero_on_flat_surface(self, three_gene_setup):
        """Flat surface (all weights 0) must give V = 0 at every step."""
        result = self._run(three_gene_setup, w=0.0)
        assert np.allclose(result.v_now, 0.0, atol=1e-12)

    def test_chains_explore_lambda_space(self, three_gene_setup):
        """Chains must move away from the starting position (not frozen)."""
        result = self._run(three_gene_setup, n_chains=4, n_rounds=5, K=10)
        lam1_range = result.lambda1.max() - result.lambda1.min()
        lam2_range = result.lambda2.max() - result.lambda2.min()
        assert lam1_range > 1e-6 or lam2_range > 1e-6, (
            "All (lambda1, lambda2) values are identical; chains appear frozen"
        )

    def test_some_steps_accepted(self, three_gene_setup):
        """At least some proposals must be accepted."""
        result = self._run(three_gene_setup, n_chains=4, n_rounds=5, K=10)
        assert result.accepted.any()

    def test_some_steps_rejected(self, three_gene_setup):
        """Not all proposals should be accepted (typical MH behavior)."""
        result = self._run(three_gene_setup, n_chains=4, n_rounds=5, K=10)
        assert not result.accepted.all()

    def test_logL_range_plausible(self, three_gene_setup):
        """
        logL must never drop more than 40 nats below the initial value.
        A drop > 40 would indicate broken rollback or a reversed MH sign.
        """
        from hifuku.pruning import log_likelihood as cpu_ll
        setup = three_gene_setup
        initial_ll = float(cpu_ll(setup["r1"], setup["aln1"], setup["model"]))
        result = self._run(three_gene_setup, n_chains=4, n_rounds=5, K=10)
        assert result.logL.min() > initial_ll - 40.0, (
            f"logL dropped to {result.logL.min():.2f}; initial={initial_ll:.2f}"
        )

    def test_initial_logL_matches_cpu_felsenstein(self, three_gene_setup):
        """
        ChainTrees2D initial logL (set by init_chain_trees_2d) must equal the
        CPU Felsenstein log-likelihood on the same tree and alignment.
        """
        from numba import cuda
        from hifuku.chain_tree import init_chain_trees_2d
        from hifuku.pruning import log_likelihood as cpu_ll
        setup = three_gene_setup
        start_tree = setup["r1"]
        _set_glidx(start_tree, setup["tt"])
        ct = init_chain_trees_2d(
            [start_tree] * 2,
            anchor_ref1=setup["r1"],
            anchor_ref2=setup["r2"],
            anchor_ref3=setup["r3"],
            global_seed=0,
            alignment=setup["aln1"],
            model=setup["model"],
        )
        gpu_ll = ct.log_L.copy_to_host()
        cpu_logL = float(cpu_ll(start_tree, setup["aln1"], setup["model"]))
        for m in range(2):
            assert abs(float(gpu_ll[m]) - cpu_logL) < 1e-4, (
                f"Chain {m}: GPU logL={gpu_ll[m]:.6f}, CPU={cpu_logL:.6f}"
            )

    def test_bias_surface_weights_increase_with_deposits(self, three_gene_setup):
        """With w > 0, total surface weight must be positive after deposits."""
        setup = three_gene_setup
        surface = _make_flat_surface(setup["triangle"])
        result = _run_surface_gpu(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"],
            surface=surface,
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=2, n_rounds=3, steps_per_round=5,
            seed=1, kT=1.0, delta_T=4.0, w=1.0,
        )
        # Deposits live on device; the host surface object is not updated.
        # Check the final bias snapshot from the returned LikelihoodSurface.
        final_total = float(result.bias_round_weights[-1].sum())
        assert final_total > 0.0, (
            f"Surface total weight did not increase after deposits: {final_total}"
        )

    def test_chain_id_values_in_range(self, three_gene_setup):
        """chain_id values must be in [0, n_chains)."""
        n_chains = 3
        result = self._run(three_gene_setup, n_chains=n_chains)
        assert result.chain_id.min() >= 0
        assert result.chain_id.max() < n_chains

    def test_bias_round_weights_nonneg(self, three_gene_setup):
        """All bias surface snapshot weights must be non-negative."""
        result = self._run(three_gene_setup, w=1.0, n_rounds=2, K=3)
        assert np.all(result.bias_round_weights >= 0.0)


# ---------------------------------------------------------------------------
# TestRunSurfaceGPUAutoHalt — in-loop map-fidelity gate and auto-halt

class _AlwaysConverge:
    def __init__(self, *a, **k):
        pass

    def add_round(self, *a):
        pass

    def check(self):
        return (True, 1.0, 1.0)


@cuda_required
class TestRunSurfaceGPUAutoHalt:
    def _run(self, three_gene_setup, n_chains=2, n_rounds=6, K=2,
             force_full_run=False):
        setup = three_gene_setup
        surface = _make_flat_surface(setup["triangle"])
        return _run_surface_gpu(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"],
            surface=surface,
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=n_chains, n_rounds=n_rounds, steps_per_round=K,
            seed=42, kT=1.0, delta_T=4.0, w=1.0,
            force_full_run=force_full_run,
        )

    def test_auto_halt_truncates_on_convergence(self, three_gene_setup, monkeypatch):
        import hifuku.convergence2d as c2d
        monkeypatch.setattr(c2d, "ConvergenceMonitor", _AlwaysConverge)
        result = self._run(three_gene_setup, n_chains=2, n_rounds=6, K=2)
        assert result.converged
        assert result.halt_round == 0             # first round already converged
        assert result.n_rounds == 1               # halted after one round
        assert result.n_samples == 2 * 1 * 2      # arrays truncated
        assert result.bias_round_positions.shape[0] == 2   # rounds_run + 1
        assert result.bias_round_weights.shape[0] == 2
        assert len(result.interior_trace) == 1

    def test_force_full_run_disables_halt(self, three_gene_setup, monkeypatch):
        import hifuku.convergence2d as c2d
        monkeypatch.setattr(c2d, "ConvergenceMonitor", _AlwaysConverge)
        result = self._run(
            three_gene_setup, n_chains=2, n_rounds=4, K=2, force_full_run=True
        )
        assert result.n_rounds == 4               # ran the full request
        assert result.halt_round == -1
        assert result.n_samples == 2 * 4 * 2

    def test_trace_populated_without_convergence(self, three_gene_setup):
        # A real monitor that does not converge on a short run still fills the
        # traces (nan until two windows exist) and leaves the run un-halted.
        result = self._run(three_gene_setup, n_chains=2, n_rounds=3, K=3)
        assert result.n_rounds == 3
        assert result.halt_round == -1
        assert not result.converged
        assert len(result.interior_trace) == 3
        assert len(result.footprint_trace) == 3


# ---------------------------------------------------------------------------
# TestRunSurfaceDispatch — device dispatch

class TestRunSurfaceDispatch:
    def test_invalid_device_raises(self, three_gene_setup, tmp_path):
        """run_surface with an unrecognized device name must raise ValueError."""
        setup = three_gene_setup
        with pytest.raises(ValueError, match="device"):
            run_surface(
                r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
                alignments=[setup["aln1"]],
                models=[setup["model"]],
                start_trees=[setup["r1"]],
                triangle=setup["triangle"],
                taxon_table=setup["tt"],
                n_rounds=1, steps_per_round=1, n_probe=5,
                device="tpu",
            )

    @cuda_required
    def test_cuda_dispatch_returns_list(self, three_gene_setup):
        """run_surface(device='cuda') must return a list of LikelihoodSurface."""
        setup = three_gene_setup
        surfaces, probe = run_surface(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignments=[setup["aln1"], setup["aln2"]],
            models=[setup["model"], setup["model"]],
            start_trees=[setup["r1"], setup["r2"]],
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=2, n_rounds=2, steps_per_round=3, n_probe=10,
            n_max=16, seed=5, device="cuda",
        )
        assert len(surfaces) == 2
        for s in surfaces:
            assert isinstance(s, LikelihoodSurface)
            assert s.n_samples == 2 * 2 * 3


# ---------------------------------------------------------------------------
# TestGPUCPUParity — statistical behavior parity

@cuda_required
class TestGPUCPUParity:
    def test_coverage_comparable(self, three_gene_setup):
        setup = three_gene_setup
        common = dict(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"], triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=4, n_rounds=8, steps_per_round=5,
            seed=7, kT=1.0, delta_T=4.0, w=0.0,
        )
        gpu = _run_surface_gpu(surface=_make_flat_surface(setup["triangle"]), **common)
        cpu = _run_surface_cpu(surface=_make_flat_surface(setup["triangle"]), **common)

        def _coverage(s):
            return float(np.hypot(np.std(s.lambda1), np.std(s.lambda2)))

        gpu_cov, cpu_cov = _coverage(gpu), _coverage(cpu)
        assert gpu_cov > 0.01 and cpu_cov > 0.01          # both explore the chart
        assert 0.15 < gpu_cov / cpu_cov < 6.5             # comparable within a broad factor

    # --- Full-loop parity ---

    def _run_pair(self, setup, **kw):
        common = dict(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignment=setup["aln1"], model=setup["model"],
            start_tree=setup["r1"], triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=4, n_rounds=10, steps_per_round=6,
            seed=11, kT=1.0, delta_T=4.0, w=1.0,
        )
        common.update(kw)
        gpu = _run_surface_gpu(surface=_make_flat_surface(setup["triangle"], n_max=32), **common)
        cpu = _run_surface_cpu(surface=_make_flat_surface(setup["triangle"], n_max=32), **common)
        return gpu, cpu

    def test_summit_agrees(self, three_gene_setup):
        gpu, cpu = self._run_pair(three_gene_setup)
        rng = (max(gpu.logL.max(), cpu.logL.max())
               - min(gpu.logL.min(), cpu.logL.min()))
        # Both explore from the same anchor and reach a comparable summit.
        assert abs(float(gpu.logL.max()) - float(cpu.logL.max())) < 0.2 * rng + 5.0

    def test_convergence_verdict_agrees(self, three_gene_setup):
        from hifuku.convergence2d import map_fidelity
        gpu, cpu = self._run_pair(three_gene_setup)
        assert map_fidelity(gpu)["converged"] == map_fidelity(cpu)["converged"]

    def test_elevation_topography_agrees(self, three_gene_setup):
        from scipy.stats import binned_statistic_2d, spearmanr
        gpu, cpu = self._run_pair(three_gene_setup)
        lo = min(gpu.lambda1.min(), cpu.lambda1.min(),
                 gpu.lambda2.min(), cpu.lambda2.min()) - 0.05
        hi = max(gpu.lambda1.max(), cpu.lambda1.max(),
                 gpu.lambda2.max(), cpu.lambda2.max()) + 0.05
        edges = np.linspace(lo, hi, 13)

        def _fields(s):
            cnt, _, _, _ = binned_statistic_2d(
                s.lambda1, s.lambda2, None, "count", bins=[edges, edges])
            mx, _, _, _ = binned_statistic_2d(
                s.lambda1, s.lambda2, s.logL, "max", bins=[edges, edges])
            return cnt, mx

        cg, mg = _fields(gpu)
        cc, mc = _fields(cpu)
        both = (cg >= 4) & (cc >= 4)
        assert int(both.sum()) >= 4            # enough co-sampled cells
        rho, _ = spearmanr(mg[both], mc[both])
        assert rho > 0.3                        # the topography ranks agree

    def test_planar_fidelity_agrees(self, three_gene_setup):
        gpu, cpu = self._run_pair(three_gene_setup)
        # z is a nonnegative residual; both runs project onto the same plane.
        assert abs(float(np.mean(gpu.z_residual)) - float(np.mean(cpu.z_residual))) < 0.5
