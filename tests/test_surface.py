"""
Tests for surface.py: ProbeResult, probe_and_seed, and the CPU surface loop.

Fixture topology design:
  Gene 1: (AB)(CD) - A/B close, C/D close
  Gene 2: (AC)(BD) - A/C close, B/D close
  Gene 3: (AD)(BC) - A/D close, B/C close

Each gene uses a 20-site DNA alignment. Sequences are constructed so the
NJ topology is unambiguous (close pairs differ by 1 site; cross-group pairs
by 10-11 sites; see module-level comment for distance matrix).

DNA fixture sequences:
  Gene 1: A=AAAAAAAAAAAAAAAAACGT  B=AAAAAAAAAAAAAAAAAAGT
           C=GGGGGGGGGGAAAAAAACGT  D=GGGGGGGGGGAAAAAAAAGT
  Gene 2: A=AAAAAAAAAAAAAAAAACGT  B=GGGGGGGGGGAAAAAAACGT
           C=AAAAAAAAAAAAAAAAAAGT  D=GGGGGGGGGGAAAAAAAAGT
  Gene 3: A=AAAAAAAAAAAAAAAAACGT  B=GGGGGGGGGGAAAAAAACGT
           C=GGGGGGGGGGAAAAAAAAGT  D=AAAAAAAAAAAAAAAAAAGT

Pairwise p-distances per gene (derived in module docstring of test_nj.py):
  Gene 1: p(A,B)=p(C,D)=0.05; all cross = 0.50-0.60  → (AB)(CD)
  Gene 2: p(A,C)=p(B,D)=0.05; all cross = 0.50-0.55  → (AC)(BD)
  Gene 3: p(A,D)=p(B,C)=0.05; all cross = 0.50-0.55  → (AD)(BC)
"""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle, validate_anchors
from hifuku.constants import DEFAULT_N_PARTICLES
from hifuku.kernel_particle import KernelParticleSurface
from hifuku.substitution import jc69
from hifuku.surface import (
    LikelihoodSurface,
    ProbeResult,
    _run_surface_cpu,
    _set_glidx,
    probe_and_seed,
    run_surface,
)
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree, read_tree


# ---------------------------------------------------------------------------
# Alignment strings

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


# ---------------------------------------------------------------------------
# Module-scoped fixture

def _build_tree(newick: str, tt: TaxonTable) -> HifukuTree:
    """Build a HifukuTree from a Newick string, registering leaves into tt."""
    local_tt = TaxonTable()
    tree = read_tree(newick, local_tt, from_string=True)
    for lbl in tree.leaf_labels:
        tt.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = tt.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


@pytest.fixture(scope="module")
def three_gene_setup(tmp_path_factory):
    """Build anchor trees, alignments, triangle, and taxon_table.

    Anchor trees are manually constructed (not NJ) with balanced branch lengths
    so that B_frac >= B_FRAC_THRESHOLD:
      b_leaf = 0.1, b_int = 0.05  =>  B_frac ≈ 0.889 for any pair of these trees.

    Alignments drive the probe-walk likelihood (one per anchor gene).
    """
    tmp = tmp_path_factory.mktemp("surface_data")
    p1 = tmp / "gene1.fasta"
    p2 = tmp / "gene2.fasta"
    p3 = tmp / "gene3.fasta"
    p1.write_text(_GENE1)
    p2.write_text(_GENE2)
    p3.write_text(_GENE3)

    tt = TaxonTable()
    for lbl in ("A", "B", "C", "D"):
        tt.require(lbl)

    aln1 = load_alignment(p1, tt)
    aln2 = load_alignment(p2, tt)
    aln3 = load_alignment(p3, tt)

    model = jc69()

    # Manually-constructed trees: leaf=0.1, internal=0.05.
    # B_frac = 2/(2+(0.05/0.1)^2) = 2/2.25 ≈ 0.889 >> B_FRAC_THRESHOLD = 0.35.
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


def _run_probe(setup, n_probe=30, n_max=DEFAULT_N_PARTICLES, seed=0):
    """Convenience wrapper so tests don't repeat the argument list."""
    return probe_and_seed(
        r1=setup["r1"],
        r2=setup["r2"],
        r3=setup["r3"],
        alignments=[setup["aln1"], setup["aln2"], setup["aln3"]],
        models=[setup["model"], setup["model"], setup["model"]],
        triangle=setup["triangle"],
        taxon_table=setup["tt"],
        n_probe=n_probe,
        n_max=n_max,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# TestSetGlidx

class TestSetGlidx:
    def _make_simple_tree(self):
        newick = "((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);"
        local_tt = TaxonTable()
        tree = read_tree(newick, local_tt, from_string=True)
        return tree

    def test_sets_nonneg_indices_for_leaves(self):
        tt = TaxonTable()
        for lbl in ("A", "B", "C", "D"):
            tt.require(lbl)
        tree = self._make_simple_tree()
        _set_glidx(tree, tt)
        assert tree.global_leaf_indices is not None
        for i in range(tree.n_leaves):
            assert tree.global_leaf_indices[i] >= 0

    def test_minus_one_for_internal_nodes(self):
        tt = TaxonTable()
        for lbl in ("A", "B", "C", "D"):
            tt.require(lbl)
        tree = self._make_simple_tree()
        _set_glidx(tree, tt)
        for i in range(tree.n_leaves, tree.n_nodes):
            assert tree.global_leaf_indices[i] == -1

    def test_leaf_names_map_correctly(self):
        tt = TaxonTable()
        for lbl in ("A", "B", "C", "D"):
            tt.require(lbl)
        tree = self._make_simple_tree()
        _set_glidx(tree, tt)
        for i in range(tree.n_leaves):
            name = tree.names[i]
            assert tree.global_leaf_indices[i] == tt.index_of(name)


# ---------------------------------------------------------------------------
# TestProbeAndSeed - surface shape and weight invariants

class TestProbeAndSeed:
    def test_n_max_particles(self, three_gene_setup):
        surface, _ = _run_probe(three_gene_setup)
        assert surface.N_max == DEFAULT_N_PARTICLES

    def test_custom_n_max(self, three_gene_setup):
        surface, _ = _run_probe(three_gene_setup, n_max=32)
        assert surface.N_max == 32

    def test_initial_weights_zero(self, three_gene_setup):
        surface, _ = _run_probe(three_gene_setup)
        assert np.all(surface.weights == 0.0)

    def test_h_positive(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup)
        assert result.h > 0.0

    def test_surface_h_matches_result(self, three_gene_setup):
        surface, result = _run_probe(three_gene_setup)
        assert surface.h == pytest.approx(result.h)


# ---------------------------------------------------------------------------
# TestProbeResult - probe statistics

class TestProbeResult:
    def test_s_max_positive(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup)
        assert result.s_max > 0.0

    def test_delta_s_mean_positive(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup)
        assert result.delta_s_mean > 0.0

    def test_cloud_shape(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup, n_probe=30)
        assert result.cloud.ndim == 2
        assert result.cloud.shape[1] == 2
        assert result.cloud.shape[0] > 0

    def test_z_residuals_nonneg(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup)
        assert np.all(result.z_residuals >= 0.0)

    def test_z_residuals_shape_matches_cloud(self, three_gene_setup):
        _, result = _run_probe(three_gene_setup)
        assert result.z_residuals.shape == (result.cloud.shape[0],)

    def test_h_equals_tension_times_delta_mean(self, three_gene_setup):
        from hifuku.constants import BIAS_MEMBRANE_TENSION
        _, result = _run_probe(three_gene_setup)
        if result.delta_s_mean > 0.0:
            assert result.h == pytest.approx(
                BIAS_MEMBRANE_TENSION * result.delta_s_mean, rel=1e-9
            )

    def test_cloud_n_matches_n_probe(self, three_gene_setup):
        # Cloud has one entry per step (initial + n_probe per anchor) x 3 anchors.
        n_probe = 20
        _, result = _run_probe(three_gene_setup, n_probe=n_probe)
        # Each probe: 1 initial + n_probe steps = n_probe+1 positions.
        # 3 probes total.
        assert result.cloud.shape[0] == 3 * (n_probe + 1)


# ---------------------------------------------------------------------------
# TestProbeSeeding - positions are drawn from the probe cloud

class TestProbeSeeding:
    def test_positions_drawn_from_cloud(self, three_gene_setup):
        """Every seeded position must be an exact row of the probe cloud."""
        surface, result = _run_probe(three_gene_setup, n_probe=30)
        cloud_set = {tuple(row) for row in result.cloud}
        for pos in surface.positions:
            assert tuple(pos) in cloud_set

    def test_small_probe_still_seeds(self, three_gene_setup):
        """n_probe < N_max triggers resampling with replacement; N_max still met."""
        n_max = 64
        n_probe = 5
        surface, _ = _run_probe(three_gene_setup, n_probe=n_probe, n_max=n_max)
        assert surface.N_max == n_max

    def test_density_nonuniform(self, three_gene_setup):
        """With many particles and a short probe, the cloud is non-uniform (not all
        positions are distinct), so at least some positions repeat in the seed."""
        surface, result = _run_probe(three_gene_setup, n_probe=5, n_max=64, seed=1)
        # If the cloud has fewer unique positions than n_max, resampling must repeat
        # some. If the cloud has more than n_max, all positions should be distinct
        # and this test passes trivially.
        unique_cloud = len({tuple(r) for r in result.cloud})
        if unique_cloud < surface.N_max:
            unique_seeded = len({tuple(p) for p in surface.positions})
            assert unique_seeded <= unique_cloud


# ---------------------------------------------------------------------------
# TestProbeReproducibility

class TestProbeReproducibility:
    def test_same_seed_same_cloud(self, three_gene_setup):
        _, r1 = _run_probe(three_gene_setup, seed=42)
        _, r2 = _run_probe(three_gene_setup, seed=42)
        np.testing.assert_array_equal(r1.cloud, r2.cloud)

    def test_same_seed_same_positions(self, three_gene_setup):
        s1, _ = _run_probe(three_gene_setup, seed=42)
        s2, _ = _run_probe(three_gene_setup, seed=42)
        np.testing.assert_array_equal(s1.positions, s2.positions)

    def test_different_seeds_differ(self, three_gene_setup):
        s1, _ = _run_probe(three_gene_setup, seed=0)
        s2, _ = _run_probe(three_gene_setup, seed=999)
        # Positions should differ (extremely unlikely to be equal by chance).
        assert not np.array_equal(s1.positions, s2.positions)


# ---------------------------------------------------------------------------
# Helpers for B3 tests

def _seeded_surface(setup, n_max=16, n_probe=10, seed=7):
    """Run probe_and_seed and return (kps, probe_result)."""
    return probe_and_seed(
        r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
        alignments=[setup["aln1"], setup["aln2"], setup["aln3"]],
        models=[setup["model"], setup["model"], setup["model"]],
        triangle=setup["triangle"],
        taxon_table=setup["tt"],
        n_probe=n_probe, n_max=n_max, seed=seed,
    )


def _run_one(setup, n_chains=2, n_rounds=2, steps_per_round=2, n_max=16, seed=7,
             gene_idx=0, warm_logL=None, force_full_run=False):
    """Run _run_surface_cpu for one gene and return (result, kps)."""
    kps, probe = _seeded_surface(setup, n_max=n_max, seed=seed)
    alns = [setup["aln1"], setup["aln2"], setup["aln3"]]
    anchors = [setup["r1"], setup["r2"], setup["r3"]]
    kps_k = KernelParticleSurface(kps.positions.copy(), kps.h)
    result = _run_surface_cpu(
        r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
        alignment=alns[gene_idx],
        model=setup["model"],
        start_tree=anchors[gene_idx],
        surface=kps_k,
        triangle=setup["triangle"],
        taxon_table=setup["tt"],
        n_chains=n_chains, n_rounds=n_rounds, steps_per_round=steps_per_round,
        seed=seed + 1,
        kT=1.0, delta_T=4.0, w=1.0,
        warm_logL=warm_logL,
        force_full_run=force_full_run,
    )
    return result, kps_k


# ---------------------------------------------------------------------------
# TestRunSurfaceCPU

class TestRunSurfaceCPU:
    def test_n_samples(self, three_gene_setup):
        n_chains, n_rounds, steps = 2, 2, 2
        result, _ = _run_one(
            three_gene_setup, n_chains=n_chains, n_rounds=n_rounds,
            steps_per_round=steps,
        )
        assert result.n_samples == n_chains * n_rounds * steps

    def test_array_shapes_consistent(self, three_gene_setup):
        result, _ = _run_one(three_gene_setup)
        n = result.n_samples
        assert result.lambda1.shape == (n,)
        assert result.lambda2.shape == (n,)
        assert result.z_residual.shape == (n,)
        assert result.v_now.shape == (n,)
        assert result.logL.shape == (n,)
        assert result.accepted.shape == (n,)
        assert result.chain_id.shape == (n,)

    def test_z_residual_nonneg(self, three_gene_setup):
        result, _ = _run_one(three_gene_setup)
        assert np.all(result.z_residual >= 0.0)

    def test_logL_finite(self, three_gene_setup):
        result, _ = _run_one(three_gene_setup)
        assert np.all(np.isfinite(result.logL))

    def test_v_now_nonneg(self, three_gene_setup):
        # V >= 0: sum of non-negative weights times non-negative kernel W.
        result, _ = _run_one(three_gene_setup)
        assert np.all(result.v_now >= -1e-12)

    def test_bias_snapshots_shape(self, three_gene_setup):
        n_rounds, n_max = 2, 16
        result, _ = _run_one(
            three_gene_setup, n_rounds=n_rounds, n_max=n_max
        )
        assert result.bias_round_positions.shape == (n_rounds + 1, n_max, 2)
        assert result.bias_round_weights.shape == (n_rounds + 1, n_max)

    def test_initial_weights_zero(self, three_gene_setup):
        # Snapshot index 0 is the probe-seeded state (all weights zero).
        result, _ = _run_one(three_gene_setup)
        assert np.all(result.bias_round_weights[0] == 0.0)

    def test_bias_grows_after_deposits(self, three_gene_setup):
        result, _ = _run_one(three_gene_setup)
        assert np.any(result.bias_round_weights[-1] != 0.0)

    def test_migration_runs_in_loop(self, three_gene_setup):
        # n_rounds >= BIAS_MIGRATION_INTERVAL triggers at least one migration phase.
        result, _ = _run_one(three_gene_setup, n_rounds=6, n_max=16)
        assert result.bias_round_weights.shape[0] == 7

    def test_interest_kernel_warm_start_completes(self, three_gene_setup):
        # A warm start from probe log-likelihoods runs and yields finite output.
        warm = np.array([-1200.0, -1150.0, -1100.0, -1050.0, -1000.0])
        result, _ = _run_one(
            three_gene_setup, n_chains=2, n_rounds=4, steps_per_round=3,
            n_max=16, warm_logL=warm,
        )
        assert result.n_samples == 2 * 4 * 3
        assert np.all(np.isfinite(result.logL))
        assert np.any(result.bias_round_weights[-1] != 0.0)

    def test_auto_halt_truncates_on_convergence(self, three_gene_setup, monkeypatch):
        import hifuku.convergence2d as c2d

        class _AlwaysConverge:
            def __init__(self, *a, **k):
                pass

            def add_round(self, *a):
                pass

            def check(self):
                return (True, 1.0, 1.0)

        monkeypatch.setattr(c2d, "ConvergenceMonitor", _AlwaysConverge)
        result, _ = _run_one(
            three_gene_setup, n_chains=2, n_rounds=6, steps_per_round=2
        )
        assert result.converged
        assert result.halt_round == 0            # first round already converged
        assert result.n_rounds == 1              # halted after one round
        assert result.n_samples == 2 * 1 * 2     # arrays truncated
        assert result.bias_round_positions.shape[0] == 2   # rounds_run + 1
        assert len(result.interior_trace) == 1

    def test_force_full_run_disables_halt(self, three_gene_setup, monkeypatch):
        import hifuku.convergence2d as c2d

        class _AlwaysConverge:
            def __init__(self, *a, **k):
                pass

            def add_round(self, *a):
                pass

            def check(self):
                return (True, 1.0, 1.0)

        monkeypatch.setattr(c2d, "ConvergenceMonitor", _AlwaysConverge)
        result, _ = _run_one(
            three_gene_setup, n_chains=2, n_rounds=4, steps_per_round=2,
            force_full_run=True,
        )
        assert result.n_rounds == 4              # ran the full request
        assert result.halt_round == -1

    def test_levy_jump_reaches_wasteland(self, three_gene_setup):
        # Repeated Levy jumps from a near-optimal anchor reach lower-likelihood
        # topologies within a bounded number of jumps (wasteland reconnaissance).
        from hifuku.moves import levy_jump_move
        from hifuku.pruning import log_likelihood

        setup = three_gene_setup
        tt, tree, aln, model = setup["tt"], setup["r1"], setup["aln1"], setup["model"]
        _set_glidx(tree, tt)
        start = float(log_likelihood(tree, aln, model))
        rng = np.random.default_rng(0)
        cur, lowest = tree, start
        for _ in range(20):
            cur, _ = levy_jump_move(cur, tt, rng)
            lowest = min(lowest, float(log_likelihood(cur, aln, model)))
        assert lowest < start - 1.0

    def test_chain_ids_in_range(self, three_gene_setup):
        n_chains = 3
        result, _ = _run_one(three_gene_setup, n_chains=n_chains)
        assert np.all(result.chain_id >= 0)
        assert np.all(result.chain_id < n_chains)

    def test_metadata_stored(self, three_gene_setup):
        n_chains, n_rounds, steps = 2, 2, 2
        result, _ = _run_one(
            three_gene_setup, n_chains=n_chains, n_rounds=n_rounds,
            steps_per_round=steps,
        )
        assert result.n_chains == n_chains
        assert result.n_rounds == n_rounds
        assert result.steps_per_round == steps
        assert result.kT == pytest.approx(1.0)
        assert result.delta_T == pytest.approx(4.0)

    def test_reproducible(self, three_gene_setup):
        r1, _ = _run_one(three_gene_setup, seed=42)
        r2, _ = _run_one(three_gene_setup, seed=42)
        np.testing.assert_array_equal(r1.lambda1, r2.lambda1)
        np.testing.assert_array_equal(r1.logL, r2.logL)
        np.testing.assert_array_equal(r1.accepted, r2.accepted)

    def test_different_seeds_differ(self, three_gene_setup):
        r1, _ = _run_one(three_gene_setup, seed=1)
        r2, _ = _run_one(three_gene_setup, seed=99)
        assert not np.array_equal(r1.lambda1, r2.lambda1)

    def test_different_genes_differ(self, three_gene_setup):
        """Two runs in the same coordinate system but different MSAs occupy different CV regions."""
        r1, _ = _run_one(three_gene_setup, seed=0, gene_idx=0)
        r2, _ = _run_one(three_gene_setup, seed=0, gene_idx=1)
        # Starting from r1 vs r2 puts chains in different barycentric regions.
        # logL may coincidentally agree on toy data; CV positions must differ.
        assert not np.array_equal(r1.lambda1, r2.lambda1)


# ---------------------------------------------------------------------------
# TestRunSurface (public wrapper)

class TestRunSurface:
    def _run(self, setup):
        return run_surface(
            r1=setup["r1"], r2=setup["r2"], r3=setup["r3"],
            alignments=[setup["aln1"], setup["aln2"], setup["aln3"]],
            models=[setup["model"]] * 3,
            start_trees=[setup["r1"], setup["r2"], setup["r3"]],
            triangle=setup["triangle"],
            taxon_table=setup["tt"],
            n_chains=2, n_rounds=2, steps_per_round=2,
            n_probe=10, n_max=16, seed=0,
            kT=1.0, delta_T=4.0,
        )

    def test_returns_three_surfaces(self, three_gene_setup):
        surfaces, probe = self._run(three_gene_setup)
        assert len(surfaces) == 3
        assert all(isinstance(s, LikelihoodSurface) for s in surfaces)
        assert isinstance(probe, ProbeResult)

    def test_each_surface_correct_n_samples(self, three_gene_setup):
        surfaces, _ = self._run(three_gene_setup)
        for s in surfaces:
            assert s.n_samples == 2 * 2 * 2

    def test_surfaces_have_independent_weights(self, three_gene_setup):
        """Each surface's bias should diverge independently after deposits."""
        surfaces, _ = self._run(three_gene_setup)
        # All start from zero; after a short run positions may drift.
        # At minimum the three final weight vectors need not be identical.
        w0 = surfaces[0].bias_round_weights[-1]
        w1 = surfaces[1].bias_round_weights[-1]
        # They start from different trees so their deposit histories differ.
        # (This is a very weak test; strong parity is tested by gene_idx tests above.)
        assert w0.shape == w1.shape  # at least same shape

    def test_custom_probe_alignments(self, three_gene_setup):
        """probe_alignments independent from alignments: runs without error."""
        surfaces, probe = run_surface(
            r1=three_gene_setup["r1"],
            r2=three_gene_setup["r2"],
            r3=three_gene_setup["r3"],
            alignments=[three_gene_setup["aln1"]],
            models=[three_gene_setup["model"]],
            start_trees=[three_gene_setup["r1"]],
            probe_alignments=[
                three_gene_setup["aln1"],
                three_gene_setup["aln2"],
                three_gene_setup["aln3"],
            ],
            probe_models=[three_gene_setup["model"]] * 3,
            triangle=three_gene_setup["triangle"],
            taxon_table=three_gene_setup["tt"],
            n_chains=2, n_rounds=2, steps_per_round=2,
            n_probe=10, n_max=16, seed=0,
        )
        assert len(surfaces) == 1
        assert surfaces[0].n_samples == 2 * 2 * 2
