"""
Tests for surface.py Step B2: ProbeResult dataclass and probe_and_seed.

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
from hifuku.surface import ProbeResult, _set_glidx, probe_and_seed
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
