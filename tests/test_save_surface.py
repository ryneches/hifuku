"""
Tests for surface.py Step C1: save_surface / load_surface (HDF5 schema v7).

Uses the same four-taxon fixture topology as test_surface.py but builds a
minimal LikelihoodSurface stub directly (no full metadynamics run) to keep the
tests fast and free of external dependencies.
"""

from __future__ import annotations

import textwrap

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle, validate_anchors
from hifuku.surface import LikelihoodSurface, load_surface, save_surface, _set_glidx
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree


# ---------------------------------------------------------------------------
# Minimal FASTA fixtures (same as test_surface.py)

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

_N_ROUNDS = 4
_N_CHAINS = 2
_SPR = 3
_N_MAX = 8
_N_SAMP = _N_ROUNDS * _N_CHAINS * _SPR
_H = 0.15
_KT = 1.0
_DELTA_T = 4.0
_SEED = 7


def _build_tree(newick: str, tt: TaxonTable):
    local_tt = TaxonTable()
    tree = read_tree(newick, local_tt, from_string=True)
    for lbl in tree.leaf_labels:
        tt.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = tt.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


def _make_surface(rng: np.random.Generator, seed_offset: int = 0) -> LikelihoodSurface:
    rng2 = np.random.default_rng(seed_offset)
    pos = rng2.uniform(0, 1, size=(_N_ROUNDS + 1, _N_MAX, 2))
    wts = rng2.uniform(0, 2, size=(_N_ROUNDS + 1, _N_MAX))
    return LikelihoodSurface(
        lambda1=rng2.uniform(0, 1, _N_SAMP),
        lambda2=rng2.uniform(0, 1, _N_SAMP),
        z_residual=rng2.uniform(0, 0.1, _N_SAMP),
        v_now=rng2.uniform(-2, 2, _N_SAMP),
        logL=rng2.uniform(-500, -100, _N_SAMP),
        accepted=rng2.integers(0, 2, _N_SAMP).astype(bool),
        chain_id=rng2.integers(0, _N_CHAINS, _N_SAMP).astype(np.int32),
        bias_round_positions=pos,
        bias_round_weights=wts,
        h=_H,
        n_chains=_N_CHAINS,
        n_rounds=_N_ROUNDS,
        steps_per_round=_SPR,
        seed=_SEED + seed_offset,
        kT=_KT,
        delta_T=_DELTA_T,
    )


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("save_surface")
    p1 = tmp / "gene1.fasta"
    p2 = tmp / "gene2.fasta"
    p3 = tmp / "gene3.fasta"
    p1.write_text(_GENE1)
    p2.write_text(_GENE2)
    p3.write_text(_GENE3)

    tt = TaxonTable()
    for lbl in ("A", "B", "C", "D"):
        tt.require(lbl)

    r1 = _build_tree("((A:0.1,B:0.1):0.05,(C:0.1,D:0.1):0.05);", tt)
    r2 = _build_tree("((A:0.1,C:0.1):0.05,(B:0.1,D:0.1):0.05);", tt)
    r3 = _build_tree("((A:0.1,D:0.1):0.05,(B:0.1,C:0.1):0.05);", tt)

    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                              dist=dist, qual=qual)

    rng = np.random.default_rng(42)
    surfs = [_make_surface(rng, i) for i in range(3)]

    return dict(
        tmp=tmp,
        tt=tt,
        r1=r1, r2=r2, r3=r3,
        p1=p1, p2=p2, p3=p3,
        triangle=triangle,
        surfs=surfs,
        dist=dist,
        qual=qual,
        global_positions=np.stack([P1, P2, P3]),
    )


def _save_and_load(setup, tmp_path):
    out = tmp_path / "surface.h5"
    save_surface(
        setup["surfs"],
        out,
        alignment_paths=[setup["p1"], setup["p2"], setup["p3"]],
        gene_labels=["geneA", "geneB", "geneC"],
        anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
        taxon_names=setup["tt"].labels,
        anchor_distances=setup["dist"],
        metric_quality=setup["qual"],
        global_positions=setup["global_positions"],
        seed=_SEED,
    )
    return load_surface(out)


class TestSaveLoadRoundTrip:
    def test_schema_version(self, setup, tmp_path):
        import h5py
        out = tmp_path / "surface.h5"
        save_surface(
            setup["surfs"], out,
            alignment_paths=[setup["p1"], setup["p2"], setup["p3"]],
            gene_labels=["geneA", "geneB", "geneC"],
            anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
            taxon_names=setup["tt"].labels,
            anchor_distances=setup["dist"],
            metric_quality=setup["qual"],
            global_positions=setup["global_positions"],
            seed=_SEED,
        )
        with h5py.File(out, "r") as f:
            assert int(f.attrs["schema_version"]) == 8
            assert str(f.attrs["field_type"]) == "2d"

    def test_load_returns_correct_n_genes(self, setup, tmp_path):
        surfs, meta = _save_and_load(setup, tmp_path)
        assert len(surfs) == 3

    def test_lambda1_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(surfs[k].lambda1, setup["surfs"][k].lambda1)

    def test_lambda2_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(surfs[k].lambda2, setup["surfs"][k].lambda2)

    def test_z_residual_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(
                surfs[k].z_residual, setup["surfs"][k].z_residual
            )

    def test_v_now_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(surfs[k].v_now, setup["surfs"][k].v_now)

    def test_logL_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(surfs[k].logL, setup["surfs"][k].logL)

    def test_accepted_round_trips(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_equal(
                surfs[k].accepted, setup["surfs"][k].accepted
            )

    def test_bias_round_positions_round_trip(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_almost_equal(
                surfs[k].bias_round_positions,
                setup["surfs"][k].bias_round_positions,
            )

    def test_bias_round_weights_round_trip(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            np.testing.assert_array_almost_equal(
                surfs[k].bias_round_weights,
                setup["surfs"][k].bias_round_weights,
            )

    def test_scalar_attrs_round_trip(self, setup, tmp_path):
        surfs, _ = _save_and_load(setup, tmp_path)
        for k in range(3):
            orig = setup["surfs"][k]
            assert surfs[k].h == pytest.approx(orig.h)
            assert surfs[k].n_chains == orig.n_chains
            assert surfs[k].n_rounds == orig.n_rounds
            assert surfs[k].steps_per_round == orig.steps_per_round
            assert surfs[k].kT == pytest.approx(orig.kT)
            assert surfs[k].delta_T == pytest.approx(orig.delta_T)
            assert surfs[k].seed == orig.seed


class TestMetaRoundTrip:
    def test_gene_labels(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        assert meta["gene_labels"] == ["geneA", "geneB", "geneC"]

    def test_taxon_names(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        assert set(meta["taxon_names"]) == {"A", "B", "C", "D"}

    def test_anchor_distances(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        np.testing.assert_array_almost_equal(
            meta["anchor_distances"], setup["dist"]
        )

    def test_metric_quality(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        np.testing.assert_array_almost_equal(
            meta["metric_quality"], setup["qual"]
        )

    def test_global_positions(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        np.testing.assert_array_almost_equal(
            meta["global_positions"], setup["global_positions"]
        )

    def test_alignment_sha256_present(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        for sha in meta["alignment_sha256s"]:
            assert len(sha) == 64

    def test_nj_tree_newick_nonempty(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        for nwk in meta["nj_trees_nwk"]:
            assert len(nwk) > 5

    def test_gene_indices(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        assert list(meta["gene_indices"]) == [0, 1, 2]

    def test_laman_edges_shape(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        assert meta["laman_edges"].shape == (3, 2)

    def test_provenance_keys_present(self, setup, tmp_path):
        _, meta = _save_and_load(setup, tmp_path)
        for key in ("created_at", "hostname", "hifuku_version"):
            assert key in meta["provenance"]


class TestErrorHandling:
    def test_wrong_schema_version_raises(self, setup, tmp_path):
        import h5py
        out = tmp_path / "bad.h5"
        save_surface(
            setup["surfs"], out,
            alignment_paths=[setup["p1"], setup["p2"], setup["p3"]],
            gene_labels=["geneA", "geneB", "geneC"],
            anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
            taxon_names=setup["tt"].labels,
            anchor_distances=setup["dist"],
            metric_quality=setup["qual"],
            global_positions=setup["global_positions"],
        )
        with h5py.File(out, "a") as f:
            f.attrs["schema_version"] = 6
        with pytest.raises(ValueError, match="schema"):
            load_surface(out)

    def test_wrong_field_type_raises(self, setup, tmp_path):
        import h5py
        out = tmp_path / "bad2.h5"
        save_surface(
            setup["surfs"], out,
            alignment_paths=[setup["p1"], setup["p2"], setup["p3"]],
            gene_labels=["geneA", "geneB", "geneC"],
            anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
            taxon_names=setup["tt"].labels,
            anchor_distances=setup["dist"],
            metric_quality=setup["qual"],
            global_positions=setup["global_positions"],
        )
        with h5py.File(out, "a") as f:
            f.attrs["field_type"] = "1d"
        with pytest.raises(ValueError, match="field_type"):
            load_surface(out)

    def test_none_alignment_path_stores_empty_sha(self, setup, tmp_path):
        import h5py
        out = tmp_path / "none_path.h5"
        save_surface(
            setup["surfs"], out,
            alignment_paths=[None, None, None],
            gene_labels=["geneA", "geneB", "geneC"],
            anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
            taxon_names=setup["tt"].labels,
            anchor_distances=setup["dist"],
            metric_quality=setup["qual"],
            global_positions=setup["global_positions"],
        )
        with h5py.File(out, "r") as f:
            assert f["genes/0"].attrs["alignment_sha256"] == ""


def _save_path(setup, tmp_path):
    """Write a surface HDF5 and return the path."""
    out = tmp_path / "surface.h5"
    save_surface(
        setup["surfs"],
        out,
        alignment_paths=[setup["p1"], setup["p2"], setup["p3"]],
        gene_labels=["geneA", "geneB", "geneC"],
        anchor_trees=[setup["r1"], setup["r2"], setup["r3"]],
        taxon_names=setup["tt"].labels,
        anchor_distances=setup["dist"],
        metric_quality=setup["qual"],
        global_positions=setup["global_positions"],
        seed=_SEED,
    )
    return out


class TestPostprocessCache:
    def test_cache_group_created(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=8, snap_stride=1)
        with h5py.File(out, "r") as f:
            for k in range(3):
                assert f"triplets/0/genes/{k}/cache" in f

    def test_V_grid_shape(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=8, snap_stride=2)
        with h5py.File(out, "r") as f:
            cg = f["triplets/0/genes/0/cache"]
            n_snap = len(cg["snap_rounds"][:])
            assert cg["V_grid"].shape == (n_snap, 8, 8)

    def test_snap_rounds_include_first_and_last(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=4, snap_stride=3)
        with h5py.File(out, "r") as f:
            snaps = f["triplets/0/genes/0/cache/snap_rounds"][:]
        assert snaps[0] == 0
        assert snaps[-1] == _N_ROUNDS

    def test_fidelity_trace_length(self, setup, tmp_path):
        import h5py
        from hifuku.surface import load_surface, postprocess_surface
        out = _save_path(setup, tmp_path)
        surfs, _ = load_surface(out)
        postprocess_surface(out, grid_n=4, snap_stride=1)
        with h5py.File(out, "r") as f:
            trace = f["triplets/0/genes/0/cache/interior_trace"][:]
        assert len(trace) == len(surfs[0].interior_trace)

    def test_cache_attrs_present(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=4, snap_stride=1)
        with h5py.File(out, "r") as f:
            cg = f["triplets/0/genes/0/cache"]
            assert "n_active" in cg.attrs
            assert "converged" in cg.attrs
            assert "halt_round" in cg.attrs
            assert "interior_final" in cg.attrs
            assert "footprint_final" in cg.attrs

    def test_V_grid_nonnegative(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=8, snap_stride=2)
        with h5py.File(out, "r") as f:
            V = f["triplets/0/genes/0/cache/V_grid"][:]
        assert float(V.min()) >= 0.0

    def test_postprocess_is_idempotent(self, setup, tmp_path):
        import h5py
        from hifuku.surface import postprocess_surface
        out = _save_path(setup, tmp_path)
        postprocess_surface(out, grid_n=4, snap_stride=2)
        postprocess_surface(out, grid_n=4, snap_stride=2)
        with h5py.File(out, "r") as f:
            assert f"triplets/0/genes/0/cache" in f
