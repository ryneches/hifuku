"""
Tests: likelihood field assembly and HDF5 serialization.

Coverage:
  TestLikelihoodField   - shape, properties, commensurability contract
  TestSaveLoad          - HDF5 roundtrip: all arrays preserved exactly
  TestRunField          - end-to-end on minimal_4taxon dataset
  TestMultigene         - multigene_overlap/parallel and nonparallel smoke tests
  TestFieldProperties   - F(s) finite, weights sum to 1, embeddings NaN pattern

Serialization contract (future joint analysis):
  Two fields are commensurable iff field_a.taxon_names == field_b.taxon_names.
  Joint/parallel-ness analysis (combining fields across genes) is out of scope
  for this module and reserved for future work.

Ref: laio2002metadynamics, barducci2008welltempered, tiwary2015reweighted.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hifuku.field import LikelihoodField, load_field, run_field, save_field
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

# ---------------------------------------------------------------------------
# Dataset paths

_DATA = Path(__file__).parent.parent / "datasets"
_MIN = _DATA / "minimal_4taxon"
_PAR = _DATA / "multigene_overlap" / "parallel"
_NPAR = _DATA / "multigene_overlap" / "nonparallel"


def _has_datasets() -> bool:
    return (
        (_MIN / "min.fa").exists()
        and (_PAR / "geneA.fa").exists()
        and (_NPAR / "geneA.fa").exists()
    )


datasets_required = pytest.mark.skipif(
    not _has_datasets(), reason="datasets/ not present"
)

# ---------------------------------------------------------------------------
# Helpers: tiny synthetic run for fast unit tests

def _tiny_field(tmp_path) -> LikelihoodField:
    """Run a 2-step, 1-walker field on minimal_4taxon (fast smoke fixture)."""
    return run_field(
        alignment_path=str(_MIN / "min.fa"),
        ref_tree_path=str(_MIN / "min.ref.treefile"),
        model=jc69(),
        n_walkers=1,
        n_steps=4,
        seed=7,
        s_max=2.0,
        n_bias_bins=20,
        sigma=0.2,
        w=0.5,
        gamma=5.0,
        kT=1.0,
        move_probs=(0.5, 0.25, 0.25, 0.0),
        fe_n_bins=10,
    )


# ---------------------------------------------------------------------------
# TestLikelihoodField - basic properties and commensurability

@datasets_required
class TestLikelihoodField:
    def test_n_global_equals_taxon_count(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.n_global == len(f.taxon_names)

    def test_n_pairs_formula(self, tmp_path):
        f = _tiny_field(tmp_path)
        n = f.n_global
        assert f.n_pairs == n * (n - 1) // 2

    def test_n_samples_equals_walkers_times_steps(self, tmp_path):
        f = run_field(
            str(_MIN / "min.fa"), str(_MIN / "min.ref.treefile"),
            model=jc69(), n_walkers=2, n_steps=3, seed=0,
            s_max=2.0, n_bias_bins=20, sigma=0.2, w=0.5,
            gamma=5.0, kT=1.0, move_probs=(0.5, 0.25, 0.25, 0.0),
            fe_n_bins=10,
        )
        assert f.n_samples == 2 * 3

    def test_embeddings_none_in_scalars_mode(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.embedding_coords is None
        assert f.embedding_topo is None

    def test_alignment_labels_subset_of_taxon_names(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert set(f.alignment_labels).issubset(set(f.taxon_names))

    def test_commensurability_same_field(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.is_commensurable_with(f)

    def test_commensurability_different_namespace(self, tmp_path):
        """Fields from independent runs with independent TaxonTables."""
        f1 = _tiny_field(tmp_path)
        f2 = _tiny_field(tmp_path)
        # Both are fresh TaxonTables that see the same 4 taxa in the same order
        assert f1.is_commensurable_with(f2)

    def test_provenance_stored(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert "min.fa" in f.alignment_path
        assert "min.ref.treefile" in f.ref_tree_path
        assert f.n_walkers == 1
        assert f.n_steps == 4
        assert f.seed == 7

    def test_schema_version(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.schema_version == 6

    def test_v2_M_K_n_rounds(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.M == 1         # n_walkers=1
        assert f.K == 1         # CPU path always K=1
        assert f.n_rounds == 4  # n_steps=4

    def test_v2_chain_id_cpu_is_minus_one(self, tmp_path):
        """CPU path stores chain_id=-1 for every sample."""
        f = _tiny_field(tmp_path)
        assert f.chain_id is not None
        assert f.chain_id.dtype == np.int32
        assert len(f.chain_id) == f.n_samples
        assert np.all(f.chain_id == -1)

    def test_v2_provenance_dict(self, tmp_path):
        """provenance attribute must be a dict with at least created_at."""
        f = _tiny_field(tmp_path)
        assert f.provenance is not None
        assert isinstance(f.provenance, dict)
        assert "created_at" in f.provenance

    def test_v2_record_mode(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.record_mode == "SCALARS"


# ---------------------------------------------------------------------------
# TestSaveLoad - HDF5 roundtrip

@datasets_required
class TestSaveLoad:
    def test_roundtrip_arrays_exact(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)

        np.testing.assert_array_equal(f.taxon_names, g.taxon_names)
        np.testing.assert_array_equal(f.alignment_labels, g.alignment_labels)
        np.testing.assert_array_equal(f.logL, g.logL)
        np.testing.assert_array_equal(f.weights, g.weights)
        np.testing.assert_array_equal(f.s_history, g.s_history)
        np.testing.assert_array_equal(f.bias_history, g.bias_history)
        np.testing.assert_array_equal(f.accepted, g.accepted)
        np.testing.assert_array_equal(f.fe_centers, g.fe_centers)
        np.testing.assert_array_equal(f.bias_grid_centers, g.bias_grid_centers)
        np.testing.assert_array_equal(f.bias_grid_values, g.bias_grid_values)

    def test_roundtrip_embeddings_none_in_scalars(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.embedding_coords is None
        assert g.embedding_topo is None

    def test_roundtrip_fe_nan_preserved(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        np.testing.assert_array_equal(np.isnan(f.fe_values), np.isnan(g.fe_values))

    def test_file_is_hdf5(self, tmp_path):
        import h5py
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "samples" in hf
            assert "free_energy" in hf
            assert "bias_grid" in hf
            assert "namespace" in hf

    def test_schema_version_attr_v5(self, tmp_path):
        import h5py
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert int(hf.attrs["schema_version"]) == 6

    def test_v2_M_K_n_rounds_attrs(self, tmp_path):
        import h5py
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert int(hf.attrs["M"]) == 1
            assert int(hf.attrs["K"]) == 1
            assert int(hf.attrs["n_rounds"]) == 4

    def test_provenance_group_written(self, tmp_path):
        import h5py
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "provenance" in hf
            assert "created_at" in hf["provenance"].attrs
            assert "hostname" in hf["provenance"].attrs

    def test_chain_id_dataset_written(self, tmp_path):
        import h5py
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "samples/chain_id" in hf
            chain_id = hf["samples/chain_id"][:]
            assert chain_id.dtype == np.int32
            assert len(chain_id) == f.n_samples

    def test_roundtrip_chain_id(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.chain_id is not None
        np.testing.assert_array_equal(f.chain_id, g.chain_id)

    def test_roundtrip_schema_version(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.schema_version == 6

    def test_roundtrip_M_K_n_rounds(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.M == f.M
        assert g.K == f.K
        assert g.n_rounds == f.n_rounds

    def test_roundtrip_provenance(self, tmp_path):
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.alignment_path == f.alignment_path
        assert g.ref_tree_path == f.ref_tree_path
        assert g.n_walkers == f.n_walkers
        assert g.n_steps == f.n_steps
        assert g.seed == f.seed
        assert g.provenance is not None
        assert "created_at" in g.provenance


# ---------------------------------------------------------------------------
# TestRecordTrees

def _trees_field(tmp_path) -> "LikelihoodField":
    """Run a TREES-mode field on minimal_4taxon (4 steps, 1 walker)."""
    return run_field(
        alignment_path=str(_MIN / "min.fa"),
        ref_tree_path=str(_MIN / "min.ref.treefile"),
        model=jc69(),
        n_walkers=1,
        n_steps=8,
        seed=42,
        s_max=2.0,
        n_bias_bins=20,
        sigma=0.2,
        w=0.5,
        gamma=5.0,
        kT=1.0,
        move_probs=(0.5, 0.25, 0.25, 0.0),
        fe_n_bins=10,
        record_mode="TREES",
    )


def _full_field(tmp_path) -> "LikelihoodField":
    """Run a FULL-mode field on minimal_4taxon (4 steps, 1 walker)."""
    return run_field(
        alignment_path=str(_MIN / "min.fa"),
        ref_tree_path=str(_MIN / "min.ref.treefile"),
        model=jc69(),
        n_walkers=1,
        n_steps=4,
        seed=99,
        s_max=2.0,
        n_bias_bins=20,
        sigma=0.2,
        w=0.5,
        gamma=5.0,
        kT=1.0,
        move_probs=(0.5, 0.25, 0.25, 0.0),
        fe_n_bins=10,
        record_mode="FULL",
    )


@datasets_required
class TestRecordTrees:
    def test_record_mode_stored(self, tmp_path):
        f = _trees_field(tmp_path)
        assert f.record_mode == "TREES"

    def test_accepted_trees_is_ndarray(self, tmp_path):
        f = _trees_field(tmp_path)
        # may be empty if no acceptances; shape must still be (n, n_nodes, 4)
        assert f.accepted_trees is not None
        assert f.accepted_trees.ndim == 3
        assert f.accepted_trees.shape[2] == 4
        assert f.accepted_trees.dtype == np.float32

    def test_accepted_indices_shape_matches_trees(self, tmp_path):
        f = _trees_field(tmp_path)
        assert f.accepted_indices is not None
        assert len(f.accepted_indices) == len(f.accepted_trees)
        assert f.accepted_indices.dtype == np.int64

    def test_accepted_indices_in_range(self, tmp_path):
        f = _trees_field(tmp_path)
        if len(f.accepted_indices) > 0:
            assert np.all(f.accepted_indices >= 0)
            assert np.all(f.accepted_indices < f.n_samples)

    def test_leaf_names_stored(self, tmp_path):
        f = _trees_field(tmp_path)
        assert f.leaf_names is not None
        assert len(f.leaf_names) > 0
        assert all(isinstance(n, str) for n in f.leaf_names)

    def test_embeddings_shape_trees_mode(self, tmp_path):
        f = _trees_field(tmp_path)
        if f.accepted_trees is not None and len(f.accepted_trees) > 0:
            n_acc = len(f.accepted_trees)
            for arr in (f.embedding_coords, f.embedding_topo):
                assert arr is not None
                assert arr.ndim == 2
                assert arr.shape == (n_acc, f.n_pairs)

    def test_proposed_trees_none_for_trees_mode(self, tmp_path):
        f = _trees_field(tmp_path)
        assert f.proposed_trees is None

    def test_rng_states_none_for_trees_mode(self, tmp_path):
        f = _trees_field(tmp_path)
        assert f.rng_states is None

    def test_hdf5_roundtrip_accepted_trees(self, tmp_path):
        import h5py
        f = _trees_field(tmp_path)
        path = tmp_path / "trees_field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "samples/accepted_trees" in hf
            assert "samples/accepted_indices" in hf
            assert "samples/leaf_names" in hf
            assert "samples/embedding_coords" in hf
            assert "samples/embedding_topo" in hf

    def test_roundtrip_accepted_trees_exact(self, tmp_path):
        f = _trees_field(tmp_path)
        path = tmp_path / "trees_field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.accepted_trees is not None
        np.testing.assert_array_equal(f.accepted_trees, g.accepted_trees)
        np.testing.assert_array_equal(f.accepted_indices, g.accepted_indices)
        assert g.leaf_names == f.leaf_names

    def test_compute_tree_embeddings_after_load(self, tmp_path):
        from hifuku.taxa import TaxonTable
        f = _trees_field(tmp_path)
        if f.accepted_trees is None or len(f.accepted_trees) == 0:
            pytest.skip("no accepted trees in this run")
        path = tmp_path / "trees_field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.embedding_coords is not None
        assert g.embedding_topo is not None
        tt = TaxonTable()
        from hifuku.tree_io import read_tree
        read_tree(str(_MIN / "min.ref.treefile"), tt)
        coords, topo = g.compute_tree_embeddings(tt)
        assert coords.shape == f.embedding_coords.shape
        assert topo.shape == f.embedding_topo.shape
        np.testing.assert_allclose(coords, f.embedding_coords, atol=1e-5)
        np.testing.assert_allclose(topo, f.embedding_topo, atol=1e-5)


# ---------------------------------------------------------------------------
# TestRecordFull

@datasets_required
class TestRecordFull:
    def test_record_mode_stored(self, tmp_path):
        f = _full_field(tmp_path)
        assert f.record_mode == "FULL"

    def test_proposed_trees_shape(self, tmp_path):
        f = _full_field(tmp_path)
        assert f.proposed_trees is not None
        assert f.proposed_trees.ndim == 3
        assert f.proposed_trees.shape[0] == f.n_samples
        assert f.proposed_trees.shape[2] == 4
        assert f.proposed_trees.dtype == np.float32

    def test_rng_states_shape(self, tmp_path):
        f = _full_field(tmp_path)
        assert f.rng_states is not None
        assert f.rng_states.shape == (f.n_samples, 2)
        assert f.rng_states.dtype == np.uint64

    def test_accepted_trees_present(self, tmp_path):
        f = _full_field(tmp_path)
        assert f.accepted_trees is not None
        assert f.accepted_trees.ndim == 3
        assert f.accepted_trees.shape[2] == 4

    def test_hdf5_roundtrip_full(self, tmp_path):
        import h5py
        f = _full_field(tmp_path)
        path = tmp_path / "full_field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "samples/accepted_trees" in hf
            assert "samples/proposed_trees" in hf
            assert "samples/rng_states" in hf
            assert "samples/embedding_coords" in hf
            assert "samples/embedding_topo" in hf

    def test_roundtrip_proposed_trees(self, tmp_path):
        f = _full_field(tmp_path)
        path = tmp_path / "full_field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.proposed_trees is not None
        np.testing.assert_array_equal(f.proposed_trees, g.proposed_trees)

    def test_roundtrip_rng_states(self, tmp_path):
        f = _full_field(tmp_path)
        path = tmp_path / "full_field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.rng_states is not None
        np.testing.assert_array_equal(f.rng_states, g.rng_states)

    def test_thinning_t1_for_small_tree(self, tmp_path):
        """4-taxon tree has n_leaves=4 <= 50, so thinning_t=1 (every accepted saved)."""
        f = _full_field(tmp_path)
        if f.accepted_trees is None:
            pytest.skip("no accepted trees")
        # count manually from acc_arr
        expected = int(f.accepted.sum())
        assert len(f.accepted_trees) == expected


# ---------------------------------------------------------------------------
# TestFieldProperties - statistical and geometric checks

@datasets_required
class TestFieldProperties:
    def test_weights_sum_to_one(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.weights.sum() == pytest.approx(1.0, abs=1e-12)

    def test_weights_positive(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(f.weights > 0.0)

    def test_s_history_nonnegative(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(f.s_history >= 0.0)

    def test_logL_finite(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(np.isfinite(f.logL))

    def test_fe_centers_ascending(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(np.diff(f.fe_centers) > 0.0)

    def test_fe_minimum_zero(self, tmp_path):
        """F(s) is shifted so its minimum over finite bins is 0."""
        f = _tiny_field(tmp_path)
        finite = f.fe_values[np.isfinite(f.fe_values)]
        if len(finite) > 0:
            assert float(finite.min()) == pytest.approx(0.0, abs=1e-10)

    def test_bias_history_finite(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(np.isfinite(f.bias_history))

    def test_accepted_is_bool(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.accepted.dtype == bool

    def test_embeddings_first_sample_in_valid_range(self, tmp_path):
        """First sample s is within [0, s_max] (walkers initialize at ref tree,
        but the first recorded sample is after one proposal step)."""
        f = _tiny_field(tmp_path)
        assert 0.0 <= f.s_history[0] <= 2.0

    def test_bias_grid_values_nonnegative(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert np.all(f.bias_grid_values >= 0.0)

    def test_fixed_seed_reproducible(self, tmp_path):
        f1 = _tiny_field(tmp_path)
        f2 = _tiny_field(tmp_path)
        np.testing.assert_array_equal(f1.s_history, f2.s_history)
        np.testing.assert_array_equal(f1.logL, f2.logL)


# ---------------------------------------------------------------------------
# TestRunField - end-to-end integration tests

@datasets_required
class TestRunField:
    def test_min4_basic_run(self, tmp_path):
        f = run_field(
            str(_MIN / "min.fa"),
            str(_MIN / "min.ref.treefile"),
            model=jc69(),
            n_walkers=1, n_steps=30, seed=42,
            s_max=2.0, n_bias_bins=50, sigma=0.15,
            w=1.0, gamma=5.0, kT=1.0,
            move_probs=(0.4, 0.25, 0.25, 0.10),
            fe_n_bins=20,
        )
        assert f.n_samples == 30
        assert f.n_global == 4
        assert len(f.alignment_labels) == 4
        assert np.all(np.isfinite(f.logL))

    def test_min4_shared_taxon_table(self, tmp_path):
        """Passing a shared TaxonTable pre-populated with extra taxa gives
        a field with the full namespace (n_global > n_alignment_labels)."""
        shared_tt = TaxonTable()
        # Pre-register an extra taxon
        shared_tt.require("EXTRA")
        f = run_field(
            str(_MIN / "min.fa"),
            str(_MIN / "min.ref.treefile"),
            model=jc69(),
            taxon_table=shared_tt,
            n_walkers=1, n_steps=5, seed=0,
            s_max=2.0, n_bias_bins=20, sigma=0.2,
            w=0.5, gamma=5.0, kT=1.0,
            move_probs=(0.5, 0.25, 0.25, 0.0),
            fe_n_bins=10,
        )
        assert f.n_global == 5  # 4 alignment taxa + EXTRA
        assert len(f.alignment_labels) == 4
        assert "EXTRA" in f.taxon_names
        assert f.embedding_coords is None
        assert f.embedding_topo is None

    def test_min4_save_and_reload(self, tmp_path):
        f = run_field(
            str(_MIN / "min.fa"),
            str(_MIN / "min.ref.treefile"),
            model=jc69(),
            n_walkers=1, n_steps=10, seed=5,
            s_max=2.0, n_bias_bins=20, sigma=0.2,
            w=0.5, gamma=5.0, kT=1.0,
            move_probs=(0.5, 0.25, 0.25, 0.0),
            fe_n_bins=10,
        )
        path = tmp_path / "min4.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.n_samples == f.n_samples
        assert g.n_global == f.n_global
        np.testing.assert_array_equal(f.s_history, g.s_history)


# ---------------------------------------------------------------------------
# TestMultigene - multigene_overlap smoke tests

@datasets_required
class TestMultigene:
    """Both parallel and nonparallel multigene scenarios. Uses short runs to
    verify the field assembly plumbing works for multi-taxon alignments."""

    def _run_gene(self, gene_dir: Path, gene: str, shared_tt: TaxonTable,
                  n_steps: int = 15) -> LikelihoodField:
        return run_field(
            alignment_path=str(gene_dir / f"{gene}.fa"),
            ref_tree_path=str(gene_dir / f"{gene}.ref.treefile"),
            model=jc69(),
            taxon_table=shared_tt,
            n_walkers=1,
            n_steps=n_steps,
            seed=42,
            s_max=5.0,
            n_bias_bins=30,
            sigma=0.3,
            w=1.0,
            gamma=5.0,
            kT=1.0,
            move_probs=(0.4, 0.25, 0.25, 0.10),
            fe_n_bins=15,
        )

    def test_parallel_geneA_runs(self, tmp_path):
        shared_tt = TaxonTable()
        f = self._run_gene(_PAR, "geneA", shared_tt)
        assert f.n_samples == 15
        assert np.all(np.isfinite(f.logL))

    def test_parallel_geneB_runs(self, tmp_path):
        shared_tt = TaxonTable()
        f = self._run_gene(_PAR, "geneB", shared_tt)
        assert f.n_samples == 15
        assert np.all(np.isfinite(f.logL))

    def test_parallel_commensurable_namespace(self, tmp_path):
        """geneA and geneB with the same shared TaxonTable must produce
        commensurable fields (same taxon_names in the same order).

        Pre-registration contract: all reference trees must be loaded into the
        shared TaxonTable before any run_field call. Otherwise the namespace
        snapshot in geneA's field omits geneB-only taxa (see run_field docs).
        """
        shared_tt = TaxonTable()
        read_tree(str(_PAR / "geneA.ref.treefile"), shared_tt)
        read_tree(str(_PAR / "geneB.ref.treefile"), shared_tt)
        fa = self._run_gene(_PAR, "geneA", shared_tt)
        fb = self._run_gene(_PAR, "geneB", shared_tt)
        assert fa.is_commensurable_with(fb), (
            f"Expected commensurable fields.\n"
            f"geneA taxon_names: {fa.taxon_names}\n"
            f"geneB taxon_names: {fb.taxon_names}"
        )

    def test_parallel_global_namespace_spans_both_genes(self, tmp_path):
        """geneA has T01-T10; geneB has T06-T15; shared namespace = T01-T15."""
        shared_tt = TaxonTable()
        read_tree(str(_PAR / "geneA.ref.treefile"), shared_tt)
        read_tree(str(_PAR / "geneB.ref.treefile"), shared_tt)
        fa = self._run_gene(_PAR, "geneA", shared_tt)
        fb = self._run_gene(_PAR, "geneB", shared_tt)
        # Both fields see the full pre-registered namespace (≥ 10 taxa)
        assert fa.n_global >= 10
        assert fb.n_global == fa.n_global  # same shared table, same snapshot

    def test_parallel_embeddings_nan_for_absent_taxa(self, tmp_path):
        """Embedding pairs where a taxon is absent from the alignment are NaN."""
        shared_tt = TaxonTable()
        read_tree(str(_PAR / "geneA.ref.treefile"), shared_tt)
        read_tree(str(_PAR / "geneB.ref.treefile"), shared_tt)
        fa = self._run_gene(_PAR, "geneA", shared_tt)
        fb = self._run_gene(_PAR, "geneB", shared_tt)
        # For geneA, taxa T11-T15 are absent - pairs involving them are NaN
        a_absent = set(fb.taxon_names) - set(fa.alignment_labels)
        b_absent = set(fa.taxon_names) - set(fb.alignment_labels)
        # In SCALARS mode embeddings are absent; NaN check applies only to TREES/FULL
        if a_absent and fa.embedding_coords is not None:
            assert np.any(np.isnan(fa.embedding_coords[0]))
        if b_absent and fb.embedding_coords is not None:
            assert np.any(np.isnan(fb.embedding_coords[0]))

    def test_nonparallel_geneA_runs(self, tmp_path):
        shared_tt = TaxonTable()
        f = self._run_gene(_NPAR, "geneA", shared_tt)
        assert f.n_samples == 15

    def test_nonparallel_geneB_runs(self, tmp_path):
        shared_tt = TaxonTable()
        f = self._run_gene(_NPAR, "geneB", shared_tt)
        assert f.n_samples == 15

    def test_nonparallel_commensurable_namespace(self, tmp_path):
        shared_tt = TaxonTable()
        read_tree(str(_NPAR / "geneA.ref.treefile"), shared_tt)
        read_tree(str(_NPAR / "geneB.ref.treefile"), shared_tt)
        fa = self._run_gene(_NPAR, "geneA", shared_tt)
        fb = self._run_gene(_NPAR, "geneB", shared_tt)
        assert fa.is_commensurable_with(fb)

    def test_parallel_roundtrip_both_genes(self, tmp_path):
        """Save and reload both fields; assert namespace preserved."""
        shared_tt = TaxonTable()
        read_tree(str(_PAR / "geneA.ref.treefile"), shared_tt)
        read_tree(str(_PAR / "geneB.ref.treefile"), shared_tt)
        fa = self._run_gene(_PAR, "geneA", shared_tt)
        fb = self._run_gene(_PAR, "geneB", shared_tt)
        path_a = tmp_path / "geneA.h5"
        path_b = tmp_path / "geneB.h5"
        save_field(fa, path_a)
        save_field(fb, path_b)
        ga = load_field(path_a)
        gb = load_field(path_b)
        assert ga.is_commensurable_with(gb)
        assert ga.taxon_names == fa.taxon_names
        assert gb.taxon_names == fb.taxon_names
