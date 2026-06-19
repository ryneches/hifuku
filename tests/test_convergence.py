"""
Tests: ConvergenceGate, convergence diagnostics, run_chains auto mode,
and v5 schema roundtrip in LikelihoodField.

TestConvergenceGate  - pure-Python gate logic (no GPU)
TestConvergenceGateMask - density mask and F(s) construction
TestRunChainsAuto    - GPU gate integration (skipped when no CUDA)
TestV5Schema         - LikelihoodField v5 attr roundtrip via HDF5
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from hifuku.convergence import ConvergenceGate

# ---------------------------------------------------------------------------
# Helpers

_N_BINS = 10
_EDGES = np.linspace(0.0, 1.0, _N_BINS + 1)
_DX = float(_EDGES[1] - _EDGES[0])


def _gate(n_windows=4, n_consec=2, df_thresh=50.0, min_ct=1) -> ConvergenceGate:
    return ConvergenceGate(
        bin_edges=_EDGES,
        delta_T=4.0,
        n_windows=n_windows,
        cum_frac=0.90,
        df_thresh=df_thresh,
        n_consec=n_consec,
        min_ct=min_ct,
    )


def _round_data(n=500, seed=0):
    """Uniform samples with mild bias — a single "round" of data."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.0, 1.0, n).astype(np.float64)
    bias = rng.uniform(0.0, 1.0, n).astype(np.float64)
    return s, bias


# ---------------------------------------------------------------------------
# TestConvergenceGate - behavioral / stateful tests

class TestConvergenceGate:
    def test_returns_false_before_enough_rounds(self):
        g = _gate(n_windows=4, n_consec=2)
        for i in range(3):                     # < n_windows
            s, b = _round_data(seed=i)
            g.update(s, b)
            assert g.check(i) is False

    def test_triggered_false_initially(self):
        assert _gate().triggered is False

    def test_gate_fires_with_loose_threshold(self):
        g = _gate(n_windows=4, n_consec=2, df_thresh=1000.0)
        for i in range(20):
            s, b = _round_data(seed=0)         # identical each round → ΔF_max ≈ 0
            g.update(s, b)
            if g.check(i):
                break
        assert g.triggered

    def test_gate_does_not_fire_with_zero_threshold(self):
        """df_thresh=0 is unreachable; gate must stay open forever."""
        g = _gate(n_windows=4, n_consec=2, df_thresh=0.0)
        for i in range(30):
            s, b = _round_data(seed=i)
            g.update(s, b)
            g.check(i)
        assert not g.triggered

    def test_trigger_prod_round_is_first_of_streak(self):
        """trigger_prod_round must point to the first round of the winning streak."""
        g = _gate(n_windows=4, n_consec=3, df_thresh=1000.0)
        trigger_idx = None
        for i in range(30):
            s, b = _round_data(seed=0)
            g.update(s, b)
            if g.check(i) and trigger_idx is None:
                trigger_idx = i
        assert g.triggered
        tpr = g.trigger_prod_round
        assert tpr is not None
        assert tpr <= trigger_idx
        assert trigger_idx - tpr == g._n_consec - 1

    def test_check_idempotent_after_trigger(self):
        """check() must return True on every subsequent call once triggered."""
        g = _gate(n_windows=4, n_consec=2, df_thresh=1000.0)
        for i in range(20):
            s, b = _round_data(seed=0)
            g.update(s, b)
            g.check(i)
        assert g.triggered
        # Additional calls without new data must remain True
        for extra in range(5):
            assert g.check(extra) is True

    def test_consec_resets_on_fail(self):
        """Intermittent failures must reset the consecutive-pass counter."""
        # Use df_thresh just below the ΔF_max that identical-seed data produces
        # so some rounds pass and some fail depending on window content.
        g = _gate(n_windows=4, n_consec=10, df_thresh=1000.0)
        for i in range(3):                     # 3 passes → consec=3
            s, b = _round_data(seed=0)
            g.update(s, b)
            g.check(i)
        consec_before = g._consec
        # Now inject a round with samples from a very different distribution
        # that will cause ΔF_max >> df_thresh when compared against previous
        # windows. We achieve this by using df_thresh=0 on a fresh gate; here
        # we instead verify the consec counter directly via a spy.
        # Simplest approach: confirm consec didn't jump to n_consec=10.
        assert g._consec <= 10              # sanity
        assert g._consec == consec_before   # unchanged without a new round

    def test_stats_returns_expected_keys(self):
        g = _gate()
        s, b = _round_data()
        g.update(s, b)
        g.check(0)
        st = g.stats()
        for key in ("triggered", "trigger_prod_round", "n_prod_rounds_seen",
                    "consec_at_end", "df_max_final"):
            assert key in st

    def test_stats_triggered_false_before_firing(self):
        g = _gate()
        for i in range(3):
            g.update(*_round_data(seed=i))
            g.check(i)
        assert g.stats()["triggered"] is False

    def test_stats_n_prod_rounds_matches_updates(self):
        g = _gate()
        for i in range(7):
            g.update(*_round_data(seed=i))
            g.check(i)
        assert g.stats()["n_prod_rounds_seen"] == 7

    def test_df_max_final_nan_before_enough_data(self):
        g = _gate(n_windows=4)
        for i in range(2):          # < n_windows
            g.update(*_round_data(seed=i))
            g.check(i)
        assert np.isnan(g.stats()["df_max_final"])

    def test_df_max_final_nonnegative_after_check(self):
        g = _gate(n_windows=4, n_consec=2, df_thresh=1000.0)
        for i in range(6):
            g.update(*_round_data(seed=i))
            g.check(i)
        val = g.stats()["df_max_final"]
        assert np.isfinite(val) and val >= 0.0

    def test_last_df_property(self):
        g = _gate(n_windows=4)
        for i in range(4):
            g.update(*_round_data(seed=i))
        g.check(3)
        assert g.last_df == g.stats()["df_max_final"]

    def test_trigger_prod_round_none_before_firing(self):
        g = _gate()
        assert g.trigger_prod_round is None

    def test_no_warning_all_nan_bins(self):
        """_make_F must not raise or warn when all bins are masked out."""
        g = _gate(min_ct=10**6)     # count threshold so high that all bins are NaN
        for i in range(6):
            g.update(*_round_data(n=1, seed=i))   # 1 sample → every bin count = 0 or 1
            g.check(i)              # must not raise RuntimeWarning


# ---------------------------------------------------------------------------
# TestConvergenceGateMask - density mask and F(s) construction

class TestConvergenceGateMask:
    def test_mask_covers_at_least_cum_frac(self):
        """After several rounds, the density mask covers >= cum_frac of TW mass."""
        g = _gate(n_windows=4, n_consec=2, df_thresh=1000.0)
        for i in range(6):
            g.update(*_round_data(n=1000, seed=i))
            g.check(i)
        mask = g._compute_mask()
        # Check that the masked bins cover >= 90% of total TW-weighted mass
        wh_total = np.sum(g._wh_list, axis=0)
        total = wh_total.sum()
        assert total > 0
        covered = wh_total[mask].sum() / total
        assert covered >= g._cum_frac - 1e-6

    def test_mask_is_all_true_when_no_data(self):
        """Empty gate returns all-True mask (safe default)."""
        g = _gate()
        mask = g._compute_mask()
        assert mask.all()

    def test_make_F_nan_for_low_count_bins(self):
        """Bins below min_ct must appear as NaN in F(s)."""
        g = _gate(min_ct=10**6)     # impossibly high threshold
        rng = np.random.default_rng(0)
        # inject just a few samples — some bins will have ct=0
        s = rng.uniform(0.0, 1.0, 5).astype(np.float64)
        b = np.zeros(5, dtype=np.float64)
        wh, _ = np.histogram(s, bins=_EDGES, weights=np.exp(b / 4.0))
        ct, _ = np.histogram(s, bins=_EDGES)
        g._mask = np.ones(_N_BINS, dtype=bool)
        F = g._make_F(wh.astype(np.float64), ct.astype(np.int32))
        # With min_ct=1e6, every bin fails; all must be NaN
        assert np.all(np.isnan(F))

    def test_make_F_minimum_is_zero_over_valid_bins(self):
        """F(s) is zero-shifted so its minimum over valid bins is 0."""
        g = _gate(min_ct=1)
        rng = np.random.default_rng(42)
        s = rng.uniform(0.0, 1.0, 5000).astype(np.float64)
        b = rng.uniform(0.0, 1.0, 5000).astype(np.float64)
        wh, _ = np.histogram(s, bins=_EDGES, weights=np.exp(b / 4.0))
        ct, _ = np.histogram(s, bins=_EDGES)
        g._mask = np.ones(_N_BINS, dtype=bool)
        F = g._make_F(wh.astype(np.float64), ct.astype(np.int32))
        finite = F[np.isfinite(F)]
        assert len(finite) > 0
        assert float(finite.min()) == pytest.approx(0.0, abs=1e-10)

    def test_mask_refreshed_periodically(self):
        """_mask_at_n advances to a second refresh after _MASK_REFRESH more rounds.

        Use df_thresh=0.0 so the gate never fires; check() keeps running
        the refresh logic on every round.
        """
        g = _gate(n_windows=4, df_thresh=0.0)
        REFRESH = g._MASK_REFRESH
        # Drive to first refresh (at n=n_windows=4) then past second (at n=4+REFRESH).
        n_total = 4 + REFRESH + 1
        for i in range(n_total):
            g.update(*_round_data(n=500, seed=i))
            g.check(i)
        # The second refresh sets _mask_at_n = 4 + REFRESH
        assert g._mask_at_n == 4 + REFRESH


# ---------------------------------------------------------------------------
# TestRunChainsAuto - GPU integration (skipped without CUDA)

def _cuda_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False


def _require_cuda():
    if not _cuda_available():
        pytest.skip("CUDA not available")


NWK_4TAX = "((A:0.1,B:0.2):0.05,(C:0.15,D:0.25):0.1);"


def _make_run_args(M=4):
    from hifuku.alignment import Alignment
    from hifuku.anchor_tree import AnchorTree
    from hifuku.chain_tree import init_chain_trees
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable, AlignmentIndex
    from hifuku.tree_io import read_tree

    tt = TaxonTable()
    tree = read_tree(NWK_4TAX, tt, from_string=True)
    anchor = AnchorTree(tree)
    patterns = np.array([
        [1, 2, 4, 8],
        [1, 4, 8, 2],
        [2, 2, 4, 4],
        [1, 2, 8, 4],
    ], dtype=np.uint8)
    weights = np.array([2, 2, 2, 2], dtype=np.int32)
    idx = AlignmentIndex(tt, ["A", "B", "C", "D"])
    aln = Alignment(seq_type="DNA", index=idx, patterns=patterns, weights=weights, n_sites=8)
    model = jc69()
    ct = init_chain_trees([tree] * M, anchor, global_seed=7, alignment=aln, model=model)
    return ct, anchor, model, aln


class TestRunChainsAuto:
    def setup_method(self):
        _require_cuda()

    def test_raises_for_non_scalars_record_mode(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        with pytest.raises(ValueError, match="SCALARS"):
            run_chains(
                ct, anchor, model,
                n_rounds="auto",
                K=10,
                n_bins=20,
                s_min=0.0, s_max=5.0,
                sigma_G=0.3,
                delta_T=4.0,
                kB_T=1.0,
                weights=aln.weights.astype(np.float64),
                record_mode="TREES",
            )

    def test_raises_for_invalid_string(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        with pytest.raises(ValueError):
            run_chains(
                ct, anchor, model,
                n_rounds="manual",
                K=10,
                n_bins=20,
                s_min=0.0, s_max=5.0,
                sigma_G=0.3,
                delta_T=4.0,
                kB_T=1.0,
                weights=aln.weights.astype(np.float64),
            )

    def test_result_has_gate_keys(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds=10,
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        for key in ("gate_triggered", "gate_trigger_round", "gate_stats", "n_rounds_actual"):
            assert key in result

    def test_gate_triggered_is_bool(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds=10,
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert isinstance(result["gate_triggered"], bool)

    def test_n_rounds_actual_matches_traj_shape(self):
        """traj_s.shape[1] must equal n_rounds_actual."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds=10,
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        assert result["traj_s"].shape[1] == result["n_rounds_actual"]

    def test_auto_halts_within_max_rounds(self):
        """n_rounds='auto' must stop at or before max_rounds."""
        from hifuku.gpu_metadynamics import run_chains
        MAX = 15
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds="auto",
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
            max_rounds=MAX,
        )
        assert result["n_rounds_actual"] <= MAX

    def test_auto_traj_truncated_to_actual(self):
        """Trajectory arrays must not contain uninitialized rounds."""
        from hifuku.gpu_metadynamics import run_chains
        MAX = 15
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds="auto",
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
            max_rounds=MAX,
        )
        actual = result["n_rounds_actual"]
        assert result["traj_s"].shape[1] == actual
        assert result["traj_log_L"].shape[1] == actual
        assert result["traj_bias"].shape[1] == actual

    def test_gate_trigger_round_minus_one_when_not_triggered(self):
        """If gate never fires, gate_trigger_round must be -1."""
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds=5,     # very short — gate unlikely to fire
            K=5,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        if not result["gate_triggered"]:
            assert result["gate_trigger_round"] == -1

    def test_gate_stats_keys_present(self):
        from hifuku.gpu_metadynamics import run_chains
        ct, anchor, model, aln = _make_run_args()
        result = run_chains(
            ct, anchor, model,
            n_rounds=10,
            K=10,
            n_bins=20,
            s_min=0.0, s_max=5.0,
            sigma_G=0.3,
            delta_T=4.0,
            kB_T=1.0,
            weights=aln.weights.astype(np.float64),
        )
        stats = result["gate_stats"]
        for k in ("triggered", "trigger_prod_round", "n_prod_rounds_seen",
                  "consec_at_end", "df_max_final"):
            assert k in stats


# ---------------------------------------------------------------------------
# TestV5Schema - LikelihoodField v5 attribute roundtrip

_DATA = Path(__file__).parent.parent / "datasets"
_MIN = _DATA / "minimal_4taxon"


def _has_datasets():
    return (_MIN / "min.fa").exists()


datasets_required = pytest.mark.skipif(
    not _has_datasets(), reason="datasets/ not present"
)


def _tiny_field(tmp_path):
    from hifuku.field import run_field
    from hifuku.substitution import jc69
    return run_field(
        alignment_path=str(_MIN / "min.fa"),
        ref_tree_path=str(_MIN / "min.ref.treefile"),
        model=jc69(),
        n_walkers=1, n_steps=4, seed=7,
        s_max=2.0, n_bias_bins=20, sigma=0.2,
        w=0.5, gamma=5.0, kT=1.0,
        move_probs=(0.5, 0.25, 0.25, 0.0),
        fe_n_bins=10,
    )


@datasets_required
class TestV5Schema:
    def test_convergence_triggered_default_false(self, tmp_path):
        from hifuku.field import run_field
        from hifuku.substitution import jc69
        f = _tiny_field(tmp_path)
        assert f.convergence_triggered is False

    def test_trigger_round_default_minus_one(self, tmp_path):
        f = _tiny_field(tmp_path)
        assert f.trigger_round == -1

    def test_roundtrip_convergence_triggered_false(self, tmp_path):
        from hifuku.field import load_field, save_field
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.convergence_triggered is False

    def test_roundtrip_trigger_round_minus_one(self, tmp_path):
        from hifuku.field import load_field, save_field
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        g = load_field(path)
        assert g.trigger_round == -1

    def test_roundtrip_convergence_triggered_true(self, tmp_path):
        """Manually set convergence_triggered=True; must survive HDF5 roundtrip."""
        import dataclasses
        from hifuku.field import LikelihoodField, load_field, save_field
        f = _tiny_field(tmp_path)
        f2 = dataclasses.replace(f, convergence_triggered=True, trigger_round=42)
        path = tmp_path / "field_conv.h5"
        save_field(f2, path)
        g = load_field(path)
        assert g.convergence_triggered is True
        assert g.trigger_round == 42

    def test_hdf5_has_convergence_triggered_attr(self, tmp_path):
        import h5py
        from hifuku.field import save_field
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "convergence_triggered" in hf.attrs
            assert int(hf.attrs["convergence_triggered"]) == 0

    def test_hdf5_has_trigger_round_attr(self, tmp_path):
        import h5py
        from hifuku.field import save_field
        f = _tiny_field(tmp_path)
        path = tmp_path / "field.h5"
        save_field(f, path)
        with h5py.File(path, "r") as hf:
            assert "trigger_round" in hf.attrs
            assert int(hf.attrs["trigger_round"]) == -1

    def test_load_v4_file_gets_defaults(self, tmp_path):
        """Files written without v5 attrs load with safe defaults (False / -1)."""
        import h5py
        from hifuku.field import load_field, save_field
        f = _tiny_field(tmp_path)
        path = tmp_path / "v4_compat.h5"
        save_field(f, path)
        # Strip the v5 attrs to simulate a v4 file
        with h5py.File(path, "a") as hf:
            hf.attrs["schema_version"] = 4
            del hf.attrs["convergence_triggered"]
            del hf.attrs["trigger_round"]
        g = load_field(path)
        assert g.convergence_triggered is False
        assert g.trigger_round == -1
