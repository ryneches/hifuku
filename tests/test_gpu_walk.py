"""Tests for the GPU elite-archive survey (MAP-Elites Phase B, part 2).

The device walk kernel and its host driver are checked against the CPU archive,
which is the reference oracle.  The seed-eval kernel isolates the unflatten and
Felsenstein path: its log-likelihoods must match the CPU pruning to float32
tolerance.  The full survey must fill, ratchet, and agree with the CPU archive on
coverage and the per-niche elite envelope; it must auto-halt and hold when the
effort is insufficient.  CUDA required; skipped otherwise.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

cuda_required = pytest.mark.skipif(not _CUDA, reason="CUDA required")

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import EliteArchive, locate_tree, run_archive
from hifuku.nj import nj_tree
from hifuku.pruning import log_likelihood
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.scheduling import shared_object


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt) for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    # Pure branch length, so these tests describe one fixed chart scale rather
    # than whatever the default weight happens to be.
    triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=0.0)
    return {"tt": tt, "aln": alns["A"], "model": jc69(),
            "r1": r1, "r2": r2, "r3": r3, "triangle": triangle}


@pytest.fixture(scope="module")
def gpu_result(setup):
    from hifuku.gpu_walk import run_archive_gpu
    s = setup
    # The tests ask that the walk left its seed niche, that the curves are
    # monotone over several checkpoints and that the stored trees are the
    # elites.  None of these depends on the length past a few checkpoints.
    # A survey this short has not settled, and says so.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The QD-score is still growing",
                                RuntimeWarning)
        return run_archive_gpu(
            s["r1"], s["r2"], s["r3"], s["aln"], s["model"], [s["r1"]],
            s["triangle"], s["tt"], cell=0.1, logl_margin=40.0, seed=0,
            n_iters=20000)


# ---------------------------------------------------------------------------
# Flatten and reconstruct (host).

def test_state_dim():
    """Four numbers per node: a parent, two children, and one branch length."""
    from hifuku.walk_state import state_dim
    assert state_dim(15) == 4 * 15


@cuda_required
def test_reconstruct_roundtrip(setup):
    """A tree flattened to archive state and rebuilt has the same likelihood."""
    from hifuku.chain_tree import init_chain_trees_2d
    from hifuku.walk_state import canon_leaf_names, flatten_host, relabel_to, tree_from_state
    s = setup
    canon = canon_leaf_names(s["r1"], s["tt"])
    ctree = relabel_to(s["r1"], canon, s["tt"])
    ct = init_chain_trees_2d([ctree], anchor_ref1=ctree, anchor_ref2=ctree,
                             anchor_ref3=ctree, global_seed=0,
                             alignment=s["aln"], model=s["model"])
    n = ct.n_nodes
    state = flatten_host(
        ct.parent.copy_to_host()[0], ct.left_child.copy_to_host()[0],
        ct.right_child.copy_to_host()[0], ct.edge_len.copy_to_host()[0], n,
    )
    rebuilt = tree_from_state(state, canon, n, ct.n_leaves, s["tt"])
    assert abs(log_likelihood(rebuilt, s["aln"], s["model"])
               - log_likelihood(s["r1"], s["aln"], s["model"])) < 1e-2


def test_relabel_preserves_tree(setup):
    """Relabeling to the shared leaf order re-indexes nodes only; the tree is
    unchanged.  A pure re-index keeps the log-likelihood and the split set; a
    careless pointer remap (a rename in place) would change both.  Guards the
    correctness of the leaf-order fix in the GPU survey.
    """
    from hifuku.metric import build_split_ref
    from hifuku.walk_state import canon_leaf_names, relabel_to
    s = setup
    canon = canon_leaf_names(s["r1"], s["tt"])
    checked_reordered = False
    for t in (s["r1"], s["r2"], s["r3"]):
        tc = relabel_to(t, canon, s["tt"])
        if list(t.names[:t.n_leaves]) != list(tc.names[:tc.n_leaves]):
            checked_reordered = True
        # Exact likelihood: invariant under re-index, off by tens of nats if the
        # taxa were renamed in place instead.
        assert abs(log_likelihood(t, s["aln"], s["model"])
                   - log_likelihood(tc, s["aln"], s["model"])) < 1e-9
        # The split set (bipartitions-by-taxon with branch lengths) is the tree.
        so, sc = build_split_ref(t), build_split_ref(tc)
        assert (dict(zip(so.ref_hashes.tolist(), so.ref_lengths.tolist()))
                == dict(zip(sc.ref_hashes.tolist(), sc.ref_lengths.tolist())))
    # At least one anchor's leaf order actually changed, so the check is not vacuous.
    assert checked_reordered


# ---------------------------------------------------------------------------
# Seed-eval kernel oracle: device logL and niche match the CPU.

@cuda_required
def test_eval_kernel_matches_cpu(setup):
    from hifuku.gpu_walk import evaluate_gpu
    s = setup
    trees = [s["r1"], s["r2"], s["r3"]]
    fit, ij = evaluate_gpu(trees, s["r1"], s["r2"], s["r3"], s["aln"],
                           s["model"], s["triangle"], s["tt"])
    cpu_logL = np.array([log_likelihood(t, s["aln"], s["model"]) for t in trees])
    assert np.max(np.abs(fit - cpu_logL)) < 1e-2

    # The anchors sit at the simplex vertices ((1,0), (0,1), (0,0)), which land on
    # cell boundaries, so a sub-float difference between the CPU and GPU
    # barycentric can flip the cell.  Require agreement to within one cell, in the
    # same unbounded grid evaluate_gpu uses.
    from hifuku.constants import ARCHIVE_CELL
    arch = EliteArchive(cell=ARCHIVE_CELL)
    for t, (gi, gj) in zip(trees, ij):
        lam1, lam2, _ = locate_tree(t, s["tt"], s["triangle"])
        key = arch.niche_of(lam1, lam2)
        assert abs(int(gi) - key[0]) <= 1 and abs(int(gj) - key[1]) <= 1


@cuda_required
def test_eval_kernel_rf_term_matches_cpu(setup):
    """At w > 0 the device folds the Robinson-Foulds term into the distance, and
    the resulting niche matches the CPU oracle for topologically varied trees."""
    from hifuku.gpu_walk import evaluate_gpu
    from hifuku.moves import nni_move, spr_move
    s = setup
    cell = 0.02   # fine grid: niche agreement within one cell is a tight check

    # Trees that differ topologically from every anchor, so RF > 0 to each and
    # the placement genuinely depends on w.  Anchors sit at their own vertices
    # for any metric, so they cannot exercise the RF term.
    rng = np.random.default_rng(3)
    varied = []
    t = s["r1"]
    for _ in range(3):
        t, _ = nni_move(t, s["tt"], rng)
        varied.append(t)
        t, _ = spr_move(t, s["tt"], rng)
        varied.append(t)

    tri_w = AnchorTriangle.from_anchors(s["r1"], s["r2"], s["r3"], w=0.5)
    assert tri_w.tree_metric.w == 0.5
    # The w = 0 control, built here rather than taken from the fixture, so the
    # comparison below holds whatever the default weight is.
    tri_0 = AnchorTriangle.from_anchors(s["r1"], s["r2"], s["r3"], w=0.0)

    _, ij_w = evaluate_gpu(varied, s["r1"], s["r2"], s["r3"], s["aln"],
                           s["model"], tri_w, s["tt"], cell=cell)

    arch = EliteArchive(cell=cell)
    moved = 0
    for t, (gi, gj) in zip(varied, ij_w):
        lam1_w, lam2_w, _ = locate_tree(t, s["tt"], tri_w)
        key = arch.niche_of(lam1_w, lam2_w)
        assert abs(int(gi) - key[0]) <= 1 and abs(int(gj) - key[1]) <= 1
        # The topology weight must actually move the tree relative to w = 0,
        # otherwise the w = 0.5 agreement above would not exercise the RF term.
        lam1_0, lam2_0, _ = locate_tree(t, s["tt"], tri_0)
        if abs(lam1_w - lam1_0) + abs(lam2_w - lam2_0) > 2.0 * cell:
            moved += 1
    assert moved > 0


# ---------------------------------------------------------------------------
# The survey on synthetic data.

@cuda_required
class TestRunArchiveGpu:
    def test_fills(self, gpu_result):
        """The device survey occupies niches it was not given.

        The count follows from this fixture's gate and chart scale and from the
        node numbering the walk draws its indices against, so what is asserted
        is that the walk left the niche it was seeded in.
        """
        arch = gpu_result.archive
        assert arch.n_filled > 1
        assert arch.n_filled == len(arch.keys)

    def test_best_finite(self, gpu_result):
        assert np.isfinite(gpu_result.archive.best_logL())

    def test_archive_carries_anchors(self, setup, gpu_result):
        assert gpu_result.archive.anchors is setup["triangle"]

    def test_coverage_monotone(self, gpu_result):
        assert np.all(np.diff(gpu_result.history[:, 1]) >= 0)

    def test_best_monotone(self, gpu_result):
        assert np.all(np.diff(gpu_result.history[:, 2]) >= -1e-6)

    def test_elites_match_stored_trees(self, setup, gpu_result):
        s = setup
        arch = gpu_result.archive
        for key in list(arch.elites)[:12]:
            e = arch.elites[key]
            assert abs(log_likelihood(e.tree, s["aln"], s["model"]) - e.logL) < 0.1


# ---------------------------------------------------------------------------
# Parity with the CPU archive at K = 1.

@cuda_required
@pytest.mark.survey_statistics
class TestParity:
    """Whole CPU and GPU surveys agree in coverage and elite values within
    tolerance bands.  The components they share are tested one by one in
    ``test_masked_sweep``, ``test_branch_score_from_scratch``,
    ``test_pairwise_leaf_sets`` and ``test_gpu_archive``."""

    @pytest.fixture
    def both(self, setup, tmp_path_factory):
        """The CPU and GPU archives, surveyed once per suite run; each test
        gets its own copy."""
        from hifuku.gpu_walk import run_archive_gpu
        s = setup

        def build():
            # A larger gated domain, so the soft contour boundary is a small
            # fraction of the niches and the CPU/GPU niche sets agree well.
            cpu = run_archive(r1=s["r1"], r2=s["r2"], r3=s["r3"], alignment=s["aln"],
                              model=s["model"], start_trees=[s["r1"]],
                              triangle=s["triangle"], taxon_table=s["tt"],
                              cell=0.08, logl_margin=40.0, seed=0, n_iters=150000)
            gpu = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                                  [s["r1"]], s["triangle"], s["tt"],
                                  cell=0.08, logl_margin=40.0, seed=0, n_iters=600000)
            return cpu.archive, gpu.archive

        return shared_object(tmp_path_factory, "test_gpu_walk-parity-both", build)

    def test_coverage_comparable(self, both):
        ca, ga = both
        assert 0.7 < ga.n_filled / ca.n_filled < 1.4

    def test_best_logL_close(self, both):
        ca, ga = both
        assert abs(ca.best_logL() - ga.best_logL()) < 2.0

    def test_niche_overlap(self, both):
        ca, ga = both
        ck, gk = set(ca.elites), set(ga.elites)
        assert len(ck & gk) / len(ck | gk) > 0.7

    def test_per_niche_envelope(self, both):
        ca, ga = both
        common = set(ca.elites) & set(ga.elites)
        d = np.array([ga.elites[k].logL - ca.elites[k].logL for k in common])
        assert np.median(np.abs(d)) < 5.0


# ---------------------------------------------------------------------------
# Log-likelihood domain gate.

@cuda_required
class TestLogLGate:
    def _run(self, s, margin):
        from hifuku.gpu_walk import run_archive_gpu
        return run_archive_gpu(
            s["r1"], s["r2"], s["r3"], s["aln"], s["model"], [s["r1"]],
            s["triangle"], s["tt"], cell=0.1, extent=3.0, logl_margin=margin,
            seed=0, n_iters=120000, halt=False,
        ).archive

    def test_margin_shrinks_domain_and_lifts_floor(self, setup):
        s = setup
        loose = self._run(s, 40.0)
        tight = self._run(s, 12.0)
        assert tight.n_filled < loose.n_filled
        lg = np.array([e.logL for e in loose.elites.values()])
        tg = np.array([e.logL for e in tight.elites.values()])
        assert np.percentile(tg, 10) > np.percentile(lg, 10)

    def test_margin_and_floor_mutually_exclusive(self, setup):
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        with pytest.raises(ValueError):
            run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                            [s["r1"]], s["triangle"], s["tt"],
                            logl_margin=30.0, logl_floor=-5000.0)


# ---------------------------------------------------------------------------
# Auto-halt on discovery saturation.

@cuda_required
class TestConvergence:
    def test_auto_halts(self, setup):
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        # Budget generous relative to the halt point: the survey is not bit
        # deterministic (GPU atomic ordering in placement), so the debounce halt
        # fires at a variable iteration.  A wide budget lets the sustained lull
        # accumulate reliably; the halt itself, not the budget, ends the run.
        res = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                              [s["r1"]], s["triangle"], s["tt"], cell=0.125,
                              logl_margin=15.0, seed=0, n_iters=600000, halt=True)
        assert res.halted
        assert 0 < res.halt_iter < 600000

    def test_force_full_run_disables_halt(self, setup):
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        res = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                              [s["r1"]], s["triangle"], s["tt"], cell=0.125,
                              logl_margin=15.0, seed=0, n_iters=40000,
                              halt=True, force_full_run=True)
        assert not res.halted
        assert res.halt_iter == -1

    def test_short_budget_not_halted(self, setup):
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        # The walker count is pinned because the budget is read in checkpoints:
        # per_checkpoint scales with it, so a fitted count would decide how many
        # checkpoints this budget holds, and the fit is timed on whatever else
        # holds the device. What this test is about is the rule, not the sizing.
        with pytest.warns(RuntimeWarning, match="rate_window"):
            res = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"],
                                  s["model"], [s["r1"]], s["triangle"], s["tt"],
                                  cell=0.125, logl_margin=15.0, seed=0,
                                  n_walkers=512, walk_steps=1,
                                  n_iters=512 * 3, halt=True,
                                  halt_rule="rate")
        assert not res.halted


class TestTheStaleParentWarning:
    """A device run whose parent pool refreshes too rarely says so.

    ``submit_batch`` draws every pass's parent niche when the batch begins, so a
    niche the batch finds cannot be walked from until the next batch.  How many
    passes share a snapshot is ``checkpoint_every`` over the pass size, so a
    small walker count at the default checkpoint is the shape that suffers.
    """

    @staticmethod
    def _params(**kw):
        from hifuku.params import ArchiveParams
        base = dict(cell=0.08, logl_margin=40.0, seed=0, n_iters=60000,
                    n_walkers=512, walk_steps=1, halt=False)
        base.update(kw)
        return ArchiveParams.resolve({}, base)

    def _warn(self, params):
        from hifuku.device_backend import _warn_if_parents_go_stale
        with pytest.warns(RuntimeWarning, match="parent niche assignment"):
            _warn_if_parents_go_stale(params)

    def _no_warn(self, params):
        import warnings as _w
        from hifuku.device_backend import _warn_if_parents_go_stale
        with _w.catch_warnings():
            _w.simplefilter("error")
            _warn_if_parents_go_stale(params)

    def test_the_production_shape_is_quiet(self):
        """512 walkers at the default checkpoint runs 8 passes per snapshot."""
        p = self._params()
        assert p.passes_per_checkpoint == 8
        self._no_warn(p)

    def test_one_walker_at_the_default_checkpoint_warns(self):
        """The shape that measured 0.74 of the host's niche count."""
        p = self._params(n_walkers=1)
        assert p.passes_per_checkpoint == 4096
        self._warn(p)

    def test_one_walker_with_a_short_checkpoint_is_quiet(self):
        """Refreshing often enough is the fix the warning asks for."""
        self._no_warn(self._params(n_walkers=1, checkpoint_every=256))

    def test_the_warning_names_a_way_out(self):
        import warnings as _w
        from hifuku.device_backend import _warn_if_parents_go_stale
        with _w.catch_warnings(record=True) as caught:
            _w.simplefilter("always")
            _warn_if_parents_go_stale(self._params(n_walkers=1))
        text = str(caught[0].message)
        for hint in ("n_walkers", "checkpoint_every", "CPU backend"):
            assert hint in text


@cuda_required
def test_the_walk_scales_partials_by_a_power_of_two(setup, monkeypatch):
    """The CUDA walk's peel rescales each non-root internal node by the power
    of two of its largest partial: a rescaled node's largest stored partial
    lies in [1/2, 1), and a pattern's log scale is a whole multiple of ln 2."""
    import math

    import hifuku.gpu_walk as gw
    from hifuku.constants import _RESCALE_THRESHOLD
    s = setup
    made = []
    real = gw.init_chain_trees_2d

    def capture(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]
    monkeypatch.setattr(gw, "init_chain_trees_2d", capture)
    trees = [s["r1"], s["r2"], s["r3"]]
    gw.evaluate_gpu(trees, s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                    s["triangle"], s["tt"])
    ct = made[-1]
    scratch = ct.scratch.copy_to_host()
    order = ct.node_order.copy_to_host()
    units = ct.scratch_log_scale.copy_to_host() / math.log(2.0)
    assert np.allclose(units, np.round(units), rtol=0.0, atol=1e-9)
    assert np.any(np.round(units) != 0)
    rescaled = 0
    for m in range(len(trees)):
        for k in order[m, :-1, 0]:                    # every row but the root's
            largest = scratch[m, k].max(axis=0)       # over states, per pattern
            kept = largest <= np.float32(_RESCALE_THRESHOLD)
            assert np.all(kept | ((largest >= 0.5) & (largest < 1.0)))
            rescaled += int(np.sum(~kept))
    assert rescaled > 0
