"""One protocol suite run against every backend.

The driver is written once against the :class:`~hifuku.backend.Backend`
protocol, so a backend that meets the protocol runs correctly and a backend that
does not is a defect in the backend and not in the driver.  Every test here runs
against each available backend.

Two further questions are separated on purpose.

The walker comparison runs both engines with one walker and one step per pass,
and gives the device a checkpoint short enough that its parent niches stay as
fresh as the host's.  Pass structure and parent age are then matched on either
side, so a difference in the result comes from the moves or the likelihood.

The comparison is still distributional.  Both engines now offer the same four
moves over the same candidate sets, but they draw from different generators and
consume a different count of uniforms per move, so the two walks diverge from
the first step and only their distributions are expected to agree.

The parallelism comparison runs one engine against itself at one walker and at
many.  A difference that appears only with many walkers points at the batched
place, at the age of the key list, or at the per-walker generator state.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

try:
    from numba import cuda
    _CUDA = cuda.is_available()
except Exception:
    _CUDA = False

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.archive import EliteArchive
from hifuku.backend import Backend, Capabilities, RunContext, Stats
from hifuku.cpu_backend import CpuBackend
from hifuku.driver import ArchiveResult, run_survey
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable
from hifuku.tree_io import HifukuTree

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"

_BACKENDS = ["cpu"]
if _CUDA:
    _BACKENDS.append("cuda")


def _make_backend(name):
    if name == "cpu":
        return CpuBackend()
    from hifuku.gpu_backend import CudaBackend
    return CudaBackend()


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    r1, r2, r3 = (nj_tree(alns[g], tt) for g in ("A", "B", "C"))
    # Pure branch length, so these comparisons describe one fixed chart scale
    # rather than whatever the default weight happens to be.
    triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=0.0)
    return {"tt": tt, "aln": alns["A"], "r1": r1, "r2": r2, "r3": r3,
            "triangle": triangle, "model": jc69()}


@pytest.fixture
def ctx(setup):
    s = setup
    return RunContext(anchors=(s["r1"], s["r2"], s["r3"]), alignment=s["aln"],
                      model=s["model"], start_trees=[s["r1"]],
                      triangle=s["triangle"], taxon_table=s["tt"])


@pytest.fixture(params=_BACKENDS)
def backend(request):
    return _make_backend(request.param)


def _params(backend, **kw):
    base = dict(cell=0.125, n_iters=4096, seed=0, logl_margin=15.0,
                checkpoint_every=512, converge=False)
    base.update(kw)
    return ArchiveParams.resolve(backend.caps.defaults, base)


def _started(backend, ctx, **kw):
    """A handle with the archive seeded and one batch placed."""
    handle = backend.prepare(ctx, _params(backend, **kw))
    backend.seed(handle)
    backend.sync()
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    backend.sync()
    return handle


# ---- the protocol ----------------------------------------------------------

def test_the_backend_satisfies_the_protocol(backend):
    assert isinstance(backend, Backend)


def test_capabilities_are_well_formed(backend):
    caps = backend.caps
    assert isinstance(caps, Capabilities)
    assert isinstance(caps.name, str) and caps.name
    assert isinstance(caps.unified_memory, bool)
    assert isinstance(caps.can_read_trees, bool)


def test_capability_defaults_name_real_parameters(backend):
    """A default that is not a field would silently control nothing."""
    import dataclasses
    known = {f.name for f in dataclasses.fields(ArchiveParams)}
    assert set(backend.caps.defaults) <= known
    ArchiveParams.resolve(backend.caps.defaults)      # must not raise


def test_prepare_runs_no_survey_work(backend, ctx):
    handle = backend.prepare(ctx, _params(backend))
    assert backend.read_stats(handle).n_keys == 0


def test_seed_fills_at_least_one_niche(backend, ctx):
    handle = backend.prepare(ctx, _params(backend))
    backend.seed(handle)
    backend.sync()
    stats = backend.read_stats(handle)
    assert stats.n_keys >= 1
    assert np.isfinite(stats.best)


def test_submit_batch_makes_progress(backend, ctx):
    handle = backend.prepare(ctx, _params(backend))
    backend.seed(handle)
    backend.sync()
    before = backend.read_stats(handle).n_keys
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    backend.sync()
    assert backend.read_stats(handle).n_keys > before


def test_submit_batch_does_not_synchronize(backend, ctx, monkeypatch):
    """The driver queues the next chunk before it calls the monitor.

    A submit that waits would give that ordering away.
    """
    handle = backend.prepare(ctx, _params(backend))
    backend.seed(handle)
    backend.sync()
    calls = []
    monkeypatch.setattr(type(backend), "sync",
                        lambda self: calls.append(1))
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    assert calls == []


def test_read_stats_reports_cumulative_values(backend, ctx):
    handle = _started(backend, ctx)
    first = backend.read_stats(handle)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    backend.sync()
    second = backend.read_stats(handle)
    assert isinstance(first, Stats)
    assert second.n_keys >= first.n_keys
    assert second.gain >= first.gain
    assert second.best >= first.best
    assert second.elite_range >= 0.0


def test_read_keys_returns_the_new_slice_only(backend, ctx):
    handle = _started(backend, ctx)
    n_keys = backend.read_stats(handle).n_keys
    assert backend.read_keys(handle, n_keys).size == 0
    assert backend.read_keys(handle, 0).size <= n_keys


def test_read_map_is_two_dimensional_with_nan_holes(backend, ctx):
    handle = _started(backend, ctx)
    grid = backend.read_map(handle)
    assert grid.ndim == 2
    assert grid.dtype.kind == "f"
    finite = grid[np.isfinite(grid)]
    assert finite.size == backend.read_stats(handle).n_keys


def test_read_map_peaks_at_the_best(backend, ctx):
    handle = _started(backend, ctx)
    grid = backend.read_map(handle)
    assert np.nanmax(grid) == pytest.approx(
        backend.read_stats(handle).best, abs=1e-3)


def test_read_trees_is_keyed_by_niche(backend, ctx):
    handle = _started(backend, ctx)
    trees = backend.read_trees(handle)
    assert len(trees) == backend.read_stats(handle).n_keys
    for key, tree in trees.items():
        assert isinstance(key, tuple) and len(key) == 2
        assert all(isinstance(v, (int, np.integer)) for v in key)
        assert isinstance(tree, HifukuTree)


def test_finalize_returns_the_archive(backend, ctx):
    handle = _started(backend, ctx)
    archive = backend.finalize(handle)
    assert isinstance(archive, EliteArchive)
    assert archive.n_filled == backend.read_stats(handle).n_keys
    assert archive.n_filled == len(archive.keys)


def test_the_floor_admits_nothing_new(backend, ctx):
    handle = backend.prepare(ctx, _params(backend))
    backend.seed(handle)
    backend.sync()
    before = backend.read_stats(handle).n_keys
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512, 1.0e9)
    backend.sync()
    assert backend.read_stats(handle).n_keys == before


# ---- the driver over each backend ------------------------------------------

def test_the_driver_runs_the_backend_end_to_end(backend, ctx):
    result = run_survey(backend, ctx, _params(backend), monitor=False)
    assert isinstance(result, ArchiveResult)
    assert result.archive.n_filled > 0
    assert result.history.shape[1] == 5
    assert result.history[0][0] == 0


def test_a_monitor_sees_every_checkpoint(backend, ctx):
    seen = []
    run_survey(backend, ctx, _params(backend, n_iters=2048),
               monitor=lambda iters, n_filled: seen.append((iters, n_filled)))
    assert seen
    assert [i for i, _ in seen] == sorted(i for i, _ in seen)
    assert all(n > 0 for _, n in seen)


def test_an_unknown_monitor_name_raises_on_every_backend(backend, ctx):
    with pytest.raises(ValueError, match="nope"):
        run_survey(backend, ctx, _params(backend), monitor=lambda nope: None)


# ---- reproducibility -------------------------------------------------------

def _archive_digest(archive):
    """Every elite, keyed by niche, compared bit for bit.

    The log-likelihood is not rounded.  Both engines reduce their per-block
    sums with a floating-point atomic add, whose order the scheduler picks, and
    reordering a sum of this magnitude moves it by about 1e-12.  Rounding to six
    decimals would hide exactly the nondeterminism this digest exists to find.
    """
    return sorted((k, e.logL.hex() if isinstance(e.logL, float) else float(e.logL).hex())
                  for k, e in archive.elites.items())


def test_the_same_seed_gives_the_same_archive(backend, ctx):
    """A survey is a function of its inputs.

    The plan builds a task key from the run parameters and expects a worker on
    another host to rebuild the same result from the same plan.  A survey that
    varies between runs cannot support that.
    """
    # A wide gated domain, so the run has room to diverge if anything in it
    # depends on the order the device happens to append its keys.
    def run():
        fresh = type(backend)()
        result = run_survey(fresh, ctx,
                            _params(fresh, cell=0.08, logl_margin=40.0,
                                    n_iters=20000), monitor=False)
        return _archive_digest(result.archive)

    assert run() == run()


def test_the_key_list_the_driver_holds_is_ordered(backend, ctx):
    """Parent selection indexes this list, so its order steers the search.

    A device appends a key from whichever thread wins the slot counter, so the
    order it stores is not the order it stores next time.  The backend returns
    the keys in a fixed order, which keeps the draw reproducible.
    """
    handle = _started(backend, ctx)
    keys = backend.read_keys(handle, 0)
    assert np.array_equal(keys, np.sort(keys))


# ---- walker-level comparison of the two engines ----------------------------

@pytest.mark.skipif(not _CUDA, reason="CUDA required")
@pytest.mark.slow
class TestSingleWalkerComparison:
    """Both engines at one walker and one step per pass.

    Two things have to match for this comparison to be about the engines.  The
    pass structure is one of them, and one walker taking one step removes it.

    The other is how fresh each engine's parent niche is.  The host draws a
    parent per variation from a key list that has already grown.  The device
    draws every pass's parent up front in ``submit_batch``, from the key list as
    it stood when the batch began, and a batch runs
    ``checkpoint_every / (n_walkers * walk_steps)`` passes.  At one walker the
    default of 4096 freezes the device's parent pool for 4096 consecutive
    variations while the host refreshes every one, and the device then fills
    about three quarters of the niches the host fills.  The checkpoint below
    puts the two cadences within a factor of a few hundred rather than four
    thousand.  The production shape, 512 walkers, is not sensitive to this:
    changing the checkpoint there moves the niche count by about 3 percent in
    either direction.  See D-087.

    The tolerances come from ten seeds measured at this setting, quoted per
    test.  They are wide because the engines draw from different generators and
    consume a different count of uniforms per move, so the walks diverge
    immediately and only the distribution is expected to agree.
    """

    #: One checkpoint per 256 variations, against the default 4096.
    CHECKPOINT_EVERY = 256

    @pytest.fixture(scope="class")
    def both(self, setup):
        from hifuku.archive import run_archive
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        common = dict(cell=0.08, logl_margin=40.0, seed=0, n_iters=60000)
        cpu = run_archive(r1=s["r1"], r2=s["r2"], r3=s["r3"], alignment=s["aln"],
                          model=s["model"], start_trees=[s["r1"]],
                          triangle=s["triangle"], taxon_table=s["tt"],
                          batch=500, **common)
        gpu = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                              [s["r1"]], s["triangle"], s["tt"],
                              n_walkers=1, walk_steps=1,
                              checkpoint_every=self.CHECKPOINT_EVERY, **common)
        return cpu.archive, gpu.archive

    def test_coverage_is_comparable(self, both):
        # Ten seeds: 0.75 to 1.10, mean 0.94, sd 0.10.
        cpu, gpu = both
        assert 0.6 < gpu.n_filled / cpu.n_filled < 1.4

    def test_the_best_tree_is_comparable(self, both):
        # Ten seeds: at most 0.0071 nats.  Both engines find the same peak.
        cpu, gpu = both
        assert abs(cpu.best_logL() - gpu.best_logL()) < 0.05

    def test_the_niche_sets_overlap(self, both):
        # Ten seeds: 0.69 to 0.87, mean 0.79, sd 0.05.
        cpu, gpu = both
        ck, gk = set(cpu.elites), set(gpu.elites)
        assert len(ck & gk) / len(ck | gk) > 0.55

    def test_the_shared_niches_agree_on_elevation(self, both):
        """Five seeds: median |delta| 0.69 to 1.17 nats, and the two engines
        share 88 to 96 percent of the smaller archive.

        The guard is a fraction rather than a count.  How many niches a run of
        this length covers depends on the seeds it starts from and on the search
        budget, neither of which this test is about, and an absolute count turns
        a change in either into a failure here.

        Provisional.  Comparing two whole surveys under a statistical tolerance
        is what remains available while the two engines cannot be held to the
        same answer piece by piece.  Once the host implementation is the
        definition and the device is checked against it component by component,
        as ``test_masked_sweep`` checks the branch-score parts, this test has
        nothing left to say and should go.
        """
        cpu, gpu = both
        common = set(cpu.elites) & set(gpu.elites)
        assert len(common) / min(cpu.n_filled, gpu.n_filled) > 0.7
        d = np.array([gpu.elites[k].logL - cpu.elites[k].logL for k in common])
        assert np.median(np.abs(d)) < 3.5


# ---- parallelism, asked separately -----------------------------------------

@pytest.mark.skipif(not _CUDA, reason="CUDA required")
@pytest.mark.slow
class TestWalkerCountOnOneEngine:
    """One engine at one walker against the same engine at many.

    A difference that shows up only with many walkers points at the batched
    place, at the age of the key list, or at the per-walker generator state,
    and not at the walk itself.

    The device draws its parent niches once per batch, and the number of passes
    sharing a draw is ``checkpoint_every`` over the pass size.  At the default
    checkpoint the one-walker arm would run 4096 passes per draw against the
    many-walker arm's 8, which costs it about a quarter of its niches, so the
    one-walker arm sets a checkpoint of its own.  See D-087.

    The two arms still differ in that respect, 1024 passes per draw against 8.
    Matching them would need a checkpoint of 8 on the one-walker arm, and the
    halt reads a trailing window of ``gate_window`` checkpoints, so that arm
    would then halt after about 80 variations.  1024 is the largest value that
    neither starves the halt nor reaches the staleness warning.

    The rest of the difference is inherent to running in parallel.  At a fixed
    budget of variations, 512 walkers take about 117 sequential passes where one
    walker takes 60000, so the many-walker arm chains outward far less.  The
    bounds below are measured over eight seeds, not aspirational.
    """

    @pytest.fixture(scope="class")
    def pair(self, setup):
        from hifuku.gpu_walk import run_archive_gpu
        s = setup
        common = dict(cell=0.08, logl_margin=40.0, seed=0, n_iters=60000,
                      walk_steps=1)
        one = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                              [s["r1"]], s["triangle"], s["tt"],
                              n_walkers=1, checkpoint_every=1024, **common)
        many = run_archive_gpu(s["r1"], s["r2"], s["r3"], s["aln"], s["model"],
                               [s["r1"]], s["triangle"], s["tt"],
                               n_walkers=512, checkpoint_every=4096, **common)
        return one.archive, many.archive

    def test_both_fill_the_chart(self, pair):
        one, many = pair
        assert one.n_filled > 5 and many.n_filled > 5

    def test_coverage_is_comparable(self, pair):
        """A batched place that dropped candidates would show up here.

        Eight seeds: 0.69 to 1.01, mean 0.84, sd 0.09.
        """
        one, many = pair
        assert 0.5 < many.n_filled / one.n_filled < 1.3

    def test_the_best_tree_is_comparable(self, pair):
        # Eight seeds: at most 0.0116 nats.
        one, many = pair
        assert abs(one.best_logL() - many.best_logL()) < 0.05

    def test_the_shared_niches_agree_on_elevation(self, pair):
        """Eight seeds: median |delta| 1.06 to 1.95 nats.

        The guard is a fraction of the smaller archive rather than a count, so
        that a change in seeding or in the search budget does not read as a
        disagreement between the two walker counts.  Provisional, for the reason
        given on the same test in ``TestSingleWalkerComparison``.
        """
        one, many = pair
        common = set(one.elites) & set(many.elites)
        assert len(common) / min(one.n_filled, many.n_filled) > 0.7
        d = np.array([many.elites[k].logL - one.elites[k].logL for k in common])
        assert np.median(np.abs(d)) < 3.5
