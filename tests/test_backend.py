"""What a backend is, asked of every backend.

The driver is written once against the :class:`~hifuku.backend.Backend`
protocol.  A backend that meets the protocol therefore runs correctly, and one
that does not is a defect in the backend rather than in the driver.  This file
states what the protocol requires, and the ``backend`` fixture runs every test
in it against each available backend.

This is the core.  ``test_cpu_backend`` and ``test_gpu_backend`` hold only what
is true of one backend and not the other: the capabilities each declares, the
structures only one of them has, and the failure modes only one of them can
reach.  A test that would read the same on both belongs here, where it runs on
both, rather than in either of those.

That division is a statement about the API as much as about the tests.  A
behavior that can only be asked of one backend is either genuinely particular to
it, such as a device synchronizing, or a place where the protocol has not
settled what it promises.  Adding a test to one of the halo files is worth a
moment's thought about which of the two it is.
"""
from __future__ import annotations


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

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402
from tests.scheduling import shared_object  # noqa: E402

_BACKENDS = ["cpu"]
if _CUDA:
    _BACKENDS.append("cuda")
from tests.wgsl_support import device_reason  # noqa: E402

if device_reason() is None:
    _BACKENDS.append("wgsl")


def _make_backend(name):
    if name == "cpu":
        return CpuBackend()
    if name == "wgsl":
        from hifuku.wgsl.backend import WgslBackend
        return WgslBackend()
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


def _params(backend, ctx, **kw):
    """Resolved parameters, then sized by the engine as the driver sizes them.

    A backend that leaves its walker count to the device answers with a number
    only once it has a gene to measure against, so a test that drives the
    protocol by hand asks in the same order the driver does.
    """
    base = dict(cell=0.125, n_iters=4096, seed=0, logl_margin=15.0,
                checkpoint_every=512, halt=False)
    base.update(kw)
    return backend.fit(ctx, ArchiveParams.resolve(backend.caps.defaults, base))


def _started(backend, ctx, **kw):
    """A handle with the archive seeded and one batch placed."""
    handle = backend.prepare(ctx, _params(backend, ctx, **kw))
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


def test_every_engine_declares_the_precision_of_what_it_stores(backend):
    """A record copies these, and a comparison between records reads them."""
    precision = backend.caps.precision
    assert set(precision) == {"logL", "z", "lam", "edge_len"}
    from hifuku.precision import FLOAT_TYPES
    assert set(precision.values()) <= set(FLOAT_TYPES)


def test_capability_defaults_name_real_parameters(backend):
    """A default that is not a field would silently control nothing."""
    import dataclasses
    known = {f.name for f in dataclasses.fields(ArchiveParams)}
    assert set(backend.caps.defaults) <= known
    ArchiveParams.resolve(backend.caps.defaults)      # must not raise


def test_a_stated_walker_count_is_kept_and_not_probed(backend, ctx, monkeypatch):
    """The fit settles the cadence of a stated count without timing passes."""
    from hifuku import walker_probe
    monkeypatch.setattr(walker_probe, "pass_rate",
                        lambda *a: pytest.fail("a stated walker count was probed"))
    fitted = backend.fit(ctx, ArchiveParams.resolve(backend.caps.defaults, {
        "cell": 0.125, "n_iters": 4096, "seed": 0, "n_walkers": 24}))
    assert fitted.n_walkers == 24 and not fitted.needs_fitting


def test_prepare_runs_no_survey_work(backend, ctx):
    handle = backend.prepare(ctx, _params(backend, ctx))
    assert backend.read_stats(handle).n_keys == 0


def test_seed_fills_at_least_one_niche(backend, ctx):
    handle = backend.prepare(ctx, _params(backend, ctx))
    backend.seed(handle)
    backend.sync()
    stats = backend.read_stats(handle)
    assert stats.n_keys >= 1
    assert np.isfinite(stats.best)


def test_submit_batch_makes_progress(backend, ctx):
    handle = backend.prepare(ctx, _params(backend, ctx))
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
    handle = backend.prepare(ctx, _params(backend, ctx))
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
    """The driver appends what this returns to the list it already holds.

    A key returned twice would be drawn from twice as often as its neighbors,
    which biases parent selection.  A key never returned is a niche the search
    cannot start from.  So the slice has to be exactly what is new, and it has
    to be disjoint from what the caller already has.
    """
    handle = _started(backend, ctx)
    first = backend.read_keys(handle, 0)
    n_first = backend.read_stats(handle).n_keys
    assert backend.read_keys(handle, n_first).size == 0

    backend.submit_batch(handle, first, 512, float("-inf"))
    backend.sync()
    fresh = backend.read_keys(handle, n_first)
    n_now = backend.read_stats(handle).n_keys
    assert fresh.size == n_now - n_first
    assert not np.intersect1d(fresh, first).size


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
    want_leaves = len(ctx.start_trees[0].leaf_labels)
    assert len(trees) == backend.read_stats(handle).n_keys
    for key, tree in trees.items():
        assert isinstance(key, tuple) and len(key) == 2
        assert all(isinstance(v, (int, np.integer)) for v in key)
        assert isinstance(tree, HifukuTree)
        # Every elite covers the surveyed gene.  A tree over fewer taxa would
        # carry a larger likelihood for that reason alone and hold its niche
        # without deserving it.
        assert tree.n_leaves == want_leaves


def test_read_trees_is_a_snapshot(backend, ctx):
    """Later work does not reach back into a mapping already handed out.

    The driver reads the trees at a checkpoint and keeps them while the next
    chunk runs.  A mapping that grew underneath it would report a state that
    never existed at any one moment.
    """
    handle = _started(backend, ctx)
    snapshot = backend.read_trees(handle)
    n_before = len(snapshot)
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    backend.sync()
    assert len(snapshot) == n_before
    assert len(backend.read_trees(handle)) >= n_before


def test_read_elites_is_a_snapshot(backend, ctx):
    """The driver builds the landscape row from the elites while the next
    chunk runs, so later work must not change the arrays it holds."""
    handle = _started(backend, ctx)
    ij, logl = backend.read_elites(handle)
    kept_ij, kept_logl = ij.copy(), logl.copy()
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512,
                         float("-inf"))
    backend.sync()
    assert np.array_equal(ij, kept_ij)
    assert np.array_equal(logl, kept_logl)
    assert backend.read_elites(handle)[1].size >= kept_logl.size


def test_finalize_returns_the_archive(backend, ctx):
    handle = _started(backend, ctx)
    archive = backend.finalize(handle)
    assert isinstance(archive, EliteArchive)
    assert archive.n_filled == backend.read_stats(handle).n_keys
    assert archive.n_filled == len(archive.keys)


def test_every_elite_keeps_its_place_within_its_niche(backend, ctx):
    """Each elite carries the chart coordinates that placement gave it, which
    lie within its niche and are not the niche's center."""
    handle = _started(backend, ctx)
    archive = backend.finalize(handle)
    off_center = 0
    for (i, j), elite in archive.elites.items():
        assert elite.lam is not None, (i, j)
        for k, lam in zip((i, j), elite.lam):
            lo = archive.origin + k * archive.cell
            # The niche is the floor of the same value, so the place is in
            # it; a margin covers the sum of a float-float pair.
            assert lo - 1e-12 <= lam <= lo + archive.cell + 1e-12, ((i, j), elite.lam)
            off_center += abs(lam - (lo + archive.cell / 2)) > 1e-6
    assert off_center > 0


def test_the_floor_admits_nothing_new(backend, ctx):
    handle = backend.prepare(ctx, _params(backend, ctx))
    backend.seed(handle)
    backend.sync()
    before = backend.read_stats(handle).n_keys
    backend.submit_batch(handle, backend.read_keys(handle, 0), 512, 1.0e9)
    backend.sync()
    assert backend.read_stats(handle).n_keys == before


# ---- the driver over each backend ------------------------------------------

def test_the_driver_runs_the_backend_end_to_end(backend, ctx):
    result = run_survey(backend, ctx, _params(backend, ctx), monitor=False)
    assert isinstance(result, ArchiveResult)
    assert result.archive.n_filled > 0
    assert result.history.shape[1] == 5
    assert result.history[0][0] == 0


def test_a_monitor_sees_every_checkpoint(backend, ctx):
    seen = []
    run_survey(backend, ctx, _params(backend, ctx, n_iters=2048),
               monitor=lambda iters, n_filled: seen.append((iters, n_filled)))
    assert seen
    assert [i for i, _ in seen] == sorted(i for i, _ in seen)
    assert all(n > 0 for _, n in seen)


def test_an_unknown_monitor_name_raises_on_every_backend(backend, ctx):
    with pytest.raises(ValueError, match="nope"):
        run_survey(backend, ctx, _params(backend, ctx), monitor=lambda nope: None)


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


#: Niche side for the reproducibility runs.  These tests exist to catch a survey
#: that depends on the order a device happens to append its keys, so the run
#: wants many niches claimed at once rather than a few.  This cell fills 564 on
#: the synthetic triple where 0.08 fills 29, and it runs faster, because the
#: variation count is what costs and not the niche count.
#:
#: Both cells were measured against the regression these tests guard: with the
#: sort removed from ``read_keys``, the key list, the slice order and the
#: archive digest all differ between runs at either cell.  The finer one is not
#: what makes the tests bite.  It races several hundred first insertions instead
#: of a couple of dozen, which is the condition the tests describe.
_CONCURRENT_CELL = 0.01

#: Fewest niches a reproducibility run must fill to be worth believing.  The
#: assertion guards the guard: if a later change to the moves or the gate makes
#: these runs fill fewer niches, the tests below would keep passing while
#: testing almost nothing, and this fails instead.
_MIN_NICHES_TO_RACE = 200


#: Budget each engine needs to fill enough niches to race.  The host draws a
#: parent for every variation and the device draws one per pass, so the host
#: reaches several hundred niches on a fifth of the budget.  Giving both the
#: larger figure spends twelve seconds a survey on the host to reach a count it
#: passed long before.
_RACING_BUDGET = {"cpu": 4000, "numba-cuda": 20000, "wgsl": 20000}


def _reproducibility_params(backend, ctx):
    return _params(backend, ctx, cell=_CONCURRENT_CELL, logl_margin=40.0,
                   n_iters=_RACING_BUDGET[backend.caps.name])


def test_the_same_seed_gives_the_same_archive(racing_pair):
    """A survey is a function of its inputs.

    The plan builds a task key from the run parameters and expects a worker on
    another host to rebuild the same result from the same plan.  A survey that
    varies between runs cannot support that.
    """
    first, second = racing_pair
    assert first["n_filled"] >= _MIN_NICHES_TO_RACE, first["n_filled"]
    assert first["digest"] == second["digest"]


class _RecordsKeys:
    """A backend that remembers every key slice it handed the driver.

    The driver keeps the key list to itself, so the only way to see what parent
    selection actually indexed is to record the slices as they are returned.
    Everything else is delegated to the real backend.
    """

    def __init__(self, inner):
        self._inner = inner
        self.slices = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def read_keys(self, handle, since):
        out = self._inner.read_keys(handle, since)
        self.slices.append(np.asarray(out).copy())
        return out

    @property
    def key_list(self):
        """The keys in the order the driver accumulated them."""
        present = [s for s in self.slices if s.size]
        return np.concatenate(present) if present else np.empty(0)


def _record_a_survey(backend, ctx):
    recorder = _RecordsKeys(type(backend)())
    result = run_survey(recorder, ctx,
                        _reproducibility_params(recorder, ctx), monitor=False)
    return recorder, result


@pytest.fixture
def racing_pair(backend, ctx, tmp_path_factory):
    """Two racing-budget surveys on the engine of ``backend``, each on a
    fresh backend and recorded by :class:`_RecordsKeys`.

    The two surveys run once per suite run for each engine.  Each test gets
    its own copy of what they gave: the key slices, the key list, the archive
    digest and the niche count of each run.
    """
    def build():
        runs = []
        for _ in range(2):
            recorder, result = _record_a_survey(backend, ctx)
            runs.append(dict(slices=recorder.slices, key_list=recorder.key_list,
                             digest=_archive_digest(result.archive),
                             n_filled=result.archive.n_filled))
        return runs
    return shared_object(tmp_path_factory,
                         f"test_backend-racing-{backend.caps.name}", build)


def test_the_key_list_the_driver_holds_is_ordered(racing_pair):
    """Parent selection indexes this list, so its order steers the search.

    A device appends a key from whichever thread wins the slot counter, so the
    order it stores is not the order it stores next time.  ``read_keys`` sorts
    each slice before returning it, which is what keeps the draw reproducible.
    Every slice of a whole run is checked, not only the first: the first slice
    of a survey holds the seed alone, and one key is sorted whatever the device
    did.
    """
    first, _second = racing_pair
    assert first["n_filled"] >= _MIN_NICHES_TO_RACE
    for i, keys in enumerate(first["slices"]):
        assert np.array_equal(keys, np.sort(keys)), f"slice {i} is unsorted"


def test_the_key_list_is_the_same_on_every_run(racing_pair):
    """The list parent selection indexes is a function of the run parameters.

    The archive digest sorts before it compares, so two runs can agree on it
    while having drawn different parents and taken different paths there.  This
    compares the list itself, position by position, which is what the driver
    indexes with its own generator.  A change to how the archive stores or
    returns keys has to keep this true or the search stops being reproducible,
    whatever the final archive looks like.
    """
    first, second = racing_pair
    assert first["n_filled"] >= _MIN_NICHES_TO_RACE
    assert np.array_equal(first["key_list"], second["key_list"])


# ---- what replaced the whole-survey comparison -----------------------------
#
# Two classes here compared whole surveys under statistical tolerance bands:
# both engines at one walker, and one engine at one walker against many.  They
# existed while the device could not be held to the host's answer piece by
# piece, so a distribution over a whole survey was the only thing left to
# compare.
#
# The device is now checked component by component against the host, which is a
# stronger statement and a much narrower one:
#
#   test_masked_sweep                 the branch-score parts of one tree against
#                                     one anchor, on every ordered NCLDV marker
#                                     pair, to float64 round-off
#   test_branch_score_from_scratch    the scalars a sweep reads equal the ones
#                                     the host computes from the same tree
#   test_clade_value_sweep            the clade values those parts are keyed by
#   test_pairwise_leaf_sets           placement and log-likelihood against the
#                                     host on a chart with no core taxon set
#   test_gpu_archive                  the batched place under contention, which
#                                     is what the walker-count comparison
#                                     watched for
#
# The protocol tests above run on both backends and cover determinism under a
# seed and the order of the key list.  A tolerance band that admits a 40 percent
# difference in coverage cannot fail for a reason these do not already name,
# and it fails for reasons that are not defects: a change in seeding or in the
# search budget moves it.
#
# Ref: kuhner1994branch (the parts those component tests compare).
