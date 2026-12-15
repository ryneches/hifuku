"""The survey backend on a WebGPU device.

The protocol itself is checked in ``test_backend``, which runs its suite over
every backend.  What is left here is what only this engine claims: its sizing
from the binding limit, its single-batch seeding and resume, and its name.
"""
import numpy as np
import pytest

from hifuku.params import ArchiveParams
from tests.wgsl_support import needs_device

pytestmark = needs_device


def _params(**kw):
    base = dict(cell=0.125, n_iters=1024, seed=0, logl_margin=15.0,
                checkpoint_every=256, halt=False)
    base.update(kw)
    return ArchiveParams(**base)


def _backend():
    from hifuku.wgsl.backend import WgslBackend
    return WgslBackend()


def test_the_device_name_selects_the_backend():
    from hifuku.survey_io import _resolve_backend
    from hifuku.wgsl.backend import WgslBackend
    assert isinstance(_resolve_backend("wgsl"), WgslBackend)


def test_the_provenance_of_a_wgsl_run_names_its_adapter_and_no_cuda():
    """Two runs that disagree should say which machines did the work."""
    import wgpu
    from hifuku.framework import _device_arch
    from hifuku.survey_io import _provenance
    from hifuku.wgsl.device import adapter_summary
    record = _provenance("wgsl", "tester")
    assert record["cuda_version"] == "none"
    assert record["wgsl_adapter"] == f"{adapter_summary()}; wgpu {wgpu.__version__}"
    assert _device_arch("wgsl") == adapter_summary()


def test_a_wgsl_read_is_never_free_so_memory_is_not_unified():
    """Every read maps a staging buffer, so a ``trees`` monitor costs a copy
    on any adapter, and the driver should warn of it."""
    assert _backend().caps.unified_memory is False


def test_a_tally_of_the_wrong_shape_is_refused():
    from hifuku.constants import MOVE_COUNTERS
    from hifuku.wgsl.archive import WgslArchive
    arch = WgslArchive(n_niche=16, capacity=4, state_dim=12, n_cand=4)
    with pytest.raises(ValueError, match="tally"):
        arch.set_counters(0.0, np.zeros((4, len(MOVE_COUNTERS) - 1), np.int64))


def test_a_chunk_reads_the_claimed_slot_count_once(ctx, monkeypatch):
    """A pass checks its parent slots against the claimed count; a chunk of
    many passes reads that count from the device once."""
    from hifuku.wgsl.archive import WgslArchive
    backend = _backend()
    handle = backend.prepare(ctx, _params(n_walkers=4, walk_steps=1, n_iters=64))
    backend.seed(handle)
    keys = backend.read_keys(handle, 0)
    reads = []
    real = WgslArchive.occupied_slots
    monkeypatch.setattr(WgslArchive, "occupied_slots",
                        lambda self: reads.append(1) or real(self))
    backend.submit_batch(handle, keys, 4 * 1 * 6, float("-inf"))
    assert len(reads) == 1


def test_the_cli_stops_at_once_when_no_webgpu_device_is_there(monkeypatch, capsys):
    import hifuku.wgsl.device as device
    from hifuku.cli import _resolve_device

    def none():
        raise RuntimeError("wgpu found no adapter other than OpenGL")
    monkeypatch.setattr(device, "default_device", none)
    with pytest.raises(SystemExit) as stop:
        _resolve_device("wgsl")
    assert stop.value.code == 1
    assert "error:" in capsys.readouterr().err


def test_the_cli_warns_of_a_software_adapter(monkeypatch, capsys):
    import types
    import hifuku.wgsl.device as device
    from hifuku.cli import _resolve_device
    fake = types.SimpleNamespace(adapter=types.SimpleNamespace(
        info={"adapter_type": "CPU", "device": "llvmpipe", "backend_type": "Vulkan"}))
    monkeypatch.setattr(device, "default_device", lambda: fake)
    assert _resolve_device("wgsl") == "wgsl"
    assert "software" in capsys.readouterr().err


def test_the_backend_records_the_precision_of_what_it_stores():
    caps = _backend().caps
    assert caps.name == "wgsl"
    assert caps.precision == {"logL": "float32", "z": "float-float",
                              "lam": "float-float", "edge_len": "float32"}


def test_fit_keeps_every_walker_buffer_within_one_binding(ctx, monkeypatch):
    """A small binding limit makes the matrices of a few walkers the bound."""
    import hifuku.wgsl.backend as wb
    params = ArchiveParams.resolve(_backend().caps.defaults,
                                   dict(cell=0.125, n_iters=1024, halt=False))
    per_walker = max(wb._walker_bytes(ctx, params.walk_steps).values())
    monkeypatch.setattr(wb, "storage_limit", lambda: 5 * per_walker + 7)
    fitted = _backend().fit(ctx, params)
    assert fitted.n_walkers == 5


def test_the_walker_sizes_count_the_peel_state_and_the_step_history(ctx):
    """The incremental walk keeps a peel state of about a quarter of the
    partials at 4 states, and a history of each node's edge and children."""
    import hifuku.wgsl.backend as wb
    from hifuku.wgsl.walker import peel_state_words
    tree = ctx.start_trees[0]
    sizes = wb._walker_bytes(ctx, 2)
    P = int(ctx.alignment.patterns.shape[1])
    assert sizes["peel state"] == 4 * peel_state_words(tree.n_leaves, P)
    assert sizes["step history"] == 4 * 4 * tree.n_nodes


def test_a_stated_walker_count_past_the_binding_limit_is_refused(ctx, monkeypatch):
    import hifuku.wgsl.backend as wb
    per_walker = max(wb._walker_bytes(ctx, 2).values())
    monkeypatch.setattr(wb, "storage_limit", lambda: 2 * per_walker)
    backend = _backend()
    with pytest.raises(ValueError, match="binding"):
        backend.prepare(ctx, _params(n_walkers=64, walk_steps=2))


@pytest.fixture
def small_device(monkeypatch):
    """A device that runs out of memory past a total, as a driver reports it.

    WebGPU reports no device memory, so the engine learns the limit only from
    an allocation that fails.  Each Resident counts what it holds; one that
    would pass the total raises GPUOutOfMemoryError, and release frees it.
    """
    import wgpu
    from hifuku.wgsl.resident import Resident

    held = {"bytes": 0, "total": None, "refused": []}
    real_alloc, real_release = Resident.alloc, Resident.release

    def alloc(self, name, dtype, shape, fill=None):
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        if held["total"] is not None and held["bytes"] + nbytes > held["total"]:
            held["refused"].append(nbytes)
            raise wgpu.GPUOutOfMemoryError(f"out of memory for {name}")
        real_alloc(self, name, dtype, shape, fill)
        held["bytes"] += nbytes
        self._held = getattr(self, "_held", 0) + nbytes

    def release(self):
        held["bytes"] -= getattr(self, "_held", 0)
        self._held = 0
        real_release(self)

    monkeypatch.setattr(Resident, "alloc", alloc)
    monkeypatch.setattr(Resident, "release", release)
    return held


def test_fit_halves_the_walker_count_until_the_walkers_allocate(ctx, small_device):
    import hifuku.wgsl.backend as wb
    params = ArchiveParams.resolve(_backend().caps.defaults,
                                   dict(cell=0.125, n_iters=1024, halt=False))
    per_walker = sum(wb._walker_bytes(ctx, params.walk_steps).values())
    small_device["total"] = 10 * per_walker
    fitted = _backend().fit(ctx, params)
    assert fitted.n_walkers <= 10
    assert fitted.n_walkers * 2 > 10 or fitted.n_walkers == wb.ARCHIVE_WALK_M
    assert small_device["refused"]
    assert small_device["bytes"] == 0          # the probe gave its memory back


def test_fit_refuses_when_one_walker_does_not_allocate(ctx, small_device):
    small_device["total"] = 1000
    params = ArchiveParams.resolve(_backend().caps.defaults,
                                   dict(cell=0.125, n_iters=1024, halt=False))
    with pytest.raises(ValueError, match="one walker"):
        _backend().fit(ctx, params)


def test_prepare_halves_the_pool_until_it_allocates(ctx, small_device):
    """The pool's capacity is what the run can reach; on a device that cannot
    hold that much, it shrinks, and never below the seeds."""
    from hifuku.walk_state import state_dim
    backend = _backend()
    params = _params(n_walkers=4, walk_steps=1, n_iters=200000, cell=0.02)
    sdim = state_dim(ctx.start_trees[0].n_nodes)
    small_device["total"] = 16 * 1024 * 1024
    handle = backend.prepare(ctx, params)
    assert handle.archive.capacity < params.variation_budget + 1
    assert handle.archive.capacity * 4 * sdim < small_device["total"]
    assert small_device["refused"]


def test_prepare_refuses_a_stated_walker_count_the_device_cannot_hold(ctx, small_device):
    """A stated shape is refused, not lowered, as on the CUDA engine."""
    import hifuku.wgsl.backend as wb
    per_walker = sum(wb._walker_bytes(ctx, 2).values())
    small_device["total"] = 4 * per_walker
    with pytest.raises(ValueError, match="64 walkers"):
        _backend().prepare(ctx, _params(n_walkers=64, walk_steps=2, n_iters=256))
    assert small_device["bytes"] == 0


def test_a_resume_of_more_elites_than_one_pass_places_them_all(ctx):
    """Four walkers of one step write four candidates; a resume of more elites
    places them in one batch, as the CUDA engine does."""
    from hifuku.driver import run_survey
    backend = _backend()
    params = _params(n_walkers=4, walk_steps=1, checkpoint_every=4, n_iters=256,
                     cell=0.02, logl_margin=200.0, force_full_run=True)
    first = run_survey(backend, ctx, params, monitor=False)
    assert first.archive.n_filled > 4
    again = run_survey(_backend(), ctx, ArchiveParams(**{**params.__dict__, "n_iters": 4}),
                       monitor=False, resume=first.snapshot)
    assert set(first.archive.keys) <= set(again.archive.keys)


def test_two_surveys_of_one_seed_are_the_same(ctx):
    from hifuku.driver import run_survey
    params = _params(n_walkers=8, walk_steps=2, n_iters=256, checkpoint_every=64)
    a = run_survey(_backend(), ctx, params, monitor=False)
    b = run_survey(_backend(), ctx, params, monitor=False)
    assert a.archive.keys == b.archive.keys
    for key in a.archive.keys:
        assert a.archive.elites[key].logL == b.archive.elites[key].logL
        assert a.archive.newick_at(key) == b.archive.newick_at(key)
    np.testing.assert_array_equal(a.snapshot.rng["device"], b.snapshot.rng["device"])


def _seed_candidates(archive, n: int) -> tuple:
    """The niche, fitness and place ``(z, lambda1, lambda2)`` of candidates 0
    to n - 1."""
    from hifuku.wgsl.archive import _places_of
    r, c = archive.resident, archive._cand
    niche = r.read("cand", c["C_NICHE"], c["C_NICHE"] + n).view(np.int32)
    fit = r.read("cand", c["C_FIT"], c["C_FIT"] + n).view(np.float32)
    return niche, fit, _places_of(r.read("cand", c["C_PLACE"], c["C_PLACE"] + 6 * n))


def _reachable(lam: float, bound: float, origin: float, cell: float) -> range:
    """The cell indices of every coordinate within ``bound`` of ``lam``."""
    return range(int(np.floor((lam - bound - origin) / cell)),
                 int(np.floor((lam + bound - origin) / cell)) + 1)


def test_the_device_scores_each_seed_as_the_host_does_within_its_precision(ctx):
    """The walk's kernels score each start tree.  Against the host's reading,
    each fitness is within the walker bound, each residual within the
    float-float bound, and each niche is a cell that the host's coordinates
    reach within the float-float bound on them.  An anchor lies on a corner
    of the grid, so its cell is decided by rounding.  More start trees than
    walkers go through the walkers in groups, and the pool keeps the best
    tree of each niche."""
    import copy
    import dataclasses
    from hifuku.archive import locate_tree
    from hifuku.precision import lambda_tolerance, z_squared_tolerance
    from hifuku.pruning import log_likelihood
    from tests.test_wgsl_walker_likelihood import _bound

    # An anchor, a tree inside the chart with a residual (the anchor with two
    # taxa exchanged), and a second anchor.
    inside = copy.deepcopy(ctx.start_trees[0])
    inside.names[0], inside.names[3] = inside.names[3], inside.names[0]
    trees = [ctx.start_trees[0], inside, ctx.anchors[1]]
    seeded = dataclasses.replace(ctx, start_trees=trees)
    params = _params(n_walkers=2, walk_steps=1)
    backend = _backend()
    handle = backend.prepare(seeded, params)
    backend.seed(handle)
    n_off, n_side, _lo, _sink = handle.grid
    origin, cell = handle.params.origin, handle.params.cell
    niche, fit, place = _seed_candidates(handle.archive, len(trees))
    for i, tree in enumerate(handle.canon_seeds):
        lam1, lam2, _z = locate_tree(tree, seeded.taxon_table, seeded.triangle)
        logl = float(log_likelihood(tree, seeded.alignment, seeded.model))
        assert abs(float(fit[i]) - logl) <= _bound(tree, seeded.alignment, seeded.model), i
        z2, bound = z_squared_tolerance(tree, seeded.triangle, seeded.taxon_table,
                                        "float-float", "float64")
        assert abs(place[i, 0] ** 2 - z2) <= bound, i
        _lam, lam_bound = lambda_tolerance(tree, seeded.triangle, seeded.taxon_table,
                                           "float-float", "float64")
        # The stored chart coordinates are the host's, within the precision.
        assert abs(place[i, 1] - lam1) <= lam_bound, i
        assert abs(place[i, 2] - lam2) <= lam_bound, i
        ci, cj = divmod(int(niche[i]), n_side)
        assert ci - n_off in _reachable(lam1, lam_bound, origin, cell), i
        assert cj - n_off in _reachable(lam2, lam_bound, origin, cell), i
    # Each niche holds its best candidate.
    best = {}
    for i in range(len(trees)):
        best[int(niche[i])] = max(best.get(int(niche[i]), -np.inf), float(fit[i]))
    n = handle.archive.occupied_slots()
    pool = dict(zip(handle.archive.read("niche", 0, n).tolist(),
                    handle.archive.read("fitness", 0, n).tolist()))
    assert pool == best
    handle.archive.resident.release()
