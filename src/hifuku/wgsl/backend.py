"""The survey backend on a WebGPU device.

:class:`WgslBackend` runs the elite-archive survey through the shared driver
on any GPU that WebGPU reaches: Metal, Vulkan or Direct3D 12.  The survey
bookkeeping is :class:`~hifuku.device_backend.DeviceBackend`'s; this module
supplies the device: the elite pool of :class:`~hifuku.wgsl.archive.WgslArchive`
and the walkers of :class:`~hifuku.wgsl.walk.WgslWalk`.

The walker generators are seeded as the CUDA engine seeds them, so a survey of
one seed draws one generator stream on both engines, and a snapshot of either
resumes on the other.

This module needs the extra ``hifuku[wgsl]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hifuku.backend import Capabilities, RunContext
from hifuku.constants import ARCHIVE_WALK_K, ARCHIVE_WALK_M, QUARTET_N
from hifuku.device_backend import DeviceBackend, DeviceHandle, seed_state
from hifuku.params import AUTO, GpuParams
from hifuku.wgsl.device import storage_limit, workgroup_limit

_DEFAULTS = {"n_walkers": AUTO, "walk_steps": ARCHIVE_WALK_K, "checkpoint_every": AUTO}
#: Slots one readback copies at a time, as in the CUDA backend.
_READBACK_SLOTS = 256


@dataclass(kw_only=True)
class WgslHandle(DeviceHandle):
    """The elite pool and the walkers of one survey on the device."""

    archive: Any
    walk: Any


def _walker_bytes(ctx: RunContext, walk_steps: int) -> dict:
    """The bytes one walker adds to each of the largest bindings of a pass.

    A binding holds one buffer for every walker, so each of these times the
    walker count must stay within the storage limit of one binding.
    """
    from hifuku.metric import QuartetMetric
    from hifuku.wgsl.placement import column_words
    from hifuku.wgsl.walker import peel_state_words
    tree = ctx.start_trees[0]
    L, N = tree.n_leaves, tree.n_nodes
    S = int(ctx.model.n_states)
    P = int(ctx.alignment.patterns.shape[1])
    sizes = {
        "transition matrices": 4 * N * S * S,
        "partial likelihoods": 4 * max(L - 2, 1) * S * P,
        "peel state": 4 * peel_state_words(L, P),
        "candidate states": 4 * 4 * N * walk_steps,
        "walker states": 4 * 4 * N,
        # Each node's edge length and two children at the step before, and
        # its rebuild flag: four words per node, in three bindings.
        "step history": 4 * 4 * N,
    }
    if isinstance(getattr(ctx.triangle, "tree_metric", None), QuartetMetric):
        # The placement sample has at most the cap of quartets when the
        # driver has not set it yet.
        sizes["quartet columns"] = 4 * column_words(ctx.quartet_n or QUARTET_N)
    return sizes


def _probe(walkers: int, sizes: dict) -> None:
    """Allocate the walkers' largest buffers once, and give them back.

    Raises ``wgpu.GPUOutOfMemoryError`` when the device cannot hold them.
    """
    from hifuku.wgsl.resident import Resident
    r = Resident()
    try:
        for i, nbytes in enumerate(sizes.values()):
            r.alloc(f"probe{i}", np.uint32, (-(-walkers * nbytes // 4),))
    finally:
        r.release()


def _device_identity() -> str:
    """The adapter, for the walker probe's cache: its device, vendor,
    architecture, backend and driver description, and the wgpu version."""
    import wgpu

    from hifuku.wgsl.device import default_device
    info = default_device().adapter.info
    return " / ".join(str(info.get(k, "")) for k in (
        "device", "vendor", "architecture", "backend_type", "description")) + (
        f" / wgpu {wgpu.__version__}")


class WgslBackend(DeviceBackend):
    """Run the survey on a WebGPU device through the shared driver."""

    def __init__(self, gpu_params: GpuParams | None = None):
        super().__init__(gpu_params)
        self.caps = Capabilities(name="wgsl",
                                 # Every read maps a staging buffer, whatever
                                 # the adapter, so a read is never free.
                                 unified_memory=False,
                                 defaults=dict(_DEFAULTS),
                                 can_read_trees=True,
                                 # The pool stores each fitness and each branch
                                 # length as float32, and each residual and
                                 # chart coordinate as a float-float pair.
                                 precision={"logL": "float32", "z": "float-float",
                                            "lam": "float-float", "edge_len": "float32"},
                                 # The same host generator and the same
                                 # xoroshiro128+ word pair per walker.
                                 resumes_from=("numba-cuda",))

    # -- setup ------------------------------------------------------------

    def fit(self, ctx: RunContext, params):
        """Size the walker count to the device's bindings and its throughput.

        WebGPU reports no device memory.  The bound starts at the largest
        count whose per-walker buffers stay within one storage binding and
        whose walkers stay within one dispatch dimension, capped at
        ``ARCHIVE_WALK_M``.  The walkers' largest buffers are then allocated,
        and the bound is halved on each out-of-memory error until they
        allocate.  The walker probe (:mod:`hifuku.walker_probe`) then times
        passes at counts up to the bound, and the fit keeps the smallest
        count near the best throughput.  A count the caller stated is not
        measured; ``prepare`` refuses it if the device cannot hold it.
        """
        if not params.needs_fitting:
            return params
        if params.n_walkers != AUTO:
            # Only the cadence is left to settle, from the stated count.
            return params.fitted(params.n_walkers)
        if not ctx.start_trees:
            raise ValueError("a survey needs at least one start tree to seed")
        import wgpu

        limit = storage_limit()
        sizes = _walker_bytes(ctx, params.walk_steps)
        per_walker = max(sizes.values())
        walkers = min(ARCHIVE_WALK_M, workgroup_limit(), limit // per_walker)
        if walkers < 1:
            raise ValueError(f"one walker needs {per_walker} bytes in one binding, and "
                             f"this device's bindings hold {limit}")
        # WebGPU reports no device memory, so the count is found by allocating
        # the walkers' largest buffers, halving it on each out-of-memory error.
        while True:
            try:
                _probe(walkers, sizes)
                break
            except wgpu.GPUOutOfMemoryError:
                if walkers == 1:
                    raise ValueError(
                        f"one walker's buffers ({sum(sizes.values())} bytes) do not "
                        f"allocate on this device") from None
                walkers //= 2
        from hifuku.walker_probe import gene_shape, probe
        walkers = probe(self, ctx, params, walkers, engine="wgsl",
                        device=_device_identity(), shape=gene_shape(ctx, params))
        return params.fitted(int(walkers))

    def _allocate(self, ctx: RunContext, params, common: dict,
                  n_restored: int) -> WgslHandle:
        """Make the elite pool and the walkers, and seed the walker generators."""
        from hifuku.walk_state import state_dim
        from hifuku.wgsl.archive import WgslArchive
        from hifuku.wgsl.walk import WgslWalk
        from hifuku.wgsl.xoroshiro import initial_states

        M, K = params.n_walkers, params.walk_steps
        limit = storage_limit()
        for what, nbytes in _walker_bytes(ctx, K).items():
            if M * nbytes > limit:
                raise ValueError(
                    f"the {what} of {M} walkers need {M * nbytes} bytes, and one "
                    f"storage binding of this device holds {limit}.  Lower n_walkers.")
        n_off, n_side, _grid_lo, sink = common["grid"]
        sdim = state_dim(common["n_nodes"])
        n_seeds = len(common["canon_seeds"])
        # The pool holds what the run can reach: each seed, each restored elite
        # and one niche per variation, within what one binding holds.
        reachable = params.variation_budget + n_seeds + n_restored
        capacity = min(reachable, limit // (4 * sdim))
        if capacity < n_seeds + n_restored:
            raise ValueError(f"the pool would hold {capacity} trees, fewer than the "
                             f"{n_seeds + n_restored} seeds and restored elites; one "
                             f"storage binding of this device holds {limit} bytes")
        # A seed or resume placement is one batch, as on the CUDA engine, so the
        # candidate buffer holds the largest of the three.  WebGPU reports no
        # device memory, so a pool the device cannot hold is halved until it
        # allocates, but never below the trees it must place.
        import wgpu

        needed = n_seeds + n_restored
        while True:
            try:
                archive = WgslArchive(n_niche=n_side * n_side + 1, capacity=capacity,
                                      state_dim=sdim,
                                      n_cand=max(M * K, n_seeds, n_restored))
                break
            except wgpu.GPUOutOfMemoryError:
                if capacity <= needed:
                    raise ValueError(
                        f"a pool of {capacity} trees of {sdim} words, the seeds and "
                        f"restored elites, does not allocate on this device") from None
                capacity = max(needed, capacity // 2)
        r1, r2, r3 = common["anchors"]
        # For a quartet chart, the anchor distances on the placement taxa of
        # the gene place the walkers and set the extent of the grid, as in
        # prepare.
        placement = common["placement"]
        extent = self._extent(ctx, params.origin,
                              None if placement is None else placement.triangle)
        try:
            walk = WgslWalk(archive, common["canon_seeds"][0], (r1, r2, r3),
                            ctx.triangle, ctx.alignment, ctx.model, params, M, K,
                            params.cell, params.origin, extent,
                            arithmetic=archive.arithmetic, placement=placement)
        except wgpu.GPUOutOfMemoryError:
            archive.resident.release()
            raise ValueError(
                f"the buffers of {M} walkers do not allocate on this device beside a "
                f"pool of {capacity} trees.  Lower n_walkers, or leave it to the "
                f"engine.") from None
        walk.set_rng(initial_states(M, params.seed))
        return WgslHandle(**common, archive=archive, walk=walk)

    # -- the engine -------------------------------------------------------

    def seed(self, handle: WgslHandle) -> None:
        """Place the start trees without the gate, scored on the device.

        The walk's kernels give each start tree its fitness, its niche and
        its residual, as they give them to each candidate of a pass.  The
        browser seeds with the same kernels, so the two seed the same pool,
        bit for bit.  The values differ from those of the host engines by the
        rounding of the device's arithmetic.  The precision of each value is
        in ``caps.precision``.  A start tree off the device's grid is not
        placed, as on the other engines.
        """
        states = [seed_state(tree, handle.n_nodes, handle.n_leaves)
                  for tree in handle.canon_seeds]
        handle.walk.place_trees(np.asarray(states, dtype=np.float32))
        if handle.archive.occupied_slots() == 0:
            raise ValueError("no seed tree landed on the device allocation")

    def _place(self, handle: WgslHandle, niches, fits, states, places) -> None:
        handle.archive.place_candidates(niches, fits, states, places, sink=handle.grid[3])

    def _launch(self, handle: WgslHandle, slots, parent_niches, logl_floor: float,
                top_band: float) -> None:
        """Run each pass of the chunk as one submission, and wait for it.

        A pass is about ten dispatches per step.  One submission per pass,
        not per chunk, keeps each submission short, because a browser or the
        Metal and Direct3D 12 drivers stop a GPU task that runs too long.
        The parents of the chunk were drawn from slots claimed before it, so
        the count of claimed slots that checks them is read once.
        """
        walk = handle.walk
        claimed = handle.archive.occupied_slots()
        for b in range(slots.shape[0]):
            handle.archive.resident.run(walk.pass_steps(
                slots[b], parent_niches[b], logl_floor, handle.last_best, top_band,
                claimed=claimed))

    def sync(self) -> None:
        """Nothing to wait for: each submission waits for its work."""

    def release(self, handle: WgslHandle) -> None:
        """Destroy every buffer of the survey (:meth:`Resident.release`)."""
        handle.archive.resident.release()

    def _n_slots(self, handle: WgslHandle) -> int:
        return handle.archive.occupied_slots()

    def _read_pool(self, handle: WgslHandle, name: str, lo: int, hi: int):
        return handle.archive.read(name, lo, hi)

    def _each_state(self, handle: WgslHandle, slots):
        """Yield ``(slot, row)`` in blocks of contiguous slots."""
        slots = np.asarray(slots, dtype=np.int64)
        for start in range(0, slots.size, _READBACK_SLOTS):
            chunk = slots[start:start + _READBACK_SLOTS]
            lo, hi = int(chunk[0]), int(chunk[-1]) + 1
            if hi - lo > 4 * chunk.size:
                for slot in chunk:            # scattered; the span is not worth it
                    yield int(slot), handle.archive.read_state(int(slot))
                continue
            rows = handle.archive.read_states(lo, hi)
            for slot in chunk:
                yield int(slot), rows[int(slot) - lo]

    def _counters(self, handle: WgslHandle) -> tuple:
        return handle.archive.counters()

    def _set_counters(self, handle: WgslHandle, gain: float, moves) -> None:
        handle.archive.set_counters(gain, moves)

    def _min_occupied(self, handle: WgslHandle) -> float:
        return handle.archive.min_occupied_fitness()

    def _dropped(self, handle: WgslHandle) -> int:
        return handle.archive.saturated()

    def _capacity(self, handle: WgslHandle) -> int:
        return handle.archive.capacity

    def _walker_rng(self, handle: WgslHandle) -> np.ndarray:
        return handle.walk.rng()

    def _set_walker_rng(self, handle: WgslHandle, words) -> None:
        handle.walk.set_rng(words)
