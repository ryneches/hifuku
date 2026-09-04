"""The CUDA backend for the elite-archive survey.

This module adapts the kernels of :mod:`hifuku.gpu_walk` to the
:class:`~hifuku.backend.Backend` protocol, so the shared driver runs the device
engine and the host engine through one loop and one halt rule.

One pass launches ``n_walkers`` blocks.  Each block walks ``walk_steps`` moves
from an assigned niche and writes one candidate per move.  A batched place then
merges every candidate.  ``submit_batch`` queues a whole checkpoint of passes on
the default stream and returns, which lets the driver hand the next chunk to the
device before it calls the monitor.

The archive statistics are device scalars.  ``read_stats`` copies four small
values, so a checkpoint costs one synchronize and a few bytes.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import cuda

from hifuku.archive import Elite, EliteArchive, _set_global_leaf_indices, locate_tree
from hifuku.backend import Capabilities, RunContext, Stats
from hifuku.chain_tree import init_chain_trees_2d, require_supported_leaf_count
from hifuku.constants import (
    _MAX_PASSES_PER_SNAPSHOT,
    _N_THREADS as _CUDA_BLOCK_SIZE,
    ARCHIVE_CHECKPOINT_EVERY,
    ARCHIVE_WALK_K,
    ARCHIVE_WALK_M,
)
from hifuku.gpu_archive import (
    min_occupied_fitness,
    new_device_archive,
    place_candidates,
)
from hifuku.metric.branch_score import require_measurable_anchors
from hifuku.params import GpuParams
from hifuku.pruning import log_likelihood

_GPU_DEFAULTS = {
    "n_walkers": ARCHIVE_WALK_M,
    "walk_steps": ARCHIVE_WALK_K,
    # 4096 variations over 512 walkers gives eight passes per checkpoint.
    "checkpoint_every": ARCHIVE_CHECKPOINT_EVERY,
}

#: An occupied niche holds a fitness above this value.  It sits one decade
#: above gpu_archive.EMPTY_FITNESS, which every empty niche holds, so the
#: two must move together.
_OCCUPIED = -1.0e29


def _unified_memory() -> bool:
    """True when the device shares its memory with the host.

    An integrated device reads archive state without a transfer, so a ``trees``
    monitor is close to free.  A discrete device copies, and the driver gives
    one warning.
    """
    try:
        return bool(cuda.get_current_device().INTEGRATED)
    except Exception:
        return False


@dataclass
class CudaHandle:
    """Device allocations and host bookkeeping for one survey."""

    ctx: RunContext
    params: Any
    chains: Any
    archive_dev: dict
    device_arrays: dict
    walk_kernel: Any
    canon: list
    canon_seeds: list
    #: The three anchor trees, each in its own leaf order.  They fix the chart's
    #: coordinates and are not seeded, but the reference split tables a seed is
    #: measured against come from them.  An anchor covers its own taxa, which
    #: need be neither the gene's nor another anchor's, so there is no one leaf
    #: order to put them in.
    anchors: tuple
    grid: tuple                      # (n_off, n_side, grid_lo, sink)
    rng: Any
    candidates: dict


def _warn_if_parents_go_stale(params) -> None:
    """Warn when too many device passes share one parent snapshot.

    ``submit_batch`` draws every pass's parent niche when the batch begins, so
    that no pass waits on the host.  A niche the batch discovers cannot be
    walked from until the next batch, which stops the walk chaining outward and
    costs the survey reach.  The host picks a parent per variation from a list
    that has already grown, so it does not pay this.

    How many passes share a snapshot is ``checkpoint_every`` over the pass size,
    so a small walker count at the default checkpoint is the case that suffers.
    At that point the device is doing parallel work one walker at a time and
    losing coverage for it, and the host survey is the better tool.
    """
    passes = params.passes_per_checkpoint
    if passes <= _MAX_PASSES_PER_SNAPSHOT:
        return
    pass_size = params.variations_per_pass
    warnings.warn(
        f"this run has {passes} device passes sharing one parent niche "
        f"assignment ({params.checkpoint_every} variations per checkpoint over "
        f"{pass_size} per pass), and the device draws those parents once per "
        f"batch.  A niche found during a batch cannot be walked from until the "
        f"next one, so the survey reaches less far: measured at one walker, "
        f"the niche count falls to 0.94 of the host survey at 1024 passes and "
        f"0.74 at 4096.  Raise n_walkers, lower checkpoint_every, or run this "
        f"shape on the CPU backend, which picks a parent per variation.",
        RuntimeWarning, stacklevel=3)


class CudaBackend:
    """Run the survey on a CUDA device through the shared driver."""

    def __init__(self, gpu_params: GpuParams | None = None):
        self.gpu_params = gpu_params or GpuParams()
        self.caps = Capabilities(name="numba-cuda",
                                 unified_memory=_unified_memory(),
                                 defaults=dict(_GPU_DEFAULTS),
                                 can_read_trees=True)
        from hifuku.timing import CudaWork
        #: Adds up how long the device worked.  ``submit_batch`` wraps its
        #: launches in this and nothing else, so the total is the device's own
        #: rather than the host's wait for it.  A clock given this timer reports
        #: device time per survey.
        self.device_work = CudaWork()

    # -- setup ------------------------------------------------------------

    def prepare(self, ctx: RunContext, params) -> CudaHandle:
        """Allocate the chains, the device archive and the buffers.

        This compiles the walk kernel for the model's state count and lays out
        the niche allocation.  It runs no survey work.
        """
        _warn_if_parents_go_stale(params)

        from hifuku.gpu_walk import (
            _canon_leaf_names,
            _device_grid,
            _precompute_triangle_arrays,
            _relabel_to,
            _walk_kernel_for,
            state_dim,
        )

        r1, r2, r3 = ctx.anchors
        model, triangle = ctx.model, ctx.triangle
        M, K = params.n_walkers, params.walk_steps

        # The seeds are trees over the surveyed gene's taxa.  An anchor tree
        # carries its own taxa, so its likelihood covers a different number of
        # them and cannot be ranked against a candidate that covers the gene.
        # The host engine seeds the same way, and the two are compared.
        seed_trees = list(ctx.start_trees)
        if not seed_trees:
            raise ValueError("a survey needs at least one start tree to seed")

        # A walker holds the gene's taxa for the whole survey, so an anchor
        # sharing too few of them gives an undefined distance for every
        # candidate rather than for some.  The host backend refuses the same
        # combination in its own prepare, so neither engine reaches the
        # undefined path and the two agree by construction.
        require_measurable_anchors(seed_trees[0], (r1, r2, r3))

        free_bytes, _total = cuda.current_context().get_memory_info()
        require_supported_leaf_count(
            seed_trees[0].n_leaves, free_bytes, M,
            int(ctx.alignment.patterns.shape[1]), int(model.n_states))

        for t in (*seed_trees, r1, r2, r3):
            _set_global_leaf_indices(t, ctx.taxon_table)

        # One shared leaf order, so the single tip-partials and leaf-index
        # arrays of the chains are correct for every walker.  It comes from a
        # seed rather than from an anchor, because the walkers carry the gene's
        # taxa and the alignment is read in that order.
        #
        # The anchors are not relabeled into that order.  An anchor is not a
        # walking tree: it never enters a chain, and an anchor holding a taxon
        # the gene lacks has no position in the gene's leaf order at all.  Its
        # only use is the per-anchor reference table and masked leaf values,
        # which ``init_chain_trees_2d`` builds from the anchor restricted to the
        # taxa it shares with the gene.  Those key on global taxon indices, so
        # they need no shared leaf order.
        canon = _canon_leaf_names(seed_trees[0], ctx.taxon_table)
        canon_seeds = [_relabel_to(t, canon, ctx.taxon_table) for t in seed_trees]

        # Every walker is overwritten from the archive at the head of each pass,
        # so these starting trees fix the array shapes rather than the search.
        start = [canon_seeds[i % len(canon_seeds)] for i in range(M)]
        chains = init_chain_trees_2d(
            start,
            anchor_ref1=r1, anchor_ref2=r2, anchor_ref3=r3,
            global_seed=params.seed, alignment=ctx.alignment, model=model,
        )

        sdim = state_dim(chains.n_nodes)
        grid = _device_grid(params.cell, params.origin, self.gpu_params.extent)
        n_off, n_side, grid_lo, sink = grid

        A_inv, Mbary_inv, rhs_off, P3_arr = _precompute_triangle_arrays(triangle)
        tm = triangle.tree_metric
        device_arrays = {
            "model_U": cuda.to_device(model.U.astype(np.float64)),
            "model_eigvals": cuda.to_device(model.eigvals.astype(np.float64)),
            "model_inv_sqrt_pi": cuda.to_device(model.inv_sqrt_pi.astype(np.float64)),
            "model_sqrt_pi": cuda.to_device(model.sqrt_pi.astype(np.float64)),
            "freqs": cuda.to_device(model.freqs.astype(np.float64)),
            "weights": cuda.to_device(ctx.alignment.weights.astype(np.float64)),
            "A_inv": cuda.to_device(A_inv),
            "Mbary_inv": cuda.to_device(Mbary_inv),
            "rhs_off": cuda.to_device(rhs_off),
            "P3": cuda.to_device(P3_arr),
            "metric_w": np.float64(tm.w),
        }

        n_cand = M * K
        candidates = {
            "niche": cuda.device_array(n_cand, dtype=np.int32),
            "fit": cuda.device_array(n_cand, dtype=np.float32),
            "z": cuda.device_array(n_cand, dtype=np.float64),
            "state": cuda.device_array((n_cand, sdim), dtype=np.float32),
        }

        return CudaHandle(
            ctx=ctx, params=params, chains=chains,
            archive_dev=new_device_archive(n_side * n_side + 1, sdim),
            device_arrays=device_arrays,
            walk_kernel=_walk_kernel_for(model.n_states),
            canon=list(canon), canon_seeds=canon_seeds,
            anchors=(r1, r2, r3), grid=grid,
            rng=np.random.default_rng(params.seed), candidates=candidates,
        )

    def seed(self, handle: CudaHandle) -> None:
        """Place the start trees without the gate.

        The descriptor and the log-likelihood come from the host, so the seeded
        archive matches the CPU survey exactly.  That includes which trees are
        seeded: the anchors fix the chart's coordinates and are not candidates
        on it, so neither engine places them.
        """
        from hifuku.gpu_walk import flatten_host

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, _sink = handle.grid
        r1, r2, r3 = handle.anchors
        chains = init_chain_trees_2d(
            handle.canon_seeds,
            anchor_ref1=r1, anchor_ref2=r2, anchor_ref3=r3,
            global_seed=params.seed, alignment=ctx.alignment, model=ctx.model,
        )
        host = {name: getattr(chains, attr).copy_to_host() for name, attr in (
            ("parent", "parent"), ("lc", "left_child"), ("rc", "right_child"),
            ("edge", "edge_len"))}

        scratch = EliteArchive(cell=params.cell, origin=params.origin)
        niches, fits, states = [], [], []
        for mi, tree in enumerate(handle.canon_seeds):
            lam1, lam2, _z = locate_tree(tree, ctx.taxon_table, ctx.triangle)
            i, j = scratch.niche_of(lam1, lam2)
            ci, cj = i + n_off, j + n_off
            if not (0 <= ci < n_side and 0 <= cj < n_side):
                continue          # outside the allocation; extreme, so skip
            niches.append(ci * n_side + cj)
            fits.append(float(log_likelihood(tree, ctx.alignment, ctx.model)))
            states.append(flatten_host(
                host["parent"][mi], host["lc"][mi], host["rc"][mi],
                host["edge"][mi], chains.n_nodes))
        if not niches:
            raise ValueError("no seed tree landed on the device allocation")
        place_candidates(
            handle.archive_dev,
            cuda.to_device(np.asarray(niches, dtype=np.int32)),
            cuda.to_device(np.asarray(fits, dtype=np.float32)),
            cuda.to_device(np.asarray(states, dtype=np.float32)),
        )

    # -- the survey loop --------------------------------------------------

    def submit_batch(self, handle: CudaHandle, keys, n_variations: int,
                     logl_floor: float) -> None:
        """Queue whole passes of walk and place.  Do not synchronize.

        The assignments for the whole chunk upload once and the gate holds for
        the chunk, so no pass waits on the host.
        """
        params = handle.params
        M, K = params.n_walkers, params.walk_steps
        passes = max(1, n_variations // (M * K))
        if keys.size == 0:
            return

        assigns = keys[handle.rng.integers(0, keys.size, size=(passes, M))]
        d_assigns = cuda.to_device(np.ascontiguousarray(assigns, dtype=np.int32))

        ct = handle.chains
        da = handle.device_arrays
        cand = handle.candidates
        _n_off, n_side, grid_lo, sink = handle.grid
        from hifuku.gpu_archive import EMPTY_FITNESS

        # The timer wraps the launches and nothing else.  An event takes its
        # timestamp when the device reaches it, so including host work here
        # would measure the device sitting idle between launches.
        with self.device_work:
            for bi in range(passes):
                handle.walk_kernel[M, _CUDA_BLOCK_SIZE](
                    d_assigns[bi], handle.archive_dev["state"],
                    ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                    ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
                    ct.rng_state,
                    ct.d_ref_hashes_1, ct.d_ref_lengths_1,
                    ct.d_ref_hashes_2, ct.d_ref_lengths_2,
                    ct.d_ref_hashes_3, ct.d_ref_lengths_3,
                    ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3,
                    ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
                    ct.leaf_global_idx, ct.clade_value, ct.run_len,
                    ct.graft_below, ct.dfs_nd, ct.dfs_ph,
                    da["model_U"], da["model_eigvals"], da["model_inv_sqrt_pi"],
                    da["model_sqrt_pi"], da["freqs"], da["weights"],
                    da["A_inv"], da["Mbary_inv"], da["rhs_off"], da["P3"],
                    np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
                    da["metric_w"],
                    cand["niche"], cand["fit"], cand["z"], cand["state"],
                    np.int32(K), np.int32(ct.n_leaves), np.int32(ct.n_nodes),
                    np.int32(ct.n_internal), np.int32(ct.n_patterns),
                    np.int32(ct.n_ref1), np.int32(ct.n_ref2),
                    np.int32(ct.n_ref3),
                    np.int32(ct.n_shared1), np.int32(ct.n_shared2),
                    np.int32(ct.n_shared3),
                    np.float64(params.sigma_slide),
                    np.float64(params.scale_width),
                    np.float64(grid_lo), np.float64(params.cell),
                    np.int32(n_side),
                    np.int32(sink), np.float32(EMPTY_FITNESS),
                    np.float64(logl_floor),
                )
                place_candidates(handle.archive_dev, cand["niche"],
                                 cand["fit"], cand["state"])

    def sync(self) -> None:
        """Wait for the queued passes to finish."""
        cuda.synchronize()

    # -- reads ------------------------------------------------------------

    def read_stats(self, handle: CudaHandle) -> Stats:
        """Read the survey statistics as device scalars.

        The elite range is ``best`` less the smallest occupied fitness.  A rising
        relative floor can leave early elites below it, so the smallest elite is
        reduced on the device rather than taken as ``best - floor``.
        """
        dev = handle.archive_dev
        n_keys = int(dev["n_keys"].copy_to_host()[0])
        gain = float(dev["stat_gain"].copy_to_host()[0])
        best = float(dev["stat_best"].copy_to_host()[0])
        if n_keys == 0:
            return Stats(n_keys=0, gain=gain, best=float("-inf"), elite_range=0.0)
        elite_range = best - min_occupied_fitness(handle.archive_dev)
        return Stats(n_keys=n_keys, gain=gain, best=best,
                     elite_range=max(elite_range, 0.0))

    def read_keys(self, handle: CudaHandle, since: int) -> np.ndarray:
        """Copy the niche keys appended at or after ``since``, in niche order.

        Only the new slice moves, so a checkpoint does not copy the whole key
        array.  A key equal to the sink is dropped: it marks a candidate that
        fell outside the allocation.

        The slice is sorted before it is returned.  A winning thread claims its
        slot in the key array with an atomic counter, so the device stores the
        keys of one pass in the order the threads finish.  The driver hands this
        list back for parent selection, so an unsorted list would feed the
        thread schedule into the search and a survey would differ from run to
        run.  The set of keys a pass adds is fixed, so sorting each slice makes
        the whole key list a function of the run parameters.
        """
        dev = handle.archive_dev
        n_keys = int(dev["n_keys"].copy_to_host()[0])
        if n_keys <= since:
            return np.empty(0, dtype=np.int32)
        _n_off, _n_side, _grid_lo, sink = handle.grid
        fresh = dev["keys"][since:n_keys].copy_to_host()
        return np.sort(fresh[fresh != sink])

    def _occupied(self, handle: CudaHandle):
        """``(flat_indices, fitness)`` for the occupied niches."""
        _n_off, n_side, _grid_lo, _sink = handle.grid
        fitness = handle.archive_dev["fitness"].copy_to_host()[:n_side * n_side]
        return np.nonzero(fitness > _OCCUPIED)[0], fitness

    def read_map(self, handle: CudaHandle) -> np.ndarray:
        """Return the elite log-likelihood grid, ``NaN`` where unoccupied.

        The grid spans the bounding box of the filled niches, which is the same
        window the host backend reports.
        """
        n_off, n_side, _grid_lo, _sink = handle.grid
        idx, fitness = self._occupied(handle)
        if idx.size == 0:
            return np.full((1, 1), np.nan)
        rows, cols = idx // n_side, idx % n_side
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        grid = np.full((r1 - r0 + 1, c1 - c0 + 1), np.nan, dtype=np.float64)
        grid[rows - r0, cols - c0] = fitness[idx]
        return grid

    def read_trees(self, handle: CudaHandle) -> dict:
        """Rebuild ``{(i, j): HifukuTree}`` from the device archive state."""
        from hifuku.gpu_walk import _tree_from_state

        n_off, n_side, _grid_lo, _sink = handle.grid
        idx, _fitness = self._occupied(handle)
        state = handle.archive_dev["state"].copy_to_host()[:n_side * n_side]
        out = {}
        for flat in idx:
            ci, cj = int(flat) // n_side, int(flat) % n_side
            out[(ci - n_off, cj - n_off)] = _tree_from_state(
                state[flat], handle.canon, handle.chains.n_nodes,
                handle.chains.n_leaves, handle.ctx.taxon_table)
        return out

    def finalize(self, handle: CudaHandle) -> EliteArchive:
        """Rebuild the host archive from the device fitness and state."""
        from hifuku.archive import locate_tree
        from hifuku.gpu_walk import _tree_from_state

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, _sink = handle.grid
        idx, fitness = self._occupied(handle)
        state = handle.archive_dev["state"].copy_to_host()[:n_side * n_side]

        archive = EliteArchive(cell=params.cell, origin=params.origin,
                               anchors=ctx.triangle, taxon_table=ctx.taxon_table,
                               metric=ctx.triangle.tree_metric)
        at_edge = False
        for flat in idx:
            ci, cj = int(flat) // n_side, int(flat) % n_side
            if ci in (0, n_side - 1) or cj in (0, n_side - 1):
                at_edge = True
            tree = _tree_from_state(state[flat], handle.canon,
                                    handle.chains.n_nodes,
                                    handle.chains.n_leaves, ctx.taxon_table)
            # The residual comes from the rebuilt tree through the chart's own
            # metric, so a stored elite is placed by the same reading the host
            # engine uses.
            _lam1, _lam2, z = locate_tree(tree, ctx.taxon_table, ctx.triangle)
            archive.place((ci - n_off, cj - n_off),
                          Elite(logL=float(fitness[flat]), tree=tree, z=z))
        if at_edge:
            import warnings
            warnings.warn(
                "elite archive reached the device allocation edge; the "
                "log-likelihood contour exceeds `extent` and was clipped.  "
                "Increase `extent`.", RuntimeWarning, stacklevel=2)
        return archive
