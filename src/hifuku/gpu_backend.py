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
values and the move tally, so a checkpoint costs one synchronize and a few
hundred bytes.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numba import cuda

from hifuku.archive import Elite, EliteArchive, _set_global_leaf_indices, locate_tree
from hifuku.backend import Capabilities, RunContext, Stats
from hifuku.chain_tree import (
    archive_slot_bytes,
    fit_archive_capacity,
    fit_walker_count,
    init_chain_trees_2d,
    pool_reserve_slots,
    require_supported_leaf_count,
    walker_wave,
)
from hifuku.constants import (
    _MAX_PASSES_PER_SNAPSHOT,
    _N_THREADS as _CUDA_BLOCK_SIZE,
    ARCHIVE_WALK_K,
    ARCHIVE_WALK_M,
    PARENT_TIER_TOP,
)
from hifuku.gpu_archive import (
    min_occupied_fitness,
    new_device_archive,
    occupied_slots,
    place_candidates,
    saturated,
    tally_moves,
)
from hifuku.metric.branch_score import require_measurable_anchors
from hifuku.params import AUTO, GpuParams
from hifuku.pruning import log_likelihood

_GPU_DEFAULTS = {
    # Sized to the device and the gene by ``CudaBackend.fit``.  A walker holds
    # the Felsenstein partials twice, so what one costs runs from tens of
    # megabytes on a short alignment to half a gigabyte on a wide one over a few
    # thousand taxa, and no single count suits every gene in a batch.  The fit
    # never exceeds ARCHIVE_WALK_M, so a gene that fits keeps the tuned shape.
    "n_walkers": AUTO,
    "walk_steps": ARCHIVE_WALK_K,
    # Follows the walker count, to hold the passes per checkpoint where the
    # tuned pair put them: 4096 variations over 512 walkers is eight passes.
    "checkpoint_every": AUTO,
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

    The sharing also runs the other way, which is what sizing a run reads it
    for.  On an integrated part a host array is drawn from the memory the device
    allocates out of: measured on an NVIDIA GB10, a 4 GiB numpy array lowers the
    free memory ``get_memory_info`` reports by 4.02 GiB.  So the buffers the
    chain initializer stages on the host are not free there, and
    ``fit_walker_count`` subtracts them before it divides what is left among the
    walkers.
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
    #: Every niche the driver has been given, sorted, and the pool slot each one
    #: lives in.  The driver draws parents by niche, because a niche is a
    #: function of the run parameters and a slot is not, so ``submit_batch``
    #: turns the niches it drew back into slots for the kernel.
    known_niche: Any = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    known_slot: Any = field(default_factory=lambda: np.empty(0, dtype=np.int32))
    #: The best log-likelihood at the last ``read_stats``.  The move tally
    #: measures each parent against it.  The driver reads the statistics after
    #: the seed and before every submit, so it is current at each draw.
    last_best: float = float("-inf")


#: Slots one readback copies at a time.  Large enough that the per-transfer
#: cost stops showing, small enough that the block is a few tens of megabytes
#: at survey scale and does not double the archive on the host.
_READBACK_SLOTS = 256


def _each_state(d_state, flats, block: int = _READBACK_SLOTS):
    """Yield ``(flat, row)`` of the archive state, in blocks.

    The state array holds one flat tree per occupied niche, and a survey reads
    every one of them back when it finishes.  Copying the array whole would cost
    the run its own size again, and on a device that shares the host's memory
    that comes out of the pool the survey has already filled.  Copying one row
    at a time instead pays a transfer for each, which over an archive of
    thousands is most of what the readback costs.

    So it copies a block at a time.  The slots of an archive are handed out in
    order and read back in order, so a block of them is a contiguous range and
    one copy serves it.  A scattered block falls back to a copy per row rather
    than dragging in the span between.

    A row is a view into the block that holds it, so a caller that keeps one
    keeps the block.  Both readers here unpack it into new arrays at once.
    """
    flats = np.asarray(flats, dtype=np.int64)
    for start in range(0, flats.size, block):
        chunk = flats[start:start + block]
        lo, hi = int(chunk[0]), int(chunk[-1]) + 1
        if hi - lo > 4 * chunk.size:
            for flat in chunk:            # scattered; the span is not worth it
                yield int(flat), d_state[int(flat)].copy_to_host()
            continue
        rows = d_state[lo:hi].copy_to_host()
        for flat in chunk:
            yield int(flat), rows[int(flat) - lo]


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
                                 can_read_trees=True,
                                 # The pool stores each fitness as float32, the
                                 # packed state holds float32 branch lengths,
                                 # and the residual is read from those lengths.
                                 precision={"logL": "float32", "z": "float32",
                                            "edge_len": "float32"})
        from hifuku.timing import CudaWork
        #: Adds up how long the device worked.  ``submit_batch`` wraps its
        #: launches in this and nothing else, so the total is the device's own
        #: rather than the host's wait for it.  A clock given this timer reports
        #: device time per survey.
        self.device_work = CudaWork()

    # -- setup ------------------------------------------------------------

    def _extent(self, ctx: RunContext, origin: float) -> float:
        """Half-width of the device allocation, from the chart or from the caller.

        ``"auto"`` reads it off the chart: no two trees are further apart than
        ``R = 1``, so a barycentric coordinate cannot leave ``[1 - R/h, R/h]``
        and a wider allocation holds cells no survey can occupy.  Under
        ``legacy_binning`` the reach is ``sqrt(2 - w)``, as it was for the
        records that binning replays.  A number given instead is a memory
        bound, and a tree outside it goes to the sink.
        """
        from hifuku.anchor_triangle import grid_extent

        extent = self.gpu_params.extent
        if extent != AUTO:
            return float(extent)
        reach = 1.0
        if self.gpu_params.legacy_binning:
            w = float(ctx.triangle.tree_metric.w)
            reach = math.sqrt(max(0.0, 2.0 - w))
        return float(grid_extent(ctx.triangle, origin, reach))

    def fit(self, ctx: RunContext, params):
        """Size the run to this device and to this gene.

        What a survey allocates has two parts.  The niche allocation is fixed:
        it holds one flat tree state per niche whatever the walker count, and at
        the default cell and extent over a few thousand taxa it reaches several
        gibibytes.  The walkers are the variable part, and one of them carries
        the Felsenstein partials twice, so its cost runs with the taxon count
        and with the alignment width.

        Across nine markers of one gene family the alignment width can span more
        than a decade, which puts the same walker count anywhere from a tenth of
        the device to several times it.  A batch therefore cannot state one
        count that suits every gene in it, and this measures each one instead.

        A count that a layer stated is not measured.  It goes to ``prepare``,
        which refuses it if the device cannot hold it, so a caller who named a
        shape is told rather than quietly given another.
        """
        if not params.needs_fitting:
            return params
        if not ctx.start_trees:
            raise ValueError("a survey needs at least one start tree to seed")

        from hifuku.gpu_walk import _device_grid

        free_bytes, _total = cuda.current_context().get_memory_info()
        _n_off, n_side, _grid_lo, _sink = _device_grid(
            params.cell, params.origin, self._extent(ctx, params.origin))
        n_niche = n_side * n_side + 1
        n_leaves = ctx.start_trees[0].n_leaves

        # Room for the elites comes out of the budget before the walkers do.
        # Both come from one pool of memory, and a gene whose walkers are
        # expensive will otherwise take all of it and leave the survey nowhere to
        # put what it finds: the widest archaeal RNA polymerase marker, 1958 taxa
        # at 867 patterns, gave its walkers 93 of 94 GiB and had room for 2787
        # elites, having found 3352 by 24576 variations of a 500000 budget.
        #
        # The reserve is taken from the budget the caller asked for rather than
        # from the count the run will make, which is that budget rounded to whole
        # passes and so depends on the walker count this call is about to settle.
        # The two differ only for a budget shorter than one checkpoint, and this
        # is a floor rather than a bound, so the difference costs nothing.
        reserve = pool_reserve_slots(
            params.n_iters + len(ctx.start_trees), n_niche)

        walkers = fit_walker_count(
            free_bytes,
            n_leaves,
            int(ctx.alignment.patterns.shape[1]),
            int(ctx.model.n_states),
            n_niche=n_niche,
            walk_steps=params.walk_steps,
            ceiling=ARCHIVE_WALK_M,
            unified=self.caps.unified_memory,
            wave=self._walker_wave(),
            reserve_bytes=reserve * archive_slot_bytes(n_leaves))
        return params.fitted(walkers)

    @staticmethod
    def _walker_wave() -> int:
        """Walkers this device holds resident at once.

        One walker is one block, and throughput rises with the walker count only
        until every walker is resident, so the count a survey is fitted to is
        rounded to this.  The figure comes from the multiprocessor count and the
        register file, both read off the device here, against the block size and
        the register count the walk kernel is pinned to.
        """
        device = cuda.get_current_device()
        return walker_wave(device.MULTIPROCESSOR_COUNT,
                           device.MAX_REGISTERS_PER_MULTIPROCESSOR,
                           device.MAX_THREADS_PER_MULTI_PROCESSOR)

    def prepare(self, ctx: RunContext, params, *,
                n_restored: int = 0) -> CudaHandle:
        """Allocate the chains, the device archive and the buffers.

        This compiles the walk kernel for the model's state count and lays out
        the niche allocation.  It runs no survey work.

        ``n_restored`` is the number of elites that ``resume`` will place.  The
        pool holds these elites and the niches that the budget can reach.
        """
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

        # Whether the chart can measure the gene is a property of the question,
        # so it is settled above, before anything about the machine.  The shape
        # of the run comes next.  ``fit`` settles any part of it the caller left
        # open, and the driver calls that before this, so a shape still holding
        # the word would allocate against a word rather than a count.
        if params.needs_fitting:
            raise ValueError(
                "these parameters leave the shape of the run to the engine and "
                "have not been sized yet; call backend.fit(ctx, params) first, "
                "as the driver does, and prepare with what it returns")
        M, K = params.n_walkers, params.walk_steps

        # How many passes share one parent snapshot is a property of the settled
        # shape, so this reads the fitted cadence.  A sized run holds the passes
        # per checkpoint where the tuned pair put them and never trips this; a
        # run whose shape the caller stated can.
        _warn_if_parents_go_stale(params)

        # The niche allocation and the candidate buffers are counted alongside
        # the walkers, so this check and the fit in ``fit`` agree about what
        # this run costs.  A shape that reaches here unfitted was stated by the
        # caller, and a stated shape that does not fit is refused rather than
        # lowered.
        grid = _device_grid(params.cell, params.origin, self._extent(ctx, params.origin))
        n_off, n_side, grid_lo, sink = grid
        free_bytes, _total = cuda.current_context().get_memory_info()
        require_supported_leaf_count(
            seed_trees[0].n_leaves, free_bytes, M,
            int(ctx.alignment.patterns.shape[1]), int(model.n_states),
            n_niche=n_side * n_side + 1, walk_steps=K,
            unified=self.caps.unified_memory)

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
            # Where placement resolves each candidate's cell to a pool slot.
            "slot": cuda.device_array(n_cand, dtype=np.int32),
            # The fields the move tally reads.  The walk writes the move type,
            # the validity flag and the parent fitness; placement writes the
            # outcome and the fixed-point gain.
            "move": cuda.device_array(n_cand, dtype=np.int32),
            "flag": cuda.device_array(n_cand, dtype=np.int32),
            "parent_fit": cuda.device_array(n_cand, dtype=np.float32),
            "outcome": cuda.device_array(n_cand, dtype=np.int32),
            "gain": cuda.device_array(n_cand, dtype=np.int64),
        }

        # The grid says which cells are occupied and costs four bytes a cell.
        # The pool holds the trees, so it is what a large archive costs, and it
        # is sized to what this run can reach: one niche for each seed, one for
        # each elite a resume restores, and one for each variation the budget
        # makes, since a variation writes one candidate and a candidate occupies
        # at most one niche that was empty.  A leg's budget can be far smaller
        # than what the legs before it found, so the restored elites are counted
        # on their own.  The grid and what the walkers leave bound it from above.
        n_niche = n_side * n_side + 1
        capacity = fit_archive_capacity(
            free_bytes, seed_trees[0].n_leaves,
            int(ctx.alignment.patterns.shape[1]), int(model.n_states),
            n_walkers=M, n_niche=n_niche, walk_steps=K,
            n_reachable=(params.variation_budget + len(seed_trees)
                         + n_restored),
            unified=self.caps.unified_memory)

        return CudaHandle(
            ctx=ctx, params=params, chains=chains,
            archive_dev=new_device_archive(n_niche, capacity, sdim),
            device_arrays=device_arrays,
            walk_kernel=_walk_kernel_for(model.n_states),
            canon=list(canon), canon_seeds=canon_seeds,
            anchors=(r1, r2, r3), grid=grid,
            rng=np.random.default_rng(params.seed), candidates=candidates,
            last_best=float("-inf"),
        )

    def seed(self, handle: CudaHandle) -> None:
        """Place the start trees without the gate.

        The descriptor and the log-likelihood come from the host, so the seeded
        archive matches the CPU survey exactly.  That includes which trees are
        seeded: the anchors fix the chart's coordinates and are not candidates
        on it, so neither engine places them.
        """
        from hifuku.gpu_walk import canonical_flat, flatten_host

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, sink = handle.grid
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
        niches, fits, states, zs = [], [], [], []
        for mi, tree in enumerate(handle.canon_seeds):
            lam1, lam2, z = locate_tree(tree, ctx.taxon_table, ctx.triangle)
            i, j = scratch.niche_of(lam1, lam2)
            ci, cj = i + n_off, j + n_off
            if not (0 <= ci < n_side and 0 <= cj < n_side):
                continue          # outside the allocation; extreme, so skip
            niches.append(ci * n_side + cj)
            fits.append(float(log_likelihood(tree, ctx.alignment, ctx.model)))
            zs.append(float(z))
            # The chains number a seed as they built it.  The pool holds every
            # tree in canonical form, so the seed is renumbered before it goes in.
            states.append(canonical_flat(flatten_host(
                host["parent"][mi], host["lc"][mi], host["rc"][mi],
                host["edge"][mi], chains.n_nodes),
                chains.n_nodes, chains.n_leaves))
        if not niches:
            raise ValueError("no seed tree landed on the device allocation")
        place_candidates(
            handle.archive_dev,
            cuda.to_device(np.asarray(niches, dtype=np.int32)),
            cuda.to_device(np.asarray(fits, dtype=np.float32)),
            cuda.to_device(np.asarray(states, dtype=np.float32)),
            cuda.to_device(np.asarray(zs, dtype=np.float64)),
            cuda.device_array(len(niches), dtype=np.int32), sink,
        )

    def resume(self, handle: CudaHandle, archive, rng_state,
               gain: float = 0.0, moves=None) -> None:
        """Place a saved archive, restore both random states and the counters.

        The counters are the gain counter and the move tally.  With ``moves``
        None, the tally starts at zero.

        The same path ``seed`` takes, over the saved elites instead of the start
        trees.  A tree already carries the four per-node arrays the device state
        is packed from, so this relabels each to the shared leaf order and packs
        it, rather than rebuilding chains it would then throw away.

        The elites keep the log-likelihoods they were saved with.  Recomputing
        them would cost one Felsenstein pass per elite, and would silently
        rewrite a snapshot taken under a different model rather than showing it.
        """
        from hifuku.gpu_walk import _relabel_to, flatten_host

        ctx = handle.ctx
        n_off, n_side, _grid_lo, sink = handle.grid
        n_nodes = handle.chains.n_nodes

        # An archive that a survey wrote holds every tree in that survey's leaf
        # order already, because the archive puts each tree it places into that
        # order.  Only an archive in another order is relabeled, which costs a
        # pass over every node of every tree.
        in_order = (archive.leaf_order is not None
                    and list(archive.leaf_order) == list(handle.canon))
        niches, fits, states, zs = [], [], [], []
        for key in archive.keys:
            elite = archive.elites[key]
            ci, cj = key[0] + n_off, key[1] + n_off
            if not (0 <= ci < n_side and 0 <= cj < n_side):
                continue          # outside this allocation; extreme, so skip
            # Through the accessor, not the elite: an archive read back from a
            # file holds its trees as newick and parses them on first touch.
            tree = archive.tree_at(key)
            if not in_order:
                tree = _relabel_to(tree, handle.canon, ctx.taxon_table)
            niches.append(ci * n_side + cj)
            fits.append(float(elite.logL))
            zs.append(float(elite.z))
            states.append(flatten_host(tree.parent, tree.left_child,
                                       tree.right_child, tree.edge_len,
                                       n_nodes))
        if not niches:
            raise ValueError(
                "no elite of the snapshot lands on this device allocation, so "
                "there is nothing to resume from; the grid or the extent must "
                "differ from the run that wrote it")
        place_candidates(
            handle.archive_dev,
            cuda.to_device(np.asarray(niches, dtype=np.int32)),
            cuda.to_device(np.asarray(fits, dtype=np.float32)),
            cuda.to_device(np.asarray(states, dtype=np.float32)),
            cuda.to_device(np.asarray(zs, dtype=np.float64)),
            cuda.device_array(len(niches), dtype=np.int32), sink,
        )

        # Record where each restored niche landed.  ``submit_batch`` turns the
        # niches the driver draws back into pool slots through this table, and
        # it is filled as a side effect of reading keys out, which a resumed run
        # does not do: the driver takes its key list from the snapshot instead,
        # to keep the order the parent draw indexes into.
        self.read_keys(handle, 0)

        handle.rng.bit_generator.state = rng_state["host"]
        # The per-walker states the kernel advances.  A resumed run allocates
        # its own walkers, and a walker count fitted to the device can differ
        # between runs, so the saved states are laid over as many walkers as
        # this run has and any shortfall keeps what seeding gave it.
        device = np.asarray(rng_state["device"])
        live = handle.chains.rng_state.copy_to_host()
        n = min(len(device), len(live))
        live[:n]["s0"] = device[:n, 0]
        live[:n]["s1"] = device[:n, 1]
        handle.chains.rng_state.copy_to_device(live)
        # A restored elite fills an empty niche and adds no gain, so the counter
        # is set after the placement.
        handle.archive_dev["stat_gain"].copy_to_device(
            np.array([gain], dtype=np.float64))
        # The placement above tallies no move, so the tally is set after it.
        if moves is not None:
            tally = handle.archive_dev["stat_moves"]
            tally.copy_to_device(
                np.array(moves, dtype=np.int64).reshape(tally.shape))

    def rng_state(self, handle: CudaHandle) -> dict:
        """The host generator, and the per-walker states the kernel advances.

        The device states come back as an ``(M, 2)`` array of unsigned 64-bit
        words rather than the structured type the kernel uses, so that the value
        stores as a plain array.
        """
        device = handle.chains.rng_state.copy_to_host()
        return {
            "engine": self.caps.name,
            "host": handle.rng.bit_generator.state,
            "device": np.stack([device["s0"], device["s1"]], axis=1),
        }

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

        # The driver's list holds niches.  The kernel loads a parent straight
        # out of the pool, so each drawn niche is turned into the slot it lives
        # in.  The draw stays over niches, which is what keeps the parent
        # selection a function of the run parameters.
        assigns = keys[handle.rng.integers(0, keys.size, size=(passes, M))]
        slots = handle.known_slot[
            np.searchsorted(handle.known_niche, assigns)]
        d_assigns = cuda.to_device(np.ascontiguousarray(slots, dtype=np.int32))
        # The parent niche of each walker, which the move tally measures each
        # step's displacement from.
        d_parent_niche = cuda.to_device(
            np.ascontiguousarray(assigns, dtype=np.int32))
        # A parent within this band below the best counts as near the summit.
        # With the gate off every parent counts, so the counter reads as not
        # measured.
        if np.isfinite(logl_floor):
            top_band = PARENT_TIER_TOP * (handle.last_best - logl_floor)
        else:
            top_band = np.inf

        ct = handle.chains
        da = handle.device_arrays
        cand = handle.candidates
        n_off, n_side, grid_lo, sink = handle.grid
        from hifuku.gpu_archive import EMPTY_FITNESS
        from hifuku.gpu_walk import bin_frame
        bin_origin, bin_offset = bin_frame(
            params.origin, n_off, grid_lo,
            legacy=self.gpu_params.legacy_binning)

        # The timer wraps the launches and nothing else.  An event takes its
        # timestamp when the device reaches it, so including host work here
        # would measure the device sitting idle between launches.
        with self.device_work:
            for bi in range(passes):
                handle.walk_kernel[M, _CUDA_BLOCK_SIZE](
                    d_assigns[bi], handle.archive_dev["state"],
                    handle.archive_dev["fitness"],
                    ct.parent, ct.left_child, ct.right_child, ct.edge_len,
                    ct.node_order, ct.node_order_pos, ct.subtree_leaf_cnt,
                    ct.rng_state,
                    ct.d_ref_hashes_1, ct.d_ref_lengths_1,
                    ct.d_ref_hashes_2, ct.d_ref_lengths_2,
                    ct.d_ref_hashes_3, ct.d_ref_lengths_3,
                    ct.d_leaf_value_1, ct.d_leaf_value_2, ct.d_leaf_value_3,
                    ct.partials, ct.P_mat, ct.scratch, ct.scratch_log_scale,
                    ct.leaf_global_idx, ct.clade_value, ct.run_len,
                    ct.graft_below, ct.dfs_nd, ct.dfs_ph, ct.canon_of,
                    da["model_U"], da["model_eigvals"], da["model_inv_sqrt_pi"],
                    da["model_sqrt_pi"], da["freqs"], da["weights"],
                    da["A_inv"], da["Mbary_inv"], da["rhs_off"], da["P3"],
                    np.float64(ct.C1), np.float64(ct.C2), np.float64(ct.C3),
                    da["metric_w"],
                    cand["niche"], cand["fit"], cand["z"], cand["state"],
                    cand["move"], cand["flag"], cand["parent_fit"],
                    np.int32(K), np.int32(ct.n_leaves), np.int32(ct.n_nodes),
                    np.int32(ct.n_internal), np.int32(ct.n_patterns),
                    np.int32(ct.n_ref1), np.int32(ct.n_ref2),
                    np.int32(ct.n_ref3),
                    np.int32(ct.n_shared1), np.int32(ct.n_shared2),
                    np.int32(ct.n_shared3),
                    np.float64(params.sigma_slide),
                    np.float64(params.scale_width),
                    *(np.float64(t) for t in params.move_thresholds),
                    np.float64(bin_origin), np.int32(bin_offset),
                    np.float64(params.cell), np.int32(n_side),
                    np.int32(sink), np.float32(EMPTY_FITNESS),
                    np.float64(logl_floor),
                )
                place_candidates(handle.archive_dev, cand["niche"],
                                 cand["fit"], cand["state"], cand["z"],
                                 cand["slot"], sink,
                                 cand_outcome=cand["outcome"],
                                 cand_gain=cand["gain"])
                n_cand = cand["move"].size
                tally_moves[(n_cand + _CUDA_BLOCK_SIZE - 1)
                            // _CUDA_BLOCK_SIZE, _CUDA_BLOCK_SIZE](
                    cand["move"], cand["flag"], cand["outcome"], cand["gain"],
                    cand["parent_fit"], cand["niche"], d_parent_niche[bi],
                    np.int32(K), np.int32(n_side),
                    np.float64(handle.last_best), np.float64(top_band),
                    handle.archive_dev["stat_moves"])

    def sync(self) -> None:
        """Wait for the queued passes to finish."""
        cuda.synchronize()

    # -- reads ------------------------------------------------------------

    def read_stats(self, handle: CudaHandle) -> Stats:
        """Read the survey statistics as device scalars.

        The elite range is ``best`` less the smallest occupied fitness.  A rising
        relative floor can leave early elites below it, so the smallest elite is
        reduced on the device rather than taken as ``best - floor``.

        ``moves`` is the cumulative move tally.  It differs from the host
        tally in two cases.  A valid candidate that finds no free pool slot
        counts as lost, where the host archive places it.  A prune-regraft
        step that finds no valid prune or graft leaves the tree unchanged.
        It still writes a candidate and counts as one proposal, where the
        host makes no proposal.
        """
        dev = handle.archive_dev
        n_keys = occupied_slots(dev)
        gain = float(dev["stat_gain"].copy_to_host()[0])
        best = float(dev["stat_best"].copy_to_host()[0])
        moves = dev["stat_moves"].copy_to_host()
        if n_keys == 0:
            handle.last_best = float("-inf")
            return Stats(n_keys=0, gain=gain, best=float("-inf"),
                         elite_range=0.0, moves=moves)
        handle.last_best = best
        elite_range = best - min_occupied_fitness(handle.archive_dev)
        return Stats(n_keys=n_keys, gain=gain, best=best,
                     elite_range=max(elite_range, 0.0), moves=moves)

    def read_keys(self, handle: CudaHandle, since: int) -> np.ndarray:
        """Copy the niche keys appended at or after ``since``, in niche order.

        Only the new slice moves, so a checkpoint does not copy the whole key
        array.  A key equal to the sink is dropped: it marks a candidate that
        fell outside the allocation.

        The slice is sorted before it is returned.  A cell is given its pool
        slot by whichever thread wins the claim, so the pool holds the niches of
        one pass in the order the threads finished.  The driver hands this list
        back for parent selection, so an unsorted list would feed the thread
        schedule into the search and a survey would differ from run to run.  The
        set of niches a pass adds is fixed, so sorting each slice makes the whole
        key list a function of the run parameters.

        The slot each niche lives in is remembered here rather than returned.
        Slots are handed out by an atomic counter and are therefore not a
        function of the run parameters, so they must not reach the driver;
        ``submit_batch`` turns the niches it draws back into slots for the
        kernel.
        """
        dev = handle.archive_dev
        n_slots = occupied_slots(dev)
        if n_slots <= since:
            return np.empty(0, dtype=np.int32)
        fresh_niche = dev["niche"].copy_to_host()[since:n_slots]
        fresh_slot = np.arange(since, n_slots, dtype=np.int32)
        order = np.argsort(fresh_niche, kind="stable")
        fresh_niche, fresh_slot = fresh_niche[order], fresh_slot[order]

        merged_niche = np.concatenate([handle.known_niche, fresh_niche])
        merged_slot = np.concatenate([handle.known_slot, fresh_slot])
        keep = np.argsort(merged_niche, kind="stable")
        handle.known_niche = merged_niche[keep]
        handle.known_slot = merged_slot[keep]
        return fresh_niche

    def _occupied(self, handle: CudaHandle):
        """``(slots, niches, fitness)`` for the niches that hold an elite.

        Read from the pool, so the cost follows what the survey found and not
        the resolution it was run at.  The device arrays are sliced before the
        copy, so only the occupied slots move to the host.  The driver calls
        this at every checkpoint while the device is idle.
        """
        dev = handle.archive_dev
        n_slots = occupied_slots(dev)
        if n_slots == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, np.empty(0, dtype=np.float32)
        niches = dev["niche"][:n_slots].copy_to_host()
        fits = dev["fitness"][:n_slots].copy_to_host()
        live = fits > _OCCUPIED
        return (np.nonzero(live)[0].astype(np.int32), niches[live], fits[live])

    def read_map(self, handle: CudaHandle) -> np.ndarray:
        """Return the elite log-likelihood grid, ``NaN`` where unoccupied.

        The grid spans the bounding box of the filled niches, which is the same
        window the host backend reports.
        """
        n_off, n_side, _grid_lo, _sink = handle.grid
        _slots, niches, fits = self._occupied(handle)
        if niches.size == 0:
            return np.full((1, 1), np.nan)
        rows, cols = niches // n_side, niches % n_side
        r0, r1 = int(rows.min()), int(rows.max())
        c0, c1 = int(cols.min()), int(cols.max())
        grid = np.full((r1 - r0 + 1, c1 - c0 + 1), np.nan, dtype=np.float64)
        grid[rows - r0, cols - c0] = fits
        return grid

    def read_elites(self, handle: CudaHandle) -> tuple:
        """Copy the occupied niches and their fitness to the host."""
        n_off, n_side, _grid_lo, _sink = handle.grid
        _slots, niches, fits = self._occupied(handle)
        ij = np.stack([niches // n_side - n_off, niches % n_side - n_off],
                      axis=1).astype(np.int64)
        order = np.lexsort((ij[:, 1], ij[:, 0]))
        return ij[order], np.asarray(fits, dtype=np.float64)[order]

    def read_trees(self, handle: CudaHandle) -> dict:
        """Rebuild ``{(i, j): HifukuTree}`` from the device archive state."""
        from hifuku.gpu_walk import _tree_from_state, leaf_layout

        n_off, n_side, _grid_lo, _sink = handle.grid
        slots, niches, _fits = self._occupied(handle)
        # Every elite is written in the same leaf order, so the node names and
        # the global index of each leaf are read once rather than per tree.
        layout = leaf_layout(handle.canon, handle.chains.n_nodes,
                             handle.chains.n_leaves, handle.ctx.taxon_table)
        out = {}
        rows = _each_state(handle.archive_dev["state"], slots)
        for (_slot, row), flat in zip(rows, niches):
            ci, cj = int(flat) // n_side, int(flat) % n_side
            out[(ci - n_off, cj - n_off)] = _tree_from_state(
                row, handle.canon, handle.chains.n_nodes,
                handle.chains.n_leaves, handle.ctx.taxon_table, layout)
        return out

    def finalize(self, handle: CudaHandle) -> EliteArchive:
        """Rebuild the host archive from the device fitness and state."""
        from hifuku.gpu_walk import _tree_from_state, leaf_layout

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, _sink = handle.grid
        slots, niches, fits = self._occupied(handle)

        dropped = saturated(handle.archive_dev)
        capacity = handle.archive_dev["capacity"]
        archive = EliteArchive(cell=params.cell, origin=params.origin,
                               anchors=ctx.triangle, taxon_table=ctx.taxon_table,
                               metric=ctx.triangle.tree_metric,
                               n_dropped=dropped, capacity=capacity,
                               # The device writes every elite in one shared
                               # leaf order, so the archive settles the internal
                               # numbering as it places them.  See
                               # hifuku.tree_io.canonical.
                               leaf_order=list(handle.canon))
        if dropped:
            warnings.warn(
                f"the elite archive filled: it holds {capacity} niches and the "
                f"survey reached {dropped} more, which were dropped.  What it "
                f"holds is still a survey of the region it covered, and the "
                f"record says how much was lost.  The capacity is what the "
                f"device had left after the walkers and the grid index, so "
                f"lower n_walkers or raise cell to grow it.",
                RuntimeWarning, stacklevel=2)
        # Read once, not once a tree: every elite shares the leaf order.
        layout = leaf_layout(handle.canon, handle.chains.n_nodes,
                             handle.chains.n_leaves, ctx.taxon_table)
        # The residual of each elite is the kernel's own reading of its tree,
        # the same reading that chose its niche.  That reading sums float32
        # branch lengths, so a host reading of the same tree differs in the
        # last places; ``Capabilities.precision`` records which is which.
        n_slots = occupied_slots(handle.archive_dev)
        zs = (handle.archive_dev["z"][:n_slots].copy_to_host()[slots]
              if n_slots else np.empty(0, dtype=np.float64))

        at_edge = False
        rows = _each_state(handle.archive_dev["state"], slots)
        for (_slot, row), flat, fit, z in zip(rows, niches, fits, zs):
            ci, cj = int(flat) // n_side, int(flat) % n_side
            if ci in (0, n_side - 1) or cj in (0, n_side - 1):
                at_edge = True
            # The kernel writes every elite in canonical form, and the archive
            # puts every tree it places into that form.  The second pass
            # changes nothing here, and it keeps one route into the archive.
            tree = _tree_from_state(row, handle.canon,
                                    handle.chains.n_nodes,
                                    handle.chains.n_leaves, ctx.taxon_table,
                                    layout)
            archive.place((ci - n_off, cj - n_off),
                          Elite(logL=float(fit), tree=tree, z=float(z)))
        if at_edge:
            warnings.warn(
                "elite archive reached the device allocation edge; the "
                "log-likelihood contour exceeds `extent` and was clipped.  "
                "Increase `extent`.", RuntimeWarning, stacklevel=2)
        return archive
