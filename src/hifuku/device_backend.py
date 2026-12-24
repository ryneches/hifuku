"""The host side of a device survey, shared by every device engine.

A device engine holds the walkers, the elite pool and the survey counters on
the device, and runs the walk and the placement there.  What remains is host
bookkeeping, and it is the same for every engine: the checks on the chart and
the run shape, the shared leaf order, the niche grid, the seeds, the parent
draw, the reads, and the archive that a survey finishes with.

:class:`DeviceBackend` implements the :class:`~hifuku.backend.Backend`
protocol from that bookkeeping and from a small set of engine methods.  An
engine subclasses it and supplies these methods:

- ``fit`` sizes a run to the device;
- ``_allocate`` builds the handle and the device state of one survey;
- ``_place`` places host-made elites in the pool;
- ``_launch`` queues the passes of one chunk, and ``sync`` waits for them;
- ``_n_slots``, ``_read_pool`` and ``_each_state`` read the pool;
- ``_counters``, ``_set_counters``, ``_min_occupied``, ``_dropped`` and
  ``_capacity`` read and set the survey counters;
- ``_walker_rng`` and ``_set_walker_rng`` read and set the walker generators.

The pool is a list of slots.  A slot holds one niche, as a flat index into the
niche grid, with its fitness, its residual and its flat tree state.  Slots are
claimed in order, so the occupied slots are the first ``_n_slots`` of them.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hifuku.backend import RunContext, Stats
from hifuku.constants import _MAX_PASSES_PER_SNAPSHOT, PARENT_TIER_TOP
from hifuku.params import AUTO, GpuParams
from hifuku.pruning import log_likelihood
from hifuku.walk_state import (
    EMPTY_FITNESS,
    canon_leaf_names,
    canonical_flat,
    device_grid,
    flatten_host,
    leaf_layout,
    relabel_to,
    tree_from_state,
)

#: An occupied niche holds a fitness above this value.  It sits one decade
#: above ``EMPTY_FITNESS``, which every empty slot holds, so a float32 rounding
#: of the empty value cannot read as occupied.
_OCCUPIED = float(EMPTY_FITNESS) / 10.0


@dataclass(kw_only=True)
class DeviceHandle:
    """The host bookkeeping of one device survey.

    An engine extends this with the device state it allocates.
    """

    ctx: RunContext
    params: Any
    #: The shared leaf order, and the seeds relabeled into it.
    canon: list
    canon_seeds: list
    #: The three anchor trees, each in its own leaf order.  They fix the chart's
    #: coordinates and are not seeded, but the reference split tables a seed is
    #: measured against come from them.  An anchor covers its own taxa, which
    #: need be neither the gene's nor another anchor's, so there is no one leaf
    #: order to put them in.
    anchors: tuple
    grid: tuple                      # (n_off, n_side, grid_lo, sink)
    #: The host generator, which draws the parent niches.
    rng: Any
    #: The node and leaf count of every tree in the survey.
    n_nodes: int
    n_leaves: int
    #: The placement of the gene for a chart with the quartet metric
    #: (:class:`~hifuku.cpu_backend.QuartetPlacement`), or None for the
    #: branch score.
    placement: Any = None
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


def seed_state(tree, n_nodes: int, n_leaves: int) -> np.ndarray:
    """The flat state of the start tree ``tree``, as the pool holds it.

    A walker holds its branch lengths as float32, with zero on the root,
    which has no branch.  The pool holds every tree in canonical form, so the
    tree is renumbered.
    """
    edge = np.where(np.isfinite(tree.edge_len), tree.edge_len, 0.0)
    return canonical_flat(flatten_host(tree.parent, tree.left_child, tree.right_child,
                                       edge, n_nodes), n_nodes, n_leaves)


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


class DeviceBackend:
    """The survey bookkeeping of a device engine.

    A subclass sets ``caps`` and supplies the engine methods: ``fit``,
    ``_allocate``, ``_place``, ``_launch``, ``sync``, ``_n_slots``,
    ``_read_pool``, ``_each_state``, ``_counters``, ``_set_counters``,
    ``_min_occupied``, ``_dropped``, ``_capacity``, ``_walker_rng`` and
    ``_set_walker_rng``.  The methods here implement the rest of the
    :class:`~hifuku.backend.Backend` protocol.
    """

    def __init__(self, gpu_params: GpuParams | None = None):
        self.gpu_params = gpu_params or GpuParams()

    # -- setup ------------------------------------------------------------

    def _extent(self, ctx: RunContext, origin: float, triangle=None) -> float:
        """Half-width of the device allocation, from the chart or from the caller.

        ``"auto"`` reads it off the chart: no two trees are further apart than
        ``R = 1``, so a barycentric coordinate cannot leave ``[1 - R/h, R/h]``
        and a wider allocation holds cells no survey can occupy.  A number
        given instead is a memory bound, and a tree outside it goes to the
        sink.  ``triangle`` is the triangle that places the walkers, when it
        is not the chart of ``ctx``.
        """
        from hifuku.anchor_triangle import grid_extent

        extent = self.gpu_params.extent
        if extent != AUTO:
            return float(extent)
        return float(grid_extent(ctx.triangle if triangle is None else triangle,
                                 origin))

    def prepare(self, ctx: RunContext, params, *,
                n_restored: int = 0) -> DeviceHandle:
        """Check the chart and the shape, settle the leaf order, and allocate.

        ``n_restored`` is the number of elites that ``resume`` will place.  The
        engine's ``_allocate`` sizes the pool to hold these elites and the
        niches that the budget can reach.

        For a chart with the quartet metric, this computes the placement of
        the gene, as the host backend does
        (:class:`~hifuku.cpu_backend.QuartetPlacement`), on
        ``ctx.quartet_n`` quartets.  The anchor distances on the placement
        taxa of the gene place the walkers, so they also set the extent of
        the device allocation.  A gene
        below the placement floor raises ``PlacementFloorError`` here.
        """
        from hifuku.archive import _set_global_leaf_indices
        from hifuku.metric import QuartetMetric
        from hifuku.metric.branch_score import require_measurable_anchors

        r1, r2, r3 = ctx.anchors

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
        placement = None
        if isinstance(ctx.triangle.tree_metric, QuartetMetric):
            from hifuku.cpu_backend import QuartetPlacement
            placement = QuartetPlacement.build(ctx, params.cell)
        else:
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

        # How many passes share one parent snapshot is a property of the settled
        # shape, so this reads the fitted cadence.  A sized run holds the passes
        # per checkpoint where the tuned pair put them and never trips this; a
        # run whose shape the caller stated can.
        _warn_if_parents_go_stale(params)

        grid = device_grid(params.cell, params.origin,
                           self._extent(ctx, params.origin,
                                        None if placement is None
                                        else placement.triangle))

        for t in (*seed_trees, r1, r2, r3):
            _set_global_leaf_indices(t, ctx.taxon_table)

        # One shared leaf order, so the single tip-partials and leaf-index
        # arrays of the walkers are correct for every walker.  It comes from a
        # seed rather than from an anchor, because the walkers carry the gene's
        # taxa and the alignment is read in that order.
        #
        # The anchors are not relabeled into that order.  An anchor is not a
        # walking tree: it never enters a walker, and an anchor holding a taxon
        # the gene lacks has no position in the gene's leaf order at all.  Its
        # only use is the per-anchor reference table and masked leaf values,
        # which the engine builds from the anchor restricted to the taxa it
        # shares with the gene.  Those key on global taxon indices, so they
        # need no shared leaf order.
        canon = canon_leaf_names(seed_trees[0], ctx.taxon_table)
        canon_seeds = [relabel_to(t, canon, ctx.taxon_table) for t in seed_trees]

        common = dict(
            ctx=ctx, params=params, canon=list(canon), canon_seeds=canon_seeds,
            anchors=(r1, r2, r3), grid=grid,
            rng=np.random.default_rng(params.seed),
            n_nodes=canon_seeds[0].n_nodes, n_leaves=canon_seeds[0].n_leaves,
            placement=placement)
        return self._allocate(ctx, params, common, n_restored)

    def seed(self, handle: DeviceHandle) -> None:
        """Place the start trees without the gate.

        The descriptor and the log-likelihood come from the host, so the seeded
        archive matches the CPU survey exactly.  That includes which trees are
        seeded: the anchors fix the chart's coordinates and are not candidates
        on it, so neither engine places them.  For a chart with the quartet
        metric, the descriptor comes from the placement of the gene, as on the
        host.
        """
        from hifuku.archive import EliteArchive, _set_global_leaf_indices, locate_tree

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, _sink = handle.grid
        n_nodes, n_leaves = handle.n_nodes, handle.n_leaves

        scratch = EliteArchive(cell=params.cell, origin=params.origin)
        niches, fits, states, places = [], [], [], []
        for tree in handle.canon_seeds:
            if handle.placement is not None:
                # The host backend places a seed of a quartet chart this way.
                _set_global_leaf_indices(tree, ctx.taxon_table)
                lam1, lam2, z = handle.placement.locate(tree)
            else:
                lam1, lam2, z = locate_tree(tree, ctx.taxon_table, ctx.triangle)
            i, j = scratch.niche_of(lam1, lam2)
            ci, cj = i + n_off, j + n_off
            if not (0 <= ci < n_side and 0 <= cj < n_side):
                continue          # outside the allocation; extreme, so skip
            niches.append(ci * n_side + cj)
            fits.append(float(log_likelihood(tree, ctx.alignment, ctx.model)))
            places.append((float(z), float(lam1), float(lam2)))
            states.append(seed_state(tree, n_nodes, n_leaves))
        if not niches:
            raise ValueError("no seed tree landed on the device allocation")
        self._place(handle, np.asarray(niches, dtype=np.int32),
                    np.asarray(fits, dtype=np.float32),
                    np.asarray(states, dtype=np.float32),
                    np.asarray(places, dtype=np.float64))

    def resume(self, handle: DeviceHandle, archive, rng_state,
               gain: float = 0.0, moves=None) -> None:
        """Place a saved archive, restore both random states and the counters.

        The counters are the gain counter and the move tally.  With ``moves``
        None, the tally starts at zero.

        The same path ``seed`` takes, over the saved elites instead of the start
        trees.  A tree already carries the four per-node arrays the device state
        is packed from, so this relabels each to the shared leaf order and packs
        it.

        The elites keep the log-likelihoods they were saved with.  Recomputing
        them would cost one Felsenstein pass per elite, and would silently
        rewrite a snapshot taken under a different model rather than showing it.
        """
        ctx = handle.ctx
        n_off, n_side, _grid_lo, _sink = handle.grid
        n_nodes = handle.n_nodes

        # An archive that a survey wrote holds every tree in that survey's leaf
        # order already, because the archive puts each tree it places into that
        # order.  Only an archive in another order is relabeled, which costs a
        # pass over every node of every tree.
        in_order = (archive.leaf_order is not None
                    and list(archive.leaf_order) == list(handle.canon))
        niches, fits, states, places = [], [], [], []
        for key in archive.keys:
            elite = archive.elites[key]
            ci, cj = key[0] + n_off, key[1] + n_off
            if not (0 <= ci < n_side and 0 <= cj < n_side):
                continue          # outside this allocation; extreme, so skip
            # Through the accessor, not the elite: an archive read back from a
            # file holds its trees as newick and parses them on first touch.
            tree = archive.tree_at(key)
            if not in_order:
                tree = relabel_to(tree, handle.canon, ctx.taxon_table)
            niches.append(ci * n_side + cj)
            fits.append(float(elite.logL))
            # An elite whose place is not known keeps NaN, which the harvest
            # reads back as not known.
            lam = elite.lam if elite.lam is not None else (math.nan, math.nan)
            places.append((float(elite.z), float(lam[0]), float(lam[1])))
            states.append(flatten_host(tree.parent, tree.left_child,
                                       tree.right_child, tree.edge_len,
                                       n_nodes))
        if not niches:
            raise ValueError(
                "no elite of the snapshot lands on this device allocation, so "
                "there is nothing to resume from; the grid or the extent must "
                "differ from the run that wrote it")
        self._place(handle, np.asarray(niches, dtype=np.int32),
                    np.asarray(fits, dtype=np.float32),
                    np.asarray(states, dtype=np.float32),
                    np.asarray(places, dtype=np.float64))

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
        live = self._walker_rng(handle)
        n = min(len(device), len(live))
        live[:n] = device[:n]
        self._set_walker_rng(handle, live)
        # A restored elite fills an empty niche and adds no gain, and the
        # placement tallies no move, so both counters are set after it.
        self._set_counters(handle, gain, moves)

    def rng_state(self, handle: DeviceHandle) -> dict:
        """The host generator, and the per-walker states the kernel advances.

        The device states come back as an ``(M, 2)`` array of unsigned 64-bit
        words, ``s0`` then ``s1``, so that the value stores as a plain array.
        """
        return {
            "engine": self.caps.name,
            "host": handle.rng.bit_generator.state,
            "device": self._walker_rng(handle),
        }

    # -- the survey loop --------------------------------------------------

    def submit_batch(self, handle: DeviceHandle, keys, n_variations: int,
                     logl_floor: float) -> None:
        """Draw the parents of whole passes and hand them to the engine.

        The assignments for the whole chunk are drawn at once and the gate holds
        for the chunk, so no pass waits on the host.  The engine's ``_launch``
        queues the passes, or runs them and waits when it cannot queue.
        """
        params = handle.params
        M, K = params.n_walkers, params.walk_steps
        passes = max(1, n_variations // (M * K))
        if keys.size == 0:
            return

        # The driver's list holds niches.  The kernel loads a parent straight
        # out of the pool, so each drawn niche is turned into the slot it lives
        # in.  The draw stays over niches, which is what keeps the parent
        # selection a function of the run parameters.  The niches also go to
        # the engine, because the move tally measures each step's displacement
        # from its parent.
        assigns = keys[handle.rng.integers(0, keys.size, size=(passes, M))]
        slots = handle.known_slot[
            np.searchsorted(handle.known_niche, assigns)]
        # A parent within this band below the best counts as near the summit.
        # With the gate off every parent counts, so the counter reads as not
        # measured.
        if np.isfinite(logl_floor):
            top_band = PARENT_TIER_TOP * (handle.last_best - logl_floor)
        else:
            top_band = np.inf
        self._launch(handle,
                     np.ascontiguousarray(slots, dtype=np.int32),
                     np.ascontiguousarray(assigns, dtype=np.int32),
                     logl_floor, top_band)

    # -- reads ------------------------------------------------------------

    def read_stats(self, handle: DeviceHandle) -> Stats:
        """Read the survey statistics from the device counters.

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
        n_keys = self._n_slots(handle)
        gain, best, moves = self._counters(handle)
        if n_keys == 0:
            handle.last_best = float("-inf")
            return Stats(n_keys=0, gain=gain, best=float("-inf"),
                         elite_range=0.0, moves=moves)
        handle.last_best = best
        elite_range = best - self._min_occupied(handle)
        return Stats(n_keys=n_keys, gain=gain, best=best,
                     elite_range=max(elite_range, 0.0), moves=moves)

    def read_keys(self, handle: DeviceHandle, since: int) -> np.ndarray:
        """Copy the niche keys appended at or after ``since``, in niche order.

        Only the new slice moves, so a checkpoint does not copy the whole key
        array.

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
        n_slots = self._n_slots(handle)
        if n_slots <= since:
            return np.empty(0, dtype=np.int32)
        fresh_niche = self._read_pool(handle, "niche", since, n_slots)
        fresh_slot = np.arange(since, n_slots, dtype=np.int32)
        order = np.argsort(fresh_niche, kind="stable")
        fresh_niche, fresh_slot = fresh_niche[order], fresh_slot[order]

        merged_niche = np.concatenate([handle.known_niche, fresh_niche])
        merged_slot = np.concatenate([handle.known_slot, fresh_slot])
        keep = np.argsort(merged_niche, kind="stable")
        handle.known_niche = merged_niche[keep]
        handle.known_slot = merged_slot[keep]
        return fresh_niche

    def _occupied(self, handle: DeviceHandle, n_slots: int | None = None):
        """``(slots, niches, fitness)`` for the niches that hold an elite.

        Read from the pool, so the cost follows what the survey found and not
        the resolution it was run at.  Only the occupied slots move to the
        host.  The driver calls this at every checkpoint while the device is
        idle.  A caller that has read the slot count already passes it as
        ``n_slots``, so the device is not read for it again.
        """
        if n_slots is None:
            n_slots = self._n_slots(handle)
        if n_slots == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty, np.empty(0, dtype=np.float32)
        niches = self._read_pool(handle, "niche", 0, n_slots)
        fits = self._read_pool(handle, "fitness", 0, n_slots)
        live = fits > _OCCUPIED
        return (np.nonzero(live)[0].astype(np.int32), niches[live], fits[live])

    def read_map(self, handle: DeviceHandle) -> np.ndarray:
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

    def read_elites(self, handle: DeviceHandle) -> tuple:
        """Copy the occupied niches and their fitness to the host."""
        n_off, n_side, _grid_lo, _sink = handle.grid
        _slots, niches, fits = self._occupied(handle)
        ij = np.stack([niches // n_side - n_off, niches % n_side - n_off],
                      axis=1).astype(np.int64)
        order = np.lexsort((ij[:, 1], ij[:, 0]))
        return ij[order], np.asarray(fits, dtype=np.float64)[order]

    def read_trees(self, handle: DeviceHandle) -> dict:
        """Rebuild ``{(i, j): HifukuTree}`` from the device archive state."""
        n_off, n_side, _grid_lo, _sink = handle.grid
        slots, niches, _fits = self._occupied(handle)
        # Every elite is written in the same leaf order, so the node names and
        # the global index of each leaf are read once rather than per tree.
        layout = leaf_layout(handle.canon, handle.n_nodes, handle.n_leaves,
                             handle.ctx.taxon_table)
        out = {}
        rows = self._each_state(handle, slots)
        for (_slot, row), flat in zip(rows, niches):
            ci, cj = int(flat) // n_side, int(flat) % n_side
            out[(ci - n_off, cj - n_off)] = tree_from_state(
                row, handle.canon, handle.n_nodes, handle.n_leaves,
                handle.ctx.taxon_table, layout)
        return out

    def release(self, handle: DeviceHandle) -> None:
        """Give back the device memory of ``handle`` at once.

        A survey that is done with its handle can leave this to Python's
        collector.  The walker probe prepares one survey after another at
        large walker counts, and calls this so that each survey's memory is
        free before the next one allocates.  The handle is not usable after
        the call.  An engine overrides it; this default does nothing.
        """

    def finalize(self, handle: DeviceHandle):
        """Rebuild the host archive from the device fitness and state."""
        from hifuku.archive import Elite, EliteArchive

        ctx, params = handle.ctx, handle.params
        n_off, n_side, _grid_lo, _sink = handle.grid
        n_slots = self._n_slots(handle)
        slots, niches, fits = self._occupied(handle, n_slots)

        dropped = self._dropped(handle)
        capacity = self._capacity(handle)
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
        layout = leaf_layout(handle.canon, handle.n_nodes, handle.n_leaves,
                             ctx.taxon_table)
        # The residual and the place of each elite are the kernel's own
        # reading of its tree, the same reading that chose its niche.  That
        # reading sums float32 branch lengths, so a host reading of the same
        # tree differs in the last places; ``Capabilities.precision`` records
        # which is which.
        places = (self._read_pool(handle, "place", 0, n_slots)[slots]
                  if n_slots else np.empty((0, 3), dtype=np.float64))

        at_edge = False
        rows = self._each_state(handle, slots)
        for (_slot, row), flat, fit, place in zip(rows, niches, fits, places):
            z = place[0]
            lam = (None if math.isnan(place[1]) or math.isnan(place[2])
                   else (float(place[1]), float(place[2])))
            ci, cj = int(flat) // n_side, int(flat) % n_side
            if ci in (0, n_side - 1) or cj in (0, n_side - 1):
                at_edge = True
            # The kernel writes every elite in canonical form, and the archive
            # puts every tree it places into that form.  The second pass
            # changes nothing here, and it keeps one route into the archive.
            tree = tree_from_state(row, handle.canon, handle.n_nodes,
                                   handle.n_leaves, ctx.taxon_table, layout)
            archive.place((ci - n_off, cj - n_off),
                          Elite(logL=float(fit), tree=tree, z=float(z), lam=lam))
        if at_edge:
            warnings.warn(
                "elite archive reached the device allocation edge; the "
                "log-likelihood contour exceeds `extent` and was clipped.  "
                "Increase `extent`.", RuntimeWarning, stacklevel=2)
        return archive

    # -- the engine -------------------------------------------------------

    def fit(self, ctx: RunContext, params):
        """Size the run to this device and this gene."""
        raise NotImplementedError

    def _allocate(self, ctx: RunContext, params, common: dict,
                  n_restored: int) -> DeviceHandle:
        """Allocate the device state, and return the handle.

        ``common`` holds the fields of :class:`DeviceHandle`, which the engine
        passes to its own handle type.  The engine refuses a shape the device
        cannot hold.
        """
        raise NotImplementedError

    def _place(self, handle, niches, fits, states, places) -> None:
        """Place host-made elites in the pool: int32 flat niches, float32
        fitness, float32 flat states and float64 places, one row
        ``(z, lambda1, lambda2)`` for each elite.  A niche equal to the sink
        is dropped, and a niche held already keeps the better one."""
        raise NotImplementedError

    def _launch(self, handle, slots, parent_niches, logl_floor: float,
                top_band: float) -> None:
        """Run one pass per row of ``slots``, an int32 ``(passes, M)`` array of
        parent pool slots: queue the passes, or run them and wait when the
        engine cannot queue.  ``parent_niches`` holds the niche of each
        parent, for the move tally."""
        raise NotImplementedError

    def sync(self) -> None:
        """Wait for the queued passes to finish."""
        raise NotImplementedError

    def _n_slots(self, handle) -> int:
        """The number of claimed pool slots."""
        raise NotImplementedError

    def _read_pool(self, handle, name: str, lo: int, hi: int) -> np.ndarray:
        """Copy slots ``[lo, hi)`` of one pool field to the host: ``"niche"``
        (int32), ``"fitness"`` (float32) or ``"place"`` (float64, one row
        ``(z, lambda1, lambda2)`` for each slot)."""
        raise NotImplementedError

    def _each_state(self, handle, slots):
        """Yield ``(slot, row)`` of the flat tree state, for each slot."""
        raise NotImplementedError

    def _counters(self, handle) -> tuple:
        """``(gain, best, moves)``: the gain counter, the best fitness, and
        the cumulative move tally."""
        raise NotImplementedError

    def _set_counters(self, handle, gain: float, moves) -> None:
        """Set the gain counter, and the move tally unless ``moves`` is None."""
        raise NotImplementedError

    def _min_occupied(self, handle) -> float:
        """The smallest fitness of an occupied slot."""
        raise NotImplementedError

    def _dropped(self, handle) -> int:
        """The number of niches the survey reached and the full pool dropped."""
        raise NotImplementedError

    def _capacity(self, handle) -> int:
        """The number of slots in the pool."""
        raise NotImplementedError

    def _walker_rng(self, handle) -> np.ndarray:
        """The walker generator states, as a uint64 ``(M, 2)`` array."""
        raise NotImplementedError

    def _set_walker_rng(self, handle, words) -> None:
        """Set the walker generator states from a uint64 ``(M, 2)`` array."""
        raise NotImplementedError
