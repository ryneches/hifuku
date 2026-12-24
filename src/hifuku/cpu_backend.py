"""The host backend for the elite-archive survey.

The backend runs the same pass structure as the device backend.  One pass draws
``n_walkers`` parents, moves each parent ``walk_steps`` times, and places every
candidate together.  The GPU runs the walkers in parallel blocks.  This module
runs them in a loop.

At ``n_walkers = 1`` and ``walk_steps = 1`` a pass is one parent, one move and
one place, which is the sequential MAP-Elites survey.  This is the default for a
CPU run, and it is also the mode that compares the two engines walker by walker.

The walk is unconditional.  A move applies whether or not it improves the tree,
and each move writes one candidate.  Selection happens at the place, not during
the walk.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hifuku.archive import (
    Elite,
    EliteArchive,
    _vary,
    locate_tree,
)
from hifuku.backend import Capabilities, RunContext, Stats
from hifuku.constants import ARCHIVE_BATCH, GAIN_FIXED_BITS, MOVE_COUNTERS, PARENT_TIER_TOP
from hifuku.metric.branch_score import (require_branch_score_metric,
                                        require_measurable_anchors)
from hifuku.metric.quartet import QuartetMetric
from hifuku.pruning import log_likelihood

#: Elite gain in fixed point, in units of ``2**-GAIN_FIXED_BITS`` log-likelihood.
#: See ``constants.GAIN_FIXED_BITS``.
_GAIN_SCALE = float(2.0 ** GAIN_FIXED_BITS)

_CPU_DEFAULTS = {
    # One parent and one move per pass: the sequential survey.
    "n_walkers": 1,
    "walk_steps": 1,
    # The checkpoint cadence of the host survey.
    "checkpoint_every": ARCHIVE_BATCH,
}


@dataclass
class CpuHandle:
    """The live state of one host survey.

    Attributes
    ----------
    ctx : RunContext
        Trees, alignment, model and chart geometry.
    params : ArchiveParams
        The resolved run parameters.
    archive : EliteArchive
        The map from niche to elite.
    rng : numpy.random.Generator
        The move and parent-selection source.
    gain : float
        Total elite gain over the run.  The driver differences this between
        checkpoints.
    last_best : float
        The archive's best log-likelihood as of the last checkpoint.  The
        move tally reads this value for every pass of a batch.  It uses the
        same value for the whole batch, and does not refresh it pass by
        pass.
    moves : np.ndarray
        Cumulative int64 move counters, shape ``(4, len(MOVE_COUNTERS))``.
        See ``constants.MOVE_COUNTERS``.
    on_candidates : callable, optional
        Called with the candidate list of each pass.  Used by the tests to
        observe the pass structure.
    placement : QuartetPlacement or None
        The triangle and the anchor table of the gene, for a chart with the
        quartet metric.  None for the branch score.
    """

    ctx: RunContext
    params: Any
    archive: EliteArchive
    rng: Any
    gain: float = 0.0
    last_best: float = float("-inf")
    moves: np.ndarray = field(
        default_factory=lambda: np.zeros((4, len(MOVE_COUNTERS)), dtype=np.int64))
    on_candidates: Any = field(default=None, repr=False)
    placement: Any = field(default=None, repr=False)


@dataclass(frozen=True)
class QuartetPlacement:
    """The fixed parts of the placement of one gene on a quartet chart.

    The anchors do not change during a survey, so the backend computes these
    parts once, when it prepares the survey.  A walk step then reads the
    quartet columns of the walker only, on the sample of the gene, and
    computes its mean total quartet length again from them.

    Attributes
    ----------
    triangle : AnchorTriangle
        The anchor distances on the placement taxa of the gene
        (:func:`~hifuku.anchor_triangle.anchors_on_placement_taxa`).  Its
        metric compares
        trees on the placement sample of the gene, of ``n`` quartets.
    table : AnchorTable
        The topology and the scaled length of each quartet of each anchor on
        that sample (:meth:`~hifuku.metric.quartet.QuartetMetric.anchor_table`).
    n : int
        N_g, the size of the placement sample
        (:func:`~hifuku.anchor_triangle.quartet_sample_size`).
    """

    triangle: Any
    table: Any
    n: int

    @classmethod
    def build(cls, ctx: RunContext, cell: float) -> "QuartetPlacement":
        """Compute the triangle and the anchor table of the gene of ``ctx``.

        The gene is the first start tree.  Every walker holds its taxa.  The
        placement sample has ``ctx.quartet_n`` quartets, which the driver
        sets.  When the context does not set it, the function computes it
        from ``cell`` with :func:`~hifuku.anchor_triangle.quartet_sample_size`.

        Raises
        ------
        PlacementFloorError
            If the gene shares fewer than ``QUARTET_MIN_TAXA`` taxa with the
            three anchors.
        """
        return cls.for_gene(ctx.triangle, ctx.start_trees[0], ctx.taxon_table,
                            cell, n=ctx.quartet_n)

    @classmethod
    def for_gene(cls, chart, gene, taxon_table, cell: float,
                 n: int | None = None, warn: bool = True) -> "QuartetPlacement":
        """Compute the triangle and the anchor table of a gene on a chart.

        ``gene`` is a tree of the gene, normally its neighbor-joining tree.
        The placement sample has ``n`` quartets.  When ``n`` is None, the
        function computes it from ``cell`` with
        :func:`~hifuku.anchor_triangle.quartet_sample_size`.  With ``warn``
        False, that function does not give the warning for the cap.

        Raises
        ------
        PlacementFloorError
            If the gene shares fewer than ``QUARTET_MIN_TAXA`` taxa with the
            three anchors.
        """
        from hifuku.anchor_triangle import (anchors_on_placement_taxa,
                                            quartet_sample_size)
        from hifuku.archive import _set_global_leaf_indices

        anchors = (chart.r1, chart.r2, chart.r3)
        for tree in (gene, *anchors):
            _set_global_leaf_indices(tree, taxon_table)
        if n is None:
            n = quartet_sample_size(cell, chart, gene, taxon_table, warn=warn)
        triangle = anchors_on_placement_taxa(chart, gene, n=n)
        return cls(triangle=triangle,
                   table=triangle.tree_metric.anchor_table(anchors), n=int(n))

    def locate(self, tree) -> tuple[float, float, float]:
        """Return ``(lambda1, lambda2, z)`` of a tree that holds the gene's taxa.

        The result is that of :func:`~hifuku.archive.locate_tree` with the
        anchor distances on the placement taxa of the gene, bit for bit.
        """
        from hifuku.anchor_triangle import barycentric

        d = self.triangle.tree_metric.anchor_distances(tree, self.table)
        lam, z = barycentric(float(d[0]), float(d[1]), float(d[2]),
                             self.triangle)
        return float(lam[0]), float(lam[1]), float(z)


class CpuBackend:
    """Run the survey on the host.

    A state read is a dictionary lookup, so ``unified_memory`` is True and a
    ``trees`` monitor costs nothing beyond building the mapping.
    """

    def __init__(self):
        self.caps = Capabilities(name="cpu", unified_memory=True,
                                 defaults=dict(_CPU_DEFAULTS),
                                 can_read_trees=True,
                                 # The partials are float32 on both engines.
                                 # The host keeps float64 branch lengths, and
                                 # its metric reads them at float64.
                                 precision={"logL": "float32", "z": "float64",
                                            "lam": "float64", "edge_len": "float64"})

    def fit(self, ctx: RunContext, params):
        """Return the parameters unchanged: the host survey has one shape.

        This engine holds one walker and one move per pass, which is the
        sequential survey, and it allocates a tree at a time rather than a whole
        population.  There is nothing here for a memory measurement to size, so
        its capability defaults name numbers and no field is left open.
        """
        return params

    def prepare(self, ctx: RunContext, params, *,
                n_restored: int = 0) -> CpuHandle:
        """Allocate the archive and the generator.  This does no survey work.

        The host archive grows as it fills, so ``n_restored`` changes nothing
        here.

        Refuses a chart that cannot measure the surveyed gene.  A walker holds
        the gene's taxa for the whole survey, so an anchor sharing too few of
        them yields an undefined distance for every candidate rather than for
        some of them.  The device backend refuses the same combination in its
        own ``prepare``, so neither engine reaches the undefined path.

        For a chart with the quartet metric, this computes the anchor
        distances and the terms of the three anchors on the placement sample
        of the gene, of ``ctx.quartet_n`` quartets
        (:class:`QuartetPlacement`).  A gene below the placement
        floor raises ``PlacementFloorError`` here.  The archive keeps the
        chart from the chart search, as an archive read back from a survey
        file does.
        """
        if not ctx.start_trees:
            raise ValueError("a survey needs at least one start tree to seed")
        placement = None
        if isinstance(ctx.triangle.tree_metric, QuartetMetric):
            placement = QuartetPlacement.build(ctx, params.cell)
        else:
            require_branch_score_metric(ctx.triangle.tree_metric,
                                        "the CPU backend")
            require_measurable_anchors(ctx.start_trees[0], ctx.anchors)
        from hifuku.tree_io import reference_leaf_order

        archive = EliteArchive(cell=params.cell, origin=params.origin,
                               anchors=ctx.triangle,
                               taxon_table=ctx.taxon_table,
                               metric=ctx.triangle.tree_metric,
                               leaf_order=reference_leaf_order(
                                   ctx.start_trees[0]))
        return CpuHandle(ctx=ctx, params=params, archive=archive,
                         rng=np.random.default_rng(params.seed),
                         moves=np.zeros((4, len(MOVE_COUNTERS)), dtype=np.int64),
                         placement=placement)

    def seed(self, handle: CpuHandle) -> None:
        """Place the start trees without the gate.

        The seeds are trees over the surveyed gene's taxa.  An anchor tree
        carries its own taxa, so its likelihood covers a different number of
        them, and a likelihood over fewer taxa is larger for that reason alone.
        The archive ranks a niche by likelihood, so an anchor seed would hold
        the niche it lands in against every candidate that covers the gene.
        The anchors fix the chart's coordinates and are not candidates on it.
        """
        for tree in handle.ctx.start_trees:
            key, elite = self._evaluate(handle, tree)
            handle.archive.place(key, elite)
        if handle.archive.n_filled == 0:
            raise ValueError("no seed tree landed on the chart grid")

    def resume(self, handle: CpuHandle, archive, rng_state,
               gain: float = 0.0, moves=None) -> None:
        """Adopt a saved archive, generator, gain counter and move tally.

        This is done in place of seeding.  With ``moves`` None, the tally
        starts at zero.

        The elites are placed with the log-likelihoods they were saved with,
        rather than evaluated again.  Re-evaluating would give the same numbers
        at more cost, and would quietly hide a snapshot written under a
        different model.
        """
        from hifuku.archive import Elite, _set_global_leaf_indices

        for key in archive.keys:
            elite = archive.elites[key]
            # Through the accessor, not the elite: an archive read back from a
            # file holds its trees as newick and parses them on first touch.
            tree = archive.tree_at(key)
            _set_global_leaf_indices(tree, handle.ctx.taxon_table)
            handle.archive.place(key, Elite(logL=elite.logL, tree=tree,
                                            z=elite.z, lam=elite.lam))
        if handle.archive.n_filled == 0:
            raise ValueError("the snapshot holds no elite to resume from")
        handle.rng.bit_generator.state = rng_state["host"]
        handle.gain = float(gain)
        if moves is not None:
            handle.moves = np.array(moves, dtype=np.int64).reshape(
                handle.moves.shape)

    def rng_state(self, handle: CpuHandle) -> dict:
        """The generator state, which is all the random state a host run has.

        The engine's name travels with it, because a survey continues on the
        engine that wrote it and the state is what says which that was.
        """
        return {"engine": self.caps.name,
                "host": handle.rng.bit_generator.state}

    def submit_batch(self, handle: CpuHandle, keys, n_variations: int,
                     logl_floor: float) -> None:
        """Run ``n_variations`` variations as whole passes.

        A host archive is always current, so this backend draws its parents
        from its own key list rather than from the ``keys`` the driver holds.  A
        parent therefore comes from the niches that exist at the moment of the
        draw, which is the sampling of the sequential survey.

        This method reads ``best`` and ``top_band`` once, from
        ``handle.last_best`` at the last checkpoint.  Every pass of this call
        uses the same two values.  The device does the same.  Its tally kernel
        reads one archive-wide best and one band for a whole queued batch.
        Neither engine refreshes them pass by pass.  A parent the batch itself
        promotes to the summit is not counted as summit-adjacent until the next
        checkpoint.
        """
        params = handle.params
        n_walkers, walk_steps = params.n_walkers, params.walk_steps
        passes = max(1, n_variations // (n_walkers * walk_steps))
        best = handle.last_best
        if math.isfinite(logl_floor):
            top_band = PARENT_TIER_TOP * (best - logl_floor)
        else:
            top_band = float("inf")
        for _ in range(passes):
            self._one_pass(handle, n_walkers, walk_steps, logl_floor, best,
                           top_band)

    def _one_pass(self, handle, n_walkers, walk_steps, logl_floor, best,
                 top_band) -> None:
        """Draw the parents, walk them, then place every candidate together.

        Every move that returns a tree counts as one proposal.  A move that
        returns no tree made no proposal, and the pass does not count it.
        Each proposal gets a flag: non-finite, below the floor, or valid.
        Only a valid proposal goes to the archive.  Its outcome there adds to
        the new-niche, improved, or lost count.  The host archive has no chart
        boundary, so this pass never flags a proposal off-chart.

        A non-finite proposal never goes to the archive, also when the gate is
        off and the floor is ``-inf``.  Thus a ``-inf`` tree cannot fill an
        empty niche.  The device engine also never places such a tree.
        """
        ctx, params, archive = handle.ctx, handle.params, handle.archive
        candidates = []
        proposals = []   # (kind, flag, parent_key, parent_logL, key, cand_pos)
        for _ in range(n_walkers):
            if not archive.keys:
                break
            parent = archive.keys[int(handle.rng.integers(len(archive.keys)))]
            parent_logL = archive.elites[parent].logL
            tree = archive.elites[parent].tree
            for _ in range(walk_steps):
                child, kind = _vary(tree, ctx.taxon_table, handle.rng,
                                    params.sigma_slide, params.scale_width,
                                    params.move_thresholds)
                if child is None:
                    continue
                tree = child
                key, elite = self._evaluate(handle, child)
                if not math.isfinite(elite.logL):
                    flag, cand_pos = 3, None
                elif elite.logL < logl_floor:
                    flag, cand_pos = 2, None
                else:
                    flag, cand_pos = 0, len(candidates)
                    candidates.append((key, elite))
                proposals.append((kind, flag, parent, parent_logL, key,
                                  cand_pos))
        if handle.on_candidates is not None:
            handle.on_candidates(candidates)
        _, gain, outcomes = archive.place_batch(candidates, outcomes=True)
        handle.gain += gain
        self._tally(handle.moves, proposals, outcomes, best, top_band)

    def _tally(self, moves, proposals, outcomes, best, top_band) -> None:
        """Add each proposal's outcome to ``moves``, mirroring ``tally_moves``.

        ``moves`` is the handle's ``(4, len(MOVE_COUNTERS))`` int64 array,
        updated in place.  ``outcomes`` holds one ``(code, gain)`` pair per
        valid proposal.  The order matches the order this method appended
        them to the batch handed to ``place_batch``.
        """
        for kind, flag, parent, parent_logL, key, cand_pos in proposals:
            row = moves[kind]
            row[0] += 1   # proposals
            if flag == 2:
                row[2] += 1   # below_floor
            elif flag == 3:
                row[3] += 1   # nonfinite
            else:
                code, item_gain = outcomes[cand_pos]
                if code == 1:
                    row[4] += 1   # new_niche
                elif code == 2:
                    row[5] += 1   # improved
                    row[7] += int(math.floor(item_gain * _GAIN_SCALE + 0.5))
                else:
                    row[6] += 1   # lost
                di = key[0] - parent[0]
                dj = key[1] - parent[1]
                row[9] += di
                row[10] += dj
                row[11] += di * di
                row[12] += dj * dj
                row[13] += di * dj
            if parent_logL >= best - top_band:
                row[8] += 1   # parent_top

    def _evaluate(self, handle, tree):
        """Return the ``(key, Elite)`` of one tree on this chart.

        Under the quartet metric, the position comes from the anchor table
        of the gene, and the tree's mean total quartet length is computed
        again at each call.
        """
        ctx = handle.ctx
        if handle.placement is not None:
            from hifuku.archive import _set_global_leaf_indices
            _set_global_leaf_indices(tree, ctx.taxon_table)
            lam1, lam2, z = handle.placement.locate(tree)
        else:
            lam1, lam2, z = locate_tree(tree, ctx.taxon_table, ctx.triangle)
        logL = float(log_likelihood(tree, ctx.alignment, ctx.model))
        return handle.archive.niche_of(lam1, lam2), Elite(logL=logL, tree=tree,
                                                          z=z, lam=(lam1, lam2))

    def sync(self) -> None:
        """Return at once.  Host work is finished when it returns."""

    def read_stats(self, handle: CpuHandle) -> Stats:
        """Read the cumulative survey statistics.

        Non-finite elites are skipped, as they are in ``best_logL`` and in the
        device reduction.  ``max`` keeps the first item a comparison cannot
        beat, so a NaN among the values would set the best and the range by its
        position in the dictionary rather than by its magnitude.

        ``moves`` carries one counter set per move type.  See
        ``constants.MOVE_COUNTERS``.  Its ``off_chart`` column, index 1, stays
        zero.  The host archive's ``niche_of`` is unbounded, so no proposal
        here is ever off the chart.  The device's ``off_chart`` column counts
        proposals that landed outside its allocation.  A parity comparison of
        the two tallies must leave that column out.

        This also sets ``handle.last_best``, the reference the move tally reads
        for the near-the-summit count over every pass up to the next
        checkpoint.
        """
        vals = [elite.logL for elite in handle.archive.elites.values()
                if math.isfinite(elite.logL)]
        if not vals:
            handle.last_best = float("-inf")
            return Stats(n_keys=len(handle.archive.keys), gain=handle.gain,
                         best=float("-inf"), elite_range=0.0,
                         moves=handle.moves.copy())
        best = max(vals)
        handle.last_best = best
        return Stats(n_keys=len(handle.archive.keys), gain=handle.gain,
                     best=best, elite_range=best - min(vals),
                     moves=handle.moves.copy())

    def read_elites(self, handle: CpuHandle) -> tuple:
        """The occupied niches and their log-likelihoods, in key order."""
        keys = sorted(handle.archive.keys)
        ij = np.array(keys, dtype=np.int64).reshape(-1, 2)
        logl = np.array([handle.archive.elites[k].logL for k in keys],
                        dtype=np.float64)
        return ij, logl

    def read_keys(self, handle: CpuHandle, since: int) -> np.ndarray:
        """Return the positions of the keys added at or after ``since``.

        The values index ``archive.keys``, which only grows.  They are opaque to
        the driver.
        """
        return np.arange(since, len(handle.archive.keys), dtype=np.int64)

    def read_map(self, handle: CpuHandle) -> np.ndarray:
        """Return the elite log-likelihood grid, ``NaN`` where unoccupied."""
        return np.ma.filled(handle.archive.elevation_grid().astype(np.float64),
                            np.nan)

    def read_trees(self, handle: CpuHandle) -> dict:
        """Return ``{(i, j): HifukuTree}`` for every occupied niche.

        The mapping is a new dictionary.  A move returns a new tree and never
        changes its parent, so the tree objects of a snapshot stay as they were
        at the checkpoint.
        """
        return {key: handle.archive.tree_at(key) for key in handle.archive.keys}

    def finalize(self, handle: CpuHandle) -> EliteArchive:
        """Return the completed archive.

        Its trees are already in canonical form: the archive puts them there as
        they are placed, so a walk always draws its next parent from a tree
        numbered the same way a resumed survey would find it.  That is what
        makes carrying a survey on reach the same place as never stopping.
        """
        return handle.archive
