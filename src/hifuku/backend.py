"""The device interface that the survey driver runs against.

One driver holds the survey loop.  Each device supplies a backend that obeys the
protocol in this module.  The kernels stay as they are.  The backend is the thin
layer that starts them and reads the archive.

The concept of the design comes from BEAGLE, which solves the same problem in
the same field: one interface over several hardware implementations
(ayres2019beagle3), each of which describes what it can do.  Hifuku adopts that
concept as the ``Backend`` protocol, with one CPU and one CUDA implementation
that each describe themselves in a ``Capabilities`` record.  BEAGLE also lets
the caller give preference and requirement flags, against which the library
filters and ranks the implementations; Hifuku does not adopt this, and the
caller names the device.
Concept from: beagle-lib ecf2ba5d, libhmsbeagle/plugin/Plugin.h, Plugin;
libhmsbeagle/beagle.cpp, beagleCreateInstance.

Two rules make the protocol work.

1. ``submit_batch`` must not synchronize.  This rule lets the driver queue the
   next chunk of work before it calls the monitor, so host work overlaps device
   work.
2. A backend draws its own parent niches.  The driver owns the key list, the
   checkpoint cadence and the halt rule.  Each backend owns its search: the CPU
   engine draws a fresh parent at every step, and the GPU engine draws one
   parent per walker per pass.  Both are correct MAP-Elites, and each engine
   keeps the sampling its kernels are built around.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Capabilities:
    """What a backend is and what it can do.

    Attributes
    ----------
    name : str
        Backend name, for example ``"numba-cuda"`` or ``"cpu"``.
    unified_memory : bool
        True when a state read is pointer arithmetic.  On a discrete device this
        is False and the driver gives one warning for a ``trees`` monitor.  The
        driver never refuses the request.
    defaults : Mapping[str, Any]
        ``ArchiveParams`` field overrides that suit this device.  The mapping
        holds only the fields the backend wants to change, because a full
        parameter object cannot show which values the backend meant to set.
        This is the first layer of ``ArchiveParams.resolve``.
    can_read_trees : bool
        True when ``read_trees`` works.  A backend that cannot rebuild trees
        sets this False, and a ``trees`` monitor then raises at setup.
    precision : Mapping[str, str]
        The precision of each quantity the backend stores, by name: ``logL``,
        ``z`` and ``edge_len``.  Each value names the narrowest float type in
        the arithmetic that produced the stored value, storage included, as
        ``"float32"`` or ``"float64"``.  A survey record copies this, and a
        comparison between two records reads it.  An empty mapping records
        nothing, and a comparison refuses it.
    resumes_from : tuple of str
        The other engines whose snapshots this backend continues.  A snapshot
        carries its engine's random state, so a backend continues only a
        snapshot whose state it restores exactly.  The CUDA and WebGPU engines
        hold the same host generator and the same xoroshiro128+ word pair per
        walker, so each continues the other's.
    """

    name: str
    unified_memory: bool
    defaults: Mapping[str, Any] = field(default_factory=dict)
    can_read_trees: bool = True
    precision: Mapping[str, str] = field(default_factory=dict)
    resumes_from: tuple = ()


@dataclass(frozen=True)
class Stats:
    """Survey statistics read at one checkpoint.

    Every value is cumulative from the start of the run.  The driver takes the
    difference between two checkpoints to get the coverage and precision rates,
    which is why a backend must not reset these counters.

    Attributes
    ----------
    n_keys : int
        Occupied niches.
    gain : float
        Total elite gain, summed over every replacement of an elite.
    best : float
        Best log-likelihood found.
    elite_range : float
        ``best`` minus the smallest occupied log-likelihood.  This normalizes
        the precision rate.  Only the backend can measure it cheaply, because on
        a device it is a reduction over the fitness array.
    moves : np.ndarray or None
        Cumulative int64 counters per move type, shape
        ``(4, len(MOVE_COUNTERS))``; see ``constants.MOVE_COUNTERS``.  A
        backend that does not tally moves leaves this as ``None``.  The
        records of such a backend cannot be sealed.  The driver records a
        landscape, and ``digest.state_digest`` refuses a landscape without
        a move tally.
    """

    n_keys: int
    gain: float
    best: float
    elite_range: float
    moves: np.ndarray = None


@dataclass(frozen=True)
class RunContext:
    """The live objects that one survey runs against.

    A backend gets this once, in ``prepare``.  The context holds trees, an
    alignment and a model, so it does not travel between hosts.  A
    ``SurveyTask`` holds labels and indices instead, and a worker rebuilds the
    context from the plan.

    Attributes
    ----------
    anchors : tuple
        The three anchor trees that fix the chart.
    alignment, model
        The alignment under survey and its substitution model.
    start_trees : list
        Extra seed trees, normally the NJ tree of the surveyed gene.
    triangle : AnchorTriangle
        Anchor geometry.  It carries the chart metric.
    taxon_table : TaxonTable
        The shared namespace.
    quartet_n : int or None
        N_g, the size of the placement sample of the gene on a chart with
        the quartet metric
        (:func:`~hifuku.anchor_triangle.quartet_sample_size`).  The driver
        sets it once for each survey, after it settles the cell.  None for
        the branch score, and for a context that a caller gives to a
        backend directly.
    chart_label : str or None
        The name of the chart, for a warning or an error message.  None when
        the caller does not name it.
    """

    anchors: tuple
    alignment: Any
    model: Any
    start_trees: list
    triangle: Any
    taxon_table: Any
    quartet_n: int | None = None
    chart_label: str | None = None


@runtime_checkable
class Backend(Protocol):
    """The device interface.

    A handle is opaque to the driver.  A backend returns one from ``prepare``
    and gets it back on every later call.
    """

    caps: Capabilities

    def fit(self, ctx: RunContext, params):
        """Settle any parameter left to the engine, and return the parameters.

        The driver calls this before it allocates anything or counts a
        checkpoint, so the shape it plans against and the shape the backend
        launches are the same numbers.

        A backend that can measure what it holds asks for ``"auto"`` in its
        capability defaults and answers here, sizing the run to the memory of
        the machine and to the gene in ``ctx``.  A backend that cannot returns
        the parameters unchanged.  Either way the returned parameters must have
        nothing left as ``"auto"``.

        A parameter a layer named as a number is not fitted.  Only the fields
        the caller left open may be set here, which is what
        ``ArchiveParams.fitted`` enforces.

        Raise ``ValueError`` when the run does not fit at any shape.
        """

    def prepare(self, ctx: RunContext, params, *, n_restored: int = 0) -> Any:
        """Allocate the run and return its handle.  This does no survey work.

        ``n_restored`` is the number of elites that ``resume`` will place.  A
        backend with a fixed archive capacity must hold these elites as well as
        the niches that the budget can reach.  A fresh run gives zero.
        """

    def seed(self, handle) -> None:
        """Place the anchor trees and the start trees in the archive.

        A seed tree is placed without the log-likelihood gate.  Raise
        ``ValueError`` when no seed tree lands on the chart grid.
        """

    def resume(self, handle, archive, rng_state, gain: float = 0.0,
               moves=None) -> None:
        """Place a saved archive and restore the random state, in place of a seed.

        This is what makes a survey continuable.  A run is determined by the
        archive it walks from and the random state it draws with, because every
        pass draws its parents out of the archive and keeps no walker between
        passes, so restoring those two continues the survey rather than starting
        a similar one.

        The archive arrives as trees, which is how it is stored, so a device
        backend places them the way ``seed`` places the start trees.  Unlike a
        seed they carry their own log-likelihoods and are placed without
        recomputing one.

        ``rng_state`` is whatever ``rng_state`` returned, and is opaque to the
        driver.  ``gain`` is the value the elite gain counter had at the
        snapshot, and the counter continues from it.  ``moves`` is the
        cumulative move tally at the snapshot, shape
        ``(4, len(MOVE_COUNTERS))``.  The tally counters continue from it.
        When it is None, the counters start at zero.

        The driver reads the statistics directly after this call.  That read
        sets the best log-likelihood the move tally compares against, so a
        resumed run tallies against the best of the restored archive.
        """

    def rng_state(self, handle) -> dict:
        """Return the random state of this handle, for a later ``resume``.

        The contents are the backend's own.  A host backend has one generator; a
        device backend has that and the per-walker state the kernel advances.
        The value must survive a round trip through storage, so it holds arrays
        and plain numbers rather than live objects.
        """

    def submit_batch(self, handle, keys, n_variations: int,
                     logl_floor: float) -> None:
        """Run ``n_variations`` variations, or queue them.

        Draw the parents from ``keys``, which holds the niche keys the driver
        knows about.  Apply ``logl_floor`` as the log-likelihood gate: a
        variation below it does not make a niche.  Place every candidate before
        this call returns control to the driver, or queue the placement on the
        same stream.  A backend that can queue work returns without waiting,
        so that the driver can call the monitor while the device works; one
        that cannot may finish the work before it returns.  Either way, the
        driver calls ``sync`` before it reads.
        """

    def sync(self) -> None:
        """Wait for the queued work to finish."""

    def read_stats(self, handle) -> Stats:
        """Read the cumulative survey statistics.  Call after ``sync``."""

    def read_keys(self, handle, since: int) -> np.ndarray:
        """Return the niche keys added at or after index ``since``.

        The driver holds the full list and asks only for the new entries, so a
        device backend copies a small slice and not the whole array.  The key
        values are opaque to the driver, which gives them back to
        ``submit_batch``.
        """

    def read_map(self, handle) -> np.ndarray:
        """Return the dense log-likelihood grid, ``NaN`` where unoccupied.

        This is one bounded transfer.  The array is a copy, never a live buffer.
        """

    def read_elites(self, handle) -> tuple:
        """Return ``(ij, logl)`` for every occupied niche, in ascending ``(i, j)``.

        ``ij`` is an int64 array of shape (n, 2) in the coordinates of the
        archive keys; ``logl`` is float64 of shape (n,).  Call after ``sync``.
        The driver builds the landscape record from these at every checkpoint.
        Both arrays are copies.  The driver uses them after it submits the next
        chunk, so a later change to the archive must not change them.
        """

    def read_trees(self, handle) -> dict:
        """Return ``{(i, j): HifukuTree}`` for every occupied niche.

        The trees are copies.  The CPU archive changes during a run, so a
        reference to a live tree would show a later state than the checkpoint.
        """

    def finalize(self, handle) -> Any:
        """Return the completed ``EliteArchive``."""
