"""Run parameters for the elite-archive survey.

Two dataclasses hold every value that controls a survey.  ``ArchiveParams``
holds the values that have the same meaning on every backend.  ``GpuParams``
holds the values that only a device backend can use.  The two classes stay
separate so that a device value on a CPU run is an error and not a silent
no-effect setting.

Each field is one TOML key and one command-line flag.  The command-line surface
is generated from ``dataclasses.fields()``, so a new field costs one line here
and reaches all three surfaces.

A caller does not set the fields directly.  A caller gives ordered override
layers to :meth:`ArchiveParams.resolve`.  The layer order is the backend
capability defaults, then the plan file, then the command-line flags.  A field
that no layer names keeps the default that this module declares from
``constants.py``.

Two fields accept the word ``"auto"`` in place of a number, which asks the
engine to size them to the machine and the gene.  A layer that names a number
instead is law and no engine overrides it.  Between :meth:`ArchiveParams.resolve`
and :meth:`ArchiveParams.fitted` such a field holds the word, so the shape
properties refuse to answer rather than compute a pass size from it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping

from hifuku.constants import (
    ANCHOR_Q_MIN,
    ARCHIVE_CELL,
    ARCHIVE_CHECKPOINT_EVERY,
    DEVICE_PASSES_PER_CHECKPOINT,
    ARCHIVE_COVERAGE_EPS,
    ARCHIVE_GATE_WINDOW,
    ARCHIVE_GPU_EXTENT,
    ARCHIVE_LOGL_MARGIN,
    ARCHIVE_LOGL_MARGIN_COEFF,
    ARCHIVE_N_ITERS,
    ARCHIVE_PRECISION_EPS,
    ARCHIVE_WALK_K,
    ARCHIVE_WALK_M,
    B_FRAC_THRESHOLD,
    DEFAULT_SCALE_WIDTH,
    DEFAULT_SIGMA_SLIDE,
)

_POSITIVE = ("n_walkers", "walk_steps", "checkpoint_every", "gate_window")

#: A field left for the engine to size to the machine and the gene.
#:
#: The two fields that accept it, ``n_walkers`` and ``checkpoint_every``, are
#: both ``_tuning`` fields, so a value the engine chooses does not enter the task
#: digest and one batch keeps one identity wherever it runs.
AUTO = "auto"


def _asked(default):
    """A field that decides what a survey is looking for."""
    return field(default=default, metadata={"digested": True})


def _tuning(default):
    """A field that decides how the engine goes about looking.

    Each backend sets these from its own capabilities, so their value says which
    machine ran the survey rather than what the survey asked.
    """
    return field(default=default, metadata={"digested": False})


def digested_fields(cls) -> list:
    """Field names that decide what a survey asked, in name order.

    A parameter is digested when it changes the question and left out when it
    only changes how the machine goes about answering it.  The three that are
    left out, ``n_walkers``, ``walk_steps`` and ``checkpoint_every``, are the
    three each backend sets from its own capabilities, so digesting them would
    give one batch two identities depending on where it ran.

    The lookup has no default.  A field declared with a plain value rather than
    with :func:`_asked` or :func:`_tuning` raises here, so a parameter added
    without a decision stops the digest rather than silently falling out of it.
    """
    return sorted(f.name for f in fields(cls) if f.metadata["digested"])


class _Unset:
    """The type of :data:`UNSET`."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


#: Marker for a layer that does not set a field.
#:
#: A command-line layer holds ``UNSET`` for each flag the user did not give.
#: ``None`` carries its own meaning here: it is a valid value of ``logl_margin``
#: and of ``logl_floor``, where it turns the log-likelihood gate off.  A caller
#: that wants no gate therefore passes ``None``.
UNSET = _Unset()


def _merge(cls, layers) -> dict:
    """Merge override layers left to right and check every key.

    A layer value of :data:`UNSET` means that the layer does not set the field.
    Every other value, ``None`` included, sets the field.

    A field that accepts ``None`` also accepts the string ``"none"``.  TOML has
    no null, so a plan file writes ``logl_margin = "none"`` to turn the
    log-likelihood gate off and to make room for ``logl_floor``.  The command
    line takes the same word, so one spelling works on every surface.

    A field the engine can size accepts the string ``"auto"`` the same way, and
    any other word for it is refused here rather than at the point where a pass
    size is computed from it.
    """
    known = {f.name for f in fields(cls)}
    optional = {f.name for f in fields(cls) if f.type == "float | None"}
    sizable = {f.name for f in fields(cls) if f.type.endswith("| str")}
    merged: dict[str, Any] = {}
    for layer in layers:
        for key, value in layer.items():
            if key not in known:
                raise ValueError(
                    f"unknown {cls.__name__} field {key!r}; "
                    f"use one of {sorted(known)}")
            if value is UNSET:
                continue
            if key in optional and isinstance(value, str):
                value = None if value.lower() in ("none", "null", "") \
                    else float(value)
            if key in sizable and isinstance(value, str):
                if value.lower() != AUTO:
                    raise ValueError(
                        f"{cls.__name__} field {key!r} takes a count or the "
                        f"word {AUTO!r}, which leaves the value to the engine; "
                        f"{value!r} is neither")
                value = AUTO
            merged[key] = value
    return merged


@dataclass(frozen=True)
class ArchiveParams:
    """Survey parameters with the same meaning on every backend.

    Every field is declared with :func:`_asked` or :func:`_tuning`, which says
    whether it decides what the survey is looking for or only how the engine
    goes about looking.  :func:`digested_fields` reads that back, and the task
    digest covers the first group alone, so one batch keeps one identity
    wherever it runs.

    Attributes
    ----------
    cell : float or "auto"
        Niche side in barycentric units.  The grid is unbounded.  Two runs may
        set it differently inside one framework: it bins the plane the charts
        define rather than moving that plane, so a coarse sketch and a fine
        survey stay commensurable.

        ``"auto"`` takes it from the chart and the gene, as the step one
        topological move makes across the chart.  A cell wider than that step is
        a cell the survey cannot leave, and the width that satisfies it falls as
        one over the taxon count, so no fixed number serves trees of every size.
        Unlike the walker count this is a function of the data and not of the
        machine, so the driver settles it and both engines get the same grid.
    origin : float
        Grid origin on both axes.  The niche lattice is anchored here, so zero
        puts the corner of niche ``(0, 0)`` on an anchor vertex.  The reachable
        part of the chart is not centered on it, and the device extent covers
        the difference.
    n_iters : int
        The survey budget cap in variations.
    seed : int
        RNG seed.
    sigma_slide, scale_width : float
        Proposal widths for the branch moves.
    logl_margin : float, optional
        Relative log-likelihood gate as a fixed number of nats below the best
        tree found.  None leaves the gate to ``logl_margin_coeff``.
    logl_margin_coeff : float, optional
        Relative log-likelihood gate as this coefficient times the square root
        of the site count, used when ``logl_margin`` is None.  None as well
        turns the gate off and leaves the budget as the only limit.
    logl_floor : float, optional
        Absolute log-likelihood gate.  Not permitted together with
        ``logl_margin``.
    converge : bool
        Halt on discovery saturation when set.
    force_full_run : bool
        Run the full budget and ignore the halt.
    gate_window : int
        Trailing window in checkpoints for the halt rates.
    coverage_eps, precision_eps : float
        Halt thresholds on the windowed coverage and precision rates.
    checkpoint_every : int or "auto"
        Variations between two checkpoints.  This sets the halt granularity and
        the monitor resolution on both engines.  ``"auto"`` leaves it to
        :meth:`fitted`, which sets it from the walker count.
    n_walkers : int or "auto"
        Parents drawn per pass.  The GPU runs the walkers in parallel.  The CPU
        runs them in a loop.  ``"auto"`` leaves it to the engine, which sizes it
        to the memory the machine has and to the gene under survey.
    walk_steps : int
        Moves each walker makes per pass.  Each move writes one candidate.
    """

    cell: float | str = _asked(AUTO)
    origin: float = _asked(0.0)
    n_iters: int = _asked(ARCHIVE_N_ITERS)
    seed: int = _asked(0)
    sigma_slide: float = _asked(DEFAULT_SIGMA_SLIDE)
    scale_width: float = _asked(DEFAULT_SCALE_WIDTH)
    logl_margin: float | None = _asked(None)
    logl_margin_coeff: float | None = _asked(ARCHIVE_LOGL_MARGIN_COEFF)
    logl_floor: float | None = _asked(None)
    converge: bool = _asked(True)
    force_full_run: bool = _asked(False)
    gate_window: int = _asked(ARCHIVE_GATE_WINDOW)
    coverage_eps: float = _asked(ARCHIVE_COVERAGE_EPS)
    precision_eps: float = _asked(ARCHIVE_PRECISION_EPS)
    checkpoint_every: int | str = _tuning(ARCHIVE_CHECKPOINT_EVERY)
    n_walkers: int | str = _tuning(ARCHIVE_WALK_M)
    walk_steps: int = _tuning(ARCHIVE_WALK_K)

    def __post_init__(self) -> None:
        if self.logl_margin is not None and self.logl_floor is not None:
            raise ValueError(
                "set logl_margin or logl_floor, not both; "
                "to use a floor, set logl_margin to None")
        for name in _POSITIVE:
            value = getattr(self, name)
            if value != AUTO and value < 1:
                raise ValueError(f"{name} must be 1 or more")

    @classmethod
    def resolve(cls, *layers: Mapping[str, Any]) -> "ArchiveParams":
        """Build the parameters from ordered override layers.

        A later layer wins over an earlier one.  Give the layers in this order:
        the backend capability defaults, the plan file, then the command-line
        flags.  An unknown field name raises ``ValueError``.
        """
        return cls(**_merge(cls, layers))

    @property
    def needs_fitting(self) -> bool:
        """True while a field is still the word ``"auto"``.

        The driver settles such a run before it starts, so a backend and a
        monitor never see parameters for which this is True.
        """
        return AUTO in (self.n_walkers, self.checkpoint_every, self.cell)

    @property
    def needs_a_cell(self) -> bool:
        """True while the cell is still the word ``"auto"``.

        The cell comes from the chart and the gene rather than from the engine,
        so the driver reads it off the run context and both engines are then
        given the same grid.  See :meth:`with_cell`.
        """
        return self.cell == AUTO

    def with_cell(self, cell: float) -> "ArchiveParams":
        """These parameters with the niche side settled.

        Returns them unchanged when the caller stated a cell of its own.
        """
        if not self.needs_a_cell:
            return self
        return replace(self, cell=float(cell))

    def _sized(self, name: str) -> int:
        """One shape field, or a refusal if the engine has yet to set it."""
        value = getattr(self, name)
        if value == AUTO:
            raise ValueError(
                f"{name} is {AUTO!r} and has not been sized yet, so the shape "
                f"of this run is not decided; call ArchiveParams.fitted with "
                f"the walker count the engine holds before reading it")
        return int(value)

    @property
    def variations_per_pass(self) -> int:
        """Candidates that one pass makes."""
        return self._sized("n_walkers") * self.walk_steps

    @property
    def passes_per_checkpoint(self) -> int:
        """Passes that run between two checkpoints.

        A backend submits this many passes and then lets the driver read the
        statistics.  The count is 1 or more, so a checkpoint cadence smaller
        than one pass still makes progress.
        """
        return max(1, self._sized("checkpoint_every") // self.variations_per_pass)

    @property
    def variation_budget(self) -> int:
        """Variations the full budget makes, counted as the driver runs them.

        ``n_iters`` is the budget a caller asks for.  What a run makes is a whole
        number of checkpoints of a whole number of passes, so the count lands on
        a multiple of the pass size and a short budget still buys one checkpoint.
        This reads that count rather than ``n_iters``, so that a caller sizing an
        allocation against it is never given a figure the run can pass.

        A halt can stop a survey early.  This is the budget, so it is an upper
        bound on the variations made and on the niches they can occupy.
        """
        per_checkpoint = self.passes_per_checkpoint * self.variations_per_pass
        return max(1, self.n_iters // per_checkpoint) * per_checkpoint

    def fitted(self, n_walkers: int) -> "ArchiveParams":
        """These parameters with the sizable fields settled on a walker count.

        ``n_walkers`` is what the engine measured that it holds.  It is taken
        only where the parameters asked for it: a layer that named a count keeps
        that count, because a stated shape is what the caller wanted and no
        measurement overrides it.

        The cadence follows the walkers.  It is set so that
        ``passes_per_checkpoint`` holds at
        ``DEVICE_PASSES_PER_CHECKPOINT`` whatever the walker count, which keeps
        a sized run the same distance from the point where too many device
        passes share one parent snapshot.  When a halt is asked for, the cadence
        is then capped so that the budget holds a full ``gate_window`` of
        checkpoints: a halt reads a trailing window, and a budget with fewer
        checkpoints than that can never fire it.  The cap never takes the
        cadence below one pass, which would report a cadence no engine keeps.

        The grid is not settled here.  The cell and the origin come from the
        chart and the gene rather than from the machine, so the driver reads
        them off the run context with :meth:`on_grid` before it asks an engine
        for anything.

        Returns these parameters unchanged when nothing asked to be sized.
        """
        if not self.needs_fitting:
            return self

        walkers = (int(n_walkers) if self.n_walkers == AUTO
                   else int(self.n_walkers))
        cadence = self.checkpoint_every
        if cadence == AUTO:
            pass_size = walkers * self.walk_steps
            cadence = DEVICE_PASSES_PER_CHECKPOINT * pass_size
            if self.converge and not self.force_full_run:
                for_a_window = self.n_iters // max(1, self.gate_window)
                cadence = max(pass_size, min(cadence, for_a_window))
        return replace(self, n_walkers=walkers, checkpoint_every=int(cadence))


@dataclass(frozen=True)
class SelectionParams:
    """Thresholds the chart-selection policy applies.

    These reach the command line the same way the survey parameters do, from
    ``dataclasses.fields()``, so the selection surface cannot drift from the
    policy either.

    Attributes
    ----------
    tol : float
        The least reconstruction error a further chart must remove to earn its
        place.  Selection first covers every anchor, then keeps adding while
        each chart pays this much.
    q_min : float
        Least triangle quality a candidate chart may have.  Defaults to the
        threshold ``AnchorTriangle.from_anchors`` enforces, so a chart this
        policy chooses is one the survey will accept.  A triple that admits no
        planar triangle is discarded whatever this is set to.
    b_frac_min : float
        Least per-pair length overlap a candidate chart may have, on the same
        reasoning.  A pair below it has saturated the metric, which can no
        longer tell those two anchors apart.
    """

    tol: float = 0.01
    q_min: float = ANCHOR_Q_MIN
    b_frac_min: float = B_FRAC_THRESHOLD

    @classmethod
    def resolve(cls, *layers: Mapping[str, Any]) -> "SelectionParams":
        """Build the thresholds from ordered override layers.

        A later layer wins over an earlier one.  An unknown field name raises
        ``ValueError``.
        """
        return cls(**_merge(cls, layers))


@dataclass(frozen=True)
class GpuParams:
    """Survey parameters that only a device backend can use.

    Attributes
    ----------
    extent : float or "auto"
        Half-extent of the device niche allocation, measured from ``origin``.

        ``"auto"`` takes it from the chart, as the half-width of the part of the
        chart the metric can reach.  Both terms of the metric are bounded, so no
        two trees are further apart than ``sqrt(2 - w)`` and a barycentric
        coordinate is confined to ``[1 - R/h, R/h]`` about a midpoint of one
        half.  A grid wider than that holds cells no survey can occupy.

        A number instead is a memory bound and not a limit on the chart domain:
        a tree outside it is placed in the sink and dropped.
    """

    extent: float | str = AUTO

    @classmethod
    def resolve(cls, *layers: Mapping[str, Any]) -> "GpuParams":
        """Build the parameters from ordered override layers.

        A later layer wins over an earlier one.  An unknown field name raises
        ``ValueError``.
        """
        return cls(**_merge(cls, layers))
