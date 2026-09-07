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
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any, Mapping

from hifuku.constants import (
    ANCHOR_Q_MIN,
    ARCHIVE_CELL,
    ARCHIVE_CHECKPOINT_EVERY,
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
    """
    known = {f.name for f in fields(cls)}
    optional = {f.name for f in fields(cls) if f.type == "float | None"}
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
    cell : float
        Niche side in barycentric units.  The grid is unbounded.  Two runs may
        set it differently inside one framework: it bins the plane the charts
        define rather than moving that plane, so a coarse sketch and a fine
        survey stay commensurable.
    origin : float
        Grid origin on both axes.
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
    checkpoint_every : int
        Variations between two checkpoints.  This sets the halt granularity and
        the monitor resolution on both engines.
    n_walkers : int
        Parents drawn per pass.  The GPU runs the walkers in parallel.  The CPU
        runs them in a loop.
    walk_steps : int
        Moves each walker makes per pass.  Each move writes one candidate.
    """

    cell: float = _asked(ARCHIVE_CELL)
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
    checkpoint_every: int = _tuning(ARCHIVE_CHECKPOINT_EVERY)
    n_walkers: int = _tuning(ARCHIVE_WALK_M)
    walk_steps: int = _tuning(ARCHIVE_WALK_K)

    def __post_init__(self) -> None:
        if self.logl_margin is not None and self.logl_floor is not None:
            raise ValueError(
                "set logl_margin or logl_floor, not both; "
                "to use a floor, set logl_margin to None")
        for name in _POSITIVE:
            if getattr(self, name) < 1:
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
    def variations_per_pass(self) -> int:
        """Candidates that one pass makes."""
        return self.n_walkers * self.walk_steps

    @property
    def passes_per_checkpoint(self) -> int:
        """Passes that run between two checkpoints.

        A backend submits this many passes and then lets the driver read the
        statistics.  The count is 1 or more, so a checkpoint cadence smaller
        than one pass still makes progress.
        """
        return max(1, self.checkpoint_every // self.variations_per_pass)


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
    extent : float
        Half-extent of the device niche allocation.  This is a memory bound and
        not a limit on the chart domain.
    """

    extent: float = ARCHIVE_GPU_EXTENT

    @classmethod
    def resolve(cls, *layers: Mapping[str, Any]) -> "GpuParams":
        """Build the parameters from ordered override layers.

        A later layer wins over an earlier one.  An unknown field name raises
        ``ValueError``.
        """
        return cls(**_merge(cls, layers))
