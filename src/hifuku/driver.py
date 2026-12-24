"""The shared MAP-Elites survey loop.

One driver runs the survey for every backend.  The driver owns the checkpoint
cadence, the halt rule and the monitor.  A backend owns the search: it draws its
own parents and applies its own moves.

The order of the loop carries the design.

    ask the backend for the shape it holds
    seed the archive
    submit the first chunk
    at each checkpoint:
        sync
        read the statistics
        read the elites
        refresh the key list
        read the map and the trees, if a monitor asked for them
        submit the next chunk          <- the device is busy again
        build the landscape row
        call the monitor

The next chunk goes to the device before the landscape row is built and before
the monitor runs.  Thus that host work overlaps device work, and it costs no
device idle time while it takes less time than one chunk.  The reads, the halt
test and the key refresh must come first, because the next chunk changes the
archive, so the device is idle for them.  In the terms of Volkov (2016, §3.9),
the host's latency is hidden when the device stays at its throughput limit.

One driver runs two halt rules, and ``halt_rule`` selects one.  The QD-score
rule is the default.  At each checkpoint the driver records the sum, the count
and the running minimum of the elite log-likelihoods it reads.  The survey
halts when a doubling of effort multiplies the QD-score by ``2**qd_tau`` or
less.  The code of this rule is in :mod:`hifuku.halt`.  The rate rule is the
option.  It halts on the trailing window of ``rate_window`` checkpoints that
:func:`windowed_rates` measures.

The driver decides the halt for every engine, so each parameter of each rule
has one meaning on every engine.  The CPU survey is the parity oracle for the
GPU survey, so each rule must have one implementation.  This is a correctness
requirement.
"""
from __future__ import annotations

import dataclasses
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np

from hifuku.constants import (HALT_QD_GUARD_DOUBLINGS, HALT_QD_GUARD_VARIATIONS,
                              LANDSCAPE_WIDTH)
from hifuku.halt import (budget_message, growth_exponent, past_guard,
                         qd_halts, qd_scores)
from hifuku.landscape import landscape_row
from hifuku.monitor import Checkpoint, bind_monitor


@dataclass
class ArchiveResult:
    """A completed survey: the archive, its history, and the halt state.

    ``history`` has one row per checkpoint of
    ``(iteration, n_filled, best_logL, coverage_rate, precision_rate)``, after a
    first row that records the seeded archive.  The two rates are scale
    invariant.  See :func:`windowed_rates`.  They are NaN until a full window of
    checkpoints has run.

    ``params`` is the shape the run actually had, which is not always the shape
    the caller passed: a parameter left as ``"auto"`` is settled by the engine
    against the memory it holds and the gene under survey.  A caller that
    records what a survey cost records these rather than its own.
    """

    archive: object
    history: np.ndarray
    #: One landscape row per history row; see :mod:`hifuku.landscape`.  A run
    #: resumed from a parent with no landscape holds rows for its own
    #: checkpoints only.  These rows match the last ``len(landscape)`` history
    #: rows.
    landscape: np.ndarray = None
    #: The move tally of each checkpoint, one ``(4, len(MOVE_COUNTERS))``
    #: int64 block per landscape row.  Each block is the difference of the
    #: engine's cumulative counters since the previous row, and the seed row is
    #: zero.  A run resumed from a parent with no tally holds blocks for its
    #: own checkpoints only.  None when the engine keeps no tally.
    moves: np.ndarray = None
    #: The QD-score rows: float64 of shape ``(n_rows, 3)``, with columns
    #: ``S, N, m``.  ``S`` is the exact sum of the elite log-likelihoods,
    #: ``N`` their count and ``m`` the lowest elite the survey has held.
    #: There is one row per landscape row, the seed row included.  A run
    #: resumed from a parent with no QD-score rows holds rows for its own
    #: checkpoints only.  These rows match the last ``len(qd)`` history rows.
    #: See :mod:`hifuku.halt`.
    qd: np.ndarray = None
    #: The seconds each checkpoint of this call took, one per checkpoint.  On
    #: a device engine this is device time; on the host it is the elapsed time
    #: of the chunk.  A resumed call lists its own checkpoints only.  This
    #: varies between runs, so it is a fact of a record and not its state.
    checkpoint_seconds: tuple = ()
    #: The elapsed seconds of the three phases of this call, the same on every
    #: engine: ``setup`` (the grid, the engine's preparation, the seed or the
    #: restore, and the first reads), ``illumination`` (the checkpoints) and
    #: ``finish`` (the final read of the archive and the result).  Like
    #: ``checkpoint_seconds``, these vary between runs.
    phase_seconds: dict = dataclasses.field(default_factory=dict)
    halted: bool = False
    halt_iter: int = -1
    params: object = None
    #: N_g, the size of the quartet sample that placed the gene
    #: (:func:`~hifuku.anchor_triangle.quartet_sample_size`).  Zero for the
    #: branch score.
    quartet_n: int = 0
    #: Everything a further call needs to carry this survey on.  See
    #: :class:`RunSnapshot`.
    snapshot: "RunSnapshot | None" = None
    #: The state digest of the snapshot this survey resumed, or empty when it
    #: seeded.  The driver computes it from the snapshot it was given, so a
    #: record takes where it started from the engine and not from its caller.
    #: See :func:`hifuku.seal.archive_state`.
    start_state: str = ""
    #: The shoreline of the final archive on the per-tree Kishino-Hasegawa
    #: scale, or None.  The driver computes it only for a monitor that names
    #: ``shoreline`` and a context that carries an alignment.  It is a report,
    #: not part of the record.  See :func:`hifuku.analysis.shoreline`.
    shoreline: object = None


@dataclass(frozen=True)
class RunSnapshot:
    """A survey stopped mid-flight, and everything needed to carry it on.

    A survey is determined by the archive it walks from and the random state it
    draws with.  Every pass draws its parents out of the archive and keeps no
    walker afterwards, so those two are the whole of it: restoring them
    continues the survey rather than starting a similar one.

    The rest is the driver's own bookkeeping, which decides what a resumed run
    reports rather than what it computes.  ``variations`` is the count made so
    far, so the history of a resumed run continues on one axis.  ``cp_new`` and
    ``cp_gain`` are the trailing window the rate rule reads, and ``qd`` holds
    the rows the QD-score rule reads.  Thus a run that resumes can halt on the
    checkpoints either side of the break, under either rule.

    Attributes
    ----------
    archive : EliteArchive
        The map as it stood, holding trees rather than device state, so a
        snapshot survives a move to another machine.
    rng : dict
        The engine's random state, from ``Backend.rng_state``.  Opaque here.
    keys : np.ndarray
        The niche list the driver draws parents from, in its order.  The order
        is part of the run and not a detail of it: a pass draws indices into
        this list, so a list holding the same niches differently arranged walks
        from different parents.  A device backend hands the driver one sorted
        slice per pass, and a resumed run places every elite in a single pass,
        so the order cannot be recovered from the archive and is carried here.
    variations : int
        Variations made before the snapshot.
    cp_new, cp_gain : tuple
        New niches and elite gain, per checkpoint, for the rate-rule window.
    gain : float
        The engine's elite gain counter at the snapshot.  A resumed run starts
        its counter at this value.  The halt window reads differences of this
        counter, and a host sum of float64 gains rounds differently when it
        starts from zero.  With the counter restored, a resumed run and an
        unbroken run read the same differences to the last bit.
    history : np.ndarray
        The rows the run has written, so a resumed run extends them.
    landscape : np.ndarray
        One landscape row per history row.  See :mod:`hifuku.landscape`.  A
        run resumed from a parent with no landscape holds rows for its own
        checkpoints only, which match the last ``len(landscape)`` history
        rows.
    moves : np.ndarray
        The move tally of each checkpoint, one block per landscape row.  See
        :attr:`ArchiveResult.moves`.  A resumed run extends it.
    moves_total : np.ndarray
        The engine's cumulative move tally at the snapshot, ``(4,
        len(MOVE_COUNTERS))`` int64.  A resumed run starts its counters at
        this value, so its differences are the ones an unbroken run reads.
        None when the engine keeps no tally.
    qd : np.ndarray
        The QD-score rows, columns ``S, N, m``, one row per landscape row.
        See :attr:`ArchiveResult.qd`.  A resumed run extends them, so it
        decides its halt as an unbroken run does.  None for a parent that
        holds no QD-score rows.
    params : ArchiveParams
        The shape the run had.  A resumed run is given its own budget, and this
        records what the earlier leg used.
    """

    archive: object
    rng: dict
    keys: np.ndarray
    variations: int
    cp_new: tuple = ()
    cp_gain: tuple = ()
    gain: float = 0.0
    history: np.ndarray = None
    #: The landscape row of each checkpoint; see
    #: :attr:`ArchiveResult.landscape`.
    landscape: np.ndarray = None
    params: object = None
    #: The move tally of each checkpoint; see :attr:`ArchiveResult.moves`.
    moves: np.ndarray = None
    #: The cumulative move tally at the snapshot.
    moves_total: np.ndarray = None
    #: The QD-score row of each checkpoint; see :attr:`ArchiveResult.qd`.
    qd: np.ndarray = None


def windowed_rates(cp_new, cp_gain, elite_range, rate_window, n_filled):
    """Trailing-window coverage and precision rates for the halt.

    Both rates are scale invariant in the size of the domain.  ``coverage`` is
    the growth of the filled set per checkpoint, as a fraction of the filled
    count.  ``precision`` is the mean per-niche elite gain per checkpoint, as a
    fraction of the elite range.

    The division by ``n_filled`` makes both rates settle toward zero whether the
    domain holds tens of niches or tens of thousands.  One pair of thresholds
    therefore fits any cell size and any gate margin.

    Both rates are NaN until ``rate_window`` checkpoints exist.  A NaN compares
    False against a threshold, so a short run does not halt by accident.
    """
    if len(cp_new) < rate_window or n_filled == 0:
        return float("nan"), float("nan")
    denom = rate_window * n_filled
    coverage_rate = sum(cp_new[-rate_window:]) / denom
    precision_rate = sum(cp_gain[-rate_window:]) / (denom * elite_range)
    return coverage_rate, precision_rate


def survey_halted(coverage_rate, precision_rate, rate_coverage_eps,
                  rate_precision_eps):
    """The rate rule: both windowed rates at or below their thresholds.

    Coverage is the crisp signal.  Precision uses a loose threshold because
    refinement inside a niche never fully stops.
    """
    return (coverage_rate <= rate_coverage_eps
            and precision_rate <= rate_precision_eps)


def _site_count(ctx) -> int:
    """Sites in the surveyed alignment, for the gate that scales with them.

    The driver holds the context only to hand it to the backend, so it does not
    require one that carries an alignment.  A context without one reports a
    single site, which reduces the scaled gate to its coefficient.  Every
    context a survey builds carries an alignment; the ones that do not belong to
    tests driving a scripted backend, where no likelihood is evaluated and no
    gate can bind.
    """
    weights = getattr(getattr(ctx, "alignment", None), "weights", None)
    if weights is None:
        return 1
    return int(np.asarray(weights).sum())


def _floor(params, best, n_sites):
    """The current log-likelihood gate floor.

    An absolute floor is fixed.  ``logl_margin`` holds a fixed number of nats
    below the best tree found.  Failing both, the margin scales with the
    alignment, as ``logl_margin_coeff`` times the square root of ``n_sites``:
    a log-likelihood is a sum over sites, so a fixed margin admits a wide
    region of tree space for a short alignment and a narrow one for a long
    alignment.  With none of the three, the gate is off and the budget alone
    limits the survey.
    """
    if params.logl_floor is not None:
        return float(params.logl_floor)
    if params.logl_margin is not None:
        return float(best) - float(params.logl_margin)
    coeff = getattr(params, "logl_margin_coeff", None)
    if coeff is not None:
        return float(best) - float(coeff) * math.sqrt(max(int(n_sites), 1))
    return float("-inf")


def _gate_height(params, n_sites):
    """The height of the survey's gate below its best tree, in nats.

    None under an absolute floor, whose height below the best tree changes
    as the best tree rises, and None when the gate is off.
    """
    if params.logl_floor is not None:
        return None
    if params.logl_margin is not None:
        return float(params.logl_margin)
    coeff = getattr(params, "logl_margin_coeff", None)
    if coeff is None:
        return None
    return float(coeff) * math.sqrt(max(int(n_sites), 1))


def _has_alignment(ctx) -> bool:
    """True when the context carries an alignment and a model.

    A context without them belongs to a test that drives a scripted backend.
    """
    return (getattr(ctx, "alignment", None) is not None
            and getattr(ctx, "model", None) is not None)


def _closing_shoreline(archive, ctx, params, n_sites):
    """The shoreline of the final archive, or None for fewer than two elites."""
    from hifuku.analysis import kh_scale, shoreline
    if len(archive.keys) < 2:
        return None
    scale = kh_scale(archive, ctx.alignment, ctx.model)
    return shoreline(scale, _gate_height(params, n_sites))


def _elites(backend, handle, floor):
    """Read what the landscape row of this checkpoint needs.

    Return ``(ij, logl, floor)``, the arguments of :func:`landscape_row`.
    With the gate off, the floor of the record is the lowest occupied
    log-likelihood, so every elite counts.  The arrays are copies, so the
    driver can build the row after the next chunk starts.
    """
    ij, logl = backend.read_elites(handle)
    if not np.isfinite(floor):
        floor = float(np.min(logl)) if logl.size else 0.0
    return ij, logl, floor


def _qd_row(logl, rows) -> tuple:
    """The QD-score row ``(S, N, m)`` of one checkpoint.

    ``logl`` holds the log-likelihood of every occupied niche, relics below
    the gate floor included.  ``S`` is their sum by :func:`math.fsum`, so it
    is exact and does not depend on the order of the elites or on the engine.
    ``m`` is the lowest elite of this checkpoint and of every earlier row in
    ``rows``.
    """
    logl = np.asarray(logl, dtype=np.float64)
    lowest = float(logl.min()) if logl.size else math.inf
    if rows:
        lowest = min(rows[-1][2], lowest)
    return (math.fsum(logl.tolist()), float(logl.size), lowest)


def _qd_decision(history, qd_rows, tau):
    """Apply the QD-score rule to the last of ``qd_rows``.

    The rows match the last ``len(qd_rows)`` history rows, which give their
    variation counts.  Return ``(halts, beta, variations, qd)``.  ``beta`` is
    None before the guard, while the growth exponent is undecided, and while
    the last row counts no elites.  ``qd`` holds the QD-score of each row
    under the offset of the last row.
    """
    return _qd_decide(*_QDSeries(history, qd_rows).arrays(), tau)


class _QDSeries:
    """The variation count and the QD-score row ``(S, N, m)`` of each
    checkpoint, as float64 arrays that grow by doubling.

    The survey loop decides on the whole series at every checkpoint.  Holding
    the series as arrays and adding one value per checkpoint costs O(1) per
    checkpoint, where building arrays again from the row lists costs time in
    proportion to the checkpoints so far, so over a long survey the cost was
    quadratic.  The values are those of the lists, so every decision is the
    same.
    """

    def __init__(self, history, qd_rows):
        n = len(qd_rows)
        self._data = np.empty((4, max(16, 2 * n)), dtype=np.float64)
        self._n = n
        if n:
            # The rows match the last len(qd_rows) history rows.
            self._data[0, :n] = [row[0] for row in history[-n:]]
            self._data[1:, :n] = np.asarray(qd_rows, dtype=np.float64).T

    def append(self, variations, row) -> None:
        """Add the checkpoint at ``variations`` with QD-score row ``row``."""
        if self._n == self._data.shape[1]:
            grown = np.empty((4, 2 * self._n), dtype=np.float64)
            grown[:, :self._n] = self._data
            self._data = grown
        self._data[0, self._n] = variations
        self._data[1:, self._n] = row
        self._n += 1

    def arrays(self) -> tuple:
        """``(variations, sums, counts, minima)``, views of the checkpoints so far."""
        n = self._n
        return tuple(self._data[k, :n] for k in range(4))


def _qd_decide(variations, sums, counts, minima, tau):
    """:func:`_qd_decision` on the series as arrays, one entry per checkpoint."""
    i = len(counts) - 1
    # An archive with no elites has m = inf, so its QD-score is NaN.  The
    # rule stays undecided until the archive holds an elite.
    if counts[i] == 0.0:
        return False, None, variations, np.full(len(counts), np.nan)
    qd = qd_scores(sums, counts, minima[i])
    halts = qd_halts(variations, sums, counts, minima, i, tau)
    beta = (growth_exponent(variations, qd, i)
            if past_guard(variations, i) else None)
    return halts, beta, variations, qd


def _resolve_cell(ctx, params):
    """Settle the niche side from the chart and the gene.

    A cell wider than the step one nearest-neighbor interchange makes is a cell
    the survey cannot leave, and that step falls as one over the taxon count, so
    no fixed width serves trees of every size.  The interchange and not any
    topological move: a prune-regraft replaces a path of splits rather than one,
    so it crosses many cells at once and no width resolves both.  See
    :func:`~hifuku.anchor_triangle.resonant_cell`.

    The cell is a function of the data and not of the machine, so this runs once
    in the driver rather than in each engine, and both engines are given the
    same grid.  That is what keeps the host survey a parity oracle for the
    device survey.

    A context without a chart or a seed tree cannot answer, and is refused. That
    is the scripted backend of the tests, which measures no tree and so has to
    state its cell rather than ask for one.

    For a chart with the quartet metric, ``"auto"`` is ``ARCHIVE_CELL``, and
    an explicit cell is kept.  The placement sample of the gene is then sized
    to the cell (:func:`_resolve_quartet_sample`).
    """
    from hifuku.anchor_triangle import resonant_cell

    triangle = getattr(ctx, "triangle", None)
    seeds = getattr(ctx, "start_trees", None)
    if not params.needs_a_cell:
        return params

    if triangle is None or not seeds:
        raise ValueError(
            "the niche side is set from the chart and the gene, and this run "
            "context carries no chart or no seed tree to read it from; give "
            "cell explicitly")

    return params.with_cell(resonant_cell(triangle, seeds[0], ctx.taxon_table))


def _resolve_quartet_sample(ctx, params, task=None, warn=True):
    """Return the context with N_g, the placement sample of its gene, set.

    For a chart with the quartet metric, N_g is
    :func:`~hifuku.anchor_triangle.quartet_sample_size` of the cell of
    ``params`` at the first start tree, which is the neighbor-joining tree of
    the gene in a survey.  The cap is the sample size of the chart metric.
    N_g is a function of the data and not of the machine, so the driver
    computes it once, as it does the cell, and every engine places the gene
    on the same sample.

    With ``warn`` True, the function gives the warning for a gene that needs
    more than the cap.  :func:`run_survey` asks for it only when a survey
    starts, not when it continues, and :func:`fit_survey` does not ask for
    it.  Thus a survey gives the warning once for each gene and chart, also
    when it runs in segments.  The warning names the gene from ``task`` and
    the chart from ``ctx.chart_label``.  When the context does not name the
    chart, the warning gives the position of the chart from ``task``.

    For the branch score, or a context without a chart or a start tree, the
    function returns the context unchanged.
    """
    import dataclasses

    from hifuku.anchor_triangle import quartet_sample_size
    from hifuku.metric import QuartetMetric

    triangle = getattr(ctx, "triangle", None)
    seeds = getattr(ctx, "start_trees", None)
    if not seeds or not isinstance(getattr(triangle, "tree_metric", None),
                                   QuartetMetric):
        return ctx
    gene = None if task is None else str(task.gene)
    chart = getattr(ctx, "chart_label", None)
    if chart is None and task is not None:
        chart = str(task.chart)
    n = quartet_sample_size(params.cell, triangle, seeds[0], ctx.taxon_table,
                            gene_label=gene, chart_label=chart, warn=warn)
    return dataclasses.replace(ctx, quartet_n=n)


def fit_survey(backend, ctx, params):
    """The parameters a survey runs at, with every ``"auto"`` field settled.

    The cell comes first, and it comes from the data rather than from the
    engine (``_resolve_cell``).  Both engines are then given the same grid,
    which keeps the host survey a parity oracle for the device survey.

    The engine then settles the walker count and the checkpoint cadence.  A
    walker count is bounded by the memory of the machine and by the cost of
    the gene, and only the engine knows both.  The CUDA engine bounds the
    count by two waves of resident walkers (``walker_wave``,
    ``DEVICE_WALK_WAVES``), by ``ARCHIVE_WALK_M`` and by
    ``DEVICE_WALKER_MEMORY_SHARE`` of the device memory; the WebGPU engine
    by one storage binding and ``ARCHIVE_WALK_M``.  The walker probe
    (:mod:`hifuku.walker_probe`) then times passes up to the bound.  So
    each device runs the smallest count near its best throughput.

    :func:`run_survey` does these steps first, and between them it sets the
    quartet sample of the gene (:func:`_resolve_quartet_sample`), so that
    the engine sizes the run against it.  A caller that runs one survey in
    segments calls this function once, against the budget of the whole
    survey, and gives each segment the result with the segment's own
    ``n_iters``.  Under a halt rule the cadence depends on the budget, so a
    segment fitted alone gets the cadence of its own short budget.

    This function does not give the warning for a gene that needs more
    quartets than the cap.  :func:`run_survey` gives it when the survey
    starts.
    """
    params = _resolve_cell(ctx, params)
    return backend.fit(_resolve_quartet_sample(ctx, params, warn=False),
                       params)


def _shape_of(resume, params, backend):
    """The parameters a continued survey runs at: the shape it is continuing.

    A resumed survey inherits the walker count and the checkpoint cadence of the
    run it carries on, rather than sizing itself to the machine again.  The
    device holds one random state per walker, so a run that fitted a different
    count could not restore them and would not be a continuation.  Inheriting
    the shape makes that exact by construction, and a device that cannot hold it
    refuses in ``prepare`` rather than quietly running something else.

    A survey can only continue on an engine that restores the random state of
    the engine that wrote it: that engine itself, or one its
    ``Capabilities.resumes_from`` names.  Restoring a device's per-walker
    states onto a host generator, or the reverse, is not a continuation of
    anything.
    """
    from dataclasses import replace

    was = resume.params
    if was is None:
        return params
    engine = getattr(backend.caps, "name", "")
    wrote = resume.rng.get("engine", engine)
    if wrote != engine and wrote not in getattr(backend.caps, "resumes_from", ()):
        raise ValueError(
            f"this survey was written by the {wrote!r} engine and is being "
            f"resumed on {engine!r}. A survey continues on an engine that "
            f"restores the random state it carries, and {engine!r} does not "
            f"restore {wrote!r}'s.")
    if params.n_walkers != was.n_walkers or (
            params.checkpoint_every != was.checkpoint_every):
        # Not a warning: a different shape is a different run, and silently
        # running one would put a number in the record that no reader could tell
        # from a true continuation.
        params = replace(params, n_walkers=was.n_walkers,
                         checkpoint_every=was.checkpoint_every)
    return params


def run_survey(backend, ctx, params, *, monitor=None, task=None,
               resume=None) -> ArchiveResult:
    """Run one survey on one backend and return the result.

    Parameters
    ----------
    backend
        An object that obeys the :class:`~hifuku.backend.Backend` protocol.
    ctx : RunContext
        The trees, alignment, model and chart geometry for this survey.  It is
        also what an engine sizes the run against.
    params : ArchiveParams
        The resolved run parameters.  A field left as ``"auto"`` is settled by
        ``backend.fit`` before anything reads a pass size from it, so the
        driver's checkpoint accounting and the backend's launch geometry are
        the same numbers.
    monitor : callable, None or False
        A checkpoint callback.  None selects the default reporter and False
        turns reporting off.  See :mod:`hifuku.monitor`.
    task : SurveyTask, optional
        Passed to the monitor so that a caller can tell surveys apart.
    resume : RunSnapshot, optional
        Carry on a survey that stopped.  The archive and the random state are
        restored in place of seeding, so the run continues rather than starting
        a similar one.

        ``n_iters`` is the budget for this call, not a total: resuming with a
        budget of a million makes a million more variations.  The history, the
        halt window and the QD-score rows continue across the break, so a
        resumed run reports one survey rather than two.

        On both engines a resumed survey reaches the elites that an unbroken
        survey of the same total length reaches.  This is true for a snapshot
        in hand and for a snapshot read back from a file.  Both engines hold
        every tree they walk from in canonical form, so a restored archive has
        the numbering of the archive in the unbroken run.

    Raises
    ------
    ValueError
        The monitor names an unknown value, or a value this backend cannot
        serve.  The check runs before any survey work starts.
    """
    called = time.perf_counter()
    # The cell, then the quartet sample of the gene, then the walker count and
    # the cadence, as fit_survey settles them.  The engine sizes the run
    # against the context with its quartet sample set.  Every line below
    # reads the answer.
    params = _resolve_cell(ctx, params)
    # A continued survey gave the warning for its gene when it started.
    ctx = _resolve_quartet_sample(ctx, params, task, warn=resume is None)
    params = backend.fit(ctx, params)

    per_checkpoint = params.passes_per_checkpoint * params.variations_per_pass
    n_checkpoints = max(1, params.n_iters // per_checkpoint)

    # Each rule needs a number of checkpoints before it can halt, and a budget
    # that holds fewer cannot fire it.  Say so before the run, because the
    # caller asked for a halt and would otherwise wait for one that cannot
    # come.
    asks_for_a_halt = params.halt and not params.force_full_run
    if (asks_for_a_halt and params.halt_rule == "rate"
            and n_checkpoints < params.rate_window):
        warnings.warn(
            f"this budget gives {n_checkpoints} checkpoints and the halt needs "
            f"a window of {params.rate_window}, so the survey cannot halt on "
            f"saturation and will run the full budget.  Raise n_iters, lower "
            f"checkpoint_every, or lower rate_window.",
            RuntimeWarning, stacklevel=2)
    # The QD-score rule judges no checkpoint before the guard.  A resume that
    # carries QD-score rows may be past the guard already.
    guard = max(2 ** HALT_QD_GUARD_DOUBLINGS,
                -(-HALT_QD_GUARD_VARIATIONS // per_checkpoint))
    if (asks_for_a_halt and params.halt_rule == "qd_score"
            and (resume is None or resume.qd is None)
            and n_checkpoints < guard + 1):
        warnings.warn(
            f"this budget gives {n_checkpoints} checkpoints.  The QD-score "
            f"rule judges a checkpoint only at {2 ** HALT_QD_GUARD_DOUBLINGS} "
            f"or more times the variations of the first checkpoint and at "
            f"{HALT_QD_GUARD_VARIATIONS} or more variations, which is "
            f"checkpoint {guard} here, so this survey can halt at "
            f"{max(0, n_checkpoints - guard + 1)} checkpoints at most and "
            f"will probably run the full budget.  Raise n_iters.",
            RuntimeWarning, stacklevel=2)

    # Validate the monitor before the run starts.  A typo must not surface
    # twenty minutes into a survey.
    bound = bind_monitor(monitor, caps=backend.caps, n_checkpoints=n_checkpoints,
                         rate_window=params.rate_window,
                         halt_rule=params.halt_rule)
    # The closing call repeats the last checkpoint the monitor saw.
    last_checkpoint = None

    # The gate scales with the alignment, so the site count is read once here
    # rather than at every checkpoint.
    n_sites = _site_count(ctx)

    n_restored = 0
    start_state = ""
    if resume is not None:
        from hifuku.seal import archive_state
        # Before the engine reads the snapshot, so the digest is of the state
        # as it was handed over.
        start_state = archive_state(
            resume.archive,
            np.zeros((0, 5)) if resume.history is None else resume.history,
            resume, landscape=resume.landscape, moves=resume.moves,
            qd=resume.qd)
        params = _shape_of(resume, params, backend)
        n_restored = resume.archive.n_filled
    handle = backend.prepare(ctx, params, n_restored=n_restored)
    if resume is None:
        backend.seed(handle)
    else:
        backend.resume(handle, resume.archive, resume.rng, gain=resume.gain,
                       moves=resume.moves_total)
    backend.sync()

    stats = backend.read_stats(handle)
    if resume is None:
        keys = backend.read_keys(handle, 0)
    else:
        # The saved list, in its order.  Reading the engine back instead would
        # give the same niches arranged as one sorted run, because a resume
        # places them all at once where the run that found them placed them a
        # pass at a time, and the order is what the parent draw indexes into.
        keys = np.asarray(resume.keys)
        if len(keys) != stats.n_keys:
            # Not a warning: a survey that continued from part of its snapshot
            # would record a start state it did not have.
            backend.finalize(handle)
            raise ValueError(
                f"the snapshot lists {len(keys)} niches and the engine holds "
                f"{stats.n_keys} after restoring it, so some elite did not land "
                f"on this run's grid.  A continuation starts from the whole "
                f"state of its parent, so the grid and the extent must be the "
                f"ones the parent ran with")
    n_copied = stats.n_keys

    if resume is None:
        history = [(0, stats.n_keys, stats.best, float("nan"), float("nan"))]
        seeded = _elites(backend, handle, _floor(params, stats.best, n_sites))
        landscape = [landscape_row(*seeded)]
        qd_rows = [_qd_row(seeded[1], [])]
        moves = (None if stats.moves is None
                 else [np.zeros_like(stats.moves, dtype=np.int64)])
        cp_new: list[int] = []
        cp_gain: list[float] = []
        total = 0
    else:
        # The earlier legs' rows and halt window carry over, so a resumed survey
        # reports one history rather than two and can halt on the checkpoints
        # either side of the break.
        history = ([] if resume.history is None
                   else [tuple(row) for row in np.asarray(resume.history)])
        landscape = ([] if resume.landscape is None
                     else [tuple(row) for row in np.asarray(resume.landscape)])
        # A parent with no QD-score rows gives none, and the rule then
        # decides over this run's own rows only.
        qd_rows = ([] if resume.qd is None
                   else [tuple(float(v) for v in row)
                         for row in np.asarray(resume.qd)])
        if stats.moves is None:
            moves = None
        else:
            moves = ([] if resume.moves is None
                     else [np.asarray(block, dtype=np.int64)
                           for block in np.asarray(resume.moves)])
        cp_new = list(resume.cp_new)
        cp_gain = list(resume.cp_gain)
        total = int(resume.variations)
    # The QD-score rule reads the whole series at every checkpoint, so the
    # series is kept as arrays beside the rows.
    qd_series = _QDSeries(history, qd_rows)
    # Only the differences of the gain counter are read.  A resumed engine
    # starts its counter where the snapshot left it, so these differences are
    # the ones an unbroken run reads.
    prev_keys, prev_gain = stats.n_keys, stats.gain
    # The tally is read the same way: a resumed engine starts its counters at
    # the snapshot's tally, so these differences are the unbroken run's too.
    prev_moves = stats.moves
    halted, halt_iter = False, -1
    started = time.perf_counter()

    # A device engine times its own launches, and a checkpoint's seconds are
    # how far that timer moved.  On the host a chunk runs inside the submit
    # call, so the call is timed instead.
    device_work = getattr(backend, "device_work", None)
    device_seen = 0.0 if device_work is None else device_work.seconds
    checkpoint_seconds: list[float] = []

    def submit(floor):
        nonlocal chunk_seconds
        begun = time.perf_counter()
        backend.submit_batch(handle, keys, per_checkpoint, floor)
        chunk_seconds = time.perf_counter() - begun

    chunk_seconds = 0.0
    if keys.size:
        submit(_floor(params, stats.best, n_sites))

        for cp in range(n_checkpoints):
            backend.sync()
            stats = backend.read_stats(handle)
            total += per_checkpoint

            if device_work is None:
                checkpoint_seconds.append(chunk_seconds)
            else:
                seen = device_work.seconds
                checkpoint_seconds.append(seen - device_seen)
                device_seen = seen

            cp_new.append(stats.n_keys - prev_keys)
            cp_gain.append(stats.gain - prev_gain)
            prev_keys, prev_gain = stats.n_keys, stats.gain
            if moves is not None:
                moves.append(np.asarray(stats.moves - prev_moves,
                                        dtype=np.int64))
                prev_moves = stats.moves

            coverage, precision = windowed_rates(
                cp_new, cp_gain, stats.elite_range or 1.0, params.rate_window,
                stats.n_keys)
            history.append((total, stats.n_keys, stats.best, coverage, precision))
            elites = _elites(backend, handle, _floor(params, stats.best, n_sites))
            qd_rows.append(_qd_row(elites[1], qd_rows))
            qd_series.append(total, qd_rows[-1])

            if params.halt_rule == "rate":
                rule_met = survey_halted(coverage, precision,
                                         params.rate_coverage_eps,
                                         params.rate_precision_eps)
                beta = None
            else:
                rule_met, beta, _, _ = _qd_decide(*qd_series.arrays(), params.qd_tau)
            halting = asks_for_a_halt and rule_met
            if halting:
                halted, halt_iter = True, total

            if stats.n_keys > n_copied:
                fresh = backend.read_keys(handle, n_copied)
                keys = np.concatenate([keys, fresh]) if keys.size else fresh
                n_copied = stats.n_keys

            # The next chunk changes the archive, so every read comes first.
            logL_map = backend.read_map(handle) if bound and bound.wants_map else None
            trees = backend.read_trees(handle) if bound and bound.wants_trees else None

            more = (cp + 1 < n_checkpoints) and not halting and keys.size > 0
            if more:
                submit(_floor(params, stats.best, n_sites))

            # The row is built from the copies read above.  The host does this
            # work while the device runs the next chunk.
            landscape.append(landscape_row(*elites))

            if bound is not None:
                last_checkpoint = Checkpoint(
                    task=task, iters=total, n_filled=stats.n_keys,
                    best_logL=stats.best, coverage=coverage, precision=precision,
                    halted=halted, final=not more,
                    elapsed=time.perf_counter() - started,
                    logL_map=logL_map, trees=trees, beta=beta,
                    elite_ij=elites[0], elite_logL=elites[1],
                    grid=(float(params.origin), float(params.cell)))
                bound(last_checkpoint)

            if not more:
                break

    illuminated = time.perf_counter()

    # A budget that ends before the QD-score rule halts gets a warning.  It
    # gives the growth exponent at the last checkpoint and what three
    # accumulation functions fitted to this survey project.
    if (asks_for_a_halt and not halted and params.halt_rule == "qd_score"
            and qd_rows):
        _, beta, variations, qd = _qd_decide(*qd_series.arrays(), params.qd_tau)
        warnings.warn(budget_message(variations, qd, beta, params.qd_tau),
                      RuntimeWarning, stacklevel=2)

    # The random state is read before finalize, because finalize is what a
    # backend is free to tear the handle down in.  An engine that keeps no
    # random state a survey could continue from offers no snapshot, and this is
    # the end of a run that may have taken an hour: refusing here would throw
    # the survey away over a thing it never needed.
    capture = getattr(backend, "rng_state", None)
    rng = None if capture is None else capture(handle)
    archive = backend.finalize(handle)
    shore = None
    if (bound is not None and bound.wants_shoreline
            and last_checkpoint is not None and _has_alignment(ctx)):
        try:
            shore = _closing_shoreline(archive, ctx, params, n_sites)
        except Exception as exc:
            # The survey is complete, and a report that fails must not lose
            # it.
            warnings.warn(f"the shoreline of this survey could not be "
                          f"computed: {exc!r}", RuntimeWarning, stacklevel=2)
        bound(dataclasses.replace(last_checkpoint, closing=True,
                                  shoreline=shore, logL_map=None, trees=None))
    rows = np.array(history, dtype=np.float64)
    landscape_rows = np.array(landscape, dtype=np.float64).reshape(
        -1, LANDSCAPE_WIDTH)
    moves_rows = moves_total = None
    if moves is not None:
        moves_total = np.array(prev_moves, dtype=np.int64)
        moves_rows = np.array(moves, dtype=np.int64).reshape(
            (-1,) + moves_total.shape)
    qd_array = np.array(qd_rows, dtype=np.float64).reshape(-1, 3)
    snapshot = None
    if rng is not None:
        snapshot = RunSnapshot(
            archive=archive, rng=rng, keys=np.asarray(keys),
            variations=total, cp_new=tuple(cp_new), cp_gain=tuple(cp_gain),
            gain=float(prev_gain), history=rows, landscape=landscape_rows,
            params=params, moves=moves_rows, moves_total=moves_total,
            qd=qd_array,
        )
    return ArchiveResult(
        archive=archive,
        history=rows,
        landscape=landscape_rows,
        moves=moves_rows,
        qd=qd_array,
        checkpoint_seconds=tuple(checkpoint_seconds),
        phase_seconds={"setup": started - called,
                       "illumination": illuminated - started,
                       "finish": time.perf_counter() - illuminated},
        halted=halted,
        halt_iter=halt_iter,
        params=params,
        quartet_n=int(getattr(ctx, "quartet_n", None) or 0),
        snapshot=snapshot,
        start_state=start_state,
        shoreline=shore,
    )
