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
        refresh the key list
        read the map and the trees, if a monitor asked for them
        submit the next chunk          <- the device is busy again
        call the monitor

The next chunk goes to the device before the monitor runs, so host work in the
monitor overlaps device work and costs no device idle time.  Only the map read
and the tree read must come first, because the next chunk changes the archive.

One driver means one convergence rule.  Every backend halts on the trailing
window of ``gate_window`` checkpoints that :func:`windowed_rates` measures, so
``gate_window``, ``coverage_eps`` and ``precision_eps`` carry one meaning on
every engine and a halt on one engine is comparable with a halt on another.  The
CPU survey is the parity oracle for the GPU survey, so one rule with one
implementation is a correctness requirement.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass

import numpy as np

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
    converged: bool = False
    halt_iter: int = -1
    params: object = None


def windowed_rates(cp_new, cp_gain, elite_range, gate_window, n_filled):
    """Trailing-window coverage and precision rates for the halt.

    Both rates are scale invariant in the size of the domain.  ``coverage`` is
    the growth of the filled set per checkpoint, as a fraction of the filled
    count.  ``precision`` is the mean per-niche elite gain per checkpoint, as a
    fraction of the elite range.

    The division by ``n_filled`` makes both rates settle toward zero whether the
    domain holds tens of niches or tens of thousands.  One pair of thresholds
    therefore fits any cell size and any gate margin.

    Both rates are NaN until ``gate_window`` checkpoints exist.  A NaN compares
    False against a threshold, so a short run does not halt by accident.
    """
    if len(cp_new) < gate_window or n_filled == 0:
        return float("nan"), float("nan")
    denom = gate_window * n_filled
    coverage_rate = sum(cp_new[-gate_window:]) / denom
    precision_rate = sum(cp_gain[-gate_window:]) / (denom * elite_range)
    return coverage_rate, precision_rate


def survey_converged(coverage_rate, precision_rate, coverage_eps, precision_eps):
    """Discovery saturation: both windowed rates at or below their thresholds.

    Coverage is the crisp signal.  Precision uses a loose threshold because
    refinement inside a niche never fully stops.
    """
    return coverage_rate <= coverage_eps and precision_rate <= precision_eps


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
    """
    if not params.needs_a_cell:
        return params

    from hifuku.anchor_triangle import resonant_cell

    triangle = getattr(ctx, "triangle", None)
    seeds = getattr(ctx, "start_trees", None)
    if triangle is None or not seeds:
        raise ValueError(
            "the niche side is set from the chart and the gene, and this run "
            "context carries no chart or no seed tree to read it from; give "
            "cell explicitly")

    return params.with_cell(resonant_cell(triangle, seeds[0], ctx.taxon_table))


def run_survey(backend, ctx, params, *, monitor=None, task=None) -> ArchiveResult:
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

    Raises
    ------
    ValueError
        The monitor names an unknown value, or a value this backend cannot
        serve.  The check runs before any survey work starts.
    """
    # The cell comes first, and it comes from the data rather than from the
    # engine: it is the step one nearest-neighbor interchange makes across this
    # chart for this gene.  Both engines are then given the same grid, which is
    # what keeps the host survey a parity oracle for the device survey.
    params = _resolve_cell(ctx, params)

    # The engine settles what is left.  A walker count is bounded by the memory
    # the machine has and by what the gene costs, and both are known only here,
    # so the driver asks rather than assumes.  Every line below reads the answer.
    params = backend.fit(ctx, params)

    per_checkpoint = params.passes_per_checkpoint * params.variations_per_pass
    n_checkpoints = max(1, params.n_iters // per_checkpoint)

    # The halt reads a trailing window of gate_window checkpoints, so a budget
    # that holds fewer can never fire it.  Say so before the run, because the
    # caller asked for a halt and would otherwise wait for one that cannot come.
    if (params.converge and not params.force_full_run
            and n_checkpoints < params.gate_window):
        warnings.warn(
            f"this budget gives {n_checkpoints} checkpoints and the halt needs "
            f"a window of {params.gate_window}, so the survey cannot halt on "
            f"saturation and will run the full budget.  Raise n_iters, lower "
            f"checkpoint_every, or lower gate_window.",
            RuntimeWarning, stacklevel=2)

    # Validate the monitor before the run starts.  A typo must not surface
    # twenty minutes into a survey.
    bound = bind_monitor(monitor, caps=backend.caps, n_checkpoints=n_checkpoints,
                         gate_window=params.gate_window)

    # The gate scales with the alignment, so the site count is read once here
    # rather than at every checkpoint.
    n_sites = _site_count(ctx)

    handle = backend.prepare(ctx, params)
    backend.seed(handle)
    backend.sync()

    stats = backend.read_stats(handle)
    keys = backend.read_keys(handle, 0)
    n_copied = stats.n_keys

    history = [(0, stats.n_keys, stats.best, float("nan"), float("nan"))]
    cp_new: list[int] = []
    cp_gain: list[float] = []
    prev_keys, prev_gain = stats.n_keys, stats.gain
    converged, halt_iter, total = False, -1, 0
    started = time.perf_counter()

    if keys.size:
        backend.submit_batch(handle, keys, per_checkpoint, _floor(params, stats.best, n_sites))

        for cp in range(n_checkpoints):
            backend.sync()
            stats = backend.read_stats(handle)
            total += per_checkpoint

            cp_new.append(stats.n_keys - prev_keys)
            cp_gain.append(stats.gain - prev_gain)
            prev_keys, prev_gain = stats.n_keys, stats.gain

            coverage, precision = windowed_rates(
                cp_new, cp_gain, stats.elite_range or 1.0, params.gate_window,
                stats.n_keys)
            history.append((total, stats.n_keys, stats.best, coverage, precision))

            halting = (params.converge and not params.force_full_run
                       and survey_converged(coverage, precision,
                                            params.coverage_eps,
                                            params.precision_eps))
            if halting:
                converged, halt_iter = True, total

            if stats.n_keys > n_copied:
                fresh = backend.read_keys(handle, n_copied)
                keys = np.concatenate([keys, fresh]) if keys.size else fresh
                n_copied = stats.n_keys

            # The next chunk changes the archive, so both reads come first.
            logL_map = backend.read_map(handle) if bound and bound.wants_map else None
            trees = backend.read_trees(handle) if bound and bound.wants_trees else None

            more = (cp + 1 < n_checkpoints) and not halting and keys.size > 0
            if more:
                backend.submit_batch(handle, keys, per_checkpoint,
                                     _floor(params, stats.best, n_sites))

            if bound is not None:
                bound(Checkpoint(
                    task=task, iters=total, n_filled=stats.n_keys,
                    best_logL=stats.best, coverage=coverage, precision=precision,
                    converged=converged, final=not more,
                    elapsed=time.perf_counter() - started,
                    logL_map=logL_map, trees=trees))

            if not more:
                break

    return ArchiveResult(
        archive=backend.finalize(handle),
        history=np.array(history, dtype=np.float64),
        converged=converged,
        halt_iter=halt_iter,
        params=params,
    )
