"""Helpers for analyzing hifuku survey files.

The functions here take no position on how a study is organized.  ``load``
reads any mix of files, directories and glob patterns.  ``run_chain``
follows the sealed parent links of a survey, so it works for any labeling.
The other functions work on one survey or one archive at a time.  Pieces
that live in other modules and serve an analysis are aliased here, so one
import serves.  The functions read files and write nothing.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from scipy.ndimage import binary_fill_holes

from hifuku.analysis2d import elevation_map
from hifuku.constants import (DATUM_LEVELS, SHORELINE_GATE_BAND,
                              SHORELINE_GATE_MIN_ELITES)
from hifuku.halt import (fit_models, growth_exponent, past_guard, qd_scores,
                         variations_to_tau)
from hifuku.survey_io import Survey
from hifuku.utils import (barycentric_to_cartesian, cartesian_to_barycentric,
                          elite_frame)

__all__ = ["load", "run_chain", "qd_history", "hypsometric_curve",
           "explored_edge", "KhScale", "kh_scale", "Shoreline", "shoreline",
           "DatumRange", "datum_range", "HaltStatus", "halt_status",
           "fit_models", "variations_to_tau", "qd_scores",
           "growth_exponent", "barycentric_to_cartesian",
           "cartesian_to_barycentric", "elite_frame", "elevation_map"]


def load(*paths) -> dict:
    """Read survey files, by path, directory or glob pattern.

    Each argument is a ``str`` or ``pathlib.Path``.  A directory gives every
    ``*.h5`` file in it; a pattern gives every ``*.h5`` file it matches.
    Returns a dict from each file's path to its ``Survey``, in path order.
    Two spellings of one file, such as a relative and an absolute path, give
    one entry, under the first spelling.  Every file is read with its seals
    checked.  An argument that matches no survey file raises
    ``FileNotFoundError``.
    """
    found: dict[Path, Path] = {}
    for item in paths:
        path = Path(item)
        if path.is_dir():
            matches = sorted(path.glob("*.h5"))
        elif path.exists():
            matches = [path]
        else:
            matches = sorted(Path(p) for p in glob.glob(str(item))
                             if Path(p).suffix == ".h5" and Path(p).is_file())
        if not matches:
            raise FileNotFoundError(f"no survey file matches {item}")
        for match in matches:
            found.setdefault(match.resolve(), match)
    return {p: Survey.load(p) for _key, p in sorted(found.items())}


def _matches(run, gene, chart) -> list:
    """The records of ``run`` whose gene and chart match where given."""
    return [rec for rec in run.surveys
            if (gene is None or rec.gene == gene)
            and (chart is None or rec.chart == chart)]


def _record(run, gene=None, chart=None):
    """The one record of ``run`` that ``gene`` and ``chart`` select.

    A run with one record needs neither argument.  A run with more than one
    record needs ``gene``, and needs ``chart`` when that gene has records
    on several charts.  Otherwise this raises ``ValueError``.
    """
    if gene is None:
        if len(run.surveys) == 1 and _matches(run, None, chart):
            return run.surveys[0]
        genes = sorted({rec.gene for rec in run.surveys})
        raise ValueError(
            f"run {run.label} holds {len(run.surveys)} records, of the genes "
            f"{genes}; name one with gene")
    found = _matches(run, gene, chart)
    if len(found) != 1:
        charts = sorted(rec.chart for rec in _matches(run, gene, None))
        raise ValueError(
            f"run {run.label} holds {len(found)} records of {gene!r} on "
            f"chart {chart}; it holds {gene!r} on the charts {charts}")
    return found[0]


def run_chain(survey, label=None, *, gene=None, chart=None) -> list:
    """The runs of one survey, oldest first, by their parent links.

    ``label`` names the last run of the chain.  By default the chain ends at
    the run that no other run continues.  A file that holds several chains
    needs ``label``.  When the parent of a run is not in the file, the chain
    starts at the earliest run that is present.

    The records of one run can name different parents.  ``gene`` and
    ``chart`` select the record whose parent links are followed, by the rule
    of :func:`qd_history`.  Only the runs that hold such a record are part
    of the chain.  Without them, all records of a run must name one parent,
    else this raises ``ValueError``.
    """
    if gene is None and chart is None:
        runs = list(survey.runs)
        parent = {}
        for run in runs:
            named = {rec.parent for rec in run.surveys}
            if len(named) != 1:
                raise ValueError(
                    f"the records of run {run.label} name {len(named)} "
                    f"parents; name the gene with gene")
            parent[run.run_id] = named.pop()
    else:
        runs = [run for run in survey.runs if _matches(run, gene, chart)]
        parent = {run.run_id: _record(run, gene, chart).parent
                  for run in runs}
    by_id = {run.run_id: run for run in runs}
    children = set(parent.values())
    if label is None:
        ends = [run for run in runs if run.run_id not in children]
        if len(ends) != 1:
            raise ValueError(
                f"the file holds {len(ends)} chains; name the last run with "
                f"label")
        end = ends[0]
    else:
        end = survey.run_by_label(label)
        if end.run_id not in by_id:
            raise ValueError(
                f"run {label} holds no record of {gene!r} on chart {chart}")
    chain = [end]
    seen = {end.run_id}
    while (parent[chain[-1].run_id] in by_id
           and parent[chain[-1].run_id] not in seen):
        chain.append(by_id[parent[chain[-1].run_id]])
        seen.add(chain[-1].run_id)
    return chain[::-1]


def qd_history(survey, label=None, *, gene=None, chart=None):
    """Variations, QD-score and growth exponent of one survey.

    ``gene`` and ``chart`` select one record of each run.  A run with one
    record needs neither.  A run with more than one record needs ``gene``,
    else this raises ``ValueError`` and names the genes.

    The values come from the per-checkpoint ``(S, N, m)`` rows where the
    selected record of the last run holds them.  Otherwise they come from
    the archive stored at the end of each run.  A ``qd`` array with no rows
    counts as absent.  The rows of the last record cover the whole chain,
    back to the first run that recorded rows.  The variations are the
    matching last rows of its history.  The offset is the lowest elite at
    the last row.  The growth exponent is NaN where it is undecided and at
    every checkpoint before the guard of :func:`hifuku.halt.past_guard`.
    """
    chain = run_chain(survey, label, gene=gene, chart=chart)
    records = [_record(run, gene, chart) for run in chain]
    last = records[-1]
    if getattr(last, "qd", None) is not None and len(last.qd) > 0:
        rows = np.asarray(last.qd, float)
        v = np.asarray(last.history, float)[-len(rows):, 0]
        q = qd_scores(rows[:, 0], rows[:, 1], rows[-1, 2])
    else:
        ends = [(float(np.asarray(rec.history, float)[-1, 0]),
                 np.array([e.logL for e in rec.archive.elites.values()]))
                for rec in records]
        offset = min(float(l.min()) for _v, l in ends)
        v = np.array([x for x, _l in ends])
        q = np.array([float(np.sum(l - offset)) for _x, l in ends])
    beta = [growth_exponent(v, q, i) if past_guard(v, i) else None
            for i in range(len(v))]
    return v, q, np.array([np.nan if b is None else b for b in beta], float)


def hypsometric_curve(archive) -> np.ndarray:
    """The elite log-likelihoods of an archive, best first."""
    return np.sort([e.logL for e in archive.elites.values()])[::-1]


def explored_edge(archive, anchors) -> list:
    """The edge of the filled niches, as Cartesian lines on the chart.

    The niches form a grid in barycentric coordinates.  Holes inside the
    filled region are filled first, so the lines trace its outer edge.  A
    separate island of filled niches gets a line of its own.  The contour of
    the occupancy grid at one half runs along the cell edges between filled
    and empty niches.  ``anchors`` fixes the Cartesian coordinates.

    Returns a list of ``(x, y)`` array pairs, one per line.  An archive with
    no elites gives an empty list.
    """
    if not archive.elites:
        return []
    keys = np.array(list(archive.elites))
    lo, hi = keys.min(axis=0) - 1, keys.max(axis=0) + 1
    occupied = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1))
    occupied[keys[:, 1] - lo[1], keys[:, 0] - lo[0]] = 1.0
    occupied = binary_fill_holes(occupied).astype(float)
    i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1),
                       np.arange(lo[1], hi[1] + 1))
    lines = []
    for line in contour_generator(i, j, occupied).lines(0.5):
        lam1 = archive.origin + (line[:, 0] + 0.5) * archive.cell
        lam2 = archive.origin + (line[:, 1] + 0.5) * archive.cell
        lines.append(barycentric_to_cartesian(lam1, lam2, anchors))
    return lines


@dataclass(frozen=True)
class KhScale:
    """Each elite's height below its archive's best tree, and its z.

    The arrays align with ``keys``, in the archive's key order.  ``height``
    is ``L_best - L``.  ``se`` is the tree's own standard error against the
    best tree, by Kishino and Hasegawa's eq. 12 over site patterns weighted
    by their site counts.  ``z`` is ``height / se``, and the best tree has
    ``z = 0``.  The best tree is selected from the same data, so ``z`` is
    biased toward overconfidence.
    """

    keys: np.ndarray
    height: np.ndarray
    se: np.ndarray
    z: np.ndarray
    n_sites: int
    best_key: tuple


def kh_scale(archive, alignment, model) -> KhScale:
    """The per-tree Kishino-Hasegawa scale of one archive.

    The best tree is the elite with the highest log-likelihood computed on
    the host.  On a tie, it is the first in ``archive.keys``.  Each tree costs
    one pass of :func:`hifuku.pruning.pattern_log_likelihoods`.  An archive
    with no elites raises ``ValueError``.  A tree with a positive height and
    a zero standard error has ``z = inf``.
    """
    from hifuku.pruning import pattern_log_likelihoods

    keys = [tuple(int(x) for x in k) for k in archive.keys]
    if not keys:
        raise ValueError("an archive with no elites has no scale")
    w = np.asarray(alignment.weights, dtype=np.float64)
    n = float(w.sum())
    sites = np.array([pattern_log_likelihoods(archive.tree_at(k), alignment,
                                              model) for k in keys])
    b = int(np.argmax(sites @ w))
    d = sites[b][None, :] - sites
    height = d @ w
    if n > 1.0:
        centered = d - (height / n)[:, None]
        se = np.sqrt((n / (n - 1.0)) * ((centered ** 2) @ w))
    else:
        se = np.zeros(len(keys))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0.0, height / se,
                     np.where(height > 0.0, np.inf, 0.0))
    return KhScale(keys=np.array(keys, dtype=np.int64).reshape(-1, 2),
                   height=height, se=se, z=z, n_sites=int(n),
                   best_key=keys[b])


_NEIGHBORS = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                   if (a, b) != (0, 0))


@dataclass(frozen=True)
class Shoreline:
    """Where the shorelines of one archive stop closing, on the KH scale.

    A datum ``d`` on the scale selects the filled niches with ``z < d``.
    Every empty niche is outside that region.  The boundary of the region
    consists only of closed loops between filled niches when no edge elite
    has ``z < d``, that is when ``d`` is at most ``edge_z``.  An edge elite
    has at least one empty niche among its eight neighbors.  An empty niche
    inside the filled region counts.  ``edge_key`` is the niche that sets
    ``edge_z``, and ``n_edge`` counts the edge elites.
    ``gate_z`` is the median z of the trees whose height lies within
    ``SHORELINE_GATE_BAND`` of the gate height, or None.
    """

    edge_z: float
    edge_key: tuple
    gate_z: float | None
    n_edge: int


def shoreline(scale, gate_height=None):
    """The shoreline of an archive from its KH scale, or None.

    ``gate_height`` is the height of the survey's gate below its best tree,
    in nats.  It is None when the survey ran under an absolute floor, and
    then ``gate_z`` is None.  An archive of fewer than two elites has no
    shoreline.
    """
    keys = [tuple(int(x) for x in k) for k in scale.keys]
    if len(keys) < 2:
        return None
    filled = set(keys)
    edge = [i for i, (a, b) in enumerate(keys)
            if any((a + da, b + db) not in filled for da, db in _NEIGHBORS)]
    i = min(edge, key=lambda j: scale.z[j])
    gate_z = None
    if gate_height is not None and gate_height > 0.0:
        band = (np.abs(np.asarray(scale.height) - gate_height)
                <= SHORELINE_GATE_BAND * gate_height)
        if int(band.sum()) >= SHORELINE_GATE_MIN_ELITES:
            gate_z = float(np.median(np.asarray(scale.z)[band]))
    return Shoreline(edge_z=float(scale.z[i]), edge_key=keys[i],
                     gate_z=gate_z, n_edge=len(edge))


@dataclass(frozen=True)
class DatumRange:
    """The datums a study's archives allow, one archive per gene.

    ``cap`` is the lowest edge z over the genes: every shoreline of every
    archive closes at a datum at or below it.  ``constraining`` names the
    gene or genes whose edge z equals the cap.  ``default`` is the largest of
    ``levels`` strictly below the cap, or None.  ``per_gene`` and ``gate_z`` map each
    gene to its edge z and to the z at which its gate falls.
    """

    cap: float
    default: float | None
    constraining: tuple
    per_gene: dict
    gate_z: dict
    levels: tuple

    def to_frame(self):
        """One row per gene, lowest edge z first, as a polars DataFrame."""
        import polars as pl
        genes = sorted(self.per_gene, key=lambda g: (self.per_gene[g], g))
        return pl.DataFrame({
            "gene": genes,
            "edge_z": [self.per_gene[g] for g in genes],
            "gate_z": [self.gate_z[g] for g in genes],
            "constraining": [g in self.constraining for g in genes],
        })


def datum_range(shorelines, levels=DATUM_LEVELS) -> DatumRange:
    """The datum range of a study from one shoreline per gene.

    ``shorelines`` maps each gene's label to its :class:`Shoreline`.  An
    empty mapping, or a gene whose shoreline is None, raises
    ``ValueError``.
    """
    if not shorelines:
        raise ValueError("a datum range needs the shoreline of at least one "
                         "gene")
    missing = sorted(g for g, s in shorelines.items() if s is None)
    if missing:
        raise ValueError(f"no shoreline for {', '.join(missing)}; an archive "
                         f"of fewer than two elites has none")
    per_gene = {g: float(s.edge_z) for g, s in shorelines.items()}
    cap = min(per_gene.values())
    below = [float(x) for x in levels if x < cap]
    return DatumRange(
        cap=cap, default=max(below) if below else None,
        constraining=tuple(sorted(g for g, z in per_gene.items()
                                  if z == cap)),
        per_gene=per_gene,
        gate_z={g: s.gate_z for g, s in shorelines.items()},
        levels=tuple(float(x) for x in levels))


@dataclass(frozen=True)
class HaltStatus:
    """Whether and where one survey halted, and what it would still cost.

    ``rule`` is ``"qd_score"`` or ``"rate"``.  ``halted_at`` is the variation
    count at the halt, or None.  ``variations`` is the count spent.  Under
    the QD-score rule, ``beta`` is the last decided growth exponent and
    ``tau`` the threshold.  Both are None under the rate rule.  ``beta`` is
    also None before the guard, without QD-score rows, and while the last
    row counts no elites.  ``projections`` maps each fitted model that
    describes the survey to its projected total variations to the halt.  It
    is empty when the survey halted.
    """

    rule: str
    halted: bool
    halted_at: int | None
    variations: int
    beta: float | None
    tau: float | None
    projections: dict


def halt_status(record) -> HaltStatus:
    """The halt status of one survey record.

    The parameters are read under the record's own schema, so a record of
    schema 13 or 14 is judged by the single-reading rule it ran with, and a
    record of schema 12 or earlier by the rate rule.
    """
    from hifuku.halt import projected_totals
    from hifuku.params import ArchiveParams

    params = ArchiveParams.from_record(record.params, record.schema_version)
    history = np.asarray(record.history, float)
    variations = int(history[-1, 0]) if len(history) else 0
    halted = bool(record.converged)
    halted_at = int(record.halt_iter) if halted else None
    if params.halt_rule != "qd_score":
        return HaltStatus(params.halt_rule, halted, halted_at, variations,
                          None, None, {})
    tau = float(params.qd_tau)
    rows = getattr(record, "qd", None)
    if rows is None or len(rows) == 0:
        return HaltStatus("qd_score", halted, halted_at, variations, None,
                          tau, {})
    rows = np.asarray(rows, float)
    v = history[-len(rows):, 0]
    i = len(rows) - 1
    if rows[i, 1] == 0.0:
        return HaltStatus("qd_score", halted, halted_at, variations, None,
                          tau, {})
    qd = qd_scores(rows[:, 0], rows[:, 1], rows[i, 2])
    beta = growth_exponent(v, qd, i) if past_guard(v, i) else None
    projections = {}
    if not halted:
        projections, _ = projected_totals(v, qd, beta, tau,
                                          persist=not params.legacy_qd_halt)
    return HaltStatus("qd_score", halted, halted_at, variations, beta, tau,
                      projections)
