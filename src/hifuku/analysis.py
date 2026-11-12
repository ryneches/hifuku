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
from pathlib import Path

import numpy as np
from contourpy import contour_generator
from scipy.ndimage import binary_fill_holes

from hifuku.analysis2d import elevation_map
from hifuku.halt import (fit_models, growth_exponent, past_guard, qd_scores,
                         variations_to_tau)
from hifuku.survey_io import Survey
from hifuku.utils import (barycentric_to_cartesian, cartesian_to_barycentric,
                          elite_frame)

__all__ = ["load", "run_chain", "qd_history", "hypsometric_curve",
           "explored_edge", "fit_models", "variations_to_tau", "qd_scores",
           "growth_exponent", "barycentric_to_cartesian",
           "cartesian_to_barycentric", "elite_frame", "elevation_map"]


def load(*paths) -> dict:
    """Read survey files, by path, directory or glob pattern.

    Each argument is a ``str`` or ``pathlib.Path``.  A directory gives every
    ``*.h5`` file in it; a pattern gives every file it matches.  Returns a
    dict from each file's path to its ``Survey``, in path order.  Every file
    is read with its seals checked.  An argument that matches nothing raises
    ``FileNotFoundError``.
    """
    found: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            matches = sorted(path.glob("*.h5"))
        elif path.exists():
            matches = [path]
        else:
            matches = sorted(Path(p) for p in glob.glob(str(item)))
        if not matches:
            raise FileNotFoundError(f"no survey file matches {item}")
        found.extend(matches)
    return {p: Survey.load(p) for p in sorted(set(found))}


def run_chain(survey, label=None) -> list:
    """The runs of one survey, oldest first, by their parent links.

    ``label`` names the last run of the chain.  By default the chain ends at
    the run that no other run continues.  A file that holds several chains
    needs ``label``.  When the parent of a run is not in the file, the chain
    starts at the earliest run that is present.
    """
    by_id = {run.run_id: run for run in survey.runs}
    children = {run.surveys[0].parent for run in survey.runs}
    if label is None:
        ends = [run for run in survey.runs if run.run_id not in children]
        if len(ends) != 1:
            raise ValueError(
                f"the file holds {len(ends)} chains; name the last run with "
                f"label")
        end = ends[0]
    else:
        end = survey.run_by_label(label)
    chain = [end]
    seen = {end.run_id}
    while (chain[-1].surveys[0].parent in by_id
           and chain[-1].surveys[0].parent not in seen):
        chain.append(by_id[chain[-1].surveys[0].parent])
        seen.add(chain[-1].run_id)
    return chain[::-1]


def qd_history(survey, label=None):
    """Variations, QD-score and growth exponent of one survey.

    The values come from the per-checkpoint ``(S, N, m)`` rows where the last
    run holds them.  Otherwise they come from the archive stored at the end
    of each run.  A ``qd`` array with no rows counts as absent.  The rows
    cover the checkpoints of the last run only, and the variations are the
    matching last rows of its history.  The offset is the lowest elite at the
    last row.  The growth exponent is NaN where it is undecided and at every
    checkpoint before the guard of :func:`hifuku.halt.past_guard`.
    """
    chain = run_chain(survey, label)
    last = chain[-1].surveys[0]
    if getattr(last, "qd", None) is not None and len(last.qd) > 0:
        rows = np.asarray(last.qd, float)
        v = np.asarray(last.history, float)[-len(rows):, 0]
        q = qd_scores(rows[:, 0], rows[:, 1], rows[-1, 2])
    else:
        ends = [(float(r.surveys[0].snapshot.variations),
                 np.array([e.logL
                           for e in r.surveys[0].archive.elites.values()]))
                for r in chain]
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
