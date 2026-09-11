#!/usr/bin/env python
"""Sweep the move mix over the archaeal RNA polymerase markers.

A walk step takes one of four moves: a prune-regraft, a nearest-neighbor
interchange, a branch slide, or a branch scale.  How often it takes each is the
move mix.  This runs a two-factor grid over that mix and writes one file per
run, which ``notebooks/move_mix.py`` reads and analyzes.

This is a sweep on early-run conditions.  Every run is a small fraction of a
production budget, so it says which mixes explore fastest from a standing start
and nothing about which mix wins over a long survey.

The two factors are the part of steps that take a topological move at all, and
how that part divides between the prune-regraft and the interchange.  Both are
topological and both move a tree, but an interchange moves it about one niche
and a prune-regraft can move it across the chart, so a design that varied them
together could not tell their effects apart.  The branch scale is held: it is
the move that keeps branch lengths in proportion as a topology changes, and a
mix without it loses likelihood quickly.

The grid is defined here and imported by the notebook, so the design has one
definition and the analysis cannot describe a sweep that was not run.

Every run writes its own file, named by gene, mix and seed, so an interrupted
sweep resumes by simply skipping what is already on disk.  Re-running this is
therefore cheap and is the way to carry on after a stop.

Usage:
    scripts/move_mix_sweep.py                 # everything still missing
    scripts/move_mix_sweep.py --gene PF01194  # one marker
    scripts/move_mix_sweep.py --limit 10      # the first ten runs remaining
    scripts/move_mix_sweep.py --dry-run       # say what would run, run nothing

Fetch the alignments first with scripts/fetch_gtdb_archaea.sh, and build the
project file with scripts/survey_gtdb_rnapol.sh.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from hifuku import constants

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "gtdb" / "rnapol"
OUT_DIR = DATA_DIR / "move-mix"
PROJECT_FILE = DATA_DIR / "GTDB-archaea.h5"
BATCH_FILE = DATA_DIR / "rnapol-batch.toml"

#: Part of steps taking a move that rewrites the topology.  The lowest level is
#: where the shipped default sits, so the grid holds its own baseline.
TOPOLOGICAL = (0.35, 0.55, 0.75, 0.85, 0.95)

#: Part of the topological steps going to the prune-regraft, the interchange
#: taking the rest.  The lowest level is the shipped default's split.
SPR_PART = (0.286, 0.45, 0.60)

#: Held, not swept.
P_SCALE = constants.P_MOVE_SCALE

SEEDS = (0, 1, 2, 3, 4)

#: Variations a run makes.  A production survey of these markers is budgeted
#: 500000, so this is a sixteenth of one, which is what "early" means here.
N_ITERS = 30_000


def mix_for(topological: float, spr_part: float,
            p_scale: float = P_SCALE) -> dict:
    """The four move frequencies at one point of the grid.

    Built in whole thousandths and divided down, which is the precision a move
    frequency carries.  Rounding each of the four on its own would let them miss
    1, and ``ArchiveParams`` refuses a mix that does, so the arithmetic is done
    where it is exact and the division is the last step.
    """
    scale_m = round(p_scale * 1000)
    topological_m = round(topological * 1000)
    spr_m = round(topological_m * spr_part)
    return dict(
        p_move_spr=spr_m / 1000,
        p_move_nni=(topological_m - spr_m) / 1000,
        p_move_slide=(1000 - topological_m - scale_m) / 1000,
        p_move_scale=scale_m / 1000,
    )


#: The grid, as ``(topological, spr_part, mix)``.
GRID = [(t, s, mix_for(t, s)) for t in TOPOLOGICAL for s in SPR_PART]

#: The mix the shipped default uses, which is the grid's first point.
BASELINE = GRID[0][2]


def result_path(gene: str, topological: float, spr_part: float,
                seed: int, out_dir: Path = OUT_DIR) -> Path:
    """Where one run's record lives.

    Named by everything that identifies the run, so the sweep resumes by asking
    the filesystem what it already has rather than keeping a log of its own.
    """
    return out_dir / (f"{gene}__t{topological:.2f}"
                      f"__p{spr_part:.3f}__s{seed}.json")


def prepare(device: str = "cuda"):
    """The survey run every point of the sweep is measured through."""
    from hifuku.batch import Batch
    from hifuku.survey_io import Survey, SurveyRun

    framework = Survey.load(str(PROJECT_FILE)).framework
    batch = Batch.from_toml(str(BATCH_FILE))
    # The halt is off, so every run makes the same number of variations and the
    # mixes are compared at equal work.  Left on, a mix that saturated early
    # would stop early and be credited with the niches it found in fewer
    # variations.
    batch.params = {**batch.params, "n_iters": N_ITERS,
                    "force_full_run": True, "cell": "auto"}
    return SurveyRun.prepare(batch, framework, device=device)


def plan(survey_run, genes=None, out_dir: Path = OUT_DIR):
    """Every run of the sweep, and the ones with no record yet."""
    tasks = [t for t in survey_run.tasks
             if genes is None or t.gene in genes]
    work = [(task, topological, spr_part, mix, seed)
            for task in tasks
            for topological, spr_part, mix in GRID
            for seed in SEEDS]
    todo = [w for w in work
            if not result_path(w[0].gene, w[1], w[2], w[4], out_dir).exists()]
    return work, todo


def run_one(survey_run, task, topological, spr_part, mix, seed,
            out_dir: Path = OUT_DIR) -> dict:
    """Survey one gene under one mix at one seed, and record it."""
    from hifuku.driver import run_survey

    ctx = survey_run.context(task)
    params = replace(survey_run.params, seed=seed, **mix)
    started = time.perf_counter()
    result = run_survey(survey_run.backend, ctx, params,
                        monitor=False, task=task)
    wall = time.perf_counter() - started

    # The shape the engine settled on is recorded beside the result, because a
    # walker count is fitted to the device and the gene, and a reader comparing
    # two runs needs to know both ran the same shape.
    shape = result.params if result.params is not None else params
    record = {
        "gene": task.gene,
        "chart": task.chart,
        "topological": topological,
        "spr_part": spr_part,
        "mix": mix,
        "seed": seed,
        "n_iters": N_ITERS,
        "n_filled": int(result.archive.n_filled),
        "best_logL": float(result.archive.best_logL()),
        "n_dropped": int(getattr(result.archive, "n_dropped", 0)),
        "cell": float(result.archive.cell),
        "n_walkers": int(shape.n_walkers),
        "checkpoint_every": int(shape.checkpoint_every),
        "wall_seconds": wall,
        "history": np.asarray(result.history).tolist(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path(task.gene, topological, spr_part, seed, out_dir).write_text(
        json.dumps(record, indent=1))
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gene", action="append", default=None,
                        help="restrict to this marker; repeatable")
    parser.add_argument("--limit", type=int, default=None,
                        help="run at most this many of the remaining surveys")
    parser.add_argument("--device", default="cuda",
                        help="engine to survey on (default cuda)")
    parser.add_argument("--out", type=Path, default=OUT_DIR,
                        help=f"where records are written (default {OUT_DIR})")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what is left to do and run nothing")
    args = parser.parse_args(argv)

    if not PROJECT_FILE.exists():
        parser.error(
            f"{PROJECT_FILE} does not exist. Fetch the alignments with "
            f"scripts/fetch_gtdb_archaea.sh and build the project file with "
            f"scripts/survey_gtdb_rnapol.sh.")

    survey_run = prepare(device=args.device)
    work, todo = plan(survey_run, genes=args.gene, out_dir=args.out)
    print(f"{len(GRID)} mixes x {len(SEEDS)} seeds x "
          f"{len(work) // (len(GRID) * len(SEEDS))} markers = {len(work)} runs "
          f"of {N_ITERS:,} variations")
    print(f"{len(work) - len(todo)} already recorded, {len(todo)} to run")
    if args.limit is not None:
        todo = todo[:args.limit]
        print(f"limited to {len(todo)}")
    if args.dry_run or not todo:
        return 0

    started = time.perf_counter()
    for i, (task, topological, spr_part, mix, seed) in enumerate(todo, 1):
        record = run_one(survey_run, task, topological, spr_part, mix, seed,
                         out_dir=args.out)
        elapsed = time.perf_counter() - started
        left = elapsed / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {task.gene:<11s} "
              f"topological={topological:.2f} spr_part={spr_part:.3f} "
              f"seed={seed}  {record['n_filled']:5d} elites  "
              f"{record['wall_seconds']:5.1f} s  "
              f"({elapsed / 60:.0f} min in, {left / 60:.0f} min left)",
              flush=True)
    print(f"done in {(time.perf_counter() - started) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
