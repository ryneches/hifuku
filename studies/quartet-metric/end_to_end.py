#!/usr/bin/env python
"""A survey with the quartet metric, measured beside a branch-score survey.

The study has two steps:

  survey   one survey of the ten Nucleocytoviricota core alignments of the
           study ncldv-markers (``CORE``) with the quartet metric, with the
           charts that ``hifuku run`` chooses under that metric, the LG model,
           ``N_ITERS`` variations per gene and the default seed and archive
           settings.  These are the settings of the survey step of the study
           chart-fidelity, which used the branch-score metric.  The run holds
           the survey file, ``quartet_survey.h5``, and the charts it chose,
           ``plan.toml``.
  measure  ``measure_survey.py`` on the survey file of a named survey run and
           on a branch-score survey file of the study chart-fidelity.  The run
           holds the tables of each survey in ``quartet/`` and in
           ``branch_score/``.

Usage:

    python studies/quartet-metric/end_to_end.py survey [--device DEVICE]
        [--results DIR]
    python studies/quartet-metric/end_to_end.py measure --survey <time>
        --branch-score SURVEY.h5 [--results DIR]

Each step writes a new folder, ``results_<step>/<UTC time>/``, in this study
or in ``--results``, with the settings, the commit of the checkout and the
log.  ``--results`` lets a survey run from a worktree write its run into the
study folder of another checkout, so that the source of the worktree does not
change while the survey runs.  Every other path is set here;
studies/study.py makes the records.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import ROOT, Run, fail, hifuku, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent
CORE = ROOT / "studies" / "ncldv-markers" / "results_core" / "20261211T084338Z"
MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]
MODEL = "lg"
METRIC = "quartet"
#: Variations per gene, as in the survey step of the study chart-fidelity.
N_ITERS = 600_000
SURVEY_FILE = "quartet_survey.h5"


def survey(device: str, results: Path) -> None:
    """Survey the core alignments with the quartet metric into a new run."""
    run = Run(results, "survey", dict(core=str(CORE.relative_to(ROOT)), model=MODEL,
                                      metric=METRIC, n_iters=N_ITERS, device=device))
    run.run(*hifuku("run", "--model", MODEL, "--metric", METRIC, "--device", device,
                    "--n-iters", N_ITERS, "--save-plan", "plan.toml",
                    *[CORE / f"{gene}.faa" for gene in MARKERS], SURVEY_FILE))
    run.finish()


def measure(survey_run: str, branch_score: Path, results: Path) -> None:
    """Measure the survey file of a named survey run, and a branch-score
    survey file, into a new run."""
    source = named_run(results, "survey", survey_run)
    if not branch_score.is_file():
        fail(f"no survey file {branch_score}")
    run = Run(results, "measure", dict(survey=str(source), branch_score=str(branch_score)))
    run.run(sys.executable, STUDY / "measure_survey.py", branch_score, "branch_score")
    run.run(sys.executable, STUDY / "measure_survey.py", source / SURVEY_FILE, "quartet",
            "--match", branch_score)
    run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("survey", "measure"))
    ap.add_argument("--device", default="auto",
                    help="the engine of the survey step (default auto)")
    ap.add_argument("--survey", help="the survey run that the measure step reads, "
                                     "by name")
    ap.add_argument("--branch-score", type=Path,
                    help="the branch-score survey file that the measure step reads")
    ap.add_argument("--results", type=Path, default=STUDY,
                    help="the study folder that holds the runs (default this "
                         "study's folder)")
    args = ap.parse_args()
    results = args.results.resolve()
    if args.step == "survey":
        survey(args.device, results)
    else:
        if not args.survey or not args.branch_score:
            ap.error("the measure step needs --survey and --branch-score")
        measure(args.survey, args.branch_score.resolve(), results)


if __name__ == "__main__":
    main()
