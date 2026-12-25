#!/usr/bin/env python
"""How faithfully the chart shows the trees of a survey.

The study has two steps:

  survey   one survey of the ten Nucleocytoviricota core alignments of the
           study ncldv-markers (``CORE``), with the charts that ``hifuku run``
           chooses, the LG model and ``N_ITERS`` variations per gene.  The run
           holds the survey file, ``chart_fidelity.h5``, and the charts it
           chose, ``plan.toml``.
  measure  ``measure.py`` on the survey file of a named survey run.  The run
           holds six CSV tables, one for each measurement; ``measure.py``
           describes them.

Usage:

    python studies/chart-fidelity/build.py survey [--device DEVICE]
    python studies/chart-fidelity/build.py measure --survey <time>

Each step writes a new folder, ``results_<step>/<UTC time>/``, with the
settings, the commit of the checkout and the log.  Every path is set here;
studies/study.py makes the records.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import ROOT, Run, hifuku, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent
CORE = ROOT / "studies" / "ncldv-markers" / "results_core" / "20261211T084338Z"
MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]
MODEL = "lg"
#: Variations per gene.  The default of ``hifuku run`` is 60,000; this is ten
#: times that, so that each archive holds several hundred elites or more.
N_ITERS = 600_000
SURVEY_FILE = "chart_fidelity.h5"


def survey(device: str) -> None:
    """Survey the core alignments into a new run."""
    run = Run(STUDY, "survey", dict(core=str(CORE.relative_to(ROOT)), model=MODEL,
                                    n_iters=N_ITERS, device=device))
    run.run(*hifuku("run", "--model", MODEL, "--metric", "branch_score",
                    "--device", device,
                    "--n-iters", N_ITERS, "--save-plan", "plan.toml",
                    *[CORE / f"{gene}.faa" for gene in MARKERS], SURVEY_FILE))
    run.finish()


def measure(survey_run: str) -> None:
    """Measure the survey file of a named survey run into a new run."""
    source = named_run(STUDY, "survey", survey_run)
    run = Run(STUDY, "measure", dict(survey=str(source.relative_to(ROOT))))
    run.run(sys.executable, STUDY / "measure.py", source / SURVEY_FILE, ".")
    run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("survey", "measure"))
    ap.add_argument("--device", default="auto",
                    help="the engine of the survey step (default auto)")
    ap.add_argument("--survey", help="the survey run that the measure step reads, "
                                     "by name")
    args = ap.parse_args()
    if args.step == "survey":
        survey(args.device)
    else:
        if not args.survey:
            ap.error("the measure step needs --survey")
        measure(args.survey)


if __name__ == "__main__":
    main()
