#!/usr/bin/env python
"""A survey with the quartet metric, measured beside a branch-score survey.

The study has four steps:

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
  control  one survey with the branch-score metric on the charts and the
           gene assignment of a named survey run, at the cell of that run
           (``CONTROL_CELL``), with the other settings of the survey step.
           The run holds the plan and batch files it wrote and the survey
           file, ``control_survey.h5``.
  controls ``measure_survey.py`` on the elites of the branch-score survey
           with the quartet metric (``cross_branch_score/``), on the elites
           of the quartet survey with the branch-score metric
           (``cross_quartet/``), on the control survey (``control/``), and on
           subsets of the control and the quartet surveys at the elite count
           of the other (``control_matched/``, ``quartet_matched/``).

The measure, control and controls steps write the SHA-256 of each survey file
that they read into ``settings.json``.

Usage:

    python studies/quartet-metric/end_to_end.py survey [--device DEVICE]
        [--results DIR]
    python studies/quartet-metric/end_to_end.py measure --survey <time>
        --branch-score SURVEY.h5 [--results DIR]
    python studies/quartet-metric/end_to_end.py control --survey <time>
        [--device DEVICE] [--results DIR]
    python studies/quartet-metric/end_to_end.py controls --survey <time>
        --control <time> --branch-score SURVEY.h5 [--results DIR]

Each step writes a new folder, ``results_<step>/<UTC time>/``, in this study
or in ``--results``, with the settings, the commit of the checkout and the
log.  ``--results`` lets a survey run from a worktree write its run into the
study folder of another checkout, so that the source of the worktree does not
change while the survey runs.  Every other path is set here;
studies/study.py makes the records.
"""
from __future__ import annotations

import argparse
import hashlib
import os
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
#: The control survey: the branch-score metric with its default weight, on
#: the charts of the quartet survey and at the cell of the quartet survey
#: (ARCHIVE_CELL, which "auto" gives for a quartet framework).
BRANCH_SCORE_W = 0.5
CONTROL_CELL = 0.02
CONTROL_FILE = "control_survey.h5"


def survey(device: str, results: Path) -> None:
    """Survey the core alignments with the quartet metric into a new run."""
    run = Run(results, "survey", dict(core=str(CORE.relative_to(ROOT)), model=MODEL,
                                      metric=METRIC, n_iters=N_ITERS, device=device))
    run.run(*hifuku("run", "--model", MODEL, "--metric", METRIC, "--device", device,
                    "--n-iters", N_ITERS, "--save-plan", "plan.toml",
                    *[CORE / f"{gene}.faa" for gene in MARKERS], SURVEY_FILE))
    run.finish()


def sha256(path: Path) -> str:
    """The SHA-256 of a file, in hexadecimal."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def survey_file(path: Path) -> Path:
    """A survey file that must exist."""
    if not path.is_file():
        fail(f"no survey file {path}")
    return path


def measure(survey_run: str, branch_score: Path, results: Path) -> None:
    """Measure the survey file of a named survey run, and a branch-score
    survey file, into a new run."""
    quartet = survey_file(named_run(results, "survey", survey_run) / SURVEY_FILE)
    branch_score = survey_file(branch_score)
    run = Run(results, "measure", dict(
        survey=str(quartet.parent), survey_sha256=sha256(quartet),
        branch_score=str(branch_score), branch_score_sha256=sha256(branch_score)))
    run.run(sys.executable, STUDY / "measure_survey.py", branch_score, "branch_score")
    run.run(sys.executable, STUDY / "measure_survey.py", quartet, "quartet",
            "--match", branch_score)
    run.finish()


def _toml_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def control(survey_run: str, device: str, results: Path) -> None:
    """Survey the core alignments with the branch-score metric on the charts
    and the gene assignment of a named quartet survey run, at the cell of
    that run, into a new run."""
    import tomllib

    source = named_run(results, "survey", survey_run)
    with open(source / "plan.toml", "rb") as f:
        charts = tomllib.load(f)["charts"]
    with open(source / "plan-batch.toml", "rb") as f:
        work = tomllib.load(f)["work"]
    run = Run(results, "control", dict(
        survey=str(source), survey_sha256=sha256(source / SURVEY_FILE),
        core=str(CORE.relative_to(ROOT)), model=MODEL, metric="branch_score",
        w=BRANCH_SCORE_W, cell=CONTROL_CELL, n_iters=N_ITERS, device=device))
    plan = ["[framework]", f"model = {_toml_string(MODEL)}", f"w = {BRANCH_SCORE_W}",
            "min_occupancy = 0.0", "", "[alignments]"]
    plan += [f"{_toml_string(gene)} = "
             f"{_toml_string(os.path.relpath(CORE / f'{gene}.faa', run.path))}"
             for gene in MARKERS]
    for chart in charts:
        plan += ["", "[[charts]]",
                 "anchors = [" + ", ".join(map(_toml_string, chart["anchors"])) + "]"]
    (run.path / "plan.toml").write_text("\n".join(plan) + "\n")
    batch = ['label = "control"', 'framework = "plan.toml"']
    for unit in work:
        batch += ["", "[[work]]", f"chart = {int(unit['chart'])}",
                  "genes = [" + ", ".join(map(_toml_string, unit["genes"])) + "]"]
    batch += ["", "[params]", f"n_iters = {N_ITERS}"]
    (run.path / "plan-batch.toml").write_text("\n".join(batch) + "\n")
    run.run(*hifuku("survey", "plan-batch.toml", CONTROL_FILE, "--model", MODEL,
                    "--device", device, "--cell", CONTROL_CELL,
                    "--n-iters", N_ITERS))
    run.finish()


def controls(survey_run: str, control_run: str, branch_score: Path,
             results: Path) -> None:
    """Measure the elites of each survey with the other metric, and the
    control survey beside the quartet survey, into a new run."""
    quartet = survey_file(named_run(results, "survey", survey_run) / SURVEY_FILE)
    matched = survey_file(named_run(results, "control", control_run) / CONTROL_FILE)
    branch_score = survey_file(branch_score)
    run = Run(results, "controls", dict(
        survey=str(quartet.parent), survey_sha256=sha256(quartet),
        control=str(matched.parent), control_sha256=sha256(matched),
        branch_score=str(branch_score), branch_score_sha256=sha256(branch_score)))
    script = STUDY / "measure_survey.py"
    run.run(sys.executable, script, branch_score, "cross_branch_score",
            "--metric-from", quartet)
    run.run(sys.executable, script, quartet, "cross_quartet",
            "--metric-from", branch_score)
    run.run(sys.executable, script, matched, "control")
    run.run(sys.executable, script, matched, "control_matched",
            "--matched-only", "--match", quartet)
    run.run(sys.executable, script, quartet, "quartet_matched",
            "--matched-only", "--match", matched)
    run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("survey", "measure", "control", "controls"))
    ap.add_argument("--device", default="auto",
                    help="the engine of the survey and control steps (default auto)")
    ap.add_argument("--survey", help="the quartet survey run that the other steps "
                                     "read, by name")
    ap.add_argument("--control", help="the control run that the controls step "
                                      "reads, by name")
    ap.add_argument("--branch-score", type=Path,
                    help="the branch-score survey file that the measure step reads")
    ap.add_argument("--results", type=Path, default=STUDY,
                    help="the study folder that holds the runs (default this "
                         "study's folder)")
    args = ap.parse_args()
    results = args.results.resolve()
    if args.step == "survey":
        survey(args.device, results)
    elif args.step == "control":
        if not args.survey:
            ap.error("the control step needs --survey")
        control(args.survey, args.device, results)
    elif args.step == "measure":
        if not args.survey or not args.branch_score:
            ap.error("the measure step needs --survey and --branch-score")
        measure(args.survey, args.branch_score.resolve(), results)
    else:
        if not args.survey or not args.control or not args.branch_score:
            ap.error("the controls step needs --survey, --control and --branch-score")
        controls(args.survey, args.control, args.branch_score.resolve(), results)


if __name__ == "__main__":
    main()
