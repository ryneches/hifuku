#!/usr/bin/env python
"""Build the survey schematic of the theory overview, from inputs to figure.

The study is a pipeline of three steps.  Each step writes a new run folder,
results_<step>/<UTC time>/, and the next step reads a named run of the step
before it:

  alignments  three genes simulated on eight taxa with IQ-TREE AliSim
              (scripts/generate_test_dataset.py, seed 42): the genes and the
              trees that generated them.
  survey      one survey of gene B on the chart of the three genes, in two
              segments: a short first segment, whose archive still holds an
              empty niche next to an elite and a candidate that beats an elite,
              and a second segment that continues it to the QD-score halt.
  figure      the six panels of the schematic (draw_schematic.py), drawn from
              the first segment and the halted segment of the survey.

Every path is set here.  Each run folder holds the settings it ran with
(settings.json), the commit and the tracked changes of the checkout
(code.txt), and the log of the commands it ran (run.log).  A step builds its
run in <time>.partial and renames it when the step is complete, so a partial
run is never taken for a full one; a failed step leaves the .partial folder
and changes no complete run.

Usage:

    python studies/schematic-toy/build.py all
    python studies/schematic-toy/build.py alignments
    python studies/schematic-toy/build.py survey --alignments <time>
    python studies/schematic-toy/build.py figure --survey <time>

"all" runs the three steps in order.  Given --alignments or --survey, it
reads that run and does not run the step again.  The figure step also copies
the figure to docs/theory/figures/ when given --docs.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

#: The study folder, the repository root, and the figure the docs show.
STUDY = Path(__file__).resolve().parent
ROOT = STUDY.parents[1]
DOCS_FIGURES = ROOT / "docs" / "theory" / "figures"

#: The simulation: the same settings as the synthetic example's genes.
SIMULATE = {"n_taxa": 8, "n_sites": 250, "seed": 42, "model": "JC",
            "iqtree": "iqtree"}

#: The survey.  Gene B on the chart of geneA, geneB and geneC, under the first
#: move mix of scripts/move_mix.sh, with the walker count and the checkpoint
#: stated so that the walk does not depend on the device's fit.  The first
#: segment is two checkpoints; the second continues it until the QD-score
#: rule halts, within its budget.
GENES = ("geneA", "geneB", "geneC")
GENE = "geneB"
FRAMEWORK = {"model": "jc69", "w": 0.5, "min_occupancy": 0.0}
PARAMS = {"cell": "auto", "n_walkers": 384, "checkpoint_every": 3072,
          "walk_steps": 1, "seed": 0, "p_move_spr": 0.043, "p_move_nni": 0.107,
          "p_move_slide": 0.800, "p_move_scale": 0.050, "qd_tau": 0.1,
          "force_full_run": False}
EARLY_ITERS = 6144
HALT_ITERS = 3_000_000
EARLY = "schematic-L1"
TO_HALT = "schematic-L2"
SURVEY_FILE = "schematic.h5"


def now() -> str:
    """The UTC time that names a run."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def fail(message: str) -> None:
    """Stop with a message and a non-zero status."""
    print(f"build.py: {message}", file=sys.stderr)
    sys.exit(1)


def code_record() -> str:
    """The commit of the checkout and its tracked changes."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                              text=True, check=True).stdout
    return (f"commit {git('rev-parse', 'HEAD').strip()}\ntracked changes:\n"
            + git("status", "--porcelain", "--untracked-files=no"))


class Run:
    """A new run of one step: built in <time>.partial, renamed when complete."""

    def __init__(self, step: str, settings: dict):
        self.name = now()
        self.final = STUDY / f"results_{step}" / self.name
        self.path = self.final.with_name(self.name + ".partial")
        if self.final.exists() or self.path.exists():
            fail(f"{self.final} exists; runs are never overwritten")
        self.path.mkdir(parents=True)
        (self.path / "code.txt").write_text(code_record())
        (self.path / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        self.log = open(self.path / "run.log", "w")

    def run(self, *command, cwd=None) -> None:
        """Run one command, log it with its output, and stop if it fails.

        The command imports hifuku from this checkout's ``src/``, whatever
        is installed, so the code that runs is the commit in code.txt.
        """
        # A path is passed relative to the run folder, so that the log names
        # no absolute path of this checkout.
        command = [os.path.relpath(c, self.path) if isinstance(c, Path) else str(c)
                   for c in command]
        self.log.write("$ " + " ".join(command) + "\n")
        self.log.flush()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(
            [str(ROOT / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
        done = subprocess.run(command, cwd=cwd or self.path, stdout=self.log,
                              stderr=subprocess.STDOUT, env=env)
        if done.returncode != 0:
            fail(f"{' '.join(command)} failed with status {done.returncode}; "
                 f"see {self.path / 'run.log'}")

    def finish(self) -> str:
        self.log.close()
        self.path.rename(self.final)
        print(f"{self.final.relative_to(ROOT)}")
        return self.name


def named_run(step: str, name: str) -> Path:
    """A complete run of a step, by name."""
    path = STUDY / f"results_{step}" / name
    if not path.is_dir():
        fail(f"no complete run {path.relative_to(ROOT)}")
    return path


def hifuku(*args) -> list:
    """The hifuku command line of the Python that runs this script."""
    return [sys.executable, "-m", "hifuku.cli", *args]


def iqtree_version(binary: str) -> str:
    done = subprocess.run([binary, "--version"], capture_output=True, text=True)
    return done.stdout.strip().splitlines()[0] if done.returncode == 0 else "unknown"


# ---- the steps --------------------------------------------------------------

def alignments() -> str:
    """Simulate the three genes into a new run."""
    settings = dict(SIMULATE, iqtree_version=iqtree_version(SIMULATE["iqtree"]))
    run = Run("alignments", settings)
    run.run(sys.executable, ROOT / "scripts" / "generate_test_dataset.py",
            "--out", ".", "--n-taxa", SIMULATE["n_taxa"],
            "--n-sites", SIMULATE["n_sites"], "--seed", SIMULATE["seed"],
            "--model", SIMULATE["model"], "--iqtree", SIMULATE["iqtree"])
    return run.finish()


def toml(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return f"{value:.3f}" if isinstance(value, float) and value < 1 else str(value)


def survey(alignments_run: str, device: str) -> str:
    """Survey gene B in two segments into a new run."""
    source = named_run("alignments", alignments_run)
    run = Run("survey", {"alignments": alignments_run, "gene": GENE,
                         "framework": FRAMEWORK, "params": PARAMS,
                         "segments": {EARLY: EARLY_ITERS, TO_HALT: HALT_ITERS},
                         "device": device})
    # The alignments are named by their path from the run folder, which is the
    # working directory of every command below.
    relative = Path("..", "..", "results_alignments", source.name)
    (run.path / "framework.toml").write_text(
        "[framework]\n"
        + "".join(f"{k} = {toml(v)}\n" for k, v in FRAMEWORK.items())
        + "\n[alignments]\n"
        + "".join(f'{g} = "{relative / (g + ".fasta")}"\n' for g in GENES)
        + "\n[[charts]]\nanchors = [" + ", ".join(f'"{g}"' for g in GENES)
        + ']\nlabel = "synthetic"\n')
    for label, iters, parent in ((EARLY, EARLY_ITERS, None),
                                 (TO_HALT, HALT_ITERS, EARLY)):
        (run.path / f"{label}.toml").write_text(
            f'framework = "framework.toml"\nlabel = "{label}"\n\n'
            f'[[work]]\nchart = 0\ngenes = ["{GENE}"]\n'
            + (f'resume = "{parent}"\n' if parent else "")
            + f"\n[params]\nn_iters = {iters}\n"
            + "".join(f"{k} = {toml(v)}\n" for k, v in PARAMS.items()))
    run.run(*hifuku("framework", "build", "framework.toml", "--out", SURVEY_FILE))
    for label in (EARLY, TO_HALT):
        run.run(*hifuku("survey", f"{label}.toml", SURVEY_FILE, "--device", device))
    run.run(*hifuku("verify", SURVEY_FILE))
    return run.finish()


def figure(survey_run: str, docs: bool) -> str:
    """Draw the schematic from a survey run into a new run."""
    source = named_run("survey", survey_run)
    run = Run("figure", {"survey": survey_run, "early": EARLY})
    run.run(sys.executable, STUDY / "draw_schematic.py",
            "--survey", source / SURVEY_FILE, "--early", EARLY, "--out", ".")
    name = run.finish()
    if docs:
        for suffix in ("pdf", "png"):
            shutil.copy2(run.final / f"survey-schematic.{suffix}", DOCS_FIGURES)
        print(f"copied the figure to {DOCS_FIGURES.relative_to(ROOT)}")
    return name


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("all", "alignments", "survey", "figure"))
    ap.add_argument("--alignments", help="the alignments run that the survey reads")
    ap.add_argument("--survey", help="the survey run that the figure reads")
    ap.add_argument("--device", default="cuda", help="the survey engine (default cuda)")
    ap.add_argument("--docs", action="store_true",
                    help="copy the figure to docs/theory/figures/")
    args = ap.parse_args()

    if args.step == "alignments":
        alignments()
    elif args.step == "survey":
        if not args.alignments:
            fail("the survey step needs --alignments <run>")
        survey(args.alignments, args.device)
    elif args.step == "figure":
        if not args.survey:
            fail("the figure step needs --survey <run>")
        figure(args.survey, args.docs)
    else:
        survey_run = args.survey or survey(args.alignments or alignments(), args.device)
        figure(survey_run, args.docs)


if __name__ == "__main__":
    main()
