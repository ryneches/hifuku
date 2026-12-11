#!/usr/bin/env python
"""Survey the benchmark's problem classes until the QD-score rule halts them.

The study has one step:

  survey  for each problem class of the benchmark-classes study and each
          seed, one survey with the engine's own walker count and cadence,
          until the QD-score rule halts it at tau, or it reaches a cap on
          variations or on hours (scripts/bench.py halting).  Each result is
          one JSON file per class, tau and seed: the variations to halt, the
          survey time, the engine, device and commit, the walker count and
          checkpoint interval, and the history and QD-score rows of every
          checkpoint.

A run takes hours to days, so it can be stopped at any time and carried on:
an unfinished survey keeps its state in work/ in the run folder, and a
survey with a result is not run again.

Usage:

    python studies/halting/build.py survey [bench.py halting options]
    python studies/halting/build.py survey --run <time> [options]

Options after the step go to ``scripts/bench.py halting`` as they are, for
example ``--classes dna --seeds 0 1 2 --tau 0.25``.  Without --run, the step
makes a new run folder, results_survey/<UTC time>/, with the settings, the
commit of the checkout and the log; with --run, it carries on that run and
appends to its log.  Every path is set here; studies/study.py makes the
records.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import ROOT, code_record, fail, now  # noqa: E402

STUDY = Path(__file__).resolve().parent
RUNS = STUDY / "results_survey"


def survey(run: str | None, options: list) -> None:
    """Run, or carry on, the halting surveys into a run folder."""
    if run:
        folder = RUNS / run
        if not folder.is_dir():
            fail(f"no run {folder.relative_to(ROOT)} to carry on")
        with open(folder / "code.txt", "a") as f:
            f.write(f"carried on {now()}\n" + code_record())
    else:
        folder = RUNS / now()
        folder.mkdir(parents=True)
        (folder / "code.txt").write_text(code_record())
        (folder / "settings.json").write_text(
            json.dumps({"bench_halting_options": options}, indent=2) + "\n")
    command = [sys.executable, str(ROOT / "scripts" / "bench.py"), "halting",
               "--out", str(folder), *options]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(ROOT / "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    print(folder.relative_to(ROOT), flush=True)
    with open(folder / "run.log", "a") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        done = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
    if done.returncode != 0:
        fail(f"bench.py halting stopped with status {done.returncode}; see "
             f"{(folder / 'run.log').relative_to(ROOT)}, and give --run "
             f"{folder.name} to carry on")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("survey",))
    ap.add_argument("--run", help="carry on this run of results_survey/, by name")
    args, options = ap.parse_known_args()
    survey(args.run, options)


if __name__ == "__main__":
    main()
