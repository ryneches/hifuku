"""Paths of the quartet-metric study: its folder, new run folders, and the
named runs that the analysis scripts read.

A run folder is ``results_<step>/<time>/`` with ``<time>`` in UTC as
``YYYYMMDDTHHMMSSZ`` (see studies/README.md).  ``new_run`` makes one and
writes ``code.txt`` with the commit of the checkout.
"""
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The GTDB archaeal RNA polymerase alignments, from the gtdb-archaea study.
GTDB_RNAPOL = HERE.parent / "gtdb-archaea" / "results_download" / "20260902T054852Z" / "rnapol"

# The runs that the analysis scripts read.
MOVE_STEPS = HERE / "results_move_steps" / "20261223T044440Z" / "move_steps.json"
ELITE_EXTENT = HERE / "results_elite_extent" / "20261223T083335Z" / "elite_extent.json"
RADIUS_SPR_NNI = HERE / "results_radius_spr_nni" / "20261223T090912Z" / "radius_spr_nni.json"
CLASS_TARGETED = HERE / "results_class_targeted" / "20261223T094642Z" / "class_targeted.json"


def new_run(step: str) -> Path:
    """Make the folder of a new run of ``step`` and record the commit in it."""
    out = HERE / f"results_{step}" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    rev = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--", "."],
                           capture_output=True, text=True).stdout.strip()
    (out / "code.txt").write_text(f"Commit {rev}" + (" with uncommitted changes in the study.\n" if dirty else ".\n"))
    return out
