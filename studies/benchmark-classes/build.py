#!/usr/bin/env python
"""Simulate the problem classes of the benchmark.

The study has one step:

  classes  22 problem classes, each a data type (DNA or protein), a number of
           taxa (16 to 1024) and an alignment length (100 to 10000 sites),
           simulated by scripts/generate_benchmark_classes.py with IQ-TREE
           AliSim: a random tree, two anchor trees perturbed from it, and an
           alignment simulated down the random tree.  The run's README.md
           lists the classes and their seeds.

Usage:

    python studies/benchmark-classes/build.py classes

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import ROOT, Run, tool_version  # noqa: E402

STUDY = Path(__file__).resolve().parent
IQTREE = "iqtree3"


def classes() -> str:
    """Simulate every class into a new run."""
    run = Run(STUDY, "classes", {"iqtree": IQTREE,
                                 "iqtree_version": tool_version(IQTREE, "--version")})
    run.run(sys.executable, ROOT / "scripts" / "generate_benchmark_classes.py",
            "--out", ".", "--iqtree", IQTREE)
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("classes",))
    ap.parse_args()
    classes()


if __name__ == "__main__":
    main()
