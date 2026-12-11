#!/usr/bin/env python
"""Simulate the synthetic example: three genes on eight taxa.

The study has one step:

  alignments  three genes simulated on eight taxa with IQ-TREE AliSim under
              JC, 250 sites, seed 42 (scripts/generate_test_dataset.py): gene
              A on a pure-birth tree with every branch 0.1, and genes B and C
              on that tree after two and four nearest-neighbor interchanges.
              The run holds the alignments, the trees that generated them,
              and the IQ-TREE version.

Usage:

    python studies/synthetic-2d/build.py alignments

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

#: The simulation.
SIMULATE = {"n_taxa": 8, "n_sites": 250, "seed": 42, "model": "JC",
            "iqtree": "iqtree"}


def alignments() -> str:
    """Simulate the three genes into a new run."""
    settings = dict(SIMULATE,
                    iqtree_version=tool_version(SIMULATE["iqtree"], "--version"))
    run = Run(STUDY, "alignments", settings)
    run.run(sys.executable, ROOT / "scripts" / "generate_test_dataset.py",
            "--out", ".", "--n-taxa", SIMULATE["n_taxa"],
            "--n-sites", SIMULATE["n_sites"], "--seed", SIMULATE["seed"],
            "--model", SIMULATE["model"], "--iqtree", SIMULATE["iqtree"])
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("alignments",))
    ap.parse_args()
    alignments()


if __name__ == "__main__":
    main()
