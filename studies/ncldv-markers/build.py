#!/usr/bin/env python
"""Restrict the Nucleocytoviricota marker alignments to their shared taxa.

The study's source is a shipped run, results_alignments/<time>/: the ten
marker alignments of Guglielmini et al. (2019), as the README describes.  The
driver runs one step on it:

  core  every alignment restricted to the taxa that all ten share, in
        sorted order, each sequence on one line.  The alignments then share
        one leaf set, so the distance between any two of their trees is
        defined.

Usage:

    python studies/ncldv-markers/build.py core --alignments <time>

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import Run, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent


def read_faa(path: Path) -> dict:
    """The sequences of a FASTA file, by name, each joined onto one line."""
    seqs, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].strip()
            seqs[name] = []
        elif name:
            seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def core(alignments_run: str) -> str:
    """Write the alignments restricted to their shared taxa into a new run."""
    source = named_run(STUDY, "alignments", alignments_run)
    markers = sorted(p.stem for p in source.glob("*.faa"))
    seqs = {m: read_faa(source / f"{m}.faa") for m in markers}
    shared = sorted(set.intersection(*(set(s) for s in seqs.values())))
    run = Run(STUDY, "core", {"alignments": alignments_run, "markers": markers,
                              "shared_taxa": len(shared)})
    for m in markers:
        (run.path / f"{m}.faa").write_text(
            "".join(f">{t}\n{seqs[m][t]}\n" for t in shared))
    run.log.write(f"{len(markers)} alignments restricted to {len(shared)} shared taxa\n")
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("core",))
    ap.add_argument("--alignments", required=True,
                    help="the run of results_alignments/ to restrict, by name")
    args = ap.parse_args()
    core(args.alignments)


if __name__ == "__main__":
    main()
