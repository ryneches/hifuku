#!/usr/bin/env python
"""Download the Nucleocytoviricota marker alignments, and restrict them to
their shared taxa.

The study has two steps:

  alignments  the ten trimmed marker alignments of Guglielmini et al.
              (2019), from the authors' Zenodo record (DOI
              10.5281/zenodo.3368642, "Additional data", the supplement to
              the preprint, CC BY 4.0).  The archive is checked against the
              MD5 that Zenodo records, and the ten files of
              Alignments/Post-trimming/ are extracted.  The run records the
              source, the archive's checksum and the time (source.txt).
  core        every alignment of a named alignments run, restricted to the
              taxa that all ten share, in sorted order, each sequence on one
              line.  The alignments then share one leaf set, so the distance
              between any two of their trees is defined.

Usage:

    python studies/ncldv-markers/build.py alignments
    python studies/ncldv-markers/build.py core --alignments <time>

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import Run, fail, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent

#: The authors' deposit of the alignments and trees of the paper.
RECORD = "https://doi.org/10.5281/zenodo.3368642"
ARCHIVE = ("https://zenodo.org/api/records/3368642/files/"
           "Additional%20data.zip/content")
ARCHIVE_MD5 = "fa701a2f8cb34c4233ebf40fbe824226"
#: The folder of the archive that holds the trimmed alignments, and the ten
#: markers.
FOLDER = "Alignments/Post-trimming/"
MARKERS = ("capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3")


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


def alignments() -> str:
    """Download the archive, check it, and extract the ten alignments."""
    run = Run(STUDY, "alignments", {"record": RECORD, "archive": ARCHIVE,
                                    "archive_md5": ARCHIVE_MD5, "folder": FOLDER,
                                    "markers": list(MARKERS)})
    request = urllib.request.Request(ARCHIVE, headers={"User-Agent": "hifuku-study"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    digest = hashlib.md5(data).hexdigest()
    if digest != ARCHIVE_MD5:
        fail(f"the archive's MD5 is {digest}, and the record states {ARCHIVE_MD5}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for marker in MARKERS:
            (run.path / f"{marker}.faa").write_bytes(archive.read(f"{FOLDER}{marker}.faa"))
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run.path / "source.txt").write_text(
        f"record {RECORD}\narchive {ARCHIVE}\nmd5 {digest}\ndownloaded {when}\n")
    run.log.write(f"{len(data)} bytes, md5 {digest}; {len(MARKERS)} alignments\n")
    return run.finish()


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
    ap.add_argument("step", choices=("alignments", "core"))
    ap.add_argument("--alignments",
                    help="the run of results_alignments/ that core restricts, by name")
    args = ap.parse_args()
    if args.step == "alignments":
        alignments()
    elif not args.alignments:
        fail("the core step needs --alignments <run>")
    else:
        core(args.alignments)


if __name__ == "__main__":
    main()
