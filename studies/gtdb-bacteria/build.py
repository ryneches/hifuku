#!/usr/bin/env python
"""Download the bacterial marker gene alignments of GTDB release 202, and
take one species from each bacterial family.

GTDB release 202 has 45,555 bacterial species clusters in 2,927 families.
Its 120 bacterial marker genes are aligned over the representative genome
of each species.  That is too many taxa for a chart search, so this study
takes one representative genome from each family.

The study has two steps:

  download  three files of the release: the marker table, the taxonomy
            and the archive of marker alignments, about 690 MB in all.
            The step checks each file against the MD5 that GTDB gives in
            the MD5SUM file of the release.  The run keeps the files.  It
            records the source, the checksums and the time (source.txt).
  families  the alignments of one representative genome from each
            family, from a named download run.  In each family, the step
            takes the genome that has residues in the most markers.  If
            two genomes have residues in the same number of markers, it
            takes the genome with more residues, and then the genome with
            the label that sorts first.  For each marker, the step writes
            the sequences of these genomes, without the genomes that have
            no residue in the marker, and without the columns that are all
            gaps in the sequences that remain.  It does not change a
            residue or a label.  It writes taxa.tsv, with the family, the
            genome and the species of each taxon; markers.tsv, with the
            taxa and the columns of each marker; and summary.tsv, with the
            taxa that pairs of markers share.

Usage:

    python studies/gtdb-bacteria/build.py download
    python studies/gtdb-bacteria/build.py families --download <time>

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import shutil
import statistics
import sys
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import Run, fail, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent

#: The release, and the files of it that the study reads, with the MD5 that
#: the MD5SUM file of the release gives for each.
BASE = "https://data.gtdb.ecogenomic.org/releases/release202/202.0"
FILES = {
    "bac120_markers_info_r202.tsv": (
        "auxillary_files/bac120_markers_info_r202.tsv",
        "95f0566e31ea948bb9d133a64e7b5784"),
    "bac120_taxonomy_r202.tsv": (
        "bac120_taxonomy_r202.tsv",
        "7f6a3336957356a92e34f2bff92d20e4"),
    "bac120_msa_marker_genes_reps_r202.tar.gz": (
        "genomic_files_reps/bac120_msa_marker_genes_reps_r202.tar.gz",
        "edcea28036d0f724f1cf93ce66da6c29"),
}

#: The size of each piece that the download reads.
CHUNK = 1 << 20

MARKER_INFO = "bac120_markers_info_r202.tsv"
TAXONOMY = "bac120_taxonomy_r202.tsv"
MARKER_MSA = "bac120_msa_marker_genes_reps_r202.tar.gz"

#: The name of each alignment in the archive is this prefix, the marker and
#: the extension .faa.
MEMBER_PREFIX = "bac120_r202_reps_"

#: The number of markers, and the ranks of a GTDB lineage down to the family.
MARKERS = 120
FAMILY_RANKS = 5

#: The symbols that are not a residue.  The alignments mark a gap with "-".
NOT_RESIDUE = b"-X"

#: The folder of the families run that holds the alignments.
ALIGNMENTS = "alignments"


def marker_name(member: str) -> str:
    """The name of the marker of one alignment of the archive, without the
    version of a Pfam accession, or fail."""
    name = PurePosixPath(member).name
    if not (name.startswith(MEMBER_PREFIX) and name.endswith(".faa")):
        fail(f"{member} is not a marker alignment of the archive")
    accession = name[len(MEMBER_PREFIX):-len(".faa")]
    return accession.split(".")[0] if accession.startswith("PF") else accession


def records(text: str):
    """The (label, sequence) pairs of a FASTA text."""
    label, parts = None, []
    for line in text.splitlines():
        if line.startswith(">"):
            if label is not None:
                yield label, "".join(parts)
            label, parts = line[1:].split()[0], []
        else:
            parts.append(line.strip())
    if label is not None:
        yield label, "".join(parts)


def residues(sequence: str) -> int:
    """The number of residues in a sequence."""
    return len(sequence) - sum(sequence.count(chr(c)) for c in NOT_RESIDUE)


def alignments(archive: Path):
    """The (marker, FASTA text) of each alignment of the archive."""
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if member.isfile():
                yield marker_name(member.name), tar.extractfile(member).read().decode()


def read_taxonomy(path: Path) -> dict[str, str]:
    """The GTDB lineage of each genome, by accession."""
    lineage = {}
    for line in path.read_text().splitlines():
        accession, ranks = line.split("\t")
        lineage[accession] = ranks
    return lineage


def read_marker_info(path: Path) -> dict[str, tuple[str, str]]:
    """The name and the description of each marker, by the name that
    marker_name gives."""
    info = {}
    with open(path, newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            accession = row["Marker Id"].split("_", 1)[1]
            key = accession.split(".")[0] if accession.startswith("PF") else accession
            info[key] = (row["Name"], row["Description"])
    return info


def families(download_run: str) -> str:
    """Write the alignments of one representative genome of each family."""
    from hifuku.constants import METRIC_MIN_SHARED_TAXA, QUARTET_MIN_TAXA

    source = named_run(STUDY, "download", download_run)
    run = Run(STUDY, "families", {"download": download_run,
                                  "rule": "most markers, then most residues, then first label",
                                  "quartet_min_taxa": QUARTET_MIN_TAXA,
                                  "metric_min_shared_taxa": METRIC_MIN_SHARED_TAXA})
    lineage = read_taxonomy(source / TAXONOMY)
    info = read_marker_info(source / MARKER_INFO)

    # The first pass counts, for each genome, the markers in which it has a
    # residue and the residues in all the markers.
    markers_of = collections.Counter()
    residues_of = collections.Counter()
    seen = set()
    for marker, text in alignments(source / MARKER_MSA):
        if marker in seen:
            fail(f"the archive has two alignments of {marker}")
        seen.add(marker)
        for label, sequence in records(text):
            count = residues(sequence)
            residues_of[label] += count
            markers_of[label] += count > 0
    if len(seen) != MARKERS or seen != set(info):
        fail(f"the archive has {len(seen)} markers, and the marker table does not "
             f"name the same {MARKERS}")
    missing = [label for label in residues_of if label not in lineage]
    if missing:
        fail(f"{len(missing)} genomes of the alignments are not in the taxonomy, "
             f"for example {missing[0]}")

    by_family = collections.defaultdict(list)
    for label in residues_of:
        by_family[";".join(lineage[label].split(";")[:FAMILY_RANKS])].append(label)
    chosen = {min(labels, key=lambda g: (-markers_of[g], -residues_of[g], g))
              for labels in by_family.values()}
    run.log.write(f"{len(residues_of)} genomes in {len(by_family)} families\n")

    # The second pass writes the sequences of the chosen genomes.
    (run.path / ALIGNMENTS).mkdir()
    present = {}
    marker_rows = []
    for marker, text in alignments(source / MARKER_MSA):
        kept = [(label, sequence) for label, sequence in records(text)
                if label in chosen and residues(sequence) > 0]
        if not kept:
            fail(f"no chosen genome has a residue in {marker}")
        lengths = {len(sequence) for _label, sequence in kept}
        if len(lengths) != 1:
            fail(f"the sequences of {marker} have {len(lengths)} lengths")
        matrix = np.frombuffer("".join(s for _l, s in kept).encode(), dtype=np.uint8)
        matrix = matrix.reshape(len(kept), -1)
        columns = (matrix != ord("-")).any(axis=0)
        with open(run.path / ALIGNMENTS / f"{marker}.faa", "w") as out:
            for row, (label, _sequence) in enumerate(kept):
                out.write(f">{label}\n{matrix[row, columns].tobytes().decode()}\n")
        present[marker] = {label for label, _sequence in kept}
        name, description = info[marker]
        marker_rows.append([marker, name, description, len(kept),
                            matrix.shape[1], int(columns.sum())])

    marker_rows.sort()
    with open(run.path / "markers.tsv", "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["marker", "name", "description", "taxa", "columns_in_release",
                         "columns"])
        writer.writerows(marker_rows)
    with open(run.path / "taxa.tsv", "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["genome", "markers", "residues", "species_in_family", "lineage"])
        for label in sorted(chosen, key=lambda g: lineage[g]):
            family = ";".join(lineage[label].split(";")[:FAMILY_RANKS])
            writer.writerow([label, markers_of[label], residues_of[label],
                             len(by_family[family]), lineage[label]])

    names = sorted(chosen)
    index = {label: i for i, label in enumerate(names)}
    order = [row[0] for row in marker_rows]
    matrix = np.zeros((len(names), len(order)), dtype=np.int32)
    for j, marker in enumerate(order):
        matrix[[index[label] for label in present[marker]], j] = 1
    shared = (matrix.T @ matrix)[np.triu_indices(len(order), k=1)]
    median_shared = float(np.median(shared))
    taxa = [len(present[m]) for m in order]
    with open(run.path / "summary.tsv", "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["species", "families", "markers", "median_taxa", "min_taxa",
                         "max_taxa", "median_columns", "pairs", "median_shared",
                         "mad_shared", "pairs_below_quartet_floor",
                         "pairs_below_branch_score_floor"])
        writer.writerow([len(residues_of), len(by_family), len(order),
                         f"{statistics.median(taxa):g}", min(taxa), max(taxa),
                         f"{statistics.median(row[5] for row in marker_rows):g}",
                         shared.size, f"{median_shared:g}",
                         f"{float(np.median(np.abs(shared - median_shared))):g}",
                         int((shared < QUARTET_MIN_TAXA).sum()),
                         int((shared < METRIC_MIN_SHARED_TAXA).sum())])
    shutil.copy(source / "source.txt", run.path / "source.txt")
    return run.finish()


def fetch(url: str, out: Path) -> str:
    """Download one file to a path, and return its MD5."""
    digest = hashlib.md5()
    request = urllib.request.Request(url, headers={"User-Agent": "hifuku-study"})
    with urllib.request.urlopen(request) as response, open(out, "wb") as sink:
        while chunk := response.read(CHUNK):
            digest.update(chunk)
            sink.write(chunk)
    return digest.hexdigest()


def download() -> str:
    """Download the three files of the release and check them."""
    run = Run(STUDY, "download", {"base": BASE, "files": FILES})
    lines = [f"source {BASE}"]
    for name, (path, expected) in FILES.items():
        digest = fetch(f"{BASE}/{path}", run.path / name)
        if digest != expected:
            fail(f"the MD5 of {name} is {digest}, and the release gives {expected}")
        size = (run.path / name).stat().st_size
        run.log.write(f"{name}: {size} bytes, md5 {digest}\n")
        lines.append(f"file {path} md5 {digest}")
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines.append(f"downloaded {when}")
    (run.path / "source.txt").write_text("\n".join(lines) + "\n")
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("download", "families"))
    ap.add_argument("--download", help="the run of results_download/ that families reads, by name")
    args = ap.parse_args()
    if args.step == "download":
        download()
    elif args.step == "families":
        if not args.download:
            fail("the families step needs --download <run>")
        families(args.download)


if __name__ == "__main__":
    main()
