#!/usr/bin/env python
"""Download the single-gene alignments of a phylogenomic benchmark, and
extract the data sets of this study from them.

The benchmark of Zhou et al. (2018) collects 19 data sets from 14
phylogenomic studies.  Its deposit on figshare (DOI
10.6084/m9.figshare.5477749) holds the alignment of each gene of each data
set.  The deposit states no license, so this study ships none of its data.

The study uses five of the 19 data sets, one for each of five lineages:

  ShenA9  yeasts (Saccharomycotina), amino acids
  YangA8  Caryophyllales, amino acids
  MisoA2  insects, amino acids
  PrumD6  birds, nucleotides
  StruA5  annelids, amino acids

The study has three steps:

  download  the archive of the deposit, single-gene_alignments.tar.bz2,
            about 822 MB.  The step checks the archive against the size and
            the MD5 that figshare states.  The run keeps the archive.  It
            records the source, the checksum and the time (source.txt).
  extract   the alignments of the five data sets, from a named download
            run.  The archive has one folder for each data set and one
            FASTA file for each gene.  The step writes each file to a folder
            for its data set, without a change to its contents.  It names
            the file for the gene: it removes the suffix that the data set
            adds to each name, and it adds .faa for amino acids or .fna for
            nucleotides.  The step does not extract the other 14 data sets.
            The archive is compressed in more than one bzip2 stream, so the
            step reads it through bz2.BZ2File.
  screen    the size of each data set of a named extract run: the taxa and
            the columns of each gene, the share of gaps, and the taxa that
            each pair of genes shares.  The step counts the pairs below the
            taxon floor of each metric.  It writes genes.tsv, with one row
            for each gene, and summary.tsv, with one row for each data set.

Usage:

    python studies/single-gene-benchmark/build.py download
    python studies/single-gene-benchmark/build.py extract --download <time>
    python studies/single-gene-benchmark/build.py screen --extract <time>

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import datetime
import hashlib
import re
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

#: The deposit, and the one file it holds.
RECORD = "https://doi.org/10.6084/m9.figshare.5477749"
ARCHIVE = "https://ndownloader.figshare.com/files/9473962"
ARCHIVE_NAME = "single-gene_alignments.tar.bz2"
ARCHIVE_MD5 = "eadf3c01df853827e7c931020c7eeac0"
ARCHIVE_BYTES = 821570348

#: The size of each piece that the download reads.
CHUNK = 1 << 20

#: The folder of the archive that holds the data sets.
TOP = "single-gene_alignments"

#: The data sets of this study: the suffix that each adds to the name of a
#: gene, and the extension that this study gives each file.
DATA_SETS = {
    "ShenA9": (".domain.aa.aln.trimmed.fasta", ".faa"),
    "YangA8": (".aln-cln", ".faa"),
    "MisoA2": (".aln", ".faa"),
    "PrumD6": (".fasta", ".fna"),
    "StruA5": (".aln", ".faa"),
}

#: A gene name is safe to use as a file name in the run.
GENE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

#: The symbols that are not a residue.
NOT_RESIDUE = set("-?.Xx")

#: The symbols of nucleotide data, with ambiguity codes.
NUCLEOTIDES = set("ACGTUNRYSWKMBDHV")


def download() -> str:
    """Download the archive and check it."""
    run = Run(STUDY, "download", {"record": RECORD, "archive": ARCHIVE,
                                  "archive_md5": ARCHIVE_MD5,
                                  "archive_bytes": ARCHIVE_BYTES})
    digest = hashlib.md5()
    size = 0
    request = urllib.request.Request(ARCHIVE, headers={"User-Agent": "hifuku-study"})
    with urllib.request.urlopen(request) as response, \
            open(run.path / ARCHIVE_NAME, "wb") as out:
        while chunk := response.read(CHUNK):
            digest.update(chunk)
            out.write(chunk)
            size += len(chunk)
    if size != ARCHIVE_BYTES:
        fail(f"the archive has {size} bytes, and the record states {ARCHIVE_BYTES}")
    if digest.hexdigest() != ARCHIVE_MD5:
        fail(f"the archive's MD5 is {digest.hexdigest()}, and the record states "
             f"{ARCHIVE_MD5}")
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run.path / "source.txt").write_text(
        f"record {RECORD}\narchive {ARCHIVE}\nmd5 {digest.hexdigest()}\n"
        f"downloaded {when}\n")
    run.log.write(f"{size} bytes, md5 {digest.hexdigest()}\n")
    return run.finish()


def gene_name(data_set: str, file_name: str) -> str:
    """The name of the gene of one file of a data set, or fail."""
    suffix, _extension = DATA_SETS[data_set]
    if not file_name.endswith(suffix):
        fail(f"{data_set}/{file_name} does not end with {suffix}")
    name = file_name[:-len(suffix)]
    if not GENE_NAME.fullmatch(name):
        fail(f"{data_set}/{file_name} gives the gene name {name!r}, which is not safe")
    return name


def extract(download_run: str) -> str:
    """Write the alignments of the data sets of this study from the archive."""
    source = named_run(STUDY, "download", download_run)
    run = Run(STUDY, "extract", {"download": download_run, "data_sets": DATA_SETS})
    counts = {data_set: 0 for data_set in DATA_SETS}
    with bz2.BZ2File(source / ARCHIVE_NAME) as raw, \
            tarfile.open(fileobj=raw, mode="r|") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 3 or parts[0] != TOP or parts[1] not in DATA_SETS:
                continue
            if not member.isfile():
                fail(f"{member.name} is not a regular file")
            data_set = parts[1]
            name = gene_name(data_set, parts[2])
            out = run.path / data_set / (name + DATA_SETS[data_set][1])
            if out.exists():
                fail(f"two files of {data_set} give the gene name {name}")
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(archive.extractfile(member).read())
            counts[data_set] += 1
    for data_set, count in counts.items():
        if count == 0:
            fail(f"the archive has no files for {data_set}")
        run.log.write(f"{data_set}: {count} alignments\n")
    shutil.copy(source / "source.txt", run.path / "source.txt")
    return run.finish()


def read_fasta(path: Path) -> dict[str, str]:
    """The sequences of a FASTA file, by label."""
    sequences: dict[str, list[str]] = {}
    label = None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            label = line[1:].split()[0]
            if label in sequences:
                fail(f"{path.name} has the label {label} twice")
            sequences[label] = []
        elif label is not None:
            sequences[label].append(line.strip())
    return {label: "".join(parts) for label, parts in sequences.items()}


def screen(extract_run: str) -> str:
    """Measure the size and the taxon overlap of each data set."""
    from hifuku.constants import METRIC_MIN_SHARED_TAXA, QUARTET_MIN_TAXA

    source = named_run(STUDY, "extract", extract_run)
    run = Run(STUDY, "screen", {"extract": extract_run,
                                "quartet_min_taxa": QUARTET_MIN_TAXA,
                                "metric_min_shared_taxa": METRIC_MIN_SHARED_TAXA})
    gene_rows, summary_rows = [], []
    for data_set, (_suffix, extension) in DATA_SETS.items():
        files = sorted((source / data_set).glob("*" + extension))
        taxa_of, columns_of, gaps_of = [], [], []
        symbols = set()
        for path in files:
            sequences = read_fasta(path)
            lengths = {len(s) for s in sequences.values()}
            if len(lengths) != 1:
                fail(f"{data_set}/{path.name} has sequences of {len(lengths)} lengths")
            residues = {label for label, s in sequences.items()
                        if any(c not in NOT_RESIDUE for c in s)}
            cells = sum(len(s) for s in sequences.values())
            gaps = sum(c in NOT_RESIDUE for s in sequences.values() for c in s)
            symbols.update(c.upper() for s in sequences.values() for c in s)
            taxa_of.append(residues)
            columns_of.append(lengths.pop())
            gaps_of.append(gaps / cells)
            gene_rows.append([data_set, path.stem, len(residues), columns_of[-1],
                              f"{gaps_of[-1]:.4f}"])
        names = sorted(set().union(*taxa_of))
        index = {name: i for i, name in enumerate(names)}
        present = np.zeros((len(names), len(files)), dtype=np.int32)
        for g, residues in enumerate(taxa_of):
            present[[index[name] for name in residues], g] = 1
        shared = (present.T @ present)[np.triu_indices(len(files), k=1)]
        kind = "nucleotide" if symbols - NOT_RESIDUE <= NUCLEOTIDES else "amino acid"
        sizes = [len(t) for t in taxa_of]
        median_shared = float(np.median(shared))
        summary_rows.append([
            data_set, kind, len(files), len(names),
            f"{statistics.median(sizes):g}", min(sizes), max(sizes),
            f"{statistics.median(columns_of):g}", f"{statistics.median(gaps_of):.4f}",
            shared.size, f"{median_shared:g}",
            f"{float(np.median(np.abs(shared - median_shared))):g}",
            int((shared < QUARTET_MIN_TAXA).sum()),
            int((shared < METRIC_MIN_SHARED_TAXA).sum())])
        run.log.write(f"{data_set}: {len(files)} genes, {len(names)} taxa, {kind}\n")
    with open(run.path / "genes.tsv", "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["data_set", "gene", "taxa", "columns", "gap_share"])
        writer.writerows(gene_rows)
    with open(run.path / "summary.tsv", "w", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["data_set", "sequence", "genes", "taxa", "median_taxa",
                         "min_taxa", "max_taxa", "median_columns", "median_gap_share",
                         "pairs", "median_shared", "mad_shared",
                         "pairs_below_quartet_floor", "pairs_below_branch_score_floor"])
        writer.writerows(summary_rows)
    shutil.copy(source / "source.txt", run.path / "source.txt")
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("download", "extract", "screen"))
    ap.add_argument("--download", help="the run of results_download/ that extract reads, by name")
    ap.add_argument("--extract", help="the run of results_extract/ that screen reads, by name")
    args = ap.parse_args()
    if args.step == "download":
        download()
    elif args.step == "extract":
        if not args.download:
            fail("the extract step needs --download <run>")
        extract(args.download)
    elif args.step == "screen":
        if not args.extract:
            fail("the screen step needs --extract <run>")
        screen(args.extract)


if __name__ == "__main__":
    main()
