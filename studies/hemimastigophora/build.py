#!/usr/bin/env python
"""Download the per-gene protein alignments of the Hemimastigophora data set,
screen them for errors, trim them, annotate the genes, and put groups of
genes in archives.

The study has six steps:

  alignments  the 351 per-gene protein alignments over 104 eukaryotes that
              the authors deposited with their phylogenomic analysis.  The
              record is on Dryad (DOI 10.5061/dryad.n5g39d7) and on Zenodo
              (record 4986647), under CC0.  The step gets the archive from
              Zenodo and checks it against the MD5 that the record states.
              Then it extracts each alignment of the archive's alignment
              folder.  The archive also holds macOS metadata (__MACOSX/ and
              .DS_Store).  The step does not extract these files.  The run
              records the source, the checksum of the archive and the time
              (source.txt).
  screen      two screens of a named alignments run.  The first finds pairs
              of sequences in a gene that differ at far fewer columns than
              their taxa differ in the other genes (similar.tsv).  The second
              finds sequences that one taxon has in two genes (shared.tsv).
              The screens find candidates.  The decision about each
              candidate is in errata.tsv and in the README.
  trimmed     every alignment of a named alignments run, trimmed with BMGE.
              The deposited alignments are not trimmed.  First the step sets
              aside each sequence, or each alignment, that errata.tsv lists.
              The BMGE options are the ones that the authors give for their
              single-gene trees: -m BLOSUM30 -h 0.5 -g 0.2.  The run records
              the BMGE version.  It keeps a copy of errata.tsv and of the
              source.txt of the alignments run.
  genes       the annotation of the 351 genes, from Table S2 of the paper
              that assembled the gene set (Brown et al. 2018, DOI
              10.1093/gbe/evy014).  The journal serves the supplementary
              archive (evy014_supp.zip) only through a signed link, so the
              step reads a copy that the reader downloads.  The step checks
              the copy against an MD5 and reads the sheet "Reference
              Ortholog Queries".  Then it writes genes.tsv.  For each gene,
              the file gives the OrthoMCL v5 group, the Swiss-Prot entry
              name and description of the query protein, and the source of
              the query sequence.  Three descriptions have a second record
              after " >gi|".  The step removes that record.
  species     the authors' key to the taxon codes, from Supplementary Table 2
              of the paper (Lax et al. 2018, DOI 10.1038/s41586-018-0708-8).
              The step gets the table from a capture in the Internet
              Archive and checks it against an MD5.  Then it writes
              species.tsv.  For each code, the file gives the name in the
              tree, the species, the group, the genes and sites of the taxon
              in the trimmed alignments, and the source of its data.  The
              step copies each cell as the table prints it, with runs of
              white space made one space.
  groups      one ZIP archive for each group of genes in groups.tsv, with
              the alignments of its genes from a named trimmed run.  The
              groups are a selection of this study.  The step copies each
              alignment without a change.  It writes summary.tsv, which
              gives the taxa of each group and the number of its pairs of
              genes that share fewer taxa than the floor of each metric.

Usage:

    python studies/hemimastigophora/build.py alignments
    python studies/hemimastigophora/build.py screen --alignments <time>
    python studies/hemimastigophora/build.py trimmed --alignments <time>
    python studies/hemimastigophora/build.py genes --supplement <evy014_supp.zip>
    python studies/hemimastigophora/build.py species
    python studies/hemimastigophora/build.py groups --trimmed <time>

The trimmed step needs BMGE on the PATH as the command bmge.  The genes step
and the species step need openpyxl.

Every path is set here.  How a run is made and recorded is in
studies/study.py.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime
import hashlib
import io
import itertools
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import Run, fail, named_run  # noqa: E402

STUDY = Path(__file__).resolve().parent

#: The authors' deposit of the data of the paper.
RECORD = "https://doi.org/10.5061/dryad.n5g39d7"
ARCHIVE = ("https://zenodo.org/api/records/4986647/files/"
           "5_individual%20gene%20alignments.zip/content")
ARCHIVE_MD5 = "cc91620653ffb7d2c49fca90de5d4e2f"
#: The folder of the archive that holds the alignments, one file for each gene.
FOLDER = "5_individual gene alignments"
#: The BMGE options of the authors' single-gene trees: the BLOSUM30 matrix, an
#: entropy threshold of 0.5 and a gap rate of at most 0.2 in a column.
BMGE_OPTIONS = ("-t", "AA", "-m", "BLOSUM30", "-h", "0.5", "-g", "0.2")
#: The paper that assembled the gene set, the MD5 of its supplementary archive,
#: and the table and the sheet of the archive that annotate the genes.
GENE_SOURCE = "https://doi.org/10.1093/gbe/evy014"
SUPPLEMENT_MD5 = "ea2760d7a1e425a3a81b440a3466fd88"
SUPPLEMENT_TABLE = "TableS2.Bordor.351.64.3-7-2016.FINAL.xlsx"
SUPPLEMENT_SHEET = "Reference Ortholog Queries"
SUPPLEMENT_HEADER = ("Gene", "OrthoMCLv5", "Source", "Swissprot", "Detail")
#: The paper, and its Supplementary Table 2: the name in the tree, the code in
#: the alignments, the species, and the source of the data of each taxon.  The
#: species step reads the capture of the table in the Internet Archive.
PAPER = "https://doi.org/10.1038/s41586-018-0708-8"
TAXA_TABLE = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41586-018-0708-8/"
              "MediaObjects/41586_2018_708_MOESM3_ESM.xlsx")
TAXA_TABLE_CAPTURE = "https://web.archive.org/web/20211210230306id_/" + TAXA_TABLE
TAXA_TABLE_MD5 = "24c9d3b7ce3611df11fcb5849d0092a1"
TAXA_TABLE_HEADER = ("name tree", "name alignment", "full species name", "61-taxa dataset",
                     "58-taxa dataset", "# genes", "% genes", "# sites", "% sites", "source")
#: The errata that the trimmed step applies.  Each row sets aside the sequence
#: of one taxon in one alignment, or, with the taxon "*", a whole alignment.
ERRATA = STUDY / "errata.tsv"
ERRATA_HEADER = ["erratum", "gene", "taxon"]
#: The symbols of an alignment that are not residues.
NOT_RESIDUE = ("-", "X", "?")
#: The screen for similar sequences compares two sequences of a gene over the
#: columns where both have a residue, when there are at least this many.
SIMILAR_MIN_COLUMNS = 50
#: The fewest genes that give a pair of taxa its typical distance.
SIMILAR_MIN_GENES = 20
#: A pair of sequences is a candidate when it differs at no more than this
#: fraction of the compared columns, when its typical distance predicts
#: differences at no less than SIMILAR_MIN_EXPECTED of them, and when the
#: Poisson probability of so few differences is below SIMILAR_ALPHA.
SIMILAR_MAX_DIFFERENT = 0.02
SIMILAR_MIN_EXPECTED = 0.10
SIMILAR_ALPHA = 1e-8
#: The screen for shared sequences compares sequences of at least this many
#: residues.
SHARED_MIN_RESIDUES = 50
#: The gene groups that the groups step puts in archives, one row for each
#: gene.  The groups are a selection of this study, not of the paper.
GROUPS = STUDY / "groups.tsv"
GROUPS_HEADER = ["group", "gene"]
#: The start of the name of each archive and of its folder, so that the name
#: of a downloaded archive tells its data set.
GROUP_PREFIX = "hemimastigophora-"
#: The time of each entry of an archive.  A fixed time makes an archive the
#: same at each run.  1980-01-01 is the earliest time that ZIP can hold.
GROUP_ENTRY_TIME = (1980, 1, 1, 0, 0, 0)


def alignments() -> str:
    """Download the archive, check it, and extract the alignments."""
    run = Run(STUDY, "alignments", {"record": RECORD, "archive": ARCHIVE,
                                    "archive_md5": ARCHIVE_MD5, "folder": FOLDER})
    request = urllib.request.Request(ARCHIVE, headers={"User-Agent": "hifuku-study"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    digest = hashlib.md5(data).hexdigest()
    if digest != ARCHIVE_MD5:
        fail(f"the archive's MD5 is {digest}, and the record states {ARCHIVE_MD5}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [m for m in archive.namelist()
                   if PurePosixPath(m).parent == PurePosixPath(FOLDER)
                   and m.endswith(".faa")]
        for member in members:
            (run.path / PurePosixPath(member).name).write_bytes(archive.read(member))
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run.path / "source.txt").write_text(
        f"record {RECORD}\narchive {ARCHIVE}\nmd5 {digest}\ndownloaded {when}\n")
    run.log.write(f"{len(data)} bytes, md5 {digest}; {len(members)} alignments\n")
    return run.finish()


def bmge_version() -> str:
    """The version that BMGE gives in its help text."""
    try:
        done = subprocess.run(["bmge", "-?"], capture_output=True, text=True)
    except OSError:
        fail("the trimmed step needs BMGE on the PATH as the command bmge")
    found = re.search(r"BMGE \(version ([^)]+)\)", done.stdout + done.stderr)
    return found.group(1) if found else "unknown"


def sequence_count(path: Path) -> int:
    """The number of sequences in a FASTA file."""
    return sum(line.startswith(">") for line in path.read_text().splitlines())


def read_fasta(path: Path) -> dict[str, str]:
    """The sequences of a FASTA file, by label."""
    sequences: dict[str, list[str]] = {}
    label = None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            label = line[1:].strip()
            sequences[label] = []
        elif label is not None:
            sequences[label].append(line.strip())
    return {label: "".join(parts) for label, parts in sequences.items()}


def gene_order(gene: str) -> str:
    """The sort key of a gene name, which ignores case."""
    return gene.lower()


def pair_statistics(sequences: dict[str, str]):
    """Compare every pair of sequences of one alignment.

    The function returns the labels in order and three matrices over the
    pairs.  The first matrix gives the columns where both sequences have a
    residue.  The second gives the columns of these where the residues differ.
    The third gives the sum, over the same columns, of the rate of each column.
    The rate of a column is the probability that two sequences with a residue
    in the column differ there.  Thus the third matrix gives the differences
    that two members of the alignment show over these columns, on average.
    """
    labels = sorted(sequences)
    letters = np.array([list(sequences[label]) for label in labels])
    residue = ~np.isin(letters, NOT_RESIDUE)
    indicators = [((letters == symbol) & residue).astype(np.float64)
                  for symbol in np.unique(letters[residue])]
    filled = residue.sum(axis=0).astype(np.float64)
    agreeing = sum(m.sum(axis=0) * (m.sum(axis=0) - 1) for m in indicators)
    ordered_pairs = filled * (filled - 1)
    rate = np.zeros_like(filled)
    np.divide(agreeing, ordered_pairs, out=rate, where=ordered_pairs > 0)
    rate = np.where(ordered_pairs > 0, 1 - rate, 0.0)
    present = residue.astype(np.float64)
    compared = present @ present.T
    same = sum(m @ m.T for m in indicators)
    return labels, compared, compared - same, (present * rate) @ present.T


def poisson_at_most(count: int, mean: float) -> float:
    """The probability of at most count events of a Poisson process with this mean."""
    return sum(math.exp(i * math.log(mean) - mean - math.lgamma(i + 1))
               for i in range(count + 1))


def similar_pairs(alignments: dict[str, dict[str, str]]) -> list[tuple]:
    """Find the pairs of sequences in a gene that differ at far fewer columns
    than their taxa differ in the other genes.

    For a pair of taxa, the ratio of the differences to the average
    differences of the gene, over the same columns, measures their distance in
    the gene.  The median of this ratio over the genes is their typical
    distance.  The typical distance, times the average differences of a gene,
    gives the differences that the pair is expected to show in that gene.
    """
    rows_of_gene = {}
    ratios = collections.defaultdict(list)
    for gene, sequences in alignments.items():
        labels, compared, different, average = pair_statistics(sequences)
        first, second = np.triu_indices(len(labels), k=1)
        rows = []
        for a, b in zip(first, second):
            if compared[a, b] >= SIMILAR_MIN_COLUMNS and average[a, b] > 0:
                rows.append((labels[a], labels[b], int(compared[a, b]),
                             int(different[a, b]), float(average[a, b])))
                ratios[(labels[a], labels[b])].append(different[a, b] / average[a, b])
        rows_of_gene[gene] = rows
    typical = {pair: statistics.median(values) for pair, values in ratios.items()
               if len(values) >= SIMILAR_MIN_GENES}
    found = []
    for gene, rows in rows_of_gene.items():
        for taxon, other, compared, different, average in rows:
            if (taxon, other) not in typical:
                continue
            expected = typical[(taxon, other)] * average
            if (different <= SIMILAR_MAX_DIFFERENT * compared
                    and expected >= SIMILAR_MIN_EXPECTED * compared):
                probability = poisson_at_most(different, expected)
                if probability < SIMILAR_ALPHA:
                    found.append((taxon, other, gene, compared, different, expected, probability))
    found.sort(key=lambda row: (row[0], row[1], gene_order(row[2])))
    return found


def shared_sequences(alignments: dict[str, dict[str, str]]) -> list[tuple]:
    """Find the sequences that one taxon has in two genes.

    A row gives the taxon, a gene, the other gene, and the residues of each
    sequence.  The sequence in the gene is the same as the sequence in the
    other gene, or it is a part of it.
    """
    residues_of = collections.defaultdict(dict)
    for gene, sequences in alignments.items():
        for taxon, row in sequences.items():
            residues = row.replace("-", "")
            if len(residues) - residues.count("X") >= SHARED_MIN_RESIDUES:
                residues_of[taxon][gene] = residues
    found = []
    for taxon, genes in residues_of.items():
        ordered = sorted(genes.items(), key=lambda item: gene_order(item[0]))
        for (gene, residues), (other, other_residues) in itertools.combinations(ordered, 2):
            if len(residues) > len(other_residues):
                gene, residues, other, other_residues = other, other_residues, gene, residues
            if residues in other_residues:
                found.append((taxon, gene, other, len(residues), len(other_residues)))
    found.sort(key=lambda row: (gene_order(row[1]), gene_order(row[2]), row[0]))
    return found


def screen(alignments_run: str) -> str:
    """Screen every alignment of a named alignments run for similar and for
    shared sequences."""
    source = named_run(STUDY, "alignments", alignments_run)
    alignments = {p.stem: read_fasta(p)
                  for p in sorted(source.glob("*.faa"), key=lambda p: gene_order(p.stem))}
    run = Run(STUDY, "screen", {
        "alignments": alignments_run, "not_residue": list(NOT_RESIDUE),
        "similar_min_columns": SIMILAR_MIN_COLUMNS, "similar_min_genes": SIMILAR_MIN_GENES,
        "similar_max_different": SIMILAR_MAX_DIFFERENT,
        "similar_min_expected": SIMILAR_MIN_EXPECTED, "similar_alpha": SIMILAR_ALPHA,
        "shared_min_residues": SHARED_MIN_RESIDUES})
    shutil.copy(source / "source.txt", run.path / "source.txt")
    similar = similar_pairs(alignments)
    (run.path / "similar.tsv").write_text(
        "taxon\tother\tgene\tcompared\tdifferent\texpected\tprobability\n"
        + "".join(f"{t}\t{o}\t{g}\t{n}\t{k}\t{e:.1f}\t{p:.1e}\n"
                  for t, o, g, n, k, e, p in similar))
    shared = shared_sequences(alignments)
    (run.path / "shared.tsv").write_text(
        "taxon\tgene\tother\tresidues\tother_residues\n"
        + "".join(f"{t}\t{g}\t{o}\t{n}\t{m}\n" for t, g, o, n, m in shared))
    pairs = {(t, o) for t, o, *_ in similar}
    gene_pairs = {(g, o) for _, g, o, *_ in shared}
    run.log.write(f"{len(alignments)} alignments\n"
                  f"similar: {len(similar)} candidates in {len(pairs)} pairs of taxa\n"
                  f"shared: {len(shared)} sequences in {len(gene_pairs)} pairs of genes\n")
    return run.finish()


def read_errata(genes: list[str]) -> dict[str, set[str]]:
    """The taxa that errata.tsv sets aside, by gene.  The taxon "*" sets aside
    the whole alignment."""
    with ERRATA.open(newline="") as table:
        reader = csv.DictReader(table, delimiter="\t")
        if reader.fieldnames != ERRATA_HEADER:
            fail(f"{ERRATA.name} must have the columns {ERRATA_HEADER}")
        rows = list(reader)
    set_aside = collections.defaultdict(set)
    for row in rows:
        if row["gene"] not in genes:
            fail(f"erratum {row['erratum']}: no alignment {row['gene']}")
        set_aside[row["gene"]].add(row["taxon"])
    return set_aside


def trimmed(alignments_run: str) -> str:
    """Set aside the sequences that errata.tsv lists, and trim every remaining
    alignment of a named alignments run with BMGE."""
    source = named_run(STUDY, "alignments", alignments_run)
    genes = sorted(p.stem for p in source.glob("*.faa"))
    set_aside = read_errata(genes)
    kept = [gene for gene in genes if "*" not in set_aside.get(gene, ())]
    run = Run(STUDY, "trimmed", {"alignments": alignments_run, "bmge": bmge_version(),
                                 "bmge_options": list(BMGE_OPTIONS), "genes": len(kept),
                                 "errata_rows": sum(len(t) for t in set_aside.values())})
    shutil.copy(source / "source.txt", run.path / "source.txt")
    shutil.copy(ERRATA, run.path / ERRATA.name)
    before = {}
    with tempfile.TemporaryDirectory(dir=run.path, prefix="inputs-") as scratch:
        for gene in genes:
            if gene not in kept:
                run.log.write(f"{gene}: alignment set aside\n")
                continue
            path = source / f"{gene}.faa"
            sequences = read_fasta(path)
            if gene in set_aside:
                missing = set_aside[gene] - set(sequences)
                if missing:
                    fail(f"{ERRATA.name}: {gene} has no sequence of {sorted(missing)}")
                sequences = {t: s for t, s in sequences.items() if t not in set_aside[gene]}
                path = Path(scratch) / f"{gene}.faa"
                path.write_text("".join(f">{t}\n{s}\n" for t, s in sequences.items()))
                run.log.write(f"{gene}: {len(set_aside[gene])} sequences set aside\n")
            before[gene] = len(sequences)
            run.run("bmge", "-i", path, *BMGE_OPTIONS, "-of", f"{gene}.faa")
    # BMGE leaves out a sequence that keeps no residue, or almost none, in the
    # columns it selects.  The log names each gene where that happens.
    for gene in kept:
        after = sequence_count(run.path / f"{gene}.faa")
        if after != before[gene]:
            run.log.write(f"{gene}: {before[gene]} sequences, {after} after trimming\n")
    run.log.write(f"{len(kept)} alignments trimmed\n")
    return run.finish()


def genes(supplement: Path) -> str:
    """Write the annotation of the genes from Table S2 of the gene set's paper."""
    try:
        import openpyxl
    except ImportError:
        fail("the genes step needs openpyxl")
    if not supplement.is_file():
        fail(f"no file {supplement}")
    data = supplement.read_bytes()
    digest = hashlib.md5(data).hexdigest()
    if digest != SUPPLEMENT_MD5:
        fail(f"the MD5 of {supplement.name} is {digest}, and the step expects {SUPPLEMENT_MD5}")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        table = archive.read(SUPPLEMENT_TABLE)
    book = openpyxl.load_workbook(io.BytesIO(table), read_only=True, data_only=True)
    rows = list(book[SUPPLEMENT_SHEET].iter_rows(values_only=True))
    if tuple(rows[0][:len(SUPPLEMENT_HEADER)]) != SUPPLEMENT_HEADER:
        fail(f"the sheet {SUPPLEMENT_SHEET!r} does not start with the columns {SUPPLEMENT_HEADER}")
    run = Run(STUDY, "genes", {"source": GENE_SOURCE, "supplement_md5": SUPPLEMENT_MD5,
                               "table": SUPPLEMENT_TABLE, "sheet": SUPPLEMENT_SHEET})
    lines = []
    for gene, orthomcl, query, swissprot, detail, *_ in rows[1:]:
        if gene is None:
            continue
        description = detail.split(" >gi|")[0].strip()
        lines.append(f"{gene}\t{orthomcl}\t{swissprot}\t{description}\t{query}\n")
    lines.sort(key=str.lower)
    (run.path / "genes.tsv").write_text(
        "gene\torthomcl\tswissprot\tdescription\tquery\n" + "".join(lines))
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run.path / "source.txt").write_text(
        f"record {GENE_SOURCE}\nsupplement {supplement.name}\nmd5 {digest}\n"
        f"table {SUPPLEMENT_TABLE}\nsheet {SUPPLEMENT_SHEET}\nread {when}\n")
    run.log.write(f"{len(lines)} genes from {SUPPLEMENT_TABLE}, sheet {SUPPLEMENT_SHEET}\n")
    return run.finish()


def species() -> str:
    """Download Supplementary Table 2 of the paper, check it, and write the
    key to the taxon codes."""
    try:
        import openpyxl
    except ImportError:
        fail("the species step needs openpyxl")
    request = urllib.request.Request(TAXA_TABLE_CAPTURE, headers={"User-Agent": "hifuku-study"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    digest = hashlib.md5(data).hexdigest()
    if digest != TAXA_TABLE_MD5:
        fail(f"the table's MD5 is {digest}, and the step expects {TAXA_TABLE_MD5}")
    book = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    rows = list(book.worksheets[0].iter_rows(values_only=True))
    if tuple(rows[0][:len(TAXA_TABLE_HEADER)]) != TAXA_TABLE_HEADER:
        fail(f"the table does not start with the columns {TAXA_TABLE_HEADER}")
    run = Run(STUDY, "species", {"paper": PAPER, "table": TAXA_TABLE,
                                 "capture": TAXA_TABLE_CAPTURE, "table_md5": TAXA_TABLE_MD5})
    # A row with one cell names the group of the rows below it.
    lines, group = [], ""
    for row in rows[1:]:
        cells = ["" if c is None else " ".join(str(c).split())
                 for c in row[:len(TAXA_TABLE_HEADER)]]
        filled = [c for c in cells if c]
        if len(filled) == 1:
            group = filled[0]
        elif filled:
            name, code, binomial, _, _, gene_count, _, site_count, _, source = cells
            lines.append(f"{code}\t{name}\t{binomial}\t{group}\t{int(float(gene_count))}\t"
                         f"{int(float(site_count))}\t{source}\n")
    (run.path / "species.tsv").write_text(
        "code\tname\tspecies\tgroup\tgenes\tsites\tsource\n" + "".join(lines))
    when = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run.path / "source.txt").write_text(
        f"record {PAPER}\ntable {TAXA_TABLE}\ncapture {TAXA_TABLE_CAPTURE}\nmd5 {digest}\n"
        f"downloaded {when}\n")
    run.log.write(f"{len(data)} bytes, md5 {digest}; {len(lines)} taxa\n")
    return run.finish()


def read_groups(genes: list[str]) -> dict[str, list[str]]:
    """The genes of each group of groups.tsv, in the order of the table."""
    with GROUPS.open(newline="") as table:
        reader = csv.DictReader(table, delimiter="\t")
        if reader.fieldnames != GROUPS_HEADER:
            fail(f"{GROUPS.name} must have the columns {GROUPS_HEADER}")
        rows = list(reader)
    members: dict[str, list[str]] = {}
    group_of: dict[str, str] = {}
    for row in rows:
        group, gene = row["group"], row["gene"]
        if gene not in genes:
            fail(f"{GROUPS.name}: the trimmed run has no alignment {gene} (group {group})")
        if gene in group_of:
            fail(f"{GROUPS.name}: {gene} is in the group {group_of[gene]} and in the group {group}")
        group_of[gene] = group
        members.setdefault(group, []).append(gene)
    return members


def groups(trimmed_run: str) -> str:
    """Write one ZIP archive for each group of groups.tsv, with the trimmed
    alignments of its genes from a named trimmed run."""
    from hifuku.constants import METRIC_MIN_SHARED_TAXA, QUARTET_MIN_TAXA

    source = named_run(STUDY, "trimmed", trimmed_run)
    members = read_groups(sorted(p.stem for p in source.glob("*.faa")))
    run = Run(STUDY, "groups", {"trimmed": trimmed_run, "groups": len(members),
                                "genes": sum(len(names) for names in members.values()),
                                "quartet_min_taxa": QUARTET_MIN_TAXA,
                                "metric_min_shared_taxa": METRIC_MIN_SHARED_TAXA})
    shutil.copy(source / "source.txt", run.path / "source.txt")
    shutil.copy(GROUPS, run.path / GROUPS.name)
    lines = []
    for group, names in members.items():
        stem = GROUP_PREFIX + group
        with zipfile.ZipFile(run.path / f"{stem}.zip", "w") as archive:
            for gene in names:
                entry = zipfile.ZipInfo(f"{stem}/{gene}.faa", date_time=GROUP_ENTRY_TIME)
                entry.external_attr = 0o644 << 16
                archive.writestr(entry, (source / f"{gene}.faa").read_bytes(),
                                 compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        alignments = [read_fasta(source / f"{gene}.faa") for gene in names]
        taxa = [set(sequences) for sequences in alignments]
        shared = [len(a & b) for a, b in itertools.combinations(taxa, 2)]
        lines.append("\t".join(str(x) for x in (
            group, f"{stem}.zip", len(names), len(set.union(*taxa)), len(set.intersection(*taxa)),
            f"{statistics.median(len(t) for t in taxa):g}",
            f"{statistics.median(len(next(iter(s.values()))) for s in alignments):g}",
            sum(n < QUARTET_MIN_TAXA for n in shared),
            sum(n < METRIC_MIN_SHARED_TAXA for n in shared))) + "\n")
        run.log.write(f"{stem}.zip: {len(names)} alignments, "
                      f"{(run.path / f'{stem}.zip').stat().st_size} bytes\n")
    (run.path / "summary.tsv").write_text(
        "group\tarchive\tgenes\ttaxa\tcore\tmedian_taxa\tmedian_columns\tpairs_below_quartet_floor\t"
        "pairs_below_branch_score_floor\n" + "".join(lines))
    return run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("alignments", "screen", "trimmed", "genes", "species", "groups"))
    ap.add_argument("--alignments",
                    help="the run of results_alignments/ that screen or trimmed reads, by name")
    ap.add_argument("--trimmed", help="the run of results_trimmed/ that groups reads, by name")
    ap.add_argument("--supplement", type=Path,
                    help="the supplementary archive of the gene set's paper, evy014_supp.zip")
    args = ap.parse_args()
    if args.step == "alignments":
        alignments()
    elif args.step == "groups":
        if not args.trimmed:
            fail("the groups step needs --trimmed <run>")
        groups(args.trimmed)
    elif args.step in ("screen", "trimmed"):
        if not args.alignments:
            fail(f"the {args.step} step needs --alignments <run>")
        (screen if args.step == "screen" else trimmed)(args.alignments)
    elif args.step == "species":
        species()
    elif not args.supplement:
        fail("the genes step needs --supplement <evy014_supp.zip>")
    else:
        genes(args.supplement)


if __name__ == "__main__":
    main()
