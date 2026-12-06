# Datasets

This folder holds the input data of Hifuku: alignments, trees and test
fixtures. The files that Hifuku writes, survey files and their logs, go in
`surveys/` at the repository root, which git ignores.

A survey file holds a copy of each alignment that it reads, so an input can
move without breaking a survey. Survey files written by Hifuku 0.27.1 or
earlier hold only each alignment's path and SHA-256 digest. To continue or replay one of
those after its inputs have moved, name the folder that holds them with
`--data` or with the environment variable `HIFUKU_DATA`, and Hifuku finds each
alignment by its digest. The surveys in `surveys/` are of that kind, and their
inputs are in this folder, so `HIFUKU_DATA=datasets` finds them.

## `synthetic_2d/`

Three genes simulated on eight taxa, with the trees that generated them.
`synthetic_2d/README.md` describes how they were made. The quick start of the
README, most of the test suite and `scripts/bench.py` read them, and the
surveys in `reference-surveys/` record their paths.

## `reference-surveys/`

Example surveys distributed with hifuku, kept in the repository so that a
clone can draw the figures that read them.

`explore-20261120T063308Z/` is a move-mix run of `scripts/move_mix.sh` (5.9
MB). It surveys gene B of `synthetic_2d/` on the chart of the three genes, with
three move mixes and three seeds each, and each file holds every segment of
one survey. `notebooks/move_mix_explore.py` reads it, and
`scripts/survey_schematic.py` draws the survey schematic of the theory overview
from `geneB__m0-s0.h5`.

The default test suite does not read these surveys. `tests/test_example_data.py`
tests them: every record matches its seal, this commit reads each file and
writes it again with the same contents, the stored legs replay, and the survey
holds what its manifest lists. Those tests run with
`pytest --datasets -m datasets`.

The manifest of `explore-20261120T063308Z/` lists each file, the gene it
surveys, and the segments its runs hold: segment `L<k>` of file `<name>.h5` is
the run labeled `<name>-L<k>`, and `C4` is the continuation of a halted survey
to four times its variations. Each file holds exactly these runs, of this gene.

```manifest explore-20261120T063308Z
geneB__m0-s0.h5  geneB  L1 L2 L3 L4 L5 L6 C4
geneB__m0-s1.h5  geneB  L1 L2 L3 L4 L5 C4
geneB__m0-s2.h5  geneB  L1 L2 L3 L4 L5 L6 C4
geneB__m1-s0.h5  geneB  L1 L2 L3 L4 L5 C4
geneB__m1-s1.h5  geneB  L1 L2 L3 L4 C4
geneB__m1-s2.h5  geneB  L1 L2 L3 L4 L5 L6 C4
geneB__m2-s0.h5  geneB  L1 L2 L3 L4 L5 C4
geneB__m2-s1.h5  geneB  L1 L2 L3 L4 L5 C4
geneB__m2-s2.h5  geneB  L1 L2 L3 L4 L5 L6 C4
```

## `fixtures/`

Small alignments with reference log-likelihoods from IQ-TREE, for tests that
compare a likelihood with an exact number. `scripts/make_test_data.sh`
simulates them with AliSim and writes `fixtures/MANIFEST`, which records the
IQ-TREE version, the seed and the models. The IQ-TREE logs in each folder
record the paths at which the files were made.

| Folder | Content | Read by |
|---|---|---|
| `minimal_4taxon/` | one quartet, nucleotides, GTR+F+G4 | `tests/test_likelihood_protein.py` |
| `minimal_aa_4taxon/` | one quartet, amino acids, written by hand | `tests/test_likelihood_protein.py` |
| `polytomy/` | five taxa with a zero-length internal branch | no test at present |
| `protein/` | seven taxa, amino acids, LG+G4 | no test at present |
| `medium/` | 100 taxa, 4000 sites, for throughput measurements | no test at present |

## `gtdb/`

Archaeal marker alignments and tables from GTDB release 202, which git
ignores because of their size. `scripts/fetch_gtdb_archaea.sh` downloads the
alignments and the taxonomy.

- `ar/` holds the 122 marker alignments of the representative genomes.
- `ar122_taxonomy_r202.tsv` is the taxonomy. `ar122_metadata_r202.tsv` is the
  genome metadata table of the same release, which the script does not
  download.
- `rnapol/` holds the inputs of `scripts/survey_gtdb_rnapol.sh`: links to the
  nine RNA polymerase alignments under short names, the framework
  `rnapol.toml` and the batch `rnapol-batch.toml`. The surveys in
  `surveys/gtdb-rnapol/` record these paths.

## `ncldv_markers/`

The ten *Nucleocytoviricota* marker alignments of Guglielmini et al. (2019).
The notebook `chart-selection.py` restricts them to the taxa that all ten
share and writes the result to `ncldv_markers/core/`, which git ignores. The
surveys in `surveys/move-mix/` and `surveys/ncldv-ordination/` read the
alignments in `core/`, and `scripts/move_mix.sh`,
`scripts/survey_ncldv_ordination.py` and four tests read them too.

## `survey_v019/`

Three simulated genes and the trees that generated them. The notebook
`alisim.py` writes the alignments, which git ignores, and `illumination.py`
reads them.

## `surveys/`

`surveys/` is at the repository root, next to this folder. Each script that
runs surveys writes a new folder in it, named by the UTC time of the run:

- `surveys/move-mix/` from `scripts/move_mix.sh`;
- `surveys/ncldv-ordination/` from `scripts/survey_ncldv_ordination.py`;
- `surveys/gtdb-rnapol/` from `scripts/survey_gtdb_rnapol.sh`.
