# Datasets

This folder holds the input data of Hifuku: alignments, trees and test
fixtures. The files that Hifuku writes, survey files and their logs, go in
`surveys/` at the repository root, which git ignores.

A survey file records the path of each alignment that it reads, and Hifuku
reads the alignment from that path again to continue or replay the survey. Do
not move or rename an input that a survey has read.

## `synthetic_2d/`

Three genes simulated on eight taxa, with the trees that generated them.
`synthetic_2d/README.md` describes how they were made. The quick start of the
README, most of the test suite and `scripts/bench.py` read them, and the
surveys in `reference-surveys/` record their paths.

## `reference-surveys/`

Survey files that tests and figures read, kept in the repository so that a
clone can run those tests and draw those figures.

`explore-20261120T063308Z/` is a move-mix run of `scripts/move_mix.sh` (5.9
MB). It surveys gene B of `synthetic_2d/` on the chart of the three genes, with
three move mixes and three seeds each, and each file holds every segment of
one survey. `tests/test_analysis.py`,
`tests/test_seal.py` and `tests/test_replay.py` read it, and so does
`notebooks/move_mix_explore.py`. `scripts/survey_schematic.py` draws the
survey schematic of the theory overview from `geneB__m0-s0.h5`.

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

## Inputs in `notebooks/data/`

`notebooks/data/` holds the inputs of the notebooks. It holds no survey
files.

- `ncldv_markers/` holds the ten *Nucleocytoviricota* marker alignments of
  Guglielmini et al. (2019). The notebook `chart-selection.py` writes the
  processed alignments to `ncldv_markers/core/`, which git ignores. The
  surveys in `surveys/move-mix/` and `surveys/ncldv-ordination/` record paths
  in `ncldv_markers/core/`, so these alignments stay there.
- `survey_v019/` holds three simulated genes and the trees that generated
  them, which the notebook `alisim.py` makes and `illumination.py` reads.

## `surveys/`

`surveys/` is at the repository root, next to this folder. Each script that
runs surveys writes a new folder in it, named by the UTC time of the run:

- `surveys/move-mix/` from `scripts/move_mix.sh`;
- `surveys/ncldv-ordination/` from `scripts/survey_ncldv_ordination.py`;
- `surveys/gtdb-rnapol/` from `scripts/survey_gtdb_rnapol.sh`.
