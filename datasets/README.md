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

Three genes simulated on eight taxa, with the trees that generated them: the
inputs of the synthetic example survey. `synthetic_2d/README.md` describes how
they were made, and holds the manifest of the example survey. The quick start
of the README and `scripts/bench.py` read them, and the surveys in
`reference-surveys/` record their paths. The tests read copies in
`fixtures/synthetic_2d/`.

## `benchmark/`

The problem classes of the benchmark: alignments simulated on random trees,
one folder for each data type (DNA or protein), number of taxa (16 to 1024)
and alignment length (100 to 10000 sites), 22 classes in all.
`benchmark/README.md` describes how they were made, with
`scripts/generate_benchmark_classes.py`, and lists each class with its seed.
Each folder holds the tree the alignment was simulated on and two trees
perturbed from it, which are the anchors of the survey's chart, and, in
`halting/`, the results of surveys of the class run to the QD-score halt
(`scripts/bench.py halting`). The benchmark reads them; the tests do not.

## `reference-surveys/`

Example surveys distributed with hifuku, kept in the repository so that a
clone can draw the figures that read them.

`explore-20261211T065635Z/` is a move-mix run (6.8 MB) of the copy of
`scripts/move_mix.sh` that the folder holds, with `QD_TAU=0.1` and
`POST_SEGMENTS=3`, on an NVIDIA GB10. It surveys gene B of `synthetic_2d/` on
the chart of the three genes, with three move mixes and three seeds each, and
each file holds every segment of one survey: segments of 50,000 variations
until the survey halts, then three more with the halt off. `notebooks/move_mix_explore.py` reads it, and
`scripts/survey_schematic.py` draws the survey schematic of the theory overview
from `geneB__m0-s0.h5`.

The default test suite does not read these surveys. `tests/test_example_data.py`
tests them: every record matches its seal, this commit reads each file and
writes it again with the same contents, the stored legs replay, and the survey
holds what its manifest lists. The manifest is in `synthetic_2d/README.md`,
with the inputs. Those tests run with `pytest --datasets -m datasets`.

## `fixtures/`

The inputs of test fixtures, apart from the example data. A file here may be
changed, or broken on purpose to exercise a code path, so none of it is an
example.

The small alignments with reference log-likelihoods from IQ-TREE are for tests
that compare a likelihood with an exact number. `scripts/make_test_data.sh`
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
| `synthetic_2d/` | copies of the three synthetic genes and their trees | most of the test suite |
| `ncldv_markers/` | copies of the ten *Nucleocytoviricota* marker alignments | the tests of neighbor joining and of the metric |
| `old_schema/` | a record of schema 11, which the current code cannot write | `tests/test_seal.py`, through the `schema11_record` fixture |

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
