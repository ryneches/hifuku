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

The data of this folder are moving to studies (`studies/README.md`). The
synthetic genes are now the study `synthetic-2d`, and the synthetic example
surveys a run of the study `move-mix`.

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
alignments in `core/`, and `studies/move-mix/build.sh`,
`scripts/survey_ncldv_ordination.py` and four tests read them too.

## `survey_v019/`

Three simulated genes and the trees that generated them. The notebook
`alisim.py` writes the alignments, which git ignores, and `illumination.py`
reads them.

## `surveys/`

`surveys/` is at the repository root, next to this folder. Each script that
runs surveys wrote a new folder in it, named by the UTC time of the run; the
move-mix study now writes into its own folder, `studies/move-mix/`:

- `surveys/move-mix/` from the move-mix study's driver, before it moved;
- `surveys/ncldv-ordination/` from `scripts/survey_ncldv_ordination.py`;
- `surveys/gtdb-rnapol/` from `scripts/survey_gtdb_rnapol.sh`.
