# Test fixtures

The inputs of the test suite, apart from the example data. A file here may
be changed, or broken on purpose to exercise a code path, so none of it is
an example. `tests/fixture_inputs.py` names the run that the tests read.

## Pieces

`results_fixtures/20261206T123506Z` is the run the tests read. It took its
present form in commit `4ccef56`, whose time names it, from files made at
different times and in different ways:

| Folder | Content | Made by | Read by |
|---|---|---|---|
| `minimal_4taxon/` | one quartet, nucleotides, GTR+F+G4 | `build.sh` | `tests/test_likelihood_protein.py` |
| `minimal_aa_4taxon/` | one quartet, amino acids | written by hand | `tests/test_likelihood_protein.py` |
| `polytomy/` | five taxa with a zero-length internal branch | `build.sh` | no test at present |
| `protein/` | seven taxa, amino acids, LG+G4 | `build.sh` | no test at present |
| `medium/` | 100 taxa, 4000 sites, for throughput measurements | `build.sh` | no test at present |
| `synthetic_2d/` | copies of the three synthetic genes and their trees | copied from the synthetic example | most of the test suite |
| `ncldv_markers/` | copies of the ten *Nucleocytoviricota* marker alignments | copied from the source run of `ncldv-markers` | the tests of neighbor joining and of the metric |
| `old_schema/` | a record of survey schema 11, which the current code cannot write | commit `80ab8b8` (see `tests/conftest.py`) | the `schema11_record` fixture |

`build.sh` simulates its fixtures with IQ-TREE AliSim, computes each one's
reference log-likelihoods on the true tree and model, and writes `MANIFEST`,
which records the IQ-TREE version, the seed and the models. The tests
compare a likelihood with these exact numbers. A new run of `build.sh` goes
to `results_fixtures/<UTC time>/`, with the commit (`code.txt`); it makes the
fixtures of the `build.sh` rows only.

```
studies/test-fixtures/build.sh
```

The step needs an `iqtree3` binary on the path.
