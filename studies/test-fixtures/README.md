# Test fixtures

**Files:** [`studies/test-fixtures/`](https://github.com/ryneches/hifuku/tree/main/studies/test-fixtures)
on GitHub.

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

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Ly-Trong, N., Naser-Khdour, S., Lanfear, R., & Minh, B. Q. (2022). AliSim: a fast and versatile phylogenetic sequence simulator for the genomic era. *Molecular Biology and Evolution*, **39**(5), msac092. The simulation of the fixtures of `build.sh`.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msac092)
- Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, **17**, 57-86. American Mathematical Society. The GTR model of the nucleotide fixtures.
- [:material-lock-open-variant: Archive](https://dn760002.eu.archive.org/0/items/someprobabilisticandstatisticalproblemsintheanalysisofdnasequences/Some%20Probabilistic%20and%20Statistical%20Problems%20in%20the%20Analysis%20of%20DNA%20Sequences.pdf)
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites: approximate methods. *Journal of Molecular Evolution*, **39**(3), 306-314. The four discrete gamma rate categories (G4).
- [:material-lock: DOI](https://doi.org/10.1007/BF00160154)
- Le, S. Q., & Gascuel, O. (2008). An improved general amino acid replacement matrix. *Molecular Biology and Evolution*, **25**(7), 1307-1320. The LG model of the protein fixture.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msn067)
- [:material-note-text-outline: Tavaré 1986](https://ryneches.github.io/hifuku/theory/literature/tavare1986/) · [:material-note-text-outline: LG](https://ryneches.github.io/hifuku/theory/literature/le2008/)
- [:material-code-tags: `log_likelihood`](https://ryneches.github.io/hifuku/api/pruning/#hifuku.pruning.log_likelihood), which the tests compare with the reference log-likelihoods.
- [:material-test-tube: `tests/fixture_inputs.py`](https://github.com/ryneches/hifuku/blob/main/tests/fixture_inputs.py) names the run. [:material-test-tube: `tests/test_likelihood_protein.py`](https://github.com/ryneches/hifuku/blob/main/tests/test_likelihood_protein.py) reads the quartets.
</div>
