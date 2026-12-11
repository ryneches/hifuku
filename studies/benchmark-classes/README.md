# Benchmark problem classes

**Files:** [`studies/benchmark-classes/`](https://github.com/ryneches/hifuku/tree/main/studies/benchmark-classes)
on GitHub.

Simulated alignments of known shape, for timing a survey and for counting
the variations it needs to halt: 22 classes, each a data type (DNA under JC,
protein under LG), a number of taxa (16 to 1024) and an alignment length
(100 to 10000 sites). `scripts/bench.py`, the halting study and the batch
measurement read them.

## Steps

`build.py` runs one step, which writes `results_classes/<UTC time>/` with
the settings it ran with (`settings.json`), the commit of the checkout
(`code.txt`) and the log of its commands (`run.log`).

1. **classes**: `scripts/generate_benchmark_classes.py` with IQ-TREE
   AliSim. Each class has a folder with a random tree (`base.nwk`), two
   anchor trees after nearest-neighbor interchanges on 10% and 20% of its
   internal edges (`anchorB.nwk`, `anchorC.nwk`), and an alignment simulated
   down the random tree (`alignment.fasta` or `alignment.faa`). The run's
   `README.md` lists the classes and their seeds.

```
python studies/benchmark-classes/build.py classes
```

The step needs dendropy and an `iqtree3` binary on the path.

## The shipped run

`results_classes/20261209T064731Z` was made before the study had a driver,
by `python scripts/generate_benchmark_classes.py` with IQ-TREE 3.0.1 for
Linux x86 64-bit, and committed in `145e5e3` (the run's name is that
commit's time). It holds no `code.txt`, `settings.json` or `run.log`.

AliSim's output depends on its version and platform. With IQ-TREE 3.1.3 on
Linux ARM 64-bit, the driver makes the same 66 trees, and 8 of the 22
alignments byte for byte; the other 14 differ in some sites. The shipped
run is kept, because the batch measurement and the halting surveys were
made on it.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Ly-Trong, N., Naser-Khdour, S., Lanfear, R., & Minh, B. Q. (2022). AliSim: a fast and versatile phylogenetic sequence simulator for the genomic era. *Molecular Biology and Evolution*, **39**(5), msac092. The simulation of each alignment.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msac092)
- Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In H. N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, 21-132. Academic Press. The model of the DNA classes.
- [:material-lock: DOI](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7)
- Le, S. Q., & Gascuel, O. (2008). An improved general amino acid replacement matrix. *Molecular Biology and Evolution*, **25**(7), 1307-1320. The model of the protein classes.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msn067)
- Sukumaran, J., & Holder, M. T. (2010). DendroPy: a Python library for phylogenetic computing. *Bioinformatics*, **26**(12), 1569-1571. The random trees and the nearest-neighbor interchanges of the anchors.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/bioinformatics/btq228)
- [:material-note-text-outline: LG](https://ryneches.github.io/hifuku/theory/literature/le2008/)
- [:material-test-tube: `tests/test_bench.py`](https://github.com/ryneches/hifuku/blob/main/tests/test_bench.py) runs the benchmark on the smallest classes.
</div>
