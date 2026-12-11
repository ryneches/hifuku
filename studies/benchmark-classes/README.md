# Benchmark problem classes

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
