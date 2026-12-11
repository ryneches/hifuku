# Synthetic example

Three genes simulated on eight taxa: the inputs of the quick start, the
synthetic move-mix surveys, the browser application's synthetic example and
the benchmark's synthetic workloads. They are small enough to survey in
seconds, and they are made to give a chart with three distinct anchors.

## Steps

`build.py` runs one step, which writes `results_alignments/<UTC time>/`
with the settings it ran with (`settings.json`), the commit of the checkout
(`code.txt`) and the log of its commands (`run.log`).

1. **alignments**: `scripts/generate_test_dataset.py` with IQ-TREE AliSim:
    - a pure-birth tree on eight taxa, `T01` to `T08`, seed 42, with every
      branch 0.1 substitutions per site (`base.nwk`);
    - three source trees: the base tree (gene A), and the base tree after
      two (gene B) and four (gene C) nearest-neighbor interchanges
      (`gene{A,B,C}_src.nwk`);
    - one alignment simulated down each source tree under JC, 250 sites,
      seed 42 (`gene{A,B,C}.fasta`).

```
python studies/synthetic-2d/build.py alignments
```

The step needs dendropy and an `iqtree` binary on the path. AliSim's output
depends on its version; the run records the version that made it.
