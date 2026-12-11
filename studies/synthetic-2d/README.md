# Synthetic example

**Files:** [`studies/synthetic-2d/`](https://github.com/ryneches/hifuku/tree/main/studies/synthetic-2d)
on GitHub.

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

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Ly-Trong, N., Naser-Khdour, S., Lanfear, R., & Minh, B. Q. (2022). AliSim: a fast and versatile phylogenetic sequence simulator for the genomic era. *Molecular Biology and Evolution*, **39**(5), msac092. The simulation of each alignment.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msac092)
- Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In H. N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, 21-132. Academic Press. The substitution model of the simulation.
- [:material-lock: DOI](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7)
- Sukumaran, J., & Holder, M. T. (2010). DendroPy: a Python library for phylogenetic computing. *Bioinformatics*, **26**(12), 1569-1571. The pure-birth tree and the nearest-neighbor interchanges.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/bioinformatics/btq228)
</div>
