# Three-gene illumination demo

**Files:** [`studies/survey-v019/`](https://github.com/ryneches/hifuku/tree/main/studies/survey-v019)
on GitHub.

Three simulated genes on twelve taxa, for the illumination notebook
(`notebooks/illumination.py`), which does not run at present.

## Pieces

- `results_trees/20260730T063953Z`: the base tree and the three trees the
  genes were simulated on, written by `notebooks/alisim.py` (seed 42; the
  base tree after 0, 2 and 4 nearest-neighbor interchanges). They were
  added in commit `67bd0bb`, whose time names the run.
- The alignments, 500 sites under JC, which `notebooks/alisim.py` simulates
  with IQ-TREE AliSim when they are missing, with the IQ-TREE logs and the
  reconstructed trees. They are generated, not shipped.

The study has no driver: the notebook is its only script, and it writes the
alignments into the folder of the shipped trees, against the rule that a
step writes a new run. That is to change when the illumination notebook is
repaired.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- The notebooks are [:material-notebook-outline: `notebooks/alisim.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/alisim.py) and [:material-notebook-outline: `notebooks/illumination.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/illumination.py).
- Ly-Trong, N., Naser-Khdour, S., Lanfear, R., & Minh, B. Q. (2022). AliSim: a fast and versatile phylogenetic sequence simulator for the genomic era. *Molecular Biology and Evolution*, **39**(5), msac092. The simulation of the alignments.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msac092)
- Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In H. N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, 21-132. Academic Press. The substitution model of the simulation.
- [:material-lock: DOI](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7)
- Sukumaran, J., & Holder, M. T. (2010). DendroPy: a Python library for phylogenetic computing. *Bioinformatics*, **26**(12), 1569-1571. The base tree and the nearest-neighbor interchanges.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/bioinformatics/btq228)
</div>
