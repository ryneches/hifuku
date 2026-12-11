# Survey schematic

**Files:** [`studies/schematic-toy/`](https://github.com/ryneches/hifuku/tree/main/studies/schematic-toy)
on GitHub.

The figure of the theory overview that follows one survey through the
quality-diversity loop (`docs/theory/figures/survey-schematic.{pdf,png}`, in
the introduction of the theory overview). The study
makes everything the figure shows, from the alignments on, so that the
figure can be made again from this folder alone.

## Steps

`build.py` runs three steps. Each writes a new folder,
`results_<step>/<UTC time>/`, with the settings it ran with
(`settings.json`), the commit of the checkout (`code.txt`) and the log of its
commands (`run.log`). Each step reads the named run of the step before it.

1. **alignments**: three genes simulated on eight taxa with IQ-TREE AliSim
   under JC, 250 sites, seed 42, by `scripts/generate_test_dataset.py`:
   gene A on a pure-birth tree, and genes B and C on that tree after two and
   four nearest-neighbor interchanges. The run holds the alignments, the
   trees that generated them and the IQ-TREE version.
2. **survey**: gene B on the chart of the three genes (JC69, w 0.5), seed 0,
   the first move mix of the move-mix study, 384 walkers and a checkpoint of
   3072 variations, stated so that the walk does not depend on the device.
   The first segment, `schematic-L1`, is two checkpoints (6,144 variations):
   its archive still holds an empty niche next to an elite and a candidate
   that beats an elite, which panels (b) to (e) show. The second,
   `schematic-L2`, continues it until the QD-score rule halts at tau 0.1,
   which panel (f) shows. The run holds one survey file, `schematic.h5`,
   which holds the alignments, and `hifuku verify` checks it.
3. **figure**: the six panels, drawn by `draw_schematic.py` from the survey
   file. `--docs` copies the figure to `docs/theory/figures/`.

```
python studies/schematic-toy/build.py all --docs
```

The survey step needs a CUDA device (`--device wgsl` runs it on WebGPU,
which walks other random numbers and draws another figure) and the figure
step needs the icon font in `assets/material-icons/` (Apache License 2.0).

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- The figure is in the [introduction of the theory overview](https://ryneches.github.io/hifuku/theory/#quality-diversity-search).
- Mouret, J.-B., & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv:1504.04909*. The loop that the figure follows: select an elite, vary it, and keep the candidate if it beats the elite of its niche.
- [:material-lock-open-variant: DOI](https://doi.org/10.48550/arXiv.1504.04909)
- Pugh, J. K., Soros, L. B., & Stanley, K. O. (2016). Quality diversity: a new frontier for evolutionary computation. *Frontiers in Robotics and AI*, **3**, 40. The QD-score, whose rule halts the second segment.
- [:material-lock-open-variant: DOI](https://doi.org/10.3389/frobt.2016.00040)
- Ly-Trong, N., Naser-Khdour, S., Lanfear, R., & Minh, B. Q. (2022). AliSim: a fast and versatile phylogenetic sequence simulator for the genomic era. *Molecular Biology and Evolution*, **39**(5), msac092. The simulation of the alignments.
- [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msac092)
- Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In H. N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, 21-132. Academic Press. The substitution model of the simulation and of the survey.
- [:material-lock: DOI](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7)
- [:material-note-text-outline: Mouret & Clune 2015](https://ryneches.github.io/hifuku/theory/literature/mouret2015mapelites/) · [:material-note-text-outline: Pugh et al. 2016](https://ryneches.github.io/hifuku/theory/literature/pugh2016quality/)
- [:material-code-tags: `run_survey`](https://ryneches.github.io/hifuku/api/driver/#hifuku.driver.run_survey) · [:material-code-tags: `qd_halts`](https://ryneches.github.io/hifuku/api/halt/#hifuku.halt.qd_halts)
</div>
