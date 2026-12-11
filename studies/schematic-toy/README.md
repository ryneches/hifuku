# Survey schematic

The figure of the theory overview that follows one survey through the
quality-diversity loop (`docs/theory/figures/survey-schematic.{pdf,png}`,
[Section 5 of the theory overview](../../docs/theory/index.md)). The study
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
