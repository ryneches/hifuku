# Halting benchmark

**Files:** [`studies/halting/`](https://github.com/ryneches/hifuku/tree/main/studies/halting)
on GitHub.

How many variations each problem class of the benchmark needs before the
QD-score rule halts its survey, and how long that takes on a machine. The
results show how the cost of a survey grows with the taxa and the sites, and
whether a variation budget suffices.

## Steps

`build.py` runs one step.

1. **survey**: for each class of the benchmark-classes study and each seed,
   one survey with the engine's own walker count and cadence, until the
   QD-score rule halts it at tau or it reaches a cap on variations (24
   million by default) or on hours of survey time (4 by default)
   (`scripts/bench.py halting`). Each result is one file,
   `<class>/tau<tau>-seed<seed>.json`, which records how many variations the
   survey needed to halt (or the cap it reached), its survey time, the
   engine, device and commit, its walker count and checkpoint interval, and
   the history and the QD-score rows of every checkpoint, from which the
   growth exponent and the halt at any tau can be read. The run folder,
   `results_survey/<UTC time>/`, also holds the settings, the commit and the
   log, and `work/`, where an unfinished survey keeps its state between
   segments.

```
python studies/halting/build.py survey --seeds 0 1 2
python studies/halting/build.py survey --run <time>      # carry on
```

Options after the step go to `scripts/bench.py halting`; `--classes`,
`--seeds`, `--tau`, `--max-variations` and `--max-hours` are the common
ones. A run takes hours to days, and can be stopped at any time.

The results are not shipped: they are large, and they describe one machine.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- The QD-score rule and the growth exponent are in [Section 6 of the theory overview](https://ryneches.github.io/hifuku/theory/#6-stopping-rules-for-a-survey).
- Soberón M., J., & Llorente B., J. (1993). The use of species accumulation functions for the prediction of species richness. *Conservation Biology*, **7**(3), 480-488. The halt on the per-capita rate of an accumulation curve.
- [:material-lock-open-variant: DOI](https://doi.org/10.1046/j.1523-1739.1993.07030480.x)
- Colwell, R. K., & Coddington, J. A. (1994). Estimating terrestrial biodiversity through extrapolation. *Philosophical Transactions of the Royal Society of London B*, **345**, 101-118. Extrapolation of accumulation curves.
- [:material-lock-open-variant: DOI](https://doi.org/10.1098/rstb.1994.0091)
- [:material-note-text-outline: Soberón & Llorente 1993](https://ryneches.github.io/hifuku/theory/literature/soberon1993accumulation/) · [:material-note-text-outline: Colwell & Coddington 1994](https://ryneches.github.io/hifuku/theory/literature/colwell1994extrapolation/)
- The growth exponent is derived in [`docs/theory/algebra/soberon1993accumulation-growth-exponent.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/soberon1993accumulation-growth-exponent.py).
- [:material-code-tags: `hifuku.halt`](https://ryneches.github.io/hifuku/api/halt/#hifuku.halt) · [:material-code-tags: `qd_halts`](https://ryneches.github.io/hifuku/api/halt/#hifuku.halt.qd_halts)
</div>
