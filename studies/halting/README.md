# Halting benchmark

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
