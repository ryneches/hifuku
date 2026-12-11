# Batch effort scale

Whether the walker count M of a device survey changes its QD-score curve.
The walkers of the passes between two checkpoints draw their parents from
one snapshot of the archive, so M sets the batch of a MAP-Elites
generation. Two forms bound how a batch can change the curve: a lag, which
a long survey absorbs, and an effort scale, which multiplies the variations
to halt (derived in
`docs/theory/algebra/lim2022accelerated-soberon1993accumulation-batch-effort-scale.py`).
Section 6.4 of the theory overview states the result.

## Steps

`build.py` has two subcommands.

1. **run** surveys classes of the benchmark-classes study on the CUDA
   engine at stated walker counts, with no halt, all to the same number of
   variations, with a checkpoint every 8 passes at every M. It writes
   `results_runs/<UTC time>/`, with the commit (`code.txt`) and the settings
   (`settings.json`), and one file per class,
   `<class>/batch-effort-scale.jsonl.gz`, one line per survey: the walker
   count, the seed, the checkpoint interval, the device and commit, the
   survey time, and at every checkpoint the variations, the niche count and
   the QD-score row. A stopped run carries on with `--run <time>`; a survey
   already in the file is not run again.
2. **analyze** reads a named run and prints, per class, the throughput at
   each M, the variations to halt at tau 0.25 and 0.1, the shift in log2 v
   between the curves at M and 2M, and the same shift between seeds at one
   M.

```
python studies/batch-effort-scale/build.py run \
    --classes dna-16taxa-1000sites dna-256taxa-100sites dna-1024taxa-100sites \
    --walkers 384 192 96 48 --seeds 0 1 2 --checkpoints 2731
python studies/batch-effort-scale/build.py analyze --run 20261211T031452Z
```

## The shipped run

`results_runs/20261211T031452Z` holds 36 surveys: three classes, four
walker counts and three seeds, each to 8,389,632 variations, on the CUDA
engine on an NVIDIA GB10. It ran before the study had a driver, from commit
`3339a73` with the script of commit `c5c7359`, and its lines do not record
their device, commit or time. The run's name is the time of commit
`63af90f`, which added the files. It holds no `code.txt` or `settings.json`.
