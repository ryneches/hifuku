# Survey Driver

One driver runs the survey for every backend. It owns the checkpoint cadence,
the halt rule and the monitor, and a backend owns the search.

The next chunk of work goes to the device before the landscape row is built and
before the monitor runs, so that host work overlaps device work. The reads,
the halt test and the key refresh come first, because the next chunk changes
the archive. The device is idle while they run.

`fit_survey` settles the shape of a survey before it starts: the cell, then the
walker count and the checkpoint cadence that the engine fits. A device engine
bounds the walker count by its memory or its bindings, then times survey
passes below the bound and keeps the smallest count within
`WALKER_PROBE_FRACTION` of the best throughput. The result is cached on disk
for each device, Hifuku version, state count and walk steps, in the folder
that `HIFUKU_CACHE_DIR` names, or else in the platform's cache folder. A
cached result also serves genes with other taxon and pattern counts, when the
size of a walker is within `WALKER_PROBE_BUCKET_OCTAVES` octaves of its own:
between two results the walker count is interpolated, and from one it is
scaled by `WALKER_PROBE_KNEE_EXPONENT`. A walker count that the caller states
is not measured.

The `halt_rule` parameter selects one of two halt rules. The driver decides the
halt for every backend, so each parameter of each rule has one meaning on every
engine.

- `"qd_score"`, the default. At each checkpoint the driver records the sum
  `S`, the count `N` and the running minimum `m` of the elite
  log-likelihoods. The survey halts when a doubling of effort multiplies the
  QD-score `S - N m` by `2**qd_tau` or less. The rule judges no checkpoint
  before `2**HALT_QD_GUARD_DOUBLINGS` times the variations of the first
  checkpoint, and none before `HALT_QD_GUARD_VARIATIONS`. The rule is in [`hifuku.halt`](halt.md). When the budget ends
  first, the driver issues a `RuntimeWarning` that gives the growth exponent
  and three projections of the cost to reach `qd_tau`. A budget with too few
  checkpoints to pass the guard gives a `RuntimeWarning` before the run.
- `"rate"`. The survey halts when the trailing window of `rate_window`
  checkpoints that `windowed_rates` measures falls to or below
  `rate_coverage_eps` and `rate_precision_eps`. A budget with fewer
  checkpoints than `rate_window` gives a `RuntimeWarning` before the run.

The [run parameters](params.md#halt-parameters) page lists the parameters of
each rule and their defaults.

Every checkpoint also records a landscape row, a move tally and its row of
`(S, N, m)`, under either rule.

::: hifuku.driver.run_survey

::: hifuku.driver.fit_survey

::: hifuku.driver.ArchiveResult

::: hifuku.driver.windowed_rates

::: hifuku.driver.survey_halted
