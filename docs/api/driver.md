# Survey Driver

One driver runs the survey for every backend. It owns the checkpoint cadence,
the halt rule and the monitor, and a backend owns the search.

The next chunk of work goes to the device before the monitor runs, so host work
in a monitor overlaps device work. The map read and the tree read come first,
because the next chunk changes the archive.

The `halt_rule` parameter selects one of two halt rules. The driver decides the
halt for every backend, so each parameter of each rule has one meaning on every
engine.

- `"qd_score"`, the default. At each checkpoint the driver records the sum
  `S`, the count `N` and the running minimum `m` of the elite
  log-likelihoods. The survey halts when a doubling of effort multiplies the
  QD-score `S - N m` by `2**qd_tau` or less. The rule is in `hifuku.halt`.
  When the budget ends first, the driver issues a `RuntimeWarning` that gives
  the growth exponent and three projections of the cost to reach `qd_tau`.
- `"rate"`. The survey halts when the trailing window of `rate_window`
  checkpoints that `windowed_rates` measures falls to or below
  `rate_coverage_eps` and `rate_precision_eps`.

Every checkpoint also records a landscape row, a move tally and its row of
`(S, N, m)`, under either rule.

::: hifuku.driver.run_survey

::: hifuku.driver.ArchiveResult

::: hifuku.driver.windowed_rates

::: hifuku.driver.survey_converged
