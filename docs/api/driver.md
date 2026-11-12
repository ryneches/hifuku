# Survey Driver

One driver runs the survey for every backend. It owns the checkpoint cadence,
the halt rule and the monitor, and a backend owns the search.

The next chunk of work goes to the device before the monitor runs, so host work
in a monitor overlaps device work. The map read and the tree read come first,
because the next chunk changes the archive.

Every backend halts on the trailing window of `rate_window` checkpoints that
`windowed_rates` measures, so `rate_window`, `rate_coverage_eps` and
`rate_precision_eps` carry one meaning on every engine. The `halt_rule`
parameter selects the halt rule: `"qd_score"`, the default, or `"rate"`.

Every checkpoint also records a landscape row and a move tally. Neither one
feeds the halt rule above. The `hifuku halt-replay` command reads these
rows from a finished survey file and scores candidate halt rules against
them, offline, so a reader can judge a candidate rule from stored data
before the rule ever runs.

::: hifuku.driver.run_survey

::: hifuku.driver.ArchiveResult

::: hifuku.driver.windowed_rates

::: hifuku.driver.survey_converged
