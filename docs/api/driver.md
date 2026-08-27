# Survey Driver

One driver runs the survey for every backend. It owns the checkpoint cadence,
the halt rule and the monitor, and a backend owns the search.

The next chunk of work goes to the device before the monitor runs, so host work
in a monitor overlaps device work. The map read and the tree read come first,
because the next chunk changes the archive.

Every backend halts on the trailing window of `gate_window` checkpoints that
`windowed_rates` measures, so `gate_window`, `coverage_eps` and `precision_eps`
carry one meaning on every engine.

::: hifuku.driver.run_survey

::: hifuku.driver.ArchiveResult

::: hifuku.driver.windowed_rates

::: hifuku.driver.survey_converged
