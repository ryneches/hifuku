# Survey IO

A survey is the self-contained HDF5 output of a run: the taxon namespace, the
shared alignment pool, and the per-chart elite archives, bundled in one file.
`SurveyPlan` describes what to run; `Survey` runs it, saves it, and reloads it,
and `frame`/`cloud` unpack the elites for downstream analysis.

::: hifuku.survey_io.SurveyPlan

::: hifuku.survey_io.ChartSpec

::: hifuku.survey_io.Survey

::: hifuku.survey_io.Chart
