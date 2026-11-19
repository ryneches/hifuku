# Batch

A batch is the work done inside one [framework](framework.md): which genes are
surveyed on which charts, with which run parameters. The framework decides
where the charts are, and the batch decides what is looked for and how hard.
A batch and its framework are two files, or one file with the framework
written inline, and one parser reads both. A batch that names its framework
by path can run beside other batches on the same coordinates.

`Batch` holds the work. `Batch.resolve_framework` reads the framework the
batch names, `Batch.validate` checks that every unit of work names a chart and
genes that exist, and `Batch.tasks` gives one `SurveyTask` per gene per chart.
A `WorkSpec` names the genes to survey on one chart. A gene need not be an
anchor of the chart it is surveyed on.

A `SurveyTask` is the unit of work: one gene on one chart. `SurveyTask.key`
is the content digest of the unit, and `SurveyTask.continues` is true when the
task continues an illumination that a survey file already records.
[`SurveyRun`](survey_io.md) runs the tasks of a batch.

::: hifuku.batch.Batch

::: hifuku.batch.WorkSpec

::: hifuku.batch.SurveyTask
