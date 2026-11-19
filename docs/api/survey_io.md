# Survey IO

A survey file is the HDF5 output of hifuku. It holds one framework, the
coordinate system that [`hifuku.framework`](framework.md) builds, and the work
done inside it. A file can hold a framework and no runs, and a run is appended
in place.

`Survey` holds one file. It reads and writes the file and checks every seal
when it reads. `Survey.index` gives one row for each run and record. A `Run`
is one batch of work, with the provenance of the process that made it. Each
`SurveyRecord` in a run is one gene surveyed on one chart: its parameters,
its elite archive, its checkpoint history and its seal. A `BrokenLink`
reports a record whose ancestry does not hold.

`SurveyRun` runs one batch of work, a [`Batch`](batch.md) of `SurveyTask`
units, inside a framework that is already built. `Cloud` collects the elite
trees of named runs as `CloudPoint` values, and `Ordination` stores one
embedding of a cloud.

::: hifuku.survey_io.Survey

::: hifuku.survey_io.Run

::: hifuku.survey_io.SurveyRecord

::: hifuku.survey_io.BrokenLink

::: hifuku.survey_io.SurveyRun

::: hifuku.survey_io.Cloud

::: hifuku.survey_io.CloudPoint

::: hifuku.survey_io.Ordination
