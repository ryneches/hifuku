# Framework

A framework is the coordinate system a survey runs inside: the taxon
namespace, each alignment with its neighbor-joining tree, the charts with
their anchors and geometry, and the settings that fix the coordinates. The
substitution model, the metric weight and the occupancy floor decide where the
charts are, so they belong to the framework. The niche size and the origin
decide how one run bins a chart, so they belong to the run.

`FrameworkSpec` is the recipe. It is small enough to write by hand, and it
reads from and writes to TOML. `Framework.build` turns the recipe into a
`Framework`, at the cost of one neighbor-joining pass per alignment, so a batch
of work is given the built form. Each chart of a framework is a
`FrameworkChart`: three anchor labels and the triangle they embed.

`Framework.digest` identifies a framework. Two surveys with the same digest
project into one coordinate system. `explain_mismatch` says how two frameworks
differ when their digests do not match. A [`Batch`](batch.md) names the work
done inside a framework, and a [survey file](survey_io.md) holds the framework
together with that work.

::: hifuku.framework.FrameworkSpec

::: hifuku.framework.Framework

::: hifuku.framework.FrameworkChart

::: hifuku.framework.explain_mismatch

::: hifuku.framework.chart_label
