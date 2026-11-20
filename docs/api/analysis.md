# Survey Analysis

Functions that read survey files and analyze them. They make no assumption about
how a study is organized.

- `load` reads any mix of files, directories and glob patterns, and returns a
  dict from each file's path to its `Survey`. It assumes no naming scheme.
- `run_chain` gives the runs of one survey in order, by the sealed parent
  links and not by the text of the labels.
- `qd_history` gives the variations, the QD-score and the growth exponent of
  one survey. It reads the `(S, N, m)` rows where the record holds them, and
  otherwise the archive stored at the end of each run. A run that holds the
  records of more than one gene needs the `gene` argument.
- `hypsometric_curve` gives the elite log-likelihoods of an archive, best
  first.
- `explored_edge` gives the edge of the filled niches as Cartesian lines on
  the chart.
- `kh_scale` gives each elite of an archive its height below the archive's
  best tree, its own Kishino-Hasegawa standard error against that tree, and
  their ratio `z`. It computes one log-likelihood pass per elite on the host,
  so it needs the alignment and the model of the survey.
- `shoreline` gives, from that scale, the edge z of an archive (every
  shoreline closes at a datum at or below it), the niche that sets it, and
  the z at the survey's gate.
- `datum_range` gives, from one shoreline per gene, the cap of a study's
  datum, the genes that set it, and a default datum. `DatumRange.to_frame`
  gives one row per gene as a polars DataFrame.
- `halt_status` gives whether and where a survey record halted and, for a
  survey that did not, the projected variations to the halt.

[Datums and shorelines](../theory/datum.md) gives the reasons for the scale
and the shoreline test.

The module also exports the QD-score functions of [`hifuku.halt`](halt.md),
the coordinate functions of `hifuku.utils`, `elite_frame`, and
`elevation_map` of `hifuku.analysis2d`, so one import serves an analysis. The
functions read files and write nothing. The driver does not import this
module.

::: hifuku.analysis
