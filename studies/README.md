# Studies

**Files:** [`studies/`](https://github.com/ryneches/hifuku/tree/main/studies)
on GitHub.

Every piece of data that Hifuku ships, and every script that makes data,
belongs to a study. The organization follows the principles of Noble (2009),
*A Quick Guide to Organizing Computational Biology Projects*: someone who
does not know the project can see from the files what was done and why, and
anything can be done again.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- Noble, W. S. (2009). A quick guide to organizing computational biology projects. *PLoS Computational Biology*, **5**(7), e1000424. The principles of the layout: a README for each study, a driver that holds every path, and a dated folder for each run.
- [:material-lock-open-variant: DOI](https://doi.org/10.1371/journal.pcbi.1000424)
- [:material-note-text-outline: Noble 2009](https://ryneches.github.io/hifuku/theory/literature/noble2009organizing/)
- [:material-test-tube: `tests/test_studies.py`](https://github.com/ryneches/hifuku/blob/main/tests/test_studies.py) checks each inventory below against the repository.
</div>

## Layout

```
studies/
  README.md                  this index
  <name>/
    README.md                the question or the source, each step, and what
                             reads the results
    build.py or build.sh     the driver: a pipeline of steps, or a downloader
    <helper>.py              scripts that only this driver calls
    results_<step>/<time>/   one run of one step
```

A study is a pipeline of one or more steps, or a downloader. Its driver
holds every path, and each step writes a new folder,
`results_<step>/<time>/`, with `<time>` in UTC as `YYYYMMDDTHHMMSSZ`. A run
folder holds the step's output, the settings it ran with, the commit of the
checkout (`code.txt`) and the log of its commands. A step reads a named run,
of an earlier step of its own study or of another study, and records the
name, so a chain of results can be followed back to its source. A run is
never overwritten. A step builds its run under a temporary name and renames
it when the step is complete, so a partial run is never taken for a full
one.

There is no separate folder of input data: a simulated alignment is the
result of a simulation step, and a downloaded one of a download step, whose
README gives the source, the release and the date.

## Shipped and generated

Results are not committed, except the runs that the documentation, the
examples and the tests read. Each study below lists its pieces, and marks
each one **shipped** (in the repository) or **generated** (made by the
command given). `.gitignore` allows each shipped run by name, and
`tests/test_studies.py` checks the inventories against the repository.

A study ships data only when two conditions are true:

- The license of the data allows copies, for example CC0 or CC BY. A
  study does not ship data whose source states no license.
- The data are small: the tracked files of one study hold at most 20 MB
  (20,000,000 bytes) in all. `tests/test_studies.py` checks this limit.

A study that does not meet both conditions ships its driver and its
README, and no data. The driver downloads the data, checks them against
the checksums of the source, and makes each step from them. The README
gives the source, the release and the size of the download. Git keeps
every version of a tracked file, so each shipped run that replaces an
earlier one adds its full size to the history of the repository.

The same layout suits a study of your own genes: a folder, a driver that
holds every path, and a new dated folder for each run of each step.

## Inventory

### `synthetic-2d`

Three genes simulated on eight taxa, the inputs of the synthetic examples.
[README](synthetic-2d/README.md).

```inventory title="synthetic-2d"
build.py                             shipped
results_alignments/20261211T083210Z  shipped
```

### `ncldv-markers`

The ten *Nucleocytoviricota* marker alignments, from the authors' Zenodo
record, and their core subset on the taxa all ten share.
[README](ncldv-markers/README.md).

```inventory title="ncldv-markers"
build.py                             shipped
results_alignments/20260807T095843Z  shipped
results_core/20261211T084338Z        shipped
```

### `move-mix`

Surveys of each gene under several move mixes and seeds, in segments.
[README](move-mix/README.md).

```inventory title="move-mix"
build.sh                             shipped
resume.py                            shipped
results_survey/20261217T065140Z      shipped
results_survey/<time>                generated: DATASET=ncldv SEEDS="0 1 2 3 4" QD_TAU=0.1 studies/move-mix/build.sh
```

### `ncldv-ordination`

The ten *Nucleocytoviricota* marker genes surveyed for the ordination map.
[README](ncldv-ordination/README.md).

```inventory title="ncldv-ordination"
build.py                             shipped
results_survey/<time>-<variant>      generated: python studies/ncldv-ordination/build.py --variant all-anchors
```

### `chart-fidelity`

How faithfully the chart shows the trees of a survey of the ten
*Nucleocytoviricota* core genes. [README](chart-fidelity/README.md).

```inventory title="chart-fidelity"
build.py                             shipped
measure.py                           shipped
results_survey/<time>                generated: python studies/chart-fidelity/build.py survey
results_measure/<time>               generated: python studies/chart-fidelity/build.py measure --survey <time>
```

### `quartet-metric`

A tree distance from the Jensen-Shannon divergence of quartets, and the chart
steps of each walk move under it. [README](quartet-metric/README.md).

```inventory title="quartet-metric"
FINDINGS.md                                  shipped
runs.py                                      shipped
quartet.py                                   shipped
evaluate.py                                  shipped
test_quartet.py                              shipped
compare_count_form.py                        shipped
compare_count_form_small.py                  shipped
count_form_regime.py                         shipped
check_poisson_jsd.py                         shipped
compare_forms.py                             shipped
missing_taxa.py                              shipped
convergence_continuity_cost.py               shipped
placement_order.py                           shipped
taxa_scaling.py                              shipped
move_steps.py                                shipped
move_steps_split.py                          shipped
move_mix_target.py                           shipped
move_mix_bounded.py                          shipped
elite_extent.py                              shipped
elite_extent_split.py                        shipped
radius_spr_nni.py                            shipped
radius_spr_nni_split.py                      shipped
class_targeted.py                            shipped
class_targeted_split.py                      shipped
scale_denominator.py                         shipped
quality_null.py                              shipped
quality_floors.py                            shipped
floor_binning.py                             shipped
device_columns.py                            shipped
end_to_end.py                                shipped
draw_concept.py                              shipped
draw_zero_distance.py                        shipped
draw_interchange.py                          shipped
draw_quality_floor.py                        shipped
draw_provenance.py                           shipped
figure_style.py                              shipped
measure_survey.py                            shipped
results_survey/<time>                        generated: python studies/quartet-metric/end_to_end.py survey --device cuda
results_measure/<time>                       generated: python studies/quartet-metric/end_to_end.py measure --survey <time> --branch-score <survey file>
results_control/<time>                       generated: python studies/quartet-metric/end_to_end.py control --survey <time> --device cuda
results_controls/<time>                      generated: python studies/quartet-metric/end_to_end.py controls --survey <time> --control <time> --branch-score <survey file>
results_compare_count_form/<time>            generated: python studies/quartet-metric/compare_count_form.py
results_compare_forms/<time>                 generated: python studies/quartet-metric/compare_forms.py
results_missing_taxa/<time>                  generated: python studies/quartet-metric/missing_taxa.py
results_convergence_continuity_cost/<time>   generated: python studies/quartet-metric/convergence_continuity_cost.py <part>
results_placement_order/<time>               generated: python studies/quartet-metric/placement_order.py
results_taxa_scaling/<time>                  generated: python studies/quartet-metric/taxa_scaling.py
results_move_steps/<time>                    generated: python studies/quartet-metric/move_steps.py
results_elite_extent/<time>                  generated: python studies/quartet-metric/elite_extent.py
results_radius_spr_nni/<time>                generated: python studies/quartet-metric/radius_spr_nni.py
results_class_targeted/<time>                generated: NUMBA_THREADING_LAYER=workqueue python studies/quartet-metric/class_targeted.py
results_scale_denominator/<time>             generated: python studies/quartet-metric/scale_denominator.py
results_quality_null/<time>                  generated: python studies/quartet-metric/quality_null.py
results_quality_floors/<time>                generated: python studies/quartet-metric/quality_floors.py
results_floor_binning/<time>                 generated: python studies/quartet-metric/floor_binning.py
results_device_columns/<time>                generated: python studies/quartet-metric/device_columns.py
```

### `gtdb-archaea`

The 122 archaeal marker alignments of GTDB release 202, downloaded.
[README](gtdb-archaea/README.md).

```inventory title="gtdb-archaea"
build.sh                             shipped
results_download/<time>              generated: studies/gtdb-archaea/build.sh
```

### `gtdb-bacteria`

The 120 bacterial marker alignments of GTDB release 202, downloaded, with
one representative genome from each of the 2,927 bacterial families.
[README](gtdb-bacteria/README.md).

```inventory title="gtdb-bacteria"
build.py                             shipped
results_download/<time>              generated: python studies/gtdb-bacteria/build.py download
results_families/<time>              generated: python studies/gtdb-bacteria/build.py families --download <time>
```

### `gtdb-rnapol`

The nine archaeal RNA polymerase markers on one chart.
[README](gtdb-rnapol/README.md).

```inventory title="gtdb-rnapol"
build.sh                             shipped
results_survey/<time>                generated: GTDB_RUN=<time> studies/gtdb-rnapol/build.sh
```

### `hemimastigophora`

The 351 per-gene protein alignments over 104 eukaryotes of the
Hemimastigophora phylogenomic data set, downloaded, screened for errors and
trimmed, with tables of the taxon codes, of the genes and of the errata,
and archives of 15 groups of genes to drop on the browser page.
[README](hemimastigophora/README.md).

```inventory title="hemimastigophora"
build.py                             shipped
taxa.tsv                             shipped
errata.tsv                           shipped
groups.tsv                           shipped
results_alignments/<time>            generated: python studies/hemimastigophora/build.py alignments
results_screen/20261229T080240Z      shipped
results_screen/<time>                generated: python studies/hemimastigophora/build.py screen --alignments <time>
results_trimmed/20261229T080246Z     shipped
results_trimmed/<time>               generated: python studies/hemimastigophora/build.py trimmed --alignments <time>
results_genes/20261229T080355Z       shipped
results_genes/<time>                 generated: python studies/hemimastigophora/build.py genes --supplement <evy014_supp.zip>
results_species/20261229T080357Z     shipped
results_species/<time>               generated: python studies/hemimastigophora/build.py species
results_groups/20261229T191616Z      shipped
results_groups/<time>                generated: python studies/hemimastigophora/build.py groups --trimmed <time>
```

### `single-gene-benchmark`

Five data sets of per-gene alignments from a benchmark of phylogenomic
programs, downloaded: yeasts, Caryophyllales, insects, birds and annelids,
4,771 genes in all, with a screen of their sizes and of the taxa that pairs
of genes share. [README](single-gene-benchmark/README.md).

```inventory title="single-gene-benchmark"
build.py                             shipped
results_download/<time>              generated: python studies/single-gene-benchmark/build.py download
results_extract/<time>               generated: python studies/single-gene-benchmark/build.py extract --download <time>
results_screen/20261229T191745Z      shipped
results_screen/<time>                generated: python studies/single-gene-benchmark/build.py screen --extract <time>
```

### `benchmark-classes`

The 22 simulated problem classes of the benchmark.
[README](benchmark-classes/README.md).

```inventory title="benchmark-classes"
build.py                             shipped
results_classes/20261209T064731Z     shipped
```

### `batch-effort-scale`

Whether the walker count changes the QD-score curve.
[README](batch-effort-scale/README.md).

```inventory title="batch-effort-scale"
build.py                             shipped
results_runs/20261211T031452Z        shipped
```

### `halting`

The variations and the time each problem class needs to halt.
[README](halting/README.md).

```inventory title="halting"
build.py                             shipped
results_survey/<time>                generated: python studies/halting/build.py survey
```

### `survey-v019`

Three simulated genes for the illumination notebook, which does not run at
present. [README](survey-v019/README.md).

```inventory title="survey-v019"
results_trees/20260730T063953Z       shipped
results_trees/<time>/*.fa            generated: run notebooks/alisim.py
```

### `test-fixtures`

The inputs of the test suite. [README](test-fixtures/README.md).

```inventory title="test-fixtures"
build.sh                             shipped
results_fixtures/20261206T123506Z    shipped
```

### `schematic-toy`

The survey schematic of the theory overview, from simulated alignments to
the figure. [README](schematic-toy/README.md).

```inventory title="schematic-toy"
build.py                             shipped
draw_schematic.py                    shipped
assets/material-icons/               shipped
results_alignments/20261211T082214Z  shipped
results_survey/20261217T065127Z      shipped
results_figure/20261217T065137Z      shipped
```
