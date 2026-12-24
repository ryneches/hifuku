# Quartet metric

**Files:** [`studies/quartet-metric/`](https://github.com/ryneches/hifuku/tree/main/studies/quartet-metric)
on GitHub.

A tree distance built from quartets, as an alternative to the branch-score
metric of the chart. Each quartet of taxa gets a distribution over its three
resolved types, set by the length of its central path. The squared distance
between two trees is the mean Jensen-Shannon divergence over a fixed sample
of quartets. The study measures whether this distance can place trees on a
chart and steer the walkers of a survey. It also measures how the steps of
each walk move fall into refinement within a cell, mixing between nearby
cells and exploration across the region of a gene's elites. The study is
exploratory. Its measurements and their interpretation are in
[`FINDINGS.md`](https://github.com/ryneches/hifuku/blob/main/studies/quartet-metric/FINDINGS.md).

## Steps

There is no single driver. Each step is a script that writes a new folder,
`results_<step>/<UTC time>/`, through `new_run` in `runs.py`. The folder holds
the output and `code.txt`, the commit of the checkout. `runs.py` also holds
every input path and the runs that the analysis scripts read.

The inputs are named runs of other studies:

- the survey `results_survey/20261218T181649Z-all-anchors` of
  [`ncldv-ordination`](../ncldv-ordination/README.md), 49 taxa and ten genes,
  for the trees, the charts and the elites;
- the download `results_download/20260902T054852Z` of
  [`gtdb-archaea`](../gtdb-archaea/README.md), for the archaeal presence
  pattern and the RNA polymerase alignments at 49 to 1,600 taxa.

The steps that make runs, in the order of the findings:

1. `compare_count_form.py`: the quartet distance against the branch-score
   metric on 60 elites, with a label-permuted null.
2. `compare_forms.py`: the count form, the tree-scaled form, the
   Poisson-count form and the rate term, side by side.
3. `missing_taxa.py`: shared taxa per chart against missing taxa read as
   unresolved, under random dropout and the GTDB archaeal pattern. The run
   also holds `gtdb_ar_coverage.npy`, the presence matrix of the 122 GTDB
   archaeal markers over 2,339 genomes.
4. `convergence_continuity_cost.py <part>`: one of five parts, `convergence`,
   `leafmove`, `nni`, `geometry` or `cost`. The stored run holds all five.
5. `placement_order.py`: chart placement error and move steps against the
   number of quartets, for two quartet orders.
6. `taxa_scaling.py`: how the quartet sample scales with the number of taxa,
   on GTDB RNA polymerase trees.
7. `move_steps.py`: the chart step of each walk move, on the NCLDV charts and
   on GTDB charts at 49 to 800 taxa.
8. `elite_extent.py`: the region each gene's elites fill on its chart, and
   the steps of the walk moves for each gene.
9. `radius_spr_nni.py`: the chart steps of SPR by regraft radius, and of NNI
   by predicted step.
10. `class_targeted.py`: the profiles of moves aimed at one class each. It
    runs in parallel over trees. Its settings are environment variables,
    listed in its header, and it records them in `settings.txt`.
11. `scale_denominator.py`: the tree-scaled form with the mean central length
    and with the mean total quartet length as the denominator, for several
    scale constants, and the distance to the star tree as the internal edges
    shrink.
12. `quality_null.py`: the quality of the 45 pairs of anchor trees, and its
    spread under a label-permuted null at sample sizes up to every quartet
    of the taxa, against the spread of two models.
13. `quality_floors.py`: three floors of the quality (a shuffle test for
    each pair, and the Cantelli and normal floors of the shared-taxa
    variance) on the NCLDV anchor trees at 49, 35 and 25 taxa and on GTDB
    RNA polymerase trees at 100 and 200 taxa.
14. `floor_binning.py`: the change of the library quality floor from the
    grouping of scaled lengths, against the exact floor or a finer grouping,
    and against the floors of the stored run of `quality_floors.py`.
15. `device_columns.py`: the quartet columns on the GPU. On CUDA, the
    parent walk and the postorder pass, with one or several columns for each
    thread, alone, beside the peel in one kernel, and fused into the loop of
    the peel, against a step of the branch-score walk kernel. On WGSL, a
    column dispatch, the columns fused into the peel dispatch, and the
    reduction that the placement dispatch would add. It checks every kernel
    against the host columns. It needs a CUDA device and a WebGPU adapter.
    `--quick` runs 128 taxa and N = 4096 only.
16. `end_to_end.py`: the driver of two steps, with the records of
    `studies/study.py`. `survey` surveys the ten core alignments of
    [`ncldv-markers`](../ncldv-markers/README.md) (run
    `results_core/20261211T084338Z`) with the quartet metric and the
    settings of the survey step of [`chart-fidelity`](../chart-fidelity/README.md).
    `measure` runs `measure_survey.py` on that survey and on a branch-score
    survey file of `chart-fidelity`, and writes the record fidelity, the
    measures of a mapping for the chart and the best plane, the dimension
    count and the clusters of each. The stored runs are
    `results_survey/20261223T223157Z` (6.5 minutes on CUDA on an NVIDIA
    GB10), and `results_measure/20261224T052512Z`, of the branch-score survey
    `chart-fidelity/results_survey/20261222T094751Z` (about 50 minutes on
    that machine, most of it the exact quartet distances of the largest
    archives). The survey ran from a separate worktree with `--results`, so
    its `run.log` and its `plan.toml` name the alignments by a path in that
    worktree, which was removed after the run; they are the files of this
    repository at the commit in `code.txt`. The SHA-256 digests of the two
    survey files that the stored measure run read are in its
    `settings.json` and in `FINDINGS.md`.
    `control` surveys the genes with the branch score on the charts and the
    cell of the quartet survey, and `controls` measures each survey's
    elites with the other metric and the control beside the quartet survey.
    The stored runs are `results_control/20261224T002005Z` (6 minutes on
    CUDA) and `results_controls/20261224T061518Z` (8 minutes). The control
    also ran from a separate worktree, so its `run.log` and its `plan.toml`
    name the alignments by a path in that removed worktree, as for the
    survey. The measure and controls runs also ran from a separate worktree
    with `--results`. The earlier runs `results_measure/20261223T224449Z`
    and `results_controls/20261224T002918Z` mapped the quartet elites to
    the plane with the stored anchor distances of the chart search, each on
    the taxa that its anchor pair shares, not with the anchor distances on
    the placement taxa of the gene, and their chart measures of the quartet
    survey are superseded.

```
python studies/quartet-metric/end_to_end.py survey --device cuda
python studies/quartet-metric/end_to_end.py measure --survey <time> \
    --branch-score studies/chart-fidelity/results_survey/<time>/chart_fidelity.h5
python studies/quartet-metric/end_to_end.py control --survey <time> --device cuda
python studies/quartet-metric/end_to_end.py controls --survey <time> \
    --control <time> \
    --branch-score studies/chart-fidelity/results_survey/<time>/chart_fidelity.h5
```

The analysis scripts print tables from the stored runs and write nothing:
`move_steps_split.py`, `move_mix_target.py`, `move_mix_bounded.py`,
`elite_extent_split.py`, `radius_spr_nni_split.py` and
`class_targeted_split.py`. `compare_count_form_small.py`,
`count_form_regime.py` and `check_poisson_jsd.py` are checks that print only.

```
python studies/quartet-metric/move_steps.py
NUMBA_THREADING_LAYER=workqueue D_DIV=8 PREDICTOR=changed MIX_SHRINK=1.414 \
    python studies/quartet-metric/class_targeted.py
python studies/quartet-metric/class_targeted_split.py
```

`class_targeted.py` needs `NUMBA_THREADING_LAYER=workqueue`, because the
OpenMP layer of numba stops a process that forks. The modules `quartet.py`
(the quartet columns and distributions) and `evaluate.py` (loading trees and
distance matrices) hold the shared code, and `test_quartet.py` checks the
quartet columns against path lengths.

<div class="admonition info" markdown>
<p class="admonition-title">Sources</p>

- The derivations that interpret the measurements are in [`docs/theory/algebra/`](https://github.com/ryneches/hifuku/tree/main/docs/theory/algebra), in the files whose names contain `quartet`. `FINDINGS.md` names the derivation of each finding.
- Estabrook, G. F., McMorris, F. R., & Meacham, C. A. (1985). Comparison of undirected phylogenetic trees based on subtrees of four evolutionary units. *Systematic Zoology*, **34**(2), 193. Quartets as the units of a tree comparison.
- [:material-lock-open-variant: DOI](https://doi.org/10.2307/2413326)
- Endres, D. M., & Schindelin, J. E. (2003). A new metric for probability distributions. *IEEE Transactions on Information Theory*, **49**(7), 1858-1860. The square root of the Jensen-Shannon divergence is a metric.
- [:material-lock-open-variant: DOI](https://doi.org/10.1109/TIT.2003.813506)
</div>
