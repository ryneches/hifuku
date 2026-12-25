# API Reference

Hifuku is organized as a pipeline of composable modules. The typical call order
for a survey is shown below; see the individual pages for full signatures and
behavior.

```
TaxonTable ──► read_tree ──► nj_tree ──► AnchorTriangle.from_anchors
                │                                   │
                └──► load_alignment                 │  (chart + branch-score/RF metric)
                           │                        ▼
                     log_likelihood ◄────── SurveyRun.execute
                     (CPU or GPU)                    │
                                              run_survey (driver)
                                                     │
                                        CpuBackend / CudaBackend
                                                     │
                                              EliteArchive
                                                     │
                        ┌────────────────────────────┴───────────────┐
                        │                                            │
           EliteArchive.surface                       split_coordinates ──► distances
                                                                     │
                                                    mds / ordinate ──► faithfulness

    chart_table ──► ChartTable.select ──► assign_genes ──► FrameworkSpec ──► Framework.build
    (before a survey)                           │
                                                └──► Batch ──► SurveyRun.prepare
```

## Modules

| Module | Key exports |
|--------|-------------|
| [`hifuku.taxa`](taxa.md) | `TaxonTable`, `AlignmentIndex` |
| [`hifuku.alignment`](alignment.md) | `Alignment`, `load_alignment` |
| [`hifuku.tree_io`](tree_io.md) | `HifukuTree`, `read_tree` |
| [`hifuku.substitution`](substitution.md) | `EigenDecomp`, `jc69`, `gtr` |
| [`hifuku.pruning`](pruning.md) | `log_likelihood` |
| [`hifuku.gpu_pruning`](gpu_pruning.md) | `log_likelihood_gpu` |
| [`hifuku.moves`](moves.md) | `nni_move`, `spr_move`, `branch_scale_move`, `branch_slide_move` |
| [`hifuku.nj`](nj.md) | `nj_tree` |
| [`hifuku.metric`](metric.md) | `BranchScoreMetric`, `TreeMetric` |
| [`hifuku.anchor_triangle`](anchor_triangle.md) | `AnchorTriangle`, `TreeMetric`, `barycentric` |
| [`hifuku.archive`](archive.md) | `run_archive`, `EliteArchive`, `locate_tree` |
| [`hifuku.gpu_walk`](gpu_walk.md) | `run_archive_gpu`, `evaluate_gpu` |
| [`hifuku.params`](params.md) | `ArchiveParams`, `GpuParams` |
| [`hifuku.backend`](backend.md) | `Backend`, `Capabilities`, `Stats`, `RunContext` |
| [`hifuku.device_backend`](backend.md#device-engines) | `DeviceBackend`, `DeviceHandle` |
| [`hifuku.walk_state`](backend.md#walk-state) | `flatten_host`, `canonical_flat`, `relabel_to`, `tree_from_state`, `device_grid` |
| [`hifuku.threads`](system.md#cpu-threads) | `set_threads`, `get_threads` |
| [`hifuku.driver`](driver.md) | `run_survey`, `fit_survey`, `ArchiveResult` |
| [`hifuku.halt`](halt.md) | `qd_halts`, `growth_exponent`, `fit_models`, `budget_message` |
| [`hifuku.monitor`](monitor.md) | `bind_monitor`, `Checkpoint` |
| [`hifuku.charts`](charts.md) | `ChartTable`, `chart_table`, `assign_genes`, `smacof` |
| [`hifuku.ordination`](ordination.md) | `split_coordinates`, `distances`, `mds`, `faithfulness` |
| [`hifuku.fidelity`](fidelity.md) | `chart_fidelity`, `measure_record`, `ChartFidelity` |
| [`hifuku.framework`](framework.md) | `FrameworkSpec`, `Framework`, `FrameworkChart` |
| [`hifuku.batch`](batch.md) | `Batch`, `WorkSpec`, `SurveyTask` |
| [`hifuku.survey_io`](survey_io.md) | `Survey`, `Run`, `SurveyRecord`, `SurveyRun`, `Ordination` |
| [`hifuku.analysis`](analysis.md) | `load`, `run_chain`, `qd_history`, `hypsometric_curve`, `explored_edge` |
| [`hifuku.precision`](precision.md) | `ASSUMPTIONS`, `UNIT_ROUNDOFF`, `gamma_bound`, `quartet_jsd_error` |
