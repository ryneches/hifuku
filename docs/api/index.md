# API Reference

Hifuku is organized as a pipeline of composable modules. The typical call order
for a survey is shown below; see the individual pages for full signatures and
behavior.

```
TaxonTable ──► read_tree ──► nj_tree ──► AnchorTriangle.from_anchors
                │                                   │
                └──► load_alignment                 │  (chart + CBS/RF metric)
                           │                        ▼
                     log_likelihood ◄────── run_archive / run_archive_gpu
                     (CPU or GPU)                    │
                                              EliteArchive
                                                     │
                                        elevation_map / z_fidelity_map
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
| [`hifuku.metric`](metric.md) | `CBSMetric`, `compute_normalizers` |
| [`hifuku.anchor_triangle`](anchor_triangle.md) | `AnchorTriangle`, `TreeMetric`, `barycentric` |
| [`hifuku.archive`](archive.md) | `run_archive`, `EliteArchive`, `locate_tree` |
| [`hifuku.gpu_walk`](gpu_walk.md) | `run_archive_gpu`, `evaluate_gpu` |
| [`hifuku.analysis2d`](analysis2d.md) | `elevation_map`, `z_fidelity_map` |
