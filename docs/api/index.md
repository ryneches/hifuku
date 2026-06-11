# API Reference

Hifuku is organized as a pipeline of composable modules. The typical call
order for a single-gene run is shown below; see the individual pages for full
signatures and behaviour.

```
TaxonTable ──► read_tree ──► embed ──► collective_variable
                │                            │
                └──► load_alignment          │
                           │                 ▼
                     log_likelihood ◄── BiasGrid / Walker / _step
                     (CPU or GPU)             │
                                         run_field
                                              │
                                        LikelihoodField
                                              │
                                        save_field / load_field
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
| [`hifuku.embedding`](embedding.md) | `TreeEmbedding`, `embed`, `masked_distance`, `collective_variable` |
| [`hifuku.moves`](moves.md) | `nni_move`, `spr_move`, `branch_scale_move`, `branch_slide_move` |
| [`hifuku.metadynamics`](metadynamics.md) | `BiasGrid`, `Trajectory`, `Walker`, `run_walkers` |
| [`hifuku.reweighting`](reweighting.md) | `tiwary_weights`, `free_energy_profile`, `concat_trajectories` |
| [`hifuku.field`](field.md) | `LikelihoodField`, `run_field`, `save_field`, `load_field` |
