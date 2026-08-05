# Metadynamics path: removal notes

The metadynamics surface engine is superseded by the elite-archive survey.  This
file records the metadynamics-path code that a later survey should remove.  It is
a running list, not a plan; add to it whenever work touches that path.  Keep
these notes here, not in code comments or docstrings.

The two engines share the taxon namespace, the anchor triangle, the CBS/RF
metric, and the chart geometry.  Removal must keep those shared parts and drop
only the metadynamics-specific walk, bias, and mode machinery.

## Modules that are metadynamics-only

- `src/hifuku/gpu_surface.py` - device metadynamics kernels `kstep_kernel_2d_dna`
  and `kstep_kernel_2d_aa`, plus `deposit_scatter_2d` and the interest/mode
  device functions.
- `src/hifuku/gpu_metadynamics.py` - device primitives for the metadynamics walk.
- `src/hifuku/surface.py` `_run_surface_gpu` and `_run_surface_cpu` - the
  metadynamics drivers (well-tempered bias, Metropolis acceptance, move modes,
  probe phase, interest bands).  `run_surface` dispatches to them.
- `src/hifuku/interest.py`, `src/hifuku/modes.py`, `src/hifuku/kernel_particle.py`,
  `src/hifuku/convergence2d.py` (map-fidelity gate) - consumed by the surface
  engine.  Confirm each is unused by the archive engine before removal.

## Normalized-metric work added to the metadynamics path (2026-08)

The normalized branch-score metric (`d^2 = (1-w) CBS^2/C_ref + w RF/R_ref`) was
wired into the metadynamics GPU kernels for chart consistency with the archive
engine.  When the metadynamics path is removed, remove with it:

- `src/hifuku/gpu_surface.py`
  - the `metric_w, metric_c_ref, metric_r_ref` parameters on both
    `kstep_kernel_2d_dna` and `kstep_kernel_2d_aa`.
  - the `shared_counts_device` / `normalized_s_sq_device` calls at the four
    `s_i^2` sites (current and proposal positions in each kernel).
  - the `from hifuku.metric import normalized_s_sq_device, shared_counts_device`
    import.
- `src/hifuku/surface.py`
  - the `metric_w / metric_c_ref / metric_r_ref` extraction from
    `triangle.tree_metric` in `_run_surface_gpu`.
  - the three scalars passed at both `kstep_fn` launch sites.
  - the `_run_probe` and `_run_surface_cpu` metric fallback now reads
    `triangle.tree_metric` (the chart's own metric) instead of a raw
    `CBSMetric()`.  The `metric` override parameter on these drivers is a
    chart-metric bypass; remove it with the path.

The GPU surface kernels were also switched from raw `A[m]` to the root-merged
`A_c` at the four `s_i^2` sites, so their CBS basis matches the unrooted metric.
The prior rooted `A[m]` form was part of the flawed rooted metric.

The shared device helpers `shared_counts_device`, `normalized_s_sq_device`,
and `ref_contains_device` in `src/hifuku/metric/device.py` are also used by the
archive engine (`gpu_walk.py`) and must stay.
