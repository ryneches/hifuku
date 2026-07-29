# Surface Assembly

The `LikelihoodSurface` is the per-gene output of a two-dimensional survey:
walker samples in barycentric chart coordinates, the measured log-likelihood at
each sample, the stored coverage-mesh snapshots, and the map-fidelity trace. A
run is driven by `run_surface` and serialized to HDF5 by `save_surface`. See the
[HDF5 surface schema](../theory/hdf5_schema.md) for the on-disk layout.

::: hifuku.surface.LikelihoodSurface

::: hifuku.surface.run_surface

::: hifuku.surface.probe_and_seed

::: hifuku.surface.ProbeResult

::: hifuku.surface.save_surface

::: hifuku.surface.load_surface
