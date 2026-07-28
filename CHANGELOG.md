# Changelog

All notable changes to Hifuku are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/). The project uses semantic versioning:
each completed task bumps the patch version, each completed phase bumps the minor
version. Entries describe the current behavior of the code, not its history; the record
of change is this file and the commit log, while the code and its comments always
describe only what is current.

## [Unreleased]

### Added
- Phase 8 (cartographic redesign) begun. The plan is `PLAN_CARTOGRAPHY.md`. The progress
  ledger is the "Phase 8" section of `CHECKPOINT.md`.
- Twelve prior-art references for the Phase 8 methods: adaptive mesh refinement, SPH
  particle split and merge, Shepard interpolation, basin hopping, Wang-Landau,
  Levy-flight search, and the documentation framing references.
- The Phase 8 engine constants in `constants.py`: the migration group, the reserve-queue
  constant, and the provisional interest-state group, each documented.
- A naming and terminology page (`docs/naming.md`) in the documentation navigation.
- `elevation_map` in `analysis2d`: map elevation from the measured per-sample
  log-likelihood, independent of the bias and of `delta_T`.
- `z_fidelity_map` in `analysis2d`: a per-cell aliasing indicator from the between-walker
  and within-walker variance of the out-of-plane residual `z`.
- The bias-surface migration monitor and conservative operations
  (`KernelParticleSurface.monitor`, `.merge`, `.split`), which preserve total weight and
  center of mass.
- The field-preserving migration phase (`KernelParticleSurface.migrate`), which
  equidistributes particles by resolution deficit and runs on a periodic schedule during a
  surface run.
- Reserve-queue void handling: a deposit into an empty region places a particle at the
  deposit point from a reserve of free slots, and migration refills the reserve.

### Changed
- The bias-derived `analysis2d` renderers are renamed to exploration-diagnostic names:
  `movie_frames` to `bias_frames`, `movie_frames_from_cache` to `bias_frames_from_cache`,
  and `final_free_energy` to `reweighted_coverage`. Their docstrings no longer describe
  the output as a free energy.
- The bias-surface deposit (`KernelParticleSurface.deposit`) now scatters its weight onto
  fixed particles by kernel proximity, conserving total weight, instead of relocating the
  flattest particle.
