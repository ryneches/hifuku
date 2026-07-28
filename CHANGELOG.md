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
- The interest-state module (`interest.py`): adaptive equal-occupancy elevation bands
  (`ElevationBands`) and the per-walker interest state (`InterestState`) for the exploration
  kernel. The band count and steering coefficient adapt to the landscape from a whole-run
  over per-walker variance ratio, and the bands warm-start from probe trees.
- The adaptive-band constants in `constants.py`: `INTEREST_N_BANDS_MIN`,
  `INTEREST_N_BANDS_MAX`, `INTEREST_BAND_RAMP_CAP`, `INTEREST_STD_WINDOW`,
  `INTEREST_GRADIENT_EMA`, and `INTEREST_BAND_RECOMPUTE_INTERVAL`. `INTEREST_N_ELEVATION_BANDS`
  is superseded by the adaptive band count.
- The move-mode controller (`modes.py`): four modes (basin, ramble, extremum, teleport) with
  per-mode proposals and acceptance rules, and the mode-controller constants. A stagnation
  count triggers a teleport reset; the elevation quantile and the band coefficient choose the
  other three modes.
- A `warm_logL` argument to the CPU surface loop that warm-starts the elevation bands from
  probe log-likelihoods.
- The Levy heavy-tailed teleport (`moves.levy_jump_move`): a Levy-distributed count of SPR
  moves gives ergodic coverage and reconnaissance of low-likelihood wastelands. The mode
  controller teleport uses it.
- A SymPy verification of the Levy flight-length sampler
  (`docs/theory/algebra/viswanathan1999levy-flight-length.py`).

### Changed
- The bias-derived `analysis2d` renderers are renamed to exploration-diagnostic names:
  `movie_frames` to `bias_frames`, `movie_frames_from_cache` to `bias_frames_from_cache`,
  and `final_free_energy` to `reweighted_coverage`. Their docstrings no longer describe
  the output as a free energy.
- The bias-surface deposit (`KernelParticleSurface.deposit`) now scatters its weight onto
  fixed particles by kernel proximity, conserving total weight, instead of relocating the
  flattest particle.
- The CPU walker loop replaces the fixed move-type schedule with the interest-state mode
  controller: each walker selects a mode per step from its interest state and the adaptive
  bands, and the loop recomputes the bands on a periodic schedule. The probe (`probe_and_seed`)
  keeps the fixed schedule.
- `INTEREST_LEVY_ALPHA` is renamed `INTEREST_LEVY_MU` (the flight exponent of P(l) ~ l^(-mu))
  and set to 2.0, the sparse-target optimum of viswanathan1999levy. The mode controller
  teleport replaces the chained-SPR scramble with the Levy jump.
