# Plan: Elite-Archive Survey (MAP-Elites)

Status: experiment branch `coverage-driven-policy`, off `main` at `v0.19.0`.
The metadynamics engine stays on `main` as the fallback and the comparison
baseline. On success this is a minor release (`v0.20.0`); on failure the branch
is dropped and `main` is untouched.

## 1. Thesis

Hifuku is an illumination tool: it should report the best tree found in each
region of a low-dimensional chart, not sample a distribution. That is exactly
what MAP-Elites does ([Mouret and Clune
2015](docs/theory/literature/mouret2015mapelites.md)). The chart is the feature
space, the barycentric coordinate is the feature descriptor, the alignment
log-likelihood is the fitness, and the archive holds one elite tree per niche.

This replaces the metadynamics engine (bias surface, well-tempered schedule,
interest bands, move modes, and the map-fidelity gate) with a single object, the
elite archive. Exploration and convergence stop being two coupled systems and
become two readings of that one object. Rendering becomes an offline transform
of the same archive.

## 2. What led here

Prototyping on the v0.19.0 engine (recorded in the session and reproduced in
Phase 0) showed that the map-fidelity gate cannot converge on an aliased chart:
a metadynamics sampler has no stationary distribution on practical timescales,
so any windowed statistic keeps moving. The correct target for a survey is not
stability of the sampling but saturation of discovery, which is the native
MAP-Elites reading: coverage and precision over the reachable archive.

Both source papers were read before this design. MAP-Elites supplies the archive
and its metrics ([mouret2015mapelites](docs/theory/literature/mouret2015mapelites.md),
Fig. 2 pseudocode, Sec. 9.2 hierarchical, Sec. 9.4 metrics). Shepard supplies
the render-layer interpolation from the irregular archive
([shepard1968](docs/theory/literature/shepard1968.md), compact-support radius
and effective-distance barriers).

## 3. Architecture

Three pieces, one shared object.

1. **Elite archive (the object).** A map from niche to the best tree found there:
   `niche -> (tree, logL, z, provenance)`. Niches tile the 2D barycentric chart
   at a coarse-to-fine resolution. Placement rule (Mouret and Clune, Fig. 2): an
   offspring is stored if its niche is empty or if it beats the incumbent elite.
   No bias, no temperature, no acceptance ratio.

2. **Coverage-driven survey (the whole of "interest").** Batched loop: select
   occupied niches (uniform, or biased toward under-filled and frontier niches),
   copy their elite trees, apply one variation (an existing tree move), evaluate
   the offspring fitness and niche, and place it. Selection bias toward deficits
   is the only steering; it subsumes bands, modes, stagnation, and teleport.

3. **Convergence (a live reading of the archive).** Coverage is the filled
   fraction of the reachable niche set; precision is the mean elite fitness
   relative to the best known. The run halts when both stop changing (rate within
   noise), with hierarchical refinement between levels. Unreachable niches are
   excluded, never penalized (Mouret and Clune, Sec. 9.4).

4. **Render (an offline transform of the archive).** Shepard inverse-distance
   interpolation over the elite triples `(lambda1, lambda2, logL)` paints the
   display raster, with a compact support radius so pixels beyond the archive are
   blank. `z` enters as an effective-distance barrier that down-weights
   interpolation across high-residual seams. Multi-gene plots project every
   gene's elites into one frame by MDS, then Shepard-paint that frame. Rendering
   never feeds the run.

## 4. MAP-Elites mapped to Hifuku

| Mouret and Clune | Hifuku |
| - | - |
| search space (genomes `x`) | tree topology and branch lengths |
| fitness `f(x)` | alignment log-likelihood (Felsenstein) |
| feature descriptor `b(x)` | barycentric `(lambda1, lambda2)` from CBS to 3 anchors |
| variation (mutation) | NNI, SPR, branch-slide, branch-scale moves |
| archive cell / elite | niche and its best tree |
| coverage, precision | the convergence readout |
| hierarchical granularity | coarse-to-fine niche schedule |

## 5. Settled decisions

- Niches live in the 2D chart, not in a CBS or `z`-augmented metric.
- `z` is an error channel, not a coordinate. It is the magnitude of an unknown
  number of projected-out CAT(0) directions, so it is uncertainty. It rides with
  each elite and is used only in rendering and as a fidelity caveat.
- The elite is the best tree found in the niche (a max over evaluated trees).
  This is a specific stored tree with an exact logL, not a sample quantile, so it
  has no sampling-noise floor.
- Follow the vanilla Mouret and Clune loop: select, vary once, place.

## 6. What is deleted and what is kept

Deleted (on this branch, after validation in Phase D):

- the bias surface: `V`, SPH kernel particles, deposits, migration, reserve
  queue (`kernel_particle.py`, the deposit and migration paths);
- the well-tempered schedule: `delta_T`/`gamma` auto, membrane tension, warmup;
- the walker MH machinery: `kT`, the acceptance ratio, the bias term;
- the interest apparatus: elevation bands, the four modes, stagnation and
  teleport plumbing (`interest.py`, `modes.py`);
- the map-fidelity gate and its constants (`convergence2d.py`, the `GATE_*`
  group).

Kept: the anchor triangle and barycentric CV (`anchor_triangle.py`), the
Felsenstein likelihood on CPU and GPU (`pruning.py`, `gpu_pruning.py`), the tree
moves (`moves.py`, `chain_tree.py`), and the HDF5 output (re-pointed at the
archive).

Knob collapse: fitness and feature descriptor are fixed; the residual knobs are
the niche-resolution schedule, the selection bias, the batch size, and the move
mix. Everything in bucket C of the earlier analysis is gone.

## 7. Open design points (resolved during the build, flagged here)

- **Variation operator.** Vanilla one-move-per-offspring to start. The branch
  step size scales with the current niche size in the hierarchy, so it is not a
  free knob. A short local hill-climb per offspring (MAP-Elites plus local
  search) is a later option if niche elites converge too slowly.
- **Selection rule.** Start uniform over occupied niches (Mouret and Clune found
  uniform sufficient); add a coverage bias toward under-filled and frontier
  niches only if coverage saturates too slowly.
- **Reachable-set estimate.** A niche is frontier if it neighbors a filled niche.
  When the frontier stops advancing, the remaining unfilled niches are treated as
  unreachable. Confirm this is stable on the synthetic data.
- **Precision without an oracle.** With one run there is no external best, so
  precision saturation is measured as the rate of elite improvement across the
  archive falling within noise. Verify the estimator with SymPy before use.

## 8. Phases and gates

Each step follows the project ritual: say the intent and stop for the green
light; build; run the full suite; write the records (`DECISIONS.md` via
`ste-writing` strict, `CHANGELOG.md`, `CHECKPOINT.md`); commit; tag. Version
bumps are computed from `git describe`, patch per step and minor per phase. This
engine is built alongside the metadynamics engine; nothing is deleted until
Phase D passes.

Order note: Phase B (the GPU port) is an optimization for scaling, not needed to
prove or kill the approach.  It runs after Phase D.  The order is 0, A, C, D,
then B, then E.  The CPU archive validates the science first.

### Phase 0 - CPU elite archive (the reference oracle)

- **Build:** an `archive` module (niche map, placement rule, coverage and
  precision statistics) and a CPU survey loop that selects, varies with existing
  moves, evaluates with the CPU Felsenstein, and places. New entry point; leave
  `run_surface` untouched.
- **Gate:** on the committed synthetic dataset the archive fills, coverage grows
  monotonically, and the elite log-likelihood is a monotone ratchet that reaches
  the metadynamics peak. The elite surface is spatially coherent and
  seed-reproducible, and the reproducibility error tracks the out-of-plane
  residual `z`, which confirms `z` as an error channel. The correlation with the
  v0.19.0 `elevation_map` is not a gate: that reference does not self-correlate
  (the R about 4 finding), so it cannot certify a better map. Suite green.

### Phase A - Convergence from the archive

- **Build:** the auto-halt on discovery saturation.  The survey runs in batches;
  the halt reads trailing-window rates, the coverage rate (new niches per batch)
  and the precision rate (elite gain per batch as a fraction of the elite range).
  Coverage is the crisp signal; precision uses a loose threshold because
  within-niche refinement never fully stops.  A `force_full_run` override
  disables the halt.  The fringe of far, high-`z` niches is tolerated by the
  trailing window rather than excluded.
- **No new SymPy.**  The estimators are counts and finite differences, not
  algebra; the loose precision threshold is empirical, tuned on the synthetic
  data.
- **Deferred to A2:** hierarchical coarse-to-fine refinement, and a `z`-core
  reachable-set rule, if the fringe or the fixed resolution proves limiting.
- **Gate:** the survey auto-halts on the synthetic data and correctly reports
  not-converged when the effort is insufficient (a short budget or a forced full
  run); the windowed deficits decline; suite green.

### Phase B - GPU elite archive

Batch-synchronous, device-resident, block-per-worker.  Three small kernels per
batch, decided in discussion: select+walk (race-free), reduce winners (packed
atomicMax), write winners.  Worker persistence via short K-step unconditional
walks for GPU utilization and incremental Felsenstein reuse; K and the batch size
are empirical knobs.

**B1 (done, D-064):** the device archive and the placement.  The winner per niche
is a single packed `atomicMax` over `(ordered_fitness << 32) | candidate_index`,
with a sentinel slot for the incumbent.  Verified against a CPU reference and
`compute-sanitizer` clean (memcheck and racecheck).  Placement runs on a generic
float `state` buffer.

**B2 (next, the walk kernel) - design map:**
- The walk is `kstep_kernel_2d_*` with `beta=0` (free diffusion, unconditional),
  with the bias `V`, the MH acceptance, and the interest modes removed.  Reuse
  `nni/spr/branch_slide/branch_scale_device_2d`, the pattern-thread Felsenstein,
  and `_barycentric_device`.
- A restorable tree state is exactly the `_save_state_2d_device` fields:
  `parent, left_child, right_child, edge_len, ref_len_by_node_{1,2,3}` (7 per-node
  arrays) plus `A, B1, B2, B3` (4 scalars).  It flattens to `7*n_nodes + 4`
  float32 values (node indices exact; `A` loses about 1e-6, negligible on a coarse
  chart), so B1's generic float `state` buffer is exactly the flattened tree
  state and the placement is reused unchanged.
- The one subtlety: after a restore, rebuild `node_order` with
  `_rebuild_node_order_dfs_device` before Felsenstein.
- Kernel: each block selects a random key, unflattens the niche slot into its
  chain, rebuilds `node_order`, runs K unconditional moves, and flattens each
  step's tree into a `B*K` candidate buffer with its niche and logL.  The host
  driver seeds the archive from the anchors and probe trees, loops
  walk + `place_candidates`, checks convergence periodically, and returns an
  `EliteArchive`.
- **Gate:** GPU and CPU archives agree within float32 tolerance (coverage and
  per-niche elite fitness, statistically, since the RNGs differ); memcheck and
  racecheck clean over the whole loop.

### Phase C - Render layer (offline)

- **Build:** Shepard interpolation over the archive with a compact,
  density-derived radius; `z` as an effective-distance barrier; blanks beyond
  support. Multi-gene MDS projection of pooled elites into one frame, then
  Shepard.
- **Verify math with SymPy:** the Shepard weight and radius, and the MDS
  projection identity.
- **Gate:** the render reproduces the archive at the elites and is blank beyond
  support; the multi-gene unified plot is correct; no convergence dependence.

### Phase D - Validation and decision

- **Build:** run `notebooks/alisim_chart.py` on the elite engine; show the
  converged coverage curve, the elite map, the Shepard render, and a multi-gene
  MDS plot. Compare to the metadynamics baseline on `main`: elite envelope
  quality, coverage, wall-time, and knob count.
- **Decision:** keep or revert (Section 9).

### Phase E - Cleanup and release (only if Phase D keeps)

- **Build:** delete the metadynamics engine paths and their constants; update
  `constants.py`, the theory docs, the API pages, and the naming page to the
  elite-archive design.
- **Gate:** only the residual knobs remain; `mkdocs` builds; suite green;
  minor-bump tag `v0.20.0`.

## 9. Test gate summary

| Phase | Gate |
| - | - |
| 0 | CPU archive fills; elite surface spatially coherent and seed-reproducible; reproducibility error tracks `z`; best logL matches metadynamics |
| A | auto-halt on trailing-window coverage+precision; holds when effort is insufficient; deficits decline (A2 defers hierarchy and the z-core rule) |
| B | GPU == CPU archive within tol; sanitizer clean on the atomic niche update |
| C | Shepard render reproduces elites, blank beyond support; multi-gene MDS frame; SymPy for the weights |
| D | end-to-end converged survey; baseline comparison; keep-or-revert recorded |
| E | metadynamics paths removed; knobs reduced; docs build; suite green; `v0.20.0` |

## 10. Kill criteria and fallback

Abandon the elite engine and keep `main` if, after honest effort:

- tree-move variation cannot fill the reachable archive to saturation within an
  effort budget comparable to a well-tuned metadynamics run, or
- CPU and GPU archives cannot be brought to parity (the atomic niche update
  cannot be made race-free at acceptable cost), or
- the elite envelope is a visibly worse map than the metadynamics elevation on
  the baseline comparison.

Because `main` sits at `v0.19.0`, the fallback is a branch delete.

## 11. Terminology

- **Archive** - the map from niche to the best tree found there. The single
  source of truth.
- **Niche** - a chart region at the current hierarchy resolution.
- **Elite** - the best tree in a niche; its logL is the map elevation there.
- **Coverage** - filled fraction of the reachable niche set.
- **Precision** - mean elite fitness relative to the best known.
- **Reachable / frontier / unreachable** - niches reached, adjacent to reached,
  or never reached; convergence sums run over the reachable set only.
- **Render transform** - the offline Shepard interpolation (single gene) or MDS
  plus Shepard (multi-gene) that stages the archive for plotting.

## 12. Standing rules

- The source PDFs for MAP-Elites and Shepard were read for this design. Read the
  source again before composing any further math.
- Verify algebra with a SymPy script in `docs/theory/algebra/` before it enters
  code or prose.
- Use `ste-writing` strict for docstrings, commit messages, changelog entries,
  and `DECISIONS.md` entries.
- `env.lock` is sacred. float32 partials. `numba.cuda` only. Never tag a red or
  skipped suite. The CPU archive is the oracle for the GPU port.
