# Hifuku Phase 8: Cartographic Redesign - Implementation Plan

This plan supersedes the *interpretation* of the 2D CV machinery built in Phase 7
(`PLAN_2D_CV.md`), not its foundations. The anchors, the chart, barycentric
coordinates, the CBS metric, and the HDF5 schema stay. What changes is what the tool
*produces* and how its engine *behaves*. Phase 7 is frozen except where a step here
names a file to modify.

Read Sections 1 to 4 once to orient. Re-read Section 3 (Standing Rules) and the Section
4 subsections a step cites every time you start that step, cold.

---

## 1. What we are building (scope)

**The north star.** Hifuku draws navigational maps of gene likelihood landscapes in a
shared 2D chart. It is a **survey, not an optimizer**. A good map shows the important
features (the shoreline of the reasonably-likely region, the major basins and ridges,
the relative heights of extrema) and is allowed to distort or omit the rest, exactly as
a paper map does. We do not chase quantitative precision; we chase an informative,
interpretable, representative depiction.

**The one structural idea** that reorganizes everything: **elevation is read from
directly-computed alignment likelihood, not from the metadynamics bias.** The likelihood
of any tree is exact and cheap to compute; it never passes through the sampler. This
splits the machine into three clean roles:

- **The travel plan** (metadynamics + SPH bias): decides *which* trees to survey. Judged
  only on coverage. This is the bias field's whole job now.
- **The altimeter** (Felsenstein likelihood): the exact elevation reading at every
  surveyed tree. Independent of the sampler.
- **The map**: altimeter readings rendered over the shared chart.

**What Phase 8 changes, relative to Phase 7:**

1. Map elevation comes from measured `logL`, not from the bias `V`. (`analysis2d.py`
   rewrite.)
2. The bias `V` and everything derived from it are **exploration diagnostics**, renamed
   and re-described as such, never called "likelihood" or "free energy" in anything a
   biologist reads.
3. The SPH bias surface becomes a **field-preserving adaptive mesh** (deposits scatter
   onto fixed particles; migration is conservative split/merge; a reserve queue absorbs
   deposits into the void).
4. Exploration becomes a **single-population interest-state kernel** (an acquisition-
   driven active survey with heavy-tailed jumps), replacing well-tempered-only steering.
5. Convergence becomes a **map-fidelity gate** (feature stability), replacing the metric
   `dF`-at-deepest-well gate.

**Out of scope / parked (do not implement in Phase 8):**

- **Commensurable likelihood units across genes.** This is a phylogenetics/statistics
  question about how conditional likelihoods are computed (consistent model, branch-
  length, rate, and taxon-sampling protocol), entirely independent of SPH/metadynamics.
  The demo genes are already commensurate (same JC model, same 500 sites, same taxa), so
  the demo carries Phase 8. See Section 4.2 for the scoped placeholder; build nothing.
- Multi-triplet and N-gene stitching (Phase 7 forward contracts still hold).
- The vertical datum and sea level are a **render-time** step (an offset and a
  threshold), not engine work. See Section 4.1.

**Frozen (keep, do not modify unless a step names the file):** `anchor_triangle.py`,
`nj.py`, the barycentric solve, the CBS metric, the HDF5 v7 schema core, and everything
the Phase 7 standing rules froze (the entire 1D path).

---

## 2. How to use this plan (the step ritual)

The plan is organized into **phases**; each phase ends at a **green test gate**. Within a
phase are **steps**. Work one step at a time, in order. **Each step is sized to fit a
single context window with headroom for a redirection**, including its tests, changelog
entry, and commit. After each step you **free context and start the next one cold**.

**At the start of every step, before writing any code, post a short summary:**

1. **Goal** - one sentence, in your own words.
2. **Files** - which files you will create or modify.
3. **Reuse** - which existing modules/functions you will call, not reimplement.
4. **Assumptions and decisions** - anything you are inferring (a formula, an interface,
   a threshold). State it so the user can correct it.
5. **How you will check it** - the oracle or assertions.

Then **stop and wait for the green light.** Post the summary and yield to the user, giving
them a chance to correct, clarify, or ask questions. **Do not write any code until the user
confirms.** If they ask a question or request a change, answer or revise, then re-post the
adjusted summary and wait again. Only an explicit go-ahead releases you to build. The
summary is a checkpoint for agreement, not a notice of intent to proceed.

**At the end of every step:**

1. Run the step's tests. All must pass. Never leave the suite red or skipped where a CPU
   test could run.
2. Append a `D-xxx` entry to `DECISIONS.md` (next available number) recording what you
   decided and why.
3. Add a `CHANGELOG.md` entry under the current `Unreleased` heading describing the
   change in present tense (what the code now does), not its history.
4. Update the Phase 8 ledger in `CHECKPOINT.md` (format below): set this step to
   `done D-<n>`, advance `current`/`next`/`last green`, list files touched and test count.
5. Commit. Use a message that describes the current state of the code.
6. **Tag.** On the green suite, bump the **patch** version by `0.0.1` from the latest
   existing tag and create the new tag. Never hard-code a version number; always compute
   the next tag by bumping the latest one (`git describe --tags --abbrev=0`). Never tag a
   red or skipped suite.
7. **Summarize on completion.** Post a short closing summary: what you built, what the
   tests showed, any decision recorded, and the next step ID. This mirrors the "Say first"
   summary and is the record that the step closed cleanly.
8. **Free context.** Each step is a fresh start; do not carry the previous step's working
   memory forward. Request a reset and resume from `CHECKPOINT.md`. Do not rely on
   auto-compaction.

**Tagging scheme.** Tasks and phases advance the version by relative bumps, never absolute
numbers. Each completed **step** bumps the **patch** (`0.0.1`). Each completed **phase**,
at its green gate, bumps the **minor** (`0.1.0`, patch resets to `0` per semver). The final
step of a phase and the phase gate are the same commit; apply one minor bump there, not a
patch bump and then a minor bump. Tag only on a green, unskipped suite (Standing Rules).

**Trust git for the current version, never memory.** Always read the latest tag from
`git describe --tags --abbrev=0` and bump that. Do not trust a version number you
remember, that this plan mentions, or that a stale listing (for example a lexically
sorted `git tag`) suggests. Git is the source of truth for where the version is, just as
`CHECKPOINT.md` is for where the work is.

**Hierarchical context, re-read fresh each step.** Because context collapse is assumed,
never rely on remembering earlier steps. At the start of each step, put three levels of
context back in front of you, in this order:

- **Project level:** Section 1 (north star, the three roles), Section 3 (Standing Rules).
- **Phase level:** the phase's "Goal of the phase" block and the Section 4 subsections it
  cites.
- **Task level:** the step's own Goal/Read/Build/Check, and the source files it names.

If you cannot state the project's north star, the current phase's goal, and the current
step's goal in one sentence each from fresh context, stop and re-read before coding.

### Wayfinding and cold-start resume (read this first after any context loss)

The durable record on disk is the truth; your memory is not. Position is tracked by:

- **The backbone** (Section 6): the ordered list of step IDs. Step IDs never change.
- **`CHECKPOINT.md`**: the single source of truth for *where you are* (Phase 8 ledger).
- **`DECISIONS.md`**: the append-only record of *what was decided and why* (`D-xxx`,
  continuing the existing sequence from Phase 7).
- **`CHANGELOG.md`**: the human-facing record of *what changed*.

**Source-of-truth precedence.** When these disagree, trust: the code and a green test
suite first, then `CHECKPOINT.md`, then anything you remember. After a reset, never trust
remembered progress over a test run.

**Cold-start procedure (run at the start of every session and after any reset):**

1. Read `CHECKPOINT.md`: find `current step` and the ledger.
2. Read the tail of `DECISIONS.md` and the `Unreleased` section of `CHANGELOG.md`.
3. Locate the current step ID in the backbone and Section 6; re-read that step, plus the
   three context levels above.
4. **Verify, do not trust.** Run the suite. Confirm the last step marked done is green. If
   it is red or its artifact is missing, the mark is stale: fix the ledger and finish that
   step first.
5. If the code disagrees with the ledger, believe the code, and update `CHECKPOINT.md`.
6. Resume the current step's ritual.

**Phase 8 progress ledger (keep current in `CHECKPOINT.md`):**

```
Phase 8 (cartographic redesign) progress
current step: <ID>
next step:    <ID>
last green:   <ID> @ <commit>

steps:
  0.1 todo  0.2 todo  0.3 todo
  A1 todo  A2 todo  A3 todo
  B1 todo  B2 todo  B3 todo  B4 todo
  C1 todo  C2 todo  C3 todo
  D1 todo
  E1 todo  E2 todo  E3 todo  E4 todo
  F1 todo  F2 todo  F3 todo  F4 todo

detours:
  - <short title> under <step ID>: open | resolved D-<n> | deferred
```

Status values: `todo`, `in-progress`, `done D-<n>`, `blocked <reason>`.

**Deviations and side-quests.** When an unplanned task appears, do not renumber or abandon
the backbone. Log it under `detours` attached to the current step ID. Resolve it, or
explicitly defer it (out-of-scope items go to Section 4.13, not the ledger). Record a
`D-xxx` if it changes a decision. A step is complete only when its own Gate passes; a
side-quest never counts as completing the step it interrupted.

**The backbone (ordered; phase gates in brackets):**

```
Phase 0:  0.1  0.2  0.3                 [GATE: constants + refs + glossary green]
Phase A:  A1  A2  A3                    [GATE: map renders elevation from logL; z-fidelity green]
Phase B:  B1  B2  B3  B4                [GATE: field-preserving AMR; conservation invariants green]
Phase C:  C1  C2  C3                    [GATE: interest-state kernel; coverage + ergodicity green]
Phase D:  D1                            [GATE: map-fidelity gate green; metric gate retired]
Phase E:  E1  E2  E3  E4                [GATE: GPU == CPU within tol; sanitizer clean]
Phase F:  F1  F2  F3  F4                [GATE: real-data smoke; docs; suite green; minor-bump tag]
```

---

## 3. Standing rules (re-read every session)

From `CONSTRAINTS.md`, `CLAUDE.md`, and project memory. These override any default
behavior.

- **American English** in all code, comments, docstrings, docs (optimize, normalize,
  initialize, behavior, center).
- **No em-dashes** in prose you write. Use a comma, semicolon, or colon. A spaced hyphen
  as a name-description separator in lists is fine.
- **Documentation describes current behavior, never history.** Comments, docstrings, and
  docs say what the code *does*, never what it used to do or what it replaced. No
  "previously", "changed from", "now uses instead of". Records of change belong only in
  `CHANGELOG.md` and the commit history; the code is always current. This is a hard rule;
  re-read it before every edit.
- **float32 partials + per-node rescaling**; never float64 partials. Accumulate log-scale
  and final reductions in float64.
- **numba.cuda only** for GPU. No cupy, pycuda, or other backend.
- **`env.lock` is sacred.** Never upgrade or regenerate it. If an import fails, stop and
  report; do not pip-install a fix.
- **All tuning constants live in `constants.py`**, never inline in the using module.
- **Never invent a citation.** Cite with existing keys from `references/refs.bib`. If a
  needed key is missing, stop and ask the human to add its DOI to `scripts/build_refs.sh`;
  do not edit `refs.bib` by hand.
- **Prior art is queried via graphify only.** Never grep, cat, or whole-file-read
  `prior_art/`.
- **Never use "post-hoc"**; use "offline", "from stored trees", or "downstream".
- **Test before tag.** A phase is complete only when its tests pass. Never tag with a red
  or skipped suite.
- **The 1D path is frozen** (`field.py`, `metadynamics.py`, 1D CLI, `convergence.py`
  existing functions, `notebooks/hifuku_validation.py`). Add new functions; do not modify.
- **Consult the literature before composing math.** Read the source PDF in
  `docs/theory/literature/` before writing any mathematical concept into code or prose;
  do not rely on memory.
- **Verify algebra with SymPy.** Assume your derivation may be wrong. Before committing
  math, test it with a SymPy script in `docs/theory/algebra/`, named by the source bibtex
  key(s) plus a short concept name (for example `berger1989amr-mesh.py`).
- **Controlled writing (disciplined output).** Every artifact you write, docstrings, code
  comments, published docs, commit messages, changelog entries, and `DECISIONS.md`
  entries, uses plain technical prose for an academic audience: no buzzwords, and no
  metaphor unless it is standard in phylogenetics or in metadynamics and numerical
  methods. Apply the `ste-writing` skill in strict mode to docstrings, commit messages,
  changelog entries, and decisions. This plan uses cartographic metaphors (elevation,
  shoreline, sea level, and so on) as internal communication aids only; translate them to
  precise technical terms in anything you emit.
- **No construction-scaffolding names in finished code.** Prefer functional names. Phase
  numbers and step IDs (for example `phase8`, `Step B2`) may be used temporarily as
  wayfinding while a phase is in progress, but Step F1 removes them from all code,
  comments, docstrings, and filenames before the final tag. Phase and step IDs belong
  permanently only in this plan, `CHECKPOINT.md`, and `DECISIONS.md`.

**Naming discipline (this project is interdisciplinary; readers come from phylogenetics
and from metadynamics/numerical methods).** Write biologist-first, with on-ramps for the
other camp. See Section 4.4 for the full convention. The load-bearing rules:

- **Never call a bias-derived quantity "likelihood" or "free energy" in user-facing
  text.** Elevation is likelihood; `V` and its derivatives are the *exploration record*
  (coverage, bias fill, deposit history). A biologist reads "likelihood" as
  P(alignment | tree); do not overload it.
- **Two on-ramp sidebars must appear wherever the method is explained:** (a) for
  metadynamics readers, the bias is scaffolding for exploration, not the deliverable,
  because we compute the exact likelihood directly; (b) for phylogenetic-MCMC readers, the
  walkers survey and do not estimate a posterior, so there is deliberately no detailed
  balance.
- Keep the Phase 7 traps: **splits not clades**; **metric saturation not substitution
  saturation**; **qualify every "kernel"** (CUDA kernel, SPH smoothing kernel, KDE
  kernel); **chart not space**.

**Coupled-dynamics discipline.** The chains (in tree space) and the SPH particles (in the
chart) are two coupled stochastic systems. Any argument about the bias must state which
coupling direction it invokes (chains deposit onto particles; particles steer chains).
Protect timescale separation: the bias evolves slowly relative to chain mixing. The
conservation law (Section 4.7) is what keeps migration invisible to the chains; never
reason about the bias as a static map when it is a dynamical participant.

---

## 4. Design decisions digest (self-contained)

This is the load-bearing content. Each phase cites the relevant subsection. If you have
the design memories, cross-check; if you do not, this section is authoritative.

### 4.0 The cartographic frame

Hifuku maps likelihood landscapes, projected from CAT(0) tree space into a shared 2D
chart, for navigation. Distortion and omission are inherent to any projection and are
acceptable; a better map includes the important features, omits the irrelevant, and
expresses relationships. The three roles (Section 1) are absolute: **the sampler chooses
where to look; the likelihood is the elevation; the map is elevation over the chart.** No
scientific quantity is ever reconstructed from the bias.

### 4.1 Elevation from measured likelihood (rendering)

For each surveyed tree we already have the exact `logL` (stored per sample). The map's
altitude at a chart cell is a summary of the `logL` values of trees that projected there.

- **Cell elevation:** a high quantile of `logL` among samples in the cell (robust to one
  lucky tree under sparse coverage), or the strict max (summit map). Default: a high
  quantile; the exact quantile is a render parameter. This is the one render choice that
  affects how coarsely-surveyed wastelands look.
- **The datum (sea level) is a render step.** It is an additive offset (where zero sits)
  and a threshold contour (the shoreline). Applied at display time on the finished
  elevation field. It has no bearing on the engine.
- **Never render elevation from `V`.** The current `analysis2d.movie_frames` /
  `final_free_energy` compute `F` from the bias; those become diagnostics of the
  exploration record (renamed, Section 4.4), and the elevation map is rebuilt from
  `logL`.

### 4.2 Commensurable likelihood units (PARKED - build nothing)

Raw `logL` is not comparable across genes: alignment length and per-gene rate are additive
and multiplicative contaminants (in the demo, summits differ by ~94 nats at equal length).
Making genes commensurate is a phylogenetics/statistics question about the `logL`
*evaluation function*: a single consistent conditional-likelihood protocol across genes
(consistent model treatment; consistent handling of branch lengths, rate heterogeneity,
model parameters; a consistent stance on differing alignment length and taxon sampling).
It is orthogonal to everything else in this plan. **The demo is already commensurate, so
Phase 8 builds none of this.** This subsection is a scoped placeholder only.

### 4.3 The out-of-plane residual as a fidelity measure

Two very different trees can project to the same chart point (the projection is
many-to-one; `z`, the out-of-plane residual, measures the lost dimension). That folding
can masquerade as ruggedness in the 2D map. Distinguish real ruggedness from projection
aliasing with a **variance partition of `z`** within a cell:

```
Var(z | cell) = Var_between-walkers( mean z per walker )   [folding / aliasing]
              + E[ Var_within-walker( z along path ) ]      [genuine out-of-plane roughness]
```

- High between-walker, low within-walker: distinct smooth sheets stacked at one chart
  point (aliasing). Use step-to-step increments (mean |Δz| along a walker's path segment)
  for the within-walker term; it measures path smoothness better than a plain std.
- The rigorous variant regresses `logL` on `z` within the cell: `logL` variance that rides
  with `z` is folding; `logL` variance at roughly constant `z` is real relief.
- **Measure/render only.** `z` is a scalar magnitude, an intentionally cheap partial probe
  of a high-dimensional orthogonal complement. Use it to flag or hatch aliased cells, or to
  de-alias by rendering a cell's elevation from its low-`z` samples. "Unit area" is a
  rendering resolution choice.

### 4.4 The bias V is an exploration diagnostic (naming)

`V` and everything from it are the exploration record, not output. Rename accordingly
(coverage, bias fill, deposit history). Follow the biologist-first-with-sidebars
convention (Section 3). The two emphasis-inversion sidebars are mandatory wherever the
method is documented, because each defuses an expert's expectation: metadynamics readers
expect to reconstruct the answer from `V` (we do not); phylogenetic-MCMC readers expect
reversibility (we deliberately drop it).

### 4.5 SPH as the bias accumulation surface (not a sampler)

The bias field lives in the chart and is represented by SPH kernel particles:
`V(x) = sum_p w_p W(||x - c_p|| / h)`. SPH is a *representation*, not the sampler: because
the projection is non-invertible, a chart point has no single likelihood, so a fluid in
the chart cannot feel the landscape. The requirements the representation must meet:

- **Unbounded domain.** Any float pair returns a valid `V` (~0 far from all particles).
  We cannot know the search range a priori, so no snapped grid.
- **Finite fixed element count** for the GPU (a flat array of `N` particles).
- **Cheap reallocation** from low-information to high-information regions.

Meshfree (SPH) satisfies all three; tensor-product NURBS surfaces are grid- and
patch-bound and fail the first two. Accuracy requirements are *relaxed* because `V` is a
moving part in the engine, not stored output; it needs to play nice in the machine, not be
metrically exact.

### 4.6 Deposits scatter onto fixed particles

A deposit and a migration are separate operations; conflating them (a particle moving
toward a deposit while gaining weight) drags bias and is forbidden. A chain depositing
magnitude `D` at `x_dep` adds to each particle `p` a share

```
Δw_p = D * W(||x_dep - c_p|| / h) / sum_q W(||x_dep - c_q|| / h)
```

The closest particle gets the most; the shares sum to one, so the field integral grows by
exactly `D`; **no particle moves.** This is the particle-in-cell scatter / partition-of-
unity assignment.

### 4.7 Field-preserving migration (the conservation law)

Migration changes *resolution*, never field magnitude. The represented field `V(x)` is the
physical object; particles are basis functions; moving them is a change of basis that must
leave `V` invariant. This is adaptive mesh refinement.

- **Monitor (information density) `M_p`:** `|∇V|` plus a small curvature term. The gradient
  is robust from sparse particles and flags feature edges (where steering happens); the
  small curvature term recovers crests, where the gradient vanishes. `|∇V|` alone would
  miss peaks; curvature alone is noisy. The blend is the one real tunable.
- **Equidistribution via a resolution deficit.** The target is particle density
  proportional to `M`. A pure "reclaim lowest-`M`, insert highest-`M`" rule fails: migration
  is field-preserving, so `M` never changes, and every reclaim keeps feeding the single
  highest-`M` point until all particles pile there. Balance `M` against local density
  instead. The per-particle resolution deficit is `M_p / (1 + crowd_p)`, where `crowd_p` is
  the number of other particles within `h`. A high deficit is an under-resolved feature.
- **Migrate into the worst deficit, with a threshold.** One migration phase moves particles
  into the highest-deficit region. Each move reclaims the lowest-deficit particle (merged
  into a neighbor, freeing a slot) and splits the highest-deficit particle into that slot.
  Both operations preserve total weight and center of mass, with only a second-moment
  residual. When the worst deficit is below `BIAS_MIGRATION_DEFICIT_RATIO` times the mean
  deficit, the phase is a no-op; this is both the equidistribution stopping condition and
  the anti-thrash guard. A per-particle cooldown (`BIAS_MIGRATION_COOLDOWN`) stops a
  just-moved particle from moving again for a few phases. (`BIAS_DEADBAND_QUANTILE` from the
  first draft is superseded by this threshold; Step F1 removes it.)
- **Schedule** aligned to the GPU phase (a periodic batch), slow relative to chain mixing.
- **No self-feedback:** to the extent migration conserves the field, it leaves `M`
  unchanged, so migration cannot chase its own tail; only deposits (the chains) move `M`.

### 4.8 Reserve-queue void handling

Deposits fire every round; migration is a periodic batch. Between phases, a chain may
deposit where no particle is in range (the void). That bias must not be lost, and other
chains entering the same region should feel push-off. Bridge the rate mismatch with a
**reserve queue of free particles**:

- Implement as a **bump pointer on an atomic active-count `A`**: active particles packed in
  `[0, A)` (coalesced eval), reserve in `[A, N)`. Reserve particles carry weight 0 and
  hold no field. "Queue" is conceptual; ordering is irrelevant (free particles are
  interchangeable), so a stack on `A` is the simplest form.
- **Void deposit:** yank a reserve particle (atomic `A++`), place it at `x_dep`, deposit
  normally. It is immediately a first-class field-producing particle; no provisional class,
  no promotion. This yank happens at the normal post-sync deposit point, so it adds no new
  phase.
- **Migration refills:** reclaim flat particles (conservative merge, swap-to-back,
  `A--`) back into the reserve, restoring `A` toward `N - Q_target`.
- **The queue is a count ledger, not a bias ledger.** `∫V` is conserved at every instant
  (deposits grow it; migration preserves it); only particle *count* is balanced over time.
  This is the reclaim-and-insert pair time-split: insert now from reserve, reclaim later.
- **Back-pressure gauge:** an empty reserve (`A → N`) means complexity or void-rate exceeds
  the budget, or migration is too infrequent. Surface it. The fallback on empty is to
  scatter the void deposit onto the nearest existing particle (small position error) until
  migration catches up.
- **`Q_target`** covers distinct new frontiers opened per migration interval (not total
  deposits; same-frontier deposits coalesce). Sizing is a tunable.
- **The one hot-path atomic:** concurrent void yanks contend on `A` during the deposit
  kernel; contention is low because void deposits are the rare case, but it is the single
  synchronization point.

### 4.9 The interest-state exploration kernel

A single population of walkers, steered by an **acquisition function** (an "interest"
score) into different move modes. This is active-survey / space-filling design, not
equilibrium MCMC. **Non-reversibility is licensed** because elevation is read from direct
`logL`; the walkers are a coverage process, not an estimator of any distribution, so we owe
no detailed balance.

- **Interest state** (a small per-walker feature vector): elevation band, projection
  fidelity `z`, local `logL` gradient magnitude, and a stagnation counter. A mode
  controller maps state to move mode.
- **Elevation bands are adaptive and equal-occupancy** (`ElevationBands` in `interest.py`).
  The band edges are quantiles of the current walker `logL`, so each band holds an equal
  number of walkers and the top and bottom bands are open on their outer sides. A newly
  found best tree simply extends the top band; there is no boundary-shifting event to
  disturb ongoing exploration, and a lone wasteland tree only lands in the bottom band. The
  band count and a banding coefficient both grow with the ratio of the whole-run `logL`
  spread to the median per-walker spread, so the steering strengthens only as elevation
  structure appears. The coefficient caps below 1, so the bands guide but never trap. The
  bands recompute every `INTEREST_BAND_RECOMPUTE_INTERVAL` rounds and warm-start from the
  probe trees. The band bias optimizes **mode allocation** (a balanced split of walkers
  across basin/mid/extremum modes), not band occupancy, which is uniform by construction.
- **Heavy-tailed (Lévy) jumps** provide ergodic coverage and guaranteed wasteland
  reconnaissance from one population (replacing a reserved sub-population). They are
  load-bearing for reachability, not decorative.
- **Modes:** (i) low-elevation basins, big steps, mild preference for low `z` (mild so
  genuine off-plane seamounts are still found); (ii) mid-elevation, ramble within an
  elevation band, driven by an elevation-coverage histogram (Wang-Landau / simulated-
  tempering flavor, including gradient descent as negative-`β` steps and contour-following
  as `|Δ logL| < ε` moves); (iii) at a peak or valley, short local search, and after a
  patience/stagnation count with no change, teleport (a heavy-tail jump or restart),
  optionally carrying a reserve particle to seed coverage.
- **Thresholds are data-derived:** the adaptive equal-occupancy bands above, fidelity from
  `z`, stagnation from `logL` change in `sigma` units, so the controller self-scales per gene.
- Formal cousins for reference: basin hopping, iterated local search, Wang-Landau /
  multicanonical, simulated tempering, Lévy-flight foraging, novelty search / quality-
  diversity, Bayesian-optimization acquisition functions.

Two properties to preserve: **ergodic coverage** rests on the heavy-tail component;
**non-uniform resolution is a feature to document** (dense transects near the coast; the
map is legible about its own uneven coverage because elevation stays exact where sampled).

### 4.10 Map-fidelity convergence

Convergence is feature stability of the *map*, not saturation of `V`. The metric
`dF`-at-deepest-well gate (`convergence2d`) is replaced by a sort-free, reliability-weighted
gate that compares the last two trailing time windows on a fixed coarse grid. Each cell
carries a running sample count and sum of `logL`, so both checks are `O(cells)` with no
sorting and can run after every round:

- **Interior:** a **count-weighted Pearson** correlation of the two windows' per-cell mean
  `logL`, above a threshold. The weight `min(count_a, count_b)` downweights sparsely sampled
  cells smoothly, so this is reliability weighting, not a hard cut. Topography (the ordering
  of heights) has settled when the correlation is high.
- **Footprint:** the **weighted Jaccard** `sum(min)/sum(max)` of the two windows' per-cell
  counts, above a threshold. Coverage has stopped moving when the overlap is high. Single-hit
  wasteland cells from Lévy jumps contribute a negligible `min`, so ongoing wasteland
  reconnaissance does not prevent convergence.

The gate uses only the measured `logL` and the sample counts. **The render waterline is
display-only and no convergence decision derives from it**; the region the gate focuses on
is set by coverage density (the weights), not by an elevation threshold. The gate runs
in-loop after each round: on convergence the run auto-halts (a `force_full_run` override
disables the halt for benchmarking), then the bias grid re-balances and the interest state
adjusts. The `dF` gate and the "rounds-to-converge" ODE estimate are retired.

### 4.11 Coupled-dynamics discipline

(See Section 3.) The two systems must stay timescale-separated; field-preserving migration
is what makes re-gridding invisible to the chains, so it can run on any schedule without
destabilizing the loop. The volcano ejection seen in Phase 7 tuning was this loop going
unstable (too-fast local bias growth in the particles->chains direction); the well-tempered
push-off strength (`ΔT`) survives only as an exploration knob, no longer tied to a metric
convergence target.

### 4.12 Shepard normalization (held in reserve)

Raw SPH kernel sums do not reproduce a constant exactly (bumpiness). Tolerated because `V`
is a diagnostic scaffold. If that bumpiness feeds noise harmfully into the well-tempered
steering, apply Shepard normalization (a zeroth-order partition of unity, kernels
normalized to sum to 1). It stays meshfree and GPU-flat. Not applied by default; reach for
it only on evidence of harm.

### 4.13 Out of scope, and forward contracts

- Commensurable-units protocol (Section 4.2): parked.
- Multi-triplet / N-gene stitching: Phase 7 contracts hold.
- The tree-space interacting-particle swarm (unifying sampler and representation): a
  possible future research direction, explicitly not chosen here.

---

## 5. Existing code map (what changes)

A graphify knowledge graph of `src/` is at `graphify-out/`; query it to orient before
reading a module in full (`graphify query "..."`). You may read `src/` directly.

| Module | Current role | Phase 8 change |
| - | - | - |
| `analysis2d.py` | renders `F` from bias `V` | rewrite: elevation from measured `logL`; the `V`-derived renders become diagnostics (renamed) |
| `kernel_particle.py` | SPH surface; migrate-toward-deposit; dead-weight redistribution | scatter deposits; field-preserving split/merge; monitor; reserve-queue free-list |
| `surface.py` | CPU/GPU 2D metadynamics loop; deposit + migration inline | separate deposit from migration; interest-state kernel; wire reserve queue |
| `convergence2d.py` | metric `dF` W3/W4 gate | replace with map-fidelity gate (interior rank corr + shoreline IoU) |
| `moves.py` | NNI/SPR/slide/scale proposals | add heavy-tailed (Lévy) long-jump proposal for the interest kernel |
| `constants.py` | tuning constants | add monitor blend, deadband dial, `Q_target`, migration cadence, interest-state thresholds; remove retired ones (e.g. `BIAS_DEAD_WEIGHT_FRAC`) |
| `pruning.py` / `gpu_pruning.py` | exact `logL` (the altimeter) | unchanged; called for elevation |

**Frozen Phase 7 foundations (do not modify):** `anchor_triangle.py`, `nj.py`, the
barycentric solve, the CBS metric in `embedding.py`, the HDF5 v7 schema core. The entire
1D path stays frozen per Section 3.

**New files:** none required at plan start; the redesign is in-place on the modules above.
If a step finds a clean split (e.g. a `reserve_queue.py` or `fidelity.py`), it may create
one and record the choice in `DECISIONS.md`.

---

## 6. Phases and steps

Each step: **Goal / Say first / Read / Build / Check / Gate**. "Say first" is your
pre-step summary (Section 2). Keep every step within one context window including tests,
changelog, and commit.

**Testing tools:** property-based tests with `hypothesis` (in `env.lock`) for the geometry
and conservation invariants; a dual numeric oracle (closed form vs an independent method
already in `env.lock`); `compute-sanitizer` for the GPU queue atomics in Phase E. The CPU
implementation is the oracle for the GPU port, exactly as in Phase 7.

---

### Phase 0 - Preflight

**Goal of the phase:** put the ledger, changelog, citations, constants, and naming
glossary in place so no later step blocks mid-implementation. Ends green with
`constants.py` importing and the reference list resolved.

**First action of the whole build:** create the Phase 8 ledger in `CHECKPOINT.md`
(Section 2 format), every step `todo`, `current step: 0.1`.

#### Step 0.1 - Ledger and changelog

- **Say first:** that you are creating the Phase 8 ledger and a `CHANGELOG.md`, and the
  changelog format you will use.
- **Read:** `CHECKPOINT.md`, `DECISIONS.md` (tail, for the next `D` number), Section 2.
- **Build:** the Phase 8 ledger block in `CHECKPOINT.md`; a `CHANGELOG.md` at repo root
  (Keep a Changelog style, an `Unreleased` section, present-tense entries). Seed the
  changelog `Unreleased` with a one-line "Phase 8 cartographic redesign begun" pointer to
  this plan.
- **Check:** both files exist and parse; ledger shows all steps `todo`.
- **Gate:** committed; ledger current.

#### Step 0.2 - Citations

- **Say first:** the prior-art keys Phase 8 will cite that are not yet in `refs.bib`, and
  that you will stop for the human to add DOIs.
- **Read:** `references/refs.bib`, `scripts/build_refs.sh`, `CONSTRAINTS.md`.
- **Build:** a checklist of likely-needed keys, confirming which exist. Candidates to
  verify or request: adaptive mesh refinement / conservative remapping; particle
  split-merge (adaptive SPH); Shepard interpolation / partition of unity; equidistribution
  / moving-mesh; basin hopping (Wales-Doye); iterated local search; Wang-Landau;
  multicanonical (Berg-Neuhaus); simulated tempering (Marinari-Parisi); Lévy-flight
  foraging; novelty search / quality-diversity (MAP-Elites); Bayesian-optimization
  acquisition. Already present and reusable: metadynamics, well-tempered, TP reweighting,
  CBS. For each missing key, **stop and ask the human** to add the DOI to
  `build_refs.sh`, then run it. Do not edit `refs.bib` by hand; do not invent keys.
- **Check:** `scripts/build_refs.sh` runs clean; every key you plan to cite resolves.
- **Gate:** no coding step that cites a missing key may begin until this is green.

#### Step 0.3 - Constants and naming glossary

- **Say first:** the exact constant names, values, and one-line rationales you will add
  (only in `constants.py`), and the constants you will remove; plus the naming-glossary
  location.
- **Read:** `constants.py`, Sections 4.4, 4.7, 4.8, 4.9, 4.10.
- **Build:** add (names indicative, match existing style) the monitor blend weight, the
  deadband dial, `Q_TARGET`, the migration cadence, and the interest-state thresholds, each
  documented by purpose per the constants-module rule. Mark the retired ones (e.g.
  `BIAS_DEAD_WEIGHT_FRAC`) for removal when their last use is deleted in Phase B/F; do not
  remove a constant while a caller remains. Write the biologist-first naming glossary
  (Section 4.4) as a docstring block or a short `docs/` note it can point to.
- **Check:** `python -c "import hifuku.constants"`; a unit test asserts new constants exist
  and are in range.
- **Gate:** `constants.py` imports clean; glossary in place.

---

### Phase A - Honest map output (CPU / offline)

**Goal of the phase:** the map's elevation comes from measured `logL`, and the `z` fidelity
measure exists. This phase works on existing HDF5 surfaces (which already store per-sample
`logL`, `z`, `chain_id`), so it needs no engine change and delivers the core cartographic
win early. Ends green with an elevation-from-`logL` renderer and a fidelity test.

#### Step A1 - Elevation from measured logL

- **Say first:** that `analysis2d` will render cell elevation from a high quantile of
  per-sample `logL` (state the default quantile), datum applied as a render offset, and
  that the `V`-derived renders are kept but reframed as diagnostics.
- **Read:** `analysis2d.py`, `surface.py` (the `LikelihoodSurface` fields), Section 4.1.
- **Build:** a function that bins samples over the chart and returns per-cell elevation
  from measured `logL`; the datum offset and shoreline threshold as render parameters.
- **Check:** on a stored demo HDF5, elevation is independent of `ΔT` (compute for two
  genes with different `ΔT` and confirm the elevation field tracks `logL`, not the bias);
  a cell's elevation matches the direct quantile of its samples.
- **Gate:** map renders from `logL`; test green.

#### Step A2 - Two-component z fidelity

- **Say first:** the between-walker vs within-walker variance partition you will compute
  (increment-based within-walker term), and that it is measure/render only.
- **Read:** `analysis2d.py`, Section 4.3.
- **Build:** per-cell fidelity from the `z` variance partition, grouping stored samples by
  (cell, `chain_id`); expose the aliasing indicator for rendering (flag/hatch).
- **Check:** synthetic case with two smooth sheets stacked at one chart point yields high
  between-walker / low within-walker (flagged aliasing); a single rough sheet yields high
  within-walker (real ruggedness).
- **Gate:** fidelity test green.

#### Step A3 - Rename bias-derived diagnostics

- **Say first:** the rename map (old `F`/free-energy names -> exploration-diagnostic
  names) and that no user-facing text calls a bias quantity "likelihood" or "free energy".
- **Read:** `analysis2d.py`, `convergence2d.py` (names only), Section 4.4.
- **Build:** rename the `V`-derived renderers and their docstrings to the exploration-
  record vocabulary; add the two on-ramp sidebars where the method is documented. Update
  the notebook to plot elevation-from-`logL` as the map and the bias renders as labeled
  diagnostics.
- **Check:** grep confirms no bias-derived symbol or docstring uses "likelihood"/"free
  energy" in a user-facing sense; notebook runs.
- **Gate:** Phase A green; naming clean.

---

### Phase B - Field-preserving SPH adaptive mesh (CPU reference)

**Goal of the phase:** the bias surface separates deposits (scatter) from migration
(conservative split/merge), migration preserves the field, and a reserve queue absorbs void
deposits. CPU reference is the oracle for the later GPU port. Ends green with conservation
invariants under `hypothesis`.

#### Step B1 - Deposit as scatter onto fixed particles

- **Say first:** that deposits become normalized-proximity scatter (Section 4.6 formula),
  particles do not move on deposit, and the old migrate-toward-deposit path is removed here.
- **Read:** `kernel_particle.py`, `surface.py` (deposit call site), Section 4.6.
- **Build:** the scatter operation; remove the weighted-centroid migration from the deposit.
- **Check:** `hypothesis` - scattering `D` increases `∫V` by exactly `D` (integral via a
  fine grid); no particle position changes on deposit.
- **Gate:** scatter conservation green.

#### Step B2 - Monitor and conservative split/merge

- **Say first:** the monitor formula (`|∇V|` + small curvature term) and the moment-
  conserving merge/split rules (Section 4.7).
- **Read:** `kernel_particle.py`, Section 4.7.
- **Build:** the per-particle monitor (SPH gradient + small curvature); conservative merge
  (weight `w_a+w_b`, weighted centroid) and split (inverse).
- **Check:** `hypothesis` - merge and split preserve total weight and center of mass to
  tolerance; a merge in a flat region changes `V` on a grid by less than a stated bound.
- **Gate:** conservation invariants green.

#### Step B3 - Migration phase (equidistribution, deadband, schedule)

- **Say first:** the reclaim-lowest / insert-highest loop, the quantile deadband with its
  single dial, the cooldown, and the GPU-aligned batch schedule.
- **Read:** `kernel_particle.py`, `surface.py` (round loop), Sections 4.7, 4.11.
- **Build:** the periodic migration phase driving equidistribution via reclaim-and-insert,
  with deadband/hysteresis and cooldown; thresholds as live-`M` quantiles.
- **Check:** on a fixed synthetic deposit pattern, particle density correlates with the
  monitor after several migration phases; migration leaves `V` unchanged on a grid to
  tolerance (field-preserving); no thrash (bounded split/merge count at steady state).
- **Gate:** equidistribution + field-preservation green.

#### Step B4 - Reserve-queue void handling

- **Say first:** the bump-pointer free-list on the atomic active-count, the instant yank on
  a void deposit, migration refill, the count-ledger invariant, and the empty-reserve
  fallback (Section 4.8).
- **Read:** `kernel_particle.py`, `surface.py`, Section 4.8.
- **Build:** the reserve as `[A, N)` with `A` the active count; void-deposit yank +
  deposit; migration reclaim into reserve; back-pressure gauge; empty-reserve fallback.
- **Check:** a deposit into the void grows `∫V` by exactly its magnitude and produces field
  there immediately; `∫V` conserved across a full deposit+migration cycle; reserve occupancy
  returns toward `Q_target` after migration; empty-reserve path degrades gracefully.
- **Gate:** Phase B green; conservation holds across deposit + migration + void.

---

### Phase C - Interest-state exploration kernel (CPU reference)

**Goal of the phase:** a single population of walkers steered by an interest score into
modes, with heavy-tailed jumps guaranteeing coverage. Non-reversible by design. Ends green
with coverage and ergodicity tests.

#### Step C1 - Interest-state feature vector (DONE)

- **Build:** `interest.py` with `ElevationBands` (gene-level adaptive equal-occupancy bands:
  quantile edges, open outer bands, adaptive count and coefficient from the whole-run /
  per-walker variance ratio, warm start from probe trees) and `InterestState` (per-walker
  gradient EMA, stagnation, `z`, recent-`logL` window). See Section 4.9.
- **Result:** the band count grows with the variance ratio (clamped to
  `[INTEREST_N_BANDS_MIN, INTEREST_N_BANDS_MAX]`), the coefficient ramps toward
  `INTEREST_BAND_RAMP_CAP`, edges give equal walker occupancy, peaks classify to the top
  band and wastelands to band 0, and the bands scale with the gene's `logL` spread.
- **Gate:** interest-state test green (`tests/test_interest.py`).

#### Step C2 - Mode controller and acceptance

- **Say first:** the state->mode map and each mode's proposal scale + acceptance rule
  (basin big-step/low-`z`; mid-band ramble with histogram drive; extremum local search with
  boredom->teleport).
- **Read:** `surface.py`, `moves.py`, Section 4.9.
- **Build:** the mode controller and per-mode acceptance, including the elevation-coverage
  histogram drive for the ramble and the stagnation-triggered teleport.
- **Course-correction from C1 (adaptive bands):** the controller reads the soft band signal
  (`InterestState.elevation_quantile` and `.band`) and the gene-level `ElevationBands`
  (its `n_bands` and `coefficient`). Scale the band steering by `coefficient` (soft, capped
  below 1) instead of a hard band boundary, so walkers still diffuse across and out of the
  open outer bands. Call `ElevationBands.recompute` every `INTEREST_BAND_RECOMPUTE_INTERVAL`
  rounds from the walker loop, feeding it the current walker `logL` and each
  `InterestState.local_std`, and call `update_global` per accepted step. The band bias
  targets balanced mode allocation, not band occupancy (occupancy is uniform by
  construction), so do not build a histogram drive that flattens band counts.
- **Check:** each mode exhibits its intended behavior on a controlled landscape (basin
  mode covers ground; ramble equalizes elevation-band occupancy; extremum mode localizes
  then teleports on stagnation).
- **Gate:** mode controller test green.

#### Step C3 - Heavy-tailed jumps and coverage

- **Say first:** the Lévy long-jump proposal and the coverage/ergodicity assertions.
- **Read:** `moves.py`, `surface.py`, Section 4.9.
- **Build:** the heavy-tailed jump proposal wired into the kernel; confirm it provides the
  guaranteed wasteland reconnaissance.
- **Check:** chains reach low-`logL` wastelands within a bounded number of rounds; chart
  occupancy exceeds a threshold; the non-uniform resolution is recorded for the map.
- **Gate:** Phase C green; coverage + ergodicity hold.

---

### Phase D - Map-fidelity convergence

**Goal of the phase:** convergence is measured as feature stability of the map, and the
old metric gate is retired. Ends green with the new gate.

#### Step D1 - Map-fidelity gate (DONE)

- **Built:** `convergence2d.ConvergenceMonitor` (fixed coarse grid, per-round count/sum
  buckets, count-weighted Pearson interior + weighted-Jaccard footprint, `check` on the last
  two windows) and `map_fidelity` (replay for stored surfaces). Wired into `_run_surface_cpu`
  as a per-round auto-halt (`force_full_run` override) that runs before the migration and
  interest-state refresh. The `dF` gate, `convergence_stats_2d`, and the rounds-to-converge
  estimate are removed; the cache builder, `cli.py`, and save/load use the new trace and
  attrs (HDF5 schema v8). The render waterline never enters the gate.
- **Result:** unit tests for the weighted statistics (matching `pearsonr` at uniform
  weights), a monitor that converges on a stable map and holds on a moving one, and an
  auto-halt integration test that truncates the run. 911 pass.
- **Gate:** Phase D green; metric gate retired; no dead references.

---

### Phase E - GPU port (parity against the CPU oracle)

**Goal of the phase:** the new deposit/migration/queue and interest-state kernel run on
`numba.cuda`, matching the CPU reference within float32 tolerance, clean under
`compute-sanitizer`. Ends green with GPU==CPU.

#### Step E1 - GPU deposit scatter and conservative migration

- **Say first:** the GPU layout for scatter and split/merge, and the parity tolerance.
- **Read:** `surface.py` (GPU path), `kernel_particle.py`, `gpu_metadynamics.py`
  (template), Sections 4.6, 4.7.
- **Build:** GPU scatter and conservative migration matching the CPU semantics.
- **Check:** GPU vs CPU scatter and migration agree within tolerance on identical inputs.
- **Gate:** deposit/migration parity green.

#### Step E2 - GPU reserve queue (atomics)

- **Say first:** the atomic bump-pointer free-list on the device, the concurrent-yank
  handling, and that you will run `compute-sanitizer`.
- **Read:** `surface.py` (GPU deposit phase), Section 4.8.
- **Build:** the device-side reserve queue with atomic `A`; concurrent void yanks.
- **Check:** `compute-sanitizer` clean (no races/OOB on the yank/refill); reserve
  accounting matches the CPU reference; `∫V` conserved on device.
- **Gate:** queue parity + sanitizer clean.

#### Step E3 - GPU interest-state kernel (split into E3a + E3b)

The interest-state port is large, so it is split so each unit fits one context window with
its own green gate.  The bands stay on the host (the CPU `ElevationBands` reused between
rounds, uploading edges/sorted-logL/coefficient/sigma); the interest state and mode dispatch
go on the device in thread 0 as device functions shared by the DNA and AA kstep kernels.

##### Step E3a - GPU bands, interest state, modes (no Levy)

- **Build:** host band recompute and upload; device interest state (gradient, stagnation,
  recent-logL ring buffer); device `_band_of` / `_elevation_quantile` / `_select_mode` /
  `_mode_log_alpha` / `_update_interest`; per-mode proposal (topology mix and scale
  multiplier).  Teleport uses a simple SPR scramble placeholder.
- **Check:** the device mode selection and acceptance match the CPU device functions on
  controlled inputs; a fixed-seed GPU run produces a sane mode-occupancy split.
- **Gate:** E3a kernel pieces green.

##### Step E3b - GPU Levy teleport and statistical parity

- **Build:** the device Levy jump length and the SPR loop, replacing the scramble.
- **Check:** GPU vs CPU walker behavior agrees statistically (mode occupancy, coverage)
  within tolerance on a fixed seed; the device `_levy_length` is heavy-tailed.
- **Gate:** kernel parity green.

#### Step E4 - Full-loop parity gate (DONE)

- **Built:** an end-to-end GPU vs CPU parity harness on the demo (`TestGPUCPUParity`).  The
  elevation is a landscape property, so the maps agree statistically even though the
  trajectories differ (float32 vs float64, independent RNG).
- **Result:** the summit, the map-fidelity convergence verdict computed offline from the
  stored surfaces, the per-cell elevation topography (Spearman rank), the mean out-of-plane
  residual, and chart coverage all agree; `compute-sanitizer` memcheck and racecheck are clean
  on the full loop.
- **Deferred to Phase F:** the GPU path has no in-loop convergence monitor or auto-halt (the
  verdict is computed offline from the stored surface).  Wiring the in-loop monitor and
  auto-halt into the GPU loop is a Phase F item.
- **Gate:** Phase E green; GPU == CPU statistically.

---

### Phase F - Integration, retire, docs, tag

**Goal of the phase:** remove superseded code, validate on real data, document, and tag.
Ends green and tagged.  Carried over from Phase E: wire the in-loop map-fidelity monitor and
auto-halt into the GPU walker loop (`_run_surface_gpu`), so the GPU path halts on convergence
like the CPU path (E4 compared the verdict offline from the stored surfaces only).

#### Step F1 - Retire superseded code

- **Say first:** the exact deletions (old migrate-toward-deposit remnants, dead-weight
  redistribution, retired constants, any `F`-as-output paths), the construction-scaffolding
  names to scrub (phase/step labels in code, comments, docstrings, filenames, across the
  whole codebase, including any left from Phase 7), and confirmation nothing live
  references them.
- **Read:** `kernel_particle.py`, `surface.py`, `analysis2d.py`, `constants.py`, plus a
  grep for scaffolding labels across `src/` and `tests/`.
- **Build:** delete the superseded paths and their retired constants; ensure docstrings
  describe only current behavior (Section 3); replace every construction-scaffolding name
  with a functional one and rename any scaffolding-named file.
- **Check:** grep confirms no references to deleted symbols and no phase/step labels remain
  in `src/` or `tests/`; full suite green.
- **Gate:** dead code gone; no scaffolding names in code; suite green.

#### Step F2 - Real-data smoke and map sanity

- **Say first:** the real dataset and the map sanity checks (elevation tracks `logL`;
  shoreline stable; fidelity flags plausible cells).
- **Read:** the demo/real notebook, `analysis2d.py`.
- **Build:** a smoke run producing a map, a fidelity overlay, and a convergence verdict.
- **Check:** elevation, coastline, and fidelity are sane; convergence verdict matches the
  map-fidelity criteria.
- **Gate:** smoke green.

#### Step F3 - Docs and bibliography (DONE)

- **Say first:** the docs to update and the citations to weave in.
- **Read:** `docs/`, `references/refs.bib`, Section 4.
- **Build:** update the method docs to the cartographic frame with both on-ramp sidebars;
  cite the Phase 8 references; ensure `mkdocs` builds.
- **Check:** docs build; every claim that needs a citation has an existing key.
- **Gate:** docs green.

#### Step F4 - Final gate and tag (DONE)

- **Say first:** the full-suite run and that the phase gate is a **minor-bump** tag from
  the latest tag (compute it, do not hard-code).
- **Read:** `CHANGELOG.md`, `CHECKPOINT.md`.
- **Build:** finalize the `CHANGELOG.md` release section under the computed version;
  confirm the ledger shows all steps done.
- **Check:** entire suite green, no skips where CPU can run; `compute-sanitizer` clean.
- **Gate:** minor-bump tag (`0.1.0` from the latest tag) on a green suite; never tag red
  or skipped.

---

## 7. Test gate summary

| Phase | Gate |
| - | - |
| 0 | constants import; refs resolve; ledger + changelog + glossary in place |
| A | elevation renders from `logL` (ΔT-independent); z-fidelity partition correct |
| B | scatter conserves ∫V; split/merge conserve moments; migration field-preserving; void handled |
| C | interest-state classification; per-mode behavior; heavy-tail coverage + ergodicity |
| D | map-fidelity gate passes settled maps, holds moving ones; metric gate retired |
| E | GPU == CPU within float32 tol; compute-sanitizer clean |
| F | real-data smoke sane; docs build; suite green; minor-bump tag |

---

## 8. Symbol and terminology reference

- **Elevation** - map altitude, from measured `logL` (the altimeter). Never from `V`.
- **`V`, bias, deposit, coverage** - the exploration record (the travel plan). A diagnostic,
  never "likelihood" or "free energy" in user-facing text.
- **SPH smoothing kernel `W`** - the bias-surface basis. Distinct from a **CUDA kernel** and
  a **KDE kernel**; always qualify.
- **Monitor `M`** - information density driving migration: `|∇V|` + small curvature term.
- **Reclaim-and-insert** - conservative split/merge; moment-preserving; the migration move.
- **Reserve / queue / free-list** - weight-0 spare particles in `[A, N)`; a count ledger.
- **Interest state** - per-walker (elevation band, `z`, `logL` gradient, stagnation) driving
  move mode.
- **Waterline / sea level / datum** - a render + convergence threshold, not a wall; applied
  offline.
- **`z`, fidelity** - out-of-plane residual; the between/within-walker variance partition;
  measure/render only.
- **Chart, not space** - the anchor plane is a local Euclidean chart of CAT(0) tree space.
- **Metric saturation** - loss of tree-distance resolution, distinct from substitution
  saturation.

---

## 9. What to do when stuck

- **Lost your place:** run the cold-start procedure (Section 2). Trust the code and a green
  suite over memory.
- **A step won't fit one context window:** stop, split it, record the split in
  `DECISIONS.md` and the ledger, do the first half, commit, reset.
- **A design detail is ambiguous:** state your assumption in the "Say first" summary and
  raise it as an explicit question there. The confirmation step is where the user resolves
  it; do not proceed past the summary without the green light.
- **A citation is missing:** stop and ask the human for the DOI; never invent one.
- **The bias seems to fight the chains (ejection, jitter):** re-read Sections 4.7 and 4.11.
  Check that migration is field-preserving (invisible to chains) and that push-off strength
  is not growing too fast locally. This is a coupled-systems instability, not a mystery bug.
- **You are tempted to reconstruct elevation from `V`:** stop. Elevation is `logL`. That
  temptation is the exact Phase 7 error this redesign corrects.
