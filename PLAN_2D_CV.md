# Hifuku Phase 7: Three-Anchor 2D Collective Variable - Implementation Plan

This plan drives the implementation of a **three-anchor 2D collective variable
(CV)** for Hifuku. It is written for a coding agent that works in small steps and
may lose context between them. Every step is self-orienting: it names the files to
read, the design facts that apply, and the checks that prove it works.

Read this whole preamble once, then start at Phase 0. Re-read `CONSTRAINTS.md` and
Section 3 (Standing Rules) at the start of every working session.

---

## 1. What we are building (scope)

The current 1D CV measures a tree's distance from **one** reference tree (via the
tree-distance contract; the current metric is the split branch score, CBS), giving a
scalar `s`. Phase 7 replaces that with a **2D** coordinate built from **three** anchor
trees, one per gene, using **barycentric coordinates** `(lambda1, lambda2, lambda3)` on
the anchor triangle.

**In scope for Phase 7 (single triplet):**

- Exactly three genes, three neighbor-joining (NJ) anchor trees, one coordinate
  system, one metadynamics run.
- The anchor "graph" is the single triangle formed by the three anchors. The MDS
  step is trivial for three points (it is the law-of-cosines triangle embedding).
- A CPU reference implementation **and** a GPU implementation, with the CPU path
  serving as the correctness oracle for the GPU path (mirrors the existing
  `_run_field_cpu` / `_run_field_gpu` pairing in `field.py`).
- HDF5 schema v7 written so it can hold multiple triplets, but only one is produced.
- A new `hifuku surface` CLI subcommand.

**Out of scope for Phase 7** is consolidated in **Section 4.13**, which states, for each
deferred capability, the forward contract that keeps it addable later without rework:
the N-gene multi-triplet surface, pluggable metrics, residual/reliability-driven control,
the a-priori flatness check, and triplet selection. Do not build any of it.

---

## 2. How to use this plan (the step ritual)

The plan is organized into **phases**; each phase ends at a **green test gate**
where work naturally funnels and integrates. Within a phase are **steps**. Work one
step at a time, in order.

**At the start of every step, before writing code, post a short summary containing:**

1. **Goal** - one sentence, in your own words.
2. **Files** - which files you will create or modify.
3. **Reuse** - which existing modules/functions you will call (not reimplement).
4. **Assumptions and decisions** - anything the step leaves you to choose, especially
   any formula or interface detail you are inferring. State it explicitly so the user
   can correct it.
5. **How you will check it** - the oracle or assertions you will use.

Then **proceed without waiting**. The user may interject to correct course; if they
do not, your summary stands as the record of intent. Do not block on approval.

**Because context may be lost between steps,** treat each step as if you are starting
cold. Re-read: `CONSTRAINTS.md`, this plan's Section 3 (Standing Rules), Section 4
(Design Decisions Digest), and the specific source files the step names. Do not rely
on remembering prior steps; rely on `CHECKPOINT.md` and `DECISIONS.md`. See **Wayfinding
and cold-start resume** at the end of this section for the exact procedure to run after
any context loss.

**At the end of every step:**

- Run the step's tests. All must pass (constraint: never leave the suite red or
  skipped where a CPU test could run).
- Append a `D-xxx` entry to `DECISIONS.md` (next available number) recording what you
  decided and why.
- Update `CHECKPOINT.md`: in the Phase 7 progress ledger (Wayfinding subsection below),
  set this step to `done D-<n>`, advance `current` / `next` / `last green`, and list the
  files touched and the test count.
- If context use approaches ~150k tokens, stop, update the progress ledger, checkpoint,
  commit, and request a reset per `HIFUKU_AGENT_PROMPT.md` Section 4. Do not rely on
  auto-compaction.

### Wayfinding and cold-start resume (read this first after any context loss)

Context may be compressed at any time. After that, your memory of what you have done is
not trustworthy; the durable record on disk is. Position is tracked by three things:

- **The backbone**: the ordered list of step IDs below. Step IDs (`0.1`, `A2`, `C3`, ...)
  never change and are the anchor for everything. This plan is the map; `CHECKPOINT.md`
  is the "you are here" marker.
- **`CHECKPOINT.md`** (repo root): the single source of truth for *where you are*. You
  keep a Phase 7 progress ledger there (format below).
- **`DECISIONS.md`**: the append-only record of *what was decided and why* (`D-xxx`).

**Source-of-truth precedence.** When these disagree, trust in this order: the code and a
green test suite first, then `CHECKPOINT.md`, then anything you remember. After a
compaction, never trust remembered progress over a test run.

**Cold-start procedure (run at the start of every session and after any compaction):**

1. Read `CHECKPOINT.md`: find `current step` and the ledger.
2. Read the tail of `DECISIONS.md`: recent `D-xxx` entries show what was just decided,
   including any side-quest outcomes.
3. Locate the current step ID in the backbone and in Section 6; re-read that step, plus
   Section 3 (Standing Rules) and Section 4.0 (framing).
4. **Verify, do not trust.** Run the test suite. Confirm the last step marked done is
   actually green. If it is red or its artifact is missing, the "done" mark is stale:
   correct the ledger and finish that step before moving on.
5. If the code disagrees with the ledger, believe the code and tests, and update
   `CHECKPOINT.md` to match reality.
6. Resume the current step's ritual (start of this section).

**Progress ledger (keep this block current in `CHECKPOINT.md`):**

```
Phase 7 (2D CV) progress
current step: <ID>              # the one in progress
next step:    <ID>              # the one after it
last green:   <ID> @ <commit>   # last step whose gate passed, with commit

steps:                          # status per step ID
  0.1 done D-<n>   0.2 done D-<n>
  A1 done D-<n>    A2 in-progress   A3 todo
  B1 todo  B2 todo  B3 todo  B4 todo
  C1 todo  C2 todo  C3 todo
  D1 todo  D2 todo  D3 todo  D4 todo
  E1 todo  E2 todo  E3 todo  E4 todo

detours:                        # side-quests off the backbone
  - <short title> under <step ID>: open | resolved D-<n> | deferred
```

Status values: `todo`, `in-progress`, `done D-<n>`, `blocked <reason>`.

**Deviations and side-quests.** When an unplanned task appears (a bug in existing code, a
missing dependency, a refactor a step needs), do not renumber or abandon the backbone.
Log it under `detours` in the ledger, attached to the current step ID, with a status.
Resolve it, or explicitly defer it (if it is out of Phase 7 scope it belongs in Section
4.13, not the ledger). Record a `D-xxx` if it changes a decision. Then return to the
backbone. **A step is complete only when its own Gate passes; a side-quest never counts
as completing the step it interrupted.**

**The backbone (ordered; phase gates in brackets):**

```
Phase 0:  0.1  0.2
Phase A:  A1  A2  A3          [GATE: Phase A tests green, no skips]
Phase B:  B1  B2  B3  B4      [GATE: CPU surface sane; Phase B green]
Phase C:  C1  C2  C3          [GATE: CLI -> v7 -> inspect green]
Phase D:  D1  D2  D3  D4      [GATE: GPU == CPU within float32 tol]
Phase E:  E1  E2  E3  E4      [GATE: real-data smoke; tag v0.7.0]
```

---

## 3. Standing rules (re-read every session)

These come from `CONSTRAINTS.md`, `CLAUDE.md`, and the project memory. They override
any default behavior.

- **American English** in all code, comments, docstrings, docs (optimize, normalize,
  initialize, behavior, center).
- **No em-dashes** in prose you write. Use a comma, semicolon, or colon. A spaced
  hyphen as a name-description separator in lists is fine.
- **float32 partials + per-node rescaling**; never float64 partials. Fix scaling, not
  the dtype. Accumulate log-scale factors and final reductions in float64.
- **numba.cuda only** for GPU. No cupy, no pycuda, no other backend.
- **`env.lock` is sacred.** Never upgrade or regenerate it. If an import fails, stop
  and report; do not pip-install a fix.
- **All tuning constants live in `constants.py`**, never inline in the using module.
- **Never invent a citation.** Cite prior art with existing keys from
  `references/refs.bib`. If a needed reference is missing, **stop and ask the human to
  add its DOI to `scripts/build_refs.sh`**; do not edit `refs.bib` by hand.
- **Prior art is queried via graphify only** (`cd prior_art/{name} && graphify query
  "..."`). Never grep, cat, or whole-file-read `prior_art/`.
- **Never use "post-hoc"**; use "offline", "from stored trees", or "downstream".
- **Test before tag.** A phase is complete only when its tests pass. Never tag with a
  red or skipped suite.
- The **1D path is frozen.** Do not modify `field.py`, `metadynamics.py`, the 1D
  `run`/`inspect` CLI paths, `convergence.py`'s existing functions, or
  `notebooks/hifuku_validation.py`. Add new modules; extend only via new functions.

**Nomenclature discipline (this project has several terminology traps):**

- **Splits, not clades.** Trees are unrooted; the branch objects are splits
  (bipartitions). Never write "clade" (a rooted concept) for an unrooted-tree branch.
- **Metric saturation, not substitution saturation.** "Saturation" here means the tree
  distance has lost resolution (low metric quality, e.g. CBS `B_frac -> 0`), analogous
  to Robinson-Foulds hitting its ceiling. It is NOT substitution / site saturation.
  Always write "metric saturation" and flag that it is distinct.
- **Qualify every "kernel".** The word is overloaded: **CUDA kernel** (a device
  function), **SPH smoothing kernel** (`W`, the bias-surface basis), **KDE kernel**
  (final-F density estimate). Never write bare "kernel"; name which.
- **Metric-agnostic.** Outside the concrete metric module, talk to the `TreeMetric`
  contract (distance + quality), never to CBS internals. See Section 4.0.
- **Chart, not space.** The anchor plane is a local Euclidean chart of non-Euclidean
  (CAT(0) / Hadamard / BHV) tree space, not the space itself. See Section 4.0.
- **Metadynamics is not thermodynamics.** `F` is a potential of mean force (a negative
  log marginal density along the CV); `kT` is the log-likelihood scale, not a physical
  temperature. Comments explaining the metadynamics machinery must say so.

The seven design memories for this work (auto-loaded via `MEMORY.md`) are distilled
into Section 4 so this plan is self-contained. If you have them, cross-check; if you
do not, Section 4 is authoritative for the plan.

---

## 4. Design decisions digest (self-contained)

Distilled from the resolved design questions Q1-Q11. This is the load-bearing math
and architecture. Each phase cites the relevant subsection.

### 4.0 Framing: tree space, the distance contract, and the chart

**There is only tree space and a distance contract.** No part of this design assumes a
particular tree metric except the concrete implementation module. Everything else talks
to a `TreeMetric` contract (Section 4.10): given two trees it returns a **distance** and
a **quality score** (a number interpretable as reliability, a p-value, or a
likelihood-like weight). The current implementation is the split branch score (CBS,
below), but code, comments, identifiers, and docs outside the CBS module must not assume
it. Say "tree distance" and "metric quality", not "CBS distance" and "B_frac", except
where the concrete CBS implementation is the subject.

**Current metric (CBS).** The split branch score is the squared L2 distance between two
trees' branch-length vectors indexed by **splits** (bipartitions): the
Kuhner-Felsenstein (1994) branch score distance. `s^2 = A - 2B + C_ref` with
`A = sum_v l_v(T)^2`, `C_ref = sum_v l_v(r)^2`, and `B = sum over shared splits of
l_v(T) l_v(r)`. Its quality score is `B_frac = 2B/(A+C_ref) = 1 - s^2/(A+C_ref)` in
`[0,1]`. Trees are unrooted, so the objects summed over are splits, never clades.

**The chart is a local Euclidean sketch of a non-Euclidean space.** Tree space under a
metric like CBS is not Euclidean; the branch-length / BHV geometry is CAT(0) (a Hadamard
space, non-positively curved). The three-anchor plane is therefore a **local Euclidean
chart**, a flat sketch of a small region. It is exact only where that region is flat.
Two consequences the code must respect: (a) verify the region is chartable at all
(triangle inequality / Euclidean-embeddability, Section 4.2), and (b) the out-of-plane
residual `z` (Sections 4.3, 4.11) measures the local deviation from flatness, so the 2D
coordinates are a chart, never the space itself.

**Metadynamics is an enhanced-sampling method, not a thermodynamic system.** It builds
an adaptive bias that flattens the sampling landscape along the CV so walkers escape
minima. `F` is a negative log marginal density along the CV (a potential of mean force),
and `kT` is just the log-likelihood scale; there is no physical temperature, heat, or
thermodynamic ensemble. Any code comment that explains the metadynamics machinery must
say this, so no reader mistakes it for physical thermodynamics. (The "membrane tension"
name for the bias smoothing length is a deliberate, retained metaphor; document its
`~ sigma / step_size` meaning at the identifier so it informs rather than misleads.)

### 4.1 Anchors (Q1, Q9)

- Three anchors `r1, r2, r3`, each the **NJ tree of a different gene's MSA**.
  Algorithmic perturbation of one tree is not acceptable; biological diversity
  between genes is what gives the triangle nonzero area.
- All three are restricted to the **shared global taxon namespace** before any
  distance is computed.
- **Validation checks, all hard errors:**
  1. **Metric saturation** per pair (distinct from substitution saturation): the metric
     quality score falls below threshold, i.e. the tree distance has lost resolution for
     that pair. For the current CBS metric the quality score is
     `B_frac(ri, rj) = 2*Bij / (Ci + Cj)`, with `Bij = sum over shared splits of
     l_v(ri)*l_v(rj)` and `Ci = sum l_v(ri)^2` (splits, not clades: trees are unrooted).
     `B_frac` in `[0,1]`; near 0 means the metric has saturated. Threshold ~0.3 to 0.5
     (in `constants.py`). Any pair below threshold: hard error naming the pair and its
     quality score.
  2. **Chartability** (triangle inequality / Euclidean-embeddability): the three
     distances must admit a planar triangle, see Section 4.2. Checked before the
     embedding square root.
  3. **Triangle quality** `Q = lambda_min / lambda_max` of the 2x2 covariance of the
     three anchor positions, `Cov = (1/3) sum_i (Pi - centroid)(Pi - centroid)^T`. `Q`
     in `(0, 1]`, scale-invariant and pivot-independent, `1` at the equilateral triangle
     and `-> 0` as the anchors become collinear. It is the anchor-only proxy for
     geometric dilution of precision (GDOP, Section 4.3): trilateration is most reliable
     when the query sees the three anchors 120 degrees apart, which happens at the
     centroid of an equilateral triangle. `Q` below `ANCHOR_Q_MIN` (~0.05 to 0.1,
     empirical, in `constants.py`) means the anchors are near-collinear and the second
     axis carries no information. Hard error with the diagnostic (d12, d13, d23, the two
     covariance eigenvalues, and `Q`).
- Run the checks in order: metric saturation, then chartability, then triangle quality;
  only proceed to the next when the prior passes for all pairs.
- Triangle **shape** is gated by `Q`; triangle **size** is not. A small but well-shaped
  triangle is valid (it means the three genes have similar histories) and is diagnosed,
  not rejected: see Section 4.12.

### 4.2 Triangle embedding (the trivial 3-point MDS)

Place the three anchors in a 2D plane from their pairwise tree distances:

```
P1 = (0, 0)
P2 = (d12, 0)
x3 = (d12^2 + d13^2 - d23^2) / (2 * d12)
y3 = sqrt(d13^2 - x3^2)
P3 = (x3, y3)
```

For three points this **is** classical MDS. Do not pull in a general MDS solver for
Phase 7. The three positions `P1, P2, P3` are the global anchor frame.

**Chartability guard (required).** The plane exists only if the region is
Euclidean-embeddable, i.e. the three distances obey the triangle inequality; otherwise
`d13^2 - x3^2 < 0`, `y3` is imaginary, and classical MDS would return a negative
eigenvalue. This is the 3-point case of Schoenberg's condition (the double-centered
squared-distance matrix must be positive semidefinite). Check the triangle inequality
before the square root; on violation raise a hard error naming the triple and the
negative radicand. Empirically the current metric usually obeys it, but the check is not
optional: this is where the local Euclidean chart of the non-Euclidean tree space
(Section 4.0) is verified to exist.

Flatness of the wider sampled region (beyond the three anchors) is measured
a-posteriori by the out-of-plane residual `z` and planar fidelity (Sections 4.3, 4.11).
An a-priori flatness check over the probe cloud is out of scope (Section 4.13).

### 4.3 Barycentric coordinates (Q2)

A query tree `T` has tree distances `(s1, s2, s3)` to the three anchors (via the metric
contract). Its 2D CV is the **barycentric** coordinate `(lambda1, lambda2, lambda3)`
with respect to the anchor triangle, satisfying:

```
T_xy = lambda1*P1 + lambda2*P2 + lambda3*P3,   lambda1 + lambda2 + lambda3 = 1
```

- Barycentric is chosen over Cartesian `(u, v)` because it has **no sign ambiguity**:
  trees inside the triangle have all `lambda_i >= 0`; trees outside have at least one
  `lambda_i < 0`. Both are handled uniformly, no folding or half-plane convention.
- The two free coordinates are `(lambda1, lambda2)`; `lambda3 = 1 - lambda1 - lambda2`.
- **Solve (decided): linear trilateration.** Write `f_i(X) = |X - Pi|^2 - si^2`.
  Subtract the first sphere equation from the other two to cancel `|X|^2`, giving a
  2x2 linear system:

```
2 (P2 - P1) . X = (|P2|^2 - |P1|^2) - (s2^2 - s1^2)
2 (P3 - P1) . X = (|P3|^2 - |P1|^2) - (s3^2 - s1^2)
```
  Solve for the planar point `X`, then convert to barycentric by the affine inverse
  `[lambda1, lambda2]^T = [P1 - P3, P2 - P3]^{-1} (X - P3)`, `lambda3 = 1 - lambda1 -
  lambda2`. This is closed-form and unweighted. The 2x2 anchor matrix `M = [P1-P3,
  P2-P3]` is near-singular only when the anchors are near-collinear, which the startup
  triangle-quality gate `Q >= ANCHOR_Q_MIN` (Section 4.1) rejects, so `M` is well
  conditioned here.

- **Out-of-plane residual (measure-only in Phase 7).** Because the pairwise
  differences are matched exactly, `f_1(X) = f_2(X) = f_3(X) = c`, a single scalar. If
  the query truly sits at height `z` above the anchor plane, `si^2 = |X - Pi|^2 + z^2`,
  so `c = -z^2` and the residual is `z = sqrt(max(0, -c))`. `z ~ 0` means the three
  distances are planar-consistent; `z` large means the tree is poorly represented by
  the 2D CV (the CV is lossy there). This is the a-posteriori complement to the
  a-priori triangle quality `Q`: an R²-like goodness-of-fit of the anchor-plane
  embedding (Section 4.11 fixes the nomenclature: "planar fidelity", not "variance
  explained"). **Store the raw per-sample `z`; no code path may branch on it** (Section
  4.13 states the contract).

- **Geometric dilution of precision (GDOP), per-sample, measure-only.** The reliability
  of the in-plane position depends on the angles at which the query sees the three
  anchors. With unit line-of-sight vectors `u_i = (X - Pi)/|X - Pi|` and
  `H = [u_1^T; u_2^T; u_3^T]`, the position error scales as `(H^T H)^{-1}` and
  `GDOP = sqrt(trace((H^T H)^{-1}))`. GDOP is smallest when the anchors are seen 120
  degrees apart (query at the centroid of an equilateral triangle) and grows without
  bound as the query moves far outside the triangle, where the lines of sight become
  near-parallel. It is the in-plane companion to the out-of-plane residual `z`: `z`
  measures departure from the chart's plane, GDOP measures how weakly the in-plane
  position is constrained. Compute per-sample GDOP as a diagnostic, derived offline from
  the stored `lambda` and anchor positions (no schema field); no code path branches on it
  (Section 4.13). Docstrings that compute or report GDOP must explain the concept and
  cite the canonical navigation reference (resolved in Phase 0).

### 4.4 Bias surface: kernel particle / CS-RBF surface (Q3)

**Terminology, strict:** the bias representation is a **kernel particle surface**
(also "CS-RBF surface", compactly supported radial basis function). It is **NOT**
tensor-product NURBS. Control points ("particles") sit at **arbitrary** `(lambda1,
lambda2)` positions with their own kernels; there is no rectangular grid and no
axis-aligned knot vectors. In all code, comments, and docs use "kernel particle
surface" or "CS-RBF surface", never bare "NURBS".

The bias is a sum of compactly supported radial kernels at `N_max` particle
positions `{ci} = {(lambda1_i, lambda2_i)}`:

```
V(lambda1, lambda2) = sum_i a_i * W( ||(lambda1,lambda2) - ci|| / h )
```

- `a_i` is the accumulated weight at particle i, `h` is the support radius (smoothing
  length), `W` is the **cubic B-spline SPH kernel**:

```
W(q) = (6 / (pi*h^2)) * { 1 - 6q^2 + 6q^3,   0   <= q < 0.5
                        { 2*(1 - q)^3,        0.5 <= q < 1
                        { 0,                  q >= 1
```
  with `q = r/h`. `W` is C2 continuous, compact support at `r = h`, integrates to 1,
  and has an analytic Laplacian (needed for reclaim, below).

- **Fixed `N_max`, no growth phase.** The surface starts fully populated with all
  `a_i = 0`, particle positions seeded from the probe cloud (Section 4.6).

- **Deposit = reclaim-and-insert:**
  1. Identify the particle with minimum `|Laplacian V(ci)|` (flattest neighborhood,
     least information, cheapest to remove). Laplacian at i:
     `lap V(ci) ~ sum_j (a_i - a_j) * lapW(||ci - cj|| / h)`.
  2. Remove it (bounded error by the selection criterion).
  3. Insert a new particle at the deposit location `(lambda1*, lambda2*)`.
  4. Set its weight `a* = w * exp(-V(lambda1*, lambda2*, t) / delta_T)`, the
     well-tempered height from the current surface before insertion.
  Particles migrate toward frequently deposited regions over the run.

- **O(1) evaluation** via a 2D spatial hash with cell size `h`: only particles within
  `h` of the query contribute.

- Deposits are batched per round: snapshot at round start, compute all `M` Laplacian
  argmins, perform all `M` reclaim-and-insert cycles, push updated arrays to the GPU.

### 4.5 Membrane tension (Q4, Q5)

The support radius relates to conventional metadynamics sigma: `h ~ sigma`. The
dimensionless constant is `BIAS_MEMBRANE_TENSION = h / (mean MCMC step size)`,
analogous to `sigma / step_size` (Barducci/Laio guidance: 1 to 5, start 2 to 4). It
lives in `constants.py` named in tension terms with the sigma link documented. Deposit
is **isotropic** for Phase 7 (Q5); anisotropy emerges from particle migration, not
per-deposit covariance.

### 4.6 Probe initialization

The 1D probe warmup visits trees near each gene's NJ tree without bias. The visited
trees' barycentric coordinates form a triangular cloud, dense near each anchor vertex.
Seed the `N_max` particle positions to match this cloud (subsample or k-means on the
probe coordinates); all initial weights zero. This pre-concentrates resolution where
the likelihood surface has structure and approximates the optimal `|lap F|^(1/3)`
knot-density criterion.

### 4.7 GPU layout (Q6, Q7)

These arrays are the **current CBS metric's** incremental distance state on the device
(the `A - 2B + C` decomposition of the split branch score); a different metric behind
the contract would keep its own state. The layout principle generalizes.

- Each chain maintains **three** per-anchor distance scalars. For CBS these are the `B`
  terms; store as **three separate contiguous arrays** `B1[M]`, `B2[M]`, `B3[M]`
  (float32), not an interleaved `(M,3)` layout, so that "all M chains update Bk" is
  stride-1 coalesced. `A` is anchor-independent, one scalar per chain. `C1, C2, C3` are
  constants computed once at startup.
- NNI updates all three scalars in a **single fused post-order traversal** (one pass,
  three updates per node), not three passes. Cost `O(3n)`, always dominated by the
  likelihood (Felsenstein pruning) by ~3 orders of magnitude, so this factor of 3 is
  never a bottleneck.

### 4.8 Convergence gate in 2D (Q8)

- At convergence, `F(lambda1, lambda2) = -(gamma/(gamma-1)) * V(lambda1, lambda2)`
  plus a constant, where `gamma = (T + delta_T)/T`. F is a scalar multiple of the
  bias surface; no histogram, no binning.
- **Evaluation points are the accepted MCMC sample positions from window W4** (the
  `(lambda1, lambda2)` coordinates recorded during W4). They lie in the explored
  region by construction; the same fixed set queries both the W3 and W4 bias-surface
  snapshots. Do **not** use the particle positions (they migrate between rounds).
- For each in-scope W4 sample, `dF_j = (gamma/(gamma-1)) * |V_W4(lambda_j) -
  V_W3(lambda_j)|`, evaluating each snapshot by kernel sum via the spatial hash.
- **90% TW-mass selection:** weight each W4 sample by `exp(V(lambda_j, t_j)/kT)` (the
  bias at sampling time, stored per sample), sort descending, take the prefix covering
  >= 90% of cumulative mass; apply the gate to that subset only.
- **Criterion:** `dF_max < 2 nat` (same threshold as the 1D gate).
- Three uses of F, sharing surface-evaluation code: **movie** (fixed grid, scale V by
  `-(gamma/(gamma-1))`, mask zero-support cells), **gate** (W3/W4 snapshot delta at
  sample positions), **final reported F** (offline TP-reweighted KDE over all samples;
  use a standard Gaussian KDE kernel here, kept distinct from the SPH smoothing kernel
  `W` of the bias surface and from CUDA kernels).

### 4.9 HDF5 schema v7 and CLI (Q10)

Three-tier layout, `field_type="2d"`, schema v7, reproduced in step C1. The stored
artifact is metric-agnostic: a root `metric` attr records which `TreeMetric` produced
the distances (currently `"cbs"`), and dataset names avoid metric-specific words. Key
points:

- `namespace/taxon_names` is the root; every NJ tree is restricted to it before
  storage.
- `genes/{i}/` holds each gene once: `gene_label`, `alignment_path`,
  `alignment_sha256` (hex SHA-256 of the file), `nj_tree` (Newick, computed by Hifuku
  via DendroPy, never user-provided), and `probe/` stats. No gene data is duplicated
  across triplets.
- `anchor_graph/` holds `anchor_distances (n_genes,n_genes)`, `metric_quality`
  (pairwise quality scores; for CBS these are `B_frac`), `global_positions
  (n_genes,2)`, `laman_edges` (for 3 genes: the three edges).
- `triplets/{j}/` holds `gene_indices=[i,k,l]`, `samples/` (`lambda1`, `lambda2`,
  `z_residual`, `v_now`, `logL`, `accepted`, `chain_id`), and `bias_rounds/`
  (`positions (n_rounds+1,N_max,2)`, `weights (n_rounds+1,N_max)`, `h`). Index 0 of
  `bias_rounds` is the probe-initialized state; index r is the surface entering round r.
  `z_residual` is the raw, measure-only out-of-plane residual (Section 4.3, 4.11). No
  aggregate fidelity scalar is stored; planar fidelity is derived offline from
  `z_residual` and `v_now`.
- **Gene labels:** filename stem by default; `--relabel a,b,c` for explicit names in
  input order; `--relabel` with no argument assigns `gene_0, gene_1, ...`. Error on
  stem collision. Always store `alignment_path` and `alignment_sha256` regardless.
- **CLI:** `hifuku surface aln1.fasta aln2.fasta aln3.fasta out.h5` plus
  `inspect-surface`. NJ trees are computed, not passed.

### 4.10 TreeMetric protocol (Q11) - the distance contract

Everything outside the concrete metric module talks to this contract (Section 4.0);
nothing else may assume CBS.

```python
class TreeMetric(Protocol):
    def __call__(self, t1: HifukuTree, t2: HifukuTree) -> tuple[float, float]:
        ...  # returns (distance, quality)
```

The second return is a **quality / confidence score**: a number interpretable as
reliability, a p-value, or a likelihood-like weight (for CBS, `B_frac` in `[0,1]`; low
quality = metric saturation). Current CBS implementation: `distance = s(t1, t2)`,
`quality = B_frac(t1, t2)`. Only the concrete CBS module maintains the incremental
`A - 2B + C` device state on the GPU hot path; the contract itself is Python-layer and
covers anchor selection, metric-saturation reporting, and offline validation. A
different metric (BHV geodesic, RF-based, quartet distance, etc.) drops in without
touching the coordinate-system or schema code.

### 4.11 Out-of-plane residual as a CV-adequacy diagnostic (measure-only)

The barycentric solve (Section 4.3) yields a per-sample **out-of-plane residual**
(synonym: trilateration residual) `z = sqrt(max(0, -c))`, the distance of the sampled
tree from the anchor plane in the metric's tree-distance space. It is the embedding
distortion of a fixed-frame metric embedding, the direct cousin of MDS stress, and the
local measure of how non-flat (non-Euclidean) the sampled region of tree space is: how
badly the tree's three anchor-distances fail to be realized by any single planar point.

`z` is the a-posteriori complement to the a-priori triangle quality `Q`: `Q` judges the
anchors alone; `z` judges how well the 2D CV represents the trees that were actually
sampled. Large `z` means the CV is lossy there (many distinct trees project onto the
same `(lambda1, lambda2)`).

**Nomenclature (be precise).** Do **not** call the aggregate "variance explained": the
anchor plane is fixed, not fit to the data, so there is no eigenvalue-variance to
attribute to its axes, and `z` is a residual, not a variance. The correct framing is an
R²-like **goodness-of-fit** of the anchor-plane embedding. The reporting name is
**planar fidelity**:

```
planar_fidelity = Var_inplane / (Var_inplane + mean(z^2))
```

read as "the fraction of the sampled trees' anchor-distance structure reproduced by
their 2D coordinates" (close cousin of MDS goodness-of-fit; loosely analogous to PCA
variance explained, but the plane is anchor-fixed, not data-fit). `Var_inplane` is the
spread of the barycentric-mapped planar positions. A triplet with low planar fidelity
is a poor 2D frame (Section 4.13).

**Storage and use (Phase 7):**

- `z_residual` is written **per sample** (`triplets/{j}/samples/z_residual`), a raw
  geometric quantity with no weighting baked in.
- **No aggregate scalar is stored.** `planar_fidelity` (and any TW-weighted variant) is
  fully recomputable offline from the stored per-sample `z_residual` and `v_now` (the
  TW weight is `exp(v_now/kT)`); `inspect-surface` computes it on the fly and documents
  the weighting it uses.
- **No code path branches on `z`.** The deposit, the Metropolis acceptance, and the
  convergence gate are independent of it. Residual- and reliability-driven control is
  out of scope; its forward contract is in Section 4.13.

### 4.12 Small-triangle regime: off-chart diagnostics (measure-only, fix is out of scope)

Triangle **shape** is gated by `Q` (Section 4.1); triangle **size** is not. A small but
well-shaped anchor triangle is valid: it means the three genes have similar histories,
so their NJ trees sit close together in tree space. It is not a reason to abort.

The consequence is real, though: when the triangle is small relative to how far the
walkers roam, chains explore large regions of tree space **outside** the triangle, where
trilateration into the chart is poor (large `|lambda|`, and the fixed-frame embedding
amplifies the metric's non-flatness, so `z` grows). The 2D coordinates then map many
genuinely distinct trees into a small, distorted chart.

Phase 7 **diagnoses** this regime and does not act on it; the fix (triplet selection)
is out of scope (Section 4.13). The diagnostics below, none of which gates:

- **Triangle-to-exploration scale ratio (a-priori).** At startup, report the anchor
  triangle's intrinsic scale (e.g. its longest side `max(d12,d13,d23)`, or the
  circumradius) against each gene's probe `s_max`. This is the one legitimate use of
  `s_max` here: a reported ratio, not a gate. A ratio well below 1 flags the
  small-triangle regime before the run.
- **Per-sample GDOP (a-posteriori).** The geometric dilution of precision at each query
  (Section 4.3), the principled continuous measure of in-plane trilateration reliability;
  it grows smoothly as queries move outside the triangle.
- **Off-chart fraction (a-posteriori).** Per triplet, the fraction of samples (and the
  TW-weighted mass) with any `lambda_i < 0`, i.e. lying outside the anchor triangle. A
  simple interpretable summary of the same effect GDOP measures continuously.

All are derivable offline from data already stored (the per-sample `lambda`,
`anchor_distances`, and probe `s_max`), so they add no schema fields; `inspect-surface`
computes them on the fly. Together with metric quality and triangle quality `Q`
(Section 4.1), they give the CV-adequacy picture: gating checks on the anchors
(saturation, shape) and measure-only diagnostics on the sampled cloud, both out-of-plane
(planar fidelity / `z`, Section 4.11) and in-plane (GDOP, with off-chart fraction as a
simple summary), plus the a-priori scale ratio.

### 4.13 Out of scope, and the forward contracts

These capabilities are **not built in Phase 7**. Each names the contract that Phase 7
code must hold so the capability can be added later without rework or data migration.
Do not implement any of them now; if a step seems to require one, stop and flag it in
your pre-step summary.

- **N-gene multi-triplet surface** (MDS over a Laman rigidity graph of many overlapping
  triplets). Contract: the schema is multi-triplet from the start (`triplets/{j}/`,
  `gene_indices`, `anchor_graph/`); a single triplet is stored as `n_triplets = 1`. No
  code outside the run driver may hard-code "exactly three genes" where it reads or
  writes the schema. No triplet-selection, Laman-rigidity, or stitching logic is written.

- **Pluggable tree metrics.** Only CBS is implemented. Contract: every distance and
  quality access goes through the `TreeMetric` contract (Section 4.10); no module outside
  the CBS implementation may assume CBS. A new metric is a new implementation of the
  contract plus its own incremental GPU state, and nothing else changes.

- **Residual- and reliability-driven control** (z-weighted deposits, z-gated
  convergence, z upper walls, GDOP-weighted anything). Contract: `z_residual` and
  per-sample GDOP are stored or derivable but read by nothing that affects sampling; the
  deposit, the Metropolis acceptance, and the convergence gate must be independent of `z`
  and GDOP. This keeps every such control loop addable later with no change to stored
  data. (If a `z` wall is ever added, it must be a soft upper wall, off by default, its
  effect reweighted out: it can trap walkers behind high-`z` ridges, defeating the
  saddle-point escape the 2D CV exists for.)

- **A-priori flatness check over the probe cloud** (Schoenberg PSD test on the
  double-centered probe distance matrix). Contract: the required per-triple
  triangle-inequality guard (Section 4.2) is the only chartability check now; the probe
  cloud coordinates are stored so the fuller diagnostic can be computed offline later.

- **Triplet selection** to resolve the small-triangle regime (Section 4.12). Contract:
  Phase 7 diagnoses the regime and never acts on it; the anchors are exactly the three
  provided genes.

---

## 5. Existing code map (reuse, do not reimplement)

Read the named file when a step points to it. Do not modify frozen 1D files.

A graphify knowledge graph of `src/` is built at `graphify-out/` (18 communities over
the existing modules). To orient in an existing module before reading it in full, query
it from the repo root: `graphify query "how does AnchorTree maintain A and B"`. This is
an aid, not a restriction: you may still read `src/` files directly (unlike `prior_art/`,
which is graphify-only). The most-connected nodes (`HifukuTree`, `EigenDecomp`,
`TaxonTable`, `AnchorTree`, `init_chain_trees`, `run_chains`, `BiasGrid`) are exactly the
reuse targets below.

| Module | Provides | Use for 2D |
| - | - | - |
| `taxa.py` | `TaxonTable`, `AlignmentIndex` | shared global namespace (unchanged) |
| `alignment.py` | `load_alignment`, `peek_seq_type` | load each gene's MSA |
| `tree_io.py` | `HifukuTree`, `read_tree`, Newick writer, `restrict` | tree representation, restriction to namespace |
| `substitution.py` | `EigenDecomp`, `jc69/gtr/lg/wag/jtt` | likelihood model |
| `pruning.py` | `log_likelihood` (CPU) | CPU likelihood in the CPU reference loop |
| `gpu_pruning.py` | `log_likelihood_gpu` | GPU likelihood |
| `embedding.py` | `embed`, `TreeEmbedding`, `masked_distance`, `collective_variable` | tree-distance and embedding primitives (current metric: CBS) |
| `metadynamics.py` (frozen) | `BiasGrid`, `Trajectory` | reference only; do not modify |
| `reweighting.py` | `tiwary_weights`, `free_energy_profile` | TP weights for the final F |
| `moves.py` | `nni_move`, `branch_scale_move`, `branch_slide_move`, `spr_move` | proposals (unchanged) |
| `anchor_tree.py` | `AnchorTree` (single-anchor incremental A/B) | template for the three-anchor version |
| `chain_tree.py` | `init_chain_trees` | per-chain GPU tree state |
| `gpu_metadynamics.py` | `run_chains` | template for the GPU 2D loop |
| `field.py` (frozen) | `LikelihoodField`, `run_field`, `save/load_field` | template for `surface.py`; do not modify |
| `cli.py` | argparse CLI | extend with new subcommands only |
| `constants.py` | `DEFAULT_*` | add the new 2D constants here |
| `diagnostics.py` | `log_startup` | startup logging |
| `convergence.py` (frozen fns) | 1D gate | template for the 2D gate; add new functions |

**New modules to create** (Section 6 details each):

| New file | Role | Phase |
| - | - | - |
| `src/hifuku/nj.py` | DendroPy NJ wrapper: alignment -> Newick restricted to namespace | A |
| `src/hifuku/anchor_triangle.py` | three-anchor distance geometry, metric quality, triangle embedding + chartability guard, quality Q, barycentric solve, `TreeMetric` | A |
| `src/hifuku/kernel_particle.py` | `KernelParticleSurface`: positions/weights/h, SPH kernel, spatial hash, Laplacian, reclaim-and-insert | B |
| `src/hifuku/surface.py` | `LikelihoodSurface` dataclass, `run_surface`, `_run_surface_cpu`, `_run_surface_gpu`, `save_surface`, `load_surface` | B, C, D |
| `src/hifuku/convergence2d.py` | 2D convergence gate (W3/W4 snapshot delta at W4 sample positions) | B |
| GPU three-anchor state | either extend via new class in `anchor_triangle.py` or a new `anchor_triangle_gpu.py` | D |

---

## 6. Phases and steps

Each step: **Goal / Say first / Read / Build / Check / Gate**. "Say first" is the
content of your pre-step summary (Section 2). "Check" lists the oracle and assertions.
"Gate" is the phase-level funnel.

**Testing tools (apply where a step's Check calls for them):**

- **Property-based tests with `hypothesis`** (in `env.lock`, 6.156.6). For the geometric
  and kernel code (A2, A3, B1), assert invariants over generated inputs with shrinking,
  not only hand-picked cases. Use `hypothesis` strategies for triangles, query points,
  and particle sets; set a fixed `derandomize`/seed profile so CI is reproducible.
- **Dual numeric oracle.** Cross-check each closed-form result against an independent
  method using deps already in `env.lock`: linear trilateration against
  `scipy.optimize.least_squares`, GDOP against a finite-difference Jacobian, and (across
  Phase D) GPU against the CPU reference.
- **`compute-sanitizer`** (CUDA toolkit, `/usr/local/cuda/bin/compute-sanitizer`, no
  `env.lock` impact). Run the GPU tests under it in Phase D to catch races and
  out-of-bounds accesses in the fused NNI B-update and the per-round particle uploads.

---

### Phase 0 - Preflight (funnels all "stop and ask" to the front)

**Goal of the phase:** get citations and constants in place so no later step blocks
mid-implementation. Ends green with `constants.py` importing and a citation list
resolved.

**First action of the whole build:** create the Phase 7 progress ledger in
`CHECKPOINT.md` (format in Section 2, Wayfinding) with every step marked `todo` and
`current step: 0.1`, before starting 0.1. Keep it current from here on.

#### Step 0.1 - Enumerate and request new citations

- **Say first:** the list of prior-art references the 2D CV will cite that are not yet
  in `references/refs.bib`, and that you will stop for the human to add DOIs.
- **Read:** `references/refs.bib` (existing keys), `scripts/build_refs.sh`,
  `CONSTRAINTS.md` Section 2.
- **Build:** produce a checklist of likely-needed keys and confirm which already
  exist. Candidates to verify or request: Saitou-Nei neighbor joining
  (`saitou1987nj`); Jukes-Cantor 1969 DNA distance (`jukes1969`); Kimura 1983 protein
  distance correction (`kimura1983`); SPH smoothing kernels (Monaghan); compactly
  supported RBF (Wendland); thin-plate spline / Duchon; Wahba spline smoothing;
  geometric dilution of precision (GDOP; canonical navigation reference, e.g. Langley
  1999 "Dilution of Precision" or Parkinson & Spilker 1996, confirm and request the DOI).
  Already present and reusable: metadynamics (Laio), well-tempered (Barducci), TP
  reweighting (Tiwary-Parrinello), CBS/embedding refs. Classical MDS and Laman
  rigidity are **not** needed for Phase 7 (the 3-point triangle embedding is the law of
  cosines); defer those citations to the future N-gene phase. For each missing key,
  **stop and ask the
  human to add the DOI to `build_refs.sh`**, then run it. Do not edit `refs.bib` by
  hand, do not invent keys.
- **Check:** `scripts/build_refs.sh` runs clean; every key you plan to cite resolves.
- **Gate:** no coding step that cites a missing key may begin until this is green.

#### Step 0.2 - Add 2D constants

- **Say first:** the exact constant names, values, and one-line rationales you will
  add, and that they go only in `constants.py`.
- **Read:** `constants.py`, Section 4.5 and 4.1 and 4.8 of this plan.
- **Build:** add (names indicative, confirm against existing style):
  `BIAS_MEMBRANE_TENSION = 2.0` (with the sigma/step_size docstring from the tension
  memory), `DEFAULT_N_PARTICLES` (e.g. 256), `B_FRAC_THRESHOLD` (e.g. 0.35),
  `ANCHOR_Q_MIN` (e.g. 0.05 to 0.1, floor for the triangle quality `Q`, the
  anchor-position covariance isotropy). Reuse any existing convergence constants
  (`dF_max` = 2 nat, TW mass fraction 0.90); only add if absent, do not duplicate.
- **Check:** `python -c "import hifuku.constants"` succeeds; a unit test asserts the
  constants exist and are in-range.
- **Gate:** `constants.py` imports clean.

---

### Phase A - Foundations (pure Python, CPU, no CUDA)

These are the independently testable building blocks with golden oracles and no GPU
dependency. **Phase gate: all Phase A tests pass on CPU with no skips.**

#### Step A1 - NJ tree generation (`nj.py`)

- **Goal:** compute an NJ tree from an alignment via DendroPy, return a `HifukuTree`
  restricted to the global namespace.
- **Say first:** the distance-correction choice per data type (below), that Hifuku
  computes the corrected pairwise distance matrix and hands it to DendroPy only for the
  neighbor-joining graph step, how you convert DendroPy's tree to a `HifukuTree`, and
  how you restrict to the shared `TaxonTable`.
- **Read:** `nj.py` does not exist yet; read `tree_io.py` (`HifukuTree`, `read_tree`,
  `restrict`), `alignment.py` (patterns and pattern weights), `taxa.py`. DendroPy 5.0.8
  is installed.
- **Distance model (decided):**
  - Compute the observed p-distance per taxon pair from the compressed patterns,
    weighting by pattern counts; ignore pairwise-gapped/ambiguous columns.
  - **Nucleotide: JC69-corrected** `d = -(3/4) * ln(1 - (4/3) * p)`. Guard the domain:
    if `p >= 3/4` (saturated), cap at a large finite distance and record it as a
    saturated pair rather than producing `inf`/`nan`.
  - **Protein: Kimura (1983) correction** `d = -ln(1 - p - 0.2 * p^2)`, the
    ClustalW-standard analytic protein-distance correction. Guard the domain
    (`1 - p - 0.2 p^2 > 0`); cap saturated pairs as above. This is the amino-acid
    analogue of JC69: a single-parameter correction to p-distance, no eigendecomposition.
  - Both corrections are analytic and fast; NJ anchors are coordinate-system seeds, so
    a model-based ML pairwise distance is deliberately not used here.
- **Build:** `nj_tree(alignment, taxon_table) -> HifukuTree`. Build the corrected
  distance matrix in Hifuku, wrap it as a DendroPy `PhylogeneticDistanceMatrix`, call
  its `nj_tree()` for the neighbor-joining graph, convert the result to a `HifukuTree`,
  and restrict/relabel into the global namespace. Cite `saitou1987nj` for NJ,
  `jukes1969` for the DNA correction, and `kimura1983` (or the resolved key) for the
  protein correction, each in the docstring and at the relevant line.
- **Check (oracle):** on a tiny fixture alignment with a known NJ topology (compute by
  hand or with a trusted DendroPy-only script), assert the returned topology matches.
  Assert restriction invariance: NJ on a superset then restrict equals NJ on the
  shared taxa for those taxa (topology on shared set). Assert all leaf labels are in
  the global namespace.
- **Gate:** contributes to Phase A gate.

#### Step A2 - Three-anchor geometry (`anchor_triangle.py`, part 1)

- **Goal:** pairwise tree distances and metric-quality scores, the triangle embedding
  (with the chartability guard), and quality `Q`, with the validation checks.
- **Say first:** that you obtain distances and quality via the `TreeMetric` contract
  (current metric CBS, from `embedding.py`) rather than reimplementing, the exact
  quality formula (Section 4.1, splits not clades), and the triangle formula plus
  triangle-inequality guard (Section 4.2).
- **Read:** `embedding.py` (`embed`, `masked_distance`, and whatever exposes the CBS
  `A/B/C` quantities), Sections 4.0, 4.1, 4.2, `constants.py` for the thresholds.
- **Build:** functions to compute the `3x3` distance and quality matrices, the triangle
  positions `P1,P2,P3`, and `Q` = the eigenvalue ratio `lambda_min/lambda_max` of the
  anchor-position covariance. Include the required triangle-inequality /
  Euclidean-embeddability guard before the `sqrt` (Section 4.2). Hard errors in order:
  metric saturation, then chartability, then triangle quality (`Q < ANCHOR_Q_MIN`), each
  with the diagnostics named in Sections 4.1 and 4.2.
- **Check (oracle):** hand-constructed trees with known distances reproduce the
  distances and quality scores. A near-collinear triple triggers the quality error; a
  saturated pair triggers the metric-saturation error; a triangle-inequality-violating
  triple triggers the chartability error (imaginary `y3` is never reached); a healthy
  triple passes all. An equilateral triple gives `Q` near 1; a small but well-shaped
  triangle (uniformly scaled down) still passes `Q` (shape gated, size not). Assert
  `P1,P2,P3` reproduce the input pairwise distances (round-trip). **Property-based
  (`hypothesis`):** over generated valid triangles, `Q in (0,1]`, `Q` is invariant under
  uniform scaling and under relabeling the three anchors, and decreases toward 0 as a
  triple is driven toward collinear.
- **Gate:** contributes to Phase A gate.

#### Step A3 - Barycentric solve and `TreeMetric` (`anchor_triangle.py`, part 2)

- **Goal:** map a query tree's `(s1,s2,s3)` to `(lambda1,lambda2,lambda3)` plus the
  out-of-plane residual `z`, and define the `TreeMetric` protocol.
- **Say first:** confirm you are implementing the decided linear trilateration solve
  (Section 4.3), that the residual is `z = sqrt(max(0, -c))` and is **measure-only**
  (no code acts on it in Phase 7), that the solve is unweighted, and that anchors map
  to unit barycentric vectors with `sum(lambda) = 1` by construction.
- **Read:** Section 4.3, `embedding.py` (`collective_variable` for `s_i`), the
  `TreeMetric` definition in Section 4.10.
- **Build:** `barycentric(s1, s2, s3, triangle) -> (lambdas, z)` using the 2x2 linear
  solve and residual in Section 4.3; the `TreeMetric` Protocol and a `CBSMetric`
  implementation returning `(distance, quality)` = `(s, B_frac)` for CBS. Do not add any
  residual-driven logic.
- **Check (oracle):** anchor i gives `lambda_i = 1`, others 0, `z = 0`. The centroid
  gives `(1/3,1/3,1/3)`, `z = 0`. A point outside the triangle gives a negative lambda.
  A synthetic in-plane point round-trips exactly (`z ~ 0`). A point constructed at known
  height above the plane recovers that height as `z` within tolerance. **Property-based
  (`hypothesis`):** over generated triangles and query points, `sum(lambda) == 1` always,
  in-plane points round-trip with `z ~ 0`, and `z >= 0` always. **Dual oracle:** the
  linear solve for `X` agrees with `scipy.optimize.least_squares` on the three sphere
  equations, and GDOP agrees with a finite-difference Jacobian of the ranges.
- **Gate:** **Phase A gate - run the full suite; all Phase A tests green, no skips.**
  Append `D-xxx`, update `CHECKPOINT.md`.

---

### Phase B - CPU reference metadynamics (single triplet)

Builds the trusted CPU oracle that Phase D's GPU port will be checked against.
**Phase gate: a CPU `surface` run on toy data produces a sane 2D free-energy surface,
all Phase B tests green.**

#### Step B1 - Kernel particle surface (`kernel_particle.py`)

- **Goal:** the CS-RBF bias surface: eval, spatial hash, Laplacian, reclaim-and-insert
  deposit, well-tempered height. **CPU/NumPy first.**
- **Say first:** the class interface (`positions`, `weights`, `h`, `N_max`), the SPH
  cubic kernel and its analytic Laplacian, and the spatial-hash cell size (`h`). State
  the reclaim rule (min `|Laplacian|`) and that there is no growth phase.
- **Read:** Section 4.4, 4.5, 4.6. Do not read or import `metadynamics.py` internals
  beyond interface inspiration (it is frozen and 1D).
- **Build:** `KernelParticleSurface` with `evaluate(points)`, `deposit(point, height)`
  (reclaim-and-insert), `laplacian(i)`, spatial hash build/query, and a `snapshot()`
  returning `(positions.copy(), weights.copy(), h)`.
- **Check (oracle):** `evaluate` at a query equals a brute-force sum over all
  in-support particles (no hash). A single deposit raises the surface locally and
  integrates to about the deposit height. Reclaim selects the particle with the
  smallest `|Laplacian|`. Kernel integrates to ~1 on a fine grid. `N_max` never
  changes across many deposits. **Property-based (`hypothesis`):** over generated
  particle sets and query points, `evaluate` matches the brute-force sum; after a
  generated sequence of deposits, the reclaimed particle is the global min `|Laplacian|`.
- **Gate:** contributes to Phase B gate.

#### Step B2 - Probe seeding and surface construction

- **Goal:** seed `N_max` particle positions from a probe cloud, all weights zero.
- **Say first:** how the probe cloud is obtained for the CPU reference (a short
  unbiased walk per gene, mapped through `barycentric`), and the subsample/k-means
  choice for placement.
- **Read:** Section 4.6, `moves.py`, `pruning.py`, step A3 output.
- **Build:** a helper that runs a short unbiased probe per anchor, collects
  `(lambda1,lambda2)` samples, and seeds the surface. Store probe `s_max` and
  `delta_s_mean` for later schema `probe/` fields and for the quality check.
- **Check:** seeded positions lie within the triangle cloud; density is higher near
  vertices; all initial weights zero; count equals `N_max`.
- **Gate:** contributes to Phase B gate.

#### Step B3 - CPU 2D metadynamics loop (`surface.py`, CPU path)

- **Goal:** `_run_surface_cpu`: walkers propose moves, maintain three tree distances
  (via the metric contract; current metric CBS), compute barycentric CV, deposit into
  the kernel particle surface, accept via MH with the 2D bias, and record per-sample
  `(lambda1, lambda2, v_now, logL, accepted, chain_id)`.
- **Say first:** the loop structure (mirror `_run_field_cpu` in `field.py`), that you
  reuse `moves.py` and `pruning.log_likelihood`, how the three `s_i` are computed each
  step (recompute via `collective_variable` on the CPU path is acceptable; the fused
  incremental update is a GPU concern for Phase D), and that `v_now` is the bias
  evaluated at the accepted point at sampling time.
- **Read:** `field.py` `_run_field_cpu` (as a template, do not modify it),
  `reweighting.py`, Section 4.3, 4.4, 4.8.
- **Build:** the CPU loop producing a `LikelihoodSurface` in-memory object (dataclass
  defined here; serialization is step C1). Record the raw `z_residual` per sample (from
  step A3, measure-only). Do not compute or store an aggregate fidelity scalar (it is
  derived offline; Section 4.11) and do not add any residual-driven logic to the loop.
  Record bias-round snapshots each round via `surface.snapshot()`.
- **Check (oracle):** on a toy where the target 2D free energy is known (e.g. a
  constructed bias landscape or a very small tree set), the recovered
  `F = -(gamma/(gamma-1)) V` reproduces the known minima locations within tolerance.
  Bias grows monotonically in visited regions; acceptance rate is in a sane band;
  `sum(lambda) = 1` for every recorded sample; `v_now` matches an independent surface
  evaluation at each sample; `z_residual` is finite and non-negative for every sample.
- **Gate:** contributes to Phase B gate.

#### Step B4 - 2D convergence gate (`convergence2d.py`)

- **Goal:** the W3/W4 snapshot gate at W4 sample positions with 90% TW-mass selection.
- **Say first:** that evaluation points are the W4 accepted sample positions (not
  particle positions), the `dF_max < 2 nat` criterion, the TW-mass weighting
  `exp(v_now/kT)`, and that the gate does **not** read `z_residual` in Phase 7 (no
  z-gating; residuals are measure-only).
- **Read:** Section 4.8, `convergence.py` (1D gate as template, do not modify),
  `kernel_particle.py` snapshots.
- **Build:** `converged_2d(surface_result) -> (bool, dF_max, trigger_round)` operating
  on stored `bias_rounds` snapshots and W4 samples.
- **Check (oracle):** a synthetic run with identical W3 and W4 surfaces gives
  `dF_max ~ 0` (converged); a run with a deliberately shifted W4 surface gives
  `dF_max > 2` (not converged). The 90%-mass subset excludes low-weight tail samples.
- **Gate:** **Phase B gate - a CPU `run_surface` on three tiny alignments completes
  and yields a sane surface; all Phase B tests green.** Append `D-xxx`, update
  `CHECKPOINT.md`.

---

### Phase C - Persistence and CLI (still CPU-runnable end to end)

Makes the CPU path a real, inspectable artifact. **Phase gate: end-to-end CPU CLI run
writes a valid v7 file that loads and inspects.**

#### Step C1 - Schema v7 save/load (`surface.py`, IO)

- **Goal:** `LikelihoodSurface` dataclass plus `save_surface`/`load_surface` for the
  three-tier v7 schema (Section 4.9).
- **Say first:** the full group/dataset layout you will write, the `field_type="2d"`
  and `schema_version=7` attrs, and the SHA-256 provenance per gene.
- **Read:** Section 4.9, `field.py` `save_field`/`load_field` as a template (do not
  modify), `h5py` usage there.
- **Build:** writer and reader for `namespace/`, `genes/{i}/`, `anchor_graph/`,
  `triplets/{j}/`. Write the raw `samples/z_residual` (no aggregate fidelity scalar;
  Section 4.11). Store `alignment_sha256` via
  `hashlib.sha256(path.read_bytes()).hexdigest()`. Restrict NJ Newick to the namespace
  before writing.
- **Check (oracle):** round-trip - build a small `LikelihoodSurface`, save, load, and
  assert deep equality of all arrays and attrs (positions, weights, lambdas,
  `z_residual`, v_now, gene labels, hashes, anchor positions).
  Assert `schema_version == 7` and
  `field_type == "2d"`. Assert `load_field` (1D) still rejects or ignores v7 cleanly
  (it must not crash the frozen path; if separation is needed, document it).
- **Gate:** contributes to Phase C gate.

#### Step C2 - `hifuku surface` subcommand (`cli.py`, CPU path)

- **Goal:** the CLI end to end on CPU: alignments in, v7 file out.
- **Say first:** the argument surface (variadic alignments plus output; `--relabel`
  with optional value via `nargs="?"`; `--device cpu` default; metadynamics flags
  reused from `run`), and the label rules (stem default, collision error).
- **Read:** `cli.py` (`_cmd_run`, `_build_parser`), Section 4.9, step C1.
- **Build:** `_cmd_surface`, a `surface` subparser, label resolution, NJ computation
  per gene, anchor validation (Phase A checks), CPU run, save. `--relabel`:
  `None` -> stems (error on collision); `""` -> `gene_0..`; non-empty -> split and
  length-check.
- **Check (oracle):** `hifuku surface a.fasta b.fasta c.fasta out.h5 --device cpu` on
  tiny fixtures exits 0 and writes a loadable v7 file. `--relabel x,y` on three files
  errors on length mismatch. Stem collision errors clearly.
- **Gate:** contributes to Phase C gate.

#### Step C3 - `inspect-surface` subcommand

- **Goal:** human-readable and `--json` summary of a v7 file.
- **Say first:** the fields you will report (genes, labels, hashes, anchor Q and metric
  quality (B_frac for CBS), per-triplet sample counts, convergence status, **planar
  fidelity** computed on the fly from `z_residual` and `v_now`, and the small-triangle
  diagnostics from Section 4.12: per-sample GDOP (in-plane reliability, Section 4.3), the
  off-chart fraction (share of samples with any `lambda_i < 0`), and the
  triangle-to-exploration scale ratio, all derived on the fly from stored samples,
  `anchor_distances`, and probe `s_max`, measure-only, shown next to the a-priori
  triangle quality `Q`, with the weighting you use documented).
- **Read:** `cli.py` `_cmd_inspect` as template, step C1 loader.
- **Build:** `_cmd_inspect_surface` and subparser.
- **Check:** inspect the file from C2; assert the reported gene count, labels, and
  triplet count match; `--json` parses.
- **Gate:** **Phase C gate - full CPU pipeline (CLI -> v7 -> inspect) green.** Append
  `D-xxx`, update `CHECKPOINT.md`. This is a natural human-review and possible
  tag point.

---

### Phase D - GPU port (parity against the CPU oracle)

Now that a trusted CPU reference exists, port to CUDA and prove parity. GPU tests use
`cuda_required = pytest.mark.skipif(not cuda.is_available())` (a GPU is present on this
machine, so they will run). Run the GPU tests under `compute-sanitizer` (see Section 6
Testing tools) to catch races and out-of-bounds in the new kernels. **Phase gate: GPU
run matches CPU reference within float32 tolerance on a fixed seed, and the GPU tests
pass clean under `compute-sanitizer`.**

#### Step D1 - Three-anchor GPU state (B1/B2/B3, fused NNI)

- **Goal:** maintain `B1[M], B2[M], B3[M]` (float32) and `A[M]`, with `C1,C2,C3`
  constants, updated by a single fused post-order NNI traversal.
- **Say first:** how you extend the single-anchor `anchor_tree.py` / `chain_tree.py`
  pattern to three anchors, the separated-array layout (Section 4.7), and that
  Felsenstein dominates so the 3x B-update is free.
- **Read:** `anchor_tree.py`, `chain_tree.py`, `gpu_metadynamics.py` (the existing
  incremental A/B update and NNI traversal), Section 4.7. Consult `prior_art` only via
  graphify if needed.
- **Build:** the three-anchor device state and the fused B-update kernel.
- **Check (oracle):** after an identical sequence of moves from an identical seed, the
  GPU `B1,B2,B3` match the CPU reference's recomputed values within float32 tolerance.
  Test each move type (NNI, scale, slide, SPR).
- **Gate:** contributes to Phase D gate.

#### Step D2 - GPU kernel particle evaluation

- **Goal:** evaluate `V(lambda1,lambda2)` on device from `positions/weights/h` with a
  read-only spatial hash per round; deposits stay CPU-side between rounds.
- **Say first:** the device data layout for particles and hash, that the deposit
  (reclaim-and-insert) runs on the CPU at the round sync point and pushes updated
  arrays, and one CPU-GPU transfer of the compact `N_max` arrays per round.
- **Read:** `kernel_particle.py` (CPU version), Section 4.4, 4.7.
- **Build:** a device evaluation kernel and the per-round hash upload.
- **Check (oracle):** GPU `evaluate` matches CPU `evaluate` for the same particle set
  and query points within float32 tolerance.
- **Gate:** contributes to Phase D gate.

#### Step D3 - GPU 2D metadynamics loop (`surface.py`, GPU path)

- **Goal:** `_run_surface_gpu` mirroring `run_chains`, producing the same
  `LikelihoodSurface` structure as the CPU path.
- **Say first:** that you reuse `run_chains`'s round/step structure and
  `log_likelihood_gpu`, swapping the 1D bias grid for the kernel particle surface and
  the scalar CV for the three per-anchor distance scalars (for CBS, the B-terms) plus
  the barycentric solve; and the parity tolerance you will require.
- **Read:** `gpu_metadynamics.py` `run_chains`, `field.py` `_run_field_gpu` (template,
  do not modify), steps D1, D2, B3.
- **Build:** the GPU loop and its wiring into `run_surface(device="cuda")`.
- **Check (oracle):** on a fixed seed and toy dataset, the GPU sampled `(lambda1,
  lambda2)` distribution and recovered `F` agree with the CPU reference within
  tolerance (not bit-exact; float32). Bias-round snapshots have matching shapes.
  Acceptance rates agree within a few percent.
- **Gate:** contributes to Phase D gate.

#### Step D4 - Wire GPU into CLI

- **Goal:** `hifuku surface ... --device cuda` runs the GPU path end to end.
- **Say first:** the one-line CLI change and that CPU remains the default.
- **Read:** `cli.py` step C2 output.
- **Build:** route `--device cuda` to `_run_surface_gpu`.
- **Check (oracle):** GPU CLI run writes a v7 file whose `inspect-surface` output
  matches the CPU run's structure; a `skipif(not cuda)` guard protects the test.
- **Gate:** **Phase D gate - GPU/CPU parity green, GPU CLI green, and GPU tests clean
  under `compute-sanitizer`.** Append `D-xxx`, update `CHECKPOINT.md`.

---

### Phase E - Integration, validation, tag

**Phase gate: real-data smoke passes, full suite green, Phase 7 tagged v0.7.0.**

#### Step E1 - Real-data smoke and free-energy sanity

- **Say first:** the three real gene alignments you will use (from `datasets/`) and
  the sanity checks (surface has structure, convergence gate reports a value, anchors
  validate).
- **Read:** `datasets/`, prior validation notebooks for expectations (do not modify
  `hifuku_validation.py`).
- **Build:** a smoke test running a short `surface` job on real small alignments.
- **Check:** run completes, writes v7, inspects; `Q` and the metric quality scores are
  healthy; the gate returns a finite `dF_max`.
- **Gate:** contributes to Phase E gate.

#### Step E2 - Movie and final-F helpers (offline)

- **Say first:** the two offline functions - grid movie frames (`V` scaled by
  `-(gamma/(gamma-1))`, zero-support masked) and the TP-reweighted KDE final `F`
  (Section 4.8) - and that these read a saved v7 file.
- **Read:** Section 4.8, `reweighting.py`.
- **Build:** `movie_frames(surface)` and `final_free_energy(surface)` as offline
  utilities (no change to the run loop).
- **Check:** frames have the fixed grid shape across rounds; masked cells are where
  support is zero; final `F` minima coincide with the bias-derived minima.
- **Gate:** contributes to Phase E gate.

#### Step E3 - Docs and bibliography

- **Say first:** the README bibliography entries and any `docs/` additions.
- **Read:** `README.md` bibliography section, `CONSTRAINTS.md` Section 2.2.
- **Build:** cite every new reference used (keys from Phase 0), add a short `docs/`
  page describing the 2D CV and schema v7.
- **Check:** every citation key used in new code resolves in `refs.bib` and appears in
  the README bibliography.
- **Gate:** contributes to Phase E gate.

#### Step E4 - Final gate and tag

- **Say first:** the full test count, that nothing is skipped that a present GPU could
  run, and the intended tag.
- **Read:** `CHECKPOINT.md`, `DECISIONS.md`, `HIFUKU_AGENT_PROMPT.md` Section 3
  (versioning) and Section 4.
- **Build:** finalize `CHECKPOINT.md` (Phase 7 complete), ensure all `D-xxx` entries
  are recorded.
- **Check:** entire suite green, no red or skipped-where-runnable tests.
- **Gate:** tag `v0.7.0`; verify `python -c "import hifuku; print(hifuku.__version__)"`
  matches. **Test before tag: do not tag on a red or skipped suite.**

---

## 7. Test gate summary

| Phase | Gate condition | Oracle |
| - | - | - |
| 0 | constants import; citations resolved | build_refs.sh |
| A | NJ, geometry, barycentric green (CPU, no skips) | hand-computed small trees |
| B | CPU `surface` yields sane 2D F; gate works | known toy landscape |
| C | CLI -> v7 -> inspect, full CPU pipeline | round-trip equality |
| D | GPU == CPU within float32 tol; clean under compute-sanitizer | the CPU reference itself |
| E | real-data smoke; full suite green | datasets/, prior validation |

The CPU reference (Phases B, C) is deliberately the oracle for the GPU port (Phase D):
that is the funnel. Do not port to GPU before the CPU path is trusted.

---

## 8. Symbol and terminology reference

- `r1, r2, r3` - the three anchor trees (NJ trees of three genes).
- split / bipartition - an unrooted-tree branch; the object a tree metric compares.
  Never "clade" (a rooted concept).
- `s1, s2, s3` - tree distances from a query tree to the three anchors (via the metric
  contract; current metric CBS).
- `P1, P2, P3` - anchor positions in the 2D triangle embedding (a local Euclidean chart).
- `(lambda1, lambda2, lambda3)` - barycentric CV; `lambda3 = 1 - lambda1 - lambda2`.
- metric quality - a metric-supplied reliability / confidence score; low quality =
  metric saturation (distinct from substitution saturation). For CBS this is `B_frac`
  in `[0,1]`.
- `Q` - triangle quality = `lambda_min/lambda_max` of the anchor-position covariance, in
  `(0,1]`; scale-invariant, pivot-independent, `1` at equilateral, `0` at collinear; the
  a-priori GDOP proxy. Gated at `ANCHOR_Q_MIN`. Triangle *size* is not gated (Section 4.12).
- GDOP - geometric dilution of precision; per-sample in-plane trilateration reliability
  (Section 4.3), the companion to the out-of-plane residual `z`. Measure-only, offline.
- off-chart fraction - measure-only: share of samples with any `lambda_i < 0` (outside
  the triangle); a simple summary of the effect GDOP measures continuously. Offline.
- `z` / `z_residual` - per-sample out-of-plane residual `sqrt(max(0, -c))` (trilateration
  residual); distance of a sampled tree from the anchor plane. Stored raw, measure-only.
- planar fidelity - `Var_inplane / (Var_inplane + mean(z^2))`; a-posteriori CV-adequacy
  goodness-of-fit. Not stored; derived offline from `z_residual` and `v_now`. Not
  "variance explained" (the anchor plane is fixed, not data-fit).
- `V(lambda1, lambda2)` - kernel particle bias surface (CS-RBF, **not** NURBS).
- `a_i, c_i, h` - particle weight, position, support radius.
- `v_now` - bias at a sample's position at its sampling time (stored per sample).
- `gamma` - well-tempered bias factor `(T + delta_T)/T`; `F = -(gamma/(gamma-1)) V`.
- W3, W4 - the third and fourth (last) quarter-run time windows for the gate.
- `N_max` - fixed particle budget (`DEFAULT_N_PARTICLES`).
- "kernel particle surface" / "CS-RBF surface" - the required terms for the bias
  representation. Never write bare "NURBS".
- kernel (always qualify) - "CUDA kernel" (device function), "SPH smoothing kernel"
  (`W`, bias-surface basis), or "KDE kernel" (final-F density estimate). Never bare.
- chart / sketch - the anchor plane is a local Euclidean chart of non-Euclidean
  (CAT(0) / Hadamard / BHV) tree space, not the space itself.

---

## 9. What to do when stuck

- A design detail is ambiguous: state your interpretation in the step summary and
  proceed; the user can correct without halting.
- A citation key is missing: stop, ask the human to add the DOI to `build_refs.sh`.
- An import fails: stop and report; never touch `env.lock`.
- You need prior art: `cd prior_art/{name} && graphify query "..."`; never grep it.
- You need to understand an existing `src/` module: `graphify query "..."` from the repo
  root (graph in `graphify-out/`, Section 5) to orient before reading it in full.
- Unsure where you are (after a reset, or after a detour): run the cold-start procedure
  (Section 2, Wayfinding). Trust the tests and `CHECKPOINT.md`, not memory.
- A side-quest appears: log it under `detours` in the ledger against the current step ID;
  the step is done only when its Gate passes (Section 2, Wayfinding).
- Context nearing ~150k tokens: update the progress ledger, then checkpoint, commit, and
  reset (Section 4 of the agent prompt). `CHECKPOINT.md` and `DECISIONS.md` carry state
  across the reset.
