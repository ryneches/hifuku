# PLAN_ORDINATION.md: cartographic ordination of NCLDV marker tree-space

Status: design (brainstormed 2026-08-12). Offline analysis. Does not touch the
Hifuku engine (no float32/GPU/`env.lock` impact).

## 1. Problem

A shared 2D chart is a projection of high-dimensional tree-space. The earlier
anchor-graph "flattening" work optimized metric stress. Two findings from the
`notebooks/elites.py` session show that this objective is wrong for our purpose:

- **Stress over retained edges is an edge-count artifact.** A minimal rigid
  (Laman, 2n-3 edge) graph realizes its own edges to near-zero stress even on
  non-Euclidean data, so "stress ~0.001" measured nothing. Honest reconstruction
  error over all pairwise distances did not improve as edges were dropped.
- **The classical-MDS spectrum of the anchor distance matrix is all-positive**
  (Schoenberg satisfied): the marker distances are Euclidean-embeddable but need
  about 5 to 6 dimensions. The top two axes capture 62% of the variance. The 2D
  floor is therefore a linear dimensionality limit, not curvature.

Minimizing distance stress can also **fold** distant trees onto the same patch of
plane. For overlapping likelihood landscapes that produces false overlap. The
design target is not distance fidelity.

## 2. Objective and criteria

Preserve the topology of the surveyed tree cloud, and make the unavoidable metric
distortion legible rather than hidden.

- **Maximize trustworthiness `T(k)`** (no false neighbors, controls false-positive
  landscape overlap) and **continuity `C(k)`** (no missed neighbors, controls
  false-negative overlap). Fixed neighborhood `k` (start `k = 15`).
- **No shadowing** (no non-injective folding) is the hard constraint. Shadowing is
  reported as a field over the chart, not a single scalar.
- **Metric shape, area, and distance distortion are acceptable** when drawn as an
  overlay, the way a graticule or Tissot indicatrix lets a reader compensate on a
  map projection.
- All measurement is on the **dense surveyed cloud**, not the 10 anchor trees. Ten
  points cannot reveal folding.

## 3. Components

Five pure-function units, each independently testable. Data flow:
`archives -> D -> intrinsic_dim -> embed -> overlay -> report`.

1. **`cloud`**: assemble elite trees from the per-gene archives into one tree set,
   build the `N x N` CBS+RF distance matrix `D`, carry per-point provenance.
2. **`intrinsic_dim`**: estimate the intrinsic dimension of the cloud and decide
   the embedding branch (single chart vs atlas).
3. **`embed`**: the branch-selected embedding plus its out-of-sample operator.
4. **`overlay`**: the graticule. A Tissot-style distortion indicatrix plus the
   shadowing (false-positive) and tearing (false-negative) risk fields.
5. **`report`**: figures, the numeric honesty report, and a `DECISIONS.md` entry
   recording the branch taken and why.

## 4. Data collection (settled)

### 4.1 Chart-assignment rule

For every triad `i` of marker NJ trees, and every gene `j` not in the triad,
score the pair `(Q(i), r(j,i))` where:

- `Q(i)` is the triangle quality of the anchor triple.
- `r(j,i) = z(j,i) / mean_intra(i)` is the out-of-plane residual `z` of gene `j`'s
  NJ tree on triad `i`'s plane (via `anchor_triangle.barycentric`), normalized by
  the mean of the triad's three side lengths so the ratio is dimensionless and
  comparable across triads of different scale.

Fix a quality threshold `Q*` and a label cutoff `ρ`. For each gene `j`:

1. If `j` is a vertex of a good triangle (`Q >= Q*`), survey `j` on the
   highest-`Q` good triangle it belongs to. *(easy)*
2. Otherwise survey `j` on the good triangle with the smallest external ratio
   `r(j,i)`. *(decoupling: a good plane the gene is not a vertex of)*
3. Label the placement `chartable` if `r < ρ`, else `expected-fail`. Nothing is
   excluded. An `expected-fail` placement is retained on its best available chart
   as a positive control for the overlay diagnostics.

### 4.2 Result at `Q* = 0.5`, `ρ = 1.0`

Four charts, ten gene-surveys:

| chart (triad)                 | Q    | genes surveyed                                  |
|-------------------------------|------|-------------------------------------------------|
| capsid-polinto, tf2s, vltf3   | 0.60 | capsid-polinto, tf2s, vltf3                     |
| capsid, tf2s, vltf3           | 0.58 | capsid, rnapol1, primase (r=1.44, expected-fail)|
| pATPase, rnapol2, tf2s        | 0.54 | pATPase, rnapol2, pATPase-polinto (r=0.41)      |
| dnapol, pATPase, tf2s         | 0.53 | dnapol                                          |

`rnapol1` (r=0.44) and `pATPase-polinto` (r=0.41) are decoupling cases: charted on
a good triangle they are not vertices of. `primase` is the retained failure case:
its NJ tree sits farther off every good plane than the triangle is wide.

### 4.3 Survey parameters

Reuse the validated NCLDV settings for every survey: `model = LG`, `cell = 0.02`,
`n_iters = 1_000_000`, `seed = 0`, logL-gated domain.

**Budget gate.** Time one `cell = 0.02` survey and extrapolate to ten before
committing the batch.

### 4.4 Cloud assembly

Union the ten archives' elite trees. Deduplicate: drop a tree whose nearest
retained neighbor is closer than `ε` in CBS+RF, with `ε` set to a small fraction
(start 0.05) of the median nearest-neighbor distance in the union. Stratified
subsample to `N ≈ 2000` (proportional per gene, so no gene dominates the `O(N^2)`
distance matrix). Build `D` from `CBSMetric.for_anchors(all 10
markers, w = 0.5)`, the same normalization as the anchor-graph analysis. Keep the
`(gene, chart, r-label)` provenance for each point, and store the `(Q, r)`
chartability table as a diagnostic.

## 5. Intrinsic-dimension test and branch decision

On the cloud distance matrix `D`:

- **Isomap residual variance `R(d)`** for `d = 1..8`; locate the elbow.
- **Two-nearest-neighbor (Facco) intrinsic-dimension estimate** as an independent
  cross-check.
- **Trustworthiness and continuity** `T(k), C(k)` of the best 2D embedding.

Decision rule:

- If intrinsic dimension is at most about 2 **and** 2D `T, C >= 0.95`, take
  **branch A** (single global chart is viable).
- Otherwise take **branch B** (atlas of local charts), and quantify the residual
  shadowing that a single chart would force.

**Chart-invariance control.** Re-survey a small number of genes that sit in more
than one good triangle on a second good chart, and confirm the intrinsic-dimension
estimate and local neighborhoods do not move with the chart. If they do, the cloud
is a chart artifact and the test is unsound; stop and reconsider.

## 6. Embedding branches (implement only the selected one)

- **Branch A, single global topological embedding.** Isomap or diffusion map on
  `D`, with Nystrom out-of-sample for dropping in non-anchor genes, plus the
  overlay of Section 7. Chosen if the cloud is intrinsically near-2D.
- **Branch B, atlas of local injective charts.** Formalize the per-gene chart
  assignments of Section 4 as an atlas: each local chart is metric within its
  triad, overlaps are stitched by shared genes, and out-of-sample placement is the
  existing barycentric drop-in. Each chart carries its own overlay. Chosen if the
  cloud is intrinsically high-dimensional, which the 5 to 6 dimensional spectrum
  already suggests.

## 7. Overlay (the graticule)

Fields over the chart plane, computed from the embedding and `D`:

- **Distortion indicatrix.** Local Jacobian of the map, drawn as Tissot ellipses or
  a deformed graticule, so the reader can compensate for local scale and
  anisotropy.
- **Shadowing field (false-positive risk).** Local trustworthiness: the fraction of
  chart-neighbors that are far in tree-space. High values mark folding; do not read
  overlap there.
- **Tearing field (false-negative risk).** Local continuity: pairs close in
  tree-space but far on the chart. High values mark hidden real overlap.

`primase` is the positive control: its `expected-fail` placement must produce a
high shadowing signal. A detector that stays quiet on primase is broken.

## 8. Report

Per chart: the embedding figure, the three overlay fields, the numeric `T, C`
scores, and the chartability table. A `DECISIONS.md` entry records the branch
taken, the thresholds `Q*` and `ρ`, and the intrinsic-dimension estimate.

## 9. Testing

- **Swiss roll** (true 2-manifold in R^3): `intrinsic_dim` must report about 2,
  Isomap must unroll it with high `T, C`, and the shadowing field must be near
  zero.
- **5D Gaussian blob**: `intrinsic_dim` must report about 5, and any 2D embedding
  must show a high shadowing field. This validates the detector itself.
- **`T, C`** checked against the scikit-learn reference where available.
- **primase** is the real-data positive control for the shadowing field.
- **Prototype first** on the existing demo archives (geneA/B/C, already in the
  kernel) to validate the whole `cloud -> D -> intrinsic_dim -> overlay` pipeline
  for free before spending GPU on the NCLDV surveys.

## 10. Scope and non-goals

- Implement the test, the overlay, and the one embedding branch the test selects.
  Do not build both branches or any interactive atlas UI.
- Pure NumPy and scikit-learn. Offline analysis only; no engine, GPU, or
  `env.lock` changes.
- Charts stay exactly three anchors. This work lays out charts together; it does
  not change how a single chart is surveyed.

## 11. Open risks

- Survey wall-time is unmeasured; the budget gate in 4.3 must pass first.
- `Q*` and `ρ` are defaults, not tuned; the chartability table exposes their
  sensitivity.
- Branch A viability is unknown until the intrinsic-dimension test runs; the
  design carries both branches at the interface level for that reason.

## 12. Execution methodology

The plan is worked through in a dedicated marimo notebook,
`notebooks/ordination.py`, driven with the marimo-pair workflow so the human
stays in the loop at every step.

- **One section per plan step.** Sections 4 through 9 above each become a labeled
  section of the notebook, in order.
- **One cell per question.** Each distinct question within a step is a single
  cell. Write it, run it, and pause for joint review before the next cell. No
  batching and no background verification.
- **Analytic questions use SymPy.** Derive and verify the result symbolically,
  then render both the question and the result in the notebook's LaTeX math mode
  (`mo.md` with `$...$` and `$$...$$`, using `sympy.latex`). Any algebra that then
  enters code or prose is also saved as a standalone SymPy script under
  `docs/theory/algebra/` per the project rule.
- **Data and statistical questions use short tables and small charts.** Report a
  compact table or a single focused figure, not a wall of numbers.
- **The notebook is the record.** Its sections and their outputs are the running
  account of how the plan was executed and what each step concluded.
