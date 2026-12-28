# The Branch-Score Metric

Hifuku places trees on a chart by their distances to the chart's three anchor
trees, and so the distance decides which trees compete for a niche. Hifuku
offers two distances. The [quartet metric](quartet-metric.md) is the default.
The branch-score metric, described here, is the other: it combines the
difference in branch lengths with the difference in topology under one
weight. A framework uses it when its plan names it, or with
`--metric branch_score` on the command line, and a stored file that names no
metric is a branch-score file. The theory overview
([Section 3](index.md#3-the-distance-between-trees)) gives the properties
that the chart needs from either distance.

## Computing the distance

### Assembled from published distances

Restrict both trees to the taxa they share, and rescale each so that its
squared branch lengths, terminal branches included, sum to one. The squared
distance is the weighted mean of two published distances: half the squared
Kuhner-Felsenstein branch-score distance between the rescaled trees, with
weight one minus \( w \), and the normalized Robinson-Foulds distance (the
Robinson-Foulds distance divided by its largest value on the shared taxa),
with weight \( w \).

### Computed from the trees

**Inputs.** Two unrooted trees with branch lengths, and the weight \( w \),
between 0 and 1, that sets topology against branch length.

**Construction.**

1. Find the taxa that both trees hold, and count them. When the two trees hold
   different taxa and fewer than `METRIC_MIN_SHARED_TAXA` are shared, stop:
   the distance is not defined.
2. Restrict each tree to the shared taxa. The length of each split of a
   restricted tree is the sum of the lengths of the branches of the full tree
   that give that split. Every branch counts, the terminal branches included.
3. List every split that occurs in either restricted tree, and write each tree
   as a vector of the lengths of those splits, with zero for a split that the
   tree does not have.
4. Compute the squared length of each of the two vectors, and their inner
   product.
5. Compute the length term: one minus the cosine of the angle between the two
   vectors, which is their inner product divided by the product of their
   lengths.
6. Compute the Robinson-Foulds distance, the number of splits that one
   restricted tree has and the other does not.
7. Compute the topology term: the Robinson-Foulds distance divided by the
   largest value it can take on the shared taxa, which is twice their number
   less six.
8. Add the length term, weighted by one minus \( w \), to the topology term,
   weighted by \( w \). The sum is the squared distance.

**Result.** The distance, which is the square root of the squared distance.
With it the metric returns the quality of the pair, \( B_\mathrm{frac} \):
twice the inner product of the two vectors divided by the sum of their
squared lengths.

## 1. Definition

Two trees are compared on the \( m \) taxa they share:

$$d^2 = (1 - w)\left(1 - \frac{B}{\sqrt{A\,C}}\right)
      + w\,\frac{\mathrm{RF}}{2m - 6}$$

The length term derives from the branch score of Kuhner and Felsenstein (1994):
the sum, over splits, of the squared differences of the lengths of each split,
which is the squared Euclidean distance between the two trees' split-length
vectors. Later work uses its square root as a distance between trees, the branch
score distance, which the phangorn package computes as `KF.dist`, the
Kuhner-Felsenstein (KF) distance.
Hifuku's length term is a normalized branch score, defined below. Trees are
unrooted, so a branch is a split of the taxa. Each
tree is a vector of split lengths over the splits that appear in either tree,
restricted to the shared taxa, with an absent split counting as zero length.
\( A \) and \( C \) are the squared lengths of the two vectors and \( B \) is
their inner product. The term \( 1 - B/\sqrt{AC} \) is half the squared distance
between the two vectors scaled to unit length: it compares how the two trees
distribute length over their splits, and it does not change when the branch
lengths of either tree are scaled.

The **Robinson-Foulds** count (RF) is the number of splits present in one tree
but not the other, the purely topological distance. For two binary trees on
\( m \) taxa it is at most \( 2(m - 3) \), so the topology term is the fraction
of the largest possible disagreement.

The weight \( w \in [0, 1] \) sets topology against branch length: at
\( w = 0 \) the metric is the length term alone, at \( w = 1 \) it is the
topology term alone. The default is \( w = 0.5 \) (`METRIC_W`), which gives the
two terms equal coefficients in \( d^2 \). Their shares of a chart position
still differ, because each share follows the spread of its term over the trees
of a gene.

## 2. Properties

### 2.1 Range

Both terms lie in \( [0, 1] \) for every pair of trees, whatever the taxon
count, so \( w \) means the same thing on every data set and no two trees are
further apart than 1.

### 2.2 Euclidean geometry on one taxon set

On one taxon set, \( d^2 \) is the squared distance between two concatenated
vectors: the unit-length split-length vector scaled by \( \sqrt{(1 - w)/2} \),
and the split-indicator vector scaled by \( \sqrt{w/(2m - 6)} \). So on any set
of trees over one taxon set \( d \) is a Euclidean distance, and by Gower's
condition the double-centered matrix of \( -d^2/2 \) is positive semi-definite.
Trees on different taxon sets, compared pair by pair on the taxa each pair
shares, are not covered: pairwise restriction can break the identity of
indiscernibles and the triangle inequality.

## 3. Metric saturation and the quality \( B_\mathrm{frac} \)

Alongside each distance the metric returns a **saturation score**
\( B_\mathrm{frac} = 2B/(A + C) \in [0, 1] \): 1 for identical trees, near 0
when the two trees share so few splits that their branch-score distance has
lost resolution. This is *metric saturation*, a property of the tree pair under
the branch-score metric, and is distinct from substitution saturation, which is
a property of the sequence model. The chart rejects anchor pairs whose
\( B_\mathrm{frac} \) falls below a floor (`B_FRAC_THRESHOLD`) before any
sampling starts (theory overview, Sections 4 and 8.2). The floor only has to
catch a degenerate pair: \( B_\mathrm{frac} \) is written to every survey file
as the per-pair quality matrix, so a reader judges a marginal pair from the
recorded value.

## 4. The resonant cell

The topology term of the branch score takes a step at each interchange, and
this step sets the default cell side of a branch-score survey (theory
overview,
[Section 5.1](index.md#51-niches-cells-of-a-grid-of-barycentric-coordinates)).
With `cell = "auto"`, the side is the **resonant cell**: the side that one
nearest-neighbor interchange crosses on the chart of the gene
(`hifuku.anchor_triangle.resonant_cell`). A factor
`resonance` scales it. At 1, an interchange crosses about one cell, which is
as coarse as the grid may be; below 1, the survey resolves more finely and
takes more interchanges to cross a cell.

A cell wider than the step of an interchange is a cell that an interchange
cannot leave, and the step falls as one over the taxon count, so no fixed
width serves trees of every size. A prune-and-regraft can cross many cells at
once, so no width resolves both topological moves. The resonant cell resolves
the interchange. The step of each move across the chart, its fall with the
taxon count, and the side at which one interchange crosses one cell are
derived in `docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py`.

A niche therefore spans about one topology move, and the trees it holds can
differ in topology. Measured as a tree distance, that span is wide by design.
Each split that a move replaces adds \( w / (m - 3) \) to \( d^2 \), so two
trees with equal branch lengths that differ by one interchange are
\( \sqrt{w / (m - 3)} \) apart: 0.104 for 49 taxa at \( w = 0.5 \). The
default cell side also takes the whole of a displacement as charted, and the
chart records only a share of it, so one cell side spans an interchange or
more. Both points are derived in
`docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py`, steps 4, 5
and 8.

In a survey of the ten *Nucleocytoviricota* core genes with the branch-score
metric (LG model, 600,000 variations per gene, CUDA on the NVIDIA GB10,
December 2026), the median tree distance between elites within one cell side
of each other on the chart was 41% to 56% of the median distance between all
elites of the gene. An archive holds one elite per niche, so these are elites
of neighboring niches. Their distance is topological. The median
Robinson-Foulds count was 2 to 10, that is, one to five interchanges. The
length term held 4% to 13% of the squared distance, and 6% to 36% of the pairs
had one topology. For every gene, the median distance was less than 9% above
the distance that the topology term alone gives at the median count. One
interchange alone was 24% to 40% of the median distance of the gene. Within an
eighth of a cell side, 70% to 100% of the pairs had one topology, and the
ratio was 0.03 or less.

The quartet metric changes continuously through an interchange, so it has no
such step, and a quartet survey uses a fixed cell instead
([The Quartet Metric, Section 7.4](quartet-metric.md#74-the-cell)). A
comparison of a quartet survey with a branch-score survey must state the cell
of each.

!!! info "Sources"
    - Kuhner, M. K., & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms. *Molecular Biology and Evolution*, **11**(3), 459-468. (branch-score distance)
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040126)
    - Robinson, D. F., & Foulds, L. R. (1981). Comparison of phylogenetic trees. *Mathematical Biosciences*, **53**(1-2), 131-147. (topological distance)
    - [:material-lock: DOI](https://doi.org/10.1016/0025-5564(81)90043-2)
    - Gower, J. C. (1966). Some distance properties of latent root and vector methods used in multivariate analysis. *Biometrika*, **53**(3-4), 325-338. (necessary and sufficient condition for a distance matrix to embed in real Euclidean space)
    - [:material-lock: DOI](https://doi.org/10.1093/biomet/53.3-4.325)
    - [:material-note-text-outline: Kuhner & Felsenstein 1994](literature/kuhner1994.md) · [:material-note-text-outline: Robinson & Foulds 1981](literature/robinson1981.md) · [:material-note-text-outline: Gower 1966](literature/gower1966pcoa.md)
    - The form of the metric, its geometry on one taxon set, its `w`-limits, its invariance under branch rescaling and the bound `d <= 1` are verified in `docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py`.  The RF shared-split identity and the range of the topology term are verified in `docs/theory/algebra/robinson1981rf-shared-count.py`, the failure of pairwise restriction across taxon sets in `docs/theory/algebra/kuhner1994-robinson1981-leaf-set-restriction.py`, and the step of one interchange in `docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py`.
    - [:material-code-tags: `BranchScoreMetric`][hifuku.metric.BranchScoreMetric]
