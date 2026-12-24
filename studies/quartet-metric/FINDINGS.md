# Quartet metric: findings so far

This note records what the quartet metric study has measured, in the order
the measurements were made. It is a working record, and the study has not
passed its decision point. The README gives the script and the run of each
measurement. Each finding lists the derivation that interprets it, when one exists. The
derivations are in `docs/theory/algebra/`.

All measurements so far use the *Nucleocytoviricota* run
`studies/ncldv-ordination/results_survey/20261218T181649Z-all-anchors`. Its
trees have m = 49 taxa, so there are C(49, 4) = 211,876 quartets. Any count
of quartets below holds for m = 49 only, unless the text says otherwise.

The adopted scaled length is x = k_F·c/s̄, with s̄ the mean total quartet
length (see "Tree-scaled length" below). Every measurement in this note,
except the comparison in that section, was made under the earlier form
x = x*·c/c̄, with c̄ the mean central length. The measurements stay as they
were made. Where a claim depends on the denominator, the section says so.
The largest change is to pendant edges: under the adopted form a pendant
length enters s̄, so a slide on a pendant edge changes the x of every quartet.
The move-step results ("Surprise: slides on pendant branches do not move the
chart position" and every section after it) need remeasuring under the
adopted form before the steering work uses them.

## The metric

Each quartet of taxa gets a distribution over its three resolved types,
π = (f, (1 − f)/2, (1 − f)/2), with f = 1 − (2/3)e^(−x). Here x is the
length of the central path of the quartet. The squared distance between two
trees is the mean Jensen-Shannon divergence, in bits, over a fixed set of
quartets. On a fixed index set, the square root of this mean embeds in a
Hilbert space, so it is a metric
(`endres2003metric-lin1991divergence-quartet-jsd.py`).

## Branch lengths as substitution counts carry no length information

With x equal to the central path length in substitutions per site, the x
values of the NCLDV elites are in the hundreds when multiplied by the
alignment length. Most quartets are then fully resolved, and quartets of the
same type contribute 0.6% of the squared distance. That form is a topology
metric in practice.

## Tree-scaled length: mean total length, scale from the anchors

The adopted form is x = k_F·c/s̄, where c is the central length of the
quartet and s̄ is the mean total quartet length (central plus pendant) over
the quartets held. The scale constant is k_F = x*·r_F, where r_F is the
geometric mean of s̄_A/c̄_A over the anchor trees of the framework, each on
its own sample. c̄_A is the mean central length of an anchor. The constant
x* = 1.7737363239205020 maximizes the Fisher information of the quartet
distribution with respect to ln x
(`endres2003metric-tavare1986-quartet-scale-and-rate.py`). With k_F, an anchor
quartet at its tree's mean central length sits near x*. r_F is computed from
each framework's anchors, not derived and not fixed in the code.

The study first used x = x*·c/c̄, with c̄ the mean central length. That form
does not change when every internal edge shrinks by one factor, so a
near-star tree reads as resolved as the original tree, and the star tree is
a jump (`lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py`,
item 7). With s̄, the pendant lengths hold the denominator up as the internal
edges shrink, and every quartet goes to the uniform distribution.

The rerun (`scale_denominator.py`, run `20261223T123156Z`) used 600 elites (60
per gene, N = 4096 quartets). Over these trees, c̄/s̄ has median 0.149 and
range 0.1155 to 0.2109, so s̄/c̄ runs from 4.7 to 8.7. The length share is the
share of the squared distance from quartets of the same type in both trees.

| Variant | k | Length share | Trustworthiness | Continuity | Spearman vs branch score |
|---|---|---|---|---|---|
| (a) c̄, k = x* | 1.774 | 35% | 0.9207 | 0.9697 | 0.81 |
| (b) s̄, k = x* | 1.774 | 66% | 0.9303 | 0.9782 | 0.88 |
| (c) s̄, k = x*·median(s̄/c̄) | 11.92 | 35% | 0.9195 | 0.9696 | 0.83 |
| (d) s̄, k = 4·x*·median(s̄/c̄) | 47.67 | 9% | 0.8938 | 0.9565 | 0.80 |
| (e) s̄, k = x*·median(s̄/c̄)/4 | 2.98 | 61% | 0.9263 | 0.9754 | 0.87 |

Branch score gives a trustworthiness of 0.867 and a continuity of 0.949 on
these elites. Variant (c) keeps the balance of topology and length of
variant (a), and its ordination quality is the same within 0.002. In variant
(b) the median x is 0.22, far below x*, and 85% of quartets have x below 0.5.
The adopted k_F is the form of variant (c), with the median over elites
replaced by the geometric mean over the anchors. A single constant measured
on one dataset was rejected, because s̄/c̄ varies by a factor of almost two
across these trees alone.

The continuity check shrank the internal edges of three elites (capsid,
pATPase, rnapol1) by t = 0.1, 0.01, 0.001 and 0. Under variant (a), the
distance to the original tree stays 0 and the distance to the star tree stays
at 0.447 to 0.464 for every t > 0, and both jump at t = 0. Under variant (c),
the distance to the star tree falls smoothly, for capsid from 0.477 to
0.357, 0.103, 0.013 and 0, and the distance to the original tree rises to
the distance from the original tree to the star tree.

## The Poisson-count form separates genes by alignment length

A form in which x counts substitutions over the alignment (x proportional to
c·L) was measured beside the tree-scaled form. Its closed form is in
`endres2003metric-tavare1986-quartet-scale-and-rate.py`. For two quartets of
one type, its divergence is close to (√x₁ − √x₂)²/2 nats, so two trees of
identical shape and relative lengths differ when their genes have different
alignment lengths. On the NCLDV elites, 39% of pairs were at the distance of
shuffled labels, and the Spearman correlation with branch score was 0.22.
This form was dropped.

## The rate term needs care to interpret

A term for the overall rate is the squared Hellinger distance between two
exponential distributions, H² = 1 − sech(ln r / 2), where r is the ratio of
the mean quartet lengths per site of the two trees. The mixed form
(1 − ρ)·d²_scaled + ρ·H² is still a metric. On the NCLDV genes, the median
rate per gene lies between 3.6 and 5.1, so H² is small, and an increase of ρ
mostly shrinks the shape term. ρ does not read as the importance of the rate,
because the two terms have different scales.

## Missing taxa must not count as distance

Two treatments of missing taxa were measured, with random dropout and with
the presence pattern of the GTDB archaeal markers.

- Quartets restricted to the taxa all trees of a chart share: Spearman
  correlation of 0.95 to 0.99 with the complete trees, relative error 5% to
  10%, no bias, while about 25 or more taxa are shared. Below about 20
  shared taxa the agreement falls (Spearman 0.84 at 30% dropout).
- A missing taxon read as an unresolved quartet: coverage then makes 72% to
  96% of the squared distance, distances are 30% to 45% too large, and the
  Spearman correlation falls to 0.35 to 0.75.

The study adopted shared taxa per chart. Per chart, the negative eigenvalue
mass of the double-centered distance matrix is zero within rounding, so the
chart geometry is Euclidean. Taxa shared per pair give up to 1.6% negative
mass under the GTDB pattern.

## The metric is continuous across a nearest-neighbor interchange

As the length of the swapped edge goes to zero, the quartet distance across
a nearest-neighbor interchange (NNI) goes to zero. Branch score keeps a fixed
jump of 0.104 at zero edge length, from its Robinson-Foulds part. A move of
one leaf to an adjacent edge gives a quartet distance of 0.018, and a move
to a far edge gives 0.155. The same moves under branch score give 0.148 and
0.387.

## Quartet sampling converges as one over the square root of N

Against all 211,876 quartets, a sample of N = 4096 quartets gives a median
relative error of 1.0% in distance, a 95th percentile of 2.9%, and a
Spearman correlation of 0.999. The error falls about as 1/√N. The worst
single pair was off by about 32%. That pair is probably a pair of nearly
identical trees, but this is not confirmed.

## Cost

On one CPU thread, the quartet columns of one tree take 2.4 ms at 49 taxa,
6.7 ms at 512 taxa and 20 ms at 2048 taxa, for N = 4096. The divergence of
one pair takes 0.18 ms at any size. Branch score per pair takes 0.03, 0.18
and 0.98 ms at the same sizes. A full CPU likelihood evaluation takes 4.2,
21 and 104 ms.

## Surprise: the anchors' disagreement does not pick useful quartets

The chart position of a tree depends only on the differences s₂² − s₁² and
s₃² − s₁² of its squared distances to the three anchors. A quartet on which
the three anchors have one identical distribution contributes nothing to any
position (`estabrook1985comparison-quartet-chart-placement.py`). This
suggested an order of quartets for the walkers: first the quartets on which
the anchors disagree in type.

The measurement shows the opposite. The anchors disagree in type on 23% to
35% of the quartets. A random order of only those quartets gave a position
error of 13 to 33 median NNI steps at N = 16,384, and the error did not fall
as N grew. Only 35% to 60% of NNIs changed any quartet in that set. A
uniform random order of all quartets gave errors of 1.7 to 4.0 steps at
N = 4096 and 0.7 to 2.3 steps at N = 16,384. 83% to 95% of NNIs were visible
at N = 4096.

The premise of the derivation holds only when the anchors have identical
distributions on a quartet, which needs identical central lengths as well as
one type. With tree-scaled lengths that almost never occurs. A quartet on
which the anchors agree in type still has a different length under each
anchor, so a change of its type moves the position. These quartets are 65%
to 77% of all quartets, and many NNIs change only quartets of this kind.

## Surprise: slides on pendant branches do not move the chart position

This section holds only for the earlier form x = x*·c/c̄. Pendant edges
never lie on the central path of a quartet, so under that form the quartet
metric did not see the lengths of terminal branches. More than half of the
branch-length slides (σ = 0.01) moved the chart position by exactly zero.
Slides on internal edges moved it by 0.01 to 0.1 of a median NNI step. Under
that form, slides refined a tree inside its niche and did not move it to
another niche. The rate term sees pendant lengths, because its statistic is
the mean of the central and pendant lengths.

Under the adopted form x = k_F·c/s̄, this is no longer true. A pendant
length is part of s̄, so a slide on a pendant edge changes the x of every
quartet by the same relative amount
(`lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py`,
item 2). The step of a pendant slide has not been measured under this form.

## NNI steps span a wide range

One NNI changes the type of exactly a·b·c·e quartets, where a, b, c and e
are the leaf counts of the four subtrees around the swapped edge
(`estabrook1985comparison-quartet-chart-placement.py`). It also changes the
central length of every quartet whose central path gains or loses the
swapped edge, and that set is usually much larger. The total count is a
closed form in a, b, c and e. Its smallest value over all trees is
(m − 3)², a share of about 24/m², and some NNIs change a share that does
not fall with m
(`estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py`).
The visible fractions of NNIs in the previous section count only changes
of type, so they understate how many NNIs move the position. On the NCLDV charts,
the chart steps of NNIs span 2.5 decades from the 10th to the 90th
percentile. The median step is between 0.0043 and 0.0048 in barycentric
units on all four charts. There is no single NNI step, so a cell size has to
be a declared quantile of the distribution of steps.

## Scaling with the number of taxa

`estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py`
gives three rules for the quartet count N. The position error against the
position on all quartets falls as 1/√N, with a factor that does not depend
on m. The relative error of one move's step depends on the share of
quartets the move changes. A cell tied to a move's step shrinks with that
share.

The measurement used NJ trees of six GTDB archaeal RNA polymerase markers
(release 202). The three largest subunits were the anchors, and the NJ
trees of three other markers were the placed trees. The trees were pruned
to nested random subsets of the 967 taxa that all six share, at m = 49,
100, 200, 400 and 800. The reference was 2^18 quartets, or all of them at
m = 49. The step of an NNI was computed on the full metric, from samples
drawn inside each class of changed quartets.

- **Position error does not grow with m.** The root-mean-square position
  error, in barycentric units, was 0.029 to 0.054 at N = 4096, 0.018 to
  0.021 at N = 16,384 and 0.007 to 0.010 at N = 65,536, at every m. The
  error times √N, corrected for the finite reference, was 2.4 to 2.9.
- **The NNI step shrinks about as m⁻².** The median full-metric step fell
  from 1.2 × 10⁻² at m = 49 to 3.0 × 10⁻⁵ at m = 800, an exponent of
  about −2.1. The 90th percentile fell from 0.12 to 3.1 × 10⁻³, an exponent
  of about −1.3.
- **Changed shares follow the derivation.** The median share of quartets
  that an NNI changes was 120/m² to 210/m². The median share that changes
  type fell as m⁻³. An internal slide changed a median share of about
  70/m².
- **The scale c̄ adds 5% to 12% of the step (earlier form).** Every central
  length that a move changes also moves the mean central length, and so the
  x of every quartet. Under the adopted form, the denominator s̄ also moves
  with every pendant length, and its share of the step is not measured.
- **Step fidelity needs N to grow as m².** The median relative error of a
  sampled step was about constant along N ∝ m²: 0.53 at m = 49 and
  N = 1024, 0.45 at m = 100 and N = 4096, 0.31 at m = 200 and N = 16,384,
  and 0.40 at m = 400 and N = 65,536.
- **A cell of one median NNI step needs a fixed share of all quartets.**
  The N at which the position error equals the median step grew as about
  m^4.3, from 4.6 × 10⁴ at m = 49 (22% of all quartets) to 9.3 × 10⁹ at
  m = 800 (55% of all quartets).

At m = 49 the median step here is larger than on the NCLDV charts, because
the placed trees are NJ trees of other genes, farther from the anchors
than elites are. The factor 2.4 to 2.9 depends on how far the placed trees
are from the anchors, so a chart has to measure it for its own trees.

The rule for walkers that follows: the niche cell is a fixed fraction of
the chart, and N is set by that fraction, the same at every m. At a cell
of 1/32 of the chart and an error of one cell, N is about (2.7 × 32)²,
about 7500. The NCLDV values N = 4096 and N = 16,384 are this rule at
m = 49. A cell tied to the median NNI step cannot be used past about 50
taxa, because it needs a large share of all quartets.

## Chart steps of each walk move

The moves of the walk were applied to NCLDV elites on their four charts
(m = 49), and to GTDB NJ trees pruned to m = 49 to 800 on a chart of three
NJ anchors. NNIs and slides used a version of each move that records the
edge. SPR and the global scale used the library kernels. Slides had
σ = 0.01 and the scale had width 0.2, the defaults. Steps were computed on
a fixed sample of 2^17 quartets, in barycentric units. All steps in this
section were measured under the earlier form x = x*·c/c̄.

- **A global scale move does not move the chart position.** All steps
  were below 2 × 10⁻¹⁵. The earlier form divides by the mean central
  length, so a common factor on all branch lengths cancels. The adopted
  form divides by the mean total length, and the factor cancels there too.
  Only the rate term would see this move.
- **A slide on a pendant edge did not move the chart position.** All
  pendant slides gave a step of zero, about half of all slides. Under the
  adopted form a pendant slide changes s̄ and so every x, and this result
  does not hold.
- **NNI and slide steps follow edge length and changed share.** A
  regression of log step on the log of the edge length over c̄ and the log
  of the changed share gave exponents near 1 for both moves, with R² of
  0.66 to 0.93. A step is roughly the changed share times the scaled edge
  length, or the scaled change of length for a slide.
- **Medians fall with m at different rates.** From m = 49 to 800, the
  median SPR step fell from about 0.06 to 0.004 (about m⁻¹), the median
  NNI step from about 5 × 10⁻³ to 1.2 × 10⁻⁵ (about m⁻²·¹), and the median
  internal slide step from about 10⁻⁴ to 1.4 × 10⁻⁶ (about m⁻¹·⁵).

With the default mix (SPR 0.10, NNI 0.25, slide 0.60, scale 0.05) and a
square cell of side h, the share of moves that stay in the cell
("refine"), go one to three cells ("mix") or go farther ("explore") was:

| chart | h = 1/16 | h = 1/64 | h = 1/256 |
|---|---|---|---|
| NCLDV, four charts | 0.82–0.85 / 0.13–0.14 / 0.01–0.04 | 0.76–0.78 / 0.11–0.15 / 0.08–0.13 | 0.67–0.71 / 0.12–0.15 / 0.16–0.19 |
| GTDB m = 200 | 0.92 / 0.07 / 0.01 | 0.86 / 0.11 / 0.03 | 0.78 / 0.14 / 0.09 |
| GTDB m = 800 | 0.97 / 0.03 / 0.00 | 0.94 / 0.06 / 0.01 | 0.89 / 0.08 / 0.03 |

The refine share never fell below about 0.67, because slides and scale
moves make 65% of the mix and almost all of them stay in the cell. SPR and
the NNIs on long, deep edges supply nearly all of the exploration. At large
m, the steps are smaller than the sampling error of N = 2^17 for many
moves, so the small steps in this table are those of the sampled metric.

## Move mix and cell size from a target split

A survey variation is one move (`ARCHIVE_WALK_K = 1`), so the single-move
steps above are the steps that the archive receives. The quality-diversity
literature gives no target for the split of variations into refine, mix and
explore. Each paper has an opinion in its setup, and the opinions agree in
shape:

- Most offspring land near their parent. The parents of new elites are
  mostly within 0.2 of the map width, and none are more than half of it
  away. Many good elites descend from a parent at a medium distance, not
  from an adjacent cell. Ref: mouret2015mapelites (Fig. 4).
- A tail of larger steps helps. Coverage rises with the mutation size, and
  precision falls only at the largest size tested.
  Ref: samuelsen2018multi (Fig. 5, Table III).
- Exploration comes early and refinement late. Examples are a map that
  starts coarse and is subdivided, and a mutation size that falls with
  coverage. Ref: mouret2015mapelites (Sect. 9.3); nordmoen2018dynamic (Fig. 7).
- The feedback is the rate at which offspring change the archive.
  Ref: fontaine2020covarience (Alg. 2); fontaine2023covariance (Sect. 7);
  chatzilygeroudis2021qd (Sect. 3.2.3).

We chose refine 0.6, mix 0.3 and explore 0.1 as the default target. This
is a judgment in the shape that the literature shares, not a value from it.

The classes use the extent of the gene's landscape, so that they mean the
same thing for any cell size and any chart. A variation refines if it
stays in its cell. It explores if its displacement (the larger of |Δλ₁|
and |Δλ₂|) is D = W/16 or more. W is the extent of the region that the
gene's elites fill: the larger of the 5 to 95 percentile ranges of λ₁ and
λ₂ over those elites. Any other variation mixes.

W, and not the anchor triangle, sets the scale. The anchor triangle is the
slice of tree space for which the data give reference points, and it was
one of several slices available. Its size has no fixed relation to the
size of a gene's landscape.

With this definition the explore share depends on the move mix only, and
the cell size moves variations between refine and mix only. The two
choices separate:

1. Choose the move mix that gives the explore share.
2. Choose the cell size that gives the refine share.

Each move type has a floor and a ceiling: NNI 0.10 to 0.50, SPR 0.05 to
0.50, slide 0.20 to 0.60 and scale 0.05 to 0.10. Slides and scale moves do
not move the chart position, but they refine branch lengths, so their
floors keep that refinement going. The NNI floor keeps the local
topology search going.

### NCLDV, against the region of each gene's elites

All 9351 elites of the NCLDV survey were placed on their quartet charts
(N = 2^17), and the moves were applied to three elites of each gene.

| gene | elites | W | D = W/16 | explore, NNI / SPR |
|---|---|---|---|---|
| capsid | 1276 | 0.41 | 0.026 | 0.24 / 0.67 |
| primase | 1641 | 0.52 | 0.033 | 0.19 / 0.67 |
| capsid-polinto | 1030 | 0.45 | 0.028 | 0.24 / 0.68 |
| vltf3 | 1935 | 0.65 | 0.041 | 0.17 / 0.47 |
| dnapol | 427 | 0.66 | 0.041 | 0.31 / 0.66 |
| pATPase-polinto | 751 | 0.90 | 0.057 | 0.18 / 0.52 |
| rnapol2 | 488 | 0.73 | 0.045 | 0.29 / 0.65 |
| pATPase | 566 | 0.68 | 0.042 | 0.22 / 0.58 |
| rnapol1 | 235 | 0.49 | 0.031 | 0.23 / 0.76 |
| tf2s | 1002 | 1.01 | 0.063 | 0.19 / 0.47 |

- **The NCLDV landscapes are a few topology moves wide.** W is 0.4 to 1.0
  of the anchor triangle. One SPR moves a tree by 1/16 of its gene's
  landscape in half to three quarters of the cases, and one NNI in a fifth
  to a third.
- **The bounds and the target conflict at m = 49.** The smallest explore
  share inside the bounds is 0.07 to 0.11. The mix that gives explore 0.1
  is near that corner: NNI 0.20 to 0.45, SPR 0.05 to 0.10, slide 0.40 to
  0.60 and scale 0.10. Slides and scale moves almost always stay in the
  cell, so refine is then at least 0.65.
- **The placement error sets a smallest useful cell.** At N = 2^17 the RMS
  position error is about 0.0075. A cell of W/32 (0.013 to 0.032) is about
  the smallest that is well above it. At W/32 the split is refine 0.74 to
  0.83, mix 0.06 to 0.16 and explore 0.10 to 0.11. At W/64 refine falls to
  0.70 to 0.80, but the cell is then near the placement error. The mix
  class stays below its target at every cell size that is useful.

### Moves with a set step size

A change of the move frequencies cannot repair the NCLDV split. The split
of any mix is a weighted mean of the profiles of its move types, and no
move type sends more than about 0.37 of its variations to mix. Without
any bounds, the best split at h = W/32 was about 0.60 / 0.14–0.26 /
0.15–0.26. The same is true of a mix that changes during the run. The
repair must come from moves whose step size can be set. Two standard
controls give this:

- **SPR with a regraft radius.** The subtree is regrafted on an edge at d
  edges from its pruned place. d = 1 gives the NNI neighbors. A limit on d
  is the rearrangement radius of lazy subtree rearrangement in RAxML.
  Hifuku's `spr_move` regrafts on any edge.
- **NNI with the edge chosen by its predicted step.** The predicted step
  is the share of quartets that the NNI changes, S(a, b, c, e)/Q, times the
  edge length over c̄. It needs only the subtree sizes and the edge length.
  Under the adopted form, the scaled edge length is k_F times the edge
  length over s̄, and the predictor needs that change.

The experiment applied SPR at d = 1, 2, 3, 4, 6, 8, 12 and with no limit
(20 per radius per tree), and up to 120 NNIs per tree, to three elites of
each NCLDV gene and to three GTDB test trees at m = 200 and 800. NCLDV
classes use h = W/32 and D = W/16. GTDB classes use the anchor triangle
(h = 1/64, D = 1/16).

- **The predicted NNI step agrees with the measured step.** The correlation
  of their logarithms was 0.92 to 0.98 on NCLDV and 0.90 to 0.91 on GTDB.
  In quintiles of the predicted step, NCLDV NNIs fall into clear bands.
  The two lowest quintiles refine (0.82 to 0.99). The middle quintile
  refines or mixes. The fourth quintile mostly mixes (0.41 to 0.64). The
  top quintile mostly explores (0.64 to 0.89).
- **The SPR radius orders the steps.** On NCLDV, d = 1 refines about half
  the time and explores 0.12 to 0.30. At d = 4 and more, half or more of
  the SPRs explore. On GTDB at m = 200, the explore share rises from 0.03
  at d = 1 to 0.20 at d = 12. At m = 800 it is 0.12 even with no limit.
- **With these moves the target is reached inside the bounds.** A linear
  program over the moves (SPR at each radius, NNI in each quintile, slide
  and scale) reached 0.60 / 0.27–0.30 / 0.10–0.13 for all ten NCLDV genes,
  and 0.60 / 0.30 / 0.10 for GTDB at m = 200. At m = 800 it reached
  0.70 / 0.24 / 0.07 in triangle units. The solutions are not unique, and
  each one sits on a corner, so the fitted mixes differ from gene to gene.
  They are evidence that the target can be reached, not a rule.

Ref: stamatakis2005raxml (Figs. 1 and 2); stamatakis2006raxml;
nguyen2015iqtree (Materials and Methods). RAxML-III reinserts each subtree
at node distances from 1 up to a set limit (default 5). RAxML-VI chooses
the limit by trying 5, 10, ..., 25 on the starting tree and keeping the
smallest that gives the best likelihood. That is the same principle as a
static mix chosen from trial moves on the seed tree. IQ-TREE uses two
related controls. Its hill-climbing NNI tries only the branches
at most two branches from those that changed, and its perturbation
applies 0.5(n − 3) random NNIs at once.

### A rule that aims each move at a class

The chart displacement of an NNI is about k times its predicted step. With
the slope fixed at 1, k was 0.34 to 0.46 for nine NCLDV genes, 0.23 for
primase, and 0.37 to 0.40 for GTDB at m = 200 and 800. Single moves scatter
about this line by a factor of about 3. The free slope was 0.95 to 1.27.

The rule aims each variation at a class. With the predicted displacement
k × share × x_edge / c̄ (k = 0.38, measured under the earlier form):

- Refine: a slide (0.20), a scale move (0.05), or an NNI whose predicted
  displacement is below h (0.35).
- Mix: an NNI whose predicted displacement is from h to D (0.30).
- Explore: an SPR with no radius limit (0.10).

Each kind of move was applied 40 times to each of three trees per NCLDV
gene and per GTDB size, and the classes were measured. The NNI share of
this rule is 0.65, so the NNI ceiling was raised to 0.70 for the test.

- **The ratio D/h decides whether the mix NNIs stay in mix.** At h = W/32
  and D = W/16, the mix band is a factor of 2 wide, less than the scatter.
  Between 0.25 and 0.78 of the mix NNIs then landed beyond D. At D = W/8
  (D/h = 4), the mix NNIs mixed 0.68 to 0.86 of the time for capsid,
  capsid-polinto, primase, vltf3 and tf2s. For dnapol, pATPase,
  pATPase-polinto, rnapol1 and rnapol2 they still landed beyond D 0.47 to
  0.66 of the time. These are mostly the genes with the steepest free
  slope (1.17 to 1.27), so k is too small for their larger NNIs.
- **The fixed rule, without calibration,** gave refine / mix / explore of
  0.49–0.57 / 0.33–0.42 / 0.07–0.13 for the first five genes, and
  0.51–0.54 / 0.23–0.32 / 0.17–0.25 for the other five (D = W/8). For GTDB
  (triangle units, D/h = 4) it gave 0.57 / 0.31 / 0.12 at m = 200 and
  0.66 / 0.24 / 0.09 at m = 800. The refine share falls short because
  about a quarter of the refine NNIs cross a cell edge.
- **A k fitted per tree does not help.** k was fitted on each tree from 40
  NNIs drawn uniformly, as the median of the log ratio of measured to
  predicted displacement. It came out at 0.24 to 0.53 on NCLDV and 0.37 to
  0.68 on GTDB, with no pattern by gene. The five genes whose mix NNIs
  overshoot still overshot: 0.46 to 0.68 of their mix NNIs landed beyond
  D, as before. The cause is the scatter of single moves about the line,
  not the level of the line. A band of a factor of 4 cannot hold moves that
  scatter by a factor of 3 to each side.
- **A predictor from the changed quartets removes most of the scatter.**
  The step of an NNI is a sum over the quartets it changes. A flip adds
  +g(x, x_A) where an anchor shows the old type, -g where it shows the new
  type, and nothing where it shows the third type or no type. g is linear
  in x for short edges and tends to a finite limit for long ones
  (`endres2003metric-estabrook1985comparison-quartet-nni-step.py`). So the
  direction of the step depends on the anchors, and share × x overstates
  long edges. The predictor draws 256 quartets from the changed set by
  their count vectors, reads the tree, the moved tree and the anchors on
  them, and maps (S/Q) times the mean change of each squared distance
  through the chart. It holds c̄ fixed. Under the adopted form it would
  hold s̄ fixed, but every move that changes the length of a quartet path,
  pendant slides included, changes s̄. The standard deviation of
  log(measured/predicted) fell from 0.85–1.12 to 0.30–0.56 on NCLDV, and
  from about 1.2 to 0.53 and 0.88 on GTDB at m = 200 and 800. The share of
  mix NNIs that mixed rose to 0.80–1.00 on NCLDV.
- **Redrawing near the band edges helps less.** With the share predictor,
  a mix band narrowed to [√2 h, D/√2] changed the share of mix NNIs that
  mixed by −0.06 to +0.19 per gene. With the changed-quartet predictor it
  raised that share to 0.87–1.00 on NCLDV and 0.92–0.98 on GTDB.
- **With clean operators, a fixed mix reaches the target.** With the
  changed-quartet predictor and the narrowed band (D = W/8), the mix slide
  0.55, scale 0.05, mix NNI 0.30, explore NNI 0.05 and SPR 0.05 gave
  0.59–0.62 / 0.31–0.35 / 0.04–0.10 for all ten genes and both GTDB sizes,
  without calibration. With the explore NNI at 0.08 and the mix NNI at
  0.27, it gave 0.59–0.62 / 0.29–0.34 / 0.06–0.12, centered on the target. The operators are close to pure: slides and scale
  moves refine, mix NNIs mix (0.87 to 1.00), and explore NNIs explore
  (0.47 to 0.98), so each frequency is close to its class target.
- **With the frequencies calibrated on the measured profiles,** the split
  came within 0.04 of the target for every gene and both GTDB sizes.
- **The mix band holds few NNIs.** An NCLDV tree had 15 to 27 NNIs in the
  mix band at D = W/8, of about 92. A GTDB tree at m = 800 had about 24 of
  about 1590. Mix variations therefore reuse a small set of edges.

The test runs one tree per process in a pool of 10 processes with two numba
threads each. Numba must use its workqueue threading layer, because the
OpenMP layer cannot fork. A run over 36 trees took 90 s.

### GTDB, against the anchor triangle

The GTDB measurements have no survey elites, so they use the anchor
triangle (D = 1/16) in place of W. They show how the steps change with m,
but their explore shares must be measured again against a gene's elites.
The share of variations that explore, per move type:

| chart | NNI, D = 1/16 | SPR, D = 1/16 | SPR, D = 1/32 |
|---|---|---|---|
| NCLDV, four charts (m = 49) | 0.11–0.26 | 0.38–0.51 | 0.64–0.71 |
| GTDB m = 49 | 0.13 | 0.54 | 0.74 |
| GTDB m = 100 | 0.08 | 0.32 | 0.59 |
| GTDB m = 200 | 0.03 | 0.13 | 0.31 |
| GTDB m = 400 | 0.02 | 0.08 | 0.16 |
| GTDB m = 800 | 0.01 | 0.06 | 0.09 |

The mix within the bounds that came closest to the target (in steps of
0.05) was:

| chart | NNI / SPR / slide / scale | h | refine / mix / explore |
|---|---|---|---|
| NCLDV, four charts | 0.35–0.50 / 0.05–0.15 / 0.30–0.45 / 0.05–0.10 | 1/128–1/256 | 0.60 / 0.25–0.31 / 0.09–0.16 |
| GTDB m = 100 | 0.45 / 0.20 / 0.25 / 0.10 | 1/128 | 0.60 / 0.30 / 0.10 |
| GTDB m = 200 | 0.25 / 0.45 / 0.20 / 0.10 | 1/64 | 0.60 / 0.33 / 0.07 |
| GTDB m = 400 | 0.15 / 0.50 / 0.25 / 0.10 | 1/128 | 0.60 / 0.35 / 0.04 |
| GTDB m = 800 | 0.25 / 0.50 / 0.20 / 0.05 | 1/256 | 0.61 / 0.36 / 0.03 |

The current default mix gave an explore share of 0.06 to 0.12 at m = 49
and 0.01 at m = 800. Its refine share is 0.7 to 0.96.

- **At small m, SPR overshoots.** Half of all SPRs explore, so the SPR
  share is kept low and NNIs make most of the topology moves. Against the
  NCLDV elite regions this is stronger (see above).
- **At large m, the explore target is out of reach on the triangle.** The SPR share
  reaches its ceiling, and the explore share stays at 0.03 to 0.04. The
  median SPR step falls as about m⁻¹, so one SPR seldom moves an 800-taxon
  tree by 1/16 of the chart. A smaller D, or a variation of more than one
  move, would change this. Uniform parent selection over the filled niches
  also places offspring across the whole archive, whatever the step size.
- **A static mix can be chosen per survey.** The step distributions come
  from trial moves on the seed tree. The mix and the cell size then follow
  from the two steps above and stay fixed for the run. An adaptive mix
  would probably do better. We keep the mix static, so that a reader from
  phylogenetics can follow how it was chosen.

The success rate is the share of variations that fill an empty niche or
improve an elite. It is a diagnostic, not a target. For an evolution
strategy, the success probability goes to 1/2 for small steps and to 0
for large steps. Its optimum is 0.18 to 0.27 on two model functions, and
Rechenberg proposed 1/5 as a compromise. Ref: beyer2002evolution (Sect.
4.1, Figs. 9 and 10). The rate changes over a run and between runs. During
tuning, a rate that moves away from 1/5 shows a step in the wrong
direction. A rate above 1/5 asks for larger steps, and a rate below 1/5
asks for smaller steps. `Archive.place_batch(..., outcomes=True)` already returns an
outcome code for each candidate (1: a new niche, 2: an improved elite), so the rate costs
nothing to report.

## Three floors of the quality

The quality of a pair is 1 - d_shape^2 / E0. For two unrelated trees, made
by a random permutation of the taxon labels of one tree, the quality is
near 0. Its spread does not fall with the number N of sampled quartets. In
`results_quality_null/20261223T140636Z` (45 NCLDV anchor pairs, 49 taxa),
the standard deviation of the shuffled quality was about 0.025 from
N = 4,096 to every quartet, while a model of N independent quartets gave
0.0016 to 0.011. The spread comes from quartets that share taxa.
`hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py`
derives the variance of the part of d^2 that comes from pairs of taxa, as a
sum of quadratic assignment statistics (hubert1976quadratic, Eq. (3)).

`results_quality_floors/20261223T160737Z` compares three floors at a
declared level delta = 0.01:

- **shuffle**: the 99th percentile of the quality of 199 shuffles of the
  pair, with E0 recomputed for each shuffle;
- **Cantelli**: sqrt((1 - delta)/delta) sqrt(V) / E0, from
  `quality_floor` of `hifuku.metric.quartet`;
- **normal**: z_0.99 sqrt(V) / E0, an assumption of normality that the
  derivation does not prove,

with V the derived pair variance plus the variance of N independent
quartets. That second term is the larger of its two values for the two
orders of the trees, so the floor does not depend on the order. The parts
that the derivation does not fix are set to zero: a remainder of V, and
the offset b = E0 - E[d^2] of the mean. The false-pass rate is the share of
300 further shuffles of each pair, not used to set any floor, whose quality
exceeds the floor. The NCLDV subsets of 35
and 25 taxa are three random subsets for each pair. The GTDB trees are
neighbor-joining trees of six archaeal RNA polymerase markers on one random
subset of their 967 common taxa. The cost is the median wall time for each
pair on 8 threads.

| Data | Taxa | Floor | Median floor | False-pass rate | Real pairs passing | Cost (s) |
|---|---|---|---|---|---|---|
| NCLDV | 49 | shuffle | 0.070 | 0.014 | 45/45 | 1.16 |
| NCLDV | 49 | Cantelli | 0.270 | 0 | 45/45 | 0.092 |
| NCLDV | 49 | normal | 0.063 | 0.020 | 45/45 | 0.092 |
| NCLDV | 35 | shuffle | 0.102 | 0.014 | 135/135 | 1.26 |
| NCLDV | 35 | Cantelli | 0.377 | 0 | 135/135 | 0.080 |
| NCLDV | 35 | normal | 0.088 | 0.021 | 135/135 | 0.080 |
| NCLDV | 25 | shuffle | 0.147 | 0.014 | 135/135 | 0.72 |
| NCLDV | 25 | Cantelli | 0.544 | 0 | 135/135 | 0.044 |
| NCLDV | 25 | normal | 0.127 | 0.021 | 135/135 | 0.044 |
| GTDB | 100 | shuffle | 0.037 | 0.012 | 15/15 | 2.41 |
| GTDB | 100 | Cantelli | 0.151 | 0 | 15/15 | 0.23 |
| GTDB | 100 | normal | 0.035 | 0.013 | 15/15 | 0.23 |
| GTDB | 200 | shuffle | 0.021 | 0.012 | 15/15 | 4.19 |
| GTDB | 200 | Cantelli | 0.114 | 0 | 15/15 | 0.37 |
| GTDB | 200 | normal | 0.027 | 0.003 | 15/15 | 0.37 |

- **The derived variance predicts the null spread on most pairs.** The
  ratio of the model standard deviation to the shuffled one had a median of
  1.08, 1.09 and 1.10 on NCLDV at 49, 35 and 25 taxa (range 0.91 to 1.27),
  and 1.17 and 1.48 on GTDB at 100 and 200 taxa. On 19 of the 315 NCLDV
  pairs the ratio was below 1, with a least value of 0.912; there the model
  is too small. At 200 GTDB taxa a quarter of the model variance is the
  independent-quartet term, which has no correction for a finite
  population.
- **The mean offset was small.** The mean shuffled quality, an estimate of
  b / E0, was within ±0.0075 of 0 for every pair and taxon count, and
  within ±0.0011 on GTDB. At 25 taxa the sample is every quartet, so b = 0
  there, and the spread of ±0.0075 is the noise of a mean of 300 shuffles.
- **The normal floor passes about twice the declared share on NCLDV.** Its
  rate was 0.020 to 0.021. Two causes can add to this, and the run does not
  separate them: a lower tail of d^2 that is longer than a normal tail, and
  the pairs on which the model variance is too small. Normality is an
  assumption here, not a result. On GTDB the rate was 0.003 and 0.013.
- **Cantelli passed no shuffled pair**, at floors about four times the
  normal floors.
- **The shuffle test gave 0.012 to 0.014.** The percentile interpolates
  between order statistics, which puts the expected rate near 0.015. The
  198th of 199 ordered values would give 0.01.
- **E0 need not be recomputed for each shuffle.** With the E0 of the pair
  reused, a shuffled quality changed by at most 0.018, and the median floor
  by less than 0.001. At 25 taxa the sample is every quartet, so E0 does not
  change.
- **Every real pair passed every floor.** The least real quality was 0.61 at
  25 taxa, against a largest Cantelli floor of 0.56. The smallest margin of
  a real pair above its Cantelli floor was 0.078.
- The floors grow as the taxa get fewer: the median normal floor was 0.063,
  0.088 and 0.127 at 49, 35 and 25 taxa.
- **The grouping of lengths hardly moves the floor.** In
  `results_floor_binning/20261223T153234Z`, the floor with 512 groups of
  scaled lengths for each tree differed from the exact floor, with one group
  for each distinct length, by at most 3.9 × 10⁻⁵ of its value on NCLDV and
  3.4 × 10⁻⁵ on GTDB. The trees had at most 1,905 distinct lengths. The
  exact floor took 0.06 s for each pair at 49 NCLDV taxa and 0.18 s at 200
  GTDB taxa, against 0.04 s and 0.07 s with groups. The library keeps up to
  2,048 groups, so every pair of the table above has the exact floor. The
  binning run compared the floor before V_quartet took the larger of its two
  orders.

## Quartet columns on the GPU

`device_columns.py`, run `results_device_columns/20261223T190320Z`, on an
NVIDIA GB10 (48 multiprocessors). The trees are neighbor-joining trees of
seven concatenations of the nine GTDB archaeal RNA polymerase markers, pruned
to 128, 512 and 2048 taxa. No seven single markers share 2048 taxa. A CUDA
survey of one wave of M = 192 walkers (128 at 2048 taxa and protein, where
192 do not fit in device memory) runs one pass from these trees, and every
kernel then reads the walkers' trees. The mean leaf depth is 14, 26 and 36
edges, and the largest is 29, 53 and 76. The alignments are random, with
1000 DNA patterns or 400 protein patterns. CUDA kernels run one block of 128
threads for each walker, with at most 128 registers, as the walk kernel
does. A time is the best of 7 launches of all M walkers, launch to
synchronize, in milliseconds.

Two column algorithms were measured. The **parent walk** climbs from the four
leaves of the quartet together. The climb at the node lowest in the
post-order (a leaf, or the least `node_order_pos`) moves up first, so all
leaves of the quartet below a node are at it when its edge is read, and the
mask of those leaves is the value of the postorder pass. The climb stops
where the four meet. It needs `node_order_pos`, which the walk kernel keeps
current, and no scratch. The **postorder pass** traverses `node_order` and
keeps the 4-bit value of each node in a per-thread column of a scratch array
in global memory. "walk4" advances four climbs in one thread; "post8" keeps
eight columns in the 4-bit fields of one word.

Column pass and the block sum of `c + p` alone, DNA walkers. At 128 and 512
taxa, where both runs have 192 walkers, the protein walkers give the same
times within 0.5 ms. At 2048 taxa the protein run has 128 walkers, so its
times do not compare.

| Taxa | N | walk1 | walk4 | post1 | post8 |
|---:|---:|---:|---:|---:|---:|
| 128 | 4096 | 0.42 | 0.47 | 1.64 | 1.52 |
| 128 | 16384 | 1.44 | 1.62 | 6.25 | 4.30 |
| 512 | 4096 | 0.61 | 0.68 | 8.59 | 5.07 |
| 512 | 16384 | 2.16 | 2.44 | 33.96 | 17.04 |
| 2048 | 4096 | 1.57 | 1.50 | 39.42 | 11.98 |
| 2048 | 16384 | 6.05 | 5.94 | 156.37 | 45.81 |

The walk column with one column per thread against the walk step. "Step" is
one step of the branch-score walk kernel, from the slope of its kernel time
over passes of 2 and 6 steps. "Branch block" is the anchor-distance block of
that kernel alone, which the quartet phase replaces. "Peel" is a copy of
`_peel_local_logL` alone. The "walk1 phase" is the column pass, `s_T`, and the
divergence pass against three anchors. "+ separate" is the time that the
phase adds to the peel in one kernel; "+ fused" is the time that it adds when
the column items extend the loop of the peel, after the patterns padded to a
warp boundary. The net change is (+ separate − branch block) / step.

| Taxa | States | M | N | Step | Branch block | Peel | walk1 phase | + separate | + fused | Net change of step |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | DNA | 192 | 4096 | 4.47 | 0.20 | 4.51 | 0.50 | 0.43 | 0.43 | +5.1% |
| 128 | DNA | 192 | 16384 | 4.47 | 0.20 | 4.52 | 1.84 | 1.64 | 1.77 | +32.3% |
| 128 | protein | 192 | 4096 | 16.09 | 0.20 | 11.65 | 0.54 | 0.45 | 0.41 | +1.6% |
| 128 | protein | 192 | 16384 | 16.09 | 0.20 | 11.65 | 1.93 | 1.83 | 1.66 | +10.2% |
| 512 | DNA | 192 | 4096 | 18.34 | 0.55 | 17.87 | 0.69 | 0.62 | 0.66 | +0.4% |
| 512 | DNA | 192 | 16384 | 18.34 | 0.55 | 17.93 | 2.55 | 2.36 | 2.54 | +9.9% |
| 512 | protein | 192 | 4096 | 63.35 | 0.55 | 46.75 | 0.69 | 0.69 | 0.54 | +0.2% |
| 512 | protein | 192 | 16384 | 63.35 | 0.55 | 46.87 | 2.52 | 2.39 | 2.16 | +2.9% |
| 2048 | DNA | 192 | 4096 | 73.80 | 2.13 | 72.47 | 1.67 | 1.26 | 1.30 | -1.2% |
| 2048 | DNA | 192 | 16384 | 73.80 | 2.13 | 72.41 | 6.48 | 5.63 | 6.22 | +4.7% |
| 2048 | protein | 128 | 4096 | 227.15 | 2.13 | 144.87 | 1.36 | 1.92 | 1.14 | -0.1% |
| 2048 | protein | 128 | 16384 | 227.15 | 2.13 | 144.89 | 5.11 | 5.51 | 5.08 | +1.5% |

- **The parent walk is faster than the postorder pass in every case.** Its
  cost follows N times the depth of the leaves; the postorder pass follows N
  times the number of nodes. Over the 12 cases, post1 took 3.7 to 32.1 times
  as long as walk1 (3.9 to 25.8 on DNA), and post8 took 3.0 to 8.4 times as
  long as walk1 (on DNA 3.6 and 3.0 at 128 taxa, 7.6 to 8.3 above).
  Packing eight columns into one word cut the time of the postorder pass by
  1.1 to 3.4 times on DNA and by up to 4.3 times on protein.
- **Four climbs in one thread do not help.** walk4 needs 86 registers against
  53. It was 11 to 14% slower at 128 and 512 taxa. At 2048 taxa it was 2 to
  5% faster on DNA and 1 to 9% faster on protein.
- **Fusing into the loop of the peel gives no gain.** For walk1 the fused and
  separate forms differ by at most 0.8 ms, in both directions, without a
  pattern. The fused kernels need 123 to 128 registers against 96 to 128
  for the separate kernels, and the fused walk4 kernel lost up to 1.6 ms on
  protein. The separate post8 kernel on protein was up to 47.1 ms slower than
  its column pass and the peel together, at 128 registers. Occupancy is 4
  blocks a multiprocessor for the peel in every form, set by the pinned 128
  registers.
- **The quartet phase costs little against the branch-score block it
  replaces, except at few taxa and large N.** At N = 4096 the net change of
  the step is at most about 5% (+5.1% for 128 DNA taxa). At N = 16384 it
  is +32% for 128 DNA taxa, +10% for 128 protein taxa and 512 DNA taxa,
  and +5% or less above that. The
  phase is about N · depth work against the peel's n · patterns · states²,
  so it weighs most on small trees and short alignments.
- **A caterpillar of 2048 taxa is the worst case of the walk.** Its leaves
  have a mean depth near 1024, and walk1 took 15.7 ms at N = 4096 and 62.9 ms
  at N = 16384, against 14.3 and 53.9 ms for post8. The real trees of 2048
  taxa here are about 28 times shallower. Every walker of this case holds
  the same tiled tree, and its check compares the topology and the central
  length of walker 0 only. The real trees were read after one walk pass
  from the start trees (mean leaf depth 14, 26 and 36, largest 29, 53 and
  76). Trees that become deeper over a long run of SPR moves are not
  covered.
- The divergence pass adds 0.1 to 0.4 ms to the column pass at every size.
- The peel's log-likelihood in the fused and separate kernels differed from
  the peel alone by at most 3.8 × 10⁻¹⁶ relative, on DNA only. The peel code
  is the same, so the probable cause is that the compiler contracts
  multiplies and adds into fma differently in the larger kernels.

WGSL (Python engine through wgpu and Vulkan, workgroups of 64). The peel is
`walker_peel.wgsl` with every node peeled, as on the first step of a pass;
later steps peel only the changed nodes, so the peel times are an upper
bound. "Columns" is a dispatch of 4 workgroups for each walker whose
invocations take the column items in strides; the walk builds the post-order
position of each internal node in workgroup memory first. "Fused" adds those
workgroups to the peel dispatch. "Reduction" is one workgroup for each walker
that reduces `s_T` and the divergences against three anchors, which the
placement dispatch would add. The walker count is the largest that one 2 GB
storage binding holds. A time is the best of 7 submissions of 4 copies of the
dispatches, divided by 4. The time runs from the start of `Resident.run` to
the end of the device work, so it includes the encoding of the dispatches on
the host.

| Taxa | States | M | N | Peel | Columns walk1 | Columns post8 | Reduction | Peel then columns walk1 | Fused walk1 | Peel then columns post8 | Fused post8 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | DNA | 192 | 4096 | 3.00 | 0.97 | 2.59 | 0.33 | 4.03 | 3.83 | 5.28 | 4.91 |
| 128 | DNA | 192 | 16384 | 3.24 | 3.57 | 7.21 | 1.24 | 6.41 | 6.68 | 9.88 | 9.41 |
| 128 | protein | 192 | 4096 | 22.81 | 1.22 | 2.58 | 0.29 | 23.52 | 23.06 | 25.09 | 22.51 |
| 128 | protein | 192 | 16384 | 23.55 | 3.61 | 7.20 | 1.08 | 26.98 | 24.75 | 30.14 | 24.22 |
| 512 | DNA | 192 | 4096 | 11.88 | 1.67 | 5.13 | 0.26 | 12.97 | 12.32 | 16.33 | 16.52 |
| 512 | DNA | 192 | 16384 | 11.88 | 5.50 | 17.78 | 1.06 | 16.97 | 17.16 | 30.42 | 30.50 |
| 512 | protein | 131 | 4096 | 77.40 | 1.15 | 3.85 | 0.28 | 78.40 | 76.81 | 81.08 | 81.62 |
| 512 | protein | 131 | 16384 | 77.43 | 4.34 | 13.27 | 1.09 | 82.14 | 77.37 | 90.43 | 87.84 |
| 2048 | DNA | 65 | 4096 | 16.58 | 1.66 | 5.85 | 0.36 | 17.70 | 20.88 | 22.28 | 26.50 |
| 2048 | DNA | 65 | 16384 | 16.48 | 5.92 | 21.39 | 0.89 | 22.24 | 26.16 | 42.16 | 42.10 |
| 2048 | protein | 32 | 4096 | 144.64 | 1.70 | 5.24 | 0.34 | 145.72 | 155.88 | 149.06 | 162.33 |
| 2048 | protein | 32 | 16384 | 144.71 | 5.52 | 19.24 | 0.84 | 149.70 | 155.69 | 163.92 | 163.03 |

- **The parent walk is again the faster algorithm**, 2 to 4 times faster
  than post8.
- **Fusing helps on protein at 128 and 512 taxa, and hurts at 2048 taxa.**
  Against the peel then the column dispatch, the fused walk1 dispatch was
  0.5 and 2.2 ms faster at 128 protein taxa (N = 4096 and 16384), and 1.6
  and 4.8 ms faster at 512 protein taxa (4.8 ms is about 6% of the pair).
  On DNA at 128 and 512 taxa the two forms differ by less than 0.7 ms.
  With 2048 taxa the fused walk1 dispatch was 3 to 10 ms slower. Two
  explanations are hypotheses that this study did not test: the column
  workgroups fill a device that the protein peel leaves partly idle, and at
  2048 taxa every workgroup of the fused pipeline holds the 8 KB of
  workgroup memory that the column workgroups declare.
- **Storage buffers**, counted by hand from the bindings of each kernel
  (`WGSL_BUFFERS` in the script). The peel binds 6. The column dispatch
  binds 4 (the quartet table, the states, the post-orders and the column
  buffer). The
  fused peel binds 8, the browser limit: the quartet table packs into the
  peel's input buffer, and the states and the column buffer are new. The
  reduction binds 3; inside the placement dispatch, which binds 5, the
  anchor tables pack into its data buffer and the column buffer is a sixth.
- At 192 walkers (128 and 512 DNA taxa) the WGSL column dispatch took 2.3
  to 2.7 times the CUDA column pass.

Every kernel was checked against `quartet_columns` on the same trees. The
topology was equal in every column. The largest relative error of a central
or pendant length was 4.6 × 10⁻⁷, against the float32 column bound
γ_(n_nodes−1)(u32) + γ_(n_nodes−1)(u64) of 1.5 × 10⁻⁵ to 2.4 × 10⁻⁴.
`s_T` was within the σ of `hifuku.precision`. The error of each d² against
an anchor was at most 0.2% of `quartet_squared_distance_error(kind="float32")`
on WGSL and at most 0.04% on CUDA, at the depth of the kernel's reduction
(128 threads on CUDA, 64 on WGSL). The bound is a worst case, and the
observed errors are at least 500 times below it, so this check catches
gross errors only.

## A quartet survey against the branch-score survey

`end_to_end.py` surveyed the ten core genes of
`studies/ncldv-markers/results_core/20261211T084338Z` with the quartet metric
(run `results_survey/20261223T223157Z`, commit f34be10, CUDA on the NVIDIA
GB10, 6 min 34 s). The settings are those of the branch-score survey
`studies/chart-fidelity/results_survey/20261222T094751Z` (commit 400a80f): the
LG model, 600,000 variations for each gene, seed 0, and the default archive
settings and halt rule. Neither survey halted: each gene still grew at
600,000 variations. The measure run `results_measure/20261224T052512Z`
(commit cca855f, about 50 minutes on the NVIDIA GB10) measured both survey
files with `measure_survey.py`. Its branch-score tables equal the
chart-fidelity measure run `results_measure/20261222T132033Z` in every
column the two share. Its `settings.json` holds the SHA-256 of the files
that it read:

- `results_survey/20261223T223157Z/quartet_survey.h5`:
  `255d05b6c8f4f839fe70d82567227af727ceb9602f1366f0667c9a34a87cb8d6`
- `chart-fidelity/results_survey/20261222T094751Z/chart_fidelity.h5`:
  `548c7e9d5a54586a765c496d068a6956b7f87ec9d497c304c20e0c1d4174a896`

The quartet survey placed each gene with the anchor distances measured
again on its placement taxa, the taxa that it shares with all three
anchors, on its sample of N_g quartets. The positions of the quartet elites
in the plane come from these distances. The earlier measure run
`results_measure/20261223T224449Z` (commit f15b566) mapped them with the
stored anchor distances of the chart search, each measured on the taxa that
its anchor pair shares. Those distances are 0.984 to 1.021 times the
distances on the placement taxa. Its chart measures of the quartet survey
are superseded. Its branch-score tables, and every quartet column that does not
read the chart positions, equal those of the new run.

Four things differ between the two surveys besides the metric, and every
comparison below includes these differences:

- **The charts.** `hifuku run` chose the charts with each metric, and no
  chart is the same. So a gene sits on different anchors in each survey.
- **The cell.** The branch-score cell is the resonant cell, 0.0122 to
  0.0335. The quartet cell is `ARCHIVE_CELL`, 0.02.
- **The elite count.** The quartet survey kept 27,697 elites, the
  branch-score survey 8,029. Trustworthiness and continuity at k = 10 depend
  on the number of points, so the third table compares them on subsets of
  the quartet elites of the branch-score size. Each subset is evenly spaced
  in the key order of the archive, and is not random.
- **The distance scale.** The out-of-plane residual z and the median
  distances are in the units of each metric, so they do not compare across
  the metrics. The fraction kept, the in-cell ratio and the rank measures
  have no unit.

pATPase on its quartet chart needed N = 31,965 quartets for the cell, above
the cap of 16,384, and was placed on 16,384 with a warning. Every record of
both surveys holds the same 49 taxa, the taxa that the core alignments
share. For the exact distances, the quartet elites of each record were
compared on one sample of 16,384 of the 211,876 quartets of those 49 taxa.

### Chart fidelity of each record

The record measure of `hifuku.fidelity`, with the exact limit of the branch
score (4,000 elites) for both metrics. T and C are exact up to 4,000 elites,
and estimated from 400 sampled elites, with a standard error, above it.
Above 4,000 elites the fraction kept is also an estimate from the sampled
rows (marked †); the value from the full distance matrix follows it in
parentheses.

| gene | metric | chart | cell | N_g | elites | T | C | kept | z median | in cell |
|---|---|---|---|---|---|---|---|---|---|---|
| capsid | branch score | capsid+primase+rnapol1 | 0.0131 | - | 997 | 0.942 | 0.983 | 0.134 | 0.354 | 0.454 |
| capsid | quartet | capsid+capsid-polinto+pATPase-polinto | 0.0200 | 7689 | 1755 | 0.959 | 0.988 | 0.340 | 0.146 | 0.230 |
| capsid-polinto | branch score | capsid+capsid-polinto+rnapol1 | 0.0132 | - | 1615 | 0.823 | 0.965 | 0.130 | 0.291 | 0.555 |
| capsid-polinto | quartet | capsid-polinto+dnapol+pATPase-polinto | 0.0200 | 4399 | 1471 | 0.959 | 0.987 | 0.382 | 0.157 | 0.256 |
| dnapol | branch score | dnapol+pATPase+rnapol2 | 0.0335 | - | 409 | 0.954 | 0.979 | 0.277 | 0.237 | 0.525 |
| dnapol | quartet | capsid-polinto+dnapol+pATPase-polinto | 0.0200 | 1812 | 1629 | 0.971 | 0.990 | 0.372 | 0.128 | 0.182 |
| pATPase | branch score | dnapol+pATPase+rnapol2 | 0.0296 | - | 599 | 0.949 | 0.977 | 0.243 | 0.269 | 0.474 |
| pATPase | quartet | pATPase+rnapol1+rnapol2 | 0.0200 | 16384 | 6670 | 0.923 ± 0.004 | 0.989 ± 0.001 | 0.283† (0.291) | 0.119 | 0.299 |
| pATPase-polinto | branch score | pATPase-polinto+tf2s+vltf3 | 0.0153 | - | 753 | 0.936 | 0.979 | 0.129 | 0.322 | 0.426 |
| pATPase-polinto | quartet | capsid-polinto+dnapol+pATPase-polinto | 0.0200 | 2397 | 2289 | 0.958 | 0.989 | 0.393 | 0.147 | 0.256 |
| primase | branch score | capsid+primase+rnapol1 | 0.0122 | - | 1095 | 0.926 | 0.977 | 0.247 | 0.307 | 0.555 |
| primase | quartet | primase+tf2s+vltf3 | 0.0200 | 2130 | 1251 | 0.944 | 0.983 | 0.268 | 0.142 | 0.293 |
| rnapol1 | branch score | capsid+primase+rnapol1 | 0.0132 | - | 475 | 0.958 | 0.964 | 0.143 | 0.230 | 0.413 |
| rnapol1 | quartet | pATPase+rnapol1+rnapol2 | 0.0200 | 7394 | 4623 | 0.942 ± 0.003 | 0.991 ± 0.001 | 0.299† (0.304) | 0.097 | 0.162 |
| rnapol2 | branch score | dnapol+pATPase+rnapol2 | 0.0301 | - | 406 | 0.947 | 0.970 | 0.236 | 0.249 | 0.503 |
| rnapol2 | quartet | pATPase+rnapol1+rnapol2 | 0.0200 | 5974 | 4050 | 0.931 ± 0.004 | 0.990 ± 0.001 | 0.303† (0.304) | 0.089 | 0.152 |
| tf2s | branch score | pATPase-polinto+tf2s+vltf3 | 0.0157 | - | 928 | 0.954 | 0.984 | 0.145 | 0.340 | 0.409 |
| tf2s | quartet | primase+tf2s+vltf3 | 0.0200 | 3240 | 2397 | 0.928 | 0.985 | 0.287 | 0.189 | 0.270 |
| vltf3 | branch score | pATPase-polinto+tf2s+vltf3 | 0.0187 | - | 752 | 0.951 | 0.979 | 0.222 | 0.331 | 0.498 |
| vltf3 | quartet | primase+tf2s+vltf3 | 0.0200 | 2072 | 1562 | 0.904 | 0.979 | 0.276 | 0.153 | 0.336 |

### Ordination quality and the measures of a mapping

From the full exact distance matrix of each record, with the measures of
the study chart-fidelity. "chart" is the chart positions, "plane" is
two-dimensional classical scaling of the exact distances. MST is the minimum
spanning tree extension factor. "first dim ≥ 0.95" is the first dimension of
classical scaling at which T and C both pass 0.95. AMI is the adjusted mutual
information of the clusterings from the exact distances and from the chart.

| gene | metric | chart T | chart C | chart r² | chart MST | plane T | plane C | plane r² | plane kept | plane MST | T·C at 2 dims | first dim ≥ 0.95 | intrinsic dim | silhouette exact | inflation | AMI |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| capsid | branch score | 0.942 | 0.983 | 0.629 | 2.026 | 0.935 | 0.963 | 0.862 | 0.526 | 3.682 | 0.900 | 3 | 1.102 | 0.369 | 0.056 | 0.624 |
| capsid | quartet | 0.959 | 0.988 | 0.818 | 2.410 | 0.952 | 0.988 | 0.869 | 0.616 | 2.531 | 0.940 | 2 | 1.455 | 0.362 | 0.165 | 0.726 |
| capsid-polinto | branch score | 0.823 | 0.965 | 0.308 | 3.826 | 0.880 | 0.961 | 0.826 | 0.404 | 4.138 | 0.846 | 4 | 3.464 | 0.328 | 0.034 | 0.133 |
| capsid-polinto | quartet | 0.959 | 0.987 | 0.885 | 2.273 | 0.968 | 0.988 | 0.906 | 0.633 | 2.570 | 0.956 | 2 | 1.153 | 0.256 | 0.170 | 0.001 |
| dnapol | branch score | 0.954 | 0.979 | 0.788 | 1.828 | 0.959 | 0.977 | 0.837 | 0.484 | 2.184 | 0.937 | 2 | 1.064 | 0.209 | 0.145 | 0.302 |
| dnapol | quartet | 0.971 | 0.990 | 0.835 | 2.137 | 0.975 | 0.992 | 0.914 | 0.666 | 2.294 | 0.967 | 2 | 1.301 | 0.233 | 0.156 | 0.587 |
| pATPase | branch score | 0.949 | 0.977 | 0.735 | 2.133 | 0.940 | 0.974 | 0.787 | 0.436 | 2.619 | 0.916 | 3 | 1.398 | 0.177 | 0.152 | 0.389 |
| pATPase | quartet | 0.919 | 0.989 | 0.613 | 3.803 | 0.949 | 0.992 | 0.779 | 0.510 | 3.601 | 0.941 | 3 | 1.285 | 0.318 | 0.037 | 0.000 |
| pATPase-polinto | branch score | 0.936 | 0.979 | 0.614 | 2.290 | 0.951 | 0.980 | 0.845 | 0.451 | 2.572 | 0.932 | 2 | 1.278 | 0.315 | 0.043 | 0.070 |
| pATPase-polinto | quartet | 0.958 | 0.989 | 0.802 | 2.457 | 0.954 | 0.990 | 0.866 | 0.590 | 2.701 | 0.944 | 2 | 1.294 | 0.212 | 0.182 | 0.584 |
| primase | branch score | 0.926 | 0.977 | 0.597 | 2.529 | 0.966 | 0.976 | 0.752 | 0.462 | 3.138 | 0.943 | 2 | 1.102 | 0.297 | 0.309 | 0.930 |
| primase | quartet | 0.944 | 0.983 | 0.783 | 2.408 | 0.959 | 0.984 | 0.844 | 0.587 | 2.707 | 0.944 | 2 | 1.088 | 0.253 | 0.125 | 0.377 |
| rnapol1 | branch score | 0.958 | 0.964 | 0.738 | 2.047 | 0.953 | 0.978 | 0.846 | 0.497 | 2.177 | 0.932 | 2 | 1.003 | 0.194 | 0.152 | 0.026 |
| rnapol1 | quartet | 0.935 | 0.991 | 0.651 | 2.904 | 0.958 | 0.991 | 0.797 | 0.565 | 3.076 | 0.950 | 2 | 1.391 | 0.301 | 0.070 | 0.627 |
| rnapol2 | branch score | 0.947 | 0.970 | 0.715 | 2.001 | 0.940 | 0.970 | 0.786 | 0.439 | 2.337 | 0.911 | 3 | 1.786 | 0.179 | 0.184 | 0.364 |
| rnapol2 | quartet | 0.937 | 0.992 | 0.723 | 2.707 | 0.956 | 0.993 | 0.832 | 0.607 | 2.891 | 0.949 | 2 | 1.447 | 0.370 | -0.025 | 0.000 |
| tf2s | branch score | 0.954 | 0.984 | 0.755 | 2.192 | 0.958 | 0.984 | 0.779 | 0.403 | 2.442 | 0.943 | 2 | 1.134 | 0.194 | 0.203 | 0.410 |
| tf2s | quartet | 0.928 | 0.985 | 0.690 | 2.840 | 0.920 | 0.985 | 0.740 | 0.487 | 3.203 | 0.907 | 3 | 1.221 | 0.211 | 0.168 | 0.003 |
| vltf3 | branch score | 0.951 | 0.979 | 0.789 | 2.289 | 0.950 | 0.976 | 0.815 | 0.413 | 2.716 | 0.927 | 3 | 3.086 | 0.229 | 0.208 | 0.001 |
| vltf3 | quartet | 0.904 | 0.979 | 0.608 | 2.687 | 0.917 | 0.981 | 0.767 | 0.499 | 3.076 | 0.900 | 3 | 1.502 | 0.244 | 0.087 | 0.155 |

### Trustworthiness and continuity at one elite count

An evenly spaced subset of the quartet elites of each gene, of the size of
its branch-score archive. capsid-polinto is left out: its quartet archive
holds fewer elites than its branch-score archive.

| gene | subset | branch score chart T | quartet chart T | branch score chart C | quartet chart C | branch score plane T | quartet plane T | branch score plane C | quartet plane C |
|---|---|---|---|---|---|---|---|---|---|
| capsid | 997 of 1755 | 0.942 | 0.957 | 0.983 | 0.985 | 0.935 | 0.948 | 0.963 | 0.984 |
| dnapol | 409 of 1629 | 0.954 | 0.968 | 0.979 | 0.982 | 0.959 | 0.974 | 0.977 | 0.987 |
| pATPase | 599 of 6670 | 0.949 | 0.896 | 0.977 | 0.962 | 0.940 | 0.932 | 0.974 | 0.973 |
| pATPase-polinto | 753 of 2289 | 0.936 | 0.953 | 0.979 | 0.981 | 0.951 | 0.952 | 0.980 | 0.984 |
| primase | 1095 of 1251 | 0.926 | 0.942 | 0.977 | 0.982 | 0.966 | 0.959 | 0.976 | 0.983 |
| rnapol1 | 475 of 4623 | 0.958 | 0.916 | 0.964 | 0.968 | 0.953 | 0.937 | 0.978 | 0.971 |
| rnapol2 | 406 of 4050 | 0.947 | 0.926 | 0.970 | 0.974 | 0.940 | 0.953 | 0.970 | 0.979 |
| tf2s | 928 of 2397 | 0.954 | 0.919 | 0.984 | 0.975 | 0.958 | 0.913 | 0.984 | 0.977 |
| vltf3 | 752 of 1562 | 0.951 | 0.897 | 0.979 | 0.970 | 0.950 | 0.912 | 0.976 | 0.973 |

### What the numbers show

- The fraction of squared distance kept was higher with the quartet metric
  for all ten genes: on the chart, a median of 0.304 (0.268 to 0.393)
  against 0.184 (0.129 to 0.277), and in the best plane, 0.589 (0.487 to
  0.666) against 0.445 (0.403 to 0.526).
- On all elites, chart continuity was higher with the quartet metric for
  nine genes and lower by 0.0005 for vltf3; plane continuity was
  higher for all ten. Chart trustworthiness was higher for five genes and
  lower for five.
- At one elite count, chart trustworthiness was higher with the quartet
  metric for four of nine genes and lower for five, and chart continuity
  higher for six. The five genes with lower trustworthiness are the three
  genes of the quartet chart pATPase+rnapol1+rnapol2, and tf2s and vltf3 of
  the quartet chart primase+tf2s+vltf3.
- capsid-polinto, the gene with the lowest branch-score chart
  trustworthiness (0.823), had 0.959 with the quartet metric, on a
  different chart.
- The in-cell ratio was lower with the quartet metric for all ten genes
  (0.152 to 0.336 against 0.409 to 0.555), at a cell of 0.02 against
  0.0122 to 0.0335. The ratio depends on the cell, so this does not separate
  the metric from the cell.
- Two-dimensional classical scaling passed T and C of 0.95 at two
  dimensions for seven genes with the quartet metric and for five with the
  branch score.
- The minimum spanning tree extension factor of the chart was higher with
  the quartet metric for eight genes.

The two surveys differ in their charts, cells and elite counts as well as
in their metric. This comparison does not separate those effects. The two
controls below each remove some of them.

### Controls: each survey's elites under both metrics, and the charts and cell held fixed

`end_to_end.py control` surveyed the same ten genes with the branch-score
metric (w = 0.5) on the four charts of the quartet survey, with its gene
assignment, at a cell of 0.02, with the other settings unchanged (run
`results_control/20261224T002005Z`, commit 965e09a, CUDA on the NVIDIA
GB10, 6 min 18 s). The run holds the plan and the batch file that it
wrote. `end_to_end.py controls` measured it and the two earlier survey
files (run `results_controls/20261224T061518Z`, commit cca855f, about 8
minutes); its `settings.json` holds the SHA-256 of each input file. The
control survey file has the SHA-256
`b83fcf40d2b9527c89018bd89da697a4e2f947930217eed26077d4f1f9890061`. The
earlier controls run `results_controls/20261224T002918Z` (commit 965e09a)
mapped the quartet elites with the stored anchor distances of the chart
search. Of its
tables, only the chart T and C of the quartet subsets
(`quartet_matched/`) read those positions, and the new run supersedes
them. Its other tables equal those of the new run.

**Cross-metric measure.** The elites of a survey are a set of trees, and
either metric can measure their distances. The measures below need only
those distances: the best plane (two-dimensional classical scaling), the
dimension count and the clusters. The chart measures are absent, because a
chart belongs to the metric that made it. "own" is the metric of the
survey, and "other" is the other metric.

| elites | gene | n | plane kept own | other | plane T own | other | plane C own | other | first dim ≥ 0.95 own | other | silhouette own | other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branch score | capsid | 997 | 0.526 | 0.525 | 0.935 | 0.965 | 0.963 | 0.986 | 3 | 2 | 0.369 | 0.323 |
| branch score | capsid-polinto | 1615 | 0.404 | 0.502 | 0.880 | 0.903 | 0.961 | 0.966 | 4 | 4 | 0.328 | 0.568 |
| branch score | dnapol | 409 | 0.484 | 0.713 | 0.959 | 0.943 | 0.977 | 0.967 | 2 | 3 | 0.209 | 0.526 |
| branch score | pATPase | 599 | 0.436 | 0.556 | 0.940 | 0.971 | 0.974 | 0.986 | 3 | 2 | 0.177 | 0.310 |
| branch score | pATPase-polinto | 753 | 0.451 | 0.601 | 0.951 | 0.964 | 0.980 | 0.984 | 2 | 2 | 0.315 | 0.391 |
| branch score | primase | 1095 | 0.462 | 0.640 | 0.966 | 0.957 | 0.976 | 0.982 | 2 | 2 | 0.297 | 0.472 |
| branch score | rnapol1 | 475 | 0.497 | 0.632 | 0.953 | 0.963 | 0.978 | 0.980 | 2 | 2 | 0.194 | 0.483 |
| branch score | rnapol2 | 406 | 0.439 | 0.594 | 0.940 | 0.951 | 0.970 | 0.973 | 3 | 2 | 0.179 | 0.475 |
| branch score | tf2s | 928 | 0.403 | 0.517 | 0.958 | 0.934 | 0.984 | 0.984 | 2 | 3 | 0.194 | 0.321 |
| branch score | vltf3 | 752 | 0.413 | 0.544 | 0.950 | 0.937 | 0.976 | 0.978 | 3 | 3 | 0.229 | 0.380 |
| quartet | capsid | 1755 | 0.616 | 0.267 | 0.952 | 0.878 | 0.988 | 0.969 | 2 | 3 | 0.362 | 0.456 |
| quartet | capsid-polinto | 1471 | 0.633 | 0.310 | 0.968 | 0.920 | 0.988 | 0.970 | 2 | 4 | 0.256 | 0.466 |
| quartet | dnapol | 1629 | 0.666 | 0.340 | 0.975 | 0.914 | 0.992 | 0.976 | 2 | 3 | 0.233 | 0.169 |
| quartet | pATPase | 6670 | 0.510 | 0.215 | 0.949 | 0.838 | 0.992 | 0.960 | 3 | 5 | 0.318 | 0.319 |
| quartet | pATPase-polinto | 2289 | 0.590 | 0.258 | 0.954 | 0.831 | 0.990 | 0.963 | 2 | 4 | 0.212 | 0.227 |
| quartet | primase | 1251 | 0.587 | 0.283 | 0.959 | 0.907 | 0.984 | 0.961 | 2 | 4 | 0.253 | 0.563 |
| quartet | rnapol1 | 4623 | 0.565 | 0.249 | 0.958 | 0.883 | 0.991 | 0.972 | 2 | 3 | 0.301 | 0.168 |
| quartet | rnapol2 | 4050 | 0.607 | 0.222 | 0.956 | 0.831 | 0.993 | 0.951 | 2 | 5 | 0.370 | 0.258 |
| quartet | tf2s | 2397 | 0.487 | 0.209 | 0.920 | 0.849 | 0.985 | 0.964 | 3 | 5 | 0.211 | 0.152 |
| quartet | vltf3 | 1562 | 0.499 | 0.317 | 0.917 | 0.891 | 0.981 | 0.954 | 3 | 3 | 0.244 | 0.154 |

On the elites of the branch-score survey, the quartet distances gave a
higher plane fraction kept for nine genes (median 0.575 against 0.445),
higher plane continuity for nine, higher plane trustworthiness for six,
and a pass at two dimensions for six genes against five. On the elites of
the quartet survey, the branch-score distances gave a lower plane fraction
kept, trustworthiness and continuity for all ten genes (median kept 0.263
against 0.589), and no gene passed at two dimensions, against seven. The
silhouette of the exact distances was higher under the quartet distances
for nine genes of the branch-score elites, and for five of the quartet
elites. So, on both sets of trees, the plane of the quartet distances kept
more of the squared distance than the plane of the branch-score distances.

**Charts and cell held fixed.** The control survey and the quartet survey
have the same charts, gene assignment and cell, and differ in the metric.
The elite count is still a result of the metric: on the same charts and
cell, the branch score filled 7,148 cells and the quartet metric 27,697.
All control records are below 4,000 elites, so their T and C are exact.
The last four columns are the chart T and C of an evenly spaced subset of
the quartet elites (archive key order, not random) of the control size.

| gene | chart | n control | n quartet | T control | T quartet | C control | C quartet | kept control | kept quartet | in cell control | in cell quartet | subset T | subset C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| capsid | capsid+capsid-polinto+pATPase-polinto | 757 | 1755 | 0.868 | 0.959 | 0.964 | 0.988 | 0.134 | 0.340 | 0.551 | 0.230 | 0.952 | 0.981 |
| capsid-polinto | capsid-polinto+dnapol+pATPase-polinto | 588 | 1471 | 0.936 | 0.959 | 0.980 | 0.987 | 0.118 | 0.382 | 0.399 | 0.256 | 0.956 | 0.981 |
| dnapol | capsid-polinto+dnapol+pATPase-polinto | 433 | 1629 | 0.949 | 0.971 | 0.975 | 0.990 | 0.153 | 0.372 | 0.489 | 0.182 | 0.969 | 0.982 |
| pATPase | pATPase+rnapol1+rnapol2 | 1320 | 6670 | 0.883 | 0.923 ± 0.004 | 0.967 | 0.989 ± 0.001 | 0.219 | 0.291 | 0.659 | 0.299 | 0.911 | 0.976 |
| pATPase-polinto | capsid-polinto+dnapol+pATPase-polinto | 565 | 2289 | 0.951 | 0.958 | 0.977 | 0.989 | 0.163 | 0.393 | 0.465 | 0.256 | 0.944 | 0.978 |
| primase | primase+tf2s+vltf3 | 447 | 1251 | 0.963 | 0.944 | 0.988 | 0.983 | 0.186 | 0.268 | 0.311 | 0.293 | 0.935 | 0.973 |
| rnapol1 | pATPase+rnapol1+rnapol2 | 812 | 4623 | 0.900 | 0.942 ± 0.003 | 0.966 | 0.991 ± 0.001 | 0.220 | 0.304 | 0.592 | 0.162 | 0.919 | 0.977 |
| rnapol2 | pATPase+rnapol1+rnapol2 | 1055 | 4050 | 0.896 | 0.931 ± 0.004 | 0.964 | 0.990 ± 0.001 | 0.248 | 0.304 | 0.633 | 0.152 | 0.916 | 0.982 |
| tf2s | primase+tf2s+vltf3 | 506 | 2397 | 0.962 | 0.928 | 0.975 | 0.985 | 0.172 | 0.287 | 0.427 | 0.270 | 0.916 | 0.966 |
| vltf3 | primase+tf2s+vltf3 | 665 | 1562 | 0.963 | 0.904 | 0.983 | 0.979 | 0.243 | 0.276 | 0.426 | 0.336 | 0.895 | 0.969 |

T and C are the record measure; "kept" is the chart fraction kept from the
full distance matrix. On the same charts and cell:

- The chart fraction kept was higher with the quartet metric for all ten
  genes (median 0.304 against 0.179), and the plane fraction kept for nine
  (median 0.589 against 0.438; primase lower).
- The in-cell ratio was lower with the quartet metric for all ten genes.
  At one cell, this difference is not an effect of the cell.
- Record trustworthiness was higher with the quartet metric for seven
  genes and lower for primase, tf2s and vltf3, the three genes of the chart
  primase+tf2s+vltf3. Record continuity was higher for eight.
- At the control elite count, the chart trustworthiness of the quartet
  subset was higher for six genes and its continuity for seven.
- Two-dimensional classical scaling passed T and C of 0.95 at two
  dimensions for seven genes with the quartet metric and for five with the
  branch score.
- The minimum spanning tree extension factor of the chart was higher with
  the quartet metric for seven genes.

The controls hold the charts, the cell and the set of trees fixed, one at a
time. They do not hold the elite count fixed, because the metric sets it.

## Open questions

- How to know W before a survey, when the mix and the cell size are
  chosen. W comes from the elites, so a static choice needs an estimate
  first, for example from a short pilot survey.
- How W changes with m. The GTDB trees have no survey elites to measure it.
- What a fixed cell means for walkers. On a large tree most NNIs move a
  tree much less than one cell, and a few NNIs on deep edges move it far.
  The resonance of the cell with one move, as in the branch-score
  derivation, does not hold.
- How large the factor of the position error is for elites near their
  anchors, at large m.

## Pair distances of the elites in the browser

The browser page draws the minimum spanning tree of a quartet survey's
elites from their quartet distances on the cloud sample. A worker reads the
quartet columns of the elites (`mst.js`, `quartetTreeInputs`). Then the WGSL
pair kernel (`gpu/pairs.js`, the kernel of `hifuku.wgsl.pairs`) fills the
squared distance of every pair. The times below are of the page's own code
(`quartetTreeInputs`, then `pairSquaredDistances`), run under Node on Dawn,
the WebGPU of the vitest suite, and not in a browser. The elites are those
of the vltf3 record of survey `results_survey/20261224T091503Z`, the
largest record of the NCLDV quartet survey, and its first 1,000 elites. The
sample is the cap, 16,384 quartets, and the kernel runs at
`QUARTET_PAIR_THREADS` = 64 and `QUARTET_PAIR_SUBMIT` = 16,384. The device
fill excludes the compilation of the kernel, which a first warm-up call
made.

| Elites | Pairs | Columns (CPU) | Fill, GB10 GPU | Fill, llvmpipe |
|---|---|---|---|---|
| 1,582 | 1,250,571 | 6.0 s | 0.88 s | 23.8 s |
| 1,000 | 499,500 | 3.8 s | 0.34 s | 9.5 s |

The GPU is the NVIDIA GB10, through Dawn on Vulkan. llvmpipe is Mesa's
software Vulkan device on the 20 CPU cores of the same machine, forced with
`VK_ICD_FILENAMES`. The machine ran no other study during these
measurements (load average 3 to 6). The columns are read on one CPU core
in each run. The table gives those of the llvmpipe run, and the GB10 run
gave the same to 0.1 s. Python's `pair_squared_distances` took 0.31 s on
the GB10 and 8.4 s on llvmpipe for 1,000 trees (the timing of
`QUARTET_PAIR_SUBMIT` in `constants.py`), near the fills of the page's
code.

An earlier measurement, under full CPU contention from a numba study run
(load average 20 to 28), gave llvmpipe fills of 56 s and 18.5 s, and
columns of 6.4 to 9.7 s and 5.4 to 6.1 s. The GPU fills were 0.94 s and
0.42 s.

On the GB10, the device fill takes less than 1 s at 1,582 elites. The
columns cost more than the fill: about 4 ms for each elite. So the page
reads them in a worker, and it stays responsive. On llvmpipe, the fill of
the largest record takes about 24 s, and the page shows its progress.
