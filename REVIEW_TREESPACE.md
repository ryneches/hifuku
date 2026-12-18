# Project review through St. John (2017) and Smith (2022)

Two reviews of tree space, read against Hifuku's design and measured against
Hifuku's own output.

- St. John, K. (2017). Review paper: the shape of phylogenetic treespace.
  *Systematic Biology* **66**(1), e83-e94.
  [Note](docs/theory/literature/stjohn2017shape.md).
- Smith, M. R. (2022). Robust analysis of phylogenetic tree space.
  *Systematic Biology* **71**(5), 1255-1270.
  [Note](docs/theory/literature/smith2022robust.md).

St. John surveys the spaces that tree metrics and rearrangement moves define,
and what is known about searching them. Smith tests whether the pictures people
draw of those spaces are faithful, over 128 data sets, scored against an
external standard the pipeline cannot see. Together they set a standard for a
project that both searches tree space and draws it. Hifuku does both, and the
two activities are coupled in a way neither paper considers.

## 1. The coupling that makes these papers load-bearing

Smith's subject is a mapping computed from a set of trees after a search. The
risk he documents is that a reader draws a false conclusion from a distorted
picture. The trees themselves are unaffected.

Hifuku's chart is not only a picture. It is the behavior descriptor of the
quality-diversity search. The niche grid is laid on the chart's two barycentric
coordinates, and the archive keeps one tree per niche. So the chart decides
which trees the survey treats as the same and which as different, and
therefore which trees are kept and which are discarded. Distortion in the chart
does not only mislead a reader. It changes the contents of the archive.

This is the lens that makes the two papers worth a deep reading, and it is the
organizing idea of the findings below. Each measurement asks the usual
visualization question and then asks the search question behind it.

## 2. What the design already gets right

Six points, stated first because the findings that follow are not a verdict on
the whole design.

**The chart is fixed before the search.** Hillis et al. (2005) complain that a
layout computed from a sample of trees changes whenever a tree is added. Smith
inherits that problem: every mapping he tests is fitted to its tree set.
Hifuku's chart is fixed by three anchor trees before any survey starts, so
coordinates are stable, comparable between runs, and comparable between genes
on one chart. This is a real advance over the tools in Section 1 of the theory
overview, and neither paper offers a method with the property.

**The out-of-plane residual is already the right diagnostic.** Smith's
recommendation 4 is to examine higher dimensions for structure the first two
do not show. Hifuku stores, for every placed tree, the distance from the chart
plane. Section 7.3 of the overview states the consequence correctly: the
projection never lengthens a distance, so two elites can be farther apart in
tree space than they appear, and never closer. I verified the statement
symbolically, with the bound it implies, in
`docs/theory/algebra/smith2022robust-kuhner1994-chart-review.py`, result 3. For
a chart gap \( g \) and out-of-plane residuals \( z_a, z_b \), the tree
distance lies in
\( [\sqrt{g^2 + (z_a - z_b)^2},\ \sqrt{g^2 + (z_a + z_b)^2}] \).

**The ordination is already scored.** `hifuku.ordination` computes
trustworthiness, continuity, intrinsic dimension and neighbor rank, and Section
8.3 reports them. These are four of Smith's measures, in a project that
computed them before the paper was read. His recommendation 6, to document the
fidelity of a mapping, is met for the ordination.

**Clusters are never read off the picture.** Hifuku does not cluster an
archive to find islands of trees. Smith's sharpest warning, that clusters
interpreted from two-dimensional mappings should not be assumed genuine, lands
on a practice the project does not have.

**The move mix spans both of St. John's neighborhood classes.** The survey uses
NNI and SPR. St. John reports that the NNI treespace has many more attraction
basins than the TBR treespace (Kirkup and Kim 2000), and that maximum parsimony
has a single attraction basin under SPR and TBR but terraces under NNI where a
search gets stuck (Urheim et al. 2016). A mix that is 10% SPR and 25% NNI by
default is on the right side of that result.

**Branch lengths are not optimized within a topology.** St. John records that
the maximum likelihood point for a fixed topology need not be unique (Steel
1994), so hill-climbing does not work for likelihood "even in a single
orthant". Hifuku moves branch lengths by random slide and scale and scores
every candidate exactly, which is the conservative choice that result calls
for.

## 3. Findings

All measurements are from a survey of the ten *Nucleocytoviricota* core
alignments of `studies/ncldv-markers/results_core/`, run with the LG model on
CUDA on the NVIDIA GB10, 600,000 variations per gene, 8029 elites over four
charts, 5 minutes 46 seconds. Tree distances are the chart's own metric,
computed exactly for every pair. A second run at 60,000 variations gave the
same qualitative picture, and the scripts are in Section 6.

### 3.1 The chart is a good neighborhood map and a poor distance map

For each gene: the chart against the best possible plane for the same trees,
which is two-dimensional classical scaling of the exact distances.

| gene | n | T×C chart | T×C best plane | r² chart | r² best plane | squared distance kept, chart | kept, best plane | MST extension |
| - | -: | -: | -: | -: | -: | -: | -: | -: |
| capsid-polinto | 1615 | 0.794 | 0.846 | 0.308 | 0.826 | 0.130 | 0.404 | 3.83 |
| capsid | 997 | 0.926 | 0.900 | 0.629 | 0.862 | 0.134 | 0.526 | 2.03 |
| primase | 1095 | 0.905 | 0.943 | 0.597 | 0.752 | 0.247 | 0.462 | 2.53 |
| rnapol1 | 475 | 0.924 | 0.932 | 0.738 | 0.846 | 0.143 | 0.497 | 2.05 |
| dnapol | 409 | 0.935 | 0.937 | 0.788 | 0.837 | 0.277 | 0.484 | 1.83 |
| pATPase | 599 | 0.928 | 0.916 | 0.735 | 0.787 | 0.243 | 0.436 | 2.13 |
| rnapol2 | 406 | 0.918 | 0.911 | 0.715 | 0.786 | 0.236 | 0.439 | 2.00 |
| pATPase-polinto | 753 | 0.916 | 0.932 | 0.614 | 0.845 | 0.129 | 0.451 | 2.29 |
| tf2s | 928 | 0.939 | 0.943 | 0.755 | 0.779 | 0.145 | 0.403 | 2.19 |
| vltf3 | 752 | 0.931 | 0.927 | 0.789 | 0.815 | 0.222 | 0.413 | 2.29 |

Two results, pulling in opposite directions.

The chart keeps neighborhoods about as well as the best plane. Eight of ten
genes reach a trustworthiness and continuity product above 0.90, and for five
genes the chart beats the optimal plane. A chart fixed by three anchor trees
before the search, costing nothing to compute per tree, is competitive with
scaling fitted to the finished cloud. This is a stronger result than I expected
and it deserves to be stated in the overview.

The chart is a poor map of distance. It keeps 13% to 28% of the squared
distance between elites, against 40% to 53% for the best plane. A typical
distance on the chart understates the tree distance by a factor between 1.9 and
2.8. Smith's minimum spanning tree extension factor, which is 1 when there is
no distortion, runs from 1.83 to 3.83.

The two results are consistent: the chart preserves the order of near
neighbors and compresses the scale. For a quality-diversity search, which needs
to know which trees are near which, that is close to the right trade. For a
reader measuring a gap between two high regions on the map, it is the wrong
one, and the overview does not currently say so with a number.

Severity: **moderate, and mostly a documentation gap.** The behavior is sound
and the direction of the bias is already stated in Section 7.3. The magnitude
is not.

### 3.2 A niche is wider in tree space than its chart width suggests

This is the finding that matters most, because it is about the archive and not
about the picture.

For every pair of elites lying within one cell width of each other on the
chart, their exact tree distance, against the spread of the whole cloud:

| gene | cell | pairs within one cell | median tree distance | 90th percentile | max | median over all pairs | ratio of medians |
| - | -: | -: | -: | -: | -: | -: | -: |
| capsid-polinto | 0.0132 | 1867 | 0.210 | 0.357 | 0.600 | 0.378 | 0.56 |
| capsid | 0.0131 | 727 | 0.187 | 0.367 | 0.590 | 0.411 | 0.45 |
| primase | 0.0122 | 767 | 0.240 | 0.384 | 0.580 | 0.433 | 0.55 |
| rnapol1 | 0.0132 | 431 | 0.108 | 0.190 | 0.278 | 0.263 | 0.41 |
| dnapol | 0.0335 | 463 | 0.150 | 0.214 | 0.284 | 0.286 | 0.53 |
| pATPase | 0.0296 | 710 | 0.159 | 0.262 | 0.346 | 0.336 | 0.47 |
| rnapol2 | 0.0301 | 490 | 0.151 | 0.236 | 0.305 | 0.300 | 0.50 |
| pATPase-polinto | 0.0153 | 918 | 0.152 | 0.266 | 0.442 | 0.358 | 0.43 |
| tf2s | 0.0157 | 1115 | 0.155 | 0.281 | 0.438 | 0.379 | 0.41 |
| vltf3 | 0.0187 | 817 | 0.189 | 0.297 | 0.409 | 0.379 | 0.50 |

Two trees that a survey may place in one niche are, at the median, 41% to 56%
of the cloud's median separation apart in tree space. At the 90th percentile
they are 0.19 to 0.38 apart, and the largest case reaches 0.60, which is close
to the diameter of the cloud.

The niche is the archive's unit of "different enough to keep". The measurement
says that unit is coarse: pairs of trees separated by a large fraction of the
whole explored region of tree space are candidates for the same cell, and the
archive keeps only the more likely of the two. The discarded tree is not a near
duplicate.

`EliteArchive`'s docstring already describes the fiber, the family of trees
that share chart coordinates, and states correctly that narrowing the grid does
not separate a fiber. That argument is about exact coincidence. This
measurement is about the ordinary case, and it is a different and larger
effect: the chart's compression of distance, measured in Section 3.1, means
that one cell width spans a wide range of tree distances.

This bears directly on what a QD-score counts. Pugh et al. (2016) weight every
niche equally on the assumption that the behavior space is the space of
interest. Here the behavior space is a compressed projection of the space of
interest, so coverage counts occupied coordinates of the projection, and the
relationship between that count and diversity in tree space is loose.

Severity: **high for interpretation, low for correctness.** Nothing computes a
wrong answer. The claim at risk is the implicit one that filling the chart
means covering tree space.

### 3.3 The chart inflates apparent cluster structure

Smith finds that mapping into two dimensions raises the silhouette coefficient
by about 0.3 on average, enough to turn structure that may not be genuine into
structure that looks reasonable. Repeating his test on these archives, with
average-linkage clustering and the best silhouette over two to eight clusters:

| gene | silhouette from exact distances | from chart coordinates | inflation | agreement of the two clusterings |
| - | -: | -: | -: | -: |
| capsid-polinto | 0.33 | 0.36 | +0.03 | 0.13 |
| capsid | 0.37 | 0.42 | +0.05 | 0.62 |
| primase | 0.30 | 0.61 | +0.31 | 0.93 |
| rnapol1 | 0.19 | 0.35 | +0.16 | 0.03 |
| dnapol | 0.21 | 0.35 | +0.14 | 0.30 |
| pATPase | 0.18 | 0.33 | +0.15 | 0.39 |
| rnapol2 | 0.18 | 0.36 | +0.18 | 0.36 |
| pATPase-polinto | 0.32 | 0.36 | +0.04 | 0.07 |
| tf2s | 0.19 | 0.40 | +0.21 | 0.41 |
| vltf3 | 0.23 | 0.44 | +0.21 | 0.00 |

Agreement is the adjusted mutual information between the two clusterings.

Every gene inflates, by +0.14 on average, and the effect reaches +0.31. More
telling is the agreement column: for four genes it is at or below 0.13, so the
groups a reader would see on the chart are not the groups the exact distances
form.

The honest reading needs Smith's threshold. No gene reaches a silhouette of
0.5 from the exact distances, and he treats anything below 0.5 as weak
structure that may not be genuine, and below 0.25 as lacking cluster structure.
So these elite clouds have no genuine cluster structure to recover, and the
apparent groups on the chart are an artifact of the projection. That is exactly
the failure mode Smith documents.

The project does not cluster archives, so nothing in the code is wrong. The
exposure is in the reading of a figure. Section 7.3 says that separate high
regions say the data divide their support among several topologies. On this
evidence, separate high regions on a chart are not sufficient support for that
statement, and the text should require a check against the exact distances.

Severity: **moderate.** One documented claim needs a qualification.

### 3.4 The metric is built from the two components Smith advises against

Hifuku's distance is
\( d^2 = (1-w)(1 - B/\sqrt{AC}) + w\,\mathrm{RF}/(2m-6) \) with \( w = 0.5 \).
Both halves are in the group Smith ranks poorly for questions about
evolutionary relationships.

The topology half is the Robinson-Foulds distance, normalized. Smith's Table 1
places RF worst or near worst on resolution, saturation and sensitivity, and
reports that RF tree spaces produce mappings with artifacts and weaker
recovered structure. The length half is a Euclidean vector distance on split
lengths. Smith excludes branch-length distances from his comparison by design,
but the closely related path, Kendall-Colijn and split size vector distances
all "do a poor job of representing pre-defined structures in sets of trees",
and he finds their low distortion is bought by discarding phylogenetic
information. He recommends the clustering information distance and the quartet
distance.

Two measurements qualify this for Hifuku's actual use.

**RF saturation does not occur in this data.** Across elite pairs and
elite-to-anchor pairs in all ten genes, the normalized RF term never exceeded
0.61, and no pair reached 0.95. Smith's saturation finding comes from random
tree pairs, where most take the maximum. Hifuku's pairs are not random: the
likelihood gate confines the survey to a region of reasonably likely trees, and
within that region RF is far from its ceiling. The anchor pairs, which are the
most distant pairs the chart measures, ran from 0.24 to 0.50. Saturation is a
real property of RF and it is not biting here.

**The weight does not do what its name suggests.** With \( w = 0.5 \) the two
terms enter \( d^2 \) with equal coefficients, but their realized spreads
differ by gene. Over elite-to-anchor pairs, the standard deviation of the
length term against the topology term was 0.038 against 0.082 for dnapol, so
topology drives the chart by better than two to one, and 0.230 against 0.138
for capsid, where length drives. The parameter sets a coefficient, not a
contribution, and which half of the metric positions a tree varies between
genes of one study.

Severity for the metric choice: **low, and not a defect.** Smith's criticism is
aimed at measuring the similarity of evolutionary relationships. Hifuku's
metric has a different job: to be a cheap, exactly reproducible coordinate for
every candidate inside a search loop, computable in the device kernel. St.
John's point that rearrangement distances are NP-hard rules out the
alternatives on cost grounds alone. The quartet distance is the one Smith
recommends that could be considered, and I derived that adding a quartet term
preserves the Euclidean structure the chart depends on
(`smith2022robust-kuhner1994-chart-review.py`, result 2), so the option is open
and is not cheap.

Severity for the weight: **moderate documentation gap.** `METRIC_W`'s comment
says the default "gives the two terms equal weight", which is true of the
coefficients and misleading about the effect.

### 3.5 Terminal branches dilute the length term

A consequence of using the unmodified split set that is worth recording. The
\( m \) terminal splits of two trees on one taxon set always agree, so they
contribute to \( A \), \( B \) and \( C \) regardless of topology. If two trees
share no internal split and their terminal lengths are proportional, the length
term equals \( 1 - \sqrt{f_1 f_2} \), where \( f_1 \) and \( f_2 \) are the
shares of each tree's squared length vector held by terminal splits
(`smith2022robust-kuhner1994-chart-review.py`, result 1).

So the range available to the length term for distinguishing topologies shrinks
as terminal branches take more of the tree's length. On a data set of long
terminal branches and short internal ones, which describes many deep
phylogenomic alignments, the length half of the metric is compressed toward
zero before the topology half is consulted. This is a plausible part of the
mechanism behind the compression measured in Section 3.1, and it is testable
by computing the terminal share for the study's trees.

Severity: **low.** Worth a sentence in Section 3 of the overview and worth
measuring.

### 3.6 Elite clouds need four dimensions, and the chart has two

Repeating Smith's dimensionality count on the 60,000-variation archives, which
are sparser and therefore the harder test: the number of scaling dimensions at
which trustworthiness and continuity both exceed 0.95 was 4 for all ten genes.
The intrinsic dimension by the two-nearest-neighbor estimator ran from 1.0 to
5.1. On the denser 600,000-variation archives the intrinsic dimension fell to
between 1.0 and 3.5 for nine of ten genes.

This matches Smith's finding that most tree sets need more than three
dimensions, with a median of 5 for information-theoretic distances and 3.8 for
the quartet distance. Hifuku's metric sits in the same range.

The project is already honest about this. The out-of-plane residual is one
number for the whole orthogonal complement, Section 4.4 says so, and Section
8.3 reports intrinsic dimension for the ordination. What is missing is that the
residual is stored and never summarized for the reader of a chart.

Severity: **low.** The information exists and is not surfaced.

### 3.7 The halting rule did not fire on real data at a realistic budget

Incidental to the review, found while generating the data. At 600,000
variations per gene, none of the ten *Nucleocytoviricota* genes reached the
default \( \tau = 0.25 \). The growth exponents at the last checkpoint ran from
0.26 to 0.51, and the projections put the halt between roughly 170,000 and
650,000 further variations. At 60,000 variations the exponents were 0.35 to
0.79.

This is consistent with the documented behavior and the warning text is clear
and useful. It is worth noting that the shipped default budget of 60,000 leaves
every gene of the project's own example data far from settled, which bears on
what a new user sees first.

Severity: **low, and possibly intended.** Flagging it for a decision rather
than proposing a change.

## 4. Recommendations

Ordered by value against effort. None is urgent, and the first three are
documentation.

1. **State the compression factor in Section 7.3 of the overview.** The text
   correctly says the chart never lengthens a distance. Add that on measured
   archives it shortens a typical distance by a factor of 1.9 to 2.8, and that
   chart distance is therefore to be read as order and not as magnitude. One
   paragraph.

2. **Qualify the claim about separate high regions.** Section 7.3 infers
   divided support from separate high regions. Require the check that makes
   that inference safe: the elites of the two regions are far apart by the
   exact metric, not only on the chart. Section 3.3 shows the chart alone can
   suggest groups that the exact distances do not form.

3. **Correct the `METRIC_W` comment.** It sets equal coefficients, not equal
   contributions. Section 3.4 has the measured spreads.

4. **Report the chart's fidelity in the survey log and the survey file.**
   Trustworthiness, continuity and the fraction of squared distance kept, for
   the finished archive against its exact distances. Hifuku already has
   `faithfulness` in `hifuku.ordination`, so this is plumbing, not new
   mathematics. This meets Smith's recommendation 6 for the chart, as the
   project already meets it for the ordination. It costs one distance matrix
   per archive, which is the dominant cost, so make it optional for large
   archives.

5. **Surface the out-of-plane residual as a chart-level summary.** The median
   and the 90th percentile of \( z \) over an archive, beside the fidelity
   numbers. The data are stored. On these archives the median \( z \) ran from
   0.23 to 0.35 against median tree distances of 0.26 to 0.43, so the
   off-plane component is comparable with the in-plane one and a reader should
   know that.

6. **Consider the minimum spanning tree overlay for the browser chart.** Smith
   recommends plotting the MST of the original distances on the map, because
   distortion then shows as a tortuous path. The browser application now draws
   elites as points in its contour view, and the extension factors in Section
   3.1 are 1.8 to 3.8, so the overlay would be informative. This is a real
   feature, not a documentation fix, and it needs the exact distance matrix in
   the page.

7. **Measure the terminal-branch share for the study trees.** Section 3.5 gives
   a mechanism for the compression that is cheap to test and would either
   explain part of it or rule the explanation out.

8. **Leave the metric alone, and record why.** The quartet term is compatible
   with the chart's geometry, and adopting it would cost a per-candidate
   quartet computation inside the device kernel. The case for the current
   metric is cost and exact reproducibility, and that case is strong. It
   belongs in `DECISIONS.md` so the choice is visible as a choice.

## 5. What this review does not establish

- Every measurement is from one data set, the ten *Nucleocytoviricota* core
  genes, on one machine. Smith used 128 data sets. The synthetic geneB surveys
  agreed qualitatively, and nothing here is established for GTDB-scale data or
  for DNA alignments.
- The clustering comparison uses average linkage and a silhouette search over
  two to eight clusters. Smith found hierarchical clustering usually best but
  the choice changes the numbers.
- No external standard was used. Smith's design is strong because
  stratigraphic congruence is independent of every pipeline step. Nothing here
  plays that role, so the measurements compare the chart with the exact
  distances, and cannot say whether the exact distances are themselves a good
  measure of evolutionary similarity. Smith's Table 1 argues they are mediocre
  for that purpose, and I did not test it.
- I did not test the move mix against St. John's attraction-basin results. The
  existing move-mix study measures what the mix does to the footprint and the
  halt, not how many local optima each mix leaves the search in.

## 6. Reproducing the measurements

The survey:

```
hifuku run --model lg --device cuda --n-iters 600000 \
    studies/ncldv-markers/results_core/<run>/*.faa ncldv_halt.h5
```

Three scripts generated the tables. They are working scripts rather than
project code, and they live in the scratch directory of this session:
`chart_fidelity.py` for Section 3.1 and 3.3, `nichefiber.py` for Section 3.2,
`saturation.py` for Section 3.4, and `dimsweep.py` for Section 3.6. Say if they
should be kept, and the right home is a notebook or a study.

The derivations behind Sections 2, 3.4 and 3.5 are in
`docs/theory/algebra/smith2022robust-kuhner1994-chart-review.py`, which passes.

## 7. References to add

Four papers are cited by the two reviews and are load-bearing for the arguments
above. They are not in `references/refs.bib`. Best-guess DOIs, for
`scripts/build_refs.sh`:

- Steel, M. A. (1994). The maximum likelihood point for a phylogenetic tree is
  not unique. *Systematic Biology* **43**(4), 560-564.
  `10.1093/sysbio/43.4.560`. Supports Section 2, the choice not to optimize
  branch lengths within a topology.
- Kirkup, B. C., & Kim, Y.-J. (2000). From hills to jagged mountains: scaling
  of heuristic searches for phylogenetic estimation.
  No DOI found; it appears in St. John's bibliography as *Molecular Biology and
  Evolution*, in revision. The claim may have to be cited through St. John.
- Urheim, E., Ford, E., & St. John, K. (2016). Characterizing local optima for
  maximum parsimony. *Bulletin of Mathematical Biology* **78**(5), 1058-1075.
  `10.1007/s11538-016-0174-0`. Supports the SPR share of the move mix.
- Smith, M. R. (2020). Information theoretic generalized Robinson-Foulds
  metrics for comparing phylogenetic trees. *Bioinformatics* **36**(20),
  5007-5013. `10.1093/bioinformatics/btaa614`. The clustering information
  distance, needed if Section 3.4's alternative is ever written up.

I have not edited `refs.bib` or `build_refs.sh`. Add the DOIs you want and I
will cite them.
