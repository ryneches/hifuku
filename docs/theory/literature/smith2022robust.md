# Review: Robust Analysis of Phylogenetic Tree Space

!!! info "Citation"
    - **Smith, M. R. (2022).** Robust analysis of phylogenetic tree space.
      *Systematic Biology*, **71**(5), 1255–1270.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syab100)

## Abstract

> Phylogenetic analyses often produce large numbers of trees. Mapping trees'
> distribution in "tree space" can illuminate the behavior and performance of
> search strategies, reveal distinct clusters of optimal trees, and expose
> differences between different data sources or phylogenetic methods—but the
> high-dimensional spaces defined by metric distances are necessarily distorted
> when represented in fewer dimensions. Here, I explore the consequences of this
> transformation in phylogenetic search results from 128 morphological data sets,
> using stratigraphic congruence—a complementary aspect of tree similarity—to
> evaluate the utility of low-dimensional mappings.

---

Smith (2022) tests the whole pipeline that turns a set of trees into a picture:
the distance, the clustering, and the mapping into few dimensions. He runs
eight distances, four clustering methods and six mapping methods over 128
published data sets, and scores each combination against an external
standard, the stratigraphic congruence of the trees, which no step of the
pipeline can see. This design is the strength of the paper. The quality of a
mapping is measured, not assumed.

The conclusion is that the common practice is "generally inadequate", and that
a reader cannot be confident a tree space mapping is faithful unless its
fidelity is measured and reported.

## The three consequential decisions

Smith finds three decisions change the result: the distance metric, how
clusters are identified, and how the space is visualized.

### The distance metric

Table 1 of the paper ranks eight distances against behavioral tests. The
findings bearing on any metric choice are:

- **Robinson-Foulds performs poorly in most tests.** It has low resolution, it
  is "readily saturated", and it is sensitive to the relocation of a single
  leaf. Of 100,000 random pairs of 11-leaf trees, 86,336 took the maximum
  possible RF score. A measure that gives most pairs the same value cannot
  order them. Smith adds that RF tree spaces have high intrinsic
  dimensionality, and that their mappings "often contain artifacts, fail to
  depict structures that are apparent under other metrics".
- **Euclidean vector-based distances downplay relationships.** The path,
  Kendall-Colijn (KC) and split size vector (SV) distances give tree spaces of
  low intrinsic dimension that map into two or three dimensions with little
  distortion, and whose clusters look well defined. Smith shows this is bought
  by discarding phylogenetic information. For the KC distance, 38% of the
  variation between 25-leaf tree pairs is attributable to tree balance alone,
  independent of which leaf is which. Such clusters "often fail to correspond
  to artificial structure known to characterize the true distribution of
  trees".
- **The quartet and information-theoretic distances are recommended.** These
  increase monotonically as topologies deform, so they bear on the similarity
  of evolutionary relationships. The clustering information (CI) distance is
  richer and keeps cluster identity when mapped; the quartet distance has lower
  intrinsic dimension and so suffers less distortion when mapped. Smith
  recommends using both, and says that structure evident in both "might warrant
  additional confidence".

### Clusters

Clusters should be found from the original distances, not from the picture.
Mapping into two dimensions by PCoA "consistently exaggerates clustering
structure", raising the silhouette coefficient by a mean of 0.3. That is enough
to move a tree set from "weak structure that may not be genuine" to "reasonable"
or even "strong". In the majority of RF, SV and quartet tree spaces with
reasonable structure, the clusters found from the mapped distances differ
substantially from those found from the measured distances. Smith judges it
"inadvisable to assume that clusters interpreted from two-dimensional mappings
represent genuine structure".

### Dimensionality

Tree spaces are inherently high-dimensional. Under every distance the intrinsic
dimensionality is at least 2.5 on median, and reaches 5 for RF and the
information-theoretic distances. Even under the quartet distance, most data
sets need more than three dimensions, with a median of 5, to reach
trustworthiness and continuity above 0.95. Two dimensions attain high values
only where the tree set holds few distinct topologies.

Figure 5 shows a case where the structure that matters appears only in
dimensions 4 to 6: the first two dimensions carry no hint of the strong
correlation with stratigraphic congruence that the higher dimensions hold.

## The measures of a mapping's quality

Smith uses four measures, each of which Hifuku can compute:

- **Trustworthiness and continuity** (Venna and Kaski 2001): whether points
  near on the map are near in truth, and the reverse. He takes their product as
  a composite, and calls values above 0.95 desirable.
- **Correlation of mapped against original distances**, as \( r^2 \) and as
  Kendall's \( \tau \).
- **The minimum spanning tree extension factor**: the length of the original
  minimum spanning tree when drawn on the map, over the shortest length that
  any mapping of the same points allows. In the absence of distortion this is
  1. Drawing the MST on the map shows distortion as a tortuous path, so this is
  a diagnostic a reader can see as well as compute.
- **Intrinsic dimensionality**, the number of dimensions needed to hold the
  structure.

## The recommendations

1. Use the clustering information or quartet distances, ideally both.
2. Identify clusters from the measured distances, not from a mapping, and treat
   a silhouette coefficient below 0.5 as no evidence of genuine clusters.
3. Treat a two-dimensional mapping with suspicion unless it is shown to have
   high trustworthiness and continuity.
4. Examine higher dimensions for structure the first two do not show.
5. Plot the minimum spanning tree on the mapping, so that distortion is visible.
6. Document the fidelity of a mapping when presenting it.

## What Hifuku takes from it

Smith's target is a mapping fitted to a set of trees after a search. Hifuku's
chart differs: it is fixed by three anchor trees before the survey begins, so
it does not move when trees are added, which answers the complaint of Hillis et
al. (2005). The distortion, however, is the same question, and Smith's measures
answer it. Hifuku already computes trustworthiness, continuity, the intrinsic
dimension and the neighbor rank in
[`hifuku.ordination`](../../api/ordination.md), and applies them to the
ordination of Section 8.3.

The measures apply equally to the chart of Section 4, where the chart is the
thing being read. A survey measures trustworthiness, continuity and the
fraction of squared distance kept for each of its archives
([`hifuku.fidelity`](../../api/fidelity.md)). The study
[`chart-fidelity`](../../studies/chart-fidelity/README.md) applies all of
Smith's measures to the chart. Sections 5.1 and 7.3 of the theory overview
report what they say about the chart, and about the niche grid that is built
on it.

!!! info "Sources"
    - Smith, M. R. (2022). *Systematic Biology*, **71**(5), 1255–1270. Materials and Methods (distances; clustering; mapping; distortion); Table 1 (metric performance); Results, Effects of Mapping (silhouette inflation; cluster composition); Number of Dimensions (intrinsic dimensionality; dimensions to reach 0.95); Figure 5 (structure in higher dimensions); Recommendations.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syab100)
    - [:material-note-text-outline: St. John 2017](stjohn2017shape.md) · [:material-note-text-outline: Venna & Kaski 2001](venna2001neighborhood.md) · [:material-note-text-outline: Facco et al. 2017](facco2017twonn.md) · [:material-note-text-outline: Gower 1966](gower1966pcoa.md) · [:material-note-text-outline: Hillis et al. 2005](hillis2005treespace.md) · [:material-note-text-outline: Robinson & Foulds 1981](robinson1981.md)
