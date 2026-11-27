# Review: A Simulation Comparison of Phylogeny Algorithms under Equal and Unequal Evolutionary Rates

!!! info "Citation"
    - **Kuhner, M. K., & Felsenstein, J. (1994).** A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, **11**(3), 459–468.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040126)

## Abstract

> Using simulated data, we compared five methods of phylogenetic tree estimation:
> parsimony, compatibility, maximum likelihood, Fitch-Margoliash, and neighbor
> joining. For each combination of substitution rates and sequence length, 100
> data sets were generated for each of 50 trees, for a total of 5,000 replications
> per condition. Accuracy was measured by two measures of the distance between the
> true tree and the estimate of the tree, one measure sensitive to accuracy of
> branch lengths and the other not.

---

Kuhner and Felsenstein (1994) introduce the primary evaluation framework used in
this paper: a simulation study comparing five phylogenetic reconstruction methods
across 5,000 replicates per condition. Two accuracy measures are used: the
Robinson-Foulds \( dT \) score for topological accuracy, and the **branch score**
\( Bs \) for joint topology and branch length accuracy. A normalized form of the
branch score is the length term of the tree metric behind Hifuku's
two-dimensional chart. The square root of \( Bs \) is often used as a distance
between trees, the branch score distance; the phangorn package computes it as
`KF.dist`, the Kuhner-Felsenstein (KF) distance.

## The Branch Score

The branch score is defined over the full set of possible bipartitions (splits)
of the leaf set. Every edge in an unrooted binary tree induces a bipartition of
the leaves into two groups, one on each side. Let \( P_1, P_2, \ldots, P_N \)
enumerate all possible such bipartitions, and let \( b_i \) be the branch length
assigned to bipartition \( P_i \) in tree \( T \), with \( b_i = 0 \) if that
bipartition does not exist in \( T \). The branch score between two trees \( T \)
and \( T' \) is:

$$Bs(T, T') = \sum_{i=1}^{N} (b_i - b'_i)^2 \tag{1}$$

This is the squared Euclidean distance between the trees' branch-length vectors
in the ambient space of all bipartitions. Branches that appear in one tree but
not the other are compared against zero, so the score penalizes both branch
length error and topological disagreement simultaneously.

Key properties noted by Kuhner and Felsenstein:

- \( Bs = 0 \) for identical trees; it increases as the match worsens.
- \( Bs \) can be 0 for two non-identical topologies if all discordant branches
  have length 0 (a degenerate case).
- The branch score is sensitive to the *absolute* size of branch lengths, so
  scores cannot be directly compared across trees with different substitution
  rates.
- \( dT \) is a special case of \( Bs \) where all \( b_i \in \{0, 1\} \).

The paper defines the score on unrooted trees, where every branch is a
bipartition of the leaves.

## Hifuku's Tree-Distance Metric

Hifuku's tree distance is built on a normalized form of the branch score, with
each branch indexed by the split it induces.
The chart is fixed by three anchor trees, and a tree is located by its three
distances \( s_1, s_2, s_3 \) to them, which give its barycentric coordinates in
the [two-dimensional chart](../index.md#4-a-chart-of-tree-space-fixed-by-three-anchor-trees).

Equation 1 is extensive in two respects. It tracks the absolute size of branch
lengths, as Kuhner and Felsenstein note, and it sums over the \( 2m-3 \) splits
of an \( m \)-taxon leaf set, so it also tracks the taxon count. A chart
compares distances measured over different taxon sets, which requires an
intensive quantity.

Writing the three sums over the splits of one leaf set as

$$A = \sum_v l_v(T)^2, \quad
B = \sum_{v:\,\mathrm{split\ match}} l_v(T)\,l_v(T'), \quad
C = \sum_v l_v(T')^2$$

the distance is

$$d^2 = (1 - w)\left(1 - \frac{B}{\sqrt{AC}}\right)
      + w\,\frac{\mathrm{RF}}{2m - 6}$$

with \( w \in [0, 1] \) weighting topology against branch length; the default is
\( w = 0.5 \) (`METRIC_W`). Both terms are ratios of sums over the same splits,
so the taxon count cancels and each lies in \( [0, 1] \). The first is one minus
the cosine of the angle between the two split-length vectors; a branch length is
non-negative, so that angle stays within a right angle and the term stays within
\( [0, 1] \). The second is the Robinson-Foulds count over its maximum
\( 2m - 6 \), the \( m \) terminal splits being common to any two trees on one
taxon set. The distance reduces to
the normalized branch score at \( w = 0 \) and to \( dT \) at \( w = 1 \).

A gene tree holds the taxa that carry that gene, so two gene trees over one set
of genomes hold different taxa. A split key is canonicalized against the whole
taxon set of the tree that holds it, so two trees agree on a key when they carry
the same set. Each pair is therefore restricted to the taxa both hold before the
sums are taken, and \( m \) is that shared count.
`METRIC_MIN_SHARED_TAXA` (35) is the floor below which the distance is
undefined.

The metric also reports a saturation score
\( B_\mathrm{frac} = 2B/(A + C) \in [0, 1] \), the fraction of split length the
two trees hold in common. It approaches 1 for similar trees and 0 where the
branch score has lost resolution for that pair, a condition of the metric on a
pair rather than of the alignment. Chart selection rejects an anchor pair below
`B_FRAC_THRESHOLD`.

\( C \) is constant per anchor and computed once. \( A \), \( B \) and the
shared-split count are read from the tree in the sweep that walks every node to
count shared splits, so a walker carries the tree as its whole state and the
scalars agree with it by construction.

## Accuracy and bias of the methods in simulation

Maximum likelihood was the most accurate method overall across all rate and
sequence length conditions. The distance methods (Fitch-Margoliash, neighbor
joining) were slightly inferior under equal rates but similarly accurate under
unequal rates per branch; both were unbiased. Parsimony and compatibility showed
bias when rates varied across branches, tending to incorrectly group taxa with
long branches, which the authors attribute to the effect Felsenstein (1978)
described. When rates varied across sites, all methods showed inaccuracy and
bias.

The branch score results (Tables 1–4, part C) showed that for low evolutionary
rates the three branch-length-estimating methods (ML, F-M, NJ) were equally
successful at estimating branch lengths, while for higher rates maximum
likelihood was slightly more successful; all three were unbiased.

## Relationship to Robinson-Foulds and BHV

\( Bs \) is a different distance from both the purely topological RF distance
(Ref: robinson1981rf) and the BHV geodesic (Ref: billera2001bhv). RF ignores
branch lengths entirely. BHV measures the shortest path through a space of trees
whose topologies are glued orthants, a path that may pass through several of them.
The branch score is the Euclidean distance between branch-length vectors indexed by
all bipartitions, so it is exactly Euclidean, not an approximation to BHV
distance. Its three sums are read in one post-order traversal, in time linear in
the node count, which makes it cheap enough for the distances that fix the chart
coordinates. Because the branch score is Euclidean, Hifuku's chart is a projection
of a Euclidean embedding (theory overview,
[Section 4](../index.md#4-a-chart-of-tree-space-fixed-by-three-anchor-trees)).
