# Review: The Shape of Phylogenetic Treespace

!!! info "Citation"
    - **St. John, K. (2017).** Review paper: the shape of phylogenetic
      treespace. *Systematic Biology*, **66**(1), e83–e94.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syw025)

## Abstract

> Trees are a canonical structure for representing evolutionary histories. Many
> popular criteria used to infer optimal trees are computationally hard, and the
> number of possible tree shapes grows super-exponentially in the number of taxa.
> The underlying structure of the spaces of trees yields rich insights that can
> improve the search for optimal trees, both in accuracy and in running time, and
> the analysis and visualization of results. We review the past work on analyzing
> and comparing trees by their shape as well as recent work that incorporates
> trees with weighted branch lengths.

---

St. John (2017) is a survey of the spaces that tree metrics define. It
separates two classes and states what each class is good for. Hifuku builds a
chart inside the second class, and uses moves from the first class to travel
it, so both halves of the review apply.

## Two classes of tree space

A **discrete treespace** comes from a rearrangement move. Its trees are the
vertices of a graph, its edges are single moves, and the distance between two
trees is the least number of moves between them. The review covers
nearest-neighbor interchange (NNI), subtree prune-and-regraft (SPR), tree
bisection and reconnection (TBR), and generalized NNI. NNI, SPR and TBR
distances are all NP-hard to compute, though each is fixed-parameter tractable
in the distance itself.

A **continuous treespace** comes from a vector representation. Each tree is a
vector over all possible splits, and a metric on those vectors gives the
distance. The review gives the Robinson-Foulds distance as the \( L^1 \)
distance, the branch score distance of Kuhner and Felsenstein (1994) as the
\( L^2 \) distance, and the BHV geodesic of Billera et al. (2001) as the
shortest path that stays inside the space. The review notes that these metrics
handle branch lengths and are computable in polynomial time, where the
rearrangement distances are not.

Hifuku's metric is in the second class. It combines the \( L^2 \) form on
scaled split-length vectors with the \( L^1 \) form on split indicators
(Section 3 of the [theory overview](../index.md)).

## The size and shape of a move neighborhood

The review gives the size of each neighborhood for \( n \) leaves:

| Move | Neighborhood size | Diameter |
| - | - | - |
| NNI | \( 2n - 6 \) | tight bounds dominated by \( n \log_2 n \) |
| SPR (unrooted) | \( 2(n - 3)(2n - 7) \) | \( n - \theta(\sqrt{n}) \) |
| TBR | at most \( (2n - 3)(n - 3)^2 \) | \( n - \theta(\sqrt{n}) \) |

Every NNI move is an SPR move, and every SPR move is a TBR move. The review
offers the analogy of a map: NNI is walking, and SPR and TBR are transit and
walking together, which reach more ground in one time unit.

## Attraction basins and why the move matters

The review's most consequential section for a search is *Attraction basins
under different metrics*. For a minimized score, an attraction basin is the set
of starting trees that a greedy hill-climb carries to one optimum. The review
reports two results. Kirkup and Kim (2000) found empirically that the NNI
treespace has many more attraction basins than the TBR treespace. Urheim et al.
(2016) proved that, when the character sequences are compatible, maximum
parsimony has a single attraction basin under SPR and under TBR, but that NNI
has terraces where a search will get stuck.

The conclusion St. John draws is that "the SPR moves seems most effective from
both theoretical and empirical results". The choice of move is not a matter of
cost alone: it sets how many local optima the landscape has.

The review also records that the matching move of Diaconis and Holmes (2002)
mixes rapidly, so that after about \( \tfrac{1}{2} n \log n \) steps the
resulting tree is essentially uniform. Such a move explores, where NNI refines.

## Optimality on a continuous space

The review's closing section notes that less is known about optimality criteria
on continuous treespace than on the discrete spaces. It records one result that
bears on any method that moves branch lengths: Steel (1994) showed that
the maximum likelihood point for a fixed tree topology need not be unique. The
review states the consequence plainly, that hill-climbing and gradient descent
do not work for computing maximum likelihood scores "even in a single orthant".
Chor et al. (2000) extended the example to level curves of branch lengths that
are local optima.

## Summary and consensus on a continuous space

The Fréchet mean, the tree minimizing the sum of squared BHV distances to a
set, exists and is unique because the BHV space is nonpositively curved. The
review reports that the mean is nonetheless "sticky": perturbing a tree does
not always change the mean. This happens when the mean lies on a lower
dimensional orthant, that is, when the mean tree holds a polytomy. The review
suggests that this may explain why summary methods such as the majority-rule
consensus tree so often return degenerate trees. The median is even more
sticky than the mean.

## What Hifuku takes from it

- The move mix spans both classes of the review's neighborhoods. NNI refines,
  SPR covers ground. The attraction-basin results argue that the SPR share
  carries the search past local optima that NNI alone cannot leave
  (Section 5.3 of the overview).
- The cell side of the niche grid resolves one NNI step by default (Section
  5.1). The review's neighborhood sizes say why no single width can resolve
  both moves: an SPR move crosses many cells at once.
- Steel's result, that the likelihood of a fixed topology can have several
  optima, supports scoring every candidate exactly rather than optimizing
  branch lengths within a topology.
- The review's caution that rearrangement distances are NP-hard supports the
  vector-based metric. Hifuku needs a distance for every candidate in the
  survey loop, which rules out a metric that no algorithm computes quickly.

!!! info "Sources"
    - St. John, K. (2017). *Systematic Biology*, **66**(1), e83–e94. Definitions (tree, split, treespace); Metrics and Neighbors (neighborhood sizes and diameters); Exploring Treespace (attraction basins; Kirkup and Kim 2000; Urheim et al. 2016); Optimality Criteria on Continuous Treespace (Steel 1994); Summary and Consensus Methods (stickiness of the Fréchet mean).
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syw025)
    - [:material-note-text-outline: Smith 2022](smith2022robust.md) · [:material-note-text-outline: Billera et al. 2001](billera2001.md) · [:material-note-text-outline: Kuhner & Felsenstein 1994](kuhner1994.md) · [:material-note-text-outline: Robinson & Foulds 1981](robinson1981.md) · [:material-note-text-outline: Hillis et al. 2005](hillis2005treespace.md)
