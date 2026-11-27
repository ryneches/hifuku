# Review: Geometry of the Space of Phylogenetic Trees

!!! info "Citation"
    - **Billera, L. J., Holmes, S. P., & Vogtmann, K. (2001).** Geometry of the space of phylogenetic trees. *Advances in Applied Mathematics*, **27**(4), 733–767.
    - [:material-lock: DOI](https://doi.org/10.1006/aama.2001.0759)

## Abstract

> We consider a continuous space which models the set of all phylogenetic trees
> having a fixed set of leaves. This space has a natural metric of nonpositive
> curvature, giving a way of measuring distance between phylogenetic trees and
> providing some procedures for averaging or combining several trees whose leaves
> are identical. This geometry also shows which trees appear within a fixed
> distance of a given tree and enables construction of convex hulls of a set of
> trees. This geometric model of tree space provides a setting in which questions
> that have been posed by biologists and statisticians over the last decade can be
> approached in a systematic fashion. For example, it provides a justification for
> disregarding portions of a collection of trees that agree, thus simplifying the
> space in which comparisons are to be made.

---

The paper builds a continuous space of trees on a fixed leaf set, now called BHV
tree space. For one topology, the lengths of its interior edges range over a
non-negative orthant. The orthants of all topologies are glued along their faces:
when an interior edge shrinks to length zero the tree lies on the boundary it
shares with the topologies that edge separates. The distance between two trees is
the length of the shortest path between them through this complex, a path that
may cross several orthants and is called a geodesic.

## Curvature, geodesics and centroids

Section 4 studies the geometry. The space has non-positive curvature in the sense
of a CAT(0) space: geodesic triangles are no fatter than their comparison
triangles in the plane. In a CAT(0) space any two points are joined by a unique
geodesic. Theorem 4.1 states: "In any CAT(0) space X, 1. centroids exist for any
finite set Y ⊂ X, and 2. the centroid function is convex." Centroids give a way to
average a set of trees with identical leaves. The paper also relates the space to
consensus and to the bootstrap.

The paper does not give an algorithm that computes a geodesic in polynomial time.

## Relevance to Hifuku

Hifuku does not use BHV distance, and its chart is not a chart of BHV space. Its
tree metric (theory overview, [Section 3](../index.md#3-the-distance-between-trees)) combines
a normalized branch score with the Robinson-Foulds count. On one taxon set that
metric is exactly a Euclidean distance (its square is a squared Euclidean
distance): each tree is a point in a real
vector space, its split-length vector scaled to unit length together with its
split-indicator vector. The chart is the orthogonal projection of those points onto
the plane through the three anchors
([Section 4](../index.md#4-a-chart-of-tree-space-fixed-by-three-anchor-trees)), and the out-of-plane
residual is the exact distance of a tree from that plane
([Section 4.4](../index.md#44-distance-from-the-chart-plane-the-out-of-plane-residual)). Only when two trees hold
different taxa, and are compared on the taxa they share, does the metric fall
outside a single Euclidean space.

BHV space is the standard geometric model of tree space and the reference against
which other tree distances are compared; the paper belongs here as that context.
