# Review: Comparison of Phylogenetic Trees

!!! info "Citation"
    - **Robinson, D. F., & Foulds, L. R. (1981).** Comparison of phylogenetic trees. *Mathematical Biosciences*, **53**(1–2), 131–147.
    - [:material-lock: DOI](https://doi.org/10.1016/0025-5564(81)90043-2)

## Abstract

> Several measures for comparing unrooted phylogenetic trees on the same set of
> labeled leaves are introduced and analyzed. The symmetric difference of the
> bipartition sets (the Robinson-Foulds distance) is shown to be a metric and
> is compared with edit-distance and other criteria. Properties of the metric
> and algorithms for computing it are discussed.

---

Phylogenetic trees can differ in both topology and branch lengths. Robinson and
Foulds (1981) address the question of how to measure topological difference
alone: given two unrooted trees on the same set of taxa, how many "steps" does
it take to go from one to the other?

The key insight is that every internal branch of an unrooted binary tree
defines a *bipartition* (or *split*) of the leaf set into two groups, one on
each side of the branch. Two trees that share a bipartition can be considered
topologically similar in that respect; two trees that do not share any
bipartitions are maximally different. The *Robinson-Foulds (RF) distance* is
defined as the size of the symmetric difference of the bipartition sets:

$$d_\mathrm{RF}(T_1, T_2) = |B(T_1) \triangle B(T_2)|$$

where \( B(T) \) is the set of bipartitions induced by tree \( T \) and
\( \triangle \) is symmetric difference (elements in one set but not both).
For two fully resolved binary trees on \( n \) leaves, the maximum RF distance
is \( 2(n - 3) \).

The paper proves that \( d_\mathrm{RF} \) is a metric: it satisfies
non-negativity, symmetry, the identity of indiscernibles, and the triangle
inequality. It also gives an efficient algorithm for computing it.

In Hifuku, the RF distance appears in `embedding.py` as a reference point for
understanding what the patristic CV measures. Unlike the RF distance, which is
purely topological and ignores branch lengths, the patristic distance embedding
integrates both topology and branch lengths into the CV. The two metrics agree
on the qualitative ordering of trees in many cases but can disagree significantly
when branch lengths are highly variable.

The RF distance is also used by IQ-TREE 2 (see
[:material-note-text-outline: Minh et al. 2020](minh2020.md)) to assess convergence
of tree search algorithms, and it is the standard tool for comparing reference
trees to inferred trees in benchmarking experiments.
