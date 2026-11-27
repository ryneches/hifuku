# Review: Case Study: Visualizing Sets of Evolutionary Trees

!!! info "Citation"
    - **Amenta, N., & Klingner, J. (2002).** Case study: visualizing sets of evolutionary trees. *IEEE Symposium on Information Visualization (InfoVis 2002)*, 71–74.
    - [:material-lock: DOI](https://doi.org/10.1109/INFVIS.2002.1173150)

## Abstract

> We describe a visualization tool which allows a biologist to explore a large
> set of hypothetical evolutionary trees. Interacting with such a dataset allows
> the biologist to identify distinct hypotheses about how different species or
> organisms evolved, which would not have been clear from traditional analyses.
> Our system integrates a point-set visualization of the distribution of
> hypothetical trees with detail views of an individual tree, or of a consensus
> tree summarizing a subset of trees. Efficient algorithms were required for the
> key tasks of computing distances between trees, finding consensus trees, and
> laying out the point-set visualization.

---

This four-page case study is, by its own account, the first system built to
look at a set of phylogenetic trees as a distribution rather than through one
summary tree. It starts from what is lost when the hundreds or thousands of
near-optimal trees that a search returns are "summarized with a single
consensus tree and then thrown away". When the set holds groups of trees that
differ considerably, the consensus of the whole set has few internal nodes, and
"in the extreme case, all of the taxa are connected to a single common ancestor
and the consensus tree conveys no information".

## The method

The tool, built on the Mesquite platform, shows two linked views. In the
point-set view each tree is a point, laid out in the plane by multidimensional
scaling of the Robinson-Foulds distances (Ref: robinson1981rf) between the
trees, normalized by the number of taxa. The layout minimizes Kruskal's stress,
which the authors prefer to principal components because the latter weights
large dissimilarities more strongly. When the user selects a group of points,
the second view shows the strict consensus tree of that group. The
Robinson-Foulds distance and the strict consensus are both defined by
bipartitions, so points close together tend to have a well-resolved consensus.
The other tree distances of interest, by nearest-neighbor interchange or by
bisection and reconnection, are NP-complete to compute.

Speed decides most of the design. Day's linear-time algorithm gives the
consensus of two trees, and the distance between them, in time linear in the
number of taxa. Each iteration of the scaling uses only a sample of the
dissimilarities: all those within an "anchor set" of points, chosen afresh at
random at every iteration, together with the largest and smallest
dissimilarities of every other point.

## Groups of trees, and the progress of a search

- **Distinct groups show.** In the example of Figure 1, optimal trees from RNA
  sequence data of a group of animals, three distinct groups of trees are
  apparent, and the consensus of the larger group is much better resolved than
  that of a small one.
- **Search can be watched.** Figure 2 colors the points by the optimality score
  of each tree, for a regular sample of the trees visited by a Markov chain
  Monte Carlo search for a maximum-likelihood tree of New World frogs. An
  animation mode adds the points in the order the search visited them.
- **Sampled scaling distorts, but not badly.** A layout from 100 of 1000 points
  as the anchor set is distorted relative to the full layout but faster
  (Figure 3).

## Source of the trees

Every tree in the tool comes from another program: the near-optimal or
equally optimal trees that a parsimony or likelihood search returns, or the
trees a search visits on its way. The picture is a picture of that set.

## Relevance to Hifuku

The theory overview cites the paper as the start of the line of tools that lay
out a set of trees by scaling a tree distance. Its starting point, that a
consensus tree can hide distinct groups of trees, is the problem Hifuku shares,
and its Figure 2, which colors each tree by its optimality score, is the
nearest earlier picture to Hifuku's map, which shows the log-likelihood of the
best tree in each region of the chart.

Hifuku differs in three ways. It computes the trees it shows, by a
quality-diversity search, instead of taking them from another program. Its
distance combines a normalized branch score with the Robinson-Foulds count, so
branch lengths as well as topology place a tree. And its chart is fixed by
three anchor trees before a survey starts, so it does not move as trees are
added, where a scaling layout is recomputed from the set it shows. The two uses
of the word anchor are unrelated: the paper's anchor set is a random sample of
points that speeds up the scaling, and Hifuku's anchor trees fix the
coordinates of the chart. See the [theory overview](../index.md).
