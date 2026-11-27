# Review: Quantifying MCMC Exploration of Phylogenetic Tree Space

!!! info "Citation"
    - **Whidden, C., & Matsen, F. A. IV (2015).** Quantifying MCMC Exploration of Phylogenetic Tree Space. *Systematic Biology*, **64**(3), 472–491.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syv006)

## Abstract

> In order to gain an understanding of the effectiveness of phylogenetic
> Markov chain Monte Carlo (MCMC), it is important to understand how quickly
> the empirical distribution of the MCMC converges to the posterior
> distribution. In this article, we investigate this problem on phylogenetic
> tree topologies with a metric that is especially well suited to the task:
> the subtree prune-and-regraft (SPR) metric. This metric directly corresponds
> to the minimum number of MCMC rearrangements required to move between trees
> in common phylogenetic MCMC implementations. We develop a novel graph-based
> approach to analyze tree posteriors and find that the SPR metric is much more
> informative than simpler metrics that are unrelated to MCMC moves. In doing
> so, we show conclusively that topological peaks do occur in Bayesian
> phylogenetic posteriors from real data sets as sampled with standard MCMC
> approaches, investigate the efficiency of Metropolis-coupled MCMC (MCMCMC) in
> traversing the valleys between peaks, and show that conditional clade
> distribution (CCD) can have systematic problems when there are multiple
> peaks.

---

The paper asks how well Markov chain Monte Carlo explores the topologies of a
phylogenetic posterior, and answers it by looking at the posterior as a graph.
It works with unrooted topologies without branch lengths.

## The method

Two topologies are joined by an edge when one subtree prune-and-regraft (SPR)
operation turns one into the other. The SPR distance is the least number of
such operations between two trees, which is the least number of moves a chain
using SPR proposals needs to pass between them. The authors argue that this
makes it the right scale on which to judge how a chain moves, and contrast it
with the Robinson-Foulds distance (Ref: robinson1981rf), which can be large for
two trees one SPR apart. For each posterior they take its most probable
topologies, at most 4096 of them, build the graph of single-SPR edges among
them, and draw it with node size and color for posterior probability. A
clustering by descending probability marks topological peaks: groups of
probable trees separated by improbable ones. They also give a topological form
of the Gelman-Rubin convergence diagnostic.

## Topological peaks in real posteriors

- **Peaks are common.** The discussion states that "multimodal or 'peaky'
  posteriors are common in data sets with 30 or more taxa". In one data set
  the most probable trees of two peaks are only two SPR operations apart, but
  a path between them must leave the 95% credible set.
- **Peaks are hard to sample, and diagnostics can miss it.** Trees within a
  subpeak were difficult to sample. On one data set this led to chains stopped
  early by the average standard deviation of split frequencies, "erroneously
  assigning greater than 95% confidence to some relationships with an actual
  frequency less than 80%". Two runs were not enough to estimate that
  diagnostic's error.
- **Metropolis coupling helps** between peaks, at a computational cost.
- **Conditional clade distributions are biased** when there are several peaks:
  they overestimate trees between peaks and underestimate trees in subpeaks.
- **Duplicate sequences inflate the posterior.** Near-identical sequences
  create many topologies of equal probability, and removing duplicates
  shortened runs considerably.

## Source of the trees

The trees are posterior samples that the authors drew with a standard
sampler, MrBayes 3.2, on 17 empirical data sets: eleven
eukaryote data sets of 27 to 71 species (DS1 to DS11), standard in the
evaluation of phylogenetic MCMC, and six bacterial and archaeal data sets (VL1
to VL6). Large "golden runs" of the sampler stand in for each true posterior.
The graphs therefore show the topologies the sampler visited, weighted by how
often it visited them.

## Relevance to Hifuku

The paper gives the empirical ground for one of Hifuku's premises: the
likelihood surface over tree space has separate peaks in real data, and a
method that samples in proportion to probability can stay on one of them while
reporting convergence. A quality-diversity search does not sample in
proportion to probability. It keeps the best tree it finds in every niche it
reaches, so a second peak that the search reaches stays on the map, whatever
its share of the probability.

Two points bear on Hifuku's design. First, the authors show that a metric
aligned with the proposal moves describes a chain's movement better than one
that is not. Hifuku's chart metric combines a normalized branch score with the
Robinson-Foulds count, which is not aligned with any move. It is chosen to
place trees on a chart, where it is a Euclidean distance on one taxon set, and
not to measure how many moves separate two trees. The paper's point applies to
judging movement, not to building the chart. Second, Hifuku's search uses both
SPR and nearest-neighbor interchange moves, so the SPR graph is the graph of
its topological steps. See the [theory overview](../index.md).
