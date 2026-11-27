# Review: Confidence Limits on Phylogenies: An Approach Using the Bootstrap

!!! info "Citation"
    - **Felsenstein, J. (1985).** Confidence limits on phylogenies: an approach using the bootstrap. *Evolution*, **39**(4), 783–791.
    - [:material-lock: DOI](https://doi.org/10.1111/j.1558-5646.1985.tb00420.x)

## Abstract

> The recently-developed statistical method known as the "bootstrap" can be
> used to place confidence intervals on phylogenies. It involves resampling
> points from one's own data, with replacement, to create a series of bootstrap
> samples of the same size as the original data. Each of these is analyzed, and
> the variation among the resulting estimates taken to indicate the size of the
> error involved in making estimates from the original data. In the case of
> phylogenies, it is argued that the proper method of resampling is to keep all
> of the original species while sampling characters with replacement, under the
> assumption that the characters have been independently drawn by the
> systematist and have evolved independently. Majority-rule consensus trees can
> be used to construct a phylogeny showing all of the inferred monophyletic
> groups that occurred in a majority of the bootstrap samples. If a group shows
> up 95% of the time or more, the evidence for it is taken to be statistically
> significant. Existing computer programs can be used to analyze different
> bootstrap samples by using weights on the characters, the weight of a
> character being how many times it was drawn in bootstrap sampling. When all
> characters are perfectly compatible, as envisioned by Hennig, bootstrap
> sampling becomes unnecessary; the bootstrap method would show significant
> evidence for a group if it is defined by three or more characters.

---

The paper brings Efron's bootstrap to phylogenetics, and with it the first
practical way to attach a measure of uncertainty to an estimated tree. It opens
by noting that users of inference methods "rarely go beyond examining the
variation among trees that are tied with the best tree" (p. 783), which the
author does not regard as an adequate exploration of the uncertainty.

## The method

The data are a table of species by characters, or species by sites. A bootstrap
sample keeps every species and draws as many characters as the original table
holds, with replacement, so that some characters appear more than once and
others not at all (p. 784). The justification is that each character evolved
independently under one stochastic process, whose parameters include the
topology and branch lengths, so the characters are independent and identically
distributed draws from a multinomial distribution. Different kinds of character
do not break this, if the systematist is taken to draw each character at random
from a pool of kinds (p. 785). Correlated characters do: they make the data
behave like fewer characters than it holds, so the bootstrap understates the
variability, and the author names this "the most serious challenge to the use
of bootstrap methods" (p. 785).

Each bootstrap sample is analyzed to give a tree. A tree, in the author's words,
is "a complicated multivariate entity that has a tree topology and may also
have branch lengths", and "defining a confidence interval and summarizing it in
a useable form is far from a simple matter" (p. 786). The paper therefore asks
about one group of species at a time. A group that occurs in 95% or more of the
bootstrap trees is supported, in the sense that its alternatives are rejected.
The groups that occur in a majority of the bootstrap trees cannot conflict with
one another, so they form a tree: the majority-rule consensus tree of Margush
and McMorris (1981), with the share of bootstrap trees that hold each group
written on its branch (p. 786). Weights on the characters let existing programs
analyze each bootstrap sample without rewriting the data (p. 787).

## The width of the confidence set, and the limits of the method

- **The set of most parsimonious trees is far too narrow a confidence set.** On
  the fossil horse data of Camin and Sokal (1965), ten species and nine
  characters, the ten most parsimonious trees all hold four groups. In 50
  bootstrap samples only one of the four comes near 95%, at 47 of 50, and the
  others occur about two thirds of the time (p. 789).
- **The statements are not joint.** Two groups each supported at 95% may be
  jointly supported at as little as 90%. A group chosen after the bootstrap
  result is seen raises a multiple-tests problem, which the paper sets aside
  by treating the 95% level as if the group had been chosen in advance
  (pp. 786–787).
- **The bootstrap does not correct an inconsistent method.** Its interval holds
  "not the true phylogeny, but the phylogeny that would be estimated on
  repeated sampling of many characters" (p. 786).
- **Tree space is not flat.** Discussing why the jackknife is harder to use,
  the paper notes that "once a branch length has shrunk to zero it is not
  immediately obvious what to do next. Unlike normal means, phylogenies do not
  live in a flat Euclidean space" (p. 787).
- **A rule of three.** For perfectly compatible data, a group defined by three
  or more characters is supported at the 95% level (p. 790).

## Source of the trees

The bootstrap trees come from repeated runs of an inference program, here
Wagner parsimony, on resampled data. They show how the estimate varies when the
characters are resampled. They are not a sample of the trees the original data
support, and the method makes no use of the likelihood of a tree.

## Relevance to Hifuku

The theory overview uses the paper to state the problem Hifuku addresses. The
bootstrap measures support one group at a time and summarizes it on a consensus
tree, so it does not show how the trees are arranged: whether they form one
cluster or several, how far apart those clusters are, and how the likelihood
changes between them. The paper gives its own reasons for this design. A tree
is too complicated an object to carry one confidence interval, and phylogenies
"do not live in a flat Euclidean space". Hifuku's chart does not make tree space
flat. It projects trees onto a plane through three anchors, and it reports the
out-of-plane residual of each tree so that the reader can see how much of a
tree's position the plane has lost.

Two of the paper's cautions apply to Hifuku as well. Hifuku's log-likelihood
margin scales as the square root of the site count because a log-likelihood is
a sum over sites, which assumes the same independence of sites that the
bootstrap assumes, and fails in the same way when sites are correlated. And a
map of the archive, like a consensus tree read after the fact, is not a set of
joint confidence statements: the overview states that the map is a description
of the region a survey reached and not a test of which trees the data reject.
The bootstrap replicates themselves are among the inputs that the earlier
tree-space visualizers draw. See the [theory overview](../index.md).
