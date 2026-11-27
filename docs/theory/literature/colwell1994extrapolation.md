# Review: Estimating Terrestrial Biodiversity through Extrapolation

!!! info "Citation"
    - **Colwell, R. K. & Coddington, J. A. (1994).** Estimating terrestrial biodiversity through extrapolation. *Philosophical Transactions of the Royal Society of London B* 345:101–118.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1098/rstb.1994.0091)

## Abstract

> Both the magnitude and the urgency of the task of assessing global
> biodiversity require that we make the most of what we know through the use
> of estimation and extrapolation. Likewise, future biodiversity inventories
> need to be designed around the use of effective sampling and estimation
> procedures, especially for 'hyperdiverse' groups of terrestrial organisms,
> such as arthropods, nematodes, fungi, and microorganisms. The challenge of
> estimating patterns of species richness from samples can be separated into
> (i) the problem of estimating local species richness, and (ii) the problem
> of estimating the distinctness, or complementarity, of species assemblages.
> These concepts apply on a wide range of spatial, temporal, and functional
> scales. Local richness can be estimated by extrapolating species
> accumulation curves, fitting parametric distributions of relative
> abundance, or using non-parametric techniques based on the distribution of
> individuals among species or of species among samples. We present several of
> these methods and examine their effectiveness for an example data set. We
> present a simple measure of complementarity, with some biogeographic
> examples, and outline the difficult problem of estimating complementarity
> from samples. Finally, we discuss the importance of using 'reference' sites
> (or sub-sites) to assess the true richness and composition of species
> assemblages, to measure ecologically significant ratios between unrelated
> taxa, to measure taxon/sub-taxon (hierarchical) ratios, and to 'calibrate'
> standardized sampling methods. This information can then be applied to the
> rapid, approximate assessment of species richness and faunal or floral
> composition at 'comparative' sites.

---

The paper reviews the methods for estimating how many species a site holds
from an incomplete inventory, and asks of each how far it can be trusted. Its
Section 4 on local richness is the part of interest here; the later sections
on complementarity and taxon ratios address other problems.

## Completeness of an inventory, and the accumulation curve

The question the authors pose is the one any halt rule faces: an incomplete
survey looks much like a nearly complete one, so how much more effort would
bring it to a stated level of completeness, and when is more effort a waste?
They take the *species accumulation curve*, the number of species found
against a measure of effort, as the basic record. Because the order in which
samples are added changes the shape of the curve, they average it over 100
random orders of the samples, and they show it for 121 soil samples of a
rainforest seed bank (their Figure 1).

## Extrapolating the curve

Two families of function are fitted to accumulation curves. The asymptotic
ones are the negative exponential, $S(n) = S_{\max}(1 - e^{-Kn})$, and the
two-parameter hyperbola, $S(n) = S_{\max}\,n/(B + n)$, which is Clench's
equation and also the Michaelis–Menten equation of enzyme kinetics. For the
hyperbola the authors favor the maximum likelihood estimators of Raaijmakers
(1987), and warn against the double-reciprocal (Lineweaver–Burk) fit as
strongly biased. Even with the better estimator, the statistical propriety of
the variance is doubtful, because successive points of the curve are not
independent. The non-asymptotic ones are the log-linear model, with $S$
linear in $\log n$, and the log-log model, the power law of species-area
curves; in a field test the log-log model overestimated richness badly.

Two observations in this section carry over to any growth curve. First, the
plateau estimated from the first $n$ samples is not independent of $n$: in
the seed-bank data it rises with $n$ and underestimates the true richness for
small samples (upper points of their Figure 1). Second, the authors write
that "the most useful information, in practical terms, is often likely to be
a prediction of the increase in richness expected for a given level of
additional sampling effort or additional area sampled, rather than total
local richness for a defined area". They name the crux plainly: different
models predict different values of $S(n)$ for the same $n$, and extrapolation
multiplies bias as well as random error. Against the argument of Soberón and
Llorente (1993) for choosing a model in advance, they recommend a pragmatic
course: test all reasonable models as rigorously as possible against known
standards, complete or nearly complete inventories.

## Non-parametric estimators and stop rules

The paper also reviews estimators of total richness that use the number of
rare classes: Chao 1 and Chao 2, from species seen once or twice; the first
and second-order jackknife; a bootstrap; and two coverage estimators of Chao
and Lee. On the seed-bank data, Chao 2 and the second-order jackknife give the
least biased estimates from small samples. Two of these estimators imply a
*stop rule*: the estimate equals the observed count when every species has
been seen at least twice, or in at least two samples. The authors find both
rules intuitively sensible, though what counts as "not rare" is debatable.

## Relevance to Hifuku

A survey's QD-score against variations is an accumulation curve, and the
paper's advice applies to it directly. Hifuku's halt rule already asks for the
quantity the authors find most useful: its growth exponent predicts the gain
from a further doubling of effort, not the plateau. Where a plateau or a
later QD-score is wanted, for instance to project the halt of a survey whose
record ended first, the paper argues for fitting several standard models and
judging them against known later values, which the continuation archives
supply, rather than trusting one model's extrapolation. The estimate of a
plateau from the archives at the halt should be expected to fall short, as
the seed-bank plateau does. The non-parametric estimators would bear on the
number of niches a survey has not yet filled, but they need counts of how
often each niche was reached, which Hifuku does not record.
