# Review: Nested Sampling for General Bayesian Computation

!!! info "Citation"
    - **Skilling, J. (2006).** Nested sampling for general Bayesian computation. *Bayesian Analysis*, **1**(4), 833–859.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/06-BA127)

## Abstract

> Nested sampling is a Monte Carlo method designed for calculating the Bayesian
> evidence (marginal likelihood) of a model, with posterior samples as a
> by-product. It works by maintaining a population of live samples at increasing
> likelihood thresholds, replacing the lowest-likelihood point at each step with
> a new sample drawn above the current threshold. The evidence is accumulated as
> the algorithm sweeps from the prior to the posterior.

---

Nested sampling addresses a problem that standard MCMC avoids by design: the
normalizing constant of the posterior distribution, or *evidence*:

$$Z = \int L(\theta)\,\pi(\theta)\,d\theta$$

Standard MCMC samples from the posterior without computing \( Z \). Nested
sampling computes \( Z \) directly by converting the multi-dimensional integral
into a one-dimensional integral over the prior volume enclosed by each
likelihood contour.

The algorithm maintains a set of \( N \) "live" points drawn from the prior.
At each iteration, the lowest-likelihood live point is retired (saving it as
a posterior sample with an appropriate weight), and a new live point is drawn
uniformly from the prior subject to having likelihood above the retired
point's threshold. This sweeps the active population from the prior inward
toward the maximum-likelihood region. The evidence is accumulated as:

$$Z \approx \sum_i L_i \Delta X_i$$

where \( L_i \) is the likelihood of the retired point and \( \Delta X_i \) is
the (estimated) prior volume between consecutive likelihood contours.

Nested sampling is referenced in Hifuku's documentation as a complementary
approach to metadynamics for Bayesian exploration of phylogenetic tree space.
Both methods escape local optima in complex posteriors, but they differ
structurally: nested sampling is a population-based algorithm that
simultaneously estimates the marginal likelihood, while well-tempered
metadynamics is a single-chain (or multi-chain) algorithm with an adaptive
bias that targets broad exploration rather than evidence estimation.

The two methods have complementary strengths. Nested sampling provides an
unbiased estimate of the Bayesian evidence, which metadynamics does not. On
the other hand, well-tempered metadynamics converges faster on very high
dimensional problems where nested sampling's requirement to draw from the prior
above a likelihood threshold becomes computationally difficult.
