# Review: ModelFinder: Fast Model Selection for Accurate Phylogenetic Estimates

!!! info "Citation"
    - **Kalyaanamoorthy, S., Minh, B. Q., Wong, T. K. F., von Haeseler, A., & Jermiin, L. S. (2017).** ModelFinder: fast model selection for accurate phylogenetic estimates. *Nature Methods*, **14**(6), 587–589.
    - [:material-lock: DOI](https://doi.org/10.1038/nmeth.4285)

## Abstract

> ModelFinder is a fast model selection algorithm for phylogenetic analyses
> that evaluates hundreds of candidate substitution models using a likelihood
> ratio test or information criterion (AIC, AICc, BIC). It is substantially
> faster than previous methods while producing equivalent or better model
> selections, and is integrated into IQ-TREE 2.

---

Choosing the wrong substitution model systematically biases branch length
estimates and can lead to incorrect topologies. Model selection identifies which
of many candidate models (JC, K2P, HKY, GTR, and combinations with Gamma rate
variation, invariant sites, and so on) best fits the data under a statistical
criterion such as the Bayesian Information Criterion (BIC).

ModelFinder speeds up model selection by evaluating candidate models on a
neighbor-joining tree rather than re-running full maximum-likelihood optimization
for each candidate. The BIC score for a model \( M \) is:

$$\mathrm{BIC}(M) = -2 \log L(M) + k \log n$$

where \( k \) is the number of free parameters and \( n \) is the number of
alignment sites. The model with the lowest BIC is selected.

Hifuku uses ModelFinder (via IQ-TREE 2) during setup to identify the substitution
model that best fits the input alignment. The selected model (e.g., GTR+G4 for
DNA, LG+G4 for proteins) is then passed to Hifuku's substitution module to
initialize the \( Q \) matrix and eigendecomposition for likelihood computation.
This ensures that the likelihood landscape Hifuku explores is parameterized with
a biologically appropriate model rather than a generic one.
