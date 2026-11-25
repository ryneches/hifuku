# Review: torchtree: Flexible Phylogenetic Model Development and Inference Using PyTorch

!!! info "Citation"
    - **Fourment, M., Macaulay, M., Swanepoel, C. J., Ji, X., Suchard, M. A., & Matsen IV, F. A. (2025).** torchtree: flexible phylogenetic model development and inference using PyTorch. *Systematic Biology*, **75**(1), 39–51.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syaf047)

## Abstract

> Bayesian inference has predominantly relied on the Markov chain Monte Carlo
> (MCMC) algorithm for many years. However, MCMC is computationally laborious,
> especially for complex phylogenetic models of time trees. This bottleneck has
> led to the search for alternatives, such as variational Bayes, which can scale
> better to large data sets. In this paper, we introduce torchtree, a framework
> written in Python that allows developers to easily implement rich phylogenetic
> models and algorithms using a fixed tree topology. One can either use automatic
> differentiation or leverage torchtree's plug-in system to compute gradients
> analytically for model components for which automatic differentiation is slow.
> We demonstrate that the torchtree variational inference framework performs
> similarly to BEAST in terms of speed, and delivers promising approximation
> results, though accuracy varies across scenarios. Furthermore, we explore the
> use of the forward Kullback–Leibler (KL) divergence as an optimizing criterion
> for variational inference, which can handle discontinuous and nondifferentiable
> models. Our experiments show that inference using the forward KL divergence is
> frequently faster per iteration compared with the evidence lower bound (ELBO)
> criterion, although the ELBO-based inference may converge faster in some cases.
> Overall, torchtree provides a flexible and efficient framework for phylogenetic
> model development and inference using PyTorch.

---

torchtree is a Python framework, built on PyTorch, for Bayesian phylogenetic
inference on a fixed tree topology. Its main method is variational inference,
and it also implements maximum a posteriori optimization, Hamiltonian Monte Carlo
and MCMC. Models and algorithms are specified in JSON files, and the object
structure, plug-in architecture and file formats follow the BEAST packages.

The paper's design argument is about gradients. Variational inference needs the
gradient of the posterior with respect to every model parameter, and automatic
differentiation of the tree likelihood is slow: the authors cite earlier work in
which the gradient for branch lengths and substitution-model parameters cost up
to eight times the likelihood evaluation. torchtree therefore uses automatic
differentiation for inexpensive components, such as prior distributions and
variational families, and lets plug-ins supply analytic gradients for the tree
likelihood. The torchtree-physher plug-in computes them in compiled C, with
branch-length derivatives by a linear-time algorithm. The torchtree-bito plug-in
reaches the BEAGLE library through bito. Two further plug-ins supply the
discretized gamma site model, whose inverse cumulative distribution function
PyTorch lacks.

The experiments compare torchtree's variational inference with BEAST. They
introduce a continuous piecewise-linear coalescent prior (skyglide) beside the
piecewise-constant one (skygrid), and they show that the discontinuous
piecewise-constant prior misleads ELBO-based inference on an HCV data set, which
struggles to recover the root height and the gamma shape parameter. The forward KL
divergence, estimated by self-normalized importance sampling, needs no gradient
and so handles discontinuous and nondifferentiable models; it is frequently
faster per iteration than the ELBO, although ELBO-based inference sometimes
converges faster in wall time.

## Relevance to Hifuku

torchtree and Hifuku both compute phylogenetic likelihoods from Python, and the
paper is a point of comparison for how a Python framework divides work between
interpreted and compiled code: torchtree keeps the model in PyTorch and moves the
expensive likelihood and its gradient into compiled plug-ins, as Hifuku moves its
likelihood into numba.cuda kernels. The aims differ. torchtree estimates a
posterior on one fixed topology and needs gradients; Hifuku surveys the
likelihood landscape across topologies and needs no gradient, because its search
moves are discrete tree edits accepted on the measured likelihood alone.

The paper does not describe how torchtree computes the likelihood itself: it has
no account of the pruning recursion, of rescaling partial likelihoods, of the
eigendecomposition of a rate matrix, or of transition-probability computation.
torchtree's source code does. Hifuku takes three concepts from it, which the
Hifuku code cites by file and function (torchtree commit 0faf715). Hifuku's
implementations of these concepts are its own, in NumPy, SciPy and numba.

- `torchtree/evolution/substitution_model/abstract.py`,
  `SymmetricSubstitutionModel.p_t`. The concept is the computation of the
  transition matrix through a symmetrized rate matrix: \( Q \) is symmetrized as
  \( S = \Pi^{1/2} Q \Pi^{-1/2} \) with \( \Pi = \mathrm{diag}(\pi) \),
  decomposed by a symmetric eigensolver, and
  \( P(t) = \Pi^{-1/2} V e^{\Lambda t} V^{-1} \Pi^{1/2} \). Hifuku's
  `EigenDecomp` computes \( P(t) \) this way, and takes the method name `p_t`
  from the same class.
- `AbstractSubstitutionModel.norm` in the same file. The concept is the
  normalization of \( Q \) by \( -\sum_i \pi_i Q_{ii} \), the expected
  substitution rate, so that a branch length counts expected substitutions per
  site.
- `torchtree/evolution/tree_likelihood.py`,
  `calculate_treelikelihood_discrete_rescaled`. The concept is the rescaling
  scheme: each node's partials are divided by their maximum over states for
  every site pattern, and the logarithms of the factors are summed at the root.
  BEAGLE's `rescalePartials` has the same scheme.

The paper is cited for torchtree as a whole; these code locations are where the
concepts Hifuku takes from it are written down.
