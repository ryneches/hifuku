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
It is therefore not a source for those parts of Hifuku.
