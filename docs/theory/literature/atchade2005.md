# Review: On Adaptive Markov Chain Monte Carlo Algorithms

!!! info "Citation"
    - **Atchadé, Y. F., & Rosenthal, J. S. (2005).** On adaptive Markov chain Monte Carlo algorithms. *Bernoulli*, **11**(5), 815–840.
    - [:material-lock-open-variant: DOI](https://doi.org/10.3150/bj/1130077595)

## Abstract

> Adaptive Markov chain Monte Carlo algorithms update their parameters during
> the run, using information from the chain's history. This paper studies the
> ergodicity conditions under which such algorithms remain valid for Monte Carlo
> estimation, and describes a general Robbins-Monro stochastic approximation
> approach that achieves a target acceptance rate adaptively while preserving
> the invariant distribution.

---

A standard MCMC algorithm has fixed proposal parameters; tuning them requires
preliminary runs and expert judgment. Adaptive MCMC eliminates this by allowing
the parameters to change during the run itself, guided by the observed acceptance
rate. The concern with adaptation is that it can violate the Markov property and
destroy the convergence guarantees that MCMC depends on.

Atchadé and Rosenthal (2005) provide the theoretical framework that makes
adaptation safe. Their central condition is *diminishing adaptation*: the amount
by which the transition kernel changes at each step must decrease to zero, so
that the algorithm becomes non-adaptive in the long run. Under this condition,
combined with a containment condition on the chain's range, they prove that
the adaptive chain converges to the correct invariant distribution.

The practical algorithm they describe is a Robbins-Monro stochastic
approximation. For a one-dimensional step-size parameter \( \log \sigma_n \) at
step \( n \), the update rule is:

$$\log \sigma_{n+1} = \log \sigma_n + \gamma_n\left(\alpha_n - \alpha^*\right)$$

where \( \alpha_n \) is the acceptance probability at step \( n \), \( \alpha^* \)
is the target acceptance rate (typically 0.234, from Roberts et al. 1997), and
\( \gamma_n = c / n \) is a decreasing step size satisfying the Robbins-Monro
conditions \( \sum_n \gamma_n = \infty \) and \( \sum_n \gamma_n^2 < \infty \).
The logarithm ensures \( \sigma_n > 0 \) always.

This scheme is implemented in Hifuku's `gpu_metadynamics.py` for adaptive
tuning of the branch-length proposal during burn-in. When the acceptance rate
is too high (steps too small), \( \log \sigma \) increases; when it is too low
(steps too large), \( \log \sigma \) decreases. After burn-in, adaptation is
frozen so that the production run uses a fixed, well-tuned step size. The
target acceptance rate of 23.4% follows from
[:material-note-text-outline: Roberts et al. 1997](roberts1997.md).
