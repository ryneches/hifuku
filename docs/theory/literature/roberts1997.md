# Review: Weak Convergence and Optimal Scaling of Random Walk Metropolis Algorithms

!!! info "Citation"
    - **Roberts, G. O., Gelman, A., & Gilks, W. R. (1997).** Weak convergence and optimal scaling of random walk Metropolis algorithms. *Annals of Applied Probability*, **7**(1), 110–120.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/aoap/1034625254)

## Abstract

> The problem of optimally scaling the proposal distribution for a random walk
> Metropolis algorithm is addressed. For product target distributions in high
> dimensions, the asymptotically optimal acceptance rate is shown to be
> approximately 0.234 (23.4%). The optimal proposal variance scales as \( 1/d \)
> where \( d \) is the dimension of the target. These results are used to derive
> a practical adaptive algorithm.

---

Random walk Metropolis algorithms require a proposal distribution, typically a
Gaussian with some variance parameter. Too small a variance leads to slow
exploration (many accepted moves but tiny steps); too large a variance leads to
nearly all proposals being rejected. Roberts, Gelman, and Gilks (1997) derive
the theoretically optimal tradeoff for high-dimensional targets.

The main result, for a target of the form \( \pi(x) = \prod_{i=1}^d f(x_i) \)
(independent coordinates), is that as \( d \to \infty \), the optimal scaling
of the proposal standard deviation is \( \sigma / \sqrt{d} \) where \( \sigma^2 \)
is determined by the target. The resulting speed (in terms of the diffusivity of
the algorithm at stationarity) is maximized when the expected acceptance rate is
approximately 0.234.

The key scaling law (Theorem 1.1) shows that the proposal variance should scale
as \( 1/d \) so that the expected squared jump distance per unit time remains
constant as \( d \) grows. Equivalently, the log of the proposal variance should
decrease by \( \log d \) as dimension increases.

In Hifuku, this result informs the target acceptance rate for adaptive step-size
tuning. Although Hifuku's proposal is not a simple Gaussian in Euclidean space
(it is a mixture of NNI, SPR, branch-slide, and branch-scale moves on trees),
the 23.4% target acceptance rate serves as a practical heuristic for adaptive
tuning of the branch-length proposal step size. Atchadé and Rosenthal (2003)
provide the Robbins-Monro stochastic approximation algorithm used to achieve this
target adaptively during burn-in (see [:material-note-text-outline: Atchadé & Rosenthal 2003](atchade2003.md)).

## Key result

**Theorem 1.1 (Roberts, Gelman, Gilks).** For the random walk Metropolis
algorithm applied to \( \prod_{i=1}^d f(x_i) \) with Gaussian proposals of
variance \( \ell^2/d \), the optimal \( \ell \) satisfies:

$$h(\ell) = 2\ell^2 \Phi\!\left(-\frac{\ell \sqrt{I}}{2}\right)$$

where \( I = \int (f'/f)^2 f\,dx \) is the Fisher information of \( f \) and
\( \Phi \) is the standard normal CDF. The maximum of \( h(\ell) \) over \( \ell \)
corresponds to an acceptance rate of \( 2\Phi(-0.7613) \approx 0.234 \).
