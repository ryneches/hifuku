# Review: On the Asymptotic Theory of Fixed-Width Sequential Confidence Intervals for the Mean

!!! info "Citation"
    - **Chow, Y. S., & Robbins, H. (1965).** On the asymptotic theory of fixed-width sequential confidence intervals for the mean. *The Annals of Mathematical Statistics*, **36**(2), 457–462.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/aoms/1177700156)

## Abstract

The paper has no abstract.

---

Chow and Robbins give the classical result for a stopping rule that depends on
the data. A sampler draws observations until a confidence interval for the mean
is narrower than a stated width, and then stops. The stopping time is random,
because it depends on the variance estimate. The paper proves that the interval
still has its stated coverage in the limit of a narrow interval, with no
assumption on the population beyond a finite, non-zero variance.

## The problem

Let \( x_1, x_2, \ldots \) be independent observations from a population with
mean \( \mu \) and variance \( 0 < \sigma^2 < \infty \). The aim is an interval
\( I_n = [\bar{x}_n - d,\ \bar{x}_n + d] \) of fixed half-width \( d \) and
coverage probability \( \alpha \), where \( a \) satisfies

$$ (2\pi)^{-1/2} \int_{-a}^{a} e^{-u^2/2}\, du = \alpha . $$

With \( \sigma \) known, the fixed sample size \( n \geq a^2 \sigma^2 / d^2 \)
gives coverage \( \alpha \) as \( d \to 0 \), by the central limit theorem. With
\( \sigma \) unknown, no fixed sample size works.

## The rule

The paper defines a variance estimate with a small added term,

$$ v_n = n^{-1} \sum_{i=1}^{n} (x_i - \bar{x}_n)^2 + n^{-1}, \tag{2} $$

a sequence \( a_n \to a \), and the stopping time

$$ N = \text{smallest } k \geq 1 \text{ such that } v_k \leq d^2 k / a_k^2 . \tag{3} $$

The rule stops at the first sample size at which the interval, at the current
variance estimate, is narrow enough.

## The theorem

Under the sole assumption \( 0 < \sigma^2 < \infty \), as \( d \to 0 \):

$$ d^2 N / (a^2 \sigma^2) \to 1 \quad \text{a.s.} \tag{4} $$

$$ P(\mu \in I_N) \to \alpha \quad \text{(asymptotic consistency)} \tag{5} $$

$$ d^2\, E N / (a^2 \sigma^2) \to 1 \quad \text{(asymptotic efficiency)} \tag{6} $$

Equation (5) is the point: stopping on the data does not destroy the coverage,
in the limit. Equation (6) says the rule takes, on average, the sample size an
oracle that knew \( \sigma \) would take. The proof rests on Anscombe's central
limit theorem for a random number of terms, and on a modification of Doob's
proof of the elementary renewal theorem.

## The guard against an early stop, and the limits of the theorem

**The added term guards against an early stop.** The only purpose of the
\( n^{-1} \) in (2) is to keep \( v_n > 0 \). Without it, two equal early
observations give a variance estimate of zero, and the rule stops at once. The
proof needs \( N \to \infty \) as \( d \to 0 \), and the added term ensures it.
Remark 2 of the paper allows the same guard in another form: \( N \) may be
the first qualifying \( k \geq n_0 \) for any fixed \( n_0 \).

**The result is asymptotic.** It holds as the required width goes to zero.
The paper reports numerical work by Starr in the normal case: for a nominal
coverage of 0.95, with \( a_k \) from the \( t \) distribution, the lowest
coverage over all \( d > 0 \) is about 0.929. A finite width undercovers.

**The observations are independent and identically distributed.** The theorem
does not cover a dependent or non-stationary sequence.

## Use in Hifuku

A survey that stops on a property of its own dynamics, before it converges,
stops on a rule that depends on the data. Such a rule can stop on a chance calm
stretch of the run. This paper is the classical answer to the general form of
that objection: the rule is valid in the limit, if it guards against a
variance estimate that is too small early on.

Two of its details transfer directly. A guard against the earliest stops is
part of a valid rule, not an option. And the guarantee is asymptotic, so the
coverage of a rule used at a finite precision must be measured, not assumed,
for example by running surveys past the point where the rule fired.

The independence assumption does not transfer. A survey's increments are
dependent and their rates decay as it runs. The extension to such processes is
Glynn and Whitt (1992); see [their review](glynn1992asymptotic.md).
