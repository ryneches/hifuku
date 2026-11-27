# Review: The Asymptotic Validity of Sequential Stopping Rules for Stochastic Simulations

!!! info "Citation"
    - **Glynn, P. W., & Whitt, W. (1992).** The asymptotic validity of sequential stopping rules for stochastic simulations. *The Annals of Applied Probability*, **2**(1), 180–198.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/aoap/1177005777)

## Abstract

> We establish general conditions for the asymptotic validity of sequential
> stopping rules to achieve fixed-volume confidence sets for simulation
> estimators of vector-valued parameters. The asymptotic validity occurs as the
> prescribed volume of the confidence set approaches 0. There are two
> requirements: a functional central limit theorem for the estimation process
> and strong consistency (with-probability-1 convergence) for the variance or
> "scaling matrix" estimator. Applications are given for: sample means of
> i.i.d. random variables and random vectors, nonlinear functions of such
> sample means, jackknifing, Kiefer–Wolfowitz and Robbins–Monro stochastic
> approximation and both regenerative and nonregenerative steady-state
> simulation.

---

Glynn and Whitt extend the result of [Chow and Robbins (1965)](chow1965asymptotic.md)
from independent observations to the output of a stochastic simulation. The
output can be dependent, and the estimator can converge at a rate other than
\( t^{-1/2} \). They also show why a naive stopping rule fails, and what a valid
rule must add to prevent an early stop.

## The framework

The target is a parameter \( \alpha \in \mathbb{R}^d \). An *estimation
process* \( Y(t) \) converges to \( \alpha \) as the simulation time \( t \)
grows. The main assumption (2.1) is a functional central limit theorem: there
are a nonsingular \( d \times d \) matrix \( \Gamma \), a constant
\( \gamma > 0 \) and a limit process \( \mathscr{Y} \) such that

$$ \varepsilon^{-\gamma}\big(Y(t/\varepsilon) - \alpha\big)
   \Rightarrow \Gamma \mathscr{Y}(t) \quad \text{in } D(0,\infty)
   \text{ as } \varepsilon \downarrow 0 . \tag{2.1} $$

Typically \( \gamma = 1/2 \) and \( \mathscr{Y}(t) = B(t)/t \) for a standard
Brownian motion \( B \), but neither is required. A set \( A \) with
\( P\{\mathscr{Y}(1) \in A\} = 1 - \delta \) gives the confidence set

$$ C(t) = Y(t) - t^{-\gamma}\, \Gamma(t) A , $$

where \( \Gamma(t) \) is an estimator of the scaling matrix \( \Gamma \).

## Failure of the naive stopping rule

The obvious rule stops when the confidence set is small enough:
\( \tilde{T}(\varepsilon) = \inf\{t \geq 0 : m(C(t))^{1/d} \leq \varepsilon\} \),
with \( m \) the volume. This rule can stop much too early when
\( \Gamma(t) \) behaves badly for small \( t \). The paper's example: if the
early estimate \( \Gamma(t) \) is zero, the rule stops at once for every
\( \varepsilon \), and the coverage does not approach \( 1 - \delta \) however
small \( \varepsilon \) becomes.

The introduction names the usual mechanism. In many settings the point
estimator and the variance estimator are positively correlated. The interval is
then narrow when the point estimate is too small, so the rule tends to stop in
exactly the runs whose estimates are worst.

## The valid rules

The fix inflates the volume with a deterministic term. Let \( a(t) \) be strictly
positive and decrease monotonically to 0, with \( a(t) = o(t^{-\gamma}) \). The
*absolute-precision* rule is

$$ T_1(\varepsilon) = \inf\{t \geq 0 : m(C(t))^{1/d} + a(t) \leq \varepsilon\}. \tag{2.3} $$

The term \( a(t) \) forces the run length to grow as \( \varepsilon \to 0 \).
The authors suggest choosing it from a priori analytical estimates of the
required run length, for example \( a(t) = 1 \) for \( t \leq t_0 \) and
\( a(t) = \varepsilon^2 t^{-2\gamma} \) for \( t \geq t_0 \).

The *relative-precision* rule stops when the set is small compared with the
estimate:

$$ T_2(\varepsilon) = \inf\{t \geq 0 : m(C(t))^{1/d} + a(t) \leq \varepsilon\, |Y(t)|\}. \tag{2.4} $$

**Theorem 1.** Under (2.1) and the choice of \( A \), if
\( \Gamma(t) \to \Gamma \) with probability 1, then as \( \varepsilon \to 0 \),
\( \varepsilon^{1/\gamma} T_1(\varepsilon) \to m(\Gamma A)^{1/\gamma d} \) with
probability 1, and

$$ P\big(\alpha \in C(T_1(\varepsilon))\big) \to 1 - \delta
   \quad \text{(asymptotic validity).} $$

**Theorem 2** replaces strong consistency of \( \Gamma(t) \) with a functional
weak law of large numbers. **Theorem 3** gives the same validity for
\( T_2 \), if \( |\alpha| > 0 \) and \( Y(t) \to \alpha \) with probability 1.

## Weak consistency is not enough

Section 4 builds a scaling estimator that is weakly consistent (it converges in
probability) and still breaks the rule. The estimator equals the true one except
on short intervals after the jumps of an independent Poisson process, where it
is zero. The rule then stops at a time of order \( \varepsilon^{-1} \) where
order \( \varepsilon^{-2} \) is needed, and no valid confidence interval can be
formed. The variance estimator must be well behaved along the whole path, not
only at a typical time.

## Rates other than one half

The examples include Kiefer–Wolfowitz stochastic approximation, where (2.1)
holds with \( \gamma = 1/3 \). The theorems do not depend on the usual rate,
only on the functional central limit theorem and a consistent scale estimate.

## Use in Hifuku

A survey can be stopped on a property of its own dynamics, before it
converges. This paper states what such a rule needs in order to keep the
coverage of its confidence interval, and it supplies the language to say so.

- **The estimand.** For a survey, \( \alpha \) is the variation count at which
  the halt rule would fire, or the parameters of the derived form of the
  dynamics from which that count follows. \( Y(t) \) is its estimate from the
  legs recorded up to depth \( t \).
- **The two conditions.** A valid rule needs a functional central limit theorem
  for \( Y(t) \), possibly at a rate \( \gamma \neq 1/2 \), and a scale
  estimator that is strongly consistent along the path. Neither comes from this
  paper. They must come from a derivation of the dynamics of a survey, or be
  supported by measurement.
- **The rule's form.** A rule that stops when the interval for the convergence
  point is narrower than a stated fraction of it is the relative-precision rule
  \( T_2 \). A guard term \( a(t) \) is a requirement of the theory. The
  derived properties of the survey can set it, through an a priori estimate of
  the run length, as the authors propose.
- **The failure to watch for.** If a survey's estimate of its convergence point
  and the width of that estimate are correlated, the rule stops early in the
  runs whose estimates are worst. This is the formal form of the objection
  that a rule stops on a chance calm stretch, and it can be measured directly
  on synthetic surveys run past their stop.
- **The limit of the theory.** Every result holds as \( \varepsilon \to 0 \),
  that is, as the required precision becomes very fine. A survey stopped well
  before convergence is stopped at a moderate precision. The coverage of the rule
  at the precision used is a measured quantity, not a consequence of these
  theorems.
