# Review: Well-Tempered Metadynamics: A Smoothly Converging and Tunable Free-Energy Method

!!! info "Citation"
    - **Barducci, A., Bussi, G., & Parrinello, M. (2008).** Well-tempered metadynamics: a smoothly converging and tunable free-energy method. *Physical Review Letters*, **100**(2), 020603.
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-file-document-outline: Preprint (arXiv)](https://arxiv.org/abs/0803.3861)

## Abstract

> A method is introduced for determining free energy as a function of selected
> collective variables through adaptive biasing. The approach unifies
> metadynamics and canonical sampling as limiting cases, provides rigorously
> controllable convergence, and allows parameters to be adjusted to focus
> computational resources on physically meaningful regions of order-parameter
> space. The method is tested on alanine dipeptide in vacuum.

---

Standard metadynamics ([Laio and Parrinello 2002](laio2002.md)) fills the
free-energy surface (FES) by depositing Gaussians at the current collective
variable position. This drives exploration of configuration space, but the
Gaussians accumulate indefinitely: the bias keeps growing and the simulation
eventually explores far beyond the physically relevant region. Determining when
to stop is difficult, and the free energy fluctuates without converging in a
single run.

Barducci et al. (2008) fix this by attenuating the Gaussian height based on the
bias already present at the current position. The deposition rate becomes
(Eq. 3, p. 020603-2):

$$\dot{V}(s,t) = \omega\, e^{-V(s,t)/\Delta T}\,\delta_{s,s(t)}$$

where \( \omega \) is an initial deposition rate and \( \Delta T \) is the
*well-tempered parameter*. In discrete form, the height of each deposited
Gaussian is \( h = \omega\,\tau_G\,e^{-V(s,t)/\Delta T} \), where \( \tau_G \)
is the deposition interval. Regions that have already been visited accumulate
smaller and smaller deposits; the bias converges rather than diverging.

At long times (text after Eq. 4, p. 020603-2), the bias converges to:

$$V(s,\, t\to\infty) \to -\frac{\Delta T}{T+\Delta T} F(s) + \text{const}$$

so the asymptotic sampling distribution (Eq. 5) is:

$$P(s,\, t\to\infty) \propto e^{-F(s)/(T+\Delta T)}$$

The chains effectively explore at elevated temperature \( T + \Delta T = \gamma T \),
where \( \gamma = 1 + \Delta T/T \) is the *bias factor*. Large \( \gamma \)
flattens barriers; \( \gamma = 1 \) (\( \Delta T = 0 \)) recovers unbiased
sampling; \( \gamma \to \infty \) (\( \Delta T \to \infty \)) recovers standard
metadynamics. The accumulated bias directly estimates the FES via Eq. (6):

$$\tilde{F}(s,t) = -\frac{T+\Delta T}{\Delta T}\,V(s,t) = -\frac{\gamma}{\gamma-1}\,V(s,t)$$

Hifuku's metadynamics engine adapts this framework for MCMC over tree space:
\( T \) becomes the MCMC temperature \( kT \) (default 1.0 nat), the collective
variable \( s \) is the patristic-distance CV from
[Section 1](../index.md#1-collective-variable), and each MCMC step contributes a
deposit instead of a molecular dynamics timestep. The deposit height in Hifuku
is \( W = (\Delta T / K) \exp(-V/\Delta T) \), where \( K \) is the number of
MCMC steps per round; the \( 1/K \) factor is a Hifuku modification to keep the
total deposited bias per round scale-invariant.

The Metropolis-Hastings acceptance criterion for the biased ensemble
(\( \log \alpha = \Delta\!\log L - \Delta V/\Delta T + \log r \)) is not in this
paper, which is an MD paper with no Metropolis criterion; it follows directly
from the biased quasi-equilibrium distribution stated in Eq. (4). See
[Section 5](../index.md#5-metropolis-hastings-acceptance-in-the-biased-ensemble)
for the derivation.

## In-document navigation

| Equation | Location |
|---|---|
| FES definition | Eq. (1), p. 020603-1 |
| History-dependent bias | Eq. (2), p. 020603-1 |
| Deposition rate | Eq. (3), p. 020603-2 |
| Quasi-equilibrium rate | Eq. (4), p. 020603-2 |
| Asymptotic sampling distribution | Eq. (5), p. 020603-2 |
| FES estimator | Eq. (6), p. 020603-2 |
| Error metric (alanine dipeptide) | Eq. (7), p. 020603-3 |
