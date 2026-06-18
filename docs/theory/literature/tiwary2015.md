# Review: A Time-Independent Free Energy Estimator for Metadynamics

!!! info "Citation"
    - **Tiwary, P., & Parrinello, M. (2015).** A time-independent free energy estimator for metadynamics. *The Journal of Physical Chemistry B*, **119**(3), 736–742.
    - [:material-lock: DOI](https://doi.org/10.1021/jp504920s)

## Abstract

> Metadynamics converges to the exact free energy surface plus a time-dependent
> constant. This paper analyzes that constant, derives a time-independent free
> energy estimator, and provides a reweighting procedure for recovering unbiased
> distributions of generic observables from biased metadynamics trajectories.

---

[Barducci et al. (2008)](barducci2008.md) showed that the well-tempered bias
converges to a fixed fraction of the free-energy surface. However, during the
transient phase before convergence, the bias is still changing, and estimating
the FES by simply negating and rescaling the bias gives a time-dependent result.
Tiwary and Parrinello (2015) address this by analyzing the time-dependent offset
\( c(t) \) that separates the biased distribution from the unbiased one, and
showing how to construct a time-independent estimator from the running bias.

More importantly for Hifuku, the paper derives a reweighting procedure that
recovers unbiased ensemble averages from a biased metadynamics trajectory. The
biased distribution (Eq. 1, p. 737, "Theory" section) is:

$$P(\mathbf{R}, t)
  = \frac{e^{-\beta(U(\mathbf{R}) + V(s(\mathbf{R}), t))}}
         {\int d\mathbf{R}\; e^{-\beta(U(\mathbf{R}) + V(s(\mathbf{R}), t))}}$$

This can be written in terms of the unbiased Boltzmann density \( P_0(\mathbf{R}) \)
as (Eq. 2, p. 737):

$$P(\mathbf{R}, t) = e^{-\beta(V(s(\mathbf{R}), t) - c(t))}\, P_0(\mathbf{R})$$

where \( c(t) \) is a time-dependent offset that cancels in the normalization
of any reweighted expectation. The unbiased average of any observable
\( O(\mathbf{R}) \) follows as (Eq. 15, p. 738, "Reweighting Free Energies"):

$$\langle O(\mathbf{R})\rangle_0
  = \left\langle O(\mathbf{R})\, e^{\beta(V(s(\mathbf{R}),t) - c(t))}\right\rangle$$

where the outer average is over the biased trajectory.

Hifuku implements this reweighting with one substitution: \( \beta = 1/k_BT \)
is replaced by \( 1/\Delta T \) in the weight exponent, because the bias enters
Hifuku's Metropolis-Hastings criterion as \( V/\Delta T \) rather than
\( V/k_BT \). The biased distribution in Hifuku is
\( e^{\log L/kT - V/\Delta T} \), so the factor that cancels the bias is
\( e^{+V/\Delta T} \). Using \( kT \) in the denominator instead would be
correct only for standard non-well-tempered metadynamics where \( \Delta T \)
and \( kT \) coincide asymptotically. See
[Section 8.1](../index.md#81-importance-weights) for the full derivation.

## In-document navigation

| Equation | Location |
|---|---|
| Biased distribution | Eq. (1), p. 737, Theory section |
| Reweighting form | Eq. (2), p. 737 |
| Time-dependent offset | Eq. (3), p. 737 |
| Deposition rate | Eq. (4), p. 737 |
| Deposition under quasistationary conditions | Eq. (5), p. 737 |
| FES estimator (time-independent) | Eq. (12), p. 737, right column |
| Reweighted expectation | Eq. (15), p. 738, "Reweighting Free Energies" |
