# Review: Efficient Reconstruction of Complex Free Energy Landscapes by Multiple Walkers Metadynamics

!!! info "Citation"
    - **Raiteri, P., Laio, A., Gervasio, F. L., Micheletti, C., & Parrinello, M. (2006).** Efficient reconstruction of complex free energy landscapes by multiple walkers metadynamics. *The Journal of Physical Chemistry B*, **110**(8), 3533–3539.
    - [:material-lock: DOI](https://doi.org/10.1021/jp054359r)
    - [:material-link: PubMed](https://pubmed.ncbi.nlm.nih.gov/16494409/)

## Abstract

> Multiple independent simulations (walkers) each contribute to the same
> history-dependent bias potential that estimates the free energy surface. The
> reconstruction error is shown to be independent of the number of walkers,
> giving a linearly scaling algorithm suitable for loosely coupled computer
> clusters.

---

Metadynamics explores the free-energy surface by accumulating a bias from a
single trajectory. Raiteri et al. (2006) show that the method can be
parallelized with no loss in accuracy: if \( N_W \) independent walkers each
contribute to a single shared bias grid, the reconstruction error is the same
as running a single walker for \( N_W \) times as long. The speedup is therefore
exactly linear in the number of walkers.

The key equation is the multi-walker bias (Eq. 4, p. 3534), which generalizes
the single-walker formula to a sum over all walkers \( i = 1,\ldots,N_W \):

$$F_G(\mathbf{s}, t) = \frac{w}{\tau_G} \sum_{i=1}^{N_W} \int_0^t dt'\;
  \exp\!\left(-\frac{|\mathbf{s} - \mathbf{s}_i(t')|^2}{2|\delta\mathbf{s}|^2}\right)$$

The shared bias is a *sum*, not an average: every walker's deposits are pooled.
This is important for Hifuku's implementation: the normalization convention
must be consistent with this sum. The paper proves (Eq. 2 and the Appendix)
that the reconstruction error:

$$\epsilon \approx C_d \sqrt{\frac{S\,\delta s\; w}{D\,\tau_G\,\beta}}$$

is independent of \( N_W \), which confirms that the linear speedup is exact
within the metadynamics framework, not merely approximate.

Hifuku extends this multi-walker scheme to MCMC over phylogenetic tree space,
where the "walkers" are independent MCMC chains sharing a single bias grid.
Each chain deposits a Gaussian at its current CV value after each round of
\( K \) steps. The deposit height in Hifuku is:

$$W = \frac{\Delta T}{K}\,\exp\!\left(-\frac{V_\mathrm{obs}}{\Delta T}\right)$$

The \( 1/K \) normalization is a Hifuku addition not present in the original
paper (Raiteri et al. use a fixed deposition interval \( \tau_G \)). It ensures
that the total bias deposited per round scales as \( M \cdot \Delta T \)
regardless of the number of steps per round, making the effective \( \gamma \)
independent of the snapshot frequency. The well-tempered attenuation of the
deposit height follows [Barducci et al. (2008)](barducci2008.md).

## In-document navigation

| Equation | Location |
|---|---|
| Error estimate | Eq. (2), p. 3534 |
| Langevin dynamics for a walker | Eq. (3), p. 3534 |
| Multi-walker bias sum | Eq. (4), p. 3534 |
| Relaxation time (appendix) | Appendix, p. 3538 |
