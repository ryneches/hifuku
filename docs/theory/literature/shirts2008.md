# Review: Statistically Optimal Analysis of Samples from Multiple Equilibrium States

!!! info "Citation"
    - **Shirts, M. R., & Chodera, J. D. (2008).** Statistically optimal analysis of samples from multiple equilibrium states. *The Journal of Chemical Physics*, **129**(12), 124105.
    - [:material-lock: DOI](https://doi.org/10.1063/1.2978177)

## Abstract

> The Multistate Bennett Acceptance Ratio (MBAR) estimator provides statistically
> optimal free energy differences and expectations for samples from multiple
> equilibrium states. It generalizes the Bennett Acceptance Ratio and the
> Weighted Histogram Analysis Method, and is shown to be the unique maximum
> likelihood estimator in this class. The method is implemented in the pymbar
> Python package.

---

MBAR generalizes both WHAM (Kumar et al. 1992) and the Bennett Acceptance
Ratio to handle samples from an arbitrary number of thermodynamic states
simultaneously. The key advance over WHAM is that MBAR does not require
data to be binned: it uses all individual samples rather than histograms,
avoiding discretization bias and making it more statistically efficient.

For \( K \) states with reduced potentials \( u_k(\mathbf{x}) \), the MBAR
estimator for the ratio of partition functions is obtained by solving the
self-consistent equations:

$$\hat{f}_k = -\log \sum_n \frac{e^{-u_k(\mathbf{x}_n)}}{\sum_l N_l e^{\hat{f}_l - u_l(\mathbf{x}_n)}}$$

where \( n \) indexes over all \( N = \sum_k N_k \) total samples and
\( N_l \) is the number of samples from state \( l \). The reduced free energy
\( \hat{f}_k = -\log Z_k \) is estimated directly without binning.

Shirts and Chodera prove that MBAR is the maximum likelihood estimator in the
class of estimators that are unbiased, consistent, and use all available sample
information. MBAR subsumes WHAM as a special case when samples are binned
into histogram windows.

Hifuku references MBAR as a rigorous alternative to Tiwary-Parrinello
reweighting for post-processing metadynamics trajectories. Instead of treating
the metadynamics run as a single evolving state and reweighting by
\( e^{+V/\Delta T} \), one could treat each time window (with a different
effective bias) as a separate thermodynamic state and apply MBAR across all
windows. This would be statistically more efficient in principle, but requires
storing the full bias history and running the MBAR equations post-hoc. For
Hifuku's current production runs, the simpler Tiwary-Parrinello approach is
used (see [:material-note-text-outline: Tiwary & Parrinello 2015](tiwary2015.md)).
