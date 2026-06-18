# Review: The Weighted Histogram Analysis Method for Free-Energy Calculations on Biomolecules. I. The Method

!!! info "Citation"
    - **Kumar, S., Rosenberg, J. M., Bouzida, D., Swendsen, R. H., & Kollman, P. A. (1992).** The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method. *Journal of Computational Chemistry*, **13**(8), 1011–1021.
    - [:material-lock: DOI](https://doi.org/10.1002/jcc.540130812)

## Abstract

> The Weighted Histogram Analysis Method (WHAM) provides an optimal free-energy
> estimator combining data from multiple umbrella sampling simulations with
> different bias potentials. WHAM minimizes the statistical error by solving a
> self-consistent set of equations that weight each data point inversely
> proportional to its variance.

---

WHAM was the classical method for computing free-energy profiles from biased
molecular simulations. The problem it solves: suppose you have run several
simulations, each with a harmonic biasing potential \( U_i(s) = k_i(s - s_i^0)^2 \)
centered at different values of the collective variable \( s \). Each simulation
samples well near its own window center but poorly elsewhere. WHAM combines all
the simulated histograms into a single optimal unbiased estimate by solving:

$$\hat{\rho}(s) = \frac{\sum_i n_i\,H_i(s)}{\sum_i n_i\,Z_i^{-1}\,e^{-\beta U_i(s)}}$$

self-consistently, where \( n_i \) is the number of snapshots in window \( i \),
\( H_i(s) \) is the normalized histogram from window \( i \), and \( Z_i \) is
the partition function ratio. The equations must be solved iteratively because
the \( Z_i \) themselves depend on \( \hat{\rho} \).

WHAM was the standard free-energy estimation method for over a decade, but it
has largely been superseded by MBAR (Shirts and Chodera 2008; see
[:material-note-text-outline: Shirts & Chodera 2008](shirts2008.md)) for
multi-window analyses, and by the Tiwary-Parrinello reweighting scheme
([:material-note-text-outline: Tiwary & Parrinello 2015](tiwary2015.md)) for
metadynamics trajectories.

Hifuku references WHAM as the historical baseline for free-energy estimation
from biased simulations. The conceptual framework is the same: combine
information from a biased simulation to reconstruct the unbiased distribution.
The practical difference is that WHAM requires multiple pre-planned umbrella
windows, while metadynamics + Tiwary-Parrinello reweighting works from a single
adaptive simulation whose bias evolves during the run.
