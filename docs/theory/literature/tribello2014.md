# Review: PLUMED 2: New Feathers for an Old Bird

!!! info "Citation"
    - **Tribello, G. A., Bonomi, M., Branduardi, D., Camilloni, C., & Bussi, G. (2014).** PLUMED 2: new feathers for an old bird. *Computer Physics Communications*, **185**(2), 604–613.
    - [:material-lock: DOI](https://doi.org/10.1016/j.cpc.2013.09.018)

## Abstract

> PLUMED 2 is an open-source plugin for molecular dynamics engines that provides
> a wide array of collective variable definitions and enhanced sampling methods.
> Version 2 extends the original PLUMED with a modular C++ architecture,
> Python bindings, and support for additional MD codes. Enhanced sampling methods
> include well-tempered metadynamics, replica exchange, and adaptive bias force.

---

PLUMED 2 is the reference implementation of well-tempered metadynamics for
molecular dynamics simulations. It operates as a plugin to major MD engines
(GROMACS, NAMD, LAMMPS, CP2K), intercepting forces and adding bias-derived
contributions at each timestep. The paper documents the architecture, the
collective variable library, and the enhanced sampling methods available.

The metadynamics implementation in PLUMED 2 follows exactly the mathematical
framework of [Barducci et al. (2008)](barducci2008.md): Gaussian deposits with
heights attenuated by the accumulated bias, well-tempered parameter \( \Delta T \),
and FES estimator \( \tilde{F}(s) = -(T + \Delta T)/\Delta T \times V(s) \).
PLUMED 2 also defines the explicit relation \( \Delta T = k_B T (\gamma - 1) \)
between the bias factor \( \gamma \) and the well-tempered parameter, which is
the form used in [Section 4.1](../index.md#41-well-tempered-parameter) of the
theory document.

PLUMED 2's multiple-walker implementation follows [Raiteri et al. (2006)](raiteri2006.md):
a shared bias file is read and written by all walkers at each deposition step,
accumulating a sum of all contributions. This is the same approach used by
Hifuku's shared GPU bias grid.

Hifuku's metadynamics engine was designed in close correspondence with the
PLUMED 2 formalism, adapted from MD to MCMC: the MD timestep becomes the MCMC
step, the position in phase space becomes the tree \( T \), the potential energy
\( U(\mathbf{R}) \) becomes the negative log-likelihood \( -\log L(T) \), and
the force-based acceptance is replaced by the Metropolis-Hastings criterion
(see [Section 5](../index.md#5-metropolis-hastings-acceptance-in-the-biased-ensemble)).
The unit mapping is the primary change: Hifuku works in log-likelihood units
(\( kT = 1 \) nat), while PLUMED 2 works in energy units with \( k_B = 1 \)
kcal/mol by convention.
