# Review: Global Optimization by Basin-Hopping and the Lowest Energy Structures of Lennard-Jones Clusters Containing up to 110 Atoms

!!! info "Citation"
    - **Wales, D. J. & Doye, J. P. K. (1997).** Global optimization by basin-hopping and the lowest energy structures of Lennard-Jones clusters containing up to 110 atoms. *The Journal of Physical Chemistry A*, **101**(28), 5111–5116.
    - [:material-lock: DOI](https://doi.org/10.1021/jp970984n)

## Abstract

> We describe a global optimization technique using "basin-hopping" in which the
> potential energy surface is transformed into a collection of interpenetrating
> staircases. This method has been designed to exploit the features that recent
> work suggests must be present in an energy landscape for efficient relaxation to
> the global minimum. The transformation associates any point in configuration
> space with the local minimum obtained by a geometry optimization started from
> that point, effectively removing transition state regions from the problem.
> However, unlike other methods based upon hypersurface deformation, this
> transformation does not change the global minimum. The lowest known structures
> are located for all Lennard-Jones clusters up to 110 atoms, including a number
> that have never been found before in unbiased searches.

---

Finding the lowest-energy configuration of an atomic cluster is a hard global
optimization problem: the potential energy surface (PES) has enormous numbers of
local minima separated by barriers, and a local search started at an arbitrary
point relaxes into the nearest minimum and stops.

Basin-hopping attacks this by transforming the surface rather than the search.
Each point \( \mathbf{X} \) is assigned the energy of the local minimum reached
from it by geometry optimization,

$$\tilde{E}(\mathbf{X}) = \min\{E(\mathbf{X})\}$$

which maps the rugged PES onto a set of flat plateaus, one per basin of
attraction. Barriers between basins vanish under this transformation, but the
global minimum is unchanged. The transformed surface \( \tilde{E} \) is then
explored by canonical Monte Carlo at a constant temperature: each step displaces
the coordinates at random, relaxes to the local minimum, and accepts or rejects
by the Metropolis criterion. The scheme is equivalent to the "Monte Carlo
minimization" of Li and Scheraga. On Lennard-Jones clusters it found every known
global minimum up to 110 atoms and three previously unknown ones.

## Relevance to Hifuku

The likelihood landscape over tree space is rugged in the same way as a molecular
PES: several high-likelihood topologies act as basins, separated by regions of
lower likelihood that a purely local tree search struggles to cross. Basin-
hopping is a classic strategy for landscapes of this shape, and it names the
family of methods, alongside Lévy-flight relocation and iterated local search,
that motivate goal-directed exploration over a single hill climb.

Hifuku shares the propose-then-keep-the-improvement pattern in a limited form:
the archive survey varies an elite and keeps the offspring when it improves its
niche, so each niche undergoes a local hill climb. The differences are the point.
Hifuku is a survey, not a global optimizer: it keeps the best tree in every niche
and maps the whole landscape rather than driving toward one global minimum, and
it neither transforms the likelihood surface nor runs a Metropolis acceptance
step (placement is a plain keep-if-better rule). Basin-hopping is therefore
context for the exploration stance, not a component of the current engine.
