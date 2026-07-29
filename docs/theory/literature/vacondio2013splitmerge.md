# Variable resolution for SPH: a dynamic particle coalescing and splitting scheme

!!! info "Citation"
    - **Vacondio, R., Rogers, B. D., Stansby, P. K., Mignosa, P. & Feldman, J. (2013).** Variable resolution for SPH: a dynamic particle coalescing and splitting scheme. *Computer Methods in Applied Mechanics and Engineering*.
    - [:material-lock: DOI](https://doi.org/10.1016/j.cma.2012.12.014)

## Relevance to Hifuku

Field-preserving migration keeps the particle count fixed by merging and
splitting particles as the walkers move. Vacondio et al. (2013) give a
variable-resolution SPH scheme whose merge and split are constructed to conserve
the field's low-order moments. Hifuku uses the same construction: a merge
replaces two particles by one, and a split replaces one by two, in each case
chosen so that the total weight and the weighted center of mass are unchanged.
Conserving these two moments preserves the coverage field through a migration,
so the bias a walker feels does not jump when particles are reorganized and the
migration is invisible to the sampling.

## Reasoning step: which moments the merge and split conserve

The field is \( V(x) = \sum_j w_j\, \phi(\lVert x - c_j \rVert / h) \). Its
zeroth and first moments are

$$\int V\, dA = \Big(\!\int \phi\, dA\Big) \sum_j w_j, \qquad
  \int x\, V\, dA = \Big(\!\int \phi\, dA\Big) \sum_j w_j c_j,$$

where the first-moment identity uses the radial symmetry of the kernel, so its
own first moment \( \int u\, \phi(u)\, dA \) vanishes. A merge of particles
\( a \) and \( b \) into one particle of weight \( w_a + w_b \) at their weighted
mean position, and a symmetric split of one particle into two, both leave
\( \sum_j w_j \) and \( \sum_j w_j c_j \) unchanged. The kernel second moment
\( \int \lVert u \rVert^2 \phi\, dA = 31\pi h^4 / 1120 \) sets the size of the
residual in the moments a merge does not conserve.

The moment identities, the vanishing first moment, the second moment, and the
particle-level conservation checks are in
[`vacondio2013splitmerge-moment-conservation.py`](../algebra/vacondio2013splitmerge-moment-conservation.py).
