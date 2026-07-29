# Splines minimizing rotation-invariant semi-norms in Sobolev spaces

!!! info "Citation"
    - **Duchon, J. (1977).** Splines minimizing rotation-invariant semi-norms in Sobolev spaces. *Constructive Theory of Functions of Several Variables (Springer)*.
    - [:material-lock: DOI](https://doi.org/10.1007/BFb0086566)

## Relevance to Hifuku

Duchon (1977) gives the variational foundation of the thin-plate spline: among all
functions that interpolate a set of scattered data points, the one that minimizes
the rotation-invariant bending seminorm

$$J[f] = \int\!\!\int \left(f_{xx}^2 + 2 f_{xy}^2 + f_{yy}^2\right) dx\, dy$$

is a sum of a low-order polynomial and radial basis functions \( r^2 \log r \)
centered at the data points. The seminorm measures bending energy and is
invariant under rotation and translation of the plane, so the interpolant does
not depend on how the chart is oriented.

Hifuku's coverage bias, \( V(x) = \sum_j w_j\, \phi(\lVert x - c_j \rVert / h) \),
is a scattered-data radial basis interpolant of the same form. The thin-plate
spline is the variational-optimal member of this family. Hifuku departs from it in
one deliberate way: it uses the compactly supported SPH kernel
([Monaghan 1992](monaghan1992sph.md)) in place of the global \( r^2 \log r \)
kernel, trading the exact bending-energy minimization for locality and constant
time evaluation. The support radius \( h \), scaled from the mean step size by the
`BIAS_MEMBRANE_TENSION` ratio, plays the role of the spline's smoothing length.

## Reasoning step: rotation invariance and the biharmonic minimizer

Two facts justify calling this a spline. First, the seminorm integrand is the
squared Frobenius norm of the Hessian of \( f \), and the Hessian transforms as a
tensor under rotation, so the integrand is rotation-invariant. Second, the
Euler-Lagrange condition of \( J[f] \) away from the data points is the biharmonic
equation \( \nabla^4 f = 0 \), and the radial function \( r^2 \log r \) satisfies
it: \( \nabla^2(r^2 \log r) = 4\log r + 4 \), whose Laplacian is zero. This is why
\( r^2 \log r \) is the thin-plate basis function. Both facts are checked in
[`duchon1977-wahba1990-thin-plate.py`](../algebra/duchon1977-wahba1990-thin-plate.py).
