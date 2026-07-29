# Spline Models for Observational Data

!!! info "Citation"
    - **Wahba, G. (1990).** Spline Models for Observational Data. *Society for Industrial and Applied Mathematics*.
    - [:material-lock: DOI](https://doi.org/10.1137/1.9781611970128)

## Relevance to Hifuku

Wahba (1990) is the standard reference for smoothing splines. It develops the
interpolant of [Duchon (1977)](duchon1977.md) as an estimator, adds a smoothing
parameter that trades fidelity to the data against the bending seminorm, and gives
the reproducing-kernel view of the resulting radial basis functions. The smoothing
parameter sets the length scale over which the estimate is smooth.

This is the estimation-theoretic reading of Hifuku's coverage bias. The bias field
is a radial basis interpolant of the deposited weights, and its support radius
\( h \) is the smoothing length: small \( h \) resolves fine features and follows
the deposits closely, large \( h \) spreads each deposit over a wider region. In
Hifuku, \( h \) is set by the `BIAS_MEMBRANE_TENSION` ratio applied to the mean
MCMC step size, the same role the smoothing parameter plays in a spline. The
membrane picture in the constant's name is the first-order case of this theory:
the response of an elastic membrane to a point force is the Green's function
\( \log r \) of the Laplacian, the lowest-order member of the spline family whose
next order is the thin-plate \( r^2 \log r \).

## Reasoning step: the membrane Green's function

The first-order (membrane) smoother minimizes the Dirichlet energy
\( \int \lVert \nabla f \rVert^2 \), whose Euler-Lagrange condition away from the
data is Laplace's equation \( \nabla^2 f = 0 \). Its radial fundamental solution
is \( \log r \), which is the deflection of a tensioned membrane under a point
load and satisfies \( \nabla^2(\log r) = 0 \) for \( r > 0 \). This membrane
Green's function, and the thin-plate \( r^2 \log r \) that extends it, are checked
in
[`duchon1977-wahba1990-thin-plate.py`](../algebra/duchon1977-wahba1990-thin-plate.py).
