# Smoothed particle hydrodynamics

!!! info "Citation"
    - **Monaghan, J. J. (1992).** Smoothed particle hydrodynamics. *Annual Review of Astronomy and Astrophysics*.
    - [:material-lock: DOI](https://doi.org/10.1146/annurev.aa.30.090192.002551)

## Relevance to Hifuku

The coverage bias is a smoothed-particle field,

$$V(x) = \sum_j w_j\, \phi\!\left(\frac{\lVert x - c_j \rVert}{h}\right),$$

a sum of compactly supported kernels centered at particle positions \( c_j \)
with support radius \( h \). This is the SPH summation interpolant of
Monaghan (1992), read as a field over the barycentric chart rather than over
physical space. The shape kernel \( \phi \) is a cubic B-spline: it is smooth,
has compact support, and falls to zero at the support radius, so each particle
influences only a local neighborhood and the field can be evaluated in constant
time with a spatial hash. The support radius \( h \) sets the resolution of the
bias, playing the role that the Gaussian width plays in grid-based metadynamics.

## Reasoning step: the kernel area integral

The scatter deposit adds a fixed total weight \( D \) to the particles and
distributes it as shares that sum to one, so \( \sum_j w_j \) is conserved
exactly. The field mass is proportional to it,
\( \int V\, dA = (\int \phi\, dA)\,\sum_j w_j \), and the constant of
proportionality is the area integral of the shape kernel. That integral fixes
how a conserved particle weight maps to a conserved field mass. For the cubic
shape kernel with \( \phi(0) = 1 \), in two dimensions,

$$\int \phi\, dA = 2\pi h^2 \int_0^1 \phi(q)\, q\, dq = \frac{7\pi h^2}{40}.$$

The radial reduction and the closed form are checked in
[`monaghan1992sph-kernel-integral.py`](../algebra/monaghan1992sph-kernel-integral.py).
