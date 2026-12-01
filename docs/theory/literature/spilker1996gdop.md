# Satellite Constellation and Geometric Dilution of Precision

!!! info "Citation"
    - **Spilker, J. J., Jr. (1996).** Satellite constellation and geometric dilution of precision. In B. W. Parkinson, J. J. Spilker Jr., P. Axelrad & P. Enge (Eds.), *Global Positioning System: Theory and Applications, Volume I* (Progress in Astronautics and Aeronautics, **163**), 177–208. American Institute of Aeronautics and Astronautics.
    - [:material-lock: DOI](https://doi.org/10.2514/5.9781600866388.0177.0208)

This chapter is cited for the definition of geometric dilution of precision,
which is standard in satellite navigation. The derivation below is Hifuku's own;
it makes no claim about the rest of the chapter or the book.

## Relevance to Hifuku

Geometric dilution of precision (GDOP) is a scalar from satellite navigation that
measures how strongly a position estimate is constrained by the geometry of the
range measurements, separate from the accuracy of the ranges themselves. A
receiver that sees its satellites clustered in one part of the sky is poorly
constrained across the line of sight, and GDOP is large; a well-spread
configuration gives a small GDOP.

Hifuku places a query tree by trilateration from its three anchor distances
(see [Section 4.3](../index.md#43-locating-a-tree-on-the-chart) of the theory
overview). The
same geometric weakness applies: when the query sees the three anchors at a poor
spread of angles, its in-plane position is weakly constrained. Hifuku reports
GDOP as the in-plane companion to the out-of-plane residual \( z \). Both are
measure-only diagnostics, computed offline from the stored coordinates. No
decision in the sampling loop reads either.

## The dilution factor for three anchors

With unit line-of-sight vectors \( u_i = (X - P_i)/\lVert X - P_i \rVert \)
stacked as the rows of \( H \) (shape \( 3 \times 2 \)),

$$\mathrm{GDOP} = \sqrt{\operatorname{trace}\big((H^\top H)^{-1}\big)}.$$

For the \( 2 \times 2 \) normal matrix \( H^\top H \) with diagonal entries
\( a, c \) and off-diagonal \( b \), the quantity under the square root is
\( (a + c)/(ac - b^2) \), which is exactly the determinant and cofactor
computation in the code. At the centroid of an equilateral anchor triangle the
three lines of sight are \( 120^\circ \) apart, so \( H^\top H = \tfrac{3}{2} I \)
and \( \mathrm{GDOP} = 2/\sqrt{3} \approx 1.155 \). The value grows without
bound as the query leaves the triangle and the lines of sight become
near-parallel. The trace identity and the centroid value are derived in
[`spilker1996gdop-dilution.py`](../algebra/spilker1996gdop-dilution.py); that
the centroid is a local minimum, and that GDOP grows outside the triangle, are
checked there numerically, by random perturbations of the query point, not
proved.
