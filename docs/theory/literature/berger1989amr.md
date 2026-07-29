# Local adaptive mesh refinement for shock hydrodynamics

!!! info "Citation"
    - **Berger, M. J. & Colella, P. (1989).** Local adaptive mesh refinement for shock hydrodynamics. *Journal of Computational Physics*.
    - [:material-lock: DOI](https://doi.org/10.1016/0021-9991(89)90035-1)

## Relevance to Hifuku

The migration monitor `M = |grad V| + w |lap V|` refines the particle mesh where the error indicator is largest, the guiding principle of adaptive mesh refinement.
