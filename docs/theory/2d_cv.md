# 2D Collective Variable and Schema v7

## Motivation

The 1D collective variable (patristic embedding distance from a single
reference tree) is efficient but collapses all tree-space geometry into a
single scalar. Trees near each other in the 1D CV may differ topologically
in ways the scalar cannot resolve, and saddle points between distinct
likelihood modes are invisible.

The 2D CV replaces the single reference tree with three anchor trees
(r1, r2, r3), computing distances to each anchor and projecting the result
into a 2D barycentric chart. This allows the sampler to escape barriers that
the 1D CV cannot detect, and to resolve mixed-clade topologies that sit
between the anchors.

## Anchor trees and the CBS metric

Anchor trees are NJ trees (Saitou & Nei 1987; `saitou1987nj`) computed from
three gene alignments. The distance between any two trees is the clade branch
score (CBS), a variant of the branch-score metric of Kuhner & Felsenstein 1994
(`kuhner1994branch`): for each bipartition present in either tree, the metric
sums the squared difference of the two branch lengths (zero when the
bipartition is absent from one tree). The metric also reports a quality score
B_frac in [0,1] that flags saturation: a low B_frac means the two trees share
so few splits that the distance is unreliable. Anchor pairs with B_frac below
B_FRAC_THRESHOLD are rejected before any sampling begins.

## Triangle embedding and barycentric coordinates

Three pairwise CBS distances d12, d13, d23 define a triangle in the Euclidean
plane via classical multidimensional scaling (Cayley-Menger determinant). The
three anchor positions P1, P2, P3 span a 2D chart. Any query tree Q at CBS
distances s1, s2, s3 from the anchors is placed in this chart by linear
trilateration: solve for X in 2D such that |X - Pk|^2 = sk^2, then convert to
barycentric coordinates (lambda1, lambda2, lambda3) with lambda_k >= 0 and
sum = 1.

When the three distances are inconsistent (the query lies off the anchor
plane), the trilateration returns a complex solution; only the real part is
kept and the imaginary magnitude is stored as the out-of-plane residual z.
This residual is a measure-only diagnostic (planar fidelity); no code path
inside the sampling loop branches on it.

Triangle quality Q = lambda_min / lambda_max of the anchor-position covariance
quantifies how well-conditioned the 2D chart is. Q = 1 at equilateral, Q -> 0
at collinear. Anchor sets with Q below ANCHOR_Q_MIN are rejected.

## Kernel particle bias surface

The bias potential V(lambda1, lambda2) is a sum of compactly supported radial
basis functions centered at N_max particle positions in the barycentric chart:

    V(x) = sum_i a_i * W( ||x - c_i|| / h )

W is the SPH cubic B-spline kernel (Monaghan 1992; `monaghan1992sph`) with
support radius h. Particles are initialized from an unbiased probe walk at
each anchor and reclaim the flattest slot (minimum |Laplacian V|) on each
deposit, keeping N_max constant throughout the run.

## Well-tempered schedule

At each accepted step, a deposit of weight

    w_i = w * exp( -V(x, t) / delta_T )

is added, where delta_T = kT * (gamma - 1) is the well-tempered increment
(Barducci, Bussi & Parrinello 2008; `barducci2008welltempered`). As the
surface converges, deposit heights decay so that the accumulated bias
approaches -(gamma/(gamma-1)) * F(x) + const.

## Convergence gate

The W3/W4 gate evaluates the change in F between the penultimate and final
quarter of rounds at the accepted MCMC sample positions from the final quarter.
Each sample j is weighted by exp(v_now_j / kT) (Tiwary-Parrinello; `tiwary2015reweighting`);
the top 90% by cumulative weight are used. The run is considered converged
when max_j |F_W4(lambda_j) - F_W3(lambda_j)| < 2 nat.

## GDOP and planar fidelity

Geometric dilution of precision (GDOP; Parkinson & Spilker 1996;
`parkinson1996gdop`) measures the in-plane trilateration reliability at each
sampled position. It grows as the query moves away from the anchor triangle.
GDOP and the off-chart fraction (share of samples with any lambda_i < 0) are
computed offline from stored (lambda1, lambda2) coordinates and are not gated.

## Offline analysis

Two utilities in `analysis2d` operate on a completed `LikelihoodSurface`:

- `movie_frames(surface)` evaluates F = -(gamma/(gamma-1)) * V on a fixed
  (DEFAULT_MOVIE_N_GRID x DEFAULT_MOVIE_N_GRID) grid from each stored round
  snapshot, returning a masked array of shape (n_rounds+1, n_grid, n_grid).
  Cells with no kernel support (V == 0) are masked; no geometry masking is applied.

- `final_free_energy(surface)` computes a Tiwary-Parrinello reweighted
  Gaussian KDE estimate of F over all MCMC samples. The Gaussian KDE uses
  a standard isotropic kernel (distinct from the SPH W kernel used during
  sampling) with bandwidth set by Scott's rule on the weighted sample set.

## HDF5 schema v7

Output files written by `save_surface` use schema version 7 with
`field_type="2d"`. The layout:

```
/  attrs: schema_version=7, field_type="2d", metric, seed, n_genes, n_triplets
/namespace/taxon_names
/genes/{i}/  attrs: gene_label, alignment_path, alignment_sha256
            /nj_tree   (Newick string)
/anchor_graph/  anchor_distances (n_genes, n_genes)
                metric_quality   (n_genes, n_genes)
                global_positions (n_genes, 2)
                laman_edges      (3, 2)
/triplets/{j}/  attrs: gene_indices (3,)
               /samples/  lambda1, lambda2, z_residual, v_now,
                          logL, accepted, chain_id
               /bias_rounds/  positions (n_rounds+1, N_max, 2)
                              weights   (n_rounds+1, N_max)
                              h         (scalar attr)
```

The schema is multi-triplet from the start; Phase 7 always writes n_triplets=1.
A root `metric` attribute records which TreeMetric produced the anchor distances
(currently "cbs"). Schema v7 files are incompatible with the 1D schema v6
(`field_type="1d"`); use `load_field` for v6 files and `load_surface` for v7.

## References

- `saitou1987nj`: Saitou & Nei (1987). The neighbor-joining method.
- `kuhner1994branch`: Kuhner & Felsenstein (1994). Branch score distance.
- `monaghan1992sph`: Monaghan (1992). Smoothed particle hydrodynamics.
- `barducci2008welltempered`: Barducci, Bussi & Parrinello (2008). Well-tempered metadynamics.
- `tiwary2015reweighting`: Tiwary & Parrinello (2015). Time-independent free energy estimator.
- `parkinson1996gdop`: Parkinson & Spilker (1996). GPS Theory and Applications.
