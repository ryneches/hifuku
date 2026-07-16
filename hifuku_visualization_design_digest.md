# Hifuku, retargeted to likelihood-landscape visualization: design digest

## Scope and decision
We are retargeting Hifuku from a phylogenomic clustering method to a visualization tool:
a 2.5-D projection (rendered as a contour or color map) of gene likelihood surfaces
within a 2-D projection of tree space. A visualization carries a weaker correctness bar
than a clustering metric, so it lets us build and validate the metric, sampler, and
projector while deferring the still-unproven claim that ensemble distances carry real
discriminative power. The first implementation is Tier-1 only (see below). Tier-2 is
specified but deferred.

## Central reframe
The tree metric is locally reliable and globally unreliable: accurate for nearby trees,
saturating to a low ceiling as distance grows. This is not a defect to be fixed. It is
the operating assumption of manifold learning (Isomap, LLE, UMAP), which reconstruct
global structure only from a graph of short, trusted distances. The governing principle
follows: only trusted (short, sub-saturation) distances enter the layout, and global
structure emerges from the graph of trusted edges. Long distances are not merely
uninformative; they actively inject wrong constraints, so they are discarded rather than
down-weighted.

## The metric (the locus of both risk and innovation)
Diagnosis: CBS (branch score) is already the differentiable relaxation of RF, a
branch-length-weighted bipartition distance. Its weakness was never topology-blindness in
principle but weighting. Branch length and overall scale dominate it, which is why the
earlier cross-gene results tracked the 0.90 / 1.10 rate scalings rather than the
single-NNI topological differences.

Improvements, in increasing order of cost and effect:
1. Scale-normalize branch lengths before comparison. Removes the rate-scaling artifact
   directly.
2. Reweight toward internal, short splits. Terminal edges are always present and carry
   rate, not history.
3. Soft-split: replace each split's branch length with a smooth presence indicator,
   `sigma(l / epsilon)`, giving a differentiable soft RF. Epsilon trades topological
   sharpness against smoothness.

Approximation strategy: do not approximate the metric; sketch the split-vector. Hash the
existing clade-identity hashes into a fixed-width count-sketch (with a
Johnson-Lindenstrauss error bound). This composes with the FNV clade hash already in
place and turns every distance into a fixed-size dot product, which suits both the GPU and
the many pairwise evaluations the projector needs.

Contract (isolate it so the metric can be swapped without touching sampler or projector):
- Inputs: one or two trees expressed in the global taxon namespace.
- Outputs: distance, gradient with respect to the query tree's branch lengths, and a
  reliability value.
- Incremental protocol, to match the sampler's throughput: `init(tree, reference)` yields
  state; `propose(state, move)` yields `(delta_distance, delta_gradient,
  delta_reliability)`; `commit` or `reject` updates state. O(1) for branch moves, O(n)
  for NNI.
- Invariant: context-independence. `distance(T, R)` depends only on T and R in the global
  namespace, never on which gene or pair is calling. This is what makes anchor distances
  consistent across the whole construction.
- Success criterion for metric research: a better metric is one whose reliability holds to
  larger distances. This is measurable, and it replaces the vaguer goal of "more topology
  sensitivity."

## Anchors
Anchors are gene-derived, not a fixed spanning set. Genes may fall into groups with
divergent histories; an anchor set chosen for abstract coverage of tree space can leave a
whole group with no nearby anchor, forcing placement by extrapolation into the saturated
far field. Guaranteeing an anchor near every gene means, in the limit, one anchor per
gene.

Anchor trees are cheap and deliberately off-peak: neighbor-joining rather than UPGMA (NJ
avoids the ultrametric assumption, which is usually wrong for viral data). Off-peak
anchoring spreads ensemble mass across the coordinate, improving the dynamic range of the
plot, and avoids seating the sampler inside a likelihood basin. Input is alignments only;
Hifuku builds the NJ anchors itself.

## Coordinate construction
Build the anchor-tree distance matrix with the metric and keep only sub-saturation edges,
giving the trusted-edge graph. Rigidity is sparse: 2-D global rigidity needs on the order
of k edges for k anchors, not k-cubed, so do not build all triads and do not think in
triads for integration. The trusted-edge graph is the object of interest.

Connected components of that graph are the natural decomposition. Within a component,
trusted edges are dense enough for a faithful embedding (Isomap-style geodesics, or
stress-majorization MDS restricted to trusted edges); each gene's ensemble is then placed
into the component frame. Between components, fabricate nothing. "Cannot relate" is a
different statement from "far apart," and naive all-pairs MDS would invent the
between-component geometry from saturated distances and present it as authoritative.
Components are reported as distinct, with between-component distance left undefined rather
than large.

## Validation epistemics
There is no ground-truth scalar topological distance. Because every metric saturates, a
"known distance" to validate a chain or an embedding against does not exist; comparisons
between metrics rest on conceptual differences, not a gold standard. Validation therefore
targets generative structure rather than numeric distance:
- Partition recovery (categorical): do the connected components match the known groups of
  a simulation?
- Ordinal recovery (rank): within a component, do embedded distances rank-correlate with
  generative divergence (number of NNI or SPR operations, or coalescent depth)?

Neither test needs a scalar ground truth. As a bonus, the saturation threshold that
defines components is calibrated empirically as the generative separation at which
within-group ordinal recovery breaks down. That measurement sets the component-splitting
threshold used in Tier-1.

## Tier-1 implementation (first cut)
1. Build one NJ anchor tree per user-provided alignment, in the global namespace.
2. Compute the anchor-tree distance matrix with the metric (v0: scale-normalized CBS;
   soft-split kept as a v1 to A/B behind the contract).
3. Threshold at the saturation level to obtain connected components.
4. Within each component, embed the anchors from trusted edges and run the metadynamics
   sampler per gene to place its likelihood surface; render as a 2.5-D contour or color
   map.
5. Genes in the same component share a plot; components are shown separately.

## Tier-2 (specified, deferred; built only if components fragment into a foam)
Bridge gaps with chains of synthetic anchors, each consecutive step sub-saturation, so the
summed length is a geodesic along trusted hops. This certifies an upper bound on distance
and, more importantly, connectivity; it is a faithful distance only if the chain is
near-geodesic. Construct the chain by an alpha-sweep of NJ trees built on mixtures of the
two alignments (continuous, so step size is controllable, but liable to leave the
manifold), then snap each intermediate back onto the manifold of realizable trees
(grafting, or a short parsimony or likelihood relaxation). This is the string-method /
minimum-energy-path problem, and it reuses the existing sampler infrastructure. Bridge
only enough gaps to rigidify the group-level graph (order g, not g-squared). A gap that
admits no sub-saturation chain within budget is a substantive finding of genuine
divergence, not an artifact. Synthetic anchors are survey stakes for measuring tree-space
geometry, never claimed evolutionary intermediates.
