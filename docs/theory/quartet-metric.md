# The Quartet Metric

Hifuku uses a distance between trees in two places. During a survey, it
places each walker on a chart: the walker's distances to the chart's three
anchor trees fix its position, and the position decides which niche of the
archive the walker competes for. The distance therefore decides which trees
compete with each other. After a survey, the distances between stored trees
feed ordination and the measures of a mapping. Hifuku offers two distances.
The quartet Jensen-Shannon metric, described here, is the default, and the
[branch-score metric](branch-score-metric.md) is the other.

For each set of four taxa, the quartet metric gives each tree a probability
distribution over the three unrooted topologies of those taxa. The tree's own
topology gets a probability that rises from 1/3 toward 1 as the internal path
separating its two pairs grows longer, relative to the mean length of the
tree's four-taxon subtrees; the other two topologies share the rest. The
squared distance between two trees is the Jensen-Shannon divergence between
their distributions, averaged over a sample of quartets. The distributions
come from the tree alone, its topology and its edge lengths, and not from the
alignment. The alignment enters a survey only through the likelihood, which
decides which trees the archive keeps (Section 2.3).

Sections 1 to 6 describe what the distance measures and how it relates to
other distances between trees; Sections 7 to 9 give its error and its
implementation. Each relation on this page is derived in a SymPy script in
`docs/theory/algebra/`, listed at the end. The measurements behind the design
choices, and a survey of the *Nucleocytoviricota* core genes with each metric,
are in the study [`quartet-metric`](../studies/quartet-metric/README.md).

## Computing the distance

### Assembled from published distances

Start from the quartet distance of Estabrook, McMorris and Meacham (1985),
taken as a fraction of a sample of quartets: each quartet adds one when the
two trees resolve it differently and zero when they agree. Make two
replacements. First, replace each tree's resolution of a quartet by a
distribution over the three types: the distribution that the multispecies
coalescent gives an unrooted quartet (Allman, Degnan and Rhodes 2010),
evaluated at the quartet's central length taken as a fraction of the tree's
mean total quartet length and multiplied by the scale constant of the
framework. That scaled length is read as if it were a length in coalescent
units, which it is not (Section 4). Second, replace the one-or-zero of each
quartet by the Jensen-Shannon divergence in bits (Lin 1991) between the two
trees' distributions, which is one or zero when both trees are certain. The
mean over the sample is the squared shape distance. To count a difference of
rate, mix in the squared Hellinger distance between two exponential
distributions whose means are the two trees' mean total quartet lengths,
with the rate weight.

### Computed from the trees

**Inputs.** Two unrooted trees with branch lengths; the scale constant of the
framework, which every gene of the framework shares; the rate weight, between
0 and 1 and 0 by default; and a sample of quartets, each a set of four taxa
that both trees hold. On a chart the sample is fixed for the gene. Otherwise
it is drawn from the taxa that the two trees share: the first `QUARTET_N`
quartets of a random order that depends only on that taxon set, or every
quartet when there are fewer.

**Construction.**

1. In each tree, for each quartet of the sample, find the subtree that joins
   its four taxa. The subtree has one central path, which separates the four
   taxa into two pairs, and that pairing is the type of the quartet in the
   tree. The total branch length on the central path is the central length of
   the quartet, and the total on the four paths from the central path to the
   taxa is its pendant length.
2. For each tree, compute its mean total quartet length: the central length
   plus the pendant length, averaged over the quartets of the sample.
3. For each quartet, compute its scaled length: its central length as a
   fraction of the mean total quartet length of its tree, times the scale
   constant. The scaled length reads the central length in units of the
   tree's own size.
4. Give each quartet a distribution over its three types. The type that the
   tree has gets a probability of one third when the scaled length is zero,
   rising toward one as the scaled length grows; its shortfall from one
   shrinks exponentially with the scaled length (Section 2.3 gives the exact
   form). The other two types share the rest equally.
5. For each quartet, compare the distributions of the two trees with the
   Jensen-Shannon divergence in bits: average the two distributions, and take
   the mean, over the two trees, of the Kullback-Leibler divergence of each
   tree's distribution from that average.
6. Average the divergences over the sample. The mean is the squared shape
   distance.
7. Compute the rate term from the mean total quartet lengths of the two trees:
   one minus the ratio of their geometric mean to their arithmetic mean.
8. Add the squared shape distance, weighted by one minus the rate weight, to
   the rate term, weighted by the rate weight. The sum is the squared
   distance.

**Result.** The distance, which is the square root of the squared distance.
With it the metric returns the quality of the pair: one minus the squared
shape distance divided by its expected value for two trees of unrelated
topology, kept between 0 and 1 (Section 7.1). An empty sample gives no
distance.

## 1. From quartet counts to quartet distributions

Quartets are the smallest sets of taxa that carry information about branching
order. Three taxa have only one unrooted tree, but an unrooted tree restricted
to four taxa $\{a, b, c, d\}$ has one of three resolved topologies, which this
page calls the types of the quartet: $ab|cd$, $ac|bd$ and $ad|bc$, each named
by the pair that the internal edge separates from the other pair. A binary
tree is determined by the types of its quartets. Estabrook, McMorris and
Meacham (1985) used this to compare two trees: their quartet distance counts
the quartets that the two trees resolve differently.

That count treats every quartet as all or nothing. A quartet that rests on an
internal branch of almost zero length, which is nearly a polytomy, counts as
much as one that rests on a long path. So when a nearest-neighbor interchange
moves a short edge, the count jumps, although the two trees differ by very
little.

The quartet metric gives each quartet a distribution over its three types in
place of a single type, so that a quartet on a short internal path counts for
little. The figure follows one quartet through one interchange.

!!! figure "One quartet through one interchange"

    ![Three panels: an eight-taxon tree and its neighbor across one interchange, with one quartet's central path colored in each; the curve of f(x) above the Fisher information, which peaks at x*; and one octant of a sphere seen from outside, with its three axes meeting at the origin behind it and three arcs on its surface from the star tree at its centroid to the three quartet types, along which the distribution moves in from one corner and out toward another during the interchange](figures/quartet-metric-concept.png){ loading=lazy }

    (a) An eight-taxon tree (left) and its neighbor across a nearest-neighbor
    interchange (right), which swaps $b$ and the cherry $(c, d)$ across the
    blue edge. The quartet $\{a, b, c, e\}$ has type $ab|ce$ in the tree and
    $ac|be$ in the neighbor. Colored edges form its central path, of length
    $c_q$, and dark gray edges its pendant paths. The metric reads $c_q$ as the
    scaled length $x = k_F\, c_q / s_T$, with $s_T$ the mean length of the
    tree's four-taxon subtrees and $k_F$ a constant (Sections 2.2 and 5); $s_T$
    changes slightly with the topology, so $x$ differs between the two trees.
    (b) Top: $f(x)$, the probability that the distribution gives the tree's
    own type. Bottom: the Fisher information with respect to $\ln x$, the
    squared speed of the distribution along its arc in (c) per relative change
    of $c_q$. It is largest at $x^*$, where Section 5 places an anchor quartet
    of mean central length. (c) Each distribution $p$ over the three types as
    the point $\sqrt{p}$ on the unit sphere, seen from outside, with the
    origin and axes dotted behind the surface. The three certain distributions
    are orthogonal unit vectors, so all distributions fill one octant, and the
    uniform distribution of the star tree is its centroid. The distributions
    that $f$ gives lie on three great-circle arcs from the star to the corners
    (ticks of $x$ on the unused arc), which meet at the star as the three
    resolutions of a quartet do. In the interchange, the distribution moves
    in to the star as the edge shrinks, and out along the arc of $ac|be$ as
    the edge grows in the new topology. The divergence compares the two end
    points directly (dashed great circle), not along the path; to first order it is proportional to
    the squared angle on this sphere. Drawn by
    `studies/quartet-metric/draw_concept.py`.

Three properties follow from this construction, and Section 3 states them
exactly. The distance changes continuously through an interchange, as panel
(c) shows. In the limit where every quartet is resolved with certainty, the
distance reduces to the quartet distance of Estabrook and colleagues. And if
every edge of a tree is multiplied by one factor, the shape distance between
the two trees is zero, because each length is read relative to its own tree.

## 2. Definition

### 2.1 Central and pendant lengths

In a tree $T$, the paths that join the four taxa of a quartet
$q = \{a, b, c, d\}$ form a subtree, the quartet tree of $q$, with one central
path and four pendant paths. When the type is $ab|cd$, the central path runs
from the point where the paths from $a$ and $b$ meet to the point where the
paths from $c$ and $d$ meet. The central length $c_q$ is the total length of
the edges of $T$ on the central path, and the pendant length $p_q$ is the
total length of the edges on the four pendant paths. A quartet with $c_q = 0$
is unresolved. The definitions below need no special case for it: it gets the
uniform distribution.

### 2.2 The scaled length

An internal branch of 0.01 substitutions per site is long in a slowly evolving
gene and short in a fast one. The metric therefore reads each central length
relative to the lengths of its own tree:

$$
x_q = k_F \, \frac{c_q}{s_T}, \qquad
s_T = \frac{1}{N} \sum_{q \in Q} (c_q + p_q),
$$

with $Q$ the sample of $N$ quartets and $s_T$ the mean total quartet length of
$T$ over the sample. Since $x_q$ is a ratio of two lengths of one tree,
multiplying every edge of $T$ by one factor changes no $x_q$, and so changes
no shape distance from $T$ (the rate term of Section 2.6 does see it). When
the internal edges shrink toward zero,
each $x_q$ goes to 0 and the tree moves continuously to the star tree. The
constant $k_F$ belongs to the framework $F$ and is the same for all of its
genes (Section 5). Every engine computes $s_T$ again, exactly, at every
evaluation.

### 2.3 The resolution mapping

Each tree gives each quartet a distribution over its three types. The tree's
own type gets probability $f(x_q)$, and the two other types share the
remainder equally:

$$
\pi_T(q)[\tau_q] = f(x_q), \qquad
\pi_T(q)[\text{each other type}] = \frac{1 - f(x_q)}{2}, \qquad
f(x) = 1 - \tfrac{2}{3} e^{-x},
$$

with $\tau_q$ the type of $q$ in $T$. Since $f(0) = 1/3$, an unresolved
quartet has the uniform distribution, and as $x$ grows, $f$ rises strictly
to 1. Section 4 gives the origin of this form and what the distribution does
and does not mean.

Every input of $\pi_T(q)$ is a property of the tree: the type $\tau_q$ comes
from its topology, and $c_q$, $p_q$ and so $x_q$ come from its edge lengths.
The alignment acts on the metric in one way only: through the likelihood, it
decides which trees the walk keeps, and so which edge lengths the metric
reads.

The trees themselves come from two sources. Before a survey, a
neighbor-joining tree is built from each alignment once; three of them are
the anchors, which fix the chart, and the anchors and the gene's own tree seed
the archive. Every later tree is a candidate made by the walk: a move applied
to a copy of the elite of a niche chosen at random. The figure shows this
loop and the two uses of each candidate.

!!! figure "Where the trees and their quartet distributions come from"

    ![Two panels. Top: a flow diagram in two dashed regions. In the setup region, run once before the survey, the alignments feed the neighbor-joining trees, which give the seeds that fill the archive. In the refinement cycle region, run at every step, a candidate tree feeds two lanes, the log-likelihood from the alignment, which decides whether the archive keeps it, and the quartet columns, scaled lengths, distributions and distances to the anchors, computed from the tree alone, which set its niche; a loop returns from the archive to the next candidate. Bottom: on log axes, the standard deviation of a coordinate against the number of sampled quartets for 12, 20, 49 and 200 taxa, with the points where each curve meets an example cell side, and a vertical line at the cap QUARTET_N](figures/quartet-metric-provenance.png){ loading=lazy }

    (a) The setup (shaded) runs once, before the survey: a neighbor-joining
    tree is built from each alignment, three of them are the anchors, which
    fix the chart, and the anchors and the gene's own tree fill the archive.
    The refinement cycle (dashed outline) runs at every step: choose a niche
    at random and move a copy of its elite, which gives a candidate $T$. In
    the upper lane, the peel computes the log-likelihood $\ell(T)$ from the
    alignment, which decides whether $T$ becomes the elite of its niche. In the lower lane, the quartet columns,
    the scaled lengths, the distributions and the distances to the anchors
    are computed from $T$ alone, and the distances set the chart position
    and so the niche. (b) The standard deviation of a barycentric coordinate
    from $N$ of the $Q = \binom{m}{4}$ quartets of $m$ taxa, per unit of its spread $\sigma$
    over all quartets: $\sqrt{(Q - N)/(N (Q - 1))}$ (Section 7.3). It falls
    as $1/\sqrt{N}$ and reaches zero at $N = Q$, where the sample is every
    quartet. The points mark $N_g$, where each curve meets the cell side; the
    ratio $h / \sigma = 0.015$ drawn is an example, not a property of a
    dataset. Once $Q$ is large, $N_g$ hardly depends on $m$: here it is 445,
    2,318, 4,353 and 4,444 quartets for 12, 20, 49 and 200 taxa, near
    $(\sigma / h)^2 = 4{,}444$. `QUARTET_N` is the pilot on which $\sigma$ is
    estimated, and the cap on $N_g$. Drawn by
    `studies/quartet-metric/draw_provenance.py`.

### 2.4 The quartet as a unit vector

The distribution of a quartet has a geometric picture, and the rest of this
page uses it. Take the square root of each of the three probabilities, and
read the result as a vector in three dimensions:

$$
\psi_T(q) = \Big(\sqrt{\pi_T(q)[t]}\,\Big)_{t = 1, 2, 3}, \qquad
\lVert \psi_T(q) \rVert^2 = \sum_t \pi_T(q)[t] = 1.
$$

Every such vector has unit length, because the probabilities sum to 1. The
certain distribution of each type is one of the three coordinate axes, so the
three types are mutually orthogonal, and every distribution lies on the
octant of the unit sphere between the axes (panel (c) of the figure).

Three features of the picture carry the later sections. First, the unresolved
quartet, with the uniform distribution, is the centroid of the octant,
$u = (1, 1, 1)/\sqrt{3}$. Second, the quartet of a tree lies on the
great-circle arc from $u$ to the axis of its type. As $x$ grows from 0, the
vector turns away from $u$ toward that axis, to the angle $\theta(x)$ with

$$
\cos\theta(x) = \frac{\sqrt{f(x)} + \sqrt{2\,(1 - f(x))}}{\sqrt{3}},
$$

which reaches $\arccos(1/\sqrt{3}) \approx 54.7°$ only at certainty. Third,
the dot product of the vectors of two distributions $p$ and $q$ is the cosine
of the angle $\varphi$ between them, $\sum_t \sqrt{p_t\, q_t} = \cos\varphi$.
This angle is an established distance between frequency distributions in
population genetics: Fisher introduced it in 1922 to study genetic drift, and
it has since been used as a genetic distance between populations. Wootters
(1981) showed that it measures how many distinguishable distributions lie
between the two.

### 2.5 The Jensen-Shannon divergence and the distance

The metric compares two distributions with the Jensen-Shannon divergence,
because it is symmetric and always finite. The more familiar Kullback-Leibler
divergence, the quantity behind the Akaike information criterion, is neither.
$D(P \,\|\, M) = \sum_i P_i \log_2 (P_i / M_i)$ measures the information
lost, in bits, when a distribution $M$ is used in place of $P$. It changes
when $P$ and $M$ change places, and it is infinite when $M$ gives zero
probability to an outcome that $P$ allows. Lin (1991) introduced a class of
divergences built on the Shannon entropy that stay finite without that
condition. The Jensen-Shannon divergence is the symmetric member of the class
with equal weights, so it avoids both problems. It is the mean divergence of
the two distributions from their average:

$$
\mathrm{JSD}(P, R) = \tfrac{1}{2} D(P \,\|\, M) + \tfrac{1}{2} D(R \,\|\, M),
\qquad M = \tfrac{1}{2}(P + R).
$$

In bits it lies in $[0, 1]$: it is 0 only when $P = R$, and 1 when the two
distributions have no outcome in common. On the sphere of Section 2.4 the
divergence is an angle in another form. For two nearby points at angle
$\varphi$ it is $\varphi^2 / 2$ in nats, and for two orthogonal points, which
share no outcome, it is 1 bit. The squared shape distance between two trees
on one fixed sample $Q$ is the mean divergence over the quartets:

$$
d^2_\text{shape}(T_1, T_2) = \frac{1}{N} \sum_{q \in Q}
\mathrm{JSD}\big(\pi_{T_1}(q), \pi_{T_2}(q)\big).
$$

!!! example "One quartet through one interchange"

    The quartet $\{a, b, c, e\}$ of the figure, with the tree as the one
    anchor of its framework, so that $k_F = 12.88$. In the tree, $c_q = 0.12$
    and $s_T = 0.825$, so $x = 12.88 \times 0.12 / 0.825 = 1.87$ and
    $f(x) = 0.898$. The distribution is $(0.898, 0.051, 0.051)$ over
    $(ab|ce, ac|be, ae|bc)$, and its point on the sphere is $36.1°$ from the
    star, of the $54.7°$ that certainty would reach. The neighbor has the same
    $c_q$ but a slightly longer $s_T = 0.842$, so $x = 1.84$, and its point is
    $35.7°$ from the star on the arc of $ac|be$. The two points are $61.0°$
    apart,
    and the divergence between them is $0.66$ bit. Two trees that resolved
    the quartet differently and with certainty would differ by 1 bit; this
    pair differs by two thirds of that, because neither tree is certain.

### 2.6 The rate term

The shape distance ignores the overall scale of each tree, so two trees that
differ only in rate have shape distance zero. When a difference of rate
should count, an optional term compares the scales:

$$
H^2 = 1 - \frac{2\sqrt{s_{T_1} s_{T_2}}}{s_{T_1} + s_{T_2}}, \qquad
d^2 = (1 - \rho)\, d^2_\text{shape} + \rho\, H^2 .
$$

In words: the rate term is 0 when the two trees have one scale, and it
approaches 1 as one scale grows large against the other; $\rho$ sets how much
of the squared distance it carries. $H^2$ is the squared Hellinger distance
between two exponential distributions with means $s_{T_1}$ and $s_{T_2}$;
the distance takes its name from an
integral that Hellinger (1909) introduced. $H^2$ depends only on the ratio of
the two scales and is at most 1. It also embeds in a Hilbert space, so the
mixture keeps the properties of Section 3. Hifuku's branch lengths are
substitutions per site, so $s_T$ is already a rate per site and is not divided
by the alignment length. The user sets $\rho$, with default 0
(`QUARTET_RHO`). The two terms have different scales, so $\rho$ is not the
share of importance given to the rate.

### 2.7 Declared choices and derived results

The construction makes some choices that no theorem fixes, and the rest of
the page derives consequences from them. The table separates the two.

| Declared choice | Section | Derived result | Section |
|---|---|---|---|
| The form of $f$, motivated by two models | 2.3, 4 | $f(0) = 1/3$, and $f$ rises strictly to 1 | 2.3 |
| The denominator $s_T$ | 2.2 | No shape distance changes under a global rescaling | 2.2 |
| The Jensen-Shannon divergence | 2.5 | A pseudometric that embeds in a Hilbert space | 3.1, 3.2 |
| The rate term and $\rho$ | 2.6 | The quartet distance as a limit, and continuity | 3.3 |
| $x^*$ as the target, and the geometric mean in $r_F$ | 5 | The value of $x^*$, the point of fastest turning | 5 |
| $\delta$, the offset $b = 0$, and $\varepsilon$ | 7.1, 7.3 | The kernel $B$, the floor $q_\text{min}$, and $N_g$ | 7.1, 7.3 |

## 3. Properties

### 3.1 A pseudometric on trees

A pseudometric obeys the axioms of a metric (non-negativity, symmetry and the
triangle inequality) with one exception: it can give distance zero to two
distinct objects. It is then a metric on the classes of objects that it
cannot separate.

The quartet metric is a pseudometric on trees, on every sample including the
exhaustive one. Its classes are the sets of trees that give every quartet of
the sample the same distribution: the same $x_q$, and the same type wherever
$x_q > 0$ (at $x_q = 0$ the distribution is uniform whatever the type). Two
distinct trees can share a class for two reasons, one built into the
construction and one from sampling, and the two differ greatly in how often
they matter.

The first reason is by design, and it determines what a chart can tell
apart. Every central path consists of internal edges, so the leaf edges enter
the distance only through $s_T$, and the internal edges enter only relative
to $s_T$. The chart thus places trees by their topology and their relative
internal lengths, and selection within a niche chooses among the leaf-edge
lengths: trees at distance zero share a position and so a niche, and the
archive keeps the one with the highest likelihood.

More exactly, the leaf edges enter $s_T$ through their weighted total
$\sum_i (n_i / N)\, l_i$, with $n_i$ the number of sampled quartets that
contain leaf $i$; on the exhaustive sample every leaf has the same weight.
The figure below shows the two ways in which two trees of one topology have
distance zero. In the first, length moves among the leaf edges and their
weighted total is kept ($T'$). In the second, the internal edges are
multiplied by one factor $\lambda$, and the leaf edges change so that $s_T$
is also multiplied by $\lambda$ ($T''$). A binary tree on $n$ taxa has
$2n - 3$ edge lengths, and on the exhaustive sample the shape distance sees
$n - 3$ independent combinations of them, so around every tree there is a
family of dimension $n$ of trees at distance zero from it. Two trees drawn
independently from a continuous distribution fall in one family with
probability zero. The rate term separates $T''$ from $T$, because their
$s_T$ differ, but it does not separate $T'$.

!!! figure "Three trees at shape distance zero"

    ![Three six-taxon trees of one topology drawn side by side, with internal edges in blue and leaf edges in gray: the reference tree, a tree whose leaf lengths are rearranged with the same total, and a tree whose internal edges are longer by half and whose leaf edges are all longer by one amount](figures/quartet-metric-zero-distance.png){ loading=lazy }

    $T$, a six-taxon tree; $T'$, the leaf edges of $T$ with their lengths
    moved among the leaves and their total kept; and $T''$, the internal edges
    of $T$ multiplied by 1.5 and every leaf edge lengthened by the one amount
    that also multiplies $s_T$ by 1.5. The distance reads the internal edges
    (blue) through the scaled lengths $x_q = k_F\, c_q / s_T$, and the leaf
    edges (gray) only through $s_T$. On every quartet of the six taxa, the
    shape distance of $T'$ and of $T''$ from $T$ is zero to rounding, as
    computed by `hifuku.metric`. Only the rate term $H^2$ separates $T''$.
    Drawn by `studies/quartet-metric/draw_zero_distance.py`.

The second reason, sampling, almost never hides an interchange completely,
although it can miss the change of type. A nearest-neighbor interchange
across an internal edge whose four subtrees hold $a$, $b$, $c$ and $e$ taxa
changes the type of the $K = abce$ quartets that take one taxon from each
subtree. A uniform sample of $N$ of the $Q$ quartets misses all of them with
probability at most $(1 - K/Q)^N$. The smallest interchange, with three
subtrees of one taxon, has $K = m - 3$ among $m$ taxa. In the `ncldv_markers`
example each gene has 49 taxa, so $Q = 211{,}876$. The placement samples, of
6,088 to 12,518 quartets, miss every changed type of the smallest interchange
with probability 0.27 to 0.066; a sample of `QUARTET_N` = 16,384 quartets
misses them with probability 0.029.

A missed change of type does not leave the distance at zero, because the
interchange also changes central lengths. The interchanged edge separates
some quartets two and two before the interchange but not after, or after but
not before, so it moves onto or off the central path of each of those
quartets, and of no other quartet. The figure below shows one quartet of each
of the three groups. The smallest interchange has $(m - 3)(m - 4)$ quartets
of the last two groups, $m - 4$ times as many as the changed types. With all
edge lengths held, a sample of the example's size misses all three groups
with probability below $10^{-26}$. What a sample can do is see the
interchange of a short edge as a change of length only. The distance it
reports then goes to zero with the length of that edge, as the distance on
the exhaustive sample does.

!!! figure "The quartets that one interchange changes"

    ![A seven-taxon tree and its neighbor across one interchange, with the interchanged edge colored and the four subtrees around it labeled A, B, C and E; below, three pairs of quartet trees, before and after, for a quartet whose type changes, a quartet whose central path loses the edge and a quartet whose central path gains it](figures/quartet-metric-interchange.png){ loading=lazy }

    Top: a seven-taxon tree and its neighbor across the interchange that
    swaps the subtrees $B$ and $C$ across the colored edge, so that the split
    of the edge changes from $AB|CE$ to $AC|BE$. All edge lengths are kept.
    Bottom: one quartet of each group, before and after, with the central path
    colored when it holds the interchanged edge. A quartet with one taxon from
    each subtree changes its type and keeps its central length; there are
    $|A|\,|B|\,|C|\,|E| = 8$ of them, the product $abce$ of the text. A quartet
    that the edge divides two and two before the interchange only keeps its
    type and its central path loses the edge; a quartet divided two and two
    after only gains it. The other 9 of the 35 quartets keep their type and
    their central length. Every type and length is read from the trees by
    `hifuku.metric`. Drawn by `studies/quartet-metric/draw_interchange.py`.

### 3.2 Embedding in Euclidean space

A chart places a tree by projecting it onto the plane of three anchors. For
that, the distances among the tree and the anchors must be the distances
between points in a Euclidean space, and the quartet metric meets this
requirement. Endres and Schindelin (2003) proved that the square root of the
Jensen-Shannon divergence obeys the triangle inequality, so it is a metric,
and Fuglede and Topsøe (2004) showed that it embeds isometrically in a Hilbert
space. On a fixed sample, each tree gives one point of that space for each
quartet, and $d_\text{shape}$ is, up to the factor $1/\sqrt{N}$, the
Euclidean norm of the difference of the two lists of points. So
$d_\text{shape}$ also embeds in a Hilbert space, and so does its mixture with
the rate term. Any finite set of trees compared on one sample is then exactly
a set of points in a Euclidean space, with the trees of one class at one
point.

The sphere of Section 2.4 shows what such a point is made of. A tree on a
fixed sample is a list of $N$ unit vectors, one on the octant of each
sampled quartet, and two trees are compared entry by entry.

A walker and the three anchors of a chart are four points, and four points
need three dimensions. The chart shows the projection of the walker onto the
plane of the anchors and reports the height above that plane as the
out-of-plane residual, in the way that a principal component plot reports the
variance that its two axes leave out. Unlike a principal component plot, a
chart does not choose its plane to hold the most variance: the anchors fix
it. The theory overview describes the residual and its use
([Section 4.4](index.md#44-distance-from-the-chart-plane-the-out-of-plane-residual)).

### 3.3 Limits and continuity

In one limit the quartet metric reduces to the quartet distance of Estabrook
and colleagues; in the other, every tree goes to the star tree; between the
two, the distance is continuous.

When every scaled length $x_q$ is large, each tree is in effect certain of
every quartet, and on the sphere every point sits at a corner of its octant.
A quartet that the two trees resolve alike puts both points at one corner and
contributes 0. A quartet that they resolve differently puts them at two
orthogonal corners and contributes 1 bit, the divergence between two
distributions with no outcome in common. The squared shape
distance becomes the share of sampled quartets that the two trees resolve
differently:

$$
\lim_{\text{all } x_q \to \infty} d^2_\text{shape}(T_1, T_2)
= \frac{1}{N} \, \#\{q \in Q : \tau_{q}(T_1) \ne \tau_{q}(T_2)\}.
$$

On the exhaustive sample of two binary trees, this is the quartet distance of
Estabrook and colleagues divided by the number of quartets. The limit is
formal. No tree reaches it by its shape alone: the mean of $c_q / s_T$ over
the sample is below 1, so the mean $x_q$ is below $k_F$. The limit is
approached as $k_F$ grows, and it shows what the distance measures at its
extreme.

At the other extreme, when every internal edge of a tree goes to zero, each
of its quartets goes to the uniform distribution, every point goes to the
centroid of its octant, and the tree goes to the star tree. Between the two,
the distance is continuous in every edge length, also when a central length
passes through zero at an interchange: the point of a quartet whose type
changes runs down one arc to the centroid and out along another, as panel (c)
of the figure shows.

## 4. The meaning of the quartet distribution

The distribution $\pi_T(q)$ looks like a probability, and its form $f$ is a
probability in two familiar models: the multispecies coalescent, and a simple
model of substitution. In Hifuku it is neither. It is a constructed
representation of how firmly $T$ resolves $q$ relative to its own scale, and
the two models motivate its form.

The form of $f$ comes from the study of incomplete lineage sorting. Pamilo
and Nei (1988) studied how often a gene tree differs from the species tree
when ancestral lineages fail to coalesce within a short internal branch of
the species tree. For three species and an internal branch of length $T$ in
units of $2N$ generations, the gene tree matches the species tree with
probability $1 - \tfrac{2}{3} e^{-T}$, and has each of the two other
topologies with probability $\tfrac{1}{3} e^{-T}$. Allman, Degnan and Rhodes
(2010), who studied which features of a species tree the distribution of
unrooted gene trees can recover, use the unrooted form for quartets: for a
quartet whose internal branch has length $x$ in coalescent units, the
unrooted gene tree has the species tree's type with probability
$1 - \tfrac{2}{3} e^{-x}$, and an unresolved species quartet gives each type
probability $\tfrac{1}{3}$. Sayyari and Mirarab (2016) used the same relation
in ASTRAL to compute, for each branch of a species tree, a local posterior
probability and a length in coalescent units from the frequencies of the
three quartet types in a set of gene trees. Their length is the total length
between the two internal nodes of the quartet, the same path as the central
path of Section 2.1.

The same form also follows from substitution, under one idealization. In the
model of Jukes and Cantor (1969), every state changes to every other at one
rate. Read $x$ as the expected number of substitutions on the central path,
summed over the sites of an alignment. Then no substitution falls on that path
with probability $e^{-x}$. Assume that the alignment identifies the tree's
type when at least one substitution falls on the path, and that the three
types are equally probable when none does. Then the tree's type has
probability $(1 - e^{-x}) + e^{-x}/3 = f(x)$. The assumption ignores
substitutions on the central path that later changes hide, and parallel
changes that mimic a wrong type. The derivation follows the presentation of
substitution models as continuous-time Markov chains by Tavaré (1986).

Hifuku's $x_q$ is a ratio of lengths within one tree, not a length in
coalescent units or a count of substitutions. So
$\pi_T(q)$ is not a probability that the quartet is correct, a measure of
support, or a frequency of gene trees. What the
metric needs from $f$ holds for every $x \ge 0$: $f(0) = 1/3$, $f$ rises
strictly to 1, and the three entries sum to 1.

## 5. Calibration across genes

Dividing by $s_T$ removes the overall rate of each tree, but genes also
differ in the share of their length that lies on internal paths. One
constant $k_F$, the same for every gene of a framework, puts the anchor trees
of all genes in the part of $f$ where a change of length moves the
distribution most:

$$
k_F = x^* \, r_F, \qquad
r_F = \Big( \prod_{A} \frac{s_A}{\bar c_A} \Big)^{1/|A|},
$$

with $r_F$ the geometric mean, over the anchor tree $A$ of every gene of the
framework $F$, each on its own sample, of the ratio of its mean total quartet
length $s_A$ to its mean central length $\bar c_A$.

That part of $f$ is found with the Fisher information, known from maximum
likelihood, where its inverse gives the asymptotic variance of an estimate.
It measures how far a small change of a parameter moves a distribution, in
the sense of the Kullback-Leibler divergence. Taken with
respect to $\ln x$, it measures the effect of a relative change of length.
$x^* = 1.7737\ldots$ (`hifuku.precision.QUARTET_X_STAR`) is the value of $x$
at which this information is largest (panel (b) of the figure): the positive
root of $(x - 2) e^x + 4/3 = 0$, which is $2 + W_0(-4 / (3 e^2))$, with $W_0$
the principal branch of the Lambert $W$ function. On the sphere of Section
2.4 this information is four times the squared speed at which the point of
the quartet moves along its arc per unit relative change of $x$, so $x^*$ is
where a relative change of length moves the point fastest. With this $k_F$, a quartet of an anchor at its mean central length
sits near $x^*$.

$k_F$ is computed once, when the framework is built and before the chart
search, and is stored in the framework and its digest. A framework with an
anchor of $\bar c_A = 0$ is refused. The denominator $s_T$, the geometric
mean and the choice of $x^*$ are declared choices, and the derivation says
so.

## 6. The metric among tree distances

The quartet metric combines three established ideas: the quartet as the unit
of comparison, the use of branch lengths, and the comparison of probability
distributions by a divergence. It relates to the literature of each idea
differently.

**Quartets.** The quartet metric starts from the quartet comparison that a
recent study of tree distances recommends, and adds the branch lengths that
the study set aside. Estabrook, McMorris and Meacham (1985) compared undirected
trees through their subtrees on four taxa, and defined the quartet distance
as the count of quartets that two trees resolve differently. The quartet
metric keeps their unit and reduces to their distance in the limit where
every quartet is resolved with certainty (Section 3.3). Smith (2022) compared
eight topological tree distances on the tree spaces of 128 data sets. The
Robinson-Foulds distance, which counts the splits that one tree has and the
other lacks, performed poorly in most of his tests. The path, Kendall-Colijn
and split size vector distances, all in topological forms, map into two or
three dimensions with little distortion, but he showed that they do so by
discarding information about the relationships among taxa. He recommended the
quartet distance and the clustering information distance, one of the
information-theoretic generalizations of Robinson-Foulds that he had
introduced earlier (Smith 2020), which score partial agreement between splits
by the information they share. Smith states that he set aside distances that
use branch lengths.

**Branch lengths.** The three distances below use branch lengths in absolute
units, so the trees of genes with different rates are far apart even when
their topologies agree. Kuhner and Felsenstein
(1994), in a simulation comparison of methods of tree estimation, measured
accuracy with the branch score: the sum, over all splits of either tree, of
the squared difference of the split's branch lengths in the two trees. A
normalized form of it is the length term of Hifuku's other metric. Billera,
Holmes and Vogtmann (2001) built a continuous space of trees, in which the
internal edge lengths of each topology fill an orthant and the orthants of
different topologies are joined along their faces. Kendall and Colijn (2016)
represented a rooted tree by the vector of path lengths from the root to the
most recent common ancestor of each pair of taxa, counted in edges, in branch
length, or in a mixture set by a parameter $\lambda$, and compared trees by
Euclidean distance. The shape term of the quartet metric is invariant to
global rescaling by design, and its rate term restores the scale only when
the user asks for it. Smith's finding that the Kendall-Colijn distance maps
with little distortion because it discards relationship information concerns
its topological form, $\lambda = 0$; its forms with branch lengths were
outside his comparison.

**Divergences between distributions.** Garba and colleagues also combine
information theory with branch lengths, but over a model of the whole tree in
absolute lengths. Garba, Nye and Boys (2018) compared trees as probability
models: each tree with its substitution model gives a distribution on the
columns of an alignment, and they compared these distributions by the
Hellinger, Jensen-Shannon and Kullback-Leibler divergences, estimated by
Monte Carlo simulation. Garba, Nye, Lueg and Huckemann (2021) built wald
space, a space of trees with two related geometries: the Fisher information
of those distributions on characters, and an analogous geometry from a
Gaussian process on each tree. The quartet metric instead applies a
divergence quartet by quartet, to constructed distributions, and is invariant
to the scale of each tree. The two constructions are blind to different
things. For two trees that differ only in the position of one taxon, the
distance of Garba, Nye and Boys goes to zero as that taxon's pendant edge
grows, because its sequence becomes independent of the others. The quartet
metric sees leaf edges only through $s_T$ (Section 3.1).

The multispecies coalescent methods of Section 4 use the same distribution
over three quartet types as a function of an internal length, to estimate a
species tree and its support from gene trees. We found no published distance
between trees that compares such distributions, quartet by quartet, with a
divergence. The quartet metric uses the distribution in that way, as a
representation and not as a model of the data.

## 7. Statistical error

Two practical decisions depend on the error of a computed distance. The chart
search must refuse an anchor pair whose trees are as far apart as unrelated
trees, much as a saturated alignment no longer carries information about
branching order; Section 7.1 sets that floor. And each gene must be placed
from enough quartets that sampling error moves its trees by less than a cell
of the chart; Sections 7.2 to 7.4 give the sample, its size and the cell.

### 7.1 The quality and its floor

An anchor pair is useful only when its trees are closer than two unrelated
trees would be. `TreeMetric` returns a quality in $[0, 1]$ with each distance
to measure this: 1 for identical trees, and near 0 when the metric is
saturated. For the quartet metric,

$$
\text{quality} = \operatorname{clip}\Big(1 - \frac{d^2_\text{shape}}{E_0},
0, 1\Big),
$$

with $E_0$ the expected squared shape distance between two trees of unrelated
topology, modeled as a uniform random relabeling of the taxa of the second
tree. For fixed scaled lengths $x_1, x_2$, the expected divergence over the
type is a closed-form kernel $B(x_1, x_2)$, which is non-decreasing in each
argument and lies in $[0, 2/3]$. On the sphere, the relabeling puts the
second tree's point on the arc of the first tree's type with probability
$1/3$ and on each other arc with probability $1/3$, and $B$ is the mean
divergence over that choice. At certainty the two points are one corner or
two orthogonal
corners, so $B$ approaches $2/3$ of a bit. The expected distance depends on the
distributions of central lengths of the two trees, and has no closed form for
a general pair of distributions. The plug-in baseline

$$
E_0 = \frac{1}{N^2} \sum_{q \in Q} \sum_{q' \in Q} B(x_{1,q}, x_{2,q'})
$$

needs no permutation runs. It is exact when the sample is every quartet, and
an approximation otherwise. The rate term has no topology baseline, so the
quality uses the shape term only.

The chart search refuses an anchor pair whose quality is below a floor, set
so that the quality of an unrelated pair exceeds it with probability at most
$\delta$ (`QUARTET_QUALITY_DELTA`). The floor needs the variance $V$ of
$d^2_\text{shape}$ under the relabeling. Most of that variance comes from
quartets that share taxa, because one relabeling moves all of them together.
A quadratic assignment statistic is a sum, over all pairs of objects, of the
product of an entry of one matrix and the entry of a second matrix at the
permuted pair. Hubert and Schultz (1976) gave the mean and variance of such
statistics over all permutations, and bounded their tails with Cantelli's
inequality. The part of $V$ that comes from pairs of taxa is a sum of
quadratic assignment statistics, and their moments give it. Cantelli's
inequality, the one-sided form of Chebyshev's inequality, bounds the
probability that a random variable exceeds its mean by $t$ standard
deviations by $1/(1 + t^2)$, for every distribution with that mean and
variance. Setting that bound to $\delta$ gives the floor

$$
q_\text{min} = \sqrt{\frac{1 - \delta}{\delta}} \, \frac{\sqrt{V}}{E_0}.
$$

In words: an unrelated pair has quality near 0, its spread is the standard
deviation $\sqrt{V}$ relative to $E_0$, and the floor lies the number of those
standard deviations above 0 that Cantelli's inequality needs for level
$\delta$. For the default $\delta = 0.01$ that number is
$\sqrt{99} \approx 10$. The figure shows the floor of one pair of trees
against the qualities of its unrelated relabelings.

!!! figure "The quality of unrelated pairs and the floor"

    ![A histogram of the qualities of 400 relabelings of a tree, centered near 0, with a dashed normal curve of the predicted spread; a vertical line for the floor near 0.58, about ten predicted standard deviations above 0; and a blue line near 0.99 for the quality of the pair itself](figures/quartet-metric-quality-floor.png){ loading=lazy }

    A random tree $T$ on 24 taxa and a related tree $T_r$ of the same
    topology, with each edge length multiplied by an independent log-normal
    factor, compared on every quartet of the taxa. Bars: the quality before
    clipping of $T$ against 400 uniform random relabelings of the taxa of
    $T_r$, the distribution of unrelated pairs. Dashed: the normal curve with
    the standard deviation $\sqrt{V} / E_0$ that the floor uses. The floor
    $q_\text{min}$ of the pair, at the default $\delta = 0.01$, lies 9.9 of
    those standard deviations above 0, well beyond the largest relabeled
    quality. The pair itself (blue) passes. The relabeled qualities have a
    longer right tail than the normal curve, one reason the floor uses
    Cantelli's inequality, which holds for every distribution with that mean
    and variance. Drawn by `studies/quartet-metric/draw_quality_floor.py`.

The floor rests on three parts that are not derived, and the derivation names
them: a remainder of $V$ (the terms for three and four taxa, the parts from
lengths only, and the change of $s_T$ under a relabeling of a sample that is
not every quartet); the offset of the mean $b = E_0 - E[d^2_\text{shape}]$,
which the floor sets to 0 by declaration; and $\delta$, a declared level. A
normal approximation in place of Cantelli's inequality would give a lower
floor. The combinatorial central limit theorem of Hoeffding (1951) makes a
linear statistic of a random permutation, a sum of one matrix entry per
object, asymptotically normal. It does not cover the quadratic statistic
here, so Hifuku uses the Cantelli floor. The
library computes $V$ from groups of scaled lengths, at most
`QUARTET_FLOOR_BINS` groups for each tree, exact up to that number of
distinct lengths.

### 7.2 One sample for the trees placed together

Trees embed together in one Euclidean space (Section 3.2) only when they are
compared on one sample. So the walkers of one gene on one chart, and the
chart's three anchors, are compared on one sample $Q$ drawn from the gene's
placement taxa, the taxa that the gene shares with all three anchors. The
three anchor distances are measured again on this sample, and each walker's
position is its projection onto the plane of the anchors.

The chart search measures the anchor distances differently: it measures each
anchor pair on a sample of `QUARTET_N` quartets from the taxa that the pair
shares. That distance matrix can be slightly non-Euclidean, which is
acceptable for ranking. The anchor distances on a gene's placement taxa
therefore differ slightly from those of the chart search. One chart has one
anchor triangle: the positions are barycentric, and the coordinates of every
gene of a chart are drawn in the triangle of the chart search. The branch
score also measures each distance on the taxa of its own pair, so with either
metric the genes of one chart see slightly different metrics. The quality
floor and ordination of stored trees also use samples of `QUARTET_N`
quartets.

The sample is a prefix of a random order of quartets that depends only on the
taxon set (Section 9.3). A gene with fewer than `QUARTET_MIN_TAXA` placement taxa on a chart is
not placed on that chart. That floor is measured, not derived.

### 7.3 The sample size $N_g$ of each gene

Each gene is placed from the smallest sample that keeps the sampling error of
each barycentric coordinate within one cell side $h$. The error follows from
the finite-population correction of survey sampling: a sample drawn without
replacement from a finite population has a smaller variance than one drawn
with replacement, by the factor $(Q - N)/(Q - 1)$, because no unit is drawn
twice. In the equal-probability case of the result of Horvitz and Thompson
(1952) for samples drawn without replacement, $N$ quartets drawn from all
$Q = \binom{m}{4}$ quartets of $m$ taxa give a sample mean with variance
$\sigma^2 (Q - N)/(N (Q - 1))$. To first order, with the anchor triangle held
fixed, each barycentric coordinate of a tree is the sample mean of a fixed
value per quartet, so coordinate $i$ has standard deviation

$$
\sigma_i \sqrt{\frac{Q - N}{N (Q - 1)}},
$$

with $\sigma_i^2$ the variance of that value over all quartets. When the
survey sets up a gene, it estimates $\sigma_i$ on a pilot sample of
`QUARTET_N` quartets, at the gene's neighbor-joining tree. $N_g$ is the
smallest $N$ at which this error is at most $h$ for each coordinate:

$$
N_g = \frac{Q B}{B + Q - 1}, \qquad B = \Big(\frac{\sigma_i}{h}\Big)^2,
$$

for the larger of the two coordinates. In words: $B$ is the sample size that
the error bound would need if quartets were drawn with replacement, and the
factor $Q / (B + Q - 1)$ reduces it to account for drawing without
replacement. When $B$ is small against $Q$ the factor is near 1; when $B$ is
large against $Q$, $N_g$ approaches $Q$, every quartet. Panel (b) of the
figure in Section 2.3 draws the error against $N$ for several numbers of
taxa.

When $Q$ is more than `QUARTET_N`, the samples of one taxon set are prefixes
of each other, so the placement sample is the first $N_g$ quartets of the
pilot. When $Q$ is at most `QUARTET_N`, the pilot holds every quartet, and a
placement sample of fewer than $Q$ quartets is its own draw of $N_g$
quartets, not the start of the pilot.

`QUARTET_N` is also a cap: a declared limit of cost, set from the time of the
quartet phase of a CUDA walk step. When a gene needs more than the cap, the
survey uses the cap and warns, with the $N$ that the gene would need. When
the taxa give at most $N_g$ quartets, every quartet is used. $N_g$ is a
deterministic function of the gene's taxa, its tree, the anchors, $k_F$, the
cell and the cap. It is stored with each survey record and checked against a
computation on load.

The first-order rule underestimates the error of a very small sample, so
$N_g$ must also be large enough that a second-order term is small. The term
arises because the scaled length divides by a sample mean, which makes a
squared distance on a sample a ratio estimator. To second order, coordinate
$i$ moves by a quadratic form $\tfrac{1}{2} \zeta^\top H_i \zeta$ in the
deviations $\zeta$ of four kinds of sample mean: the total quartet length
over its mean, of the tree and of each anchor, and the slope of each
divergence in $\ln x$. With $C$ the covariance of those values over all
quartets and the finite-population factor $\eta^2 = (Q - N)/(N(Q - 1))$, the
deviations have covariance $\eta^2 C$. When the deviations are taken as
normal, the second-order term has a root mean square of
$\tfrac{1}{2} \eta^2 R_i$, with

$$
R_i^2 = (\operatorname{tr} H_i C)^2 + 2 \operatorname{tr}(H_i C H_i C).
$$

In words, $R_i$ measures how strongly the coordinate curves in the
deviations, weighted by how much the deviations vary. The first-order error
shrinks as $\eta$ and the second-order term as $\eta^2$, so the second-order
term matters only for small samples. Against the first-order error
$\sigma_i \eta$, its share is $\eta R_i / (2 \sigma_i)$, which grows as $N$
falls. $N_g$ is therefore also
at least the size at which this share is at most $\varepsilon$, with
$\varepsilon$ = `QUARTET_SECOND_ORDER_TOLERANCE`, a declared tolerance. At a
share $s$ the whole error is $\sigma_i \eta \sqrt{1 + s^2}$, because the
first- and second-order terms are uncorrelated.

The normal form of the deviations is the limit for a large sample, and an
approximation at a small one. Hájek (1960) showed that, as $N$ and $Q - N$
grow, the sample means of a simple random sample from a finite population
have a limiting normal distribution if and only if each kind of value meets
the Lindeberg condition: no small set of extreme values may carry a share of
the variance that stays bounded away from zero. Under the normal form,
Isserlis (1918) gave the product moments: the odd moments are zero, and each
fourth moment is a sum of products of covariances. The fourth moments give
$R_i$, and the zero odd moments make the two terms uncorrelated.

### 7.4 The cell

For a quartet framework, `cell = "auto"` resolves to `ARCHIVE_CELL`, and each
gene's $N_g$ is chosen so that its position error matches that cell. The
resonant cell of the branch score does not carry over: it rests on the step
that the branch score's topology term takes at each interchange, and the
quartet metric changes continuously through an interchange (Section 3.3). An
explicit cell is accepted. A comparison of a quartet survey with a
branch-score survey must state the cell of each.

## 8. Rounding error

`hifuku.precision` bounds the rounding error of a squared distance, of a
distance and of each barycentric coordinate, and the tests that compare the
engines take their tolerances from those bounds. The CPU computes the metric
in float64 and is the reference. The CUDA and WGSL engines compute the
quartet columns and the divergences in float32, and place the tree in float64
(CUDA) or in float-float arithmetic (WGSL).

The bounds use the standard model of floating-point arithmetic set out by
Higham (2002), in which each operation is exact up to a relative error of at
most the unit roundoff. In that model, the error of a computed squared
distance has one bound for every precision, with the parameters of the
arithmetic as free symbols: the unit roundoff, the errors of division, square
root, exponential and logarithm, and the depth of the reductions. The values
of those parameters come from the GNU C library manual for the float64 host,
from the WGSL specification for a float32 device, and from the CUDA
programming guide, whose tables put the CUDA float32 functions within the
WGSL figures. The reduction depth of a device follows from $N_g$ and the
thread count. The scale, the reductions, the rate term and the step from
$d^2$ to $d$ are bounded rigorously. The evaluation of the distributions, of
one divergence and of $H^2$ is bounded to first order in the rounding errors.

The host and the devices compute the divergence term of each type in
different forms. The host uses a `log1p` form. WGSL has no `log1p`, so a
device computes $a \ln(2a/(a + b))$, and sets the term to exactly 0 at
$a = 0$ and at $a = b$, where the exact term is 0.

## 9. Implementation

### 9.1 Selecting the metric

A framework selects the metric with `metric` in its plan, and `hifuku run`
and `hifuku charts` with `--metric quartet` or `--metric branch_score`. A
stored file that names no metric is a branch-score file.

### 9.2 The quartet column of a tree

The type, central length and pendant length of a quartet together form its
column, and each engine finds the column from bit values. Leaf $a$ has value
1, $b$ has 2, $c$ has 4 and $d$ has 8, every other leaf has 0, and an internal
node has the bitwise OR of its children, which records which of the four
leaves lie below it. The edge above a node is central when its value has two
bits set, and that value names the pair below it, which gives the type. An
edge whose value has one or three bits set is pendant. Each engine sets the
values by climbing from each of the four leaves up the parent pointers and
setting the leaf's bit at each node that it reaches, so the cost of a column
is proportional to the depth of the four leaves, not to the size of the tree.
A quartet drawn from a subset of the taxa of a tree has the same column in the
tree restricted to that subset, so the column needs no masked leaves.

In a CUDA walk step, the quartet phase runs in the same kernel as the peel,
after the move and before the placement, on the tree that the block already
holds. It has two passes, the columns with the sum $s_T$, and then the
divergences against the three anchors, and it replaces the anchor-distance
block of the branch score. On an NVIDIA GB10, the phase changed the step by
at most about 5% at 4,096 quartets; at 16,384 quartets it added 32% for 128
DNA taxa, 10% for 128 protein and 512 DNA taxa, and 5% or less above that
(`studies/quartet-metric/device_columns.py`). The phase costs about $N$ times
the depth of the leaves, and the peel about the number of nodes times the
patterns times the square of the states, so the phase weighs most on small
trees and short alignments.

### 9.3 The sample seed

The sample is a uniform random order of all quartets of the taxon set, read as
a prefix. Its seed is SplitMix64 of the sorted global indices of the taxa,
mixed with `QUARTET_SALT`. The same taxon set therefore always gets the same
sample, on every engine and in every later analysis, so the sample is not
stored.

### 9.4 The framework build in the browser

The browser page can build a framework, not only run a survey, and its build
follows the same rules as the Python build. It computes $k_F$, the anchor
distances, the qualities, the floors, the charts, the assignment of each gene
and $N_g$ from the same quartet samples. Two float64 readings of
$k_F$, of the mean lengths of an anchor, of the quality and of the floor
differ by at most the bounds of `hifuku.precision`
(`quartet_scale_constant_error`, `quartet_mean_total_length_error`,
`quartet_mean_central_length_error`, `quartet_quality_error`,
`quartet_floor_error`). The floor bound holds when both readings put each
quartet in the same length group. On the `ncldv_markers` example, the charts
and the assignment of the genes are the same as those of Python. A decision
within rounding of its threshold could differ, because the selection
tolerance, the selection order and $N_g$ have no rounding bound. The page
computes its own framework digest, which is not the digest of the Python
build.

!!! info "Sources"
    - Estabrook, G. F., McMorris, F. R., & Meacham, C. A. (1985). Comparison of undirected phylogenetic trees based on subtrees of four evolutionary units. *Systematic Zoology*, **34**(2), 193-200. A comparison of trees through their quartets: the three types of a quartet, and the quartet distance.
    - [:material-lock: DOI](https://doi.org/10.2307/2413326)
    - Pamilo, P., & Nei, M. (1988). Relationships between gene trees and species trees. *Molecular Biology and Evolution*, **5**(5), 568-583. The probability that a gene tree of three species matches the species tree, $1 - \tfrac{2}{3} e^{-T}$.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040517)
    - Allman, E. S., Degnan, J. H., & Rhodes, J. A. (2010). Identifying the rooted species tree from the distribution of unrooted gene trees under the coalescent. *Journal of Mathematical Biology*, **62**(6), 833-862. The probability of each unrooted gene-tree quartet under the multispecies coalescent, and the unresolved case.
    - [:material-lock: DOI](https://doi.org/10.1007/s00285-010-0355-7)
    - Sayyari, E., & Mirarab, S. (2016). Fast coalescent-based computation of local branch support from quartet frequencies. *Molecular Biology and Evolution*, **33**(7), 1654-1668. The same relation applied in ASTRAL to the central path of a quartet, for branch lengths and local posterior probabilities.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msw079)
    - Jukes, T. H., & Cantor, C. R. (1969). Evolution of protein molecules. In H. N. Munro (Ed.), *Mammalian Protein Metabolism*, **3**, 21-132. The model of sequence change with one rate between all states.
    - Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, **17**, 57-86. The presentation of substitution models as continuous-time Markov chains that the derivation of the resolution mapping uses.
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md)
    - Smith, M. R. (2020). Information theoretic generalized Robinson-Foulds metrics for comparing phylogenetic trees. *Bioinformatics*, **36**(20), 5007-5013. The clustering information distance and other split-based information-theoretic distances.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/bioinformatics/btaa614)
    - Smith, M. R. (2022). Robust analysis of phylogenetic tree space. *Systematic Biology*, **71**(5), 1255-1270. The comparison of topological tree distances, and the recommendation of the quartet and information-theoretic distances.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syab100) · [:material-note-text-outline: Smith 2022](literature/smith2022robust.md)
    - Kuhner, M. K., & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, **11**(3), 459-468. The branch score.
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040126) · [:material-note-text-outline: Kuhner and Felsenstein 1994](literature/kuhner1994.md)
    - Billera, L. J., Holmes, S. P., & Vogtmann, K. (2001). Geometry of the space of phylogenetic trees. *Advances in Applied Mathematics*, **27**(4), 733-767. A continuous space of trees with absolute edge lengths.
    - [:material-lock: DOI](https://doi.org/10.1006/aama.2001.0759) · [:material-note-text-outline: Billera et al. 2001](literature/billera2001.md)
    - Kendall, M., & Colijn, C. (2016). Mapping phylogenetic trees to reveal distinct patterns of evolution. *Molecular Biology and Evolution*, **33**(10), 2735-2743. A Euclidean vector distance between rooted trees that mixes topology and branch lengths.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msw124)
    - Garba, M. K., Nye, T. M. W., & Boys, R. J. (2018). Probabilistic distances between trees. *Systematic Biology*, **67**(2), 320-327. Divergences between the distributions on alignment columns that two trees induce.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syx080)
    - Garba, M. K., Nye, T. M. W., Lueg, J., & Huckemann, S. F. (2021). Information geometry for phylogenetic trees. *Journal of Mathematical Biology*, **82**(3), 19. Wald space, a space of trees with the Fisher information geometry of their distributions on characters.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1007/s00285-021-01553-x)
    - Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Transactions on Information Theory*, **37**(1), 145-151. The Jensen-Shannon divergence.
    - [:material-lock: DOI](https://doi.org/10.1109/18.61115)
    - Endres, D. M., & Schindelin, J. E. (2003). A new metric for probability distributions. *IEEE Transactions on Information Theory*, **49**(7), 1858-1860. The square root of the divergence is a metric.
    - [:material-lock: DOI](https://doi.org/10.1109/tit.2003.813506)
    - Fuglede, B., & Topsøe, F. (2004). Jensen-Shannon divergence and Hilbert space embedding. *Proceedings of the International Symposium on Information Theory*, 30. The Hilbert embedding.
    - [:material-lock: DOI](https://doi.org/10.1109/isit.2004.1365067)
    - Hellinger, E. (1909). Neue Begründung der Theorie quadratischer Formen von unendlichvielen Veränderlichen. *Journal für die reine und angewandte Mathematik*, **136**, 210-271. The Hellinger distance of the rate term.
    - [:material-lock: DOI](https://doi.org/10.1515/crll.1909.136.210)
    - Wootters, W. K. (1981). Statistical distance and Hilbert space. *Physical Review D*, **23**(2), 357-362. The angle between the square-root vectors of two distributions as their statistical distance, and its identity with the distance of Fisher (1922).
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevD.23.357)
    - Hubert, L., & Schultz, J. (1976). Quadratic assignment as a general data analysis strategy. *British Journal of Mathematical and Statistical Psychology*, **29**(2), 190-241. The moments of a quadratic assignment statistic, and Cantelli's inequality as the conservative bound.
    - [:material-lock: DOI](https://doi.org/10.1111/j.2044-8317.1976.tb00714.x)
    - Hoeffding, W. (1951). A combinatorial central limit theorem. *The Annals of Mathematical Statistics*, **22**(4), 558-566. Asymptotic normality of a linear permutation statistic.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1214/aoms/1177729545)
    - Horvitz, D. G., & Thompson, D. J. (1952). A generalization of sampling without replacement from a finite universe. *Journal of the American Statistical Association*, **47**(260), 663-685. The variance of a sample mean without replacement.
    - [:material-lock: DOI](https://doi.org/10.1080/01621459.1952.10483446)
    - Hájek, J. (1960). Limiting distributions in simple random sampling from a finite population. *Publications of the Mathematical Institute of the Hungarian Academy of Sciences*, **5**(3), 361-374. The limiting normal distribution of a sample mean without replacement.
    - [:material-lock-open-variant: PDF](https://real.mtak.hu/200979/1/cut_MATKUTINT_5_3_1960_pp361_-_374.pdf)
    - Isserlis, L. (1918). On a formula for the product-moment coefficient of any order of a normal frequency distribution in any number of variables. *Biometrika*, **12**(1-2), 134-139. The product moments of a normal distribution.
    - [:material-lock: DOI](https://doi.org/10.1093/biomet/12.1-2.134)
    - Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, second edition. SIAM. The model of rounding and the bounds of sums and products.
    - [:material-lock: DOI](https://doi.org/10.1137/1.9780898718027) · [:material-note-text-outline: Higham 2002](literature/higham2002.md)
    - Free Software Foundation (2026). *The GNU C Library Reference Manual*, edition 2.44; NVIDIA Corporation (2026). *CUDA C++ Programming Guide*, 13.5; Baker, A., Derin, M. O., & Neto, D. *WebGPU Shading Language*, W3C Candidate Recommendation Draft. The errors of the library functions at each precision.
    - [:material-web: glibc](https://sourceware.org/glibc/manual/) · [:material-web: CUDA](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/mathematical-functions.html) · [:material-web: WGSL](https://www.w3.org/TR/WGSL/)

    The presentation of the quartet as a unit vector, with a worked example
    after each new quantity and words after each equation, follows the model
    of *Introduction to Quantum Mechanics* by David J. Griffiths and Darrell
    F. Schroeter (third edition, Cambridge University Press, 2018). We thank
    them for a book that shows how to teach a formalism to readers who meet
    it for the first time.

!!! info "Derivations"
    - The distinct trees at distance zero, and the interchanges that a sample misses: [`estabrook1985comparison-endres2003metric-quartet-zero-distance.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-endres2003metric-quartet-zero-distance.py).
    - The quartet columns: [`estabrook1985comparison-quartet-columns.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-quartet-columns.py).
    - The resolution mapping, and the quartet as a unit vector: [`tavare1986-quartet-resolution.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/tavare1986-quartet-resolution.py).
    - The scale constant, $x^*$ and the rate term: [`endres2003metric-tavare1986-quartet-scale-and-rate.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-tavare1986-quartet-scale-and-rate.py).
    - The dependence of $d^2$ on $s_T$, and the star tree: [`lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py).
    - The divergence as a metric: [`endres2003metric-lin1991divergence-quartet-jsd.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-lin1991divergence-quartet-jsd.py); the reference forms: [`endres2003metric-hellinger1909begrundung-quartet-reference-forms.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-hellinger1909begrundung-quartet-reference-forms.py).
    - The quality baseline: [`endres2003metric-lin1991divergence-quartet-quality-baseline.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-lin1991divergence-quartet-quality-baseline.py); the Cantelli floor: [`hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py).
    - Chart placement: [`estabrook1985comparison-quartet-chart-placement.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-quartet-chart-placement.py); the sample size and its second-order floor: [`estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py); the step of an interchange: [`endres2003metric-estabrook1985comparison-quartet-nni-step.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-estabrook1985comparison-quartet-nni-step.py).
    - The rounding error: [`higham2002accuracy-endres2003metric-quartet-rounding.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py).
    - The chart fidelity from distances: [`venna2001neighborhood-gower1966pcoa-chart-fidelity.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/venna2001neighborhood-gower1966pcoa-chart-fidelity.py), section 3.
    - [:material-code-tags: `QuartetMetric`][hifuku.metric.QuartetMetric] · [:material-code-tags: `quartet_sample_size`][hifuku.anchor_triangle.quartet_sample_size] · [:material-code-tags: `quartet_distances`][hifuku.ordination.quartet_distances] · [:material-code-tags: `distance_fidelity`][hifuku.fidelity.distance_fidelity]
