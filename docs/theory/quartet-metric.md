# The Quartet Metric

A Hifuku chart needs a distance between trees for two jobs. During a survey,
the distance from each walker's tree to the three anchor trees of a chart sets
the walker's place on the chart, and so its niche. After a survey, the
distances between stored trees feed ordination and the measures of a mapping.
Hifuku has two such distances. The quartet Jensen-Shannon metric, described
here, is the default. The branch-score metric
([Section 3](index.md#3-the-distance-between-trees) of the theory overview) is
the other.

The quartet metric compares two trees through their quartets, the subtrees
that they induce on four taxa. It uses both the topology of each tree and the
lengths of its internal edges relative to the tree's own scale, and it
compares the two trees with a divergence from information theory. Sections 1
to 4 give the idea, the definition, the properties of the distance and the
meaning of its parts. Section 5 sets the scale that lets genes share a chart,
and Section 6 places the metric among other distances between trees. Sections
7 to 9 cover the error of a distance computed on a sample of quartets, the
rounding error, and the implementation. Each relation on this page is derived
in a SymPy script in `docs/theory/algebra/`, listed at the end. The
measurements behind the design choices, and a survey of the
*Nucleocytoviricota* core genes with each metric, are in the study
[`quartet-metric`](../studies/quartet-metric/README.md).

## 1. The idea

A quartet is a set of four taxa. An unrooted tree restricted to four taxa
$\{a, b, c, d\}$ has one of three resolved shapes, written $ab|cd$, $ac|bd$
and $ad|bc$: the internal edge of the restricted tree separates one pair from
the other. Quartets are the smallest sets of taxa that carry information about
branching order, since three taxa have only one unrooted tree. A binary tree
is determined by the shapes of its quartets. Estabrook, McMorris and Meacham
(1985) used this to compare two trees: their quartet distance counts the
quartets that the two trees resolve differently.

That count treats every quartet as all or nothing. A quartet whose shape rests
on an internal path of almost zero length counts as much as one whose shape
rests on a long path. When a nearest-neighbor interchange moves a short edge,
the count jumps, although the two trees differ by very little. The quartet
metric replaces the one shape of each quartet with a probability distribution
over its three shapes. The distribution is almost certain of the tree's shape
when the quartet's internal path is long compared with the tree's own scale.
It is uniform when the path has length zero. Two trees are compared quartet by
quartet, by how far apart their two distributions are, and the result is
averaged over the quartets.

!!! figure "The quartet metric on one quartet"

    ![Four panels: an eight-taxon tree with one quartet highlighted and its quartet tree; a triangle of the three quartet types with the path of a distribution from the center to one corner; the path of an interchange through the center of the triangle; and the curves of f(x) and of the Fisher information, which peaks at x*](figures/quartet-metric-concept.png){ loading=lazy }

    (a) The quartet $\{a, b, c, e\}$ of an eight-taxon tree and the quartet
    tree it induces: central path in blue, pendant paths in dark gray.
    (b) The distribution of the quartet over its three types. Each corner is
    one type and the center is the uniform distribution of an unresolved
    quartet. As the scaled length $x$ grows, the distribution moves from the
    center toward the corner of the tree's type. The two points are the tree
    of (a) and its neighbor across the central edge. (c) A nearest-neighbor
    interchange across the central edge: the distribution moves in to the
    center as the edge shrinks, and out along another spoke as it grows in the
    new topology. (d) $f(x)$, and the Fisher information with respect to
    $\ln x$, largest at $x^*$. This triangle is the space of one quartet's
    distribution, not the anchor triangle of a chart. Drawn by
    `studies/quartet-metric/draw_concept.py`.

Three properties follow from this construction, and Section 3 states them
exactly. The distance changes continuously through an interchange, as panel
(c) shows. In the limit where every quartet is resolved with certainty, the
distance reduces to the quartet distance of Estabrook and colleagues. And a
tree whose edges are all multiplied by one factor has shape distance zero
from the original tree, because each length is read relative to its own tree.

## 2. Definition

### 2.1 Central and pendant lengths

In a tree $T$, the paths that join four taxa $q = \{a, b, c, d\}$ form a
subtree, the quartet tree of $q$. It has one central path and four pendant
paths. When the type is $ab|cd$, the central path joins the point where the
paths from $a$ and $b$ meet to the point where the paths from $c$ and $d$
meet. The central length $c_q$ is the sum of the lengths of the edges of $T$
on the central path. The pendant length $p_q$ is the sum of the lengths of the
edges on the four pendant paths. A quartet with $c_q = 0$ is unresolved. It
needs no special case.

### 2.2 The scaled length

The metric reads each central length relative to the lengths of its own tree:

$$
x_q = k_F \, \frac{c_q}{s_T}, \qquad
s_T = \frac{1}{N} \sum_{q \in Q} (c_q + p_q),
$$

with $Q$ the sample of $N$ quartets and $s_T$ the mean total quartet length of
$T$ over it. $s_T$ is computed again, exactly, at every evaluation on every
engine. A global rescaling of $T$ changes no $x_q$, so it changes no shape
distance from $T$ (the rate term of Section 2.5 does see it). When every internal edge shrinks by one factor, each $x_q$ goes to 0
and the tree goes continuously to the star tree. The constant $k_F$ belongs
to the framework $F$ and is the same for all its genes (Section 5).

### 2.3 The resolution mapping

Each tree gives each quartet a distribution over its three types:

$$
\pi_T(q)[\tau_q] = f(x_q), \qquad
\pi_T(q)[\text{each other type}] = \frac{1 - f(x_q)}{2}, \qquad
f(x) = 1 - \tfrac{2}{3} e^{-x},
$$

with $\tau_q$ the type of $q$ in $T$. $f(0) = 1/3$, so an unresolved quartet
has the uniform distribution, and $f$ rises strictly to 1 as $x$ grows.
Section 4 gives the origin of this form and what the distribution does and
does not mean.

### 2.4 The Jensen-Shannon divergence and the distance

The Kullback-Leibler divergence $D(P \,\|\, M) = \sum_i P_i \log_2 (P_i / M_i)$
measures the information lost, in bits, when a distribution $M$ is used in
place of $P$. It is not symmetric, and it is infinite when $M$ gives zero
probability to an outcome that $P$ allows. Lin (1991) introduced a class of
divergences built on the Shannon entropy that stay finite without that
condition, and bounded them by the variational distance and by the
probability of a misclassification. The Jensen-Shannon divergence is the
symmetric member with equal weights, so it avoids both problems. It is the mean divergence of the two distributions from their
average:

$$
\mathrm{JSD}(P, R) = \tfrac{1}{2} D(P \,\|\, M) + \tfrac{1}{2} D(R \,\|\, M),
\qquad M = \tfrac{1}{2}(P + R).
$$

In bits it lies in $[0, 1]$. It is 0 only when $P = R$, and 1 when the two
distributions have no outcome in common. For two trees on one fixed sample $Q$,
the squared shape distance is the mean divergence over the quartets:

$$
d^2_\text{shape}(T_1, T_2) = \frac{1}{N} \sum_{q \in Q}
\mathrm{JSD}\big(\pi_{T_1}(q), \pi_{T_2}(q)\big).
$$

### 2.5 The rate term

The shape distance ignores the overall scale of each tree. An optional term
compares the scales:

$$
H^2 = 1 - \frac{2\sqrt{s_{T_1} s_{T_2}}}{s_{T_1} + s_{T_2}}, \qquad
d^2 = (1 - \rho)\, d^2_\text{shape} + \rho\, H^2 .
$$

Hellinger (1909), in a study of quadratic forms in infinitely many variables,
introduced the integral from which the Hellinger distance between probability
distributions takes its name. $H^2$ is the squared Hellinger distance between
two exponential distributions with means $s_{T_1}$ and $s_{T_2}$. It depends
only on their ratio, is at most 1, and embeds in a Hilbert space, so the
mixture keeps the properties of Section 3. The branch lengths of Hifuku are
substitutions per site, so $s_T$ is a rate per site and is not divided by the
alignment length. $\rho$ is set by the user, with default 0 (`QUARTET_RHO`).
The two terms have different scales, so $\rho$ is not the importance of the
rate.

## 3. Properties

### 3.1 A pseudometric on trees

A metric $d$ on a set obeys four axioms: $d(x, y) \ge 0$; $d(x, y) = 0$ only
when $x = y$; $d(x, y) = d(y, x)$; and $d(x, z) \le d(x, y) + d(y, z)$. A
pseudometric obeys all of them except the second: it can give distance zero
to two distinct objects. A pseudometric is a metric on the classes of objects
that it cannot separate.

The quartet distance is a pseudometric on trees, on every sample, the
exhaustive one included. It is a metric on the classes of trees that give
every quartet of the sample the same distribution: the same $x_q$, and the
same type wherever $x_q > 0$ (at $x_q = 0$ the distribution is uniform
whatever the type). Two distinct
trees can share a class for two reasons, and the two reasons differ greatly in
how often they matter.

The first reason is part of the construction. Every central path consists of
internal edges, so the leaf edges enter the distance only through $s_T$, and
there only through their weighted total $\sum_i (n_i / N)\, l_i$, with $n_i$
the number of sampled quartets that contain leaf $i$. The internal edges enter
only relative to $s_T$. Two trees of one topology have distance zero when
their leaf edges differ but keep that weighted total, or when their internal
edges are multiplied by one factor $\lambda$ and their leaf edges change so
that $s_T$ is also multiplied by $\lambda$. A binary tree on $n$ taxa has
$2n - 3$ edge lengths, and on the exhaustive sample the shape distance sees
$n - 3$ independent combinations of them. Around every tree there is a family
of dimension $n$ of trees at distance zero from it. Two trees drawn
independently from a continuous distribution fall in one family with
probability zero, but every tree has such a family. On a chart, the trees of
one family share a position and so a niche, and the archive keeps the one
with the highest likelihood. The chart thus places trees by the shape and the
relative internal lengths, and selection within a niche chooses among the
leaf-edge lengths. The rate term separates trees with different $s_T$. It
separates a global rescaling, and it does not separate a change of leaf edges
that keeps $s_T$.

The second reason comes from sampling. A nearest-neighbor interchange across
an internal edge whose four subtrees hold $a$, $b$, $c$ and $e$ taxa changes
the type of the $K = abce$ quartets that take one taxon from each subtree. A
uniform sample of $N$ of the $Q$ quartets misses all of them with probability
at most $(1 - K/Q)^N$. The smallest interchange, with three subtrees of one
taxon, has $K = m - 3$ among $m$ taxa. In the `ncldv_markers` example each
gene has 49 taxa, so $Q = 211{,}876$, and the placement samples hold 6,088 to
12,518 quartets. A sample of that size misses every changed type of the
smallest interchange with probability 0.27 to 0.066, and a sample of
`QUARTET_N` = 16,384 quartets with probability 0.029. A missed change of type
does not leave the distance at zero. The interchanged edge splits some
quartets two and two before the interchange but not after, or after but not
before. It moves onto or off the central path of each of those quartets, and
of no other quartet. For the smallest
interchange there are $(m - 3)(m - 4)$ such quartets, $m - 4$ times as many as
the changed types. With all edge lengths held, a sample of the example's size
misses both groups with probability below $10^{-26}$. A sample therefore sees
nearly every interchange. It can see the interchange of a short edge as a
change of length only, and the distance it reports then goes to zero with the
length of that edge, as the distance of the exhaustive sample does.

### 3.2 Embedding in Euclidean space

Endres and Schindelin (2003) sought a metric on probability distributions
that is bounded and has an information-theoretic meaning. They proved that
the square root of the Jensen-Shannon divergence obeys the triangle
inequality, and so is a metric. Fuglede and Topsøe (2004) showed more: the
square root of the divergence embeds isometrically in a Hilbert space. Each
tree on a fixed sample gives one point of that space for each quartet, and
$d_\text{shape}$ is, up to the factor $1/\sqrt{N}$, the Euclidean norm of the
difference of the two lists of points. So $d_\text{shape}$ also embeds in a
Hilbert space, and so does the mixture with the rate term. Any finite set of
trees compared on one sample is then realized exactly as a set of points in a
Euclidean space, with trees of one class at one point.

A walker and the three anchors of a chart are four points, and four points
need three dimensions. The chart shows the projection of the walker onto the
plane of the anchors, and reports the height above that plane as the
out-of-plane residual. A principal component plot reports the variance that
its two axes leave out in the same way. Unlike a principal component plot, a
chart does not choose its plane to hold the most variance: the anchors fix
it.

### 3.3 Limits and continuity

When every scaled length $x_q$ is large, each tree is in effect certain of
every quartet. No tree reaches this regime by its shape alone: the mean of
$c_q / s_T$ over the sample is below 1, so the mean $x_q$ is below $k_F$.
The limit is formal, approached as $k_F$ grows, and it shows what the
distance measures at its extreme. A quartet that the two trees
resolve alike then contributes 0, and a quartet that they resolve differently
contributes 1 bit, the divergence between two distributions with no outcome
in common. The squared shape distance becomes the share of sampled quartets
that the two trees resolve differently:

$$
\lim_{\text{all } x_q \to \infty} d^2_\text{shape}(T_1, T_2)
= \frac{1}{N} \, \#\{q \in Q : \tau_{q}(T_1) \ne \tau_{q}(T_2)\}.
$$

On the exhaustive sample of two binary trees, this is the quartet distance of
Estabrook and colleagues divided by the number of quartets. At the other
extreme, when every internal edge of a tree goes to zero, each of its
quartets goes to the uniform distribution and the tree goes to the star tree.
Between the two, the distance is continuous in every edge length, also when a
central length passes through zero at an interchange: the quartets whose type
changes pass through the uniform distribution, as panel (c) of the figure
shows.

## 4. The meaning of the quartet distribution

The form of $f$ is that of a known probability. Pamilo and Nei (1988) studied
how often a gene tree differs from the species tree when ancestral lineages
fail to coalesce within a short internal branch of the species tree. For three
species and an internal branch of length $T$ in units of $2N$ generations,
the gene tree matches the species tree with probability $1 - \tfrac{2}{3}
e^{-T}$, and has each of the two other shapes with probability
$\tfrac{1}{3} e^{-T}$. Allman, Degnan and Rhodes (2010) studied which features
of a species tree can be recovered from the distribution of unrooted gene
trees under this multispecies coalescent model. For a quartet whose internal
branch has length $x$ in coalescent units, the unrooted gene tree has the
species tree's shape with probability $1 - \tfrac{2}{3} e^{-x}$, and an
unresolved species quartet gives each shape probability $\tfrac{1}{3}$.
Sayyari and Mirarab (2016) used the same relation in ASTRAL to compute, for
each branch of a species tree, a local posterior probability and a length in
coalescent units from the frequencies of the three quartet shapes in a set of
gene trees. Their length is the total length between the two internal nodes
of the quartet, the same path as the central path of Section 2.1.

The same form also follows from a substitution count under one idealization.
Jukes and Cantor (1969) gave the simplest model of sequence change, in which
every state changes to every other at one rate. Tavaré (1986) set out such
models as continuous-time Markov chains, and the derivation uses his
presentation. Read $x$ as the expected number of substitutions on the central
path summed over the sites of an alignment. Under the Jukes-Cantor model no
substitution falls on that path with probability $e^{-x}$. Assume that the
alignment identifies the tree's type when at least one substitution falls on
the path, and that the three types are equally probable when none does. Then
the tree's type has probability $e^{-x}/3 + (1 - e^{-x}) = f(x)$. The
assumption ignores substitutions on the central path that later changes hide,
and parallel changes that mimic a wrong type.

Hifuku reads $x$ in neither way. Its $x_q$ is a ratio of lengths within one
tree, so it is neither a length in coalescent units nor a count of
substitutions. $\pi_T(q)$ is therefore a constructed representation of how
firmly $T$ resolves $q$ relative to its own scale. It is not a probability
that the quartet is correct, a measure of support, or a frequency of gene
trees, and $f$ is a declared mapping that the two readings motivate. What the
metric needs from $f$ holds for every $x \ge 0$: $f(0) = 1/3$, $f$ rises
strictly to 1, and the three entries sum to 1.

## 5. Calibration across genes

The genes of a framework have different rates, so their trees have different
scales. $s_T$ removes the scale of each tree, but the ratio of central to
total length also differs between genes. One constant, the same for every
gene, puts the anchor trees of all genes in the part of $f$ where a change of
length moves the distribution most:

$$
k_F = x^* \, r_F, \qquad
r_F = \Big( \prod_{A} \frac{s_A}{\bar c_A} \Big)^{1/|A|},
$$

with $r_F$ the geometric mean, over the anchor tree $A$ of every gene of the
framework $F$, each on its own sample, of the ratio of its mean total quartet
length $s_A$ to its mean central length $\bar c_A$.

The Fisher information of a family of distributions with a parameter
$\theta$ is the expected square of the rate at which the log-probability of an
outcome changes with $\theta$. It measures how far a small change of $\theta$
moves the distribution, in the sense of the Kullback-Leibler divergence. Taken
with respect to $\ln x$, it measures the effect of a relative change of
length. $x^* = 1.7737\ldots$ (`hifuku.precision.QUARTET_X_STAR`) is the value
of $x$ at which the Fisher information of the quartet distribution with
respect to $\ln x$ is largest (panel (d) of the figure). It is the positive
root of $(x - 2) e^x + 4/3 = 0$, which is $2 + W_0(-4 / (3 e^2))$, with $W_0$
the principal branch of the Lambert $W$ function. With $k_F$, a quartet of an
anchor at its mean central length sits near $x^*$. $k_F$ is computed once,
when the framework is built and before the chart search, and is stored in the
framework and its digest. A framework with an anchor of $\bar c_A = 0$ is
refused. The denominator $s_T$, the geometric mean and the choice of $x^*$ are
declared choices, and the derivation says so.

## 6. The metric among tree distances

The quartet metric combines three established ideas: the quartet as the unit
of comparison, the use of branch lengths, and the comparison of probability
distributions by a divergence. Each has a literature, and the metric relates
to each differently.

**Quartets.** Estabrook, McMorris and Meacham (1985) compared undirected trees
through their subtrees on four taxa, and defined the quartet distance as the
count of quartets that two trees resolve differently. The quartet metric keeps
their unit and reduces to their distance in the limit where every quartet is
resolved with certainty (Section 3.3). Smith (2022) compared eight topological tree distances on the
tree spaces of 128 data sets. The Robinson-Foulds distance, which counts the
splits that one tree has and the other lacks, performed poorly in most of his
tests. The path, Kendall-Colijn and split size vector distances, all in
topological forms, map into two or three dimensions with little distortion,
but he showed that they achieve
this by discarding information about the relationships among taxa. He
recommended the quartet distance and the clustering information distance, one
of the information-theoretic generalizations of Robinson-Foulds that he had
introduced earlier (Smith 2020), which score partial agreement between splits
by the information they share. Smith states that he set aside distances that
use branch lengths. The quartet metric is a response to that gap: it starts
from the quartet comparison that he recommends, and adds the relative lengths
of each tree.

**Branch lengths.** Kuhner and Felsenstein (1994), in a simulation comparison
of methods of tree estimation, measured accuracy with the branch score: the
sum, over all splits of either tree, of the squared difference of the split's
branch lengths in the two trees. A normalized form of it is the length term of
Hifuku's other metric. Billera, Holmes and Vogtmann (2001) built a continuous space of trees,
in which the internal edge lengths of each topology fill an orthant and the
orthants of different topologies are joined along their faces. Both distances
depend on absolute edge lengths, so trees of genes with different rates are
far apart even when their shapes agree. The shape term of the quartet metric
is invariant to global rescaling by design, and its rate term restores the
scale only when the user asks for it. Kendall and Colijn (2016) represented a
rooted tree by the vector of path lengths from the root to the most recent
common ancestor of each pair of taxa, counted in edges, in branch length, or
in a mixture set by a parameter $\lambda$, and compared trees by Euclidean
distance. Smith tested its topological form, $\lambda = 0$, which discards
branch lengths, and found that it maps with little distortion because it
also discards relationship information. Its forms with branch lengths were
outside his comparison.

**Divergences between distributions.** Garba, Nye and Boys (2018) compared
trees as probability models: each tree with its substitution model gives a
distribution on the columns of an alignment, and they compared these
distributions by the Hellinger, Jensen-Shannon and Kullback-Leibler
divergences, estimated by Monte Carlo simulation. For two trees that differ
only in the position of one taxon, their distance goes to zero as that
taxon's pendant edge grows, because its sequence becomes independent of the
others. Garba, Nye, Lueg and Huckemann (2021) built wald space, a space of
trees with two related geometries: the Fisher information of those
distributions on characters, and an analogous geometry from a Gaussian
process on each tree. Both works combine information theory with
branch lengths, as the quartet metric does, but over a model of the whole
tree in absolute lengths. The quartet metric applies a divergence quartet by
quartet, to constructed distributions, and is invariant to the scale of each
tree. The two constructions are blind to different things: their distance
loses a taxon whose pendant edge saturates, and the quartet metric sees leaf
edges only through $s_T$ (Section 3.1).

The multispecies coalescent methods of Section 4 use the same distribution
over three quartet shapes as a function of an internal length, to estimate a
species tree and its support from gene trees. We found no published distance
between trees that compares such distributions, quartet by quartet, with a
divergence. The quartet metric uses the distribution in that way, as a
representation and not as a model of the data.

## 7. Statistical error

A distance computed on a sample of quartets differs from the distance on all
quartets, and a pair of unrelated trees has a distance that is not exactly
predictable. This section bounds both. Section 7.1 gives the quality of a
pair and the floor below which the chart search refuses it. Sections 7.2 to
7.4 give the sample that places a gene's trees, its size, and the cell of the
chart that the size is matched to.

### 7.1 The quality and its floor

`TreeMetric` returns a quality in $[0, 1]$ with each distance: 1 for
identical trees, and near 0 when the metric is saturated. For the quartet
metric,

$$
\text{quality} = \operatorname{clip}\Big(1 - \frac{d^2_\text{shape}}{E_0},
0, 1\Big),
$$

with $E_0$ the expected squared shape distance between two trees of unrelated
topology. Unrelated topology is modeled as a uniform random relabeling of the
taxa of the second tree. For fixed scaled lengths $x_1, x_2$, the expected
divergence over the type is a closed-form kernel $B(x_1, x_2)$, which is
non-decreasing in each argument and lies in $[0, 2/3]$. The expected distance
depends on the distributions of central lengths of the two trees, and has no
closed form for a general pair of distributions. The plug-in baseline

$$
E_0 = \frac{1}{N^2} \sum_{q \in Q} \sum_{q' \in Q} B(x_{1,q}, x_{2,q'})
$$

needs no permutation runs. It is exact when the sample is every quartet, and
an approximation otherwise. The rate term has no topology baseline, so the
quality uses the shape term only.

The chart search refuses an anchor pair whose quality is below a floor. The
floor is the value that the quality of an unrelated pair exceeds with
probability at most $\delta$ (`QUARTET_QUALITY_DELTA`). Under a random
relabeling, most of the spread of $d^2_\text{shape}$ comes from quartets that
share taxa, because one relabeling moves all of them together. A quadratic
assignment statistic is a sum, over all pairs of objects, of the product of
an entry of one matrix and the entry of a second matrix at the permuted pair.
Hubert and Schultz (1976) proposed such statistics as a general strategy of
data analysis, gave their mean and variance over all permutations, and
bounded their tails with Cantelli's inequality. The variance of the part of
$d^2_\text{shape}$ that comes from pairs of taxa is a sum of quadratic
assignment statistics, and their moments give it. Cantelli's inequality, the
one-sided form of Chebyshev's inequality, bounds the probability that a
random variable exceeds its mean by $t$ standard deviations by $1/(1 + t^2)$,
for every distribution with that mean and variance. With $V$ the variance of
$d^2_\text{shape}$ under the relabeling, it gives the floor

$$
q_\text{min} = \sqrt{\frac{1 - \delta}{\delta}} \, \frac{\sqrt{V}}{E_0}.
$$

Three parts are not derived, and the derivation names them: a remainder of
$V$ (the terms for three and four taxa, the parts from lengths only, and the
change of $s_T$ under a relabeling of a sample that is not every quartet),
the offset of the mean $b = E_0 - E[d^2_\text{shape}]$, which the floor sets
to 0 by declaration, and $\delta$, which is a declared level. A normal
approximation in place of Cantelli's inequality would give a lower floor.
Hoeffding (1951) proved a combinatorial central limit theorem: a linear
statistic of a random permutation, a sum of one matrix entry per object, is
asymptotically normal. That theorem does not cover the quadratic statistic
here, so Hifuku uses the Cantelli floor. The
library computes $V$ from groups of scaled lengths, at most
`QUARTET_FLOOR_BINS` groups for each tree, exact up to that number of
distinct lengths.

### 7.2 One sample for the trees placed together

The walkers of one gene on one chart, and the chart's three anchors, are
compared on one sample $Q$, drawn from the placement taxa: the taxa that the
gene shares with all three anchors. The three anchor distances are measured
again on the same sample. So the distances of its walkers and the anchor
distances embed together in one Euclidean space (Section 3.2), and each
walker's position is its projection on the plane of the anchors. One chart
has one anchor triangle.
The chart search measures each of its three sides on the taxa that its
anchor pair shares. The placement of a gene measures the three sides again
on the placement taxa of the gene, so they differ slightly from the sides of
the chart search. The positions are barycentric, and the barycentric
coordinates of every gene of a chart are drawn in the triangle of the chart
search, which all genes of the chart share. The branch score already
measures each distance on the taxa of its own pair, so the genes of one
chart see slightly different metrics with either metric.

The sample is a uniform random order of all quartets of the taxon set, read
as a prefix, and the same taxon set always gets the same sample (Section
9.3). A gene whose placement taxa on a chart number fewer than
`QUARTET_MIN_TAXA` is not placed on that chart. That floor is measured, not
derived.

The chart search measures each anchor pair on a sample from the taxa that the
pair shares. That distance matrix can be slightly non-Euclidean, which is
acceptable for ranking. The chart search, the quality floor and ordination of
stored trees use samples of `QUARTET_N` quartets.

### 7.3 The sample size $N_g$ of each gene

A gene is placed from a sample of $N_g$ quartets, chosen from the spread of
that gene. A sample drawn without replacement from a finite population has a
smaller variance than one drawn with replacement, because no unit is drawn
twice. The factor $(Q - N)/(Q - 1)$ that expresses this is the
finite-population correction. Horvitz and Thompson (1952) gave the estimator
of a population total, and its variance, for samples drawn without
replacement with unequal probabilities of selection. Their result with equal
probabilities is the case used here: $N$ quartets drawn without replacement
from all $Q = \binom{m}{4}$ quartets of $m$ taxa give a sample mean with
variance $\sigma^2 (Q - N)/(N (Q - 1))$. To first order,
with the triangle held fixed, each barycentric coordinate of a tree is the
sample mean of a fixed value per quartet, so coordinate $i$ has standard
deviation

$$
\sigma_i \sqrt{\frac{Q - N}{N (Q - 1)}},
$$

with $\sigma_i^2$ the variance of that value over all quartets. When the
survey sets up a gene, it estimates $\sigma_i$ on a pilot sample of
`QUARTET_N` quartets, at the gene's neighbor-joining tree. $N_g$ is the
smallest $N$ at which the error of each coordinate is at most the cell side
$h$:

$$
N_g = \frac{Q B}{B + Q - 1}, \qquad B = \Big(\frac{\sigma_i}{h}\Big)^2,
$$

for the larger of the two coordinates. When $Q$ is more than `QUARTET_N`,
the samples of one taxon set are prefixes of each other, so the placement
sample is the first $N_g$ quartets of the pilot. When $Q$ is at most
`QUARTET_N`, the pilot holds every quartet, and a placement sample of fewer
than $Q$ quartets is its own draw of $N_g$ quartets, not the start of the
pilot.
`QUARTET_N` is a cap: a declared limit of cost, from the time of the quartet
phase of a CUDA walk step. When a gene needs more than the cap, the survey
uses the cap and warns, with the $N$ that the gene would need. When the taxa
give at most $N_g$ quartets, every quartet is used. $N_g$ is a deterministic
function of the gene's taxa, its tree, the anchors, $k_F$, the cell and the
cap. It is stored with each survey record and checked against a computation
on load.

The first-order rule is not reliable at a very small sample. The scaled
length divides by a sample mean, so a squared distance on a sample is a ratio
estimator. To second order, coordinate $i$ moves by a quadratic form
$\tfrac{1}{2} \zeta^\top H_i \zeta$ in the deviations $\zeta$ of four kinds of
sample mean: the total quartet length over its mean, of the tree and of each
anchor, and the slope of each divergence in $\ln x$. With $C$ the covariance
of those values over all quartets and the finite-population factor
$\eta^2 = (Q - N)/(N(Q - 1))$, the deviations have covariance $\eta^2 C$.
Hájek (1960) studied simple random sampling from a finite population, and
found when the sample mean is asymptotically normal. As $N$ and $Q - N$ grow,
the sample means have a limiting normal distribution if and only if each kind
of value meets the Lindeberg condition: no small set of extreme values may
carry a share of the variance that stays bounded away from zero. Isserlis
(1918) gave the product moments of a multivariate normal distribution: the
odd moments are zero, and each fourth moment is a sum of products of
covariances. When the deviations are taken as normal, these moments give the
second-order term a
root mean square of $\tfrac{1}{2} \eta^2 R_i$, with

$$
R_i^2 = (\operatorname{tr} H_i C)^2 + 2 \operatorname{tr}(H_i C H_i C).
$$

Against the first-order error $\sigma_i \eta$, its share is
$\eta R_i / (2 \sigma_i)$, which grows as $N$ falls. $N_g$ is therefore also
at least the size at which this share is at most $\varepsilon$, with
$\varepsilon$ = `QUARTET_SECOND_ORDER_TOLERANCE`, a declared tolerance. The
odd moments are zero, so the first- and second-order terms are uncorrelated,
and at a share $s$ the whole error is $\sigma_i \eta \sqrt{1 + s^2}$. The
normal form of the deviations is the limit for a large sample, and is an
approximation at a small one.

### 7.4 The cell

The resonant cell of the branch score rests on the step of its topology term
at each interchange, and does not apply to the quartet metric. For a quartet
framework, `cell = "auto"` resolves to `ARCHIVE_CELL`, and each gene's $N_g$ is
chosen so that its position error matches that cell. An explicit cell is
accepted. A comparison of a quartet survey with a branch-score survey must
state the cell of each.

## 8. Rounding error

The CPU computes the metric in float64 and is the reference. The CUDA and
WGSL engines compute the quartet columns and the divergences in float32, and
place the tree in float64 (CUDA) or in float-float arithmetic (WGSL). Higham
(2002) sets out the standard model of floating-point arithmetic, in which each
operation is exact up to a relative error of at most the unit roundoff, and
derives from it the error bounds of sums, products and common algorithms. In
that model, the error of a computed squared distance has one bound for every
precision, with the parameters of the arithmetic as free symbols: the unit
roundoff, the errors of division, square root, exponential and logarithm, and
the depth of the reductions. The values of those parameters come from the
GNU C library manual for the float64 host, from the WGSL specification for a
float32 device, and from the CUDA programming guide, whose tables put the
CUDA float32 functions within the WGSL figures. The reduction depth of a
device follows from $N_g$ and the thread count. `hifuku.precision` gives the
bound of a squared distance, of a distance, and of each barycentric
coordinate, and the tests that compare the engines take their tolerances
from it.

The host computes the divergence term of each type with a `log1p` form. WGSL
has no `log1p`, so a device computes $a \ln(2a/(a + b))$, and sets the term to
exactly 0 at $a = 0$ and at $a = b$, where the exact term is 0. The scale, the
reductions, the rate term and the step from $d^2$ to $d$ are bounded
rigorously. The evaluation of the distributions, of one divergence and of
$H^2$ is bounded to first order in the rounding errors.

## 9. Implementation

### 9.1 Selecting the metric

A framework selects the metric with `metric` in its plan, and `hifuku run`
and `hifuku charts` with `--metric quartet` or `--metric branch_score`. A
stored file that names no metric is a branch-score file.

### 9.2 The quartet column of a tree

The type, central length and pendant length of a quartet together form its
column, and each engine finds the column from bit values. Leaf $a$ has value
1, $b$ has 2, $c$ has 4 and $d$ has 8, every other leaf has 0, and an internal
node has the bitwise OR of its children. The edge above a node is central
when its value has two bits set, and that value names the pair below it, so
the type. An edge whose value has one or three bits set is pendant. Each
engine climbs from each of the four leaves up the parent pointers and sets the
leaf's bit at each node that it reaches, which gives each node the value of
this pass. The cost of a column is then proportional to the depth of the four
leaves, not to the size of the tree. A quartet drawn from a subset of the taxa
of a tree has the same column in the tree restricted to that subset, so the
column needs no masked leaves.

### 9.3 The sample seed

The sample is a uniform random order of all quartets of the taxon set, read as
a prefix. Its seed is SplitMix64 of the sorted global indices of the taxa,
mixed with `QUARTET_SALT`. The same taxon set always gets the same sample, on
every engine and in every later analysis, so the sample is not stored.

### 9.4 The framework build in the browser

The framework itself, not only a survey, can be built by two programs. The
browser page has a build that computes $k_F$, the anchor distances, the
qualities, the floors, the charts, the assignment of each gene and $N_g$ with
the same quartet samples and the same rules as Python. Two float64 readings of
$k_F$, of the mean lengths of an anchor, of the quality and of the floor
differ by at most the bounds of `hifuku.precision`
(`quartet_scale_constant_error`, `quartet_mean_total_length_error`,
`quartet_mean_central_length_error`, `quartet_quality_error`,
`quartet_floor_error`). The floor bound holds when both readings put each
quartet in the same length group. On the `ncldv_markers` example, the charts
and the assignment of the genes are the same as those of Python. A decision
that is within rounding of its threshold could differ, because the selection
tolerance, the selection order and $N_g$ have no rounding bound. The
framework digest of the page is its own, and is not the digest of the Python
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

!!! info "Derivations"
    - The distinct trees at distance zero, and the interchanges that a sample misses: [`estabrook1985comparison-endres2003metric-quartet-zero-distance.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-endres2003metric-quartet-zero-distance.py).
    - The quartet columns: [`estabrook1985comparison-quartet-columns.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-quartet-columns.py).
    - The resolution mapping: [`tavare1986-quartet-resolution.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/tavare1986-quartet-resolution.py).
    - The scale constant, $x^*$ and the rate term: [`endres2003metric-tavare1986-quartet-scale-and-rate.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-tavare1986-quartet-scale-and-rate.py).
    - The dependence of $d^2$ on $s_T$, and the star tree: [`lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/lin1991divergence-higham2002accuracy-quartet-mean-length-sensitivity.py).
    - The divergence as a metric: [`endres2003metric-lin1991divergence-quartet-jsd.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-lin1991divergence-quartet-jsd.py); the reference forms: [`endres2003metric-hellinger1909begrundung-quartet-reference-forms.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-hellinger1909begrundung-quartet-reference-forms.py).
    - The quality baseline: [`endres2003metric-lin1991divergence-quartet-quality-baseline.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-lin1991divergence-quartet-quality-baseline.py); the Cantelli floor: [`hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/hubert1976quadratic-hoeffding1951combinatorial-quartet-quality-floor.py).
    - Chart placement: [`estabrook1985comparison-quartet-chart-placement.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-quartet-chart-placement.py); the sample size and its second-order floor: [`estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/estabrook1985comparison-horvitz1952generalization-quartet-sample-scaling.py); the step of an interchange: [`endres2003metric-estabrook1985comparison-quartet-nni-step.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/endres2003metric-estabrook1985comparison-quartet-nni-step.py).
    - The rounding error: [`higham2002accuracy-endres2003metric-quartet-rounding.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/higham2002accuracy-endres2003metric-quartet-rounding.py).
    - The chart fidelity from distances: [`venna2001neighborhood-gower1966pcoa-chart-fidelity.py`](https://github.com/ryneches/hifuku/blob/main/docs/theory/algebra/venna2001neighborhood-gower1966pcoa-chart-fidelity.py), section 3.
    - [:material-code-tags: `QuartetMetric`][hifuku.metric.QuartetMetric] · [:material-code-tags: `quartet_sample_size`][hifuku.anchor_triangle.quartet_sample_size] · [:material-code-tags: `quartet_distances`][hifuku.ordination.quartet_distances] · [:material-code-tags: `distance_fidelity`][hifuku.fidelity.distance_fidelity]
