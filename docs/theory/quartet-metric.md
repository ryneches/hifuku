# The Quartet Metric

Hifuku has two tree metrics for its charts. The quartet Jensen-Shannon
metric is the default. The branch-score metric
([Section 3](index.md#3-the-distance-between-trees) of the theory overview) is the
second. The quartet metric is built on quartets of taxa, it uses
both the topology and the relative branch lengths of a tree, and it has the
form of an entropy. Smith (2022) compares topological tree distances on the
tree spaces of 128 data sets. The Robinson-Foulds distance performs poorly in
most of his tests. The Euclidean vector distances that he tests (the path,
Kendall-Colijn and split size vector distances, all topological) map with
little distortion because they discard information about the relationships.
He recommends the quartet and the information-theoretic distances. Smith
states that he does not consider distances that use branch lengths, so his
study does not evaluate the branch score or this metric as such. The quartet
metric takes its topological part from the quartet comparison that he
recommends, and adds the relative branch lengths of each tree.

A framework selects the metric with `metric` in its plan, and `hifuku run`
and `hifuku charts` with `--metric quartet` or `--metric branch_score`. A
stored file that names no metric is a branch-score file. The quartet metric
does the
same two jobs as the branch score. During a survey it gives the distance from
each walker's tree to the three anchors of a chart, which sets the walker's
place on the chart and so its niche. After a survey it gives distances between
stored trees, for ordination and for the measures of a mapping. The results
of the branch score do not change.

This page gives the definition, the scale, the quality and its floor, the
quartet sample and its size for each gene, and the precision. Each relation is
derived in a script in `docs/theory/algebra/`, linked below. The measurements
behind the design choices, and a survey of the *Nucleocytoviricota* core genes
with each metric, are in the study
[`quartet-metric`](../studies/quartet-metric/README.md).

## 1. Definition

### 1.1 The quartet column of a tree

Four taxa $q = \{a, b, c, d\}$ induce in a tree $T$ a quartet tree with one
central edge and four pendant edges. The quartet has one of three resolved
types, $ab|cd$, $ac|bd$ or $ad|bc$ (Estabrook et al. 1985), and a central
length $c_q$: the sum of the lengths of the edges of $T$ on the path between
the two pairs. Its pendant length $p_q$ is the sum of the lengths of the other
edges of the quartet tree. A quartet with $c_q = 0$ is unresolved, and needs
no special case.

The column of $q$ is found from bit values. Leaf $a$ has value 1, $b$ has 2,
$c$ has 4 and $d$ has 8, every other leaf has 0, and an internal node has the
bitwise OR of its children. The edge above a node is central when its value
has two bits set, and that value names the pair below it, so the type. An
edge whose value has one or three bits set is pendant. Each engine climbs
from each of the four leaves up the parent pointers and sets the leaf's bit at
each node that it reaches, which gives each node the value of this pass. The
cost of a column is then proportional to the depth of the four leaves, not to
the size of the tree.
A quartet drawn from a subset of the taxa of a tree has the same column in
the tree restricted to that subset, so the column needs no masked leaves.

### 1.2 The scale: $s_T$ and $k_F$

The metric reads a central length relative to the lengths of its own tree:

$$
x_q = k_F \, \frac{c_q}{s_T}, \qquad
s_T = \frac{1}{N} \sum_{q \in Q} (c_q + p_q),
$$

with $Q$ the sample of $N$ quartets and $s_T$ the mean total quartet length of
$T$ over it. $s_T$ is computed again, exactly, at every evaluation on every
engine. A global rescaling of $T$ does not change any $x_q$, so it does not
change any distance from $T$. When every internal edge shrinks by one factor,
each $x_q$ goes to 0 and the tree goes continuously to the star tree.

The scale constant is

$$
k_F = x^* \, r_F, \qquad
r_F = \Big( \prod_{A} \frac{s_A}{\bar c_A} \Big)^{1/|A|},
$$

with $r_F$ the geometric mean over the anchor tree $A$ of every gene of the
framework $F$, each on its own sample, of the ratio of its mean total quartet
length $s_A$ to its mean central length $\bar c_A$. $x^* = 1.7737\ldots$
(`hifuku.precision.QUARTET_X_STAR`) is the value of $x$ at which the Fisher
information of the quartet distribution with respect to $\ln x$ is largest, so
where a relative change of length moves the distribution most. It is the
positive root of $(x - 2) e^x + 4/3 = 0$, which is
$2 + W_0(-4 / (3 e^2))$, with $W_0$ the principal branch of the Lambert $W$
function. With $k_F$, a quartet of an
anchor at its mean central length sits near $x^*$. $k_F$ is computed once,
when the framework is built and before the chart search, and is stored in the
framework and its digest. A framework with an anchor of $\bar c_A = 0$ is
refused. The denominator $s_T$, the geometric mean and the choice of $x^*$ are
declared choices, and the derivation says so.

### 1.3 The resolution mapping

Each tree gives each quartet a distribution over its three types:

$$
\pi_T(q)[\tau_q] = f(x_q), \qquad
\pi_T(q)[\text{each other type}] = \frac{1 - f(x_q)}{2}, \qquad
f(x) = 1 - \tfrac{2}{3} e^{-x}.
$$

$f(0) = 1/3$, so an unresolved quartet has the uniform distribution, and $f$
goes to 1 as $x$ grows. When $x$ is read as a count of expected substitutions
on the central path, the Jukes-Cantor model (Tavaré 1986) gives this form of
$f$ under an idealization that the derivation states. The metric reads $x$ as
the tree-scaled length, which counts no substitutions, so for the metric $f$
is a declared mapping that this reading motivates. The distance is continuous
in every edge length, also when a central length passes through zero at a
nearest-neighbor interchange.

### 1.4 The Jensen-Shannon divergence and the distance

For two trees on one fixed sample $Q$,

$$
d^2_\text{shape}(T_1, T_2) = \frac{1}{N} \sum_{q \in Q}
\mathrm{JSD}\big(\pi_{T_1}(q), \pi_{T_2}(q)\big),
$$

with the Jensen-Shannon divergence of Lin (1991), equal weights, in bits, so
each term lies in $[0, 1]$. The square root of the divergence is a metric that
embeds in a Hilbert space (Endres and Schindelin 2003; Fuglede and Topsøe
2004), and so is the root of a mean over a fixed set of quartets. The distance
is a metric for a fixed sample, and the distances among the trees compared on
one sample embed in Euclidean space. So every anchor triangle and every
placement on one sample is realizable in the plane.

### 1.5 The rate term

An optional term compares the overall rates of the two trees:

$$
H^2 = 1 - \frac{2\sqrt{s_{T_1} s_{T_2}}}{s_{T_1} + s_{T_2}}, \qquad
d^2 = (1 - \rho)\, d^2_\text{shape} + \rho\, H^2 .
$$

$H^2$ is the squared Hellinger distance (Hellinger 1909) between two
exponential distributions with means $s_{T_1}$ and $s_{T_2}$. It depends only
on their ratio, is at most 1, and embeds in a Hilbert space, so the mixture is
again a metric. The branch lengths of Hifuku are substitutions per site, so
$s_T$ is a rate per site and is not divided by the alignment length. $\rho$ is
set by the user, with default 0 (`QUARTET_RHO`). The two terms have different
scales, so $\rho$ is not the importance of the rate.

## 2. The quality and its Cantelli floor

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
share taxa, because one relabeling moves all of them together. The variance
of the part that comes from pairs of taxa is a sum of quadratic assignment
statistics, whose mean and variance over all relabelings are those of Hubert
and Schultz (1976). With $V$ the variance of $d^2_\text{shape}$ under the
relabeling, Cantelli's inequality gives the floor

$$
q_\text{min} = \sqrt{\frac{1 - \delta}{\delta}} \, \frac{\sqrt{V}}{E_0}.
$$

Three parts are not derived, and the derivation names them: a remainder of
$V$ (the terms for three and four taxa, the parts from lengths only, and the
change of $s_T$ under a relabeling of a sample that is not every quartet),
the offset of the mean $b = E_0 - E[d^2_\text{shape}]$, which the floor sets
to 0 by declaration, and $\delta$, which is a declared level. A normal
approximation in place of Cantelli's inequality would give a lower floor, but
the combinatorial central limit theorem of Hoeffding (1951) covers a linear
statistic and not the quadratic one, so Hifuku uses the Cantelli floor. The
library computes $V$ from groups of scaled lengths, at most
`QUARTET_FLOOR_BINS` groups for each tree, exact up to that number of
distinct lengths.

## 3. The sample and the sample size of each gene

### 3.1 One sample for the trees placed together

The walkers of one gene on one chart, and the chart's three anchors, are
compared on one sample $Q$, drawn from the placement taxa: the taxa that the
gene shares with all three anchors. The three anchor distances are measured
again on the same sample. So the distances of its walkers and the anchor
distances embed together in the plane. One chart has one anchor triangle.
The chart search measures each of its three sides on the taxa that its
anchor pair shares. The placement of a gene measures the three sides again
on the placement taxa of the gene, so they differ slightly from the sides of
the chart search. The positions are barycentric, and the barycentric
coordinates of every gene of a chart are drawn in the triangle of the chart
search, which all genes of the chart share. The branch score already
measures each distance on the taxa of its own pair, so the genes of one
chart see slightly different metrics with either metric.

The sample is a uniform random order of all quartets of the taxon set, read
as a prefix. Its seed is SplitMix64 of the sorted global indices of the taxa,
mixed with `QUARTET_SALT`. The same taxon set always gets the same sample, on
every engine and in every later analysis, so the sample is not stored. A gene
whose placement taxa on a chart number fewer than `QUARTET_MIN_TAXA` is not
placed on that chart. That floor is measured, not derived.

The chart search measures each anchor pair on a sample from the taxa that the
pair shares. That distance matrix can be slightly non-Euclidean, which is
acceptable for ranking. The chart search, the quality floor and ordination of
stored trees use samples of `QUARTET_N` quartets.

### 3.2 The sample size $N_g$ of each gene

A gene is placed from a sample of $N_g$ quartets, chosen from the spread of
that gene. $N$ quartets drawn without replacement from all $Q = \binom{m}{4}$
quartets of $m$ taxa give a sample mean with variance
$\sigma^2 (Q - N)/(N (Q - 1))$ (Horvitz and Thompson 1952). To first order,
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
As $N$ and $Q - N$ grow, the sample means of a sample without replacement
have a limiting normal distribution, if and only if each kind of value meets
the Lindeberg condition (Hájek 1960). When the deviations are taken as
normal, their odd moments are zero and their fourth moments are sums of
products of covariances (Isserlis 1918). The second-order term then has a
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

### 3.3 The cell

The resonant cell of the branch score rests on the step of its topology term
at each interchange, and does not apply to the quartet metric. For a quartet
framework, `cell = "auto"` resolves to `ARCHIVE_CELL`, and each gene's $N_g$ is
chosen so that its position error matches that cell. An explicit cell is
accepted. A comparison of a quartet survey with a branch-score survey must
state the cell of each.

## 4. Precision

The CPU computes the metric in float64 and is the reference. The CUDA and
WGSL engines compute the quartet columns and the divergences in float32, and
place the tree in float64 (CUDA) or in float-float arithmetic (WGSL). The
error of a computed squared distance has one bound for every precision, with
the parameters of the arithmetic as free symbols: the unit roundoff, the
errors of division, square root, exponential and logarithm, and the depth of
the reductions (Higham 2002). The values of those parameters come from the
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
    - Smith, M. R. (2022). Robust analysis of phylogenetic tree space. *Systematic Biology*, **71**(5), 1255-1270. The comparison of topological tree distances, and the recommendation of the quartet and information-theoretic distances.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/sysbio/syab100) · [:material-note-text-outline: Smith 2022](literature/smith2022robust.md)
    - Estabrook, G. F., McMorris, F. R., & Meacham, C. A. (1985). Comparison of undirected phylogenetic trees based on subtrees of four evolutionary units. *Systematic Zoology*, **34**(2), 193-200. The quartet and its three types.
    - [:material-lock: DOI](https://doi.org/10.2307/2413326)
    - Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, **17**, 57-86. The resolution mapping.
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md)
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
