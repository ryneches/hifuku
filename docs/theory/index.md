# Theory

Hifuku draws a navigational map of a gene's phylogenetic likelihood landscape
over a shared two-dimensional chart of tree space. It is a survey, not an
optimizer and not a posterior estimator: the aim is to show where the
reasonably-likely trees lie and how they connect. The elevation of the map is
the alignment log-likelihood, computed directly for each tree.

The map joins two fields whose vocabularies overlap in a way that can mislead.
Phylogenetics models how sequences evolve along a tree. The search that fills
the map is a quality-diversity algorithm, MAP-Elites, which grew out of
evolutionary computation and therefore borrows biology's own words: it has a
population, it applies mutation and selection, it keeps the fittest, and it
speaks of genomes, parents, offspring, and lineages. In Hifuku these are terms
for a search over candidate trees, not claims about the biological evolution
those trees describe. The likelihood the search maximizes is a statistical
quantity, not an organism's reproductive success; a "mutation" in the search is
an edit to a candidate tree, not a modeled substitution in a sequence. The
danger here is the reverse of the usual cross-field problem: the two fields do
not use different words for the same idea, they use the same words for
different ideas. This page keeps the biological meaning as the default and
marks the algorithmic meaning wherever a word could be read both ways.

!!! warning "The same words, two meanings"
    Quality-diversity search descends from evolutionary computation, so it
    names its parts after biology. In this page the biological meaning is the
    default; the algorithmic meaning is used only for the mechanics of the
    search, and the table below is the key.

    | Word | The science (default) | The search (MAP-Elites) |
    | - | - | - |
    | evolution | the substitution process along a tree | the mutate-and-select loop over candidate trees |
    | mutation | a modeled sequence substitution | a tree move: NNI, SPR, branch slide, branch scale |
    | fitness, performance | reproductive success (not modeled here) | the alignment log-likelihood of a candidate tree |
    | population | the taxa and sequences under study | the archive of elite trees |
    | parent, offspring | ancestor and descendant organisms | a candidate tree and the varied copy made from it |
    | lineage | a line of descent among organisms | the chain of successive elite variants in the search |

    One rule carries the convention: if a quantity is the measured
    log-likelihood or part of the substitution model, it is the science; if it
    only steers the search, it is the algorithm.

The rest of this page develops the design from the top down. Section 1 states
the search stance (illumination, not optimization). Section 2 gives the survey
algorithm that fills the map and the rule that halts it. Sections 3 and 4
define the elevation: the alignment log-likelihood and the substitution model
it rests on. Sections 5 through 8 build the horizontal axes: the tree metric,
the three-anchor chart, the out-of-plane residual, and the rendered surface.
Section 9 explains how many genes share one frame.

---

## 1. Illumination, not optimization

Most phylogenetic inference is optimization: it returns the single
highest-likelihood tree, or a posterior sample concentrated near it, and
discards the rest of the search. An **illumination algorithm** does something
different. Given a low-dimensional space of features chosen by the user, which
Mouret and Clune call a *feature space*, it returns the highest-performing
solution in each region of that space, so the output is a map of how performance
varies across the space rather than a single point
(Mouret and Clune 2015). Mouret and Clune call the result a phenotype-fitness
map: for every combination of the chosen features, it reports the best solution
that has those features and how good it is.

Hifuku applies this stance to phylogenetics. The feature space is a
two-dimensional chart of tree space (Section 6). The performance is the alignment
log-likelihood (Section 3). The survey keeps the best tree in each region of the
chart, so the result is a map of the likelihood landscape: not just the peak, but
the elevation everywhere the survey reached and the shape of the terrain between
peaks. This is the quality-diversity view of search: keep a diverse archive of
high performers rather than one winner.

The likelihood landscape over tree space can hold several high-likelihood
topologies separated by regions of lower likelihood. An optimizer reports one of
them. A survey reports every one it reaches, together with the elevation of the
ground between them, from which a reader can judge how well resolved a phylogeny
is and where the support is divided.

!!! info "Sources"
    - Mouret, J.-B., & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv:1504.04909*. Section 2 (optimization versus illumination); Figure 1 (the phenotype-fitness map).
    - [:material-lock-open-variant: DOI](https://doi.org/10.48550/arXiv.1504.04909)
    - [:material-note-text-outline: Mouret & Clune 2015](literature/mouret2015mapelites.md)

---

## 2. The elite-archive survey

The map is filled by an elite-archive survey, the MAP-Elites algorithm of Mouret
and Clune (2015). An **elite**, in their vocabulary, is the best solution found so
far in one **niche**, their term for a cell of the feature space. Here the elite
is the best tree found so far in one niche, and the archive is the map from niche
to elite. A niche is a square cell of the barycentric chart, and the filled
niches form the map's footprint. On the host the grid is unbounded, so every
chart point has a niche. On the device the grid is a fixed allocation around the
anchors: a candidate outside it is counted as off the chart and not stored, and a
niche beyond the capacity of the tree pool is dropped. The survey reports both
counts. The allocation is a bound on memory, not on the domain; the
log-likelihood gate (Section 2.1) stops the fill inside it.

!!! figure "The footprint of an archive"

    ![The explored region of each NCLDV survey on the anchor triangle of its chart, one panel per gene](figures/move-mix-explored-region.png){ loading=lazy }

    The edge of the filled niches (lines) and the niche of the best tree
    (circles) of each of 60 NCLDV surveys at its stop, on the anchor triangle
    of the chart in Cartesian chart coordinates, one panel per gene. Each
    corner carries the name of its anchor gene. Two of the genes are anchors of
    the chart, and their footprints reach their own corners. The other two lie
    inside the triangle. The three move mixes, in color, trace nearly the same
    region. Data: `datasets/move-mix/explore-20261124T041851Z`.

    [:material-file-pdf-box: PDF](figures/move-mix-explored-region.pdf) · [:material-notebook-outline: `notebooks/move_mix_explore.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/move_mix_explore.py)

The survey follows the MAP-Elites loop. Each of its three roles has a direct
phylogenetic reading:

- **Feature descriptor** `b(T)`. A tree is located on the chart by its
  barycentric coordinate (Section 6), which selects its niche. The chart
  projection is many-to-one: distinct trees can share a niche, just as distinct
  genomes share a cell in Mouret and Clune's formulation.
- **Performance** `f(T)`. The alignment log-likelihood, computed exactly by the
  Felsenstein recursion (Section 3). Larger is better.
- **Variation**. One tree move applied to a copy of the selected elite: a
  nearest-neighbor interchange, a subtree prune-and-regraft, a branch slide, or a
  branch scale (the same move mix used elsewhere in Hifuku).

Starting from the anchor trees and any supplied start trees, the loop repeats:
select a random occupied niche, vary its elite, evaluate the varied tree's niche
and log-likelihood, and place it when its niche is empty or when it beats the
incumbent. The host draws each walker's parent from the niches occupied at the
start of its pass, so with the default of one walker every variation sees the
archive as it stands. The device draws the parents of a whole batch of passes
when the batch begins, so a niche found during a batch becomes a parent only in
the next one. There is no bias potential, no
temperature, and no acceptance ratio.
Placement is a pure keep-if-better rule, which is what makes the recorded
elevation the measured log-likelihood and nothing else.

In Mouret and Clune's formulation a genome is decoded into a phenotype before the
phenotype is scored. Hifuku has no such indirection: the object varied and the
object scored are the same tree, a direct encoding. Mouret and Clune observe that
most elites are found by varying an elite that already sits near them on the
chart, yet the chains of successive variants traverse large regions of the
feature space. The diverse archive therefore acts as a reservoir of stepping
stones: a high-likelihood tree in one region seeds the discovery of
high-likelihood trees in regions a single local search would not reach.

### 2.1 The log-likelihood gate

A survey of a likelihood landscape has no interest in the vast low-likelihood
interior of tree space. Hifuku bounds the surveyed domain with a log-likelihood
gate. A variation creates a new niche only when its tree scores within a margin
of the best tree found so far (a relative gate that follows the running best), or
at or above a fixed floor (an absolute gate, useful for holding a common domain
across genes). The gate bounds exploration by likelihood rather than by the grid,
so the filled footprint is the reasonably-likely region and not the whole chart.

A log likelihood is a sum over sites, so the margin scales with the square root
of the site count. Kishino and Hasegawa estimate the variance of a difference of
log likelihoods as the site count times the per-site variance of the
log-likelihood ratio, which puts its standard error on that scale. The
coefficient sits well above the width of a confidence interval, because the gate
bounds where a survey may go rather than reporting which trees the data can
separate. An archive compares thousands of topologies at once, and the selection
bias that follows from taking a maximum over them is the reason the archive is
read as a map of the region reached rather than as a confidence set.

!!! info "Sources"
    - Kishino, H., & Hasegawa, M. (1989). Evaluation of the maximum likelihood estimate of the evolutionary tree topologies from DNA sequence data, and the branching order in Hominoidea. *Journal of Molecular Evolution*, **29**(2), 170-179.
    - [:material-lock: DOI](https://doi.org/10.1007/BF02100115)
    - Shimodaira, H., & Hasegawa, M. (1999). Multiple comparisons of log-likelihoods with applications to phylogenetic inference. *Molecular Biology and Evolution*, **16**(8), 1114-1116.
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a026201)
    - Shimodaira, H. (2002). An approximately unbiased test of phylogenetic tree selection. *Systematic Biology*, **51**(3), 492-508.
    - [:material-lock: DOI](https://doi.org/10.1080/10635150290069913)
    - [:material-note-text-outline: Kishino & Hasegawa 1989](literature/kishino1989logl.md) · [:material-note-text-outline: Shimodaira & Hasegawa 1999](literature/shimodaira1999logl.md) · [:material-note-text-outline: Shimodaira 2002](literature/shimodaira2002au-test.md)
    - The square-root scaling of the margin, and the per-site standard deviation at which a margin \( c\sqrt{n} \) equals the 95% half-width of the source's equation 13, are derived in `docs/theory/algebra/kishino1989logl-margin-scaling.py`.

### 2.2 The halt

Pugh, Soros and Stanley (2016) measure a quality-diversity run by its
**QD-score**, the sum over all niches of the best performance in each, with
every niche of equal weight. Hifuku measures each elite log-likelihood above
the lowest elite the survey has held, so every term is zero or more. At each
checkpoint the survey records the sum $S$ and the count $N$ of the elite
log-likelihoods, and their running minimum $m$. The QD-score is
$Q = S - N m$, with $m$ taken from the later of any two checkpoints compared.

The survey halts on the growth of the QD-score. At a checkpoint at $v$
variations, let $h$ be the earlier checkpoint whose variation count $v_h$ is
nearest $v/2$. The survey halts when

$$
\beta(v) = \frac{\log_2 \left( Q_v / Q_h \right)}{\log_2 \left( v / v_h \right)} \leq \tau ,
$$

so that a doubling of effort multiplies the QD-score by $2^{\tau}$ or less, and
when $\beta(v_h) \leq \tau$ as well, so that the low reading holds across two
consecutive doublings and a one-doubling stall of growth does not halt the
survey. The growth exponent $\beta$ has no unit, so one threshold `qd_tau`
serves every gene. The default is $\tau = 0.25$.

!!! figure "The halt on 15 surveys of one gene"

    ![The QD-score and its growth exponent at every checkpoint of 15 surveys of one gene](figures/halt-qd-growth-one-gene.png){ loading=lazy }

    The QD-score $Q$ (left) and its growth exponent $\beta$ (right) at every
    checkpoint of the surveys of the NCLDV gene capsid-polinto, colored by the
    share of topological moves. $Q$ bends over on logarithmic axes as the
    archive settles, and $\beta$ falls with it. Open diamonds mark where
    $\tau = 0.25$ halts each survey, and circles where $\tau = 0.1$ halts it.
    The [halt page](halt.md#4-the-rule) shows the same figure for four genes.

    [:material-file-pdf-box: PDF](figures/halt-qd-growth-one-gene.pdf) · [:material-notebook-outline: `notebooks/halt_rule.py`](https://github.com/ryneches/hifuku/blob/main/notebooks/halt_rule.py)

A guard keeps the rule from a chance early stop. The rule judges no checkpoint
before four times the variations of the first checkpoint, which is two
doublings of effort. A benchmarking override runs the full budget regardless.

When the budget ends before the halt, the survey stops with
`converged = False` and issues a `RuntimeWarning`. The warning gives $\beta$,
$\tau$ and the variations spent. It also gives the variations at which the
survey would halt under each of three accumulation functions fitted to the
survey's own history. The three disagree when extrapolated, so the warning
reports them as a range and not as an estimate.

The rate rule is an option (`halt_rule = "rate"`). It halts when two
trailing-window rates fall to or below their thresholds. The coverage rate is
the new niches per checkpoint as a fraction of the filled count. The precision
rate is the mean elite gain per niche per checkpoint as a fraction of the
elite log-likelihood range. These follow the coverage and precision measures
of Mouret and Clune.

The [halt page](halt.md) gives the reasons for each part of the rule: why a
rate and not a predicted end point, why the guard, and why the projections are
a range.

The halt decides when a survey stops, not what its archive holds at that point.
[Datums and shorelines](datum.md) gives the scale on which the elites of an
archive are compared: each elite's height below the archive's best tree in units
of its own Kishino-Hasegawa standard error. It also gives the test for whether an
archive is complete at a level (its shorelines) and the range of levels at which
a study's archives can be compared (the datum range). The survey log reports the
shoreline in its closing line.

!!! info "Sources"
    - Pugh, J. K., Soros, L. B., & Stanley, K. O. (2016). Quality diversity: A new frontier for evolutionary computation. *Frontiers in Robotics and AI*, **3**, 40. Section 1; the QD-score.
    - [:material-lock-open-variant: DOI](https://doi.org/10.3389/frobt.2016.00040)
    - Soberón M., J., & Llorente B., J. (1993). The use of species accumulation functions for the prediction of species richness. *Conservation Biology*, **7**(3), 480-488.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1046/j.1523-1739.1993.07030480.x)
    - Mouret, J.-B., & Clune, J. (2015). *arXiv:1504.04909*. Figure 2 (the MAP-Elites pseudocode); Section 5 (global performance, reliability, precision, coverage).
    - [:material-lock-open-variant: DOI](https://doi.org/10.48550/arXiv.1504.04909)
    - [:material-note-text-outline: Pugh et al. 2016](literature/pugh2016quality.md) · [:material-note-text-outline: Soberón & Llorente 1993](literature/soberon1993accumulation.md) · [:material-note-text-outline: Mouret & Clune 2015](literature/mouret2015mapelites.md) · [:material-note-text-outline: The QD-score halt](halt.md)
    - The growth exponent of the three accumulation functions is verified in `docs/theory/algebra/soberon1993accumulation-growth-exponent.py`.
    - [:material-code-tags: `run_archive`][hifuku.archive.run_archive] · [:material-code-tags: `EliteArchive`][hifuku.archive.EliteArchive] · [:material-code-tags: `run_archive_gpu`][hifuku.gpu_walk.run_archive_gpu]
    - [:material-code-tags: `nni_move`][hifuku.moves.nni_move] · [:material-code-tags: `spr_move`][hifuku.moves.spr_move] · [:material-code-tags: `branch_slide_move`][hifuku.moves.branch_slide_move] · [:material-code-tags: `branch_scale_move`][hifuku.moves.branch_scale_move]
    - [:material-code-tags: `qd_halts`][hifuku.halt.qd_halts] · [:material-code-tags: `budget_message`][hifuku.halt.budget_message] · [:material-code-tags: `windowed_rates`][hifuku.driver.windowed_rates]

---

## 3. Phylogenetic likelihood: the elevation

The elevation of the map is the likelihood of a tree: the probability of the
aligned sequence data given that tree, its branch lengths, and a substitution
model. Computing it naively would require summing over all ancestral character
states at every internal node at once, a cost that grows exponentially with tree
size. Felsenstein (1981) showed that a dynamic-programming pass reduces this to
linear time: because the tree is acyclic, partial likelihoods can be computed
from tips to root, each internal node depending only on its children.

### 3.1 The pruning recurrence

The *conditional* (or *partial*) likelihood \( \mathcal{L}_k(x) \) at internal
node \( k \) is the probability of the data in the subtree rooted at \( k \),
given that the state at \( k \) is \( x \). It satisfies:

$$\mathcal{L}_k(x)
= \prod_{c \in \mathrm{children}(k)}
  \left[\sum_y P(x \to y,\, t_c)\, \mathcal{L}_c(y)\right]$$

where \( P(x \to y,\, t_c) \) is the transition probability over branch length
\( t_c \) (Section 4). For a tip, \( \mathcal{L}_\mathrm{tip}(x) = 1 \) when
\( x \) is the observed character and 0 otherwise (a uniform vector for ambiguity
codes). Weighting the root partials by the stationary frequencies and summing
gives the full likelihood:

$$L = \sum_{x} \pi_{x}\,\mathcal{L}_{\mathrm{root}}(x)$$

!!! info "Sources"
    - Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*, **17**(6), 368-376. Pruning recursion Eq. (4), root likelihood Eq. (5), p. 370.
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - [:material-note-text-outline: Felsenstein 1981](literature/felsenstein1981.md)
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood] · [:material-code-tags: `log_likelihood_gpu`][hifuku.gpu_pruning.log_likelihood_gpu]

### 3.2 Per-node rescaling

Partial likelihoods shrink as the recursion moves toward the root, and in
float32 they can fall below the smallest representable value before the final
summation. Hifuku rescales at each internal node. After a node's children are
combined, the partials of each pattern are divided by their maximum over states,
and the logarithm of that maximum is added to a per-pattern accumulator:

$$\mathcal{L}_k^*(x,\,p) = \frac{\mathcal{L}_k(x,\,p)}{M_{k,p}}, \qquad
M_{k,p} = \max_x \mathcal{L}_k(x,\,p), \qquad
\ell_p \mathrel{+}= \log M_{k,p}$$

A pattern whose maximum is at or below a floor (`_RESCALE_THRESHOLD`) is not
divided, so a node whose partials are all zero is left as it is. Each factor
\( M_{k,p} \) divides every partial of node \( k \), and the recursion is linear in
the partials of each child, so the factors pass to the root as a product. The
site log-likelihood is then

$$\ell_p^{\mathrm{site}} = \log\!\left(\sum_x \pi_x \mathcal{L}_r^*(x,\,p)\right) + \ell_p .$$

Hifuku holds the partials in float32 and accumulates \( \ell_p \) in float64, so
the dynamic range of the final sum is preserved without float64 partials.

!!! info "Sources"
    - The identity for the site log-likelihood is verified in `docs/theory/algebra/felsenstein1981-per-node-rescaling.py`.
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood] · [:material-code-tags: `log_likelihood_gpu`][hifuku.gpu_pruning.log_likelihood_gpu]

### 3.3 Total log-likelihood

Summing the site terms over all \( n_\mathrm{pat} \) alignment patterns, weighted
by their multiplicity \( w_p \):

$$\log P(D \mid T) = \sum_{p=1}^{n_\mathrm{pat}} w_p\, \ell_p^{\mathrm{site}}$$

Pattern compression groups identical alignment columns so that each is evaluated
once. Kobert et al. (2017) show that partials can also be shared among sites
whose characters agree on the taxa below a node, even when the whole columns
differ. Hifuku does not use this.

!!! info "Sources"
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368-376.
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - Kobert, K., Stamatakis, A., & Flouri, T. (2017). Efficient detection of repeating sites. *Systematic Biology*.
    - [:material-lock: DOI](https://doi.org/10.1093/sysbio/syw075)
    - [:material-note-text-outline: Felsenstein 1981](literature/felsenstein1981.md) · [:material-note-text-outline: Kobert et al. 2017](literature/kobert2017.md)
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood]

---

## 4. Substitution models

The transition probability \( P(t) \) in the pruning recurrence comes from a
substitution model: the stochastic process by which characters change along a
branch. Hifuku uses time-reversible models, for which the probability flux from
state \( i \) to state \( j \) in the stationary distribution equals the reverse
flux. Reversibility is the usual assumption of likelihood methods. With branch
lengths free of constraints, it yields the Pulley Principle (Felsenstein 1981):
the likelihood does not depend on where the root is placed on an unrooted tree.

### 4.1 The reversible rate matrix

A time-reversible continuous-time Markov chain has a rate matrix \( Q \) of the
form:

$$Q_{ij} = r_{ij}\,\pi_j \quad (i \neq j), \qquad
Q_{ii} = -\sum_{j \neq i} Q_{ij}$$

where \( r_{ij} = r_{ji} \) are exchangeability parameters (six free values for
four DNA states) and \( \pi \) is the stationary distribution. By convention
\( Q \) is normalized to one expected substitution per unit branch length. The
general four-state reversible model, GTR, leaves all six exchangeabilities free;
JC69 sets them equal and fixes \( \pi_i = 1/4 \).

### 4.2 Eigendecomposition and the transition matrix

Computing \( P(t) = e^{Qt} \) directly at every evaluation would be expensive.
Reversibility gives a faster route: the symmetrized matrix
\( S = D_{\sqrt{\pi}}\, Q\, D_{\sqrt{\pi}}^{-1} \) is symmetric, so it has real
eigenvalues and orthonormal eigenvectors, \( S = U \Lambda U^T \), computed once
per model. The transition matrix follows by rescaling:

$$P(t) = D_{\sqrt{\pi}}^{-1}\; U\, \mathrm{diag}(e^{\lambda_k t})\; U^T\; D_{\sqrt{\pi}}$$

Rows sum to 1 and \( P(0) = I \). All eigenvalues of a valid \( Q \) are
\( \leq 0 \), so entries decay toward the stationary frequencies as \( t \) grows.
For protein data, Hifuku uses empirically derived rate matrices (JTT, WAG, LG),
fixed from large protein databases and substituted at the eigendecomposition
step; the rest of the computation is unchanged.

!!! info "Sources"
    - Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, **17**, 57-86. Matrix exponential Eq. (2.7); reversibility Eqs. (2.11)-(2.13).
    - [:material-bookshelf: WorldCat](https://www.worldcat.org/search?q=lectures+mathematics+life+sciences+tavare+1986)
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368-376. Eq. (7), the closed-form transition probability of the F81 model, which reduces to JC69 when the base frequencies are equal; Appendix (the Pulley Principle).
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md) · [:material-note-text-outline: JTT](literature/jones1992.md) · [:material-note-text-outline: WAG](literature/whelan2001.md) · [:material-note-text-outline: LG](literature/le2008.md)
    - [:material-code-tags: `EigenDecomp`][hifuku.substitution.EigenDecomp] · [:material-code-tags: `gtr`][hifuku.substitution.gtr] · [:material-code-tags: `jc69`][hifuku.substitution.jc69]

---

## 5. The tree metric

The horizontal axes of the map measure distance between trees. Hifuku uses a
normalized branch-score metric that combines branch-length difference with
topological difference under one weight. Two trees are compared on the
\( m \) taxa they share:

$$d^2 = (1 - w)\left(1 - \frac{B}{\sqrt{A\,C}}\right)
      + w\,\frac{\mathrm{RF}}{2m - 6}$$

The length term derives from the branch score of Kuhner and Felsenstein (1994):
the sum, over splits, of the squared differences of the lengths of each split,
which is the squared Euclidean distance between the two trees' split-length
vectors. Later work uses its square root as a distance between trees, the branch
score distance, which the phangorn package computes as `KF.dist`, the
Kuhner-Felsenstein (KF) distance.
Hifuku's length term is a normalized branch score, defined below. Trees are
unrooted, so a branch is a split of the taxa. Each
tree is a vector of split lengths over the splits that appear in either tree,
restricted to the shared taxa, with an absent split counting as zero length.
\( A \) and \( C \) are the squared lengths of the two vectors and \( B \) is
their inner product. The term \( 1 - B/\sqrt{AC} \) is half the squared distance
between the two vectors scaled to unit length: it compares how the two trees
distribute length over their splits, and it does not change when the branch
lengths of either tree are scaled. The **Robinson-Foulds** count (RF) is the
number of splits present in one tree but not the other, the purely topological
distance. For two binary trees on \( m \) taxa it is at most \( 2(m - 3) \), so
the topology term is the fraction of the largest possible disagreement. The
weight \( w \in [0, 1] \) sets topology against branch length: at \( w = 0 \)
the metric is the length term alone, at \( w = 1 \) it is the topology term
alone.

Both terms lie in \( [0, 1] \) for every pair of trees, whatever the taxon
count, so \( w \) means the same thing on every data set and no two trees are
further apart than 1. The GPU computes the RF term from a shared-split count
with a root-pair deduplication, folded into the squared distance in every
kernel, and matches the CPU reference.

On one taxon set, \( d^2 \) is the squared distance between two concatenated
vectors: the unit-length split-length vector scaled by \( \sqrt{(1 - w)/2} \),
and the split-indicator vector scaled by \( \sqrt{w/(2m - 6)} \). So on any set
of trees over one taxon set \( d \) is a Euclidean distance, and by Gower's
condition the double-centered matrix of \( -d^2/2 \) is positive semi-definite.
Trees on different taxon sets, compared pair by pair on the taxa each pair
shares, are not covered: pairwise restriction can break the identity of
indiscernibles and the triangle inequality.

Alongside each distance the metric returns a **saturation score**
\( B_\mathrm{frac} \in [0, 1] \): 1 for identical trees, near 0 when the two
trees share so few splits that their branch-score distance has lost resolution.
This is *metric saturation*, a property of the tree pair under the branch-score
metric, and is distinct from substitution saturation, which is a property of the
sequence model. The chart rejects anchor pairs whose \( B_\mathrm{frac} \) falls
below a threshold before any sampling starts (Section 6).

The chart owns one metric instance, built with the chart's topology weight. A
tree cannot be placed under a metric inconsistent with the chart it lands on:
there is no per-call metric override.

!!! info "Sources"
    - Kuhner, M. K., & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms. *Molecular Biology and Evolution*, **11**(3), 459-468. (branch-score distance)
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040126)
    - Robinson, D. F., & Foulds, L. R. (1981). Comparison of phylogenetic trees. *Mathematical Biosciences*, **53**(1-2), 131-147. (topological distance)
    - [:material-lock: DOI](https://doi.org/10.1016/0025-5564(81)90043-2)
    - Gower, J. C. (1966). Some distance properties of latent root and vector methods used in multivariate analysis. *Biometrika*, **53**(3-4), 325-338. (necessary and sufficient condition for a distance matrix to embed in real Euclidean space)
    - [:material-lock: DOI](https://doi.org/10.1093/biomet/53.3-4.325)
    - [:material-note-text-outline: Kuhner & Felsenstein 1994](literature/kuhner1994.md) · [:material-note-text-outline: Robinson & Foulds 1981](literature/robinson1981.md) · [:material-note-text-outline: Gower 1966](literature/gower1966pcoa.md)
    - The form of the metric, its geometry on one taxon set, its `w`-limits, its invariance under branch rescaling and the bound `d <= 1` are verified in `docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py`.  The RF shared-split identity and the range of the topology term are verified in `docs/theory/algebra/robinson1981rf-shared-count.py`, and the failure of pairwise restriction across taxon sets in `docs/theory/algebra/kuhner1994-robinson1981-leaf-set-restriction.py`.
    - [:material-code-tags: `BranchScoreMetric`][hifuku.metric.BranchScoreMetric]

---

## 6. The three-anchor 2D chart

A single scalar distance from one reference tree is a fragile chart. It collapses
all of tree space onto a line, so two topologies that differ in different
directions can land at the same coordinate, and a saddle between two likelihood
modes is invisible. Hifuku uses a two-dimensional chart fixed by three **anchor
trees** \( r_1, r_2, r_3 \), each a neighbor-joining tree built from one gene
alignment.

### 6.1 Embedding the anchors

The three pairwise tree distances \( d_{12}, d_{13}, d_{23} \) fix a triangle in
the plane by the law of cosines (classical multidimensional scaling for three
points), placing the anchors at \( P_1, P_2, P_3 \) with
\( |P_i - P_j| = d_{ij} \). The embedding exists only when the three distances
satisfy the triangle inequality, which for three points is the Schoenberg
condition for Euclidean embeddability. On one taxon set \( d \) is a Euclidean
distance (Section 5): every tree is a point in a real vector space, and \( d \)
is the distance between points. The three anchors span a plane in that
space, and the chart is the orthogonal projection onto it. A tree's position on
the chart is the foot of its perpendicular to the plane, and its out-of-plane
residual (Section 7) is the length of that perpendicular. The projection keeps
the anchors exactly and drops only the components orthogonal to the plane. A
gene tree whose taxa differ from an anchor's is compared on the taxa the two
share, and pairwise restriction does not keep the distances Euclidean
(Section 5); for such trees the projection is approximate.

### 6.2 Triangle quality

The chart is trustworthy only when the anchors are well-spread. The **triangle
quality** \( Q = \lambda_\mathrm{min}/\lambda_\mathrm{max} \) is the ratio of the
eigenvalues of the anchor-position covariance: \( Q = 1 \) at an equilateral
triangle, \( Q \to 0 \) as the anchors become collinear. \( Q \) is the a-priori
proxy for geometric dilution of precision (GDOP), the factor by which the
geometry of the anchors amplifies an error in the measured distances. GDOP is
lowest near the centroid of an equilateral triangle, where the anchors are seen
about 120 degrees apart (shown numerically in
`docs/theory/algebra/parkinson1996gdop-dilution.py`). Anchor sets below a quality floor are
rejected, because a near-collinear triangle gives the second axis too little
information to carry.

### 6.3 Locating a query tree

A query tree \( Q \) at distances \( s_1, s_2, s_3 \) from the anchors is placed
by linear trilateration. Writing \( f_i(X) = |X - P_i|^2 - s_i^2 \) and
subtracting \( f_1 \) from \( f_2 \) and \( f_3 \) cancels \( |X|^2 \) and leaves
a 2x2 linear system for the in-plane position \( X \):

$$2\,(P_2 - P_1)\cdot X = (|P_2|^2 - |P_1|^2) - (s_2^2 - s_1^2), \qquad
2\,(P_3 - P_1)\cdot X = (|P_3|^2 - |P_1|^2) - (s_3^2 - s_1^2)$$

The position is then expressed in **barycentric coordinates**
\( (\lambda_1, \lambda_2, \lambda_3) \) with \( \sum_k \lambda_k = 1 \), solved
from \( [\lambda_1, \lambda_2]^T = [P_1 - P_3,\, P_2 - P_3]^{-1}(X - P_3) \) and
\( \lambda_3 = 1 - \lambda_1 - \lambda_2 \). The barycentric form removes the sign
ambiguity of a raw distance and gives the two chart axes the map is drawn on.
Trees inside the triangle have all \( \lambda_k \ge 0 \); trees outside have at
least one negative coordinate. A tree's position outside the triangle carries no
special meaning: the anchors are coordinate references, not landmarks, and the
maximum-likelihood tree can lie anywhere on the chart.

!!! info "Sources"
    - Saitou, N., & Nei, M. (1987). The neighbor-joining method. *Molecular Biology and Evolution*, **4**(4), 406-425.
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040454)
    - Parkinson, B. W., & Spilker, J. J. Jr. (Eds.) (1996). *Global Positioning System: Theory and Applications, Vol. I*. AIAA. (geometric dilution of precision)
    - [:material-note-text-outline: Saitou & Nei 1987](literature/saitou1987nj.md) · [:material-note-text-outline: GDOP (Parkinson & Spilker 1996)](literature/parkinson1996gdop.md)
    - The barycentric-to-Cartesian conversion and the GDOP relation are verified in `docs/theory/algebra/barycentric_cartesian.py` and `docs/theory/algebra/parkinson1996gdop-dilution.py`.
    - [:material-code-tags: `nj_tree`][hifuku.nj.nj_tree] · [:material-code-tags: `AnchorTriangle.from_anchors`][hifuku.anchor_triangle.AnchorTriangle] · [:material-code-tags: `barycentric`][hifuku.anchor_triangle.barycentric] · [:material-code-tags: `triangle_quality`][hifuku.anchor_triangle.triangle_quality] · [:material-code-tags: `gdop`][hifuku.anchor_triangle.gdop]

---

## 7. The out-of-plane residual

Three distances fix a tree's position on the chart and its distance from the
plane, not which side of the plane it lies on. After solving for the in-plane
position \( X \), the common residual \( c = |X - P_1|^2 - s_1^2 \) satisfies
\( c = -z^2 \), where \( z \ge 0 \) is the distance of the tree from the anchor
plane:

$$z = \sqrt{\max(0,\, -c)}$$

When \( z > 0 \) the tree lies off the anchor plane, and the chart shows only its
projection. The residual is stored for every placed tree and is used
offline only. No decision inside the survey loop reads it: it is a measure-only
diagnostic, and the chart geometry never gates on it. \( z \) is one number for
the whole orthogonal complement of the plane, so it says how far a tree is from
the chart and not in which direction.

The residual also chooses which chart a gene is surveyed on, paired with a second
length. A gene that anchors a chart lies in the plane it helps define, so its
residual there is zero whatever the shape of the triangle. The anchor covariance
supplies the missing term: its eigenvalues are variances, so the difference of
their square roots, \( \sqrt{\lambda_{\max}} - \sqrt{\lambda_{\min}} \), is the
anisotropy of the chart written as a length. It vanishes for an equilateral
triangle and reaches the whole semi-extent for collinear anchors. The two
lengths combine as \( \sqrt{z^2 + (\sqrt{\lambda_{\max}} - \sqrt{\lambda_{\min}})^2} \),
so a gene whose anchoring triangles are all near-collinear is surveyed instead on
a well-formed chart it does not anchor.

!!! info "Sources"
    - The residual identity \( c = -z^2 \) is verified in `docs/theory/algebra/barycentric_cartesian.py`.
    - The anisotropy penalty, its two limits, and its relation to the triangle quality \( Q \) are verified in `docs/theory/algebra/parkinson1996gdop-chart-anisotropy.py`.
    - [:material-code-tags: `barycentric`][hifuku.anchor_triangle.barycentric] · [:material-code-tags: `chart_table`][hifuku.charts.chart_table] · [:material-code-tags: `assign_genes`][hifuku.charts.assign_genes]

---

## 8. Rendering the map

The archive holds one elite per niche: its log-likelihood, its chart coordinate,
and its out-of-plane residual. Two renderings turn the archive into a map.

**Elevation.** The elevation of a niche is the log-likelihood of its elite, the
best tree the survey found there.

**Interpolated surface.** For a smooth surface the scattered elite
log-likelihoods are interpolated onto a regular grid by Shepard's inverse-distance
weighting with compact support. Each grid point is a weighted average of the
elites within a support radius \( r \). The weight is Shepard's \( s(d) \), which
falls from \( 1/d \) near the point to zero at \( r \), squared as in his
\( f_2 \). By default \( r \) is set by \( \pi r^2 = 7A/N \), with \( N \) the
number of elites, so that about seven elites fall within it on average. This is
the rule of Shepard's initial radius, with one difference: Shepard takes \( A \)
as the area of the largest polygon enclosed by the data points, and Hifuku takes
the area of the grid's bounding box, which is never smaller, so Hifuku's radius
is never smaller than Shepard's. Shepard also adjusts the radius at each point
to hold between four and ten data points, which Hifuku does not. An optional factor \( e^{-z/z_s} \) down-weights elites far from the chart
plane. The grid is masked where no elite lies within \( r \). The result is a
plain gridded field that drops into a contour, mesh, or surface plot. Hifuku
computes the field; the caller draws it.

!!! info "Sources"
    - Shepard, D. (1968). A two-dimensional interpolation function for irregularly-spaced data. *Proc. 23rd ACM National Conference*, 517-524.
    - [:material-lock: DOI](https://doi.org/10.1145/800186.810616)
    - [:material-note-text-outline: Shepard 1968](literature/shepard1968.md)
    - The Shepard weight is verified in `docs/theory/algebra/shepard1968-weight.py`.
    - [:material-code-tags: `EliteArchive.surface`][hifuku.archive.EliteArchive]

---

## 9. One frame for many genes

Every alignment shares a single taxon table, so a leaf has the same index in
every tree, and two trees with different taxon coverage are compared on the taxa
they share (Section 5).

A **framework** is the coordinate system a study runs inside: the taxon table,
each alignment with its neighbor-joining tree, one or more charts with their
anchors and geometry, the substitution model and the metric weight \( w \). Two
surveys built on one framework place their trees in one coordinate system, and
the framework's digest, computed over all of these, makes that claim checkable.
The niche size belongs to a survey, not to the framework, so surveys at
different resolutions share one framework.

The charts of a framework are chosen from the pool of neighbor-joining trees.
Chart selection measures every anchor triple the pool admits and keeps those
above the floors on triangle quality and on \( B_\mathrm{frac} \). A candidate
set of triangles is scored by its reconstruction error. The anchors are embedded
in the plane by weighted multidimensional scaling (de Leeuw and Mair 2009) from
the pairs the set covers, each uncovered pair carrying weight zero, and the
embedding is then compared with every pairwise distance, covered or not, as a
root-mean-square error normalized by the distances. Scoring over every pair
keeps a thinner set from scoring lower merely because it fits fewer pairs.
Selection first covers every anchor: at each step it takes the triangle that
covers the most anchors not yet covered, and among those the one with the
lowest error. It then adds the triangle that lowers the error most, while the
decrease exceeds a tolerance. Each gene is then assigned to the chosen
chart it sits flattest on, by the residual and anisotropy of Section 7. Genes on
one chart share one coordinate system and can be read on one map.

Genes on different charts are shown together by ordination of their elite trees.
On one taxon set each tree is written as a point whose Euclidean distance to
another point is the tree distance (Section 5), so a cloud of elites from many
charts can be embedded in a plane without passing through any chart. Classical
scaling (Gower 1966) keeps the distances as far as a plane allows, and t-SNE keeps
the neighborhoods. A cloud of elites occupies more than two dimensions, so no
plane keeps both. Three measures state what a given plane kept: the intrinsic
dimension of the cloud by the two-nearest-neighbor estimator of Facco et al.
(2017), and the trustworthiness and continuity of the embedding (Venna and Kaski
2001).

A completed survey is written to a self-contained HDF5 file that records the
framework and its digest. Every niche's elite is stored as a Newick tree, so any
elite is a real tree offline, and the file reloads into one archive per gene on
its chart.

!!! info "Sources"
    - Gower, J. C. (1966). *Biometrika*, **53**(3-4), 325-338. Section 3 (classical scaling).
    - [:material-lock: DOI](https://doi.org/10.1093/biomet/53.3-4.325)
    - Venna, J., & Kaski, S. (2001). Neighborhood preservation in nonlinear projection methods: An experimental study. *ICANN 2001*, LNCS **2130**, 485-491. (trustworthiness and continuity of a projection)
    - [:material-lock: DOI](https://doi.org/10.1007/3-540-44668-0_68)
    - Facco, E., d'Errico, M., Rodriguez, A., & Laio, A. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information. *Scientific Reports*, **7**, 12140. (how many dimensions a cloud of trees occupies)
    - [:material-lock: DOI](https://doi.org/10.1038/s41598-017-11873-y)
    - de Leeuw, J., & Mair, P. (2009). Multidimensional scaling using majorization: SMACOF in R. *Journal of Statistical Software*, **31**(3), 1-30. (weighted stress, used to score a candidate set of anchor charts)
    - [:material-lock: DOI](https://doi.org/10.18637/jss.v031.i03)
    - [:material-note-text-outline: Gower 1966](literature/gower1966pcoa.md) · [:material-note-text-outline: Venna & Kaski 2001](literature/venna2001neighborhood.md) · [:material-note-text-outline: Facco et al. 2017](literature/facco2017twonn.md) · [:material-note-text-outline: de Leeuw & Mair 2009](literature/deleeuw2009smacof.md)
    - Classical scaling, the trustworthiness scaling, the two-nearest-neighbor estimator and the majorization step are verified in `docs/theory/algebra/gower1966pcoa-classical-mds.py`, `venna2001neighborhood-trustworthiness.py`, `facco2017twonn-dimension.py` and `deleeuw2009smacof-majorization.py`.
    - [:material-code-tags: `TaxonTable`][hifuku.taxa.TaxonTable] · [:material-code-tags: `chart_table`][hifuku.charts.chart_table] · [:material-code-tags: `assign_genes`][hifuku.charts.assign_genes] · [:material-code-tags: `ordinate`][hifuku.ordination.ordinate] · [:material-code-tags: `faithfulness`][hifuku.ordination.faithfulness] · [:material-code-tags: `intrinsic_dimension`][hifuku.ordination.intrinsic_dimension] · [:material-code-tags: `Survey.save`][hifuku.survey_io.Survey.save] · [:material-code-tags: `Survey.load`][hifuku.survey_io.Survey.load]
