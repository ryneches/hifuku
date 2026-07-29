# Theory

Hifuku draws a navigational map of a gene's phylogenetic likelihood landscape
over a shared two-dimensional chart of tree space. It is a survey, not an
optimizer and not a posterior estimator: the aim is to show where the
reasonably-likely trees lie and how they connect, with **elevation read from the
directly-computed alignment log-likelihood**. The map bridges two disciplines
that rarely share notation: phylogenetics, which provides a principled model for
how DNA and protein sequences evolve along a tree; and enhanced sampling,
originally developed for molecular dynamics, which supplies the exploration that
drives broad coverage of the chart. Metadynamics provides the coverage; it does
not provide the elevation.

---

## 1. Collective Variable

A *collective variable* (CV) is a low-dimensional coordinate that summarizes a
high-dimensional configuration. Enhanced sampling drives motion along the CV, so
a good CV places similar configurations near each other and separates dissimilar
ones.

The simplest CV is a single number: the distance \( s(T) \) of a tree from one
reference tree, small when the branch lengths and topology are similar and large
when they differ. This one-dimensional case, developed through the rest of this
section, is the clearest place to introduce the machinery. The map Hifuku
actually draws uses a [**two-dimensional** chart](#9-the-two-dimensional-chart):
barycentric coordinates from the distances to three anchor trees, which resolves
saddles and mixed topologies that a single scalar collapses together.
The one-dimensional case below carries the same ideas in a form that is easy to
picture.

### 1.1 Patristic distance

Two leaves \( i \) and \( j \) in an unrooted tree are connected by a unique
path. The *patristic distance* is the sum of branch lengths along that path:

$$d(i,j;\,T) = \mathrm{depth}(i) + \mathrm{depth}(j) - 2\,\mathrm{depth}(\mathrm{lca}(i,j))$$

where \( \mathrm{depth}(k) \) is the cumulative branch length from node \( k \)
to an arbitrary root and \( \mathrm{lca}(i,j) \) is the lowest common ancestor.
This quantity is invariant to root placement, so it is well-defined on unrooted
trees. Collecting all pairwise patristic distances into a vector gives a
coordinate in a high-dimensional metric space for any tree topology.

The Euclidean geometry of this embedding is formalized by Billera, Holmes, and
Vogtmann (2001) as *BHV tree space*: a polyhedral complex in which each orthant
corresponds to one tree topology. Points in BHV space have an intrinsic
geodesic distance that captures both branch-length and topology differences. For
Hifuku's purposes the simpler Euclidean distance in the patristic embedding is
used (Section 1.2), which is less expensive and sufficient for a one-dimensional
CV.

**Restriction invariance.** Collapsing degree-2 internal nodes when a taxon
subset is considered preserves all inter-leaf path lengths, so the embedding is
restriction-invariant. Fields computed from different genes, each built on its
own gene-tree reference, are directly comparable once they share the same
[`TaxonTable`][hifuku.taxa.TaxonTable].

!!! info "Sources"
    - Billera, L. J., Holmes, S. P., & Vogtmann, K. (2001). Geometry of the space of phylogenetic trees. *Advances in Applied Mathematics*, **27**(4), 733–767.
    - [:material-lock: DOI](https://doi.org/10.1006/aama.2001.0759)
    - [:material-note-text-outline: Billera et al. 2001](literature/billera2001.md)
    - [:material-code-tags: `embed`][hifuku.embedding.embed] · [:material-code-tags: `masked_distance`][hifuku.embedding.masked_distance]

---

### 1.2 Euclidean distance from the reference tree

The CV is the masked Euclidean distance between the patristic embedding of
\( T \) and that of a fixed reference tree \( T_\mathrm{ref} \), summed only
over leaf pairs present in both trees:

$$s(T) = \left\| x(T) - x_\mathrm{ref} \right\|_2
       = \sqrt{\sum_{(i,j)\,\in\,\Omega} \bigl(d(i,j;T) - d(i,j;T_\mathrm{ref})\bigr)^2}$$

where \( \Omega \) is the set of co-observed leaf pairs and \( x(T) \) is the
patristic embedding vector in the global taxon namespace (NaN for absent pairs).
Pairs absent from \( T \) but present in \( T_\mathrm{ref} \) contribute zero,
so the CV is well-defined even when gene trees differ in taxon coverage.

!!! info "Sources"
    - Billera, L. J., Holmes, S. P., & Vogtmann, K. (2001). *Advances in Applied Mathematics*, **27**(4), 733–767.
    - [:material-lock: DOI](https://doi.org/10.1006/aama.2001.0759)
    - [:material-note-text-outline: Billera et al. 2001](literature/billera2001.md)
    - [:material-code-tags: `collective_variable`][hifuku.embedding.collective_variable]

---

### 1.3 Incremental A and B scalars

Evaluating \( s(T) \) by recomputing all pairwise distances after every MCMC
move would cost \( O(n^2) \) per step in the number of taxa. Expanding
\( s(T)^2 \) reveals that the cost can be reduced:

$$s(T)^2 = \underbrace{\sum_{(i,j)} d(i,j;T)^2}_{A(T)}
          - 2\underbrace{\sum_{(i,j)} d(i,j;T)\,d(i,j;T_\mathrm{ref})}_{B(T)}
          + \underbrace{\sum_{(i,j)} d(i,j;T_\mathrm{ref})^2}_{C_\mathrm{ref}}$$

The term \( C_\mathrm{ref} \) is constant for a fixed reference tree and is
precomputed at initialization. The terms \( A(T) \) and \( B(T) \) change by
computable increments \( \delta A \) and \( \delta B \) when a single NNI, SPR,
branch-slide, or branch-scale move is applied, so the CV is maintained in
\( O(1) \) per MCMC step inside the GPU kstep kernel.

!!! info "Sources"
    - This incremental formulation is original to Hifuku. The patristic embedding framework is from [Billera et al. 2001](literature/billera2001.md).
    - GPU scalars `A[m]`, `B[m]` in `src/hifuku/gpu_metadynamics.py` (internal; not in the public API)

---

## 2. Phylogenetic Likelihood

The likelihood of a phylogenetic tree is the probability of observing the
aligned sequence data given that tree, its branch lengths, and a substitution
model. Computing it naively requires summing over all possible ancestral
character states at every internal node simultaneously, a calculation whose
cost grows exponentially with tree size. Felsenstein (1981) showed that a
dynamic programming approach reduces this to linear time: because the tree is
acyclic, partial likelihoods can be computed bottom-up from tips to root, with
each internal node depending only on its immediate children.

### 2.1 Felsenstein pruning recurrence

The *conditional* (or *partial*) likelihood \( \mathcal{L}_k(x) \) at internal
node \( k \) is the probability of the observed data in the subtree rooted at
\( k \), given that the character state at \( k \) is \( x \). It satisfies
the recursion:

$$\mathcal{L}_k(x)
= \prod_{c \in \mathrm{children}(k)}
  \left[\sum_y P(x \to y,\, t_c)\, \mathcal{L}_c(y)\right]$$

where \( P(x \to y,\, t_c) \) is the transition probability over branch length
\( t_c \). For tip nodes, \( \mathcal{L}_\mathrm{tip}(x) = 1 \) if \( x \) is
the observed character, 0 otherwise (or a uniform vector for ambiguity codes).
Multiplying the root partial likelihoods by the stationary frequencies and
summing gives the full likelihood:

$$L = \sum_{s_0} \pi_{s_0}\,\mathcal{L}_{s_0}^{(0)}$$

!!! info "Sources"
    - Felsenstein, J. (1981). Evolutionary trees from DNA sequences: a maximum likelihood approach. *Journal of Molecular Evolution*, **17**(6), 368–376. — pruning recursion Eq. (4), root likelihood Eq. (5), p. 370
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - [:material-note-text-outline: Felsenstein 1981](literature/felsenstein1981.md)
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood] · [:material-code-tags: `log_likelihood_gpu`][hifuku.gpu_pruning.log_likelihood_gpu]

---

### 2.2 Per-node rescaling

Float32 arithmetic underflows rapidly on long branches: partial likelihoods at
internal nodes close to the root can fall below the minimum representable
float32 value before the final summation. The fix is to rescale at each
internal node. After computing all children's contributions at node \( k \),
each per-pattern partial is divided by its maximum over character states:

$$\mathcal{L}_k^*(x,\,p) = \frac{\mathcal{L}_k(x,\,p)}{M_p}, \qquad
M_p = \max_x \mathcal{L}_k(x,\,p)$$

and the log-scale accumulator is updated:

$$\ell_p \mathrel{+}= \log M_p$$

The final site log-likelihood at the root is then:

$$\ell_p^{\mathrm{site}} = \log\!\left(\sum_x \pi_x \mathcal{L}_r^*(x,\,p)\right) + \ell_p$$

Hifuku constrains partials to float32 (see `CONSTRAINTS.md`) while accumulating
\( \ell_p \) as float64, so the dynamic range of the final sum is preserved.

!!! info "Sources"
    - Ayres, D. L., et al. (2019). BEAGLE 3: improved performance, scaling, and usability for a high-performance computing library for statistical phylogenetics. *Systematic Biology*, **68**(6), 1052–1061. — Section 2
    - [:material-lock: DOI](https://doi.org/10.1093/sysbio/syz020)
    - [:material-note-text-outline: Ayres et al. 2019](literature/ayres2019.md)
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood]

---

### 2.3 Total log-likelihood

Summing over all \( n_\mathrm{pat} \) alignment patterns, weighted by their
multiplicity \( w_p \):

$$\log P(D \mid T) = \sum_{p=1}^{n_\mathrm{pat}} w_p\, \ell_p^{\mathrm{site}}$$

Pattern compression reduces the number of evaluations substantially for real
alignments by grouping identical site columns. Site-repeat detection extends
this by identifying patterns that produce identical partial likelihood vectors
at internal nodes, allowing those intermediate computations to be shared.

!!! info "Sources"
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368–376.
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - Kobert, K., Stamatakis, A., & Flouri, T. (2017). Efficient detection of repeating sites to accelerate phylogenetic likelihood calculations. *Systematic Biology*, **66**(2), 205–217.
    - [:material-lock: DOI](https://doi.org/10.1093/sysbio/syw075)
    - [:material-note-text-outline: Felsenstein 1981](literature/felsenstein1981.md) · [:material-note-text-outline: Kobert et al. 2017](literature/kobert2017.md)
    - [:material-code-tags: `log_likelihood`][hifuku.pruning.log_likelihood]

---

## 3. Substitution Models

A substitution model describes the stochastic process by which characters
(nucleotides or amino acids) change along a branch. The quantity that enters
the pruning recursion is the *transition probability matrix* \( P(t) \): the
probability that a lineage starting in state \( i \) is observed in state \( j \)
after a branch of length \( t \). The choice of substitution model determines
how many parameters must be estimated and how well the model captures the
biology of the data.

### 3.1 Reversible rate matrix

All substitution models supported by Hifuku are *time-reversible*: the
probability flux from state \( i \) to state \( j \) in the stationary
distribution equals the flux in the reverse direction. Reversibility is not
a mere computational convenience; it is well-supported empirically across a
wide range of organisms, and it enables the "Pulley Principle" — the
likelihood does not depend on where the root is placed on an unrooted tree.

A time-reversible continuous-time Markov chain has a rate matrix \( Q \) of
the form:

$$Q_{ij} = r_{ij}\,\pi_j \quad (i \neq j), \qquad
Q_{ii} = -\sum_{j \neq i} Q_{ij}$$

where \( r_{ij} = r_{ji} \) are *exchangeability parameters* (six free values
for four DNA states) and \( \pi \) is the vector of stationary frequencies
summing to 1. By convention, \( Q \) is normalized so that
\( -\sum_i \pi_i Q_{ii} = 1 \): one expected substitution per unit branch
length. The most general four-state time-reversible model, **GTR**, leaves all
six exchangeabilities free. The simplest model, **JC69**, constrains them to
equal values and fixes \( \pi_i = 1/4 \).

!!! info "Sources"
    - Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, **17**, 57–86. American Mathematical Society. — Example 2.5, Eq. (2.13), p. 63
    - [:material-bookshelf: WorldCat](https://www.worldcat.org/search?q=lectures+mathematics+life+sciences+tavare+1986)
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368–376. — Eqs. (6)–(7) (JC69 case)
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md) · [:material-note-text-outline: Felsenstein 1981](literature/felsenstein1981.md)
    - [:material-code-tags: `gtr`][hifuku.substitution.gtr] · [:material-code-tags: `jc69`][hifuku.substitution.jc69]

---

### 3.2 Symmetrization and eigendecomposition

Computing \( P(t) = e^{Qt} \) directly via general matrix exponentiation at
each likelihood evaluation would be expensive. Reversibility enables a much
faster route: because \( Q \) satisfies detailed balance, the symmetrized
matrix \( S = D_{\sqrt{\pi}}\, Q\, D_{\sqrt{\pi}}^{-1} \) is symmetric and
therefore has real eigenvalues and orthonormal eigenvectors:

$$S = D_{\sqrt{\pi}}\, Q\, D_{\sqrt{\pi}}^{-1}, \quad S = U \Lambda U^T$$

where \( D_{\sqrt{\pi}} = \mathrm{diag}(\sqrt{\pi_1},\ldots,\sqrt{\pi_{n_s}}) \)
and \( \Lambda = \mathrm{diag}(\lambda_1,\ldots,\lambda_{n_s}) \). This
decomposition is computed once per model instance.

!!! info "Sources"
    - Tavaré, S. (1986). *Lectures on Mathematics in the Life Sciences*, **17**, 57–86. — Section 2; reversibility Eqs. (2.11)–(2.13)
    - [:material-bookshelf: WorldCat](https://www.worldcat.org/search?q=lectures+mathematics+life+sciences+tavare+1986)
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md)
    - [:material-code-tags: `EigenDecomp`][hifuku.substitution.EigenDecomp]

---

### 3.3 Transition probability matrix

From the eigendecomposition, the matrix exponential \( P(t) = e^{Qt} \) is:

$$P(t) = D_{\sqrt{\pi}}^{-1}\; U\, \mathrm{diag}(e^{\lambda_k t})\; U^T\; D_{\sqrt{\pi}}$$

Each entry \( P(t)_{ij} \) is the probability that a lineage in state \( i \)
transitions to state \( j \) over branch length \( t \). Rows sum to 1;
\( P(0) = I \). All eigenvalues of a valid \( Q \) are \( \leq 0 \), so entries
decay monotonically toward the stationary frequencies as \( t \) grows.

For protein data, Hifuku supports empirically derived rate matrices (JTT, WAG,
LG) where \( Q \) is fixed from a large protein alignment database rather than
estimated from the data at hand. These matrices are substituted at the
eigendecomposition step; the rest of the computation is identical.

!!! info "Sources"
    - Tavaré, S. (1986). *Lectures on Mathematics in the Life Sciences*, **17**, 57–86. — matrix exponential Eq. (2.7), p. 59
    - [:material-bookshelf: WorldCat](https://www.worldcat.org/search?q=lectures+mathematics+life+sciences+tavare+1986)
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368–376. — Eqs. (6)–(7) (JC69 closed form)
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - Jones, D. T., Taylor, W. R., & Thornton, J. M. (1992). *Bioinformatics*, **8**(3), 275–282. (JTT)
    - [:material-lock: DOI](https://doi.org/10.1093/bioinformatics/8.3.275)
    - Whelan, S., & Goldman, N. (2001). *Molecular Biology and Evolution*, **18**(5), 691–699. (WAG)
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a003851)
    - Le, S. Q., & Gascuel, O. (2008). *Molecular Biology and Evolution*, **25**(7), 1307–1320. (LG)
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/molbev/msn067)
    - [:material-note-text-outline: Tavaré 1986](literature/tavare1986.md) · [:material-note-text-outline: JTT](literature/jones1992.md) · [:material-note-text-outline: WAG](literature/whelan2001.md) · [:material-note-text-outline: LG](literature/le2008.md)
    - [:material-code-tags: `EigenDecomp.p_t`][hifuku.substitution.EigenDecomp.p_t]

---

## 4. Well-Tempered Metadynamics

A single unbiased chain over tree space tends to get stuck. When the likelihood
landscape has several high-likelihood topologies separated by low-likelihood
valleys, the chain can spend millions of steps in one basin and never reach the
others. That is fatal for a survey, whose purpose is to visit the whole chart and
measure the elevation everywhere. Metadynamics breaks the trapping by adding an
adaptive bias potential that accumulates wherever a walker has been, making
visited regions progressively less attractive and pushing the walkers into new
territory. In Hifuku the bias is a coverage tool. It spreads the walkers; it does
not set the elevation, which is the directly-computed log-likelihood of Section 2.

*Well-tempered* metadynamics ([Barducci et al. 2008](literature/barducci2008.md))
controls the aggressiveness of this filling. In the original (non-well-tempered)
variant introduced by [Laio and Parrinello (2002)](literature/laio2002.md),
Gaussians are deposited at a fixed height and the bias eventually fills the
entire free-energy landscape. In the well-tempered variant, the height is
attenuated by the bias already accumulated at the current position: recently
visited regions receive smaller deposits than unexplored ones. The method
therefore converges to a biased but stable distribution rather than continuing
to grow indefinitely.

### 4.1 Well-tempered parameter

The strength of the tempering is set by a single parameter \( \Delta T \), with
units of temperature or energy. The bias factor \( \gamma > 1 \) and
\( \Delta T \) are related by:

$$\Delta T = kT\,(\gamma - 1), \qquad \gamma = 1 + \frac{\Delta T}{kT}$$

where \( kT \) is the MCMC temperature in log-likelihood units (default 1.0
nat). Small \( \Delta T \) attenuates the bias quickly, so the walkers stay close
to the unbiased likelihood weighting (\( \gamma \approx 1 \)). Large \( \Delta T \)
allows broad exploration at effective temperature \( \gamma \times kT \).

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). Well-tempered metadynamics: a smoothly converging and tunable free-energy method. *Physical Review Letters*, **100**(2), 020603. — Eq. (5); the explicit \( \Delta T = k_B T(\gamma-1) \) relation was introduced by the PLUMED community
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-file-document-outline: Preprint (arXiv)](https://arxiv.org/abs/0803.3861)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md)
    - [:material-code-tags: `BiasGrid.delta_T`][hifuku.metadynamics.BiasGrid]

---

### 4.2 Gaussian deposit height

At each MCMC observation, the bias receives a Gaussian deposit centered on the
current CV value \( s_\mathrm{obs} \). The height is attenuated by the bias
already accumulated there:

$$W(s_\mathrm{obs}, t) = \frac{\Delta T}{K} \exp\!\left(-\frac{V(s_\mathrm{obs}, t)}{\Delta T}\right)$$

where \( K \) is the number of MCMC steps per round. The bias grid is then
updated as:

$$V(s, t + \delta t) = V(s, t)
  + W(s_\mathrm{obs}, t)\,\exp\!\left(-\frac{(s - s_\mathrm{obs})^2}{2\sigma^2}\right)$$

The \( 1/K \) normalization is a Hifuku modification: without it, increasing
\( K \) while holding the number of rounds fixed would proportionally increase
the total deposited bias per round, changing the effective \( \gamma \). The
normalization ensures that the total deposited bias per round is always
\( M \cdot \Delta T \), regardless of snapshot frequency.

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — text after Eq. (3): height \( h = \omega e^{-V(s,t)/\Delta T}\tau_G \)
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - Laio, A., & Parrinello, M. (2002). Escaping free-energy minima. *PNAS*, **99**(20), 12562–12566. — Eq. [2] (original Gaussian accumulation)
    - [:material-lock-open-variant: DOI](https://doi.org/10.1073/pnas.202427399)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md) · [:material-note-text-outline: Laio & Parrinello 2002](literature/laio2002.md)
    - [:material-code-tags: `BiasGrid.deposit`][hifuku.metadynamics.BiasGrid]

---

## 5. Metropolis-Hastings Acceptance in the Biased Ensemble

In standard MCMC, a proposed tree \( T' \) is accepted with probability
\( \min(1, P(T')/P(T) \cdot r) \), where \( r \) is the Hastings ratio of the
proposal. When a metadynamics bias is present, the chain is sampling from the
biased distribution rather than the unbiased likelihood weighting, so the
acceptance criterion must incorporate the bias.

Using \( H(T) = -\log P(D \mid T) \) (negative log-likelihood as "energy") and
the biased effective Hamiltonian:

$$H_\mathrm{eff}(T, t) = H(T) + \frac{kT}{\Delta T}\,V(s(T), t)$$

substituting into the standard Metropolis ratio gives the log-acceptance:

$$\log \alpha = \Delta\log L - \frac{\Delta V}{\Delta T} + \log r$$

where \( \Delta\log L = \log L(T') - \log L(T) \),
\( \Delta V = V(s(T'), t) - V(s(T), t) \), and \( \log r \) is the Hastings
ratio. The \( -\Delta V / \Delta T \) term drives exploration: once \( V \) has
accumulated at a visited region, moves away from it (where \( \Delta V < 0 \))
receive a positive boost to \( \log \alpha \).

**Sign note.** The sign on \( \Delta V / \Delta T \) is negative. An earlier
version of the code used a positive sign, which attracted chains toward the
bias spike and prevented exploration. The bug was caught empirically by comparing
round-0 exploration (no bias, full mobility) with rounds 1+ (large bias, no
mobility).

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — the MC extension follows directly from the biased quasi-equilibrium distribution in Eq. (4); the paper is MD-only and contains no Metropolis criterion
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md)
    - [:material-code-tags: `run_field`][hifuku.field.run_field] (CPU path); GPU: `kstep_kernel_{dna,aa}_{scalars,record}` in `src/hifuku/gpu_metadynamics.py`

---

## 6. Asymptotic Convergence

One of the key theoretical results of well-tempered metadynamics is that the
bias converges to a fixed function of the underlying free-energy surface,
rather than growing without bound. This convergence is what makes the method
"well-tempered". For Hifuku the payoff is not a free-energy estimate. It is that
the bias stays bounded, so the coverage process settles instead of running away:
the deposit heights shrink as a region fills, the walkers stop piling up in
places they have already mapped, and the exploration temperature stays fixed by
\( \gamma \). The same result also lets the reader interpret the bias as a
diagnostic of where the walkers spent their time, which Section 6.3 develops.

### 6.1 Long-time bias

As \( t \to \infty \), the bias converges to a fixed point:

$$V(s,\, t \to \infty) = -\frac{\Delta T}{kT + \Delta T}\,F(s) + \mathrm{const}
= -\!\left(1 - \frac{1}{\gamma}\right)F(s) + \mathrm{const}$$

where \( F(s) \) is the true free-energy profile (negative log of the unbiased
marginal density over \( s \)). The bias converges to a fraction of the negative
FES: deep minima are filled most; shallow ones are filled proportionally less.

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — text after Eq. (4)
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md)

---

### 6.2 Effective temperature sampling

At convergence, the biased simulation samples \( s \) from:

$$P_\mathrm{biased}(s, t \to \infty) \propto e^{-F(s)/\bigl(kT + \Delta T\bigr)}
= e^{-F(s)/(\gamma\,kT)}$$

The chains effectively explore the landscape at temperature \( \gamma \times kT \).
Choosing \( \gamma \) appropriately tunes the exploration depth: \( \gamma = 1 \)
gives unbiased sampling; large \( \gamma \) flattens barriers until even tall
ones are crossed readily.

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — Eq. (5)
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md)

---

### 6.3 The elevation is measured, not reconstructed

The convergence relation of Section 6.1 can be inverted to give an estimator of
the free-energy profile directly from the accumulated bias:

$$\tilde{F}(s, t) = -\frac{\gamma}{\gamma - 1}\,V(s, t)
= -\frac{kT + \Delta T}{\Delta T}\,V(s, t)$$

In molecular dynamics this inversion is the point of the method. The free energy
along a collective variable is a many-body integral that cannot be evaluated at a
point by direct calculation, so the bias is the only route to it. The founding
example is dissociation of NaCl in water
([Laio and Parrinello 2002](literature/laio2002.md)), where the free energy along
the Na-Cl distance is an integral over the configurations of hundreds of solvent
molecules and metadynamics reads it off the accumulated bias.

Hifuku is in the opposite situation. The elevation of the map is the alignment
log-likelihood, which the Felsenstein recursion (Section 2) computes exactly and
cheaply at any tree. There is no integral to reconstruct. The elevation is
measured directly at every tree a walker visits, so the bias is never read as
elevation. It exists only to spread the walkers across the chart, so that the
measured log-likelihood is sampled everywhere.

The estimator \( \tilde{F} \) and the reweighted profile of Section 8 are
therefore kept as coverage diagnostics, not as the output. They describe how the
walkers were distributed and how evenly the chart was filled, not the shape of
the surface. Convergence of the survey is judged by the stability of the drawn
map itself ([Section 13](#13-map-fidelity-convergence)), rather than by the
convergence of the bias.

!!! info "Sources"
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — Eq. (6) (the \( \tilde{F} \) inversion)
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - Laio, A., & Parrinello, M. (2002). *PNAS*, **99**(20), 12562–12566. — NaCl dissociation, free energy read from the bias
    - [:material-lock-open-variant: DOI](https://doi.org/10.1073/pnas.202427399)
    - [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md) · [:material-note-text-outline: Laio & Parrinello 2002](literature/laio2002.md)

---

## 7. Multiple-Walker Bias Accumulation

Metadynamics parallelizes naturally: instead of one chain filling the landscape
alone, multiple chains run concurrently and all contribute to a single shared
bias grid. [Raiteri et al. (2006)](literature/raiteri2006.md) proved that the
reconstruction accuracy with \( M \) walkers equals that of one walker running
\( M \) times as long, so the speedup is linear in the number of chains without
any loss in quality.

In Hifuku's multi-chain setting, each chain's observations are deposited into
the shared grid:

$$V_\mathrm{shared}(s, t) = \sum_{\alpha=1}^{M} \sum_{t' < t} W(s^{(\alpha)}(t'), t')\,
   \exp\!\left(-\frac{(s - s^{(\alpha)}(t'))^2}{2\sigma^2}\right)$$

Every chain reads the same shared bias when evaluating \( \Delta V / \Delta T \)
in the MH step, ensuring all chains remain coherent. The deposit height \( W \)
includes the \( 1/K \) normalization from Section 4.2, which is not in the
original Raiteri paper; it keeps the total deposited bias per round
\( M \cdot \Delta T \) regardless of snapshot frequency.

!!! info "Sources"
    - Raiteri, P., Laio, A., Gervasio, F. L., Micheletti, C., & Parrinello, M. (2006). Efficient reconstruction of complex free energy landscapes by multiple walkers metadynamics. *The Journal of Physical Chemistry B*, **110**(8), 3533–3539. — Eq. (4), p. 3534: shared bias as sum over all walkers; Eq. (2): error independent of walker count
    - [:material-lock: DOI](https://doi.org/10.1021/jp054359r)
    - [:material-note-text-outline: Raiteri et al. 2006](literature/raiteri2006.md)
    - [:material-code-tags: `run_field`][hifuku.field.run_field]

---

## 8. Reweighting as a Coverage Diagnostic

The metadynamics run samples trees from a biased distribution, not from the
unbiased likelihood weighting. A reweighting scheme recovers what the unbiased
distribution would have been by up-weighting each sample by the inverse of the
bias it received. [Tiwary and Parrinello (2015)](literature/tiwary2015.md)
derived such a scheme for well-tempered metadynamics that accounts for the
time-dependence of the bias potential.

Hifuku does not use this reweighting to produce the map. The elevation is the
measured log-likelihood (Section 6.3), not a reweighted density. The reweighted
histogram is a diagnostic: it reports how the walkers were distributed across the
chart once the bias is removed, which is one measure of how evenly the survey
covered the landscape.

### 8.1 Importance weights

The biased simulation samples from
\( P_\mathrm{biased}(T) \propto e^{\log L(T)/kT - V(s,t)/\Delta T} \). To
recover unbiased statistics, each sample \( i \) receives an importance weight:

$$w_i = \exp\!\left(+\frac{V(s_i, t_i)}{\Delta T}\right)$$

where \( V(s_i, t_i) \) is the bias at the sample's CV value and deposition
time. Weights are normalized to sum to 1 (using log-max stabilization to
prevent overflow).

Tiwary and Parrinello's derivation uses the Boltzmann factor \( \beta = 1/k_BT \)
and gives the weight as \( e^{\beta(V - c(t))} = e^{V/kT} \), where \( c(t) \)
is a time-dependent normalization constant that cancels in the normalization.
Hifuku uses \( \Delta T \) rather than \( kT \) in the denominator because the
bias enters the MH acceptance as \( V/\Delta T \) (Section 5). The biased
distribution is \( e^{\log L/kT - V/\Delta T} \), so the reweighting factor
that cancels the bias is \( e^{+V/\Delta T} \). Using \( kT \) instead would
be correct only for standard (non-well-tempered) metadynamics where
\( \Delta T \to \infty \) and the two denominators coincide asymptotically.

!!! info "Sources"
    - Tiwary, P., & Parrinello, M. (2015). A time-independent free energy estimator for metadynamics. *The Journal of Physical Chemistry B*, **119**(3), 736–742. — Eq. (2), p. 737 (reweighting form); Eq. (15), p. 738 ("Reweighting Free Energies")
    - [:material-lock: DOI](https://doi.org/10.1021/jp504920s)
    - [:material-note-text-outline: Tiwary & Parrinello 2015](literature/tiwary2015.md)
    - [:material-code-tags: `tiwary_weights`][hifuku.reweighting.tiwary_weights]

---

### 8.2 Free-energy profile

The reweighted probability density in CV bin \( b \) is:

$$\hat{\rho}(s_b) = \frac{\sum_{i \in b} w_i}{\Delta s}$$

and the free-energy profile:

$$F(s_b) = -kT \log \hat{\rho}(s_b)$$

shifted so that \( \min_b F(s_b) = 0 \). Bins with no samples receive
\( F = \mathrm{NaN} \).

!!! info "Sources"
    - Tiwary, P., & Parrinello, M. (2015). *The Journal of Physical Chemistry B*, **119**(3), 736–742.
    - [:material-lock: DOI](https://doi.org/10.1021/jp504920s)
    - Barducci, A., Bussi, G., & Parrinello, M. (2008). *Physical Review Letters*, **100**(2), 020603. — Eq. (1): \( F(s) = -T \ln N(s) \)
    - [:material-lock: DOI](https://doi.org/10.1103/PhysRevLett.100.020603)
    - [:material-note-text-outline: Tiwary & Parrinello 2015](literature/tiwary2015.md) · [:material-note-text-outline: Barducci et al. 2008](literature/barducci2008.md)
    - [:material-code-tags: `free_energy_profile`][hifuku.reweighting.free_energy_profile]

---

## 9. The Two-Dimensional Chart

Sections 1 through 8 develop the machinery on a one-dimensional collective
variable, which is the clearest form in which to introduce it. A single scalar
distance from one reference tree is a fragile chart, though. It collapses all of
tree space onto a line, so two topologies that differ in different directions can
land at the same coordinate, and a saddle between two likelihood modes is
invisible. The map Hifuku draws uses a two-dimensional chart instead.

The chart is fixed by three **anchor trees** \( r_1, r_2, r_3 \), each a
neighbor-joining tree built from one gene alignment (Section 3 gives the
substitution distances;
[Saitou and Nei 1987](literature/saitou1987nj.md) gives the neighbor-joining
step, implemented in `nj.py`). The distance between two trees is the
**clade branch score** (CBS), a variant of the branch-score metric of
[Kuhner and Felsenstein 1994](literature/kuhner1994.md). For every bipartition
that appears in either tree, CBS sums the squared difference of the two branch
lengths, counting an absent bipartition as zero length. The metric also returns
a saturation score \( B_\mathrm{frac} \in [0, 1] \): a low value means the two
trees share so few splits that their distance is unreliable. Anchor pairs below
`B_FRAC_THRESHOLD` are rejected before any sampling starts.

The three pairwise distances \( d_{12}, d_{13}, d_{23} \) fix a triangle in the
plane by classical multidimensional scaling (the Cayley-Menger determinant),
placing the anchors at positions \( P_1, P_2, P_3 \). A query tree \( Q \) at
CBS distances \( s_1, s_2, s_3 \) from the anchors is located in the chart by
linear trilateration: solve for the point \( X \) with
\( \lvert X - P_k \rvert^2 = s_k^2 \), then express it in **barycentric
coordinates** \( (\lambda_1, \lambda_2, \lambda_3) \) with
\( \lambda_k \ge 0 \) and \( \sum_k \lambda_k = 1 \). The barycentric form
removes the sign ambiguity of a raw distance and gives the two chart axes the
map is drawn on.

Two conditioning checks guard the chart. Triangle quality
\( Q = \lambda_\mathrm{min}/\lambda_\mathrm{max} \) of the anchor-position
covariance measures how close to equilateral the triangle is
(\( Q = 1 \) equilateral, \( Q \to 0 \) collinear); anchor sets below
`ANCHOR_Q_MIN` are rejected. When the three distances are inconsistent, the
query lies off the anchor plane and trilateration returns a complex solution;
only the real part is kept, and the magnitude of the imaginary part is stored as
the out-of-plane residual \( z \). The residual is recorded for offline analysis
only. No decision inside the sampling loop reads it.

!!! info "Sources"
    - Saitou, N., & Nei, M. (1987). *Molecular Biology and Evolution*, **4**(4), 406–425. (neighbor-joining)
    - [:material-lock-open-variant: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040454)
    - Kuhner, M. K., & Felsenstein, J. (1994). *Molecular Biology and Evolution*, **11**(3), 459–468. (branch-score distance)
    - [:material-lock: DOI](https://doi.org/10.1093/oxfordjournals.molbev.a040126)
    - [:material-note-text-outline: Saitou & Nei 1987](literature/saitou1987nj.md) · [:material-note-text-outline: Kuhner & Felsenstein 1994](literature/kuhner1994.md)
    - [:material-code-tags: `barycentric`][hifuku.anchor_triangle.barycentric] · [:material-code-tags: `validate_anchors`][hifuku.anchor_triangle.validate_anchors] · [:material-code-tags: `nj_tree`][hifuku.nj.nj_tree]

---

## 10. Elevation from the Log-Likelihood

The chart of Section 9 gives the two horizontal axes of the map. The elevation is
the alignment log-likelihood of Section 2, computed exactly at every tree a
walker visits. This is the point that separates Hifuku from a free-energy
calculation: the height is measured, not reconstructed from the bias
(Section 6.3).

To render a raster, the chart is covered by a fixed grid and the elevation of a
cell is a high quantile of the log-likelihood over the samples that fell in it. A
high quantile, rather than the mean, reports the best tree found near that chart
point, which is the quantity a survey of a likelihood landscape is meant to show.
The value comes from the likelihood alone, so the drawn elevation does not depend
on \( \Delta T \) or on any bias parameter.

Because the chart projection is many-to-one, distinct trees can share a chart
point. The stored residual \( z \) is used offline to separate two causes of
spread within a cell. The variance of \( z \) splits, by the law of total
variance, into a within-walker part and a between-walker part. The within-walker
part is genuine out-of-plane roughness of the landscape. The between-walker part
is aliasing: several smooth sheets stacked at one chart point. The ratio is a
planar-fidelity diagnostic that tells the reader where the flat chart is a
faithful picture and where it has folded distinct regions together.

!!! info "Sources"
    - Felsenstein, J. (1981). *Journal of Molecular Evolution*, **17**(6), 368–376. (pruning likelihood, the elevation)
    - [:material-lock: DOI](https://doi.org/10.1007/BF01734359)
    - [:material-code-tags: `elevation_map`][hifuku.analysis2d.elevation_map] · [:material-code-tags: `z_fidelity_map`][hifuku.analysis2d.z_fidelity_map]

---

## 11. The Bias as an Adaptive Coverage Mesh

On the two-dimensional chart the bias of Section 4 is no longer a value on a
fixed grid. It is a sum of compactly supported radial basis functions centered at
moving particles:

$$V(x, t) = \sum_i a_i\, W\!\left(\frac{\lVert x - c_i \rVert}{h}\right)$$

where \( W \) is the cubic B-spline smoothing kernel of
[Monaghan 1992](literature/monaghan1992sph.md) with support radius \( h \), and
\( c_i \) are the particle centers. The particle count is held fixed at
\( N_\mathrm{max} \). A deposit at chart position \( x \) reclaims the particle
sitting in the flattest place, the one with the smallest \( \lvert \nabla^2 V
\rvert \), and moves it to \( x \). The mesh therefore migrates toward wherever
the walkers are working, giving fine resolution where the survey is active and
coarse resolution where it is not, at constant memory.

The deposit weight follows the same well-tempered rule as Section 4.2. Each
accepted step adds \( w_i = w\,\exp(-V(x, t)/\Delta T) \), so the heights decay
as a region fills. The role of the bias is unchanged from the one-dimensional
case: it is the travel plan that spreads the walkers over the chart. It is never
read as elevation.

!!! info "Sources"
    - Monaghan, J. J. (1992). Smoothed particle hydrodynamics. *Annual Review of Astronomy and Astrophysics*, **30**, 543–574. — cubic B-spline kernel
    - [:material-lock: DOI](https://doi.org/10.1146/annurev.aa.30.090192.002551)
    - [:material-note-text-outline: Monaghan 1992](literature/monaghan1992sph.md)
    - [:material-code-tags: `KernelParticleSurface`][hifuku.kernel_particle.KernelParticleSurface]

---

## 12. Interest-State Exploration

A pure metadynamics bias spreads walkers evenly, but a survey benefits from
sending effort where the map is still uncertain. Hifuku layers a non-reversible
exploration kernel on top of the bias. This is a coverage process, not a sampler
of a target distribution, so it owes no detailed balance.

Each walker carries an **interest state** read from its recent trajectory: an
elevation band, an elevation quantile, the out-of-plane residual, a local
gradient, and a stagnation count. The bands are equal-occupancy: their edges are
quantiles of the current walker log-likelihoods, so each band holds the same
number of walkers, and the number of bands tracks the ratio of the whole-run
log-likelihood spread to the median per-walker spread. The bands are refreshed
between rounds.

The interest state selects one of four move modes.

1. **Basin.** Small branch-length moves that refine a high-likelihood region.
2. **Ramble.** Balanced moves that cross a mid-elevation band.
3. **Extremum.** Larger moves that push the frontier at the top band.
4. **Teleport.** A heavy-tailed relocation that fires when a walker stagnates.

The teleport length is a Lévy-distributed count of subtree-prune-and-regraft
moves, drawn from \( P(l) \sim l^{-\mu} \) with \( \mu = 2 \)
([Viswanathan et al. 1999](literature/viswanathan1999levy.md)). Heavy tails give
many short relocations and a few long ones, which is the efficient search pattern
when targets are sparse and their locations are unknown. Stagnation past the
patience count forces Teleport, so no walker is lost in a filled basin.

!!! info "Sources"
    - Viswanathan, G. M., et al. (1999). Optimizing the success of random searches. *Nature*, **401**, 911–914. — Lévy exponent \( \mu = 2 \) optimum
    - [:material-lock: DOI](https://doi.org/10.1038/44831)
    - [:material-note-text-outline: Viswanathan et al. 1999](literature/viswanathan1999levy.md)
    - [:material-code-tags: `ElevationBands`][hifuku.interest.ElevationBands] · [:material-code-tags: `select_mode`][hifuku.modes.select_mode]

---

## 13. Map-Fidelity Convergence

Section 6.3 states that the survey is judged converged by the stability of the
drawn map, not by saturation of the bias. This is the test.

After each round the monitor compares two trailing time windows of the run on a
fixed coarse grid. It applies two checks.

- **Interior.** A count-weighted Pearson correlation of the two windows'
  per-cell mean log-likelihood. A high value means the ordering of heights across
  the chart has stopped changing.
- **Footprint.** A weighted Jaccard overlap of the two windows' per-cell sample
  counts. A high value means the sampled region has stopped moving.

The run has converged when both exceed their thresholds. Both checks read only
the measured log-likelihood and the sample counts. Neither reads the bias or the
render waterline. Each check is linear in the number of cells with no sorting,
and the per-round counts and sums accumulate incrementally, so the gate can run
after every round. By default a converged run halts; a benchmarking override
forces continuation to the full round count.

!!! info "Sources"
    - [:material-code-tags: `ConvergenceMonitor`][hifuku.convergence2d.ConvergenceMonitor] · [:material-code-tags: `map_fidelity`][hifuku.convergence2d.map_fidelity]

For the on-disk representation of a finished survey, including the anchor graph,
per-sample records, and stored bias snapshots, see the
[HDF5 schema technical note](hdf5_schema.md).
