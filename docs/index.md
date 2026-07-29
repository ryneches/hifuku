# Hifuku (被覆)

GPU-accelerated mapping of the phylogenetic likelihood landscape over tree space.

Hifuku measures how the alignment log-likelihood varies across tree space, rather
than returning only the single most likely tree. Each sampled tree is given a
position in a two-dimensional coordinate system built from three anchor trees and
a height equal to its alignment log-likelihood, computed exactly by the
Felsenstein pruning recursion. The result is a sampled surface of log-likelihood
over that coordinate system. The height is a directly computed likelihood, not a
free-energy estimate and not a posterior density, so Hifuku is a mapping tool
rather than an optimizer or a posterior estimator.

**M-chain well-tempered metadynamics** distributes the samples. An adaptive bias
accumulates where walkers have already been and pushes them toward unsampled
regions, so the log-likelihood is measured across the whole coordinate system and
not only near a likelihood maximum. The bias controls where the walkers go; it
does not enter the recorded height. All mutable state is GPU-resident; the CPU is
involved only at initialization and at infrequent synchronization points.

## Core concepts

**Global taxon namespace.**
All alignments share a single taxon table. Coordinates are indexed in the global
namespace and masked for taxa absent from a given tree, so surfaces from
different genes are directly comparable once produced from the same shared table.

**Two-dimensional coordinate system.**
Three anchor trees, one neighbor-joining tree per gene, fix a triangle in the
plane through their pairwise clade-branch-score distances. Any tree is located in
the triangle by its barycentric coordinates (lambda1, lambda2, lambda3), computed
from its distances to the three anchors. Two coordinates resolve saddles and
mixed topologies that a single distance from one reference tree collapses onto
the same value.

**Height from the log-likelihood.**
The height of the surface is the alignment log-likelihood, evaluated at each
sampled tree by the Felsenstein pruning recursion. It is read directly from the
likelihood and is not reconstructed from the bias, so it does not depend on the
metadynamics temperature or deposition parameters.

**Adaptive coverage bias.**
The well-tempered bias is a sum of smoothed-particle kernels whose centers move
toward the regions the walkers are sampling. Deposition height decays as a region
fills. An interest-state controller selects among four move types (small
branch-length steps, balanced moves, larger frontier moves, and a heavy-tailed
relocation) so that sampling effort reaches regions the coverage has not yet
resolved.

**Map-fidelity convergence.**
A run is judged converged when the sampled surface stops changing between trailing
time windows: a count-weighted Pearson correlation of per-cell mean log-likelihood
and a weighted Jaccard overlap of per-cell sample counts. Both statistics use only
the log-likelihood and the sample counts, not the bias.

**Per-gene LikelihoodSurface.**
Each run returns one surface per gene: the walker samples in barycentric
coordinates, the log-likelihood at each sample, the stored bias snapshots per
round, and the convergence trace, serialized to HDF5 (schema v8) with the global
namespace stored for joint analysis. See the
[HDF5 surface schema](theory/hdf5_schema.md).

## Quick start

The command-line interface maps three gene alignments and writes the surface
file:

```bash
hifuku surface geneA.fasta geneB.fasta geneC.fasta out.h5 \
    --model jc69 --n-chains 4 --n-rounds 200 --device cuda
```

The Python API runs the same calculation and exposes the intermediate objects:

```python
from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle, validate_anchors
from hifuku.nj import nj_tree
from hifuku.substitution import jc69
from hifuku.surface import run_surface
from hifuku.taxa import TaxonTable

taxa = TaxonTable()
paths = ("geneA.fasta", "geneB.fasta", "geneC.fasta")
alignments = [load_alignment(p, taxa) for p in paths]
anchors = [nj_tree(a, taxa) for a in alignments]      # one NJ anchor per gene
r1, r2, r3 = anchors

P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3,
                          dist=dist, qual=qual)

surfaces, probe = run_surface(
    r1=r1, r2=r2, r3=r3,
    alignments=alignments, models=[jc69()] * 3,
    start_trees=anchors, triangle=triangle, taxon_table=taxa,
    n_chains=4, n_rounds=200, device="cuda",
)
```

`surfaces` is one `LikelihoodSurface` per gene. Write them to HDF5 with
`hifuku.surface.save_surface`; see the [Surface Assembly](api/surface.md)
reference.

## Requirements

- aarch64 (Arm), Ubuntu 24.04, CUDA 13, NVIDIA Blackwell (sm_12x)
- Python environment pinned in `env.lock` (conda, miniforge3)
- Install: `pip install -e .`
- Run tests: `pytest tests/`

## License

GPLv3. See `CONSTRAINTS.md` for licensing notes on prior art and dependencies.

## Bibliography

All prior-art references used in this project. Keys match `references/refs.bib`.

- **felsenstein1981pruning**: Felsenstein, J. (1981). Evolutionary trees from DNA sequences: A maximum likelihood approach. *Journal of Molecular Evolution*, 17(6), 368–376. <https://doi.org/10.1007/BF01734359>
- **yang1994gamma**: Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites. *J. Mol. Evol.*, 39(3), 306–314. <https://doi.org/10.1007/BF00160154>
- **tavare1986gtr**: Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lect. Math. Life Sci.*, 17, 57–86.
- **minh2020iqtree2**: Minh, B.Q. et al. (2020). IQ-TREE 2. *Mol. Biol. Evol.*, 37(5), 1530–1534. <https://doi.org/10.1093/molbev/msaa015>
- **ayres2019beagle3**: Ayres, D.L. et al. (2019). BEAGLE 3. *Syst. Biol.*, 68(6), 1052–1061. <https://doi.org/10.1093/sysbio/syz020>
- **kobert2017siterepeats**: Kobert, K., Stamatakis, A., & Flouri, T. (2017). Efficient Detection of Repeating Sites. *Syst. Biol.* <https://doi.org/10.1093/sysbio/syw075>
- **flouri2015pll**: Flouri, T. et al. (2015). The Phylogenetic Likelihood Library. *Syst. Biol.*, 64(2), 356–362. <https://doi.org/10.1093/sysbio/syu084>
- **sukumaran2010dendropy**: Sukumaran, J. & Holder, M.T. (2010). DendroPy. *Bioinformatics*, 26(12), 1569–1571. <https://doi.org/10.1093/bioinformatics/btq228>
- **fourment2025torchtree**: Fourment, M. et al. (2025). torchtree. *Syst. Biol.*, 75(1), 39–51. <https://doi.org/10.1093/sysbio/syaf047>
- **billera2001bhv**: Billera, L.J., Holmes, S.P., & Vogtmann, K. (2001). Geometry of the Space of Phylogenetic Trees. *Adv. Appl. Math.*, 27(4), 733–767. <https://doi.org/10.1006/aama.2001.0759>
- **robinson1981rf**: Robinson, D.F. & Foulds, L.R. (1981). Comparison of phylogenetic trees. *Math. Biosci.*, 53(1–2), 131–147. <https://doi.org/10.1016/0025-5564(81)90043-2>
- **kuhner1994branch**: Kuhner, M.K. & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Mol. Biol. Evol.*, 11(3), 459–468. <https://doi.org/10.1093/oxfordjournals.molbev.a040126>
- **laio2002metadynamics**: Laio, A. & Parrinello, M. (2002). Escaping free-energy minima. *PNAS*, 99(20), 12562–12566. <https://doi.org/10.1073/pnas.202427399>
- **barducci2008welltempered**: Barducci, A., Bussi, G., & Parrinello, M. (2008). Well-Tempered Metadynamics. *PRL*, 100(2). <https://doi.org/10.1103/PhysRevLett.100.020603>
- **raiteri2006multiwalker**: Raiteri, P. et al. (2006). Efficient Reconstruction of Complex Free Energy Landscapes by Multiple Walkers Metadynamics. *J. Phys. Chem. B*, 110(8), 3533–3539. <https://doi.org/10.1021/jp054359r>
- **tiwary2015reweighting**: Tiwary, P. & Parrinello, M. (2015). A Time-Independent Free Energy Estimator for Metadynamics. *J. Phys. Chem. B*, 119(3), 736–742. <https://doi.org/10.1021/jp504920s>
- **tribello2014plumed2**: Tribello, G.A. et al. (2014). PLUMED 2. *Comput. Phys. Commun.*, 185(2), 604–613. <https://doi.org/10.1016/j.cpc.2013.09.018>
- **kumar1992wham**: Kumar, S. et al. (1992). The weighted histogram analysis method. *J. Comput. Chem.*, 13(8), 1011–1021. <https://doi.org/10.1002/jcc.540130812>
- **shirts2008mbar**: Shirts, M.R. & Chodera, J.D. (2008). Statistically optimal analysis of samples from multiple equilibrium states. *J. Chem. Phys.*, 129(12). <https://doi.org/10.1063/1.2978177>
- **skilling2006nested**: Skilling, J. (2006). Nested sampling for general Bayesian computation. *Bayesian Analysis*, 1(4). <https://doi.org/10.1214/06-BA127>
- **kalyaanamoorthy2017modelfinder**: Kalyaanamoorthy, S. et al. (2017). ModelFinder. *Nat. Methods*, 14(6), 587–589. <https://doi.org/10.1038/nmeth.4285>
- **lytrong2022alisim**: Ly-Trong, N. et al. (2022). AliSim. *Mol. Biol. Evol.*, 39(5). <https://doi.org/10.1093/molbev/msac092>
- **roberts1997scaling**: Roberts, G.O., Gelman, A., & Gilks, W.R. (1997). Weak convergence and optimal scaling of random walk Metropolis algorithms. *Ann. Appl. Probab.*, 7(1), 110–120. <https://doi.org/10.1214/aoap/1034625254>
- **atchade2005adaptive**: Atchadé, Y.F. & Rosenthal, J.S. (2005). On adaptive Markov chain Monte Carlo algorithms. *Bernoulli*, 11(5), 815–840. <https://doi.org/10.3150/bj/1130077595>
- **jukes1969**: Jukes, T.H. & Cantor, C.R. (1969). Evolution of Protein Molecules. In H.N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, pp. 21–132. Academic Press. <https://doi.org/10.1016/B978-1-4832-3211-9.50009-7>
- **kimura1983**: Kimura, M. (1983). *The Neutral Theory of Molecular Evolution*. Cambridge University Press. <https://doi.org/10.1017/CBO9780511623486>
- **saitou1987nj**: Saitou, N. & Nei, M. (1987). The neighbor-joining method: A new method for reconstructing phylogenetic trees. *Mol. Biol. Evol.*, 4(4), 406–425. <https://doi.org/10.1093/oxfordjournals.molbev.a040454>
- **monaghan1992sph**: Monaghan, J.J. (1992). Smoothed particle hydrodynamics. *Annu. Rev. Astron. Astrophys.*, 30, 543–574. <https://doi.org/10.1146/annurev.aa.30.090192.002551>
- **parkinson1996gdop**: Parkinson, B.W. & Spilker, J.J. Jr. (Eds.) (1996). *Global Positioning System: Theory and Applications, Vol. I*. American Institute of Aeronautics and Astronautics.
