# Hifuku (被覆)

GPU-accelerated mapping of the phylogenetic likelihood field over tree space,
using multiple-walker well-tempered metadynamics biased along a restriction-invariant
tree embedding.

**Status**: Scaleable GPU implementation complete (371 tests passing, v0.8.0).

## What it does

Hifuku estimates how the phylogenetic likelihood is distributed across tree
space, not just the single best tree. It runs **M-chain well-tempered
metadynamics** biased along a low-dimensional collective variable (CV): the
Euclidean embedding distance from a fixed reference tree, computed
incrementally from running scalars A and B (no O(n^2) distance matrix in
the hot loop).

### Architecture

All mutable state is GPU-resident. The CPU is involved only at initialization
and at infrequent global synchronization points (every K steps).

```
Initialization (CPU):
  FASTA alignment + IQ-TREE ML tree
        │                 │
   load_alignment    read_tree ──► AnchorTree (RMQ-CSR, d_ref, R_ref, C)
        │                 │
        └──────────────── ▼
                    ChainTrees (M chains, GPU-resident flat-packed arrays:
                      topology · partials · subtree_depth_sum · A · B · rng)

Per-round loop (GPU):
  snapshot_kernel  ──► freeze bias_grid → bias_snapshot (shared mem)
  kstep_kernel     ──► M blocks × K MCMC steps; NNI · SPR · branch-slide ·
                       branch-scale; incremental A,B; Felsenstein into scratch;
                       MH accept/reject; commit or discard scratch; record (s, logL)
  deposit_kernel   ──► M×K atomic well-tempered Gaussian deposits

Post-processing (CPU):
  tiwary_weights + free_energy_profile ──► LikelihoodField ──► save_field (HDF5 v2)
  (full embeddings reconstructed on demand from saved tree states)
```

### Per-alignment deliverable

Each `LikelihoodField` stores sampled scalars (s, logL, bias), accepted tree
states, Tiwary-Parrinello reweighted free-energy profile F(s), and run
provenance. HDF5 schema v2 bakes in the global taxon namespace so that fields
from different genes are directly comparable once produced from the same shared
`TaxonTable`.

## Requirements

- aarch64 (Arm), Ubuntu 24.04, CUDA 13, NVIDIA Blackwell (sm_12x)
- Python environment pinned in `env.lock` (conda base at `/home/russell/miniforge3`)
- Install: `pip install -e .`

## Running tests

```
pytest tests/
```

## Documentation

```
pip install -e ".[docs]"
mkdocs serve          # live-reload at http://127.0.0.1:8000
mkdocs build          # static site → site/
```

## License

GPLv3. See `CONSTRAINTS.md` for licensing notes on prior art and dependencies.

---

## Bibliography

All prior-art references used in this project. Keys match `references/refs.bib`.

- **felsenstein1981pruning**: Felsenstein, J. (1981). Evolutionary trees from DNA sequences: A maximum likelihood approach. *Journal of Molecular Evolution*, 17(6), 368–376. https://doi.org/10.1007/BF01734359

- **yang1994gamma**: Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites: Approximate methods. *Journal of Molecular Evolution*, 39(3), 306–314. https://doi.org/10.1007/BF00160154

- **minh2020iqtree2**: Minh, B.Q. et al. (2020). IQ-TREE 2: New Models and Efficient Methods for Phylogenetic Inference in the Genomic Era. *Molecular Biology and Evolution*, 37(5), 1530–1534. https://doi.org/10.1093/molbev/msaa015

- **kalyaanamoorthy2017modelfinder**: Kalyaanamoorthy, S. et al. (2017). ModelFinder: fast model selection for accurate phylogenetic estimates. *Nature Methods*, 14(6), 587–589. https://doi.org/10.1038/nmeth.4285

- **lytrong2022alisim**: Ly-Trong, N. et al. (2022). AliSim: A Fast and Versatile Phylogenetic Sequence Simulator for the Genomic Era. *Molecular Biology and Evolution*, 39(5). https://doi.org/10.1093/molbev/msac092

- **flouri2015pll**: Flouri, T. et al. (2015). The Phylogenetic Likelihood Library. *Systematic Biology*, 64(2), 356–362. https://doi.org/10.1093/sysbio/syu084

- **kobert2017siterepeats**: Kobert, K., Stamatakis, A., & Flouri, T. (2017). Efficient Detection of Repeating Sites to Accelerate Phylogenetic Likelihood Calculations. *Systematic Biology*. https://doi.org/10.1093/sysbio/syw075

- **ayres2019beagle3**: Ayres, D.L. et al. (2019). BEAGLE 3: Improved Performance, Scaling, and Usability for a High-Performance Computing Library for Statistical Phylogenetics. *Systematic Biology*, 68(6), 1052–1061. https://doi.org/10.1093/sysbio/syz020

- **sukumaran2010dendropy**: Sukumaran, J. & Holder, M.T. (2010). DendroPy: a Python library for phylogenetic computing. *Bioinformatics*, 26(12), 1569–1571. https://doi.org/10.1093/bioinformatics/btq228

- **fourment2025torchtree**: Fourment, M. et al. (2025). torchtree: Flexible Phylogenetic Model Development and Inference Using PyTorch. *Systematic Biology*, 75(1), 39–51. https://doi.org/10.1093/sysbio/syaf047

- **billera2001bhv**: Billera, L.J., Holmes, S.P., & Vogtmann, K. (2001). Geometry of the Space of Phylogenetic Trees. *Advances in Applied Mathematics*, 27(4), 733–767. https://doi.org/10.1006/aama.2001.0759

- **robinson1981rf**: Robinson, D.F. & Foulds, L.R. (1981). Comparison of phylogenetic trees. *Mathematical Biosciences*, 53(1–2), 131–147. https://doi.org/10.1016/0025-5564(81)90043-2

- **kuhner1994branch**: Kuhner, M.K. & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, 11(3), 459–468. https://doi.org/10.1093/oxfordjournals.molbev.a040126

- **laio2002metadynamics**: Laio, A. & Parrinello, M. (2002). Escaping free-energy minima. *PNAS*, 99(20), 12562–12566. https://doi.org/10.1073/pnas.202427399

- **barducci2008welltempered**: Barducci, A., Bussi, G., & Parrinello, M. (2008). Well-Tempered Metadynamics: A Smoothly Converging and Tunable Free-Energy Method. *Physical Review Letters*, 100(2). https://doi.org/10.1103/PhysRevLett.100.020603

- **raiteri2006multiwalker**: Raiteri, P. et al. (2006). Efficient Reconstruction of Complex Free Energy Landscapes by Multiple Walkers Metadynamics. *J. Phys. Chem. B*, 110(8), 3533–3539. https://doi.org/10.1021/jp054359r

- **tiwary2015reweighting**: Tiwary, P. & Parrinello, M. (2015). A Time-Independent Free Energy Estimator for Metadynamics. *J. Phys. Chem. B*, 119(3), 736–742. https://doi.org/10.1021/jp504920s

- **tribello2014plumed2**: Tribello, G.A. et al. (2014). PLUMED 2: New feathers for an old bird. *Computer Physics Communications*, 185(2), 604–613. https://doi.org/10.1016/j.cpc.2013.09.018

- **kumar1992wham**: Kumar, S. et al. (1992). The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method. *Journal of Computational Chemistry*, 13(8), 1011–1021. https://doi.org/10.1002/jcc.540130812

- **shirts2008mbar**: Shirts, M.R. & Chodera, J.D. (2008). Statistically optimal analysis of samples from multiple equilibrium states. *Journal of Chemical Physics*, 129(12). https://doi.org/10.1063/1.2978177

- **tavare1986gtr**: Tavaré, S. (1986). Some probabilistic and statistical problems in the analysis of DNA sequences. *Lectures on Mathematics in the Life Sciences*, 17, 57–86.

- **skilling2006nested**: Skilling, J. (2006). Nested sampling for general Bayesian computation. *Bayesian Analysis*, 1(4). https://doi.org/10.1214/06-BA127

- **roberts1997scaling**: Roberts, G.O., Gelman, A., & Gilks, W.R. (1997). Weak convergence and optimal scaling of random walk Metropolis algorithms. *Annals of Applied Probability*, 7(1), 110–120. https://doi.org/10.1214/aoap/1034625254

- **atchade2005adaptive**: Atchadé, Y.F. & Rosenthal, J.S. (2005). On adaptive Markov chain Monte Carlo algorithms. *Bernoulli*, 11(5), 815–840. https://doi.org/10.3150/bj/1130077595

- **jukes1969**: Jukes, T.H. & Cantor, C.R. (1969). Evolution of Protein Molecules. In H.N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, pp. 21–132. Academic Press. https://doi.org/10.1016/B978-1-4832-3211-9.50009-7

- **kimura1983**: Kimura, M. (1983). *The Neutral Theory of Molecular Evolution*. Cambridge University Press. https://doi.org/10.1017/CBO9780511623486

- **saitou1987nj**: Saitou, N. & Nei, M. (1987). The neighbor-joining method: A new method for reconstructing phylogenetic trees. *Molecular Biology and Evolution*, 4(4), 406–425. https://doi.org/10.1093/oxfordjournals.molbev.a040454

- **monaghan1992sph**: Monaghan, J.J. (1992). Smoothed particle hydrodynamics. *Annual Review of Astronomy and Astrophysics*, 30, 543–574. https://doi.org/10.1146/annurev.aa.30.090192.002551

- **parkinson1996gdop**: Parkinson, B.W. & Spilker, J.J. Jr. (Eds.) (1996). *Global Positioning System: Theory and Applications, Vol. I*. American Institute of Aeronautics and Astronautics.
