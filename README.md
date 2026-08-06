# Hifuku (被覆)

GPU-accelerated mapping of the phylogenetic likelihood landscape over tree space,
by an elite-archive (MAP-Elites) survey on a three-anchor 2D chart.

## What it does

Hifuku measures how the alignment log-likelihood varies across tree space, not
just the single best tree. Each tree gets a position on a two-dimensional chart
built from three neighbor-joining anchor trees and a height equal to its
alignment log-likelihood, computed exactly by Felsenstein pruning. The height is
a directly computed likelihood, not a free-energy estimate and not a posterior
density, so Hifuku is a mapping tool rather than an optimizer or a posterior
estimator.

An **elite-archive (MAP-Elites) survey** fills the map. The chart is partitioned
into niches; the survey keeps the best (highest log-likelihood) tree per niche,
and iterates select-vary-evaluate-place until discovery saturates. The chart is
a normalized branch-score metric `d^2 = (1-w) CBS^2/C_ref + w RF/R_ref` combining
the clade branch score with the Robinson-Foulds count.

MAP-Elites is an **illumination algorithm**, not an optimizer (Mouret & Clune
2015). An optimizer returns the single best solution and discards the search it
passed through. An illumination algorithm returns the best solution in each
region of a feature space, so it reveals how fitness varies across that space.
This is the quality-diversity view of search: keep a diverse archive of high
performers rather than one winner. Hifuku applies it to phylogenetics, with the
2D chart as the feature space and the alignment log-likelihood as the fitness, so
the output is a map of the likelihood landscape rather than a point estimate.

### Architecture

The device survey holds all mutable state on the GPU; the CPU survey is the
reference for parity.

```
Initialization (CPU):
  FASTA alignments (one per gene)
        │                 │
   load_alignment    nj_tree ──► three anchors ──► AnchorTriangle.from_anchors
        │                                            (chart + owned CBS/RF metric)
        └──────────────────────────────► ChainTrees2D (GPU-resident state)

Survey loop:
  select an occupied niche ──► vary its elite (NNI · SPR · branch-slide ·
    branch-scale) ──► Felsenstein log-likelihood ──► locate on the chart ──►
    place best-per-niche.  Halt on discovery saturation.

Result:
  EliteArchive ──► elevation_map / z_fidelity_map / interpolated surface
```

### Per-gene deliverable

Each survey returns an `EliteArchive`: the best tree per niche, its chart
coordinates and log-likelihood, and the accessors that render the map elevation,
an interpolated surface, and per-elite dataframes. The neighbor-joining anchors
and the chart are shared across genes, so per-gene archives land in one common
frame.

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

- **mouret2015mapelites**: Mouret, J.-B. & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv preprint* arXiv:1504.04909. https://doi.org/10.48550/arXiv.1504.04909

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
