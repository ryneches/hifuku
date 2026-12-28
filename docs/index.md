# Hifuku (被覆)

GPU-accelerated mapping of the phylogenetic likelihood landscape over tree space.

Hifuku measures how the alignment log-likelihood varies across tree space, rather
than returning only the single most likely tree. Each tree is given a position in
a two-dimensional coordinate system built from three anchor trees and a height
equal to its alignment log-likelihood, computed exactly by the Felsenstein
pruning recursion. The result is a map of log-likelihood over that coordinate
system. The height is a directly computed likelihood, not a free-energy estimate
and not a posterior density, so Hifuku is a mapping tool rather than an optimizer
or a posterior estimator.

**An elite-archive (MAP-Elites) survey** fills the map. The chart is partitioned
into niches, and the survey keeps the best (highest log-likelihood) tree found in
each niche. Each step selects an occupied niche, varies its elite with a tree
move, evaluates the offspring, and places it. By default, the survey halts when
a doubling of effort multiplies the QD-score of the archive by a set factor or
less. This spreads the
measurement across the whole chart rather than concentrating near one maximum.
All mutable state is GPU-resident on the device path; the CPU survey is the
reference for parity.

MAP-Elites is an illumination algorithm, not an optimizer (Mouret & Clune 2015).
An optimizer returns the single best tree; an illumination algorithm returns the
best tree in each region of a feature space, revealing how fitness varies across
it. Hifuku applies this quality-diversity view to phylogenetics, so the output is
a map of the likelihood landscape rather than a point estimate.

!!! tip "Try it in your browser"
    [The browser page](app.md) runs a survey on your computer's GPU, through
    WebGPU, with no installation. Open your alignments or an example, choose
    a gene and a chart, press Illuminate, and watch the elite archive fill the chart; hover over a niche
    to see how its best log-likelihood rose and the tree of its elite. The
    survey runs on your machine, and nothing is sent anywhere.

    The page is a demonstration for now. It runs one gene at a time on one
    chart. It opens two bundled examples and reads your own alignments. It needs
    a browser with WebGPU and a GPU that the browser can reach: Chrome or Edge,
    Firefox with `dom.webgpu.enabled` set to `true` in `about:config`, or
    Safari. For a study, install the Python package (see
    [Quick start](#quick-start)).

!!! note "Conference poster"
    A one-page overview of the approach: [*Shedding light on the dark landscape of
    tree space*](posters/isme2026/isme20.pdf).

## Core concepts

**Global taxon namespace.**
All alignments share a single taxon table. Coordinates are indexed in the global
namespace and masked for taxa absent from a given tree, so maps from different
genes are directly comparable once produced from the same shared table.

**Two-dimensional coordinate system.**
Three anchor trees, one neighbor-joining tree per gene, fix a triangle in the
plane through their pairwise distances. Any tree is located in the triangle by its
barycentric coordinates (lambda1, lambda2, lambda3), computed from its distances
to the three anchors. Two coordinates resolve saddles and mixed topologies that a
single distance from one reference tree collapses onto the same value.

**Two distances between trees.**
The distance places each tree on the chart, and so decides which trees compete
for a niche. Hifuku offers two, and both are Euclidean on one comparison set,
so the chart is an orthogonal projection.

- *The quartet metric* (the default). For each set of four taxa, a tree gives a
  probability distribution over the three unrooted topologies of those taxa,
  from its own topology and edge lengths. The squared distance between two
  trees is the Jensen-Shannon divergence (lin1991divergence) between their
  distributions, averaged over a sample of quartets. It extends the quartet
  distance (estabrook1985comparison) to trees with branch lengths. The square
  root of the divergence is a metric (endres2003metric). See
  [The Quartet Metric](theory/quartet-metric.md).
- *The branch-score metric*. A normalized branch score (kuhner1994branch)
  combined with the Robinson-Foulds count (robinson1981rf) under a weight `w`
  in [0, 1], from pure branch length to pure topology. See
  [The Branch-Score Metric](theory/branch-score-metric.md).

`--metric quartet` or `--metric branch_score` selects the distance.

**Height from the log-likelihood.**
The height of the map is the alignment log-likelihood, evaluated at each tree by
the Felsenstein pruning recursion. It is read directly from the likelihood and
does not depend on the survey parameters.

**Elite archive.**
The archive keeps the best tree per niche. Coverage grows as the survey discovers
new niches, and elevation improves as it refines the elite within a niche. The
archive renders the map elevation, an interpolated surface, and per-elite
coordinates for joint analysis.

## Quick start

The command line surveys a set of genes in one step. Run this in the
`hifuku` folder that you cloned. On a GPU the survey takes a few seconds:
about 4 s, start to finish, with the CUDA engine on an NVIDIA GB10. The genes
are a run of the study [`synthetic-2d`](studies/synthetic-2d/README.md).

```
GENES=studies/synthetic-2d/results_alignments/20261211T083210Z
hifuku run --metric branch_score \
    $GENES/geneA.fasta $GENES/geneB.fasta $GENES/geneC.fasta survey.h5
hifuku inspect survey.h5
```

The tree metric of the charts is the quartet metric by default. These small
genes share too few taxa for it, so the command above gives
`--metric branch_score`. Leave the flag out for a data set of real genes.

The Python API runs a survey and exposes the intermediate objects. This
example surveys gene A on the chart of the three genes, with the CUDA engine:

```python
from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle
from hifuku.backend import RunContext
from hifuku.driver import run_survey
from hifuku.gpu_backend import CudaBackend
from hifuku.nj import nj_tree
from hifuku.params import ArchiveParams
from hifuku.substitution import jc69
from hifuku.taxa import TaxonTable

taxa = TaxonTable()
genes = "studies/synthetic-2d/results_alignments/20261211T083210Z"
paths = [f"{genes}/gene{g}.fasta" for g in "ABC"]
alignments = [load_alignment(p, taxa) for p in paths]
anchors = [nj_tree(a, taxa) for a in alignments]      # one NJ anchor per gene

context = RunContext(
    anchors=tuple(anchors), alignment=alignments[0], model=jc69(),
    start_trees=[anchors[0]], triangle=AnchorTriangle.from_anchors(*anchors),
    taxon_table=taxa,
)
result = run_survey(CudaBackend(), context, ArchiveParams(seed=0))
archive = result.archive                              # EliteArchive
```

On a GPU without CUDA, give `run_survey` a `WgslBackend` (from
`hifuku.wgsl.backend`) in place of `CudaBackend`. A `CpuBackend` (from
`hifuku.cpu_backend`) runs the same survey without a GPU.

`archive` is an `EliteArchive`. Read its elites, coordinates, and surface with
the accessors in the [Elite Archive (CPU)](api/archive.md) reference. The
neighbor-joining anchors and the chart are shared across genes, so per-gene
archives land in one common frame.

## Requirements

- Python 3.12 or later, on Linux or macOS
- A GPU: hifuku is intended to run on one. The CUDA engine needs an NVIDIA
  GPU. The WGSL engine runs on other GPUs through Metal, Vulkan or Direct3D 12.
  The CPU engine runs without a GPU. It is the reference that the GPU engines
  are checked against, not the expected way to run a survey.
- Install: `pip install -e .`, or `conda env create -f environment.yml`. The
  README gives the steps for each platform, including the HDF5 library on
  macOS.
- Development environment, pinned in `env.lock`: aarch64 Ubuntu 24.04,
  CUDA 13, NVIDIA Blackwell (sm_12x)
- Run tests: `pytest tests/`. The tests of the example data distributed with
  hifuku (the stored synthetic and *Nucleocytoviricota* surveys) run with
  `pytest tests/ --datasets -m datasets`. The optional test groups run with
  `pytest tests/ --optional=<group>[,<group>...]` or `--optional=all`, and the
  browser tests with the variable `HIFUKU_OPTIONAL`. Before a release, run
  every group with `scripts/release_check.sh` on a machine with a CUDA device.
  For an ordinary commit, run a group only if the change can break what the
  group tests. The README lists the groups.

## License

BSD 3-Clause. See `LICENSE`.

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
- **estabrook1985comparison**: Estabrook, G.F., McMorris, F.R., & Meacham, C.A. (1985). Comparison of Undirected Phylogenetic Trees Based on Subtrees of Four Evolutionary Units. *Syst. Zool.*, 34(2), 193. <https://doi.org/10.2307/2413326>
- **lin1991divergence**: Lin, J. (1991). Divergence measures based on the Shannon entropy. *IEEE Trans. Inf. Theory*, 37(1), 145–151. <https://doi.org/10.1109/18.61115>
- **endres2003metric**: Endres, D.M. & Schindelin, J.E. (2003). A new metric for probability distributions. *IEEE Trans. Inf. Theory*, 49(7), 1858–1860. <https://doi.org/10.1109/tit.2003.813506>
- **kalyaanamoorthy2017modelfinder**: Kalyaanamoorthy, S. et al. (2017). ModelFinder. *Nat. Methods*, 14(6), 587–589. <https://doi.org/10.1038/nmeth.4285>
- **lytrong2022alisim**: Ly-Trong, N. et al. (2022). AliSim. *Mol. Biol. Evol.*, 39(5). <https://doi.org/10.1093/molbev/msac092>
- **jukes1969**: Jukes, T.H. & Cantor, C.R. (1969). Evolution of Protein Molecules. In H.N. Munro (Ed.), *Mammalian Protein Metabolism*, Vol. 3, pp. 21–132. Academic Press. <https://doi.org/10.1016/B978-1-4832-3211-9.50009-7>
- **kimura1983**: Kimura, M. (1983). *The Neutral Theory of Molecular Evolution*. Cambridge University Press. <https://doi.org/10.1017/CBO9780511623486>
- **saitou1987nj**: Saitou, N. & Nei, M. (1987). The neighbor-joining method: A new method for reconstructing phylogenetic trees. *Mol. Biol. Evol.*, 4(4), 406–425. <https://doi.org/10.1093/oxfordjournals.molbev.a040454>
- **spilker1996gdop**: Spilker, J.J. Jr. (1996). Satellite constellation and geometric dilution of precision. In B.W. Parkinson, J.J. Spilker Jr., P. Axelrad & P. Enge (Eds.), *Global Positioning System: Theory and Applications, Vol. I*, 177–208. American Institute of Aeronautics and Astronautics. <https://doi.org/10.2514/5.9781600866388.0177.0208>
