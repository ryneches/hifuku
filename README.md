# Hifuku (被覆)

[![CI](https://github.com/ryneches/hifuku/actions/workflows/ci.yml/badge.svg)](https://github.com/ryneches/hifuku/actions/workflows/ci.yml)
[![Docs](https://github.com/ryneches/hifuku/actions/workflows/docs.yml/badge.svg)](https://hifuku.vort.org/)
[![codecov](https://codecov.io/gh/ryneches/hifuku/branch/main/graph/badge.svg)](https://codecov.io/gh/ryneches/hifuku)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

GPU-accelerated mapping of the phylogenetic likelihood landscape over tree space.

**Documentation, theory and API reference: [hifuku.vort.org](https://hifuku.vort.org/)**

[![Ten Nucleocytoviricota core genes, each surveyed on its own chart (left), and the elite trees of all ten projected onto one map (right)](https://raw.githubusercontent.com/ryneches/hifuku/main/docs/theory/figures/ncldv-ordination-map.png)](https://hifuku.vort.org/theory/)

*Ten core genes of the Nucleocytoviricota. Left: each gene
surveyed on its own chart, the plane fixed by three anchor trees. Right: the
7714 elite trees of all ten genes on one t-SNE map, with the coordinate lines of
each chart carried onto the map. The theory overview explains how to read it.*

## What Hifuku does

Hifuku measures how the alignment log-likelihood varies across tree space, and
does not return only the single most likely tree. Each tree gets a position on a
two-dimensional chart and a height equal to its alignment log-likelihood. The
chart is fixed by three anchor trees, the neighbor-joining trees of three genes.
The height is computed exactly by Felsenstein pruning. It is a likelihood, not a
free-energy estimate and not a posterior density, so Hifuku is a mapping tool
and not an optimizer or a posterior estimator.

An elite-archive (MAP-Elites) survey fills the map. The chart is divided into
niches, and the survey keeps the best tree it finds in each niche. Each step
selects an occupied niche, changes its elite with a tree move (NNI, SPR, a branch
slide or a branch scale), computes the log-likelihood of the new tree, and places
it. By default the survey halts when a doubling of effort no longer multiplies
the QD-score of the archive by more than a set factor.

MAP-Elites is an illumination algorithm, not an optimizer (Mouret and Clune
2015). An optimizer returns one best solution. An illumination algorithm returns
the best solution in each region of a feature space, so it shows how fitness
varies across that space. In Hifuku the feature space is the chart, and the
fitness is the log-likelihood.

The distance between two trees is

```
d² = (1 − w)(1 − B/√(AC)) + w·RF/(2m − 6)
```

over the `m` taxa that the two trees share. The first term is a normalized
branch score, after Kuhner and Felsenstein (1994), and the second is the
normalized Robinson-Foulds count (Robinson and Foulds 1981). The weight `w`
runs from branch length only (0) to topology only (1).

## How a study runs

[![A survey on one chart: the anchor trees, the niches, a step of the survey and its three outcomes](https://raw.githubusercontent.com/ryneches/hifuku/main/docs/theory/figures/survey-schematic.png)](https://hifuku.vort.org/theory/)

1. **Choose charts.** From a pool of alignments, `hifuku charts` measures every
   triple of anchor trees and keeps a small set of well-shaped charts that
   cover every gene.
2. **Survey.** `hifuku survey` fills the archive of each gene on its chart, on
   the GPU or on the CPU.
3. **Store.** A survey file holds the elites, the charts, the alignments and the
   run parameters. Each record carries a seal, and `hifuku verify` checks them.
4. **Compare genes.** Genes on different charts are compared by ordination of
   their elite trees. `hifuku.ordination` places the trees of all genes in one
   plane and measures how faithful that plane is.

`hifuku run` does steps 1 and 2 in one command.

## Installation

Hifuku is not on PyPI yet. Install it from source:

```
git clone https://github.com/ryneches/hifuku.git
cd hifuku
pip install -e .                 # the package and the hifuku command
pip install -e ".[analysis]"     # also pandas and scikit-learn
pip install -e ".[wgsl]"         # also the WebGPU engine, for GPUs without CUDA
pip install -e ".[dev,docs]"     # also the test and documentation tools
```

The GPU path uses CUDA through Numba. `--device wgsl` runs the survey on any GPU
that WebGPU reaches (Metal, Vulkan or Direct3D 12), and `--device cpu` runs it
on the CPU, more slowly. Hifuku is developed and tested on aarch64 Ubuntu 24.04
with CUDA 13 and an NVIDIA Blackwell GPU (sm_121). `env.lock` records that
environment.

### macOS

Hifuku reads and writes survey files through h5py. pip installs h5py from a
prebuilt wheel where the Python version has one. On a Python version that h5py
does not yet publish macOS wheels for, pip builds h5py from source, and the build
stops with `pkg-config probably not installed`. Either of these routes avoids
it.

With conda, take h5py from conda-forge, which builds it with its own HDF5 for
each Python version, then install Hifuku with pip:

```
conda create -n hifuku -c conda-forge python h5py
conda activate hifuku
pip install -e ".[wgsl]"
```

With Homebrew, install the HDF5 library and `pkg-config`, so that pip can build
h5py:

```
brew install hdf5 pkg-config
pip install -e ".[wgsl]"
```

If pip still does not find HDF5, give it the library's location:
`HDF5_DIR="$(brew --prefix hdf5)" pip install -e ".[wgsl]"`.

A Mac has no CUDA, so use `--device wgsl` for the GPU, or `--device cpu`.

## Quick start

Survey three genes, then read the result:

```
hifuku run tf2s.faa vltf3.faa rnapol1.faa survey.h5 --n-iters 20000
hifuku inspect survey.h5
hifuku verify survey.h5
```

In Python:

```python
from hifuku.survey_io import Survey

survey = Survey.load("survey.h5")
survey.index()   # one row per gene: chart, best log-likelihood, halt
survey.frame()   # one row per elite tree: chart coordinates, log-likelihood
survey.points()  # the elite trees
```

`hifuku --help` lists all commands, and `hifuku run --help` lists the survey
parameters.

## Documentation

The documentation is at **[hifuku.vort.org](https://hifuku.vort.org/)**:

| Page | Content |
|---|---|
| [Theory overview](https://hifuku.vort.org/theory/) | the chart, the tree metric, the survey, the halt rule, and the map of many genes |
| [Stopping a survey](https://hifuku.vort.org/theory/halt/) | the halt settings and what each costs |
| [Datums and shorelines](https://hifuku.vort.org/theory/datum/) | how to compare the elites of one archive |
| [API reference](https://hifuku.vort.org/api/) | every public module |
| [Naming and terminology](https://hifuku.vort.org/naming/) | the terms the code and the documentation use |
| [ISME 2026 poster](https://hifuku.vort.org/posters/isme2026/isme20.pdf) | a one-page summary |

To build the documentation locally:

```
mkdocs serve          # live reload at http://127.0.0.1:8000
mkdocs build --strict # static site in site/
```

## Notebooks

The [marimo](https://marimo.io) notebooks in `notebooks/` make the figures of
the documentation from stored survey data:

- `chart-selection.py`: choosing the charts for the *Nucleocytoviricota* study.
- `ordination.py`: the map of all ten *Nucleocytoviricota* genes, and how faithful it is.
- `halt_rule.py`: the halt rule, tested on 100 surveys.
- `move_mix_explore.py`: the effect of the mix of tree moves on a survey.

## Tests

```
pytest tests/
```

The GPU tests need a CUDA device.

## References

The theory pages cite their sources by section, and `references/refs.bib`
holds the full bibliography. This page cites:

- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: A maximum likelihood approach. *Journal of Molecular Evolution*, **17**(6), 368–376. <https://doi.org/10.1007/bf01734359>
- Kuhner, M.K. & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, **11**(3), 459–468. <https://doi.org/10.1093/oxfordjournals.molbev.a040126>
- Mouret, J.B. & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv preprint arXiv:1504.04909*. <https://doi.org/10.48550/arXiv.1504.04909>
- Robinson, D. & Foulds, L. (1981). Comparison of phylogenetic trees. *Mathematical Biosciences*, **53**(1-2), 131–147. <https://doi.org/10.1016/0025-5564(81)90043-2>

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
