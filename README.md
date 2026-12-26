# Hifuku (被覆)

[![CI](https://github.com/ryneches/hifuku/actions/workflows/ci.yml/badge.svg)](https://github.com/ryneches/hifuku/actions/workflows/ci.yml)
[![Docs](https://github.com/ryneches/hifuku/actions/workflows/docs.yml/badge.svg)](https://hifuku.vort.org/)
[![codecov](https://codecov.io/gh/ryneches/hifuku/branch/main/graph/badge.svg)](https://codecov.io/gh/ryneches/hifuku)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)

GPU-accelerated mapping of the phylogenetic likelihood landscape over tree space.

**Documentation, theory and API reference: [hifuku.vort.org](https://hifuku.vort.org/)**

[![Ten Nucleocytoviricota core genes, each surveyed on its own chart (left), and the elite trees of all ten projected onto one map (right)](https://raw.githubusercontent.com/ryneches/hifuku/main/docs/theory/figures/ncldv-ordination-map.png)](https://hifuku.vort.org/theory/)

*Ten core genes of the Nucleocytoviricota. Left: each gene
surveyed on its own chart, the plane fixed by three anchor trees. Right: the
7714 elite trees of all ten genes on one t-SNE map, with the coordinate lines of
each chart carried onto the map. The theory overview explains how to read it.*

## Try it in your browser

**[hifuku.vort.org/app](https://hifuku.vort.org/app/)** runs a survey on your
computer's GPU, through WebGPU, with no installation. Choose an example and a
gene, press Illuminate, and watch the elite archive fill the chart. Hover over a
niche to see how its best log-likelihood rose and the tree of its elite; click a
niche to keep it. The survey can be paused, resumed and downloaded as JSON. It
runs on your machine, and nothing is sent anywhere.

The page is a demonstration for now. It runs the two bundled examples (three
simulated genes, and ten Nucleocytoviricota marker genes), one gene at a time on
one chart that Hifuku chooses. It does not yet read your own alignments or join
charts into a map. For a study, install the Python package below.

### Browser and hardware requirements

What we have observed so far:

- **A browser with WebGPU,** on a page served over HTTPS (as the site is) or
  from `localhost`.
- **Chrome and Edge** include WebGPU, on by default on Windows and macOS; on
  Linux it may have to be turned on at `chrome://flags`. We have not yet
  checked them by hand with a desktop GPU. The automated tests run the page in
  headless Chromium.
- **Firefox** works on Linux with an Intel Iris Xe GPU once WebGPU is turned on:
  open `about:config` and set `dom.webgpu.enabled` to `true`.
- **Safari** failed in an earlier version with a shader error ("field may not
  be qualified with an address space"). The cause is in Safari's WGSL compiler,
  which on some versions of macOS emits Metal code for the WGSL built-in
  `atomicCompareExchangeWeak` that the Metal compiler refuses. Hifuku 0.28.0 no
  longer uses that built-in. We have not yet confirmed the fix in Safari, so
  please report what you see.
- **A GPU that the browser's WebGPU can reach.** The page refuses a software
  adapter, which runs on the CPU and is too slow for a survey. Headless browsers
  on Linux often offer only such an adapter.
- **Phones and tablets:** the page lays itself out for a narrow screen, but we
  have not tested a mobile browser's WebGPU.

The browser's kernels give the same results as the Python engine's: on an
NVIDIA GB10, a survey of the synthetic example matches bit for bit.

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
   the GPU.
3. **Store.** A survey file holds the elites, the charts, the alignments and the
   run parameters. Each record carries a seal, and `hifuku verify` checks them.
4. **Compare genes.** Genes on different charts are compared by ordination of
   their elite trees. `hifuku.ordination` places the trees of all genes in one
   plane and measures how faithful that plane is.

`hifuku run` does steps 1 and 2 in one command.

## Installation

You need a GPU: an NVIDIA GPU for the CUDA engine, or another GPU that WebGPU
reaches through Metal, Vulkan or Direct3D 12, for the WGSL engine.

Hifuku is not on PyPI yet. Install it from source:

```
git clone https://github.com/ryneches/hifuku.git
cd hifuku
```

Then follow the steps for your platform below.

### macOS

Use conda if you have it (Miniforge, Miniconda or Anaconda). Otherwise use
Homebrew. If you have neither, install
[Miniforge](https://github.com/conda-forge/miniforge) and use conda.

With conda:

```
conda env create -f environment.yml
conda activate hifuku
```

With Homebrew:

```
brew install hdf5 pkg-config
pip install -e .
```

If the Homebrew install stops with an error about HDF5, run this:

```
HDF5_DIR="$(brew --prefix hdf5)" pip install -e .
```

Then go to [Check the install](#check-the-install).

<details>
<summary>Why these steps</summary>

Hifuku stores its results with the Python package h5py, which needs the HDF5
library. For some Python versions, pip has no ready-made copy of h5py for
macOS, so it compiles h5py itself, and that needs HDF5 and `pkg-config` on the
Mac. conda supplies h5py already compiled, with its own HDF5, for every Python
version. Homebrew supplies HDF5 and `pkg-config`, so that pip can compile
h5py.

A Mac has no CUDA. Hifuku runs on the Mac's GPU with its WGSL engine, through
Metal. Both routes install wgpu, which the WGSL engine needs.

</details>

### Linux

```
pip install -e .                 # the package and the hifuku command
pip install -e ".[wgsl]"         # also the WGSL engine, for GPUs without CUDA
```

The CUDA engine needs the NVIDIA driver and the CUDA toolkit. Hifuku is
developed and tested on aarch64 Ubuntu 24.04 with CUDA 13 and an NVIDIA
Blackwell GPU (sm_121). `env.lock` records that environment.
`environment.yml` also works on Linux, for the WGSL and CPU engines.

Then go to [Check the install](#check-the-install).

### Optional extras

```
pip install -e ".[analysis]"     # pandas and scikit-learn
pip install -e ".[notebook]"     # anywidget, for the live views in hifuku.widgets
pip install -e ".[dev,docs]"     # the test and documentation tools
```

### Check the install

```
hifuku info
```

This prints the Hifuku version, the machine, and the engines that can run on
it. On a Mac, the engines part looks like this:

```
Engines:
  cpu   available: Apple M2 Pro
  cuda  not available: needs an NVIDIA GPU and its driver, and found none
  wgsl  available: Apple M2 Pro through Metal

hifuku run and hifuku survey use the wgsl engine (--device auto).
```

One engine that is not available is normal: a Mac has no CUDA. If a GPU
engine that you expect is not available, the line for that engine says why.
If neither GPU engine is available, hifuku uses the CPU engine.

Installation is complete. Go on to the [Quick start](#quick-start).

<details>
<summary>About the engines</summary>

Hifuku is intended to run on a GPU, and it has two GPU engines. The CUDA
engine runs on an NVIDIA GPU. The WGSL engine runs on any GPU that WebGPU
reaches, through Metal, Vulkan or Direct3D 12. The third engine runs on the
CPU. It is the reference that the GPU engines are checked against, and it
is slower. It is not the expected way to run a survey. `--device auto`, the
default, uses CUDA when it is there, then a GPU through WebGPU, then the CPU.
To choose one engine, give `--device cuda`, `--device wgsl` or
`--device cpu`.

</details>

## Quick start

In the `hifuku` folder that you cloned, survey three small simulated genes,
then read the result. On a GPU the survey takes a few seconds: about 4 s,
start to finish, with the CUDA engine on an NVIDIA GB10. The genes are a run
of the study `studies/synthetic-2d/`.

```
GENES=studies/synthetic-2d/results_alignments/20261211T083210Z
hifuku run --metric branch_score \
    $GENES/geneA.fasta $GENES/geneB.fasta $GENES/geneC.fasta survey.h5
hifuku inspect survey.h5
hifuku verify survey.h5
```

`hifuku run` names the engine it uses, and then the file it wrote.

The tree metric of the charts is the quartet metric by default. These small
genes share too few taxa for it, so the command above gives
`--metric branch_score`. Leave the flag out for a data set of real genes.

In Python:

```python
from hifuku.survey_io import Survey

survey = Survey.load("survey.h5")
survey.index()   # one row per gene: chart, best log-likelihood, halt
survey.frame()   # one row per elite tree: chart coordinates, log-likelihood
survey.points()  # the elite trees
```

`hifuku --help` lists all commands, and `hifuku run --help` lists the survey
parameters. Each command takes `--threads N`, which limits the CPU threads
that it uses. Give `--threads 1` when many hifuku processes share the CPUs,
for example in a cluster job. The
[Machine and Engines](https://hifuku.vort.org/api/system/#cpu-threads) page
tells how to run hifuku under a scheduler.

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
pytest tests/                               # the default suite
pytest tests/ --datasets -m datasets        # the example data
pytest tests/ --optional=bench,nested       # also two optional groups
pytest tests/ --optional=all                # also every optional group
make test-web                               # the browser tests
HIFUKU_OPTIONAL=all make test-web           # the browser tests, every group
scripts/release_check.sh                    # before a release, on a CUDA machine
```

The GPU tests need a CUDA device. Without one, they skip.

### Optional test groups

The default suite skips the tests of the optional groups. To run a group,
give its name to `pytest --optional`, or to the variable `HIFUKU_OPTIONAL`
for the browser tests. Separate two or more names with commas. The name
`all` turns on every group. An unknown name stops the run with an error
that lists the groups. The file `tests/optional_groups.json` holds the list
for both suites.

| Group | The tests |
|---|---|
| `milestone` | tests written to reach a construction milestone, which no longer exercise a likely failure |
| `export_full` | the full browser export written and checked from Python, and the NCLDV quartet build against the exported example |
| `platform_pins` | digits pinned on one platform, libm or device |
| `quartet_full` | full-size quartet surveys and builds on the NCLDV markers (Python and web) |
| `bench` | wall-clock and speed-ratio assertions, the smoke-size `scripts/bench.py` survey level, and the browser 2 s GPU task bound on hardware |
| `docs_full` | the documented quick starts at their documented budgets |
| `nested` | tests implied by a default sibling on the same or a larger input, or by the same check in a cheaper form |
| `survey_statistics` | statistical properties of whole real surveys (halt calibration, coherence, CPU against GPU in distribution) |
| `arithmetic_variants` | `each_arithmetic` items in a float-float variant other than the one production chooses |
| `wgsl_full` | the full parametrized products of the WGSL kernel tests and the 20-state incremental walk |
| `engines_agree` | CUDA against WGSL or host comparisons beyond one representative per component (CUDA machines only) |
| `scale_full` | the largest taxon counts of scale tests whose default cases reach the same branch |

When to run a group:

- Before a release, run every group.
- For an ordinary commit, run a group only if the change can break what
  the group tests. For example, run `wgsl_full` after a change to a WGSL
  kernel, and `bench` after a change that can make a survey slower.

CI runs the default suite on each push and pull request. It runs every
group once a week, and on a pull request with the label `optional-tests`.
The CI runners have no CUDA device, so the CUDA tests skip there.

### The release check

Do these steps on a machine with a CUDA device, before you publish a
release:

1. Go to the checkout that holds the study results (`studies/*/results_*`,
   the GTDB download included). A fresh clone or a worktree does not hold
   them.
2. Commit or stash each change to a tracked file.
3. Check out the commit to release.
4. Run `git fetch origin refs/notes/release-checks:refs/notes/release-checks`.
5. Run `scripts/release_check.sh`.
6. If the script passes, run `git push origin refs/notes/release-checks`.
7. Tag the commit and publish the release.

If the release workflow fails because it finds no record, do steps 5 and 6
on the tagged commit. Then run the failed jobs of the workflow again.

The script writes the browser export on the device of the machine. Then it
runs the Python suite with `--optional=all --datasets` and the browser
suite with `HIFUKU_OPTIONAL=all`. It keeps a record of the run as a git
note on the commit: the commit, the date, the machine, the test counts,
and whether the run passed. A run passes when no test fails and each skip
is for a float-float variant that the device does not support. A skip for
a missing CUDA device, WebGPU adapter or study data fails the run. The
script refuses to start if a tracked file differs from the commit, and
again if `make sync fixtures` changes a tracked file. The release workflow
does not publish a release whose commit has no passing record.

The default suite skips the groups because their tests cost much time
and find few faults that the default tests do not find. A git note
attaches the record to the commit without a change to the commit, so the
tagged commit and the commit that the record names are the same.

### The example data

The command with `--datasets` tests the example data distributed with hifuku: the stored
synthetic and *Nucleocytoviricota* surveys. It checks that every record matches
its seal, and that this commit reads each file and writes it again with the
same contents. These surveys take more than a few minutes to make again, so
the default suite skips their tests. CI runs them on a runner without CUDA,
where the CUDA replays skip, and where only the synthetic survey, which the
repository holds, is present. Before a release is tagged, they run on a
machine with a CUDA device and the *Nucleocytoviricota* surveys.

## References

The theory pages cite their sources by section, and `references/refs.bib`
holds the full bibliography. This page cites:

- Felsenstein, J. (1981). Evolutionary trees from DNA sequences: A maximum likelihood approach. *Journal of Molecular Evolution*, **17**(6), 368–376. <https://doi.org/10.1007/bf01734359>
- Kuhner, M.K. & Felsenstein, J. (1994). A simulation comparison of phylogeny algorithms under equal and unequal evolutionary rates. *Molecular Biology and Evolution*, **11**(3), 459–468. <https://doi.org/10.1093/oxfordjournals.molbev.a040126>
- Mouret, J.B. & Clune, J. (2015). Illuminating search spaces by mapping elites. *arXiv preprint arXiv:1504.04909*. <https://doi.org/10.48550/arXiv.1504.04909>
- Robinson, D. & Foulds, L. (1981). Comparison of phylogenetic trees. *Mathematical Biosciences*, **53**(1-2), 131–147. <https://doi.org/10.1016/0025-5564(81)90043-2>

## License

BSD 3-Clause. See [`LICENSE`](LICENSE).
