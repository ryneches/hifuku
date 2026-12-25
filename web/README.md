# The browser application: development notes

The page `docs/app.md` runs a Hifuku survey in the browser on the WGSL
kernels, through WebGPU. Its code is the plain JavaScript in `docs/app/`,
which the site serves as it is: there is no build step, so the files under
`docs/app/` are the source and what runs. This folder, `web/`, holds only the
tools that check that code. Nothing in it is served.

## Commands

The `Makefile` at the root of the repository runs each step. `make help`
lists the targets.

```
make export      # the browser export, when it is out of date
make sync        # copy widgets/ and packages/ into docs/app
make test-web    # the type check and the browser tests
make docs        # the site, into site/
make smoke       # the page in headless Chromium, against site/
make check       # the Python tests, the browser tests and the smoke test
```

Each target runs the targets it needs first: `make test-web` writes the
export and the copies before it tests.

## What Python writes

Python prepares every survey the page runs, and the page replays it.
`make export` runs `scripts/web_export.py` when a file under `src/hifuku`,
the script or an exported study's alignments is newer than its last run. It
writes `docs/app/data/` (the example datasets, their frameworks and
prepared surveys, and the WGSL sources stored by SHA-256) and `web/fixtures/`
(the values the JavaScript tests compare with). It needs a WebGPU device:
a GPU, or Mesa's llvmpipe on Linux.

The export is not in the repository. It holds floating-point results that
differ in their last bits from one CPU to another, and a committed copy
could fall behind the code. CI writes it from each commit: once for the
JavaScript tests, and again in the documentation build, so the deployed page
runs the code it is built from. Without it, the tests stop and name the
command, and the page says that the site was built without its data.

Three fixtures, `pass.json`, `newick.json` and `survey.json`, hold what a GPU
computed, so the JavaScript tests compare with them within tolerances.

The export also writes one framework of the quartet metric,
`examples/ncldv_markers_quartet/`, from the NCLDV alignments. Its file holds
the constants of the metric and the sample size N_g of each gene, which the
page reads and does not compute. The fixture `quartet.json` holds its tasks,
setups and the anchor distances on the placement taxa of each gene, the
anchor distances of its chart search, and one pass of the
gene primase on the device. The fixture `quartet_pairs.json` holds the
elites of a short survey of one gene: their quartet columns on the cloud
sample, the numba squared distance of each pair with its float32 bound, and
the float64 minimum spanning tree with its extension factor.
`quartet_layers.json` holds the places that Python's `locate_tree` gives a
few trees on that gene's placement. The page lists the quartet example
among its examples and opens its framework file as it is, without a
build, because the page builds frameworks with the branch score only.
Every tool of the page works on it.

## The widgets

The page draws its chart, trace and tree with the three widgets in
`widgets/` at the root of the repository, which notebooks also use
(`hifuku.widgets`). `widgets/` is their source. The page loads a copy in
`docs/app/widgets/`. After an edit to a widget, run `make sync`.
`tests/test_widgets_sync.py` fails while the copy differs from the source.
The widget tests are beside each widget, and `npm test` runs them in a
simulated document (happy-dom).

## The packages

`packages/exact` (`@hifuku/exact`) and `packages/phylo` (`@hifuku/phylo`)
hold the code that is useful outside Hifuku. Each has its own README, its
tests in `test/` and, for `@hifuku/exact`, its fixtures in `conformance/`,
which `make fixtures` writes. The page loads a copy in `docs/app/lib/`, by
the names that the import maps of `docs/app.md` and
`docs/benchmarks/browser.md` give. After an edit to a package, run
`make sync`. `tests/test_packages_sync.py` fails while the copy differs, and
`test/boundaries.test.js` fails when a package imports the application, the
widgets, Node or a package that it does not declare.

## Checks

`make test-web` runs these in `web/`:

```
npm ci           # once, and after a change to package-lock.json
npm run check    # tsc --noEmit --checkJs over docs/app, widgets, packages and the tests
npm test         # Vitest, under Node with Dawn (the webgpu package)
```

The tests run the kernels on the machine's WebGPU adapter, a software one
included. On Linux, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`
runs them on Mesa's llvmpipe, as CI does. Each JavaScript module is compared
with what Python computes:

| Module | Compared with | Strictness |
|---|---|---|
| `@hifuku/exact` | `math.fsum`, `np.quantile`, `.17g`, `float.hex`, `round`, numpy's PCG64, SplitMix64, xoroshiro128+, the Jacobi method | bit for bit |
| `model.js`, `chart.js`, `inputs.js` | the model, the chart's constants, the device inputs | bit for bit |
| `walkstate.js`, `landscape.js` | Newick and landscape rows | bit for bit |
| `halt.js` | the QD-score rule | decisions equal; the growth exponent within 4 ulp |
| `gpu/walk.js`, `gpu/archive.js` | one pass of 512 walkers | 99% of niches equal; fitness within 1e-4 |
| `chart.js`, `inputs.js` on the quartet example | the chart's and each gene's anchor distances | within the bound of two float64 readings (`precision.quartet_distance_error`) |
| `gpu/walk.js` on the quartet example | one pass of the walkers of primase | flags equal; each place within the bound of two float32 readings (`precision.quartet_lambda_error`) |
| `driver.js` | a whole survey of the synthetic gene B | elite count within 10%, best within 1e-3 |
| `backend.js` save and restore | the survey that never stopped, on the same device | bit for bit |

On an NVIDIA GB10 the pass and the survey match Python exactly.

## The page in a browser

`smoke.mjs` serves a built site and runs the page in headless Chromium:
a survey of the synthetic gene B to its halt, a hover trace, a click tree,
the Labels toggle, the JSON download, a run that pauses and resumes and
ends with the same survey, the reset when the gene changes, a pause on an
NCLDV gene and a new gene while paused, a kept survey that shows again at
its address, the Surveys tool and its layer, the Memory section, reduced
motion, the bottom sheet at a phone viewport, and, under the quartet
metric, a paused survey's minimum spanning tree, its schema-6 download, its
trees from the downloads menu and a dropped Newick file with places. It
needs Playwright's Chromium (`npx playwright install --with-deps
chromium`):

```
make smoke
```

`make smoke` builds the site into `site/` and runs `node web/smoke.mjs site
--software`. `SITE=` names another folder.

Headless Chromium on Linux does not reach every GPU; on an NVIDIA GB10 it
offers only its software adapter, SwiftShader, which `--software` allows.
The page refuses that adapter without it, as it should. Safari, and Chrome on
a desktop, are checked by hand.

## Vendored libraries

`npm run vendor` copies uPlot from `node_modules` into
`widgets/trace/vendor/`, with its version and license in
`widgets/trace/vendor/VENDOR.md`.

## Browser benchmark

`docs/benchmarks/browser.md` runs `docs/app/bench.js`: the device profile
(`docs/app/gpu/profile.js`, which runs the probes Python exports in
`profile.json`), the calibration workloads of `scripts/bench.py`
(`docs/app/gpu/calibrate.js`, with the kernels of `bench.json`) and the
app's survey, and writes records in `bench.py`'s format (`docs/app/host.js`).
`test/bench.test.js` checks the modules under Dawn, and a smoke test runs the
whole page in headless Chromium:

```
mkdocs build -d /tmp/hifuku-site && cd web && npm run smoke:bench -- /tmp/hifuku-site --out run.json
```

On a system that the pinned Playwright does not support yet, set
`HIFUKU_CHROMIUM` to another Chromium, for example the headless shell that a
newer `npx playwright install chromium-headless-shell` downloads. The
headless shell runs WebGPU on SwiftShader, Chrome's software adapter.

`test/store-size.test.js`, in the optional group `bench`, runs one NCLDV
survey at the Quick budget and prints the host bytes of the survey that
the page keeps, part by part:

```
cd web && HIFUKU_OPTIONAL=bench npx vitest run test/store-size.test.js
```
