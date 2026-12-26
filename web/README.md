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

Python writes the example alignments, the shader sources and the reference
values. The page builds its own frameworks and runs its own surveys.
`make export` runs `scripts/web_export.py` when a file under `src/hifuku`,
the script or an exported study's alignments is newer than its last run. It
writes `docs/app/data/` (the files that the page reads, listed below) and
`web/fixtures/` (the values that the JavaScript tests compare with, and the
frameworks that Python builds in `web/fixtures/frameworks/`). It needs a
WebGPU device: a GPU, or Mesa's llvmpipe on Linux.

The data files of the page, in `docs/app/data/`:

| File | Content |
|---|---|
| `examples/index.json` | The manifest of the examples: for each example, its name and the list of its files |
| `examples/<key>/` | The alignment files of one example, as they are, with their own names |
| `defaults.json` | The defaults that the page uses to build a framework from alignments |
| `kernels-<arithmetic>.json` | The WGSL kernel sources of one arithmetic variant, stored by SHA-256 |
| `probe.json` | The result of the probe kernels that the page uses to choose an arithmetic |
| `profile.json` | The probe kernels of the device profile of the browser benchmark |
| `bench.json` | The kernels of the calibration workloads of the browser benchmark |

The page opens an example as it opens files that a reader drops: it reads
the manifest, fetches the files of the example, and gives them to the same
intake. It makes the trees, the charts and the tasks from the alignments, as
it does for any files. An example is one whole data set, so its files do not
join the genes of the data set that the page shows. The page shows the
Examples button when it has read the manifest.

The export is not in the repository. It holds floating-point results that
differ in their last bits from one CPU to another, and a committed copy
could fall behind the code. CI writes it from each commit: once for the
JavaScript tests, and again in the documentation build, so the deployed page
runs the code it is built from. Without it, the tests stop and name the
command, and the page says that the site was built without its data.

Three fixtures, `pass.json`, `newick.json` and `survey.json`, hold what a GPU
computed, so the JavaScript tests compare with them within tolerances.

The export also writes one framework of the quartet metric,
`frameworks/ncldv_markers_quartet.json`, from the NCLDV alignments. Its file
holds the constants of the metric and the sample size N_g of each gene.
The tests compare the quartet build of the page with it. The fixture
`quartet.json` holds its tasks,
setups and the anchor distances on the placement taxa of each gene, the
anchor distances of its chart search, and one pass of the
gene primase on the device. The fixture `quartet_pairs.json` holds the
elites of a short survey of one gene: their quartet columns on the cloud
sample, the numba squared distance of each pair with its float32 bound, and
the float64 minimum spanning tree with its extension factor.
`quartet_layers.json` holds the places that Python's `locate_tree` gives a
few trees on that gene's placement.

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

## The page lifecycle

One statechart, `docs/app/lifecycle.js`, holds every state of the page and
every move between states. It has no DOM and no GPU code. Its function
`transition(state, event)` gives the next state and a list of effects. An
effect is a plain object, for example `{kind: "open", leg, from: "seed"}`.
The statechart does no work itself, so its tests need no device and no
asynchronous code.

`docs/app/page.js` holds the page state and `dispatch(event)`. The dispatch
runs `transition`, stores the new state, and gives each effect to its
runner. A runner does the asynchronous work and sends its result back as an
event, also when the work fails. An event that comes during a dispatch
waits in a queue. After the queue is empty, the page draws one time.

The page state has three regions:

- **device**: `ok`, or `lost`. After a device loss, Illuminate, Resume,
  Continue and Restart are off, and kept surveys still show.
- **data**: `empty`, `building` (the page reads data files or makes the
  base framework of a data set and metric), or `held`. The field `prep`
  of the page state holds the preparation of a chart search, or null: the
  steps `PREP_STEPS` (data, trees, pairs, placement, probe), whether the
  quartet fallback made them run again, and the state of the walker probe
  (`waiting`, `running`, `done`, `failed` or `skipped`) with its walker
  count, its `cached` and `stated` flags and its failure reason.
- **survey**: the phase of the survey at the address shown, with the
  spanning tree of its elites (`none`, `asked`, `drawn` or `stopped`).
  `asked` means that a request for a tree can be under way: the tree
  region makes no request when it has too few elites, on a quartet chart
  at a checkpoint, and on a quartet chart while the page leaves the
  survey.
  - `none`: the address has no survey. Illuminate starts one.
  - A live survey has a backend on the device: `opening`, `running`,
    `stopping` (a pause is asked for), `paused`, `finished` (at its halt or
    its budget), `leaving` (the leg ends at its next checkpoint) and
    `saving` (the page saves the device state and releases the backend).
  - A kept survey has no backend, and the store (`store.js`) holds it:
    `keptPaused` and `keptFinished` have a saved state that Resume or
    Continue opens again, `readonly` has a saved state that this device
    cannot restore, and `ended` has no saved state.

The state also holds `shown`, the address shown, and `target`, the address
that the page goes to, or null. The run state of the buttons
(`controls.js`) is a function of the state: for example, a live and a kept
paused survey both show Resume. While the survey opens or saves, or the
data region builds, or the page goes to an address, the statechart does
not take a press, a selection or a load of data. The readout then tells the
reader what to do again, and when. While the leg of a left survey ends
(`leaving`), the statechart takes a selection, and the last selection
gives the address that the page goes to. The statechart takes the Stop of
the spanning tree in each state. A drop of Newick files alone adds layers
and does not go to the statechart, so the page takes it in each state.

**The branch-score fallback.** A build that fails sends `BUILD_FAILED`.
Its field `noChart` is true when no triple makes a usable chart. The build
worker posts this flag, and `buildAside` gives a `NoUsableChartError`
(charts.js). When the quartet chart search has no usable chart for a data
set that the page does not show, the statechart goes to that data set
under the branch score. The readout then tells the reader why. On the
data set shown, the page shows the address shown again, and the readout
says that the page stays on the branch score.

**The preparation of a chart search.** Loading the page opens the device
and runs the arithmetic check, and nothing heavier. The chart search and
the walker probe wait for a data load. When a go to a data set makes the
base framework with a chart search, the event `BUILT` has the field
`searched` true, and the statechart starts a preparation (`prep`). When the
store already holds the framework, `searched` is false, the page holds no
preparation, and no popup and no probe follow. The walker probe runs after
the chart search, when the first chart of the data set is shown: the event
`SHOWN` of that address gives the effect `probe`. The probe runner
(`runner.js`) fits the walker count for the gene shown, with
`fitWalkerCount` of `backend.js`, which `Backend.open` also uses. It sends
`PROBED` with the walker count and the flags `cached` (kept sweeps gave the
count with no timed pass) and `stated` (the run settings state the count),
or `PROBE_FAILED` with the reason. It sends one of the two on every path,
also after a device loss. A result for an address that is not the address
shown ends the probe as failed, so the page does not stay busy. A failed
probe leaves the page usable, and
Illuminate then measures the walker count again. While the probe runs, the
page is busy with the reason `probing`: it refuses the actions that a
building page refuses, and the readout says to wait for the end of the
probe. A failed chart search sets a waiting probe to `skipped`. The
quartet fallback starts the preparation again (`fallback` true), and the
probe waits again.

The popup shows the preparation. `prepare.js` makes one modal dialog with
the list of the steps, a keep area that asks to keep the GPU measurements
and the settings, and the figure. It takes the step events of the build
through the view `prep` of `navigation.js` (`open`, `step`), and the
preparation of the page state through `track(prep)` on each draw. The page
state ends the steps: a probe that is done, failed or skipped (after a
build or a show that failed, with the reason that `BUILD_FAILED` or
`SHOW_FAILED` carries), or no preparation at all (a go that ran no chart
search), which closes the popup. `prepfigure.js` draws the figure on a
canvas: the tree of each gene, the matrix of anchor pairs and the triples
of the placement. The matrix is turned 45 degrees: its diagonal lies along
the bottom, and its upper triangle rises above it. It chooses a tier by
the count of genes and the width of the canvas: a tree below each gene on
the diagonal, or a plain colored grid with the trees in a strip above it.
The figure has a bounded size: above `MATRIX_CELLS_MAX` genes a cell
stands for a block of genes, and above `PLACEMENT_GLYPHS_MAX`
triples a glyph stands for a group of triples, each with the best quality
of its pairs or triples. Both modules read the state and send no event
that changes the survey. The popup closes by itself when the reader agreed
on an earlier visit, or declined earlier in this visit; a decline lasts
only for the visit, so the next visit asks again. Otherwise it shows the
keep area. Nothing goes to browser storage until the reader presses Keep
(`settings.js`).

**The leg rule.** Each open of a backend, and each Continue, starts a new
leg, with a new id. A Resume goes on in the same leg. Every
event of a leg carries its id. The statechart drops an event whose id is
not the id of the live leg. The runners compare the same id before they
draw a result, so a stale result changes neither the state nor the view.
A late spanning tree is the one result that has a use
after its leg: `tree.js` puts it in the kept entry when the entry has the
leg of the request.

**The humble views.** A view draws from the page state and sends the
reader's actions as events. It decides no move of the lifecycle. A view
may hold its own small state, for example the open tool or the chart's
view, but no state of the survey.

Each effect runs in one module:

| Effects | Runner |
|---|---|
| `open`, `run`, `askPause`, `resume`, `leave`, `saveAndRelease`, `release`, `probe` | `runner.js` |
| `build`, `show`, `restore`, `keep`, `keepFailed`, `keepReadonly`, `goLive`, `loadData` | `navigation.js` |
| `askTree`, `stopTree` | `tree.js` |
| `notice` | `surveyview.js` |

The modules of the page lifecycle, and the one task of each:

| Module | Task |
|---|---|
| `lifecycle.js` | The statechart: the page state, the events, the effects and `transition` |
| `page.js` | The page state and the dispatch, which runs each effect through its runner |
| `runner.js` | The legs of a survey: open a backend, run the checkpoint loop (`driver.js`), pause, resume, leave, save and release; the walker probe of a preparation |
| `prepare.js` | The popup of the preparation: the steps, the keep area and the buttons |
| `prepfigure.js` | The figure of the popup: the gene trees, the anchor-pair matrix and the triples |
| `navigation.js` | The moves between addresses and data sets: build a base framework, go to an address, show a kept survey, keep a survey in the store and load data files |
| `tree.js` | The minimum spanning tree of the elites, in a worker, and the quartet pair distances on the GPU |
| `layout.js` | The wide and the sheet layouts, the menus, the dialogs and the chart's view |
| `runpanel.js` | The run settings behind the ▾ of the split button |
| `loading.js` | The intake of files and examples, and the layers that Newick files add |
| `examples.js` | The manifest of the examples, their order in the lists, and the fetch of the files of one example |
| `commands.js` | The Metric, Gene and Chart selectors, the primary button, Restart and the downloads |
| `surveyview.js` | The view of the survey shown: its chart, session, progress and readout |
| `selection.js` | The selection of a niche or a pin, and the trees that the tree widget asks for |
| `main.js` | Opens the device, makes the parts of the page and connects them |

`lifecycle.test.js` checks the moves of the statechart, and `page.test.js`
checks the dispatch. `runner.test.js`, `navigation.test.js` and
`tree.test.js` check the runners with the stub backend
(`test/stub-backend.js`) and fake views.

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
| `chart.js`, `inputs.js` on the quartet framework fixture (`frameworks/ncldv_markers_quartet.json`) | the chart's and each gene's anchor distances | within the bound of two float64 readings (`precision.quartet_distance_error`) |
| `gpu/walk.js` on the quartet framework fixture | one pass of the walkers of primase | flags equal; each place within the bound of two float32 readings (`precision.quartet_lambda_error`) |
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
