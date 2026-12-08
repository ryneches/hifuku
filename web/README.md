# The browser application: development notes

The page `docs/app.md` runs a Hifuku survey in the browser on the WGSL
kernels, through WebGPU. Its code is the plain JavaScript in `docs/app/`,
which the site serves as it is: there is no build step, so the files under
`docs/app/` are the source and what runs. This folder, `web/`, holds only the
tools that check that code. Nothing in it is served.

## What Python writes

Python prepares every survey the page runs, and the page replays it. Before
you run the tests or build the site, and after any change to Hifuku, run:

```
python scripts/web_export.py
```

It writes `docs/app/data/` (the example datasets, their frameworks and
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

## The widgets

The page draws its chart, trace and tree with the three widgets in
`widgets/` at the root of the repository, which notebooks also use
(`hifuku.widgets`). `widgets/` is their source. The page loads a copy in
`docs/app/widgets/`. After an edit to a widget, run:

```
python scripts/sync_widgets.py
```

`tests/test_widgets_sync.py` fails while the copy differs from the source.
The widget tests are beside each widget, and `npm test` runs them in a
simulated document (happy-dom).

## Checks

```
cd web
npm ci
npm run check    # tsc --noEmit --checkJs over docs/app, widgets and the tests
npm test         # Vitest, under Node with Dawn (the webgpu package)
```

The tests run the kernels on the machine's WebGPU adapter, a software one
included. On Linux, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`
runs them on Mesa's llvmpipe, as CI does. Each JavaScript module is compared
with what Python computes:

| Module | Compared with | Strictness |
|---|---|---|
| `numeric.js` | `math.fsum`, `np.quantile`, `.17g` | bit for bit |
| `rng.js` | numpy's PCG64 and `Generator.integers` | bit for bit |
| `walkstate.js`, `landscape.js` | Newick and landscape rows | bit for bit |
| `halt.js` | the QD-score rule | decisions equal; the growth exponent within 4 ulp |
| `gpu/walk.js`, `gpu/archive.js` | one pass of 512 walkers | 99% of niches equal; fitness within 1e-4 |
| `driver.js` | a whole survey of the synthetic gene B | elite count within 10%, best within 1e-3 |

On an NVIDIA GB10 the pass and the survey match Python exactly.

## The page in a browser

`smoke.mjs` serves a built site and runs the page in headless Chromium:
a survey of the synthetic gene B to its halt, a hover trace, a click tree,
the Labels toggle, the JSON download, a run that pauses and resumes and
ends with the same survey, the reset when the gene changes, a pause on an
NCLDV gene and a new gene while paused, reduced motion, and the bottom
sheet at a phone viewport. It needs Playwright's Chromium (`npx playwright
install --with-deps chromium`):

```
mkdocs build -d /tmp/hifuku-site
cd web && npm run smoke -- /tmp/hifuku-site --software
```

Headless Chromium on Linux does not reach every GPU; on an NVIDIA GB10 it
offers only its software adapter, SwiftShader, which `--software` allows.
The page refuses that adapter without it, as it should. Safari, and Chrome on
a desktop, are checked by hand.

## Vendored libraries

`npm run vendor` copies uPlot from `node_modules` into
`widgets/trace/vendor/`, with its version and license in
`widgets/trace/vendor/VENDOR.md`.

## The browser benchmark

`docs/benchmarks/browser.md` runs `docs/app/bench.js`: the device profile
(`docs/app/gpu/profile.js`, which runs the probes Python exports in
`profile.json`), the calibration workloads of `scripts/bench.py`
(`docs/app/gpu/calibrate.js`, with the kernels of `bench.json`) and the
app's survey, and writes records in `bench.py`'s format (`docs/app/host.js`).
`test/bench.test.js` checks the modules under Dawn, and a smoke test runs the
whole page in headless Chromium:

```
mkdocs build -d /tmp/hifuku-site && cd web && npm run smoke:bench -- /tmp/hifuku-site --out records.jsonl
```

On a system that the pinned Playwright does not support yet, set
`HIFUKU_CHROMIUM` to another Chromium, for example the headless shell that a
newer `npx playwright install chromium-headless-shell` downloads. The
headless shell runs WebGPU on SwiftShader, Chrome's software adapter.
