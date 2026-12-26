# Changelog

All notable changes to Hifuku are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/). The project uses semantic versioning:
each completed task bumps the patch version, each completed phase bumps the minor
version. Entries describe the current behavior of the code, not its history; the record
of change is this file and the commit log, while the code and its comments always
describe only what is current.

## [Unreleased]

### Added
- A window on the browser page shows the preparation of a chart search.
  It lists five steps (data, trees, anchor pairs, placement and the walker
  probe) and draws the trees, the pairs and the charts as they come. For
  a large data set, one cell or one glyph of the figure shows a group of
  pairs or charts, so the figure keeps a fixed size. At the end the window
  asks to keep the GPU measurements and the settings in the browser. The
  answer is the only consent that the page asks for.
- The browser page uses almost no CPU, GPU or storage at load. The walker
  probe runs after the chart search, not at the first Illuminate. The page
  is busy while the probe runs. The welcome window is removed, and the
  welcome's steps show in the empty chart area.
- The option `--metric` of `hifuku survey` and `hifuku framework write`. It
  has the same values and the same default as the option of `hifuku charts`.
- When the quartet metric finds no usable chart, `hifuku charts` and
  `hifuku run` tell you to give `--metric branch_score`. The error is
  `hifuku.charts.NoUsableChartError`, a subclass of `ValueError`.
- A limit on the CPU threads of one hifuku process, for the BLAS library
  of NumPy and SciPy and for the Numba thread pool. Use it when many
  processes share the CPUs, for example jobs on one cluster node.
  - `hifuku.set_threads(n)` sets the limit, and `hifuku.get_threads()`
    gives the count in force. The BLAS limit applies to the process. The
    Numba limit applies to the calling thread. hifuku runs its Numba work
    on the main thread.
  - The environment variable `HIFUKU_THREADS` sets the limit when hifuku
    is imported. The option `--threads N` of each `hifuku` command sets it
    for that command, and overrides `HIFUKU_THREADS`.
  - The default is all available threads. Without a limit, hifuku does not
    change the thread counts of the libraries, and each library uses all
    the CPUs in the CPU affinity of the process. `set_threads(None)` sets
    this count, at most `numba.config.NUMBA_NUM_THREADS`.
  - A count less than 1 gives a `ValueError`. A count larger than the
    Numba thread pool gives a `UserWarning`, and hifuku uses the size of
    the pool.
  - The NumPy and SciPy wheels for Apple silicon use Apple Accelerate as
    BLAS. threadpoolctl cannot change its thread count, and Accelerate
    reads the count from `VECLIB_MAXIMUM_THREADS` when it loads. The import
    of hifuku sets this variable to the count of `HIFUKU_THREADS` before
    NumPy loads, unless the variable has a value. On such a system,
    `set_threads(n)` and `--threads N` limit Numba only.
  - New core dependency: `threadpoolctl>=3`.
  - In one measurement, four copies of a short quartet survey ran together
    on the same 4 CPUs. Each copy took more than 5 minutes without a limit,
    and 19.5 s with `HIFUKU_THREADS=1`.
- `hifuku.precision` is a package with five submodules: `formats` (the
  facts of the float32 and float64 formats, from `numpy.finfo`), `model`
  (the error rates of hifuku's arithmetic as closed forms, and the WGSL
  accuracy figures `WGSL_F32_ULP_ERROR` and `WGSL_F32_ABSOLUTE_ERROR`),
  `assumptions`, `metric` and `bounds`. It needs no GPU package. The API
  reference has a page for it.
  - `hifuku.precision.ASSUMPTIONS` lists the platform properties that the
    bounds take as given: the error of the host C library functions
    (`HOST_LIBM_ERROR`), of `math.hypot`, of `math.sin` and `math.cos` for
    |x| <= `HOST_TRIG_DOMAIN` (1024), of e^-x from `math.exp` and from
    `numpy.exp` for 0 <= x <= `HOST_EXP_DOMAIN` (708, `HOST_EXP_ERROR`),
    and of the CUDA float32 functions, and that a WebGPU device rounds to
    nearest. Each entry gives its value, its basis and its check.
    `tests/test_precision_assumptions.py` measures the host functions
    against `mpmath` on the running machine. A test in the optional group
    `platform_pins` records the error of `math.cos` far outside its domain:
    14.7u at 6381956970095103 * 2^797 on an NVIDIA GB10.
    `scripts/phylo_conformance.py` refuses a cloud whose sine and cosine
    arguments pass `HOST_TRIG_DOMAIN`.
  - New public bound functions: `gamma_bound`, `sum_difference_error`,
    `engine_total_difference_error`, `barycentric_arithmetic_error`,
    `anchor_reading` and `ff_rsqrt_start_error`.
  - The first-order float64 bounds of the quartet reference against closed
    forms and against the compiled kernels are public functions, for
    example `quartet_jsd_error`, `quartet_scaled_length_error` and
    `quartet_scale_constant_difference_error`. They are derived in
    `docs/theory/algebra/higham2002accuracy-quartet-reference-bounds.py`
    and in the scripts that each function names. `quartet_restriction_error`
    refuses a node count where its bound does not hold.
  - `quartet_floor_difference_error` bounds the difference of the quality
    floor of the compiled kernels, which evaluate the trace through the Gram
    matrices 2 H'H, and of the reference, which evaluates it through
    G = H1 Delta H2'. It includes the rounding of the histogram terms and of
    each matrix product. `quartet_baseline_difference_error` bounds the
    difference of the two values of E0, and takes the exp of the kernels
    (`numpy.exp`) and of the reference (`math.exp`) as two separate errors.
    The tolerances of the two tests that compare these values are larger:
    by 12 % and 15 % for the floor, and by 44u (4.9e-15) for E0.
  - `hifuku.constants` has two new named values that the float-float
    bounds use: `FF_TRUNCATION_TARGET` (2^-48) and
    `FF_EXPM1_REDUCTION_MARGIN`.
- `hifuku.fidelity.sampled_rows` returns the rows that a fidelity measure
  samples.
- `hifuku.precision` bounds the difference of two readings of the quartet
  framework values. Two programs that compute in float64 on the same edge
  lengths can add in different orders and use library functions that differ
  in the last bits. The bounds cover the scale constant `k_F`
  (`quartet_scale_constant_error`), the mean total and central lengths of an
  anchor (`quartet_mean_total_length_error`,
  `quartet_mean_central_length_error`), the pair quality
  (`quartet_quality_error`) and the quality floor (`quartet_floor_error`).
  The floor bound reads the matrices of the floor from the data. It holds
  when both readings put each quartet in the same length group.
  `hifuku.metric.quartet.length_groups` gives these groups.
- `buildFramework` of the browser page builds a framework with the quartet
  metric (`metric: "quartet"`), in the build worker. It finds the scale
  constant `k_F`, the distances between anchors, the pair qualities, the
  quality floors, the charts, the chart of each gene and the sample size
  `N_g`, with the same rules as the Python build, with one difference. Python
  refuses a gene that no chosen chart places (`UnplacedGeneError`). The page
  drops that gene, lists it with the reason, recomputes `k_F` and builds
  again. On the `ncldv_markers` example, its charts, its gene assignment and
  its `N_g` are those of Python. The selection tolerance, the selection
  order and `N_g` have no rounding bound, so a decision that is within
  rounding of its threshold could differ. Its `k_F`, anchor distances,
  qualities, floors and misfits differ from the Python values by at most the
  bounds of `hifuku.precision`. Its framework digest is its own, and is not
  the digest of the Python build. Two anchors are compared on the sample of
  the taxa that they share, and a pair has no distance only when it shares
  fewer than 4 taxa. `QUARTET_MIN_TAXA` applies to the placement of a gene,
  not to a pair of anchors. The **Metric** selector of the page chooses the
  quartet metric.
- The build of the `ncldv_markers` files with the quartet metric ran on one
  thread, under Node v26.8.2 on an NVIDIA GB10 (aarch64, 20 cores). It took
  38.0 s. The parts were timed separately, and their times do not sum to the
  total: 24.4 s for `k_F` and the 45 anchor pairs, 12.2 s for the misfits of
  120 triples, and 0.9 s for the rest. The branch-score build of the same
  files takes 0.3 s.
- A second tree metric, the quartet Jensen-Shannon metric
  (`hifuku.metric.QuartetMetric`), is available beside the branch score.
  For a fixed sample of quartets, each tree gives each quartet a
  distribution over its three types, from the central length of the quartet
  over the mean total quartet length of the tree. The squared distance is
  the mean Jensen-Shannon divergence of the two distributions, in bits, with
  an optional rate term. `hifuku run` and `hifuku charts` select the metric
  with `--metric quartet`, and a plan with `metric = "quartet"`. The branch
  score stays the default, and its results and digests do not change.
- A framework with the quartet metric stores the scale constant `k_F`, the
  sample cap `QUARTET_N`, the salt and the rate weight, and its digests
  include them. The chart search uses the quartet distance, its quality and
  a quality floor from Cantelli's inequality. Each gene is placed on each
  chart from one sample of the taxa that it shares with the anchors. The
  size `N_g` of that sample comes from the spread of the gene, so that its
  position error is at most the cell side. The survey stores `N_g` for each
  record, and a load checks it. For a quartet framework, `cell = "auto"` is
  `ARCHIVE_CELL`.
- The survey file schema does not change for the quartet metric. A build
  from before the quartet metric cannot read a survey file of a quartet
  framework. It computes the framework digest without the quartet fields,
  gets a different digest, and refuses the file with the message that the
  framework does not match its own digest. That message says that the file
  is edited or damaged, but the cause is the older build. A survey file of
  a branch-score framework loads in both builds.
- The CPU, CUDA and WGSL engines and the browser application run surveys
  with the quartet metric. The tests compare the engines with tolerances
  from `hifuku.precision`.
- On a quartet framework, the browser application draws the minimum
  spanning tree of the elites with its extension factor, writes the survey
  JSON, and places dropped trees. The tree uses the quartet distances of
  the elites on the sample of the taxa that all the elites share
  (`cloud_sample`), as the chart fidelity does. A worker reads the quartet
  columns of the elites. A WGSL kernel (`hifuku.wgsl.pairs` in Python, and
  `gpu/pairs.js` in the page) adds the divergences of each pair in float32,
  in chunks of `QUARTET_PAIR_SUBMIT` pairs, with a progress line and a stop
  between chunks. The page finds this tree at a pause and at the end of a
  survey. The tree is a minimum spanning tree of the exact distances, up to
  edges whose competing lengths differ by less than the float32 bound. On
  an NVIDIA GB10, on the full records of the NCLDV quartet survey (1,251 to
  1,582 elites), no edge differed from the float64 tree.
  `SurveyView.show_mst` draws the same tree from the numba distances
  (`hifuku.fidelity.minimum_spanning_tree_of_distances`). The survey JSON
  is schema 5: it holds the metric and, for the quartet metric, the
  constants of the metric, the sample size of the gene and the anchor
  distances on its placement taxa. A dropped tree is placed with the anchor
  distances on the placement taxa of the gene shown. The branch-score
  output is the same, apart from the schema version and the `metric`
  field.
- `hifuku.ordination.distances` and `quartet_distances` give the quartet
  distances of a cloud of trees on one sample (`cloud_sample`).
- The chart fidelity of a survey with the quartet metric is measured from
  the distances of pairs of elites (`hifuku.fidelity.distance_fidelity`).
  `measure_record`, `hifuku run` and `hifuku survey` use it for a quartet
  record, by default. The position of each elite in the plane comes from
  the anchor distances on the placement taxa of its gene, on its sample of
  `N_g` quartets (`Framework.anchors_on_placement_taxa`), which placed the
  elite, so `measure_record` needs the framework for a quartet record. Each quartet
  distance is a sum over the quartet sample, so for this metric the exact
  limit is `QUARTET_FIDELITY_EXACT_MAX` (800 elites, twice
  `FIDELITY_SAMPLE`). The exact and the sampled pair counts are equal at
  801 elites, so the count has no step at the limit. On the 20 CPU threads
  of an NVIDIA GB10, at a
  sample of 16,384 quartets, the measure takes up to about 21 s for a
  record of 800 elites, and 22 to 27 ms for each elite of a larger record
  (about 4 minutes for 10,000 elites). The command line prints the count of
  distances before it measures, and a progress line after each record when
  the measurement takes longer than `FIDELITY_PROGRESS_SECONDS`.
  `--no-fidelity` skips it. `QuartetMetric.pair_distance_function` gives
  the distances of listed pairs of trees in more than one call, and
  `hifuku.fidelity.distance_pairs` gives the count of distances that the
  measure reads. `Survey.measure_fidelity` takes a `progress` callback.
- The theory page "The Quartet Metric" gives the definition, the scale, the
  quality and its floor, the sample size of each gene and the precision.
- The study `studies/quartet-metric` holds the measurements of the design,
  and `end_to_end.py`, which surveys the ten Nucleocytoviricota core genes
  with the quartet metric and measures that survey and a branch-score survey
  with the same measures. Its `FINDINGS.md` gives the comparison.
- `hifuku run` and `hifuku survey` measure how faithfully each chart shows
  the elites of its archive, print the result, and store it in the survey
  file. The measures are the trustworthiness and the continuity of the chart
  positions, the fraction of squared tree distance that the chart keeps, and
  the median and the 90th percentile of the out-of-plane residual. Above
  `FIDELITY_EXACT_MAX` elites (4,000), a sample of `FIDELITY_SAMPLE` elites
  (400) gives estimates of trustworthiness and continuity with standard
  errors. `--no-fidelity` skips the measurement. `hifuku inspect` prints the
  stored values.
- The chart fidelity also holds the tree distance between elites within one
  cell side of each other on the chart: the pair count, the median and the
  90th percentile, and the median over all pairs. `ChartFidelity.cell_ratio`
  is the ratio of the two medians, and the survey log prints it as "in
  cell". A ratio near 1 says that one cell side, about one topology move,
  spans a typical distance in the cloud. A stored measurement without these
  fields loads with them undefined.
- The module `hifuku.fidelity` holds the measurement (`chart_fidelity`,
  `measure_record`, `ChartFidelity`). `Survey.measure_fidelity` measures a
  survey, and `Survey.fidelity_of` reads the value for one record.
- A survey file can hold the group `chart_fidelity`, with one entry for each
  record. The group is optional, and the schema version does not change. A
  file without the group loads, and an older build reads a file with the
  group. A merge copies the group.
- The study `studies/chart-fidelity` surveys the ten Nucleocytoviricota core
  genes and measures the chart against the exact tree distances.
- The browser application finds the minimum spanning tree of the elites by
  their exact tree distances at each checkpoint and at the end of a run, in
  a worker. A button in the chart's layers pill draws the tree over the
  elites. The diagnostics panel shows the chart's extension factor of the
  tree (Smith 2022), which is 1 when the chart keeps the tree.
- `hifuku.fidelity.minimum_spanning_tree` and `mst_extension` compute the
  tree and the factor in Python. `SurveyView(..., mst=True)` draws the tree
  on the notebook chart and holds the factor in `mst_extension`.
- The `simplex` widget draws links between elites (`links`, `links_label`,
  `links_shown`). The notebook `Simplex` widget has the same fields, the
  elites' places (`places`), and `set_links`.
- The anchor frame of the chart is a layer. A button in the layers pill
  gives it its next mode: hidden, the anchors' points, the points with the
  anchors' names, and those with the triangle. The frame starts with all
  three. A click on an anchor's point selects it, and the browser
  application shows the anchor's neighbor-joining tree. The `simplex`
  widget and the notebook `Simplex` widget have the field `frame`. The
  frame is drawn as the axes of a plot are: each anchor is a ring, and the
  triangle is a dashed line that stops short of each ring, both in the text
  color at a lower opacity.
- The browser application's run settings offer three budgets: Quick
  (`ARCHIVE_N_ITERS_QUICK`, 60,000 variations, the default), Full (the
  budget of `hifuku run`, 2,000,000) and Custom (a budget that the reader
  types).
- `hifuku charts --anchors K` draws the anchors from the alignments
  instead of making every alignment an anchor. A framework is a
  coordinate system, and a gene is charted on it whether or not the gene
  is one of its anchors. Chart selection reads every triple a pool
  admits, which costs about the fifth power of the pool size, so a gene
  set of a few hundred genes cannot all be anchors.
  - The command scores a sample of the pools of `K` anchors and keeps the
    best. Drawing 59 pools puts the best of them in the best 5% of all
    pools with 95% probability, whatever the gene count is: the bound
    does not depend on the number of pools. `--draws`, `--quantile` and
    `--confidence` set that, and `--seed` repeats a search. The claim is
    about rank. It does not say how much better the best pool would be.
  - A pool is scored by the 90th percentile of how flatly each gene sits
    on the chart that suits it best. The percentile separates a pool that
    charts a few genes badly from one that charts them all moderately
    well, which a mean hides.
  - One pool chosen to spread over the gene set is scored along with the
    draws, so the draws have something to beat.
  - The framework file carries a `[search]` table holding the seed, the
    draws, the claim and the score. Readers of a framework ignore the
    table, so a framework from a search is read by every tool that reads
    a framework, and the survey file schema stays at 17.
  - Ref: bergstra2012random, verified in
    `docs/theory/algebra/bergstra2012random-sample-confidence.py`.
- The browser application has a **Metric** selector, with the values
  Branch score and Quartet. The page builds the charts of a data set one
  time for each metric. It builds them when the reader first chooses that
  metric.
  - The example list has two examples. The page builds the charts of an
    example from its alignments, for each metric.
  - The data set, the metric, the gene and the chart are the address of a
    survey. Each address holds one survey. A change of address during a
    run saves the survey at its next checkpoint.
  - A return to a kept address shows its survey. It runs no chart search
    and opens no backend.
  - Files that the page holds already open the data set that holds them,
    with no chart search. Other files make a new data set, and the page
    keeps the earlier data sets.
- The browser application saves the device state of a survey. It
  restores the state into a new backend (`Backend.saveState`,
  `Backend.restore` and `Backend.reopen` in `docs/app/backend.js`). Resume
  and Continue on a kept survey reopen its device state.
  - The saved state holds the claimed slots of the pool, and the buffers
    `slot_map`, `stats` and `walk_rng`. It also holds the host fields that
    a run reads.
  - The header of the saved state gives its format and the format
    version. It also gives the adapter, the arithmetic, the walker count,
    the pool capacity, the task digest and the framework digest.
  - `web/test/restore.test.js` saves a survey of the synthetic gene B at
    checkpoint 2. It restores the survey into a new backend on a new
    device. At checkpoint 5, the survey is bit for bit the survey that
    never stopped.
    The comparison includes the history, the landscape, the QD score, the
    moves, the elites and the host generator. The test passes on an NVIDIA
    GB10 and on Mesa llvmpipe.
  - `restoreRefusal` compares each field of the header with the header of
    the new backend. If one field differs, the survey opens read-only. The
    page gives the first field that differs, with the two values. Restart
    then makes a new survey.
  - A survey shows only under its own data set and its own metric. It
    also needs the digest of its own base framework.
- The browser application has a **Surveys** tool. It lists the kept
  surveys by data set. Each row gives the metric, the gene, the chart, the
  number of elites, the state and the size.
  - A press on a row goes to its survey. The buttons of a row are
    **JSON**, **Trees** (the elites in Newick) and **Show as layer**. A
    row that its address refuses has only **JSON**.
  - The download button is a split button. Its **▾** opens a menu of
    every kept survey, each with **JSON** and **Trees (Newick)**.
  - The name of a download is `<dataset>-<metric>-<gene>-<chart>`, with
    `.json` for the survey and `.nwk` for the trees. The chart is its
    anchors, joined by `+`. The name of a paused survey ends with
    `-paused`, before the extension.
  - The survey JSON has schema version 6. The new field `dataset_id` gives
    the identity of the data set of the survey. The other fields do not
    change.
- The Diagnostics tool of the browser application has a **Memory**
  section. It gives the bytes of the page and its code, of the input data
  and of the survey output.
  - The Total is the input data plus the survey output. It does not
    include the page and its code.
  - The section also gives the device memory of the survey shown. When no
    backend is open, it gives "not open on the device".
  - The browser heap is the figure that the browser reports.
- The host bytes of one kept survey were measured with
  `web/test/store-size.test.js`, in the optional group `bench`. The
  figures are for the Quick budget only.
  - The survey is of `rnapol1`, the NCLDV gene with the most taxa and
    sites. Both runs used one machine with an NVIDIA GB10.
  - On the GB10, with 253 walkers, the survey holds 11.6 MiB. Of this,
    the saved device state is 0.39 MiB. With the pool at its full
    capacity, the saved device state is 88.9 MiB.
  - On Mesa llvmpipe, with 31 walkers, the survey holds 42.3 MiB. Of
    this, the saved device state is 0.37 MiB. With the pool at its full
    capacity, the saved device state is 90.5 MiB.
  - Fewer walkers give more checkpoints in the same budget. More
    checkpoints keep more trees.
  - At the Quick budget, ten such surveys hold 1.0 GiB on the GB10. They
    hold 1.3 GiB on llvmpipe. Each of these surveys has the saved device
    state of a pool at its full capacity.
  - This upper limit applies to the saved device state only. The pool
    capacity and the storage buffer limit of the GPU cap it. The trees
    grow with the number of checkpoints, and have no such cap.
  - At the Quick budget, ten surveys hold less than 2 GiB. Thus the page
    gives no warning about the size of the kept surveys. A session of long
    surveys at the Full budget was not measured.

### Changed
- The commands of the browser page stay in one row. When the Metric, Gene
  and Chart selects do not fit one row with the buttons, they fold into one
  button that opens them. Before, a window of 960 to 1280 px wrapped the
  commands into two rows. The Chart select has a maximum width, and its
  tooltip gives the full name of the chart. The button "Download JSON" is
  now "Download". The picker button names the gene and the chart first,
  and the metric last.
- The quartet metric is the default tree metric. The `--metric` option of
  `hifuku charts` and `hifuku run` is `quartet` unless you give
  `--metric branch_score`. A new `FrameworkSpec` has `metric="quartet"`. A framework
  file or recipe that names no metric is still a branch-score framework, so
  stored files do not change. The quick start gives `--metric branch_score`,
  because its genes share too few taxa for the quartet metric.
- The browser page opens with the quartet metric selected.
  - When the quartet chart search finds no usable chart for a data set,
    the page opens the data set with the branch score, and the readout
    gives the reason. The three simulated genes of the first example open
    in this way.
- The browser page opens each example from its alignment files, in the same
  way as a drop of those files.
  - The export writes the alignment files of each example and a manifest,
    `docs/app/data/examples/index.json`, in place of a framework file for
    each example. The frameworks that Python builds are in
    `web/fixtures/frameworks/`.
  - An example is a whole data set. Its files do not join the genes of the
    data set that the page shows.
  - The page makes no quartet example framework to open. The tests compare
    the quartet build of the page with the quartet framework fixture.
- Hifuku needs Python 3.12 or later (`requires-python = ">=3.12"`).
  Python 3.11 reached its end of life in 2026-12, and CI does not test it.
  The 3.11 classifier is removed. The README badge, the requirements in
  the documentation and `environment.yml` give 3.12.
- The precision facts and the rounding bounds are in the package
  `hifuku.precision`, and `hifuku.constants` holds only the values that
  someone can reasonably change. These names are no longer in
  `hifuku.constants`, and no alias remains there:
  - `FLOAT_TYPES` and `WGSL_EXPONENT_TRANSFER_LIMIT` are in
    `hifuku.precision.formats`. `_UNIT_FLOAT32_SCALE` is
    `hifuku.precision.formats.UNIT_FLOAT32_SCALE`, computed from
    `numpy.finfo`.
  - `UNIT_ROUNDOFF`, `ARITHMETIC_ERROR`, `FF_ADD_RELATIVE_ERROR`,
    `FF_MUL_RELATIVE_ERROR`, `FF_TWO_SUM_MIN`, `FF_TWO_PROD_MIN` and
    `QUARTET_PAIR_SIZE_LIMIT` are in `hifuku.precision.model`.
    `_COMPENSATED_SUM_TERM` and `_COMPENSATED_SUM_LIMIT` are
    `hifuku.precision.model.COMPENSATED_SUM_TERM` and
    `COMPENSATED_SUM_LIMIT`.
  - `HOST_HYPOT_ERROR` and `HOST_TRIG_ERROR` are in
    `hifuku.precision.assumptions`.
  - `QUARTET_X_STAR` is in `hifuku.precision.metric`. Its value is the
    root of `(x - 2) e^x + 4/3`, which is equal to `2 + W_0(-4 / (3 e^2))`.
    Newton's iteration in 40-digit decimal arithmetic finds the root.
  - `ARCHIVE_LOGL_MARGIN` is a test tolerance, in `tests/tolerances.py`.
  - The package `hifuku.precision` exports each of these names. The
    values do not change: a dump of every moved value and of the bounds at
    fixed inputs, by `float.hex`, is the same before and after.
- The default test suite takes less time.
  - Measurements: four cores of an NVIDIA GB10 host (aarch64), with no
    CUDA and with WebGPU on Mesa's llvmpipe. These are the conditions of
    the CI runners. The Python suite took 4590 s (76.5 min) of wall time
    before the change. Now it takes 79 s from an empty Numba cache. The
    browser suite took 380 s to 404 s. Now it takes 143 s. The budgets are
    10 min for the Python job and 5 min for the browser job. On the GB10
    with CUDA and 12 workers, the Python suite takes 53 s.
  - Optional groups: 12 groups hold tests that cost much time and find
    few faults that the default tests do not find. The default suite skips
    them. `pytest --optional=<group>[,<group>...]` or `--optional=all` runs
    them in the Python suite. The variable `HIFUKU_OPTIONAL` does the same
    in the browser suite. The file `tests/optional_groups.json` holds the
    names and descriptions for both suites. Both suites stop with an error
    for an unknown name. The README lists the groups and tells when to run
    them.
  - Releases: `scripts/release_check.sh` runs every group on a machine with
    a CUDA device. It keeps a record of the run as a git note on the
    commit, in `refs/notes/release-checks`. The release workflow does not
    publish a release whose commit has no passing record. A skip passes
    only when the device does not support a float-float variant. A skip for
    a missing CUDA device, WebGPU adapter or study data fails the run. Run
    the check in the checkout that holds the study results.
  - CI: the default suite runs on each push and pull request. The new
    workflow `optional.yml` runs every group once a week, and on a pull
    request with the label `optional-tests`. One job writes the browser
    export for the Linux browser tests. The documentation build and CI
    share a cache of the export. The two start together on a push to main.
    Thus, when a push changes the export inputs, the documentation build
    writes its own export. It restores the export from the cache only when
    the CI export job finished first, or on a later build of the same
    inputs. The cache key uses only the release part of the version
    (`0.30.1`, not `0.30.1.dev152+g3c0eed06f`). Thus a commit that changes
    no export input uses the cached export. For the same reason, the export
    now records only the release part in `hifuku_version`. The page used
    only that part before. The test steps run each pytest-xdist worker on
    one CPU thread (`HIFUKU_THREADS=1`). The step that writes the export
    uses all the CPUs of the runner. Only one Python version measures
    coverage. The per-test timeout is 300 s, 7.5 times the slowest default
    test (40 s).
  - Order: `tests/durations.json` holds the duration of each test from
    fresh runs only. The suite starts the longest tests first.
- The default survey budget (`ARCHIVE_N_ITERS`, the `--n-iters` of
  `hifuku run` and `hifuku survey`) is 2,000,000 variations, up from
  60,000. The halt rule ends a survey, and the budget is a cap for one
  that does not halt. At 60,000 variations no survey of the ten
  Nucleocytoviricota core genes halted, and at 600,000 one did.
- The package `@hifuku/phylo` has the module `treespace.js`
  (`splitCoordinates`, `minimumSpanningTree`, `mstExtension`), which
  conformance fixtures check against Python.
- The file lock that lets one process at a time fill Numba's on-disk cache
  applies only to functions that use the disk cache. Processes that compile
  CUDA kernels, or functions without a disk cache, do not wait for each
  other. One process fills the cache, and the others load it.
- The README and the documentation home page say that hifuku is intended
  to run on a GPU. The CPU engine is the reference that the GPU engines
  are checked against. The Python quick start uses `CudaBackend`. The
  quick starts give a GPU timing: about 4 s on an NVIDIA GB10 with the
  CUDA engine.
- The code of the browser application has a new structure. A statechart
  (`docs/app/lifecycle.js`) holds each state of a survey on the page and
  each move between states. The other parts of the page are in separate
  modules, and `docs/app/main.js` only connects them. `web/README.md`
  describes the modules. The results of a survey do not change. The
  changes that a reader can see are in the lines below.
- In the browser application, while a survey opens on the device, the
  primary button shows "Opening...", disabled. The selectors, the
  downloads and the buttons of the Surveys rows are disabled until the
  survey opens. Before, an open from the seed showed an enabled "Stop". A
  Resume or a Continue showed its own label, disabled.
- When the browser application is busy, it tells the reader that it did
  not take an action. The page is busy while a survey opens or saves,
  while it reads data files, and while it goes to an address. A file drop
  or an example during this time gives a line in the readout, for example
  "The page is busy. Open the files again when the survey has opened."
  Before, the page did nothing and said nothing. A file drop during an
  open from the seed left the survey before its first checkpoint. A drop
  of Newick files alone does not change the survey. The page adds their
  layers at all times, as before.
- In the browser application, a survey that cannot go on releases its
  device memory at once. This applies to a survey whose run fails, and to
  a survey whose run ends with no way to continue. The Surveys row shows
  that the survey ended, at once. Before, the survey held its backend, and
  the row showed "running", until the reader went to another address.

### Removed
- `hifuku.metric.clade_hash`. It hashed the clade below a node. The metric
  keys splits with `HifukuTree.split_key`, and no code called
  `clade_hash`.
- The module `hifuku._cuda_probe`. It held a vector-add kernel and a
  device query from the start of the project. `hifuku info` reports the
  CUDA status.
- The Levy jump move `hifuku.moves.levy_jump_move`, its constants
  `INTEREST_LEVY_MU`, `INTEREST_LEVY_MAX_MOVES` and `_LEVY_U_FLOOR`, and
  the derivation script
  `docs/theory/algebra/viswanathan1999levy-flight-length.py`. The survey
  move mix did not use the move.
- `hifuku.utils.usable_mask` and `hifuku.utils.out_of_plane_residual`. No
  code called them.
- `hifuku.timing.work_timer_for`. `CudaBackend` makes its own timer.
- `hifuku.precision.shared_precision`. Code that compares two precisions
  calls `hifuku.precision.coarser`.
- `hifuku.wgsl.profile.Probe.with_expression`. A test can use
  `dataclasses.replace` to get the same copy.

### Fixed
- The walker probe merges a sweep with an earlier sweep of the same gene
  size, keeping the highest rate measured at each walker count, rather
  than replacing it. Other work on the machine can only slow a pass,
  which is why the probe already keeps the fastest of the passes it
  times; the same holds between runs. A sweep taken while another survey
  held the device reads low at every count and lowest at the largest
  counts, whose working set competes for the same memory, so the knee it
  measures sits below the device's own. Such a sweep used to replace a
  clean one and hold later surveys at that count for as long as the cache
  lived. The browser application's probe does the same, where another tab
  is enough to slow a sweep.
- Four device tests read what else was using the GPU, and failed while a
  survey ran. Two bounded a single elapsed reading of a CUDA kernel, and
  now take the shortest of five, as the parallel transition-matrix test
  already did. One asked the device fit for an exact walker count, which
  comes from the timed probe, and now reads what the fit promises: a
  whole number of resident waves within the bound. One ran the halt rule
  at a fitted walker count, which set how many checkpoints its budget
  held, and now pins the count.
- Choosing charts scores a round's candidates in one set of array
  operations rather than one at a time. Each score re-embeds the anchors
  from the pairs a candidate set covers, and the sets of one round differ
  only in which pairs those are. Almost all of a score went on reaching a
  configuration to start from, rather than on the majorization the score
  exists to run. Measured at 25 anchors, as shares of one score: the
  starting configuration 84%, of it the shortest paths 46% and the
  classical scaling 36%; the pseudo-inverse 8%; the majorization 8%. Each
  candidate reads its own pairs, so none of that arithmetic is shared
  between candidates, and what the change saves is the cost of reaching
  for it one candidate at a time. The shortest paths now come from a
  Floyd-Warshall relaxation over the whole stack, and the classical
  scaling from one stacked eigendecomposition. Both are exact, so the
  distances are the ones the former routines gave.
  - A round is scored in chunks of `SMACOF_BATCH` candidates. The stacked
    solve keeps about a dozen arrays of `(C, n, n)`, so without a chunk
    the memory a round needs would grow as the fifth power of the anchor
    count, and a pool large enough to be slow would be a pool too large
    to fit.
  - Over 25 Hemimastigophora alignments, 1874 of whose 2300 triples make
    usable charts, selection takes 2.88 s where it took 16.75 s, and
    chooses the same ten charts with the same error of 0.4000.
  - Searching 351 alignments for a pool of 25 anchors, which scores 59
    drawn pools and one chosen to spread, takes 5.3 min. It had not
    finished after 20 min before and was stopped. The measurements come
    from one 20-core Cortex-X925, and the step runs on the CPU.
  - The covering stage no longer scores a candidate that cannot win.
    Coverage decides before the error does, so only the charts that cover
    equally many uncovered anchors are scored.
- Chart selection drops an anchor pair the metric cannot measure, rather
  than reading the NaN that stands for it. The metric gives NaN for two
  trees that share fewer taxa than its floor of 35. That value reached
  the reconstruction error and made the error NaN. A NaN does not compare,
  so it defeated both the tolerance test that stops selection and the
  comparison that picks the best chart. Selection then ran to the end of
  its candidate list and chose by position instead of by error. Such a
  pair now carries no weight, which is how the fit already treats a pair
  that no chart covers, and the error scores the pairs the metric did
  measure. A pool whose pairs all clear the floor chooses the charts it
  chose before. The ten Nucleocytoviricota marker genes of the example
  dataset are such a pool.
- Chart selection over a pool that holds an unmeasurable pair costs what
  the candidate count predicts. On 20 protein alignments of 104 taxa,
  two pairs of which fall at or below the taxon floor, selection takes
  11.4 s and reports an error of 0.3882. It did not finish in an hour
  before, and reported NaN at every pool size from 8 genes up. Ten of
  those alignments take 1.6 s where they took 42.2 s. The measurements
  come from one 20-core Cortex-X925, and the step runs on the CPU.
- A candidate chart's misfit against a gene is measured when something
  reads it, rather than for every gene against every triple in advance.
  Choosing charts reads the distances and the triangle quality, and only
  the charts it keeps are read against the genes, so measuring them all
  measured about 140 times what was read. For 20 anchors and 100 genes,
  building the table and assigning every gene to a chart takes 0.14 s
  where the table alone took 11.05 s on one 20-core Cortex-X925. The
  misfits that are read are the same, and `chart_table` takes
  `measure_fit=True` for a caller that wants the whole array.
- In the browser application, a Restart or an Illuminate that fails to
  open no longer deletes the kept survey that it was to replace. The kept
  survey stays in the store until the new run opens on the device. A
  return to its address shows it again, paused, finished or ended.
- In the browser application, a backend that opens after the reader left
  its survey is released at once. Before, the page kept it and its device
  memory until the next release.
- In the browser application, a go to an address that fails shows the
  address before it again, with its own survey and chart. Before, an
  unexpected error could leave the selectors and the downloads at the
  failed address. Illuminate could then start on the chart of the failed
  address. After a failed first load, the same files now open again.
- In the browser application, the readout of a failed go tells how the
  page kept the survey that the reader left: paused, finished or ended.
  Before, the readout always said that the survey was saved and paused.
- In the browser application, a spanning tree that the worker gives after
  the reader left the survey goes in the kept survey. A return then shows
  the tree of the last checkpoint, pause or end, not an earlier tree. When
  the reader leaves a quartet survey during its pair distances, the kept
  line of the tree reads "stopped". A quartet run that ends while the
  reader leaves its survey does not start its pair distances, and its
  kept line also reads "stopped".

## [0.30.0] - 2026-12-18

### Added
- The browser application has a diagnostics panel under its readout,
  closed by default. It shows the GPU, the float-float arithmetic and the
  largest buffer, the state of the run, the walker count and how it was
  chosen, the bytes of the survey's buffers on the device, the elite
  pool's capacity, the niche grid, the throughput, and the walker probe's
  rate at each count. The page remembers whether the panel is open.
- While the walker probe runs, the readout names each walker count that
  it times.
- The chart of the browser application names the gene on it.
- The browser application opens with a welcome dialog: three steps, and
  the request to save its settings and this GPU's measurements in this
  browser, with the buttons "Save settings and start" and "Start without
  saving". Until the reader saves, settings last for the visit, and the
  welcome shows at each visit; once the reader saves, it does not show
  again. Items saved before this change count as consent. The saved
  settings are the chart view, the open tools, the tree's labels and
  transition length (new), and the walker probe's results.
- The help is a dialog in sections with headings, opened by a button at
  the end of the rail or from the ⋮ menu on a phone. It was a tool in the
  column. The notes of the welcome and the help are hidden from the first
  paint, so they do not show while the page starts; a page that cannot
  start shows the help note under its message.
- On a phone, the sheet shows the trace and the tree even when the wide
  layout's saved tools leave one of them closed (the tools module's
  showAlways).
- A Settings tool, on the rail or in the ⋮ menu on a phone, shows each
  setting with a control to change it and a button to clear it, the
  walker counts measured on each GPU as one line for each GPU, and a
  button, Clear all saved data, that removes every item and the consent,
  so that the next visit shows the welcome again. The page keeps no record
  of a refusal. The settings show alone in the tool column, and the tools
  open before show again when they close: the tools module has a new
  showAlone. `Backend.open` takes a `storage` option for the probe's
  results.
- On a drawing narrower than 480 pixels, the chart widget's home view
  holds the triangle grown by two niches, not three. On a phone of 390 by
  844 pixels the triangle is 217 pixels wide, not 180.
- The chart widget's color scale is one row, 28 pixels tall: the label at
  the left of a bar of 150 pixels, with the ticks under it. It was 50
  pixels tall. The home view keeps out of its row, so at the home view the
  scale covers no cell. The home view's margin is 12 pixels at the sides,
  where only the anchor labels' room was kept, and 28 at the top and the
  bottom. On a touch screen the fit button hides at the home view. On a
  phone of 390 by 844 pixels with the sheet raised, the scale covered 5 of
  the 42 filled niches of the synthetic geneB survey and now covers none,
  and the chart is 10% wider.
- On a phone held upright, the browser application's sheet shows the trace
  and the tree together, so that the playhead and the tree it sets are in
  view at once. It has two heights, lowered and raised to half the application, and no tabs. Its
  line shows the run's readout, or, while a niche is shown, the niche's
  name and the trace's deck. The diagnostics and the help are in the ⋮
  menu, and each opens over the trace and the tree until its close button.
- The trace's deck is outside the plot: in the trace's heading in the wide
  layout, and in the sheet's line on a phone. The trace widget puts it in
  a bar above the plot, and a host can move it.
- The tree's caption in the browser application names when the tree is
  from and its log-likelihood: "Latest · log-likelihood −1589", or
  "9,216 variations · log-likelihood −1590". The headings name the niche.
- The chart widget has a `mark` field, a value to mark on the color scale
  in place of the marked cell's own. In the browser application it is the
  niche's value at the trace's playhead.
- The browser application gives log-likelihoods of size 100 or more as
  whole numbers, with a true minus sign, in the readout, the tree's
  caption and the trace's label. The smoke test now checks that a paused
  and resumed run ends with the survey of a run with no pause by each
  elite's log-likelihood in the two downloads.
- The trace widget has a playhead (the `playhead` field), which works as
  in a player of a live stream. It is always shown, as a line and a solid
  point, and by default it follows the latest point. A click on the plot
  puts it on the nearest point, and a drag scrubs it. A deck in the
  plot's corner rewinds to the first point, replays through each later
  change of the value, one step each `step` ms, or pauses, and fast-
  forwards to the latest point. Before a press, the pointer shows the
  value and the x of the nearest point. A double click replays, and keys
  move the playhead while the plot has focus. uPlot's cross hair is off.
  In compact form there is no line of text under the plot. In the browser
  application the tree shows the niche's tree at the playhead's
  checkpoint, and a replay steps at the speed of the tree's transitions.
  The application keeps the tree of each niche at each checkpoint where
  its elite changed: in one read of the GPU at each checkpoint, about 2%
  of the run's time. A run of the NCLDV example kept 11,434 trees, 28 MiB
  of Newick text.
- The tree widget moves from one tree to the next over 600 ms. It matches
  the two trees by their splits. A shared node moves to its new place, a
  node of one tree only moves to or from the smallest clade of the other
  tree that holds its leaves, and an edge of one tree only fades out or in
  with a band of color that rises and falls. A new tree takes the mirror
  image of its drawing that is nearest the last drawing. A sideways drag
  on the tree sets the length of the transitions (the `duration` field),
  and plays the last transition again. Under reduced motion the new tree
  is drawn at once.
- The tree widget turns each tree to fit its drawing at the largest
  scale. In a drawing wider than it is tall, this is the turn of least
  height. Leaf labels stay upright.
- With leaf labels on, the tree widget leaves room for each label on its
  own side of its leaf, as wide as the label, and a line of text above and
  below. It no longer leaves 55 pixels on every side. In the browser
  application's tree panel of 407 by 120 pixels, a tree with labels is now
  107 pixels tall, not about 10.
- The chart widget has a color scale in its bottom left corner: a bar of
  the colors from the lowest value to the highest, continuous for the
  cells and in twelve bands for the contour view, with a label (the
  `scale` field; "log-likelihood" in the browser application). Its ticks
  are at round values, the smallest step of 1, 2 or 5 times a power of ten
  whose labels do not touch, so the labels have no more digits than the
  step needs. A mark on the bar shows the value of the selected or hovered
  niche.
- The chart widget pans and zooms. A drag or one finger pans. The wheel or
  a pinch zooms about the pointer. The keys `+`, `-`, `0` and the arrows
  zoom, fit and pan, and buttons in the chart's corner zoom in, zoom out
  and fit. On a touch screen only the fit button shows. The zoom is
  between 0.5 and 64 times the home view.
- A double click or a double tap on the tree widget saves the tree shown
  as a Newick file. The widget's `download` field gives the stem of the
  file name, and false turns the gesture off. The browser application
  names the file by the example, the gene and the niche, for example
  `synthetic_2d-geneB-2_4.nwk`.
- A contour view of the chart, beside the view of cells: a switch in the
  canvas's corner chooses it, and the page remembers the choice. The chart
  widget's `mode` field selects it in a notebook too. Each elite is a
  point at its place on the chart. The view smooths the elite
  log-likelihoods as `hifuku.utils.wendland_grid` does, and draws twelve
  bands of the viridis scale with a line between bands and a dot at each
  elite. The map covers every point within the support of an elite, so it
  bridges empty niches inside the cloud. A test compares the widget's
  field with Python's.
- `hifuku.utils.wendland_grid` smooths scattered values onto a grid. Each
  grid point is Shepard's normalized average of the values within a
  support, with Wendland's compactly supported C2 function as the weight.
  The surface does not pass through each value. It lies between the least
  and the greatest value. The default support is
  `WENDLAND_SUPPORT_FACTOR` (1) times Shepard's density radius.
  `EliteArchive.surface(method="wendland")` uses it. The derivation is in
  `docs/theory/algebra/wendland1995rbf-shepard1968-smoothed-surface.py`.
- Each elite keeps its place on the chart, the (lambda1, lambda2) that
  placement computed for its tree, on every engine. `Elite.lam` holds it.
  `EliteArchive.points`, `EliteArchive.surface` and the elite frame use
  it, in place of the center of the niche. The browser's survey JSON
  (schema 3) has it for each elite.
- The JavaScript package `@hifuku/exact` (`packages/exact`) holds the
  browser's functions that give the bits of a Python or numpy reference:
  `fsum` (`math.fsum`), `quantileLinear` (`numpy.quantile`), `formatG17`
  and `floatHex` (Python's `.17g` and `float.hex`), `roundHalfEven`
  (`round`), `Pcg64` (numpy's generator), `splitmix64`, the xoroshiro128+
  `step` and `jump`, `jacobiEigh` and `inverse2x2`. The application imports
  them by name, for example `@hifuku/exact/sum.js`. The package holds its
  conformance fixtures, with the Python and numpy versions that wrote them;
  `scripts/exact_conformance.py` writes them, and a test makes sure that
  they are current. The package `@hifuku/phylo` (`packages/phylo`) holds
  the browser's tree, split and model functions: `treeOf`, `relabelTo` and
  `canonicalPermutation` (`tree.js`), `leafValue` and `restrictedSplits`
  (`splits.js`), and `symmetricMatrix` and `buildModel` (`models.js`).
  `readNewick` (`newick.js`) reads a Newick text into the tree that
  `tree_io.read_tree` makes, with the same node numbers, labels and
  lengths; `scripts/phylo_conformance.py` writes its fixture.
  `readAlignment` (`alignment.js`, with `fasta.js`) reads a FASTA text into
  the sequence type, labels, site patterns and weights that
  `alignment.load_alignment` makes of a file holding the text: it accepts
  and refuses what DendroPy's FASTA reader does, with DendroPy's DNA and
  protein alphabets. `njTree` (`nj.js`, with `distance.js`) builds the
  neighbor-joining tree of an alignment that `nj.nj_tree` builds, bit for
  bit, and `restrictTree` (`tree.js`) restricts a tree as
  `HifukuTree.restrict` does. `branchScore` (`metric.js`) gives the
  normalized branch-score distance of `BranchScoreMetric`, bit for bit.
- The trace's replay moves the playhead through every checkpoint at an
  even pace, where it skipped the checkpoints whose tree did not change.
- The chart's contour view draws its map past the canvas's edges, so a pan
  or a zoom out shows the map, not empty space, until it is drawn again.
- The browser application builds a framework in a Web Worker, so the
  page goes on drawing and answering while it builds the trees and
  chooses the charts. `make bundle` (esbuild, a new development
  dependency) bundles the worker into `docs/app/bundles/build-worker.js`;
  `make docs`, `make serve` and `make test-web` run it.
- The browser application keeps the run settings that the reader enters
  (budget, tau, checkpoint size, seed), with consent, as the setting
  "Run settings", which the settings tool lists and clears.
- The browser application's Illuminate is a split button. Its **▾**
  opens the run settings: the budget, the halt's tau, the checkpoint size
  and the seed (the default, a random one, or the reader's own). The budget
  and tau can change during a pause. After a run, **Continue** carries the
  survey on: past a halt, to the budget with the halt off; past the
  budget, to a larger budget, twice as much larger at each Continue in a
  row. The downloaded survey (schema 4) lists its legs.
- Digest scheme 4 (`hifuku-digest-4`): the task digest no longer covers
  the budget (`n_iters`) or the halt's tau (`qd_tau`). They set how long a
  survey runs, and the record holds their effect as outcomes: the
  variations made, and beta at each checkpoint. Every digest changes with
  the scheme. A file written under scheme 3 still reads, with a warning,
  but a new run does not append to it and its illuminations cannot be
  continued until its framework is built again.
- The browser application opens empty. In the middle of the chart area it
  shows how to drop alignments, an **Open alignments…** button and an
  **Examples ▾** list. Once data is loaded, both are in the **⋮** menu, in
  every layout. The **Example** select is gone. **Gene** and **Chart**
  selects take its place: the Chart list shows the gene's recommended
  chart first, then the other usable charts by the gene's misfit, the
  best 20 and then **More…**. A file that cannot be used shows greyed in
  the Gene list with the reason. Files can be dropped anywhere on the
  page, and alignments dropped onto loaded data add genes. The examples
  are built in the page from their alignments, as a reader's are. The
  help describes opening alignments, choosing a chart, and layers of
  trees.
- `hifuku charts` and `hifuku run` now choose charts from the
  alignments in the sorted order of their labels, as `Framework.build`
  reads them. Before, they took them in the order given. One set of files
  in two orders could then give different charts, or the same chart with
  its first two anchors exchanged, which draws it mirrored and gives other
  coordinates and digests. A recipe written before this change keeps its
  charts.
- The NCLDV example of the browser application is exported with the model
  "auto" (it reads "lg (auto)"), and its first chart is
  capsid+capsid-polinto+rnapol1. Dropping its ten alignment files on the
  page gives the example's framework, digest included.
- A reader can drop FASTA alignments, or a ZIP, tar or gzip archive of
  them, on the browser application's chart. The page builds the framework
  and shows it as "Your alignments" in the example select. The readout
  names each file that it did not load, with the reason. Newick files in
  the same drop become layers of pins.
- The browser application can build a framework from alignment files
  (`buildFramework` in `docs/app/build.js`), as `hifuku charts` and then
  `hifuku framework build` build one with their default settings. The
  export writes those settings, the default run parameters and the shared
  constants to `docs/app/data/defaults.json`.
- The browser application makes a gene's task and its digest when the
  gene's survey starts, with the run settings (`makeTask` in
  `docs/app/inputs.js`). The export no longer
  writes tasks: a framework file holds the run's parameters
  (`requested`), and one kernel file for each arithmetic variant
  (`docs/app/data/kernels-<variant>.json`) serves every dataset. Python's
  tasks are in the fixture `web/fixtures/setup.json`.
- The browser application can make a task, and the framework and task
  digests, from the FASTA texts alone, as Python makes them
  (`buildTask` in `docs/app/inputs.js`, `docs/app/digest.js`). The host
  generator starts as `np.random.default_rng(seed)` does
  (`pcg64Seeded` in `@hifuku/exact/seedsequence.js`). New helpers:
  `pyRepr` in `@hifuku/exact/format.js`, and `writeNewick` and
  `quoteLabel` in `@hifuku/phylo/newick.js`.
- A file of Newick trees dropped on the browser application's chart is a
  layer of pins at the trees' places. The readout names a tree with no
  place and gives the reason. A click on a pin shows its tree, named by its
  file and its rank in the file. The chart widget (`widgets/simplex`) has
  the fields `elites`, `layers` and `pin`, and a pill of layer buttons. A
  click on a layer's button gives the layer its next display mode: hidden,
  visible, labeled, trajectory, or labeled trajectory.
- The browser application places a tree on a chart as
  `archive.locate_tree` does, bit for bit (`locateTree` in
  `docs/app/chart.js`), and reads files of several Newick trees
  (`splitNewick`, `readNewickSet` in `@hifuku/phylo/newick.js`): trees
  that end in semicolons, wherever the lines break, or one tree a line.
- The browser application can choose charts as `hifuku charts` does
  (`docs/app/charts.js`: `chartTable`, `selectCharts`, `assignGenes`), with
  the same rules and thresholds; the anchor distances, B_frac and Q are
  Python's bit for bit. Its majorization (SMACOF) is not Python's operation
  for operation, so its reconstruction errors agree with Python's to
  rounding, and in an extremely rare near tie it can choose one reasonable
  chart in place of another reasonable chart. `docs/api/charts.md` says so.
- The browser application builds its framework's chart: the taxa in the
  order of the taxon table, and the chart's anchor distances, B_frac,
  vertices and quality, with the checks of `AnchorTriangle.from_anchors`
  (`prepareFramework` in `docs/app/inputs.js`, `chartGeometry` in
  `docs/app/chart.js`). The export no longer carries the taxa or the
  vertices; it names each chart's anchors, as the framework's recipe does.
- The browser application reads its substitution model from the
  framework's label: `@hifuku/phylo/models.js` holds JC69, LG, WAG and JTT
  as `hifuku.substitution` holds them, and `resolveModel` resolves a name as
  `cli._resolve_model` does ("auto" is JC69 for DNA and LG otherwise). The
  export no longer carries each task's model parameters.
- The browser application reads alignments itself. The framework export
  carries the FASTA text of every gene, and the page builds each gene's
  alignment and neighbor-joining tree from it, the chart's anchors
  included, then the device grid and, for a task that asks for `"auto"`,
  the niche side (`parseTask` in `docs/app/inputs.js`). The export no
  longer carries the parsed patterns, the start trees, the anchor trees or
  their Newick, and a task's requested parameters keep the cell as the run
  asks for it. The NCLDV framework file is 344 KB, from 576 KB.
- The browser application computes a task's grid extent and its resonant
  niche side (`gridExtent`, `resonantCell` in `docs/app/chart.js`) as
  `anchor_triangle.grid_extent` and `resonant_cell` do. The framework
  export carries the constants they read: `saturated_dist`,
  `min_occupancy`, `metric_min_shared_taxa` and `anchor_snap`.
- `hifuku.correctly_rounded.log` and `@hifuku/exact/log.js` compute the
  natural logarithm correctly rounded to nearest, ties to even, by Ziv's
  strategy over integer fixed-point arithmetic. The result is unique, so
  Python on any platform and the browser give the same bits, which
  `math.log` and `Math.log` do not promise. The derivation is in
  `docs/theory/algebra/ziv1991fast-correctly-rounded-log.py`.
- A `Makefile` runs the scripts that write generated files, and the checks.
  `make help` lists the targets: `sync`, `fixtures`, `export` (only when a
  file it reads is newer than its last run), `refs`, `docs`, `serve`,
  `test-py`, `test-datasets`, `test-web`, `smoke` and `check`. Each target
  runs the targets that it needs first. CI writes the export and builds the
  site with `make export` and `make docs`. `make clean` removes every
  generated file (the copies, the conformance fixtures, the export, the
  browser fixtures and `site/`), so that a test that reads a file no script
  writes any more fails locally as it fails on a fresh checkout.

### Changed
- The triangle quality Q (`anchor_triangle.triangle_quality`) takes the
  eigenvalues of its 2x2 covariance from the shared Jacobi eigensolver, with
  the covariance written out in a fixed order, so the browser can give the
  same Q. Q changes in its last bits for about half of the studies'
  triples; no chart's acceptance and no selection changes.
- The branch-score distance sums its three terms with `math.fsum`, not
  `sum`, whose rounding differs between Python 3.11 and 3.12, and
  `chart_altitudes` computes each side's length without
  `np.linalg.norm`. On Python 3.12 and later the measured results do not
  change; the browser can now give the same bits.
- The Jukes-Cantor and Kimura distance corrections of neighbor joining use
  the correctly rounded logarithm, not `math.log`, so the anchor trees are
  the same on every platform and in the browser. Of the 203 alignments of
  the repository's studies, 130 change some distance in its last bit, and
  6 GTDB archaeal trees change topology at near ties. The example datasets
  do not change.
- An anchor's sum of squared split lengths (`SplitRef.C`) is now the
  correctly rounded sum of the exact squares (`math.fsum`), not `np.dot`,
  whose order of summation the library chooses. It changes in its last bit
  for some anchors, the same in every engine, so a survey recorded before
  does not replay bit for bit.
- The browser application builds every kernel from one template for each
  arithmetic variant, the same for every gene and example, and computes the
  constants that a task or a run sets: the sizes, the strides, the offsets
  of the packed buffers, the move mix, and the chart's placement constants
  (`docs/app/gpu/constants.js`). The export's kernel files are schema 3, and
  those of the NCLDV example are about 182 KB for each variant, not 870 KB.
- The survey file is schema 17. Each record has a `lam` dataset (n, 2),
  the place of each elite, and the seal covers it. Hifuku does not read
  schema 16 files. The last commit that reads them is 731c50c. Each slot
  of an elite pool on a device is 16 bytes larger.
- On a wide screen the browser application fills the window below the
  site's header and the page does not scroll: the commands along the top,
  the chart as the canvas, a column of tools at its right, a rail of
  buttons that opens and closes each tool, and the readout along the
  bottom. The tools are the trace, the tree, the diagnostics and the help.
  Open tools stack in the column, and with every tool closed the chart
  takes the column's width. The page remembers which tools are open.
- On a phone held upright the browser application fills the screen too:
  one row of commands (a picker for the example and the gene, the primary
  button, and a menu for Restart and Download), the chart, and a sheet at
  the bottom. The sheet rests showing a grip, the readout and the tools
  as tabs; a tap on a tab or a niche raises it to half the height, and the
  grip raises it further or lowers it. The chart takes the height that
  the sheet leaves. A phone on its side, or any short window, has the
  wide layout with the same one row of commands and one tool at a time.
- The site's header has a switch between the system's color scheme,
  light and dark.
- The chart widget draws in the CSS pixels of the canvas as shown, so the
  chart is sharp at any size and its lines and labels have the same size
  on every screen. A host that sets the canvas's height gets a drawing of
  that shape; the browser application fills the chart's area with it. The
  halo of its labels follows the text color, or a host's
  `--simplex-halo`, so the labels read on a dark background.
- The chart widget's home view holds the anchor triangle grown outward by
  `CHART_REACH_CELLS` (3) niches on each side, with a margin of 28 CSS
  pixels, in place of a margin of a quarter of the triangle's size. In the
  nine synthetic move-mix surveys no elite is more than 2 niches outside
  the triangle. The view still grows to hold a filled niche beyond it.
- A walker probe result now serves genes of other taxon and pattern
  counts on the same device. The cache key holds the device, the version,
  the state count and the walk steps. A result serves a gene whose walker
  size (the bytes of one walker's partial likelihoods and transition
  matrices) is within `WALKER_PROBE_BUCKET_OCTAVES` (1) octaves of its
  own. Between two results the walker count is interpolated on log-log
  axes, and from one it is scaled by `WALKER_PROBE_KNEE_EXPONENT` (-1).
  The count is limited to the bound. The derivation is in
  `docs/theory/algebra/little1961queuing-volkov2016latency-walker-knee-bucket.py`.
  Results cached before this change are not read.
- The browser keeps its probe cache for a release of Hifuku, not for each
  build of the site. Where the browser names no adapter, the device's
  limits identify the GPU, and the cache works; before, such a browser
  measured on every survey.
- The chart widget draws the anchor triangle with its longest side as a
  horizontal base and the third vertex above it. The drawing turns about
  the triangle's centroid, so each niche keeps its place in the triangle.
- The survey schematic of the theory overview lies on the triangle's
  longest side, each row of panels takes only the height that it needs,
  and the PNG is written at 300 dpi, so it is sharp on a screen of pixel
  ratio 2.
- The CI workflows use actions/upload-artifact v7, actions/download-artifact
  v8 and Node 26 for the browser tests, and the release workflow uses
  pypa/gh-action-pypi-publish v1.14.3.

### Fixed
- WAG's exchangeabilities (`substitution._WAG_EXCH`, and the browser's
  copy) had four entries of the cysteine row out of place: C-M to C-T read
  0.398020, 0.109404, 0.512984 and 1.143480, the last of them LG's C-T
  value, where `wag.dat` gives 0.390482, 0.398020, 0.109404 and 0.512984.
  Compared entry by entry with PAML's `wag.dat` and the copy that Whelan
  and Goldman prepared, the table now matches; LG and JTT matched their
  files already. A survey with the WAG model gives different
  likelihoods; no study of the repository uses WAG.
- The docstring of `substitution.lg` said that LG has equal
  exchangeabilities. LG's 190 exchangeabilities and 20 frequencies were
  both estimated by maximum likelihood (Le and Gascuel 2008), as the code's
  table holds them.
- `alignment_from_text`, which reads the alignments a survey file holds,
  read text with CR line endings as one taxon with no sites, because
  DendroPy splits text given as a string at LF only. It now gives the text
  LF line endings first, so the text reads as the file that held it did.
- A DNA alignment with a lower-case `x` was read as protein: DendroPy
  5.0.8's DNA alphabet accepts `X` but not `x`, so the DNA reading failed
  and the protein reading, in which A, C, G and T are amino acids,
  succeeded. `hifuku.alignment` now adds `x` as a synonym of `N`, as a
  fix submitted to DendroPy does, and the browser's `@hifuku/phylo` reads
  `x` the same way. No alignment of the repository's studies holds a
  lower-case `x`, so no stored result changes.
- In Firefox the browser application stopped at start and showed only
  the chart area. Where the browser names no adapter, the walker probe's
  key of a GPU holds the device's limits, which are numbers, and the
  Settings tool read every field as text. It now reads a field of any
  type, names such a GPU "Unknown GPU", and skips an entry that it cannot
  read. A failure to draw the Settings tool no longer stops the page.
- The browser application refused a file of Newick trees that starts with
  a rooting comment (`[&R]` or `[&U]`) as "not a file of Newick trees". It
  now skips bracketed comments at the start of the text.
- A press of Resume less than half a second after the run paused was
  ignored as the second click of a double click.
- On a wide screen the readout of the browser application keeps to one
  line, so a long message at the end of a run no longer makes the bar
  taller and moves the chart.
- The open tools of the browser application fill their column: the
  diagnostics and the help grow into spare height, where they left it
  empty.
- On a phone, selecting a niche keeps the tool that is showing; it
  switched to the tree.
- The trace widget's axis text was black, which did not read on a dark
  background. The axes take the host's text color, and the host's style
  sheet can set the line, the grid and the points (`--trace-line`,
  `--trace-grid`, `--trace-surface`); the browser application draws the
  line in the site's primary color. A change of color scheme draws the
  trace again.

## [0.29.0] - 2026-12-11

### Added
- The browser application builds each survey's device setup itself, for
  the walker count its device holds, in place of replaying a setup that
  Python recorded for one walker count (`docs/app/gpu/setup.js`). It asks
  the adapter for its limits on a storage binding and a buffer (about 2 GiB
  in place of 128 MiB on the NVIDIA GB10), sizes the walkers as
  `WgslBackend.fit` does, and halves the pool on an out-of-memory error. A
  stated walker count is kept. The page also computes a task's device
  inputs from its parsed data, with the same sequences of binary64
  operations as Python, so the words are the same bit for bit: the
  substitution model's eigensystem and words, the chart's trilateration
  constants, the niche grid, the start states, the peel inputs and the
  placement tables. The export holds the parsed data and the kernel
  templates, not recorded setups or kernel sources.
- A page of the optimization history of the engines
  (`docs/benchmarks/optimization.md`): each change to a kernel, its
  measured effect, its sources, and whether it was kept.
- Literature reviews of floating-point filters and accurate dot products,
  of Jacobi's method and the matrix exponential, of latency hiding and
  batch size (for the walker count), and of Noble (2009) on organizing a
  computational project.
- Benchmark runs on an RTX 4080, an RTX PRO 6000 Blackwell, an Intel Iris
  Xe laptop and the NVIDIA GB10.
- Benchmark problem classes: `scripts/generate_benchmark_classes.py`
  simulates 22 classes (DNA under JC, protein under LG; 16 to 1024 taxa;
  100 to 10000 sites) on random trees with IQ-TREE AliSim; the study
  `benchmark-classes` runs it. A plain `bench.py run` now surveys them: for each
  class and engine, the time a survey takes to make each checkpoint's
  variations, up to a horizon (60 000 variations) or a time cap (30 s; 10 s
  and 3 minutes in all on the CPU engine). A class that does not fit, or
  whose first checkpoint is predicted to take more than twice its cap, is
  recorded as skipped with the reason. The other workloads run only when a
  level or a workload names them.
- `bench.py halting`, which the study `halting` runs, surveys the benchmark
  classes until the QD-score rule halts them (tau `HALT_QD_TAU`, 0.25, by
  default; seeds 0 to 2), and records, in the folder `--out` names, how
  many variations each survey needed and the QD-score rows of every
  checkpoint (results schema 2), so the growth exponent and the halt at any
  tau can be read afterwards. It saves each survey's state every few
  minutes under `work/` in that folder, so it can be stopped at any time
  and run again to carry on; a survey with a result is not run again.
- `hifuku.wgsl.profile` records what a WebGPU device does where WGSL leaves
  it a choice (rounding mode, `fma` fusion in three settings, subnormal
  flushing, signed zero, reassociation) and how it meets the accuracy rules
  the kernels rely on. The probes are data, which the tests, the pytest
  header, `scripts/bench.py` and the browser share. Every `bench.py` record
  holds the profile in `machine.profile`, and `bench.py profile` prints it.
- `docs/benchmarks/platforms.md`, built by `scripts/bench_report.py`, lists
  each recorded platform with its profile, and what may differ on platforms
  not tested yet.
- A browser benchmark page (`docs/benchmarks/browser.md`) runs the device
  profile, the calibration workloads and the app's survey in a browser, and
  writes records in `bench.py`'s format, so phones and browsers join the
  summary and the platforms page. `bench.py`'s new `app_survey` workload
  times the same survey natively, and the summary compares the two. Runs are
  contributed through a GitHub issue form, labelled `benchmark`: the page
  copies its results and opens the form, and `bench.py import` writes the
  run of an issue into the recorded runs.
- `bench.py` packs each run into one JSON document when it ends (`.json`),
  with the machine written once; the records go to a JSON Lines file while
  the run goes on, so a run that stops early keeps what it measured.
  `bench.py pack` packs an older run, and every reader takes both forms.
- The fma calibration checks its work, natively and in the browser: the
  results are read back and compared with the host's, and the kernel counts
  its workgroups, so that a compiler that shortens the loop or a driver that
  skips a dispatch gives an error, not a throughput. A Pixel 9a had reported
  4.2 TFLOP/s.
- A workflow labels every issue that holds a benchmark run, since the GitHub
  app opens a plain issue in place of the form.
- The WGSL tests are sorted by what a failure means. The kernel tests run
  every float-float variant the device supports, against analytic bounds,
  and a failure is a fault in the code. `tests/test_wgsl_support.py` checks
  that production chooses a variant the device supports and that each
  variant it refuses does fail on the device. `tests/test_wgsl_conformance.py`
  checks the accuracy rules of the WGSL specification that the kernels rely
  on, and a failure there is a device outside the specification. The pytest
  header reports the adapter, what the specification leaves to it (rounding
  mode, `fma` fusion, flushing of subnormal values) and the variants it
  supports.
- `pytest --datasets -m datasets` tests the example data distributed with
  hifuku: the stored synthetic and *Nucleocytoviricota* surveys. Every
  record matches its seal, and this commit reads each file and writes it
  again with the same contents. The default suite does not read these
  surveys; it tests the same behavior on small surveys that its fixtures
  make. A CI job, "example data", runs the example-data tests.
- The walker probe (`hifuku.walker_probe`). Each device engine (CUDA, WGSL
  and the browser) bounds the walker count by its memory or its bindings,
  then times survey passes at the bound and at each halving of it, down to
  8 walkers, and keeps the smallest count within 90% of the best rate
  (`WALKER_PROBE_FRACTION`). The result is cached for each device, Hifuku
  version and gene shape, in `HIFUKU_CACHE_DIR` or the platform's cache
  folder, and in `localStorage` in the browser. A sweep takes 1 to 13 s on
  an NVIDIA GB10. There the CUDA walk falls to a third of its best rate
  once the walkers' partials pass about 20 GiB, and the probe chooses 96
  walkers for dna-256taxa-10000sites, where the bound is 192. A walker
  count that the caller states is not measured.
- `hifuku.driver.fit_survey` settles the cell, the walker count and the
  checkpoint cadence of a survey before it starts. `run_survey` and the
  benchmark scripts call it.
- The study `batch-effort-scale` measures how the walker count changes the
  QD-score curve (`build.py run`) and analyzes the result (`build.py
  analyze`). Its first measurement is shipped, as
  `results_runs/20261211T031452Z`.
- `studies/`: every piece of data that Hifuku ships, and every script that
  makes data, belongs to a study, following the principles of Noble
  (2009). A study is a pipeline of steps or a downloader. Its driver
  (`build.py` or `build.sh`) holds every path, and each run of a step goes
  to a new folder, `results_<step>/<UTC time>/`, with the settings, the
  commit of the checkout and the log; a step reads a named run of an
  earlier step or of another study. `studies/README.md` lists every study
  and marks each of its pieces as shipped or generated, and a test checks
  that the inventories match the repository. The documentation includes
  each study's README under Studies. The studies are `synthetic-2d`,
  `ncldv-markers`, `gtdb-archaea`, `benchmark-classes`, `test-fixtures`,
  `survey-v019`, `move-mix`, `ncldv-ordination`, `gtdb-rnapol`,
  `halting`, `batch-effort-scale` and `schematic-toy`, which makes the
  survey schematic of the theory overview from simulated alignments to
  the figure.

### Changed
- The substitution model's eigensystem and the chart's trilateration
  inverses are computed by fixed sequences of binary64 operations (a
  cyclic Jacobi method for the eigensystem) in place of LAPACK, whose
  results depend on the BLAS build and the processor. Python and the
  browser get the same words.
- The WebGPU engine and the browser score each start tree with the walk's
  own kernels, in place of seeding the pool with values from the host.
- A tree that is an anchor of the chart is placed at the anchor's vertex
  exactly, on every engine. Before, each engine solved the trilateration
  in its own arithmetic and put the anchor tree in a niche that depended
  on the last bits of the solve. Surveys of an anchor gene record their
  moves differently, so earlier records of such surveys do not replay.
- The benchmark summary reports a survey's illumination rate apart from
  its setup; a short survey's time was mostly setup. `bench.py run` stops
  when it imports hifuku from outside its checkout.
- The survey loop keeps the QD-score series as arrays that grow, in place
  of building them again from lists at every checkpoint.
- The application page keeps its card heights fixed and its chart visible
  above the sheet on a narrow screen.
- `datasets/` is removed: its inputs are the shipped runs of studies,
  unchanged, and the scripts that made data or surveys
  (`scripts/move_mix.sh`, `survey_ncldv_ordination.py`,
  `survey_gtdb_rnapol.sh`, `fetch_gtdb_archaea.sh`, `make_test_data.sh`,
  `batch_effort_scale.py`, `survey_schematic.py`) are the drivers of
  their studies. A study's driver imports hifuku from the checkout's
  `src/`, so the code that runs is the commit the run records.
  `HIFUKU_DATA` in the move-mix driver searches `studies/`. The quick
  start reads the genes of `synthetic-2d`. `bench.py halting` needs
  `--out`. `surveys/` is gone too: the unshipped runs made before the
  move, which only the machine that made them holds, belong in
  `results_*/` folders of their studies, as the study READMEs describe.
- The halt parameter and its result are named for what they are: the halt
  limits the cost of what a survey gains, and is not a convergence test.
  `ArchiveParams.converge` is now `halt` (the CLI flags `--halt` and
  `--no-halt`, the batch key `halt`), the result fields `converged` of
  `ArchiveResult`, `SurveyRecord` and `Checkpoint` are now `halted`, and
  `survey_converged` is now `survey_halted`. The survey file is schema 16:
  its records store `halted`, and the index column is `halted`. This build
  does not read schema 15; commit f2eb532eb719 is the last that does. The
  browser's survey JSON is schema 2, with the field `halted`.
- The synthetic reference surveys are made again at schema 16, in
  `studies/move-mix/results_survey/20261211T101318Z` (6.8 MB), with the
  driver of the move-mix study: `QD_TAU=0.1`, segments of 50,000
  variations until the survey halts, and three segments past the halt.
  All nine surveys halt, after 2 to 6 segments. The folder replaces
  `explore-20261206T173445Z`.
- The QD-score rule judges no checkpoint before
  `HALT_QD_GUARD_VARIATIONS` (2000) variations, as well as not before four
  times the first checkpoint. A device survey fitted to few walkers has
  checkpoints of a few variations, and in the halting benchmark four
  1024-taxon surveys halted after 32 variations. Host surveys, whose
  checkpoint is 500 variations, are unchanged.
- The CUDA fit gives the walkers at most half of the device memory left
  after the fixed costs (`DEVICE_WALKER_MEMORY_SHARE`), and the elite pool
  the rest. It no longer reserves a quarter of the variation budget for
  the pool before it sizes the walkers, which at 24 million variations
  left the 1024-taxon classes one walker.
- The browser application's export (`docs/app/data/` and `web/fixtures/`)
  is no longer in the repository. CI writes it with `scripts/web_export.py`
  from each commit, for the JavaScript tests and for the documentation
  build, so the deployed page always runs the code it is built from. The
  test that compared a fresh export with the committed one byte for byte
  is removed: the export holds floating-point results that differ in their
  last bits between CPUs, so the test failed on some CI runners, and its
  failure message, a diff of files of several megabytes, could hold a
  runner for hours. A new test checks that the export writes every file
  that the page and its tests read.
- The browser test of the time of a GPU submission holds its limit only
  on a hardware adapter. On a software adapter, which the page refuses,
  it prints the times.
- Each CI job has a time limit.
- The WGSL survey walk is faster. The peel reads the partials of each child
  once per node. A step after the first rebuilds only the matrices of the
  edges that changed, and peels only the nodes above a change. Two kernels
  find those edges and nodes in parallel. The peel runs one workgroup for
  each block of 64 patterns of a walker, and a separate kernel forms the
  product of the site values and the fitness. The fitness, the partials and
  the candidates of a pass do not change, bit for bit. On an NVIDIA GB10,
  one pass of 4 steps at 256 walkers of 128 taxa and 20 states takes
  127 ms in place of 857 ms. At 256 walkers of 512 taxa and 4 states, it
  takes 61 ms in place of 175 ms.
- The CUDA survey walk and the stand-alone CUDA likelihood kernels
  (`hifuku.gpu_pruning`) scale the partials of a node by a power of two.
  They add the exponents as integers and multiply the sum by ln 2 once for
  each pattern. The last bits of a CUDA fitness change, so a survey that
  the CUDA engine recorded before this change does not replay bit for bit.
  On the GB10, a pass of the CUDA walk at 256 walkers of 512 taxa takes
  58 ms in place of 71 ms.
- `hifuku.gpu_pruning` holds only the two kernels that
  `log_likelihood_gpu` uses. Four kernels that nothing called are removed.
- The *Nucleocytoviricota* ordination surveys are recorded again with the
  current engines, in eleven new folders, now
  `studies/ncldv-ordination/results_survey/` (not shipped). The
  surveys took 10.8 hours on an NVIDIA GB10, as the earlier ones did: these
  are CUDA surveys of 49 taxa and 20 states, and the time per variation is
  about 1% shorter. The ordination figures and the numbers that the theory overview quotes from
  them come from the new surveys.
- The *Nucleocytoviricota* move-mix survey is recorded again with the current
  engines, now `studies/move-mix/results_survey/20261207T050920Z` (not
  shipped): 100 surveys of four
  genes, five move mixes and five seeds, 30.2 hours of survey time on an
  NVIDIA GB10, as before. 40 of the surveys stop at the halt within their 24
  segments. 40 surveys stop at a different segment than they did before,
  because their trajectories differ from the step at which the CUDA engine's
  arithmetic changed. The figures that read it are drawn again, and the
  numbers that the page on stopping a survey quotes from it come from the new
  survey. Its conclusions do not change.

### Fixed
- The WGSL engine refuses the float-float variant whose TwoProduct uses
  `fma` on a device that does not fuse `fma`. WGSL lets `fma` round twice,
  and such a device then loses the error term of each product, so the
  results had only float32 accuracy. `choose_arithmetic` checks each
  variant's requirements before its self-test, and the self-test checks
  TwoSum and TwoProduct for exactness and runs the product on a second
  input whose bound is tight. Mesa 26.0's Vulkan driver for Intel Xe fuses
  `fma` in some kernels and not in others, and passed the old self-test.
  The browser application chooses its variant with the same checks.
- The tests import their shared modules from the `tests` package, so that a
  `tests` package installed by another distribution does not shadow them.
- `bench.py halting` settles a survey's cell before the engine fits it; the
  CUDA engine's fit read the cell and failed at once on "auto".
- A walker that is one of the chart's anchors is placed at that anchor's
  vertex on every device. The vertex rule needs a squared distance of zero,
  and each engine forms the length term 1 - cos from its own sums: on an
  Apple GPU (Metal) the WebGPU engine computed a cosine just below one and
  placed each anchor 2e-10 from its vertex. Now, with the topology term
  zero, a length term within a derived bound of zero reads as zero on the
  host, CUDA and WebGPU engines alike (`hifuku.precision.anchor_snap`, about
  2.6e-13 + 5.9e-14 per split). The bound covers the rounding of each
  engine for a walker that is the anchor, and lies 40 times or more below
  the smallest branch slide up to 2339 taxa. The metric is scale free, so a
  branch scale of an anchor tree now also lands at the vertex.

## [0.28.0] - 2026-12-05

### Added
- `hifuku.widgets.SurveyView` shows the chart, a trace and a tree of one
  gene in a notebook (Jupyter or marimo). Give the view as the monitor of a
  live run, or give it a stored survey. A hover on the chart shows the
  trace of a niche, and a click shows its tree. It needs the new extra
  `hifuku[notebook]`, which installs anywidget.
- Three widgets in `widgets/`, which know nothing of surveys: `simplex`
  (values on a triangular grid in barycentric coordinates), `trace` (a line
  plot) and `tree` (an unrooted tree from Newick). Each one is an anywidget
  front-end module, so it works in any anywidget host and on a static page.
  Widgets of one group share hover and select events in the page.
- A monitor can name `elite_ij`, `elite_logL` and `grid` at no cost: the
  occupied niches and their log-likelihoods, which the driver reads at each
  checkpoint, and the niche grid.
- `SurveyRun.record(chart, gene)` gives the record of an executed task.
- `scripts/bench_report.py` builds `docs/benchmarks/summary.md` and its two
  figures from the runs in `docs/benchmarks/runs/`: the runs, the device
  calibration and the survey speed of each engine with its gain over the CPU
  engine of the same machine. It runs outside the documentation build, so it
  works with any site generator. A test fails while the committed page does
  not match the recorded runs.
- A recorded benchmark run on an Intel Iris Xe GPU (WGSL on Vulkan, size
  medium).
- The page "Try It in Your Browser" (`docs/app.md`) runs a survey on the
  reader's GPU through WebGPU: one gene of an example dataset on its chart,
  drawn live, with the trace of each niche on hover, the elite's unrooted
  tree on click, the QD-score halt or a stop, and the survey as a JSON file.
  The code is plain JavaScript in `docs/app/`, served as it is.
- `scripts/web_export.py` prepares the page's surveys with Python's own
  code and writes them to `docs/app/data/`: the frameworks, the device setup
  of each survey as a replayable record, and the WGSL sources by SHA-256. It
  also writes the fixtures that the JavaScript tests compare with.
- `hifuku.wgsl.device.limited` caps the device limits inside a `with`
  block, and `buffer_limit` gives the largest buffer.
  `hifuku.constants.WEBGPU_DEFAULT_LIMITS` holds the limits WebGPU grants
  every device.
- `hifuku.wgsl.resident.recording` logs every buffer allocation, write and
  kernel run of a `Resident` in a `with` block.
- CI runs the browser application's type check and tests under Node with
  Dawn, on Linux (llvmpipe) and on macOS (Metal).

### Changed
- `datasets/ncldv_markers/core/`, the processed marker alignments, is in
  the repository, because the browser export and the surveys read it.
- The page "Try It in Your Browser" follows the look of the site: full
  width, cards, Material's buttons and colors. On a wide screen the chart
  is beside the trace and the tree; on a phone a tap on a niche opens them
  in a panel at the bottom of the screen. One button starts a survey, stops
  it at its next checkpoint, and resumes it; a resumed survey is the same
  as one that never stopped. The survey so far can be downloaded at a
  stop, and Restart begins the survey again.
- The tree widget has a `labels` field (leaf labels, on by default), and
  the trace widget a `compact` field (a smaller plot with one line of text).
- On the page and in `SurveyView`, a hover over a niche shows its trace and
  its tree, and a click keeps them on that niche as the survey goes on. A
  second click, a click where there is no niche, or Escape clears the
  selection. The simplex widget has a `gap` field, is sharp on screens of
  high density, and does not move its frame as cells arrive.
- The page tells a screen reader its progress at most once in 10 seconds
  of wall-clock time, and a pause, the end of a run or an error at once.
  Its motion is gentler, not removed, under reduced motion.
- A browser survey's `wall_seconds` leaves out the time it spent paused,
  and its JSON records that time as `paused_seconds`.

### Fixed
- The claim step of the WGSL elite pool uses `atomicExchange` in place of
  `atomicCompareExchangeWeak`. Safari's WGSL compiler emits Metal source
  for the latter that some Metal compilers refuse, so the browser page
  failed in Safari. Each cell still claims one pool slot.

## [0.27.2] - 2026-12-04

### Added
- `hifuku info` prints the Hifuku version, the machine, each engine with
  the device it runs on or why it cannot run, the engine of `--device auto`,
  and the versions of the main packages.
- `hifuku.system` tells which engines can run on the machine:
  `cpu_status`, `cuda_status`, `wgsl_status` and `auto_engine`. An absent
  engine is a status, not an exception. `cpu_model` and `memory_bytes`
  describe the host, for `hifuku info` and `scripts/bench.py`.
- The test suite runs the quick starts of the README and of the docs home
  page as written.
- `hifuku survey` and `hifuku verify` take `--data DIR`, a folder to search for
  an alignment that a survey file does not hold. `hifuku inspect` says, for
  each alignment, whether the file holds it. `alignment_from_text` reads an
  alignment from the text of a file.

### Changed
- `--device auto` names the engine it uses in one line, for example
  "Using the WGSL engine on Apple M2 Pro through Metal." When no GPU engine
  can run, the line says that the CPU engine is in use and that `hifuku info`
  shows each engine. Neither line is a warning.
- A warning during a command prints as one line, `warning: <message>`,
  without the file, line number and source line of Python's default format.
- The quick starts of the README and of the docs home page use the three
  synthetic genes in `datasets/synthetic_2d`, with paths that work from the
  repository root. The Python example of the docs home page runs with the CPU
  engine on any machine.
- `datasets/` holds input data only, and `datasets/README.md` describes each
  dataset, its source and what reads it. The IQ-TREE test fixtures and their
  `MANIFEST` are in `datasets/fixtures/`, where `scripts/make_test_data.sh`
  writes them. Survey files and logs go in `surveys/` at the repository root,
  which git ignores: `scripts/move_mix.sh`, `scripts/survey_ncldv_ordination.py`
  and `scripts/survey_gtdb_rnapol.sh` write there. The GTDB script keeps its
  inputs in `datasets/gtdb/rnapol` and writes its survey and log to
  `surveys/gtdb-rnapol`.
- The repository holds the small synthetic move-mix run
  `explore-20261120T063308Z` (5.9 MB) in `datasets/reference-surveys/`. The
  tests that read it no longer skip where it was absent, so CI runs them, and
  `scripts/survey_schematic.py` draws the survey schematic from a clone.
- The inputs of the notebooks are in `datasets/`: the marker alignments in
  `datasets/ncldv_markers/` and the simulated genes in
  `datasets/survey_v019/`. `notebooks/data/` is gone. `scripts/move_mix.sh`
  adds the repository's `datasets/` to `HIFUKU_DATA`, so that a resumed
  launch written before survey files held their alignments finds them.

### Removed
- `datasets/multigene_overlap`, `datasets/example.nex` and
  `datasets/example.phy`, which nothing read. `scripts/make_test_data.sh` no
  longer makes `multigene_overlap`.

### Fixed
- A survey no longer depends on where its input alignments are. A survey
  file now holds the bytes of each alignment its framework was built from,
  compressed, in `framework/alignments/<label>/source`, and continuing or
  replaying the survey reads them from there. For a survey file written
  before, which holds only each alignment's path and SHA-256 digest,
  `hifuku.framework.alignment_source` finds the alignment by its digest: at
  the recorded path, at the path the batch names, then in folders named by
  `--data` or by the environment variable `HIFUKU_DATA`. Before, an
  alignment that had moved stopped the survey from continuing or replaying.
- `hifuku survey`, continuing a survey file, no longer needs each alignment
  at the path its framework file names. A file at that path must still be
  the recorded alignment.
- The calibration workloads of `scripts/bench.py` double the dispatch count
  again when the timed repeats show a submission shorter than half the
  target. Another process on the same device could slow both runs that chose
  the count, which left the count too small.

## [0.27.1] - 2026-12-04

### Changed
- The installation section of the README gives the steps for each platform
  first. On macOS, it says which route to take (conda or Homebrew), gives the
  commands, one fix for an HDF5 error and a check of the install. The reasons
  for the steps are in a separate block after them.

## [0.27.0] - 2026-12-04

### Added
- `hifuku.wgsl` holds float-float arithmetic in WGSL, for kernels that run
  through wgpu on GPUs without CUDA. `wgsl_source` assembles the library for
  one variant: TwoSum as FastTwoSum behind an opaque runtime zero or computed
  in integers, and TwoProduct by `fma` or by Dekker's split.
- `hifuku.wgsl.device.run_kernel` runs a WGSL compute kernel, `choose_adapter`
  picks the adapter and never picks OpenGL, and `fused_fma` tells whether the
  device fuses `fma`. The module needs the extra `hifuku[wgsl]`.
- `FF_TWO_SUM_MIN` and `FF_TWO_PROD_MIN` state the domains on which TwoSum and
  TwoProduct are exact on a device that flushes subnormal values to zero, and
  `FF_ADD_RELATIVE_ERROR` and `FF_MUL_RELATIVE_ERROR` hold the published error
  bounds of float-float addition and multiplication.
- The test suite runs the WGSL arithmetic on the machine's adapter and checks
  exactness and the published error bounds. CI runs it on Mesa's software
  Vulkan driver.
- `hifuku.wgsl.likelihood` computes log-likelihoods on a WebGPU device. The
  pruning kernel gives the log-likelihood of each site pattern. It keeps the
  partials in float32 and rescales them by powers of two. The product kernel
  gives the total. It raises each site likelihood to its pattern weight and
  multiplies the results in float-float.
- `choose_arithmetic` runs the product kernel in each float-float variant on
  a fixed input. It keeps the fastest variant whose total is within the
  derived error bound. `log_likelihood` uses that variant when the caller
  names none.
- `hifuku.precision.pruning_log_error` bounds the rounding error of a site
  log-likelihood with float32 partials, for the CPU, CUDA and WGSL engines.
  `weighted_product_log_error` bounds the error of the WGSL total. The tests
  compare the three engines within these bounds.
- `hifuku.wgsl.device.run_kernel` compiles each kernel source once.
  `profiling` records the compile, upload and run time of each call.
- `hifuku.wgsl.packing` lays many typed arrays in one storage buffer, for the
  browser limit of 8 storage buffers for each shader stage.
- WGSL survey primitives: exact 64-bit unsigned arithmetic, the xoroshiro128+
  generator and uniform draw of the CUDA engine, split keys, and the search of
  a sorted key table. Each gives the same bits as the CUDA engine.
  `hifuku.wgsl.xoroshiro` seeds the walkers as Numba seeds them, without CUDA.
- `hifuku.wgsl.pmat.transition_matrices_ff` rebuilds transition matrices on a
  WebGPU device in the expm1 form, in float-float, with a float-float
  `ff_expm1`. Its entries agree with the CUDA engine's float64 rebuild within
  derived bounds. `hifuku.precision` gives these bounds:
  `ff_expm1_error`, `transition_matrix_error` and `form_difference`.
- `hifuku.wgsl.walker.walker_fitness` computes each walker's log-likelihood
  fitness on a WebGPU device from the archive's walker states. It orders each
  tree as the CUDA walk does, rebuilds its matrices and peels it in one
  workgroup per walker. Its fitness agrees with the CUDA engine's within
  `hifuku.precision.walker_fitness_error`.
- `docs/theory/literature/w3c2026wgsl.md` reviews the floating-point rules of
  the WGSL specification that the WGSL kernels rely on.
- `hifuku.wgsl.placement.walker_placement` reads each walker against a chart's
  three anchors and places it on the chart on a WebGPU device: the
  branch-score parts, the squared distances, the barycentric coordinates, z
  and the niche. It uses `ff_rsqrt`, a float-float reciprocal square root.
- `"float-float"` is a recorded precision kind. `z_squared_tolerance` accepts
  it, and `hifuku.precision.lambda_tolerance` bounds how far two readings put
  each barycentric coordinate.
- `hifuku.wgsl.moves.walk_moves` applies the walk's moves to walker states on a
  WebGPU device. Its topology and generator stream are bit-identical to the
  CUDA walk's from the same states, and its slide and scale lengths agree
  within `hifuku.precision.normal_draw_error` and `scale_factor_band`.
- `hifuku.gpu_walk.walk_gpu` runs the CUDA walk kernel from given trees and
  generator states, and returns every candidate.
- `hifuku.device_backend.DeviceBackend` holds the host bookkeeping of a device
  survey. It implements the backend protocol from a small set of engine
  methods, so another device engine can use it.
- A test pins the output of a fixed-seed CUDA survey and of its resume.
- `hifuku.wgsl.resident.Resident` keeps storage buffers on a WebGPU device
  between kernels, and runs a sequence of dispatches in one submission.
- `hifuku.wgsl.archive.WgslArchive` keeps a survey's elite pool and its
  counters on a WebGPU device. From the same candidates it gives the same pool,
  outcomes, move tally, best and smallest fitness as the CUDA pool. Its gain
  counter is the exact sum of the fixed-point gains.
- `hifuku.wgsl.library.atomic_i64_source` writes an exact 64-bit atomic add
  for WGSL, which has 32-bit atomics only.
- `hifuku.precision.gain_is_exact` and `gain_error` state when the fixed-point
  gain counter equals the float64 one, and bound the difference elsewhere.
- The `dev` extra installs `mpmath`, which the tests of the WGSL kernels use
  as an exact reference.
- `hifuku.wgsl.walk.WgslWalk` runs a survey pass on a WebGPU device in one
  submission: it loads each walker's parent from the pool, walks `K` steps,
  and places and tallies the candidates. From the same parents and generator
  words, it draws the same moves and generator stream as the CUDA walk.
- `WgslArchive.placement_steps` and `tally_step` give the pool's placement
  and tally as dispatches for another submission.
- The WGSL transition-matrix kernel takes a grid of workgroups in two
  dimensions, so that a walk can rebuild more matrices than one dispatch
  dimension holds.
- `hifuku.wgsl.backend.WgslBackend` runs a whole survey on a WebGPU device
  through the shared driver. `device="wgsl"` selects it, in `survey_io` and
  in the `--device` option of the CLI.
- `Capabilities.resumes_from` names the other engines whose snapshots a
  backend continues. A CUDA snapshot continues on the WebGPU engine, and the
  reverse.
- `scripts/bench.py` benchmarks the CPU, CUDA and WGSL engines on any
  machine, at four levels: device calibration, kernels, engines and whole
  surveys. It writes one JSON Lines record per measurement, with the machine
  on every record, and `bench.py load` reads runs from many machines into one
  table. The engines are compared through the WGSL engine, which runs on both
  NVIDIA and Apple hardware.
- `environment.yml` creates a conda environment from conda-forge with one
  command. conda-forge supplies h5py with its own HDF5 library, so a Mac needs
  no HDF5 or `pkg-config` from the system.

### Changed
- `--device` of `hifuku survey` and `hifuku run` takes `auto`, which is the
  default. `auto` uses CUDA when it is there, then a hardware WebGPU adapter,
  then the CPU. An explicit `cuda` falls back to the CPU only, as before.
- `--device wgsl` without wgpu stops with a message that names
  `pip install 'hifuku[wgsl]'`.
- On macOS, wgpu is a dependency of Hifuku, so `pip install -e .` installs
  the WGSL engine. On other platforms it stays in the extra `hifuku[wgsl]`.
- `timing.work_timer_for` gives a CUDA event timer only for `"cuda"` and
  `"gpu"`, so that a WebGPU run needs no CUDA.
- `CudaBackend` is a subclass of `DeviceBackend`, and supplies the CUDA
  allocations, launches and reads. A survey gives the same results as before.
- `DeviceBackend.seed`, which `CudaBackend` uses, packs each start tree on the
  host. It does no device work.
- The host functions for the flat tree state and the niche grid are in
  `hifuku.walk_state`, which loads no CUDA module. They were in
  `hifuku.gpu_walk` and `hifuku.chain_tree`. `_canon_leaf_names`,
  `_relabel_to`, `_tree_from_state` and `_device_grid` are now
  `canon_leaf_names`, `relabel_to`, `tree_from_state` and `device_grid`.
  `EMPTY_FITNESS`, the fitness of an empty pool slot, is in
  `hifuku.walk_state`, so every engine reads one definition.

### Removed
- `hifuku.gpu_walk._precompute_triangle_arrays`. Its callers call
  `hifuku.anchor_triangle.trilateration_arrays`, which it wrapped.

### Fixed
- Processes that start at the same time no longer fill Numba's on-disk cache
  together. Concurrent filling could leave a cache that crashed every process
  that loaded the neighbor-joining kernel (Numba issues 10128 and 11016). Importing
  `hifuku` now registers a listener on Numba's compiler lock that holds a file
  lock while a process loads or compiles cached code. On Linux and macOS, one
  process fills the cache and the others load it.
- `landscape.peaks` refuses a NaN log-likelihood. A NaN made the order of the
  peaks depend on the order of the input.
- `gpu_pruning.log_likelihood_gpu` copies only the leaf partials to the device.
  It copied a host array of every node whose internal rows were never written,
  which took about 0.7 s at 1024 taxa and 20 states on an NVIDIA GB10. The
  call there now takes 68 ms in place of 679 ms.

## [0.26.0] - 2026-11-25

### Added
- `hifuku.analysis.kh_scale` gives each elite of an archive its height below the
  archive's best tree, its own standard error against that tree by Kishino and
  Hasegawa's equation 12 over weighted site patterns, and their ratio `z`.
- `hifuku.analysis.shoreline` gives the edge z of an archive: every shoreline of
  the archive closes at a datum at or below it. It also gives the niche that sets
  it, the number of edge elites, and the `z` at the survey's gate.
- `hifuku.analysis.datum_range` gives the cap of a study's datum over one archive
  per gene, the genes that set it, and a default datum, the largest of
  `DATUM_LEVELS` (1.0, 1.645, 1.96) below the cap.
- `hifuku.analysis.halt_status` gives whether and where a survey record halted,
  and the projected variations to the halt for a survey that did not.
- `hifuku.halt.projected_totals` gives the projected totals that
  `budget_message` reports, as a mapping from model name to variations.
- `hifuku.pruning.pattern_log_likelihoods` gives the log-likelihood of each site
  pattern of a tree.
- The survey log ends each survey with its shoreline, for example
  `shorelines close below z = 1.22 (edge niche (31, 40)); gate at z = 4.43`.
  The driver makes one closing call, after the run, to a monitor that names the
  new costly value `shoreline`; the new free value `closing` marks that call.
  `ArchiveResult.shoreline` holds the result. The shoreline is not written into
  the survey file, and the schema does not change.
- The constants `DATUM_LEVELS`, `SHORELINE_GATE_BAND` and
  `SHORELINE_GATE_MIN_ELITES`.
- The theory page "Datums and shorelines" and the derivation
  `docs/theory/algebra/kishino1989logl-pattern-weighted-se.py`.
- `scripts/move_mix.sh --resume DIR` continues a launch that stopped, and
  `--dry-run` shows what a launch or a resume would run. A launch records its
  settings in `launch.env`.

### Changed
- `CBSMetric` is now `BranchScoreMetric`, and `_cbs_dist_quality` is now
  `_branch_score_dist_quality`. The documentation calls the length term a
  normalized branch score, after the branch score of Kuhner and Felsenstein
  (1994), in place of "clade branch score". Survey files are unaffected: they
  record the metric as `normalized_branch_score` and its weight `metric_w`, not
  a class name. The error that `embed_anchor_triangle` raises for anchors at
  distance zero now reads "at tree distance zero".
- `Survey.load` reads files and records of schema 15 only. It refuses a file or
  a record of an earlier version with a `ValueError`. The message names commit
  `08b855182747`, the last commit that reads versions 6 to 14. A record that
  lacks its landscape, its move tally, its checkpoint seconds or its QD-score
  rows is refused when it is read and when it is written. Every record of the
  schema-15 runs in `datasets/move-mix` loads and verifies, and keeps its task
  digest and its seal.
- `ArchiveParams.from_record` takes the stored parameters and no schema.
  `DIGESTED_FIELDS_V13` is now `DIGESTED_FIELDS`. `gpu_walk.bin_frame` takes the
  origin and the allocation offset only.

### Removed
- The support for survey files of schema 6 to 14. This removes the version
  gates and the attribute defaults in `hifuku.survey_io`, and
  `DIGESTED_FIELDS_V12`. It also removes the rate-rule names `coverage_eps`,
  `precision_eps` and `gate_window`, with the error that gave their current
  names. The field `ArchiveParams.legacy_qd_halt` is removed. The field
  `GpuParams.legacy_binning` is removed, with the binning against the lower
  edge of the device allocation. A stored record of schema 15 can set either
  field to False, and it reads as before. `hifuku.params.stored_fields` leaves
  such a field out, and refuses any other value.
- `hifuku.analysis2d.elevation_map`, its re-export from `hifuku.analysis`, and the
  constant `DEFAULT_ELEVATION_QUANTILE`. The function read the field `h` of the
  surface that the metadynamics engine wrote, and that engine is removed. No code
  called the function.
- The module `hifuku.analysis2d`, with `z_fidelity_map` and `grid_extent`, and the
  constants `_ALIASING_VAR_EPS` and `DEFAULT_MOVIE_N_GRID`. Both functions read
  fields of the removed metadynamics surface (`h`, `chain_id`, `n_chains`), and
  the elite archive holds one tree per niche, so a niche has no variance of `z`
  to split. The derivation `zfidelity-variance-decomposition.py` is removed with
  it. `anchor_triangle.grid_extent` is unrelated and stays.
- The derivations `kuhner1994-pairwise-restriction-sweep.py`,
  `strahler1952hypsometry-weighted.py` and
  `kuhner1994-robinson1981-generalized-cbs.py`. The first did not run, and
  `tests/test_masked_sweep.py` and `tests/test_split_core.py` check what it
  checked. The other two described a hypsometric rule and a form of the metric
  that the code does not compute.

## [0.25.0] - 2026-11-19

### Changed
- The QD-score halt requires the low growth reading to persist. A survey halts at a
  checkpoint when the growth exponent `beta` is at or below `qd_tau` there and at
  the checkpoint's half checkpoint, so across two consecutive doublings. The growth
  of a QD-score can stall for one doubling and then resume, and a single low
  reading halted such a survey early. On the 15 NCLDV primase move-mix surveys,
  replayed at their segment ends, the single-reading rule halted one survey at
  190,464 variations and halted 10 of 14 before the rate rule. With persistence,
  no primase survey halts before 780,288 variations, and the median halt over the
  60 NCLDV surveys is at the rate-rule halt. When the growth exponent falls smoothly, the
  halt comes one doubling later than under the single-reading rule.
- The budget warning projects the variations at which the survey would halt,
  twice the variations at which a fitted model's growth exponent reaches `qd_tau`.
- Survey files are schema 15. A record of schema 13 or 14 under the QD-score rule
  replays with the new `ArchiveParams.legacy_qd_halt` set, which applies the
  single-reading rule it ran with. The flag is not digested.

### Deprecated
- `ArchiveParams.legacy_qd_halt` belongs to the support for earlier schemas that
  will be removed when the run data of the notebooks have been surveyed again at
  the current schema.

## [0.24.0] - 2026-11-19

### Fixed
- The device engine bins a chart point as `floor((lambda - origin) / cell)`, the
  same key the host gives it. The niche of a point no longer depends on the size
  of the device allocation. Before, the device binned against the lower edge of the
  allocation. A point near a cell edge could then go to a different niche than on
  the host, and to a different niche when the extent changed.
  `tests/test_niche_binning.py` checks the key at cell edges under three extents.

### Changed
- Survey files are schema 14. A device record of schema 14 bins its niches against
  the origin. Records of schema 13 and earlier still verify with their seals.
  Replay runs a device record of schema 13 or earlier with the new
  `GpuParams.legacy_binning` set, which reproduces the binning and the automatic
  extent that the record ran with.
- The automatic device extent takes the reach `R = 1`, the largest distance between
  two trees under the metric. The reach was `sqrt(2 - w)`. At `w = 0.5` each side
  of the allocation is about 18% shorter, which removes only cells that no tree can
  reach. `chart_window` and `grid_extent` take the reach as a parameter.
- The documentation states the tree metric that both engines compute:
  `d^2 = (1 - w)(1 - B / sqrt(A C)) + w RF / (2m - 6)` over the taxa two trees
  share. Each term lies in [0, 1]. The metric is squared Euclidean on trees over
  one taxon set. The new derivation
  `docs/theory/algebra/kuhner1994-robinson1981-shared-taxa-metric.py` verifies
  these properties, and `kuhner1994-robinson1981-chart-domain-bound.py` derives the
  reach `R = 1`.
- The API reference documents `hifuku.framework` and `hifuku.batch`, and
  `mkdocs build --strict` passes.

### Removed
- The `stitch_anchors` parameter of `AnchorTriangle.from_anchors`. The function did
  not read it.
- The derivations `kuhner1994-robinson1981-normalized-weight.py` and
  `kuhner1994-robinson1981-euclidean-embedding.py`. They described the
  anchor-normalized form of the metric, which the code does not compute.

### Deprecated
- The support for survey records of schema 13 and earlier will be removed when the
  run data of the notebooks have been surveyed again at the current schema. This
  includes `GpuParams.legacy_binning`, the legacy names of the rate-rule
  parameters, and the versioned task digest. After that, a file of an earlier
  schema will not load.

## [0.23.0] - 2026-11-12

### Added
- A survey halts on the growth of its QD-score by default. At each checkpoint the
  driver records the sum `S`, the count `N` and the running minimum `m` of the elite
  log-likelihoods. The QD-score is `S - N m`. The growth exponent `beta` compares a
  checkpoint with the earlier checkpoint nearest half its variations. A doubling of
  effort multiplies the QD-score by `2**beta`. The survey halts when `beta <= qd_tau`.
  The rule judges no checkpoint before four times the variations of the first
  checkpoint (`HALT_QD_GUARD_DOUBLINGS = 2`). `hifuku.halt` holds the rule.
- When the budget ends before the QD-score halt, the driver issues a `RuntimeWarning`.
  It gives `beta`, `qd_tau`, the variations spent, and the variations at which `beta`
  reaches `qd_tau` under three accumulation functions: the negative exponential, the
  Clench function and the logarithmic function. Each function is fitted to the survey's
  own QD-score history. The warning reports the three as a range. A budget too short to
  pass the guard gives a `RuntimeWarning` before the run.
- `halt_rule` selects the halt rule, `"qd_score"` (the default) or `"rate"`. `qd_tau`
  sets the growth exponent at which the QD-score rule halts. Its default is
  `HALT_QD_TAU = 0.25`, and it must lie between 0 and 1. A parameter of the rule not in
  use must keep its default, or validation raises `ValueError`. Both fields enter the
  task digest.
- Under the QD-score rule, the automatic checkpoint cadence is capped at
  `n_iters // HALT_QD_MIN_CHECKPOINTS`, with `HALT_QD_MIN_CHECKPOINTS = 8`. The default
  monitor shows `beta` under the QD-score rule and the two rates under the rate rule.
- A survey record of schema 13 holds the `qd` dataset, one `(S, N, m)` row per
  checkpoint in float64. The state digest seals it, and a replay compares it. A resumed
  survey continues the rows of its parent, so it halts where an unbroken survey halts.
- `hifuku.analysis`, functions that read and analyze survey files. `load` reads any mix
  of files, directories and glob patterns. `run_chain` orders the runs of one survey by
  their sealed parent links. `qd_history` gives the QD-score and growth exponent of a
  survey. `hypsometric_curve` and `explored_edge` read one archive. The module also
  exports the fits of `hifuku.halt` and the coordinate functions of `hifuku.utils`.
- `docs/theory/algebra/soberon1993accumulation-growth-exponent.py` derives the growth
  exponent of the three accumulation functions. It also shows that each exponent falls
  from 1 toward 0.
- `docs/theory/halt.md` gives the theory of the QD-score halt, with reviews of Pugh et
  al. (2016), Soberón and Llorente (1993), Colwell and Coddington (1994), Dalal and
  Mallows (1988) and Chow and Robbins (1965).
- The niche side takes the word `auto`, which is now its default, and the driver sets it
  from the chart and the gene as the step one topological move makes across the chart.
  A cell wider than that step is a cell the survey cannot leave, and the step falls as
  one over the taxon count, so no fixed width serves trees of every size. The device
  extent takes `auto` as well and covers the part of the chart the metric can reach.
  `anchor_triangle` gains `chart_altitudes`, `chart_window`, `grid_extent` and
  `resonant_cell` for the two bounds.
- `hifuku.split_core`, a compiled post-order sweep that maps every edge of a tree to its
  split key and length, and a masked form that reads a tree on a subset of its taxa
  without building the subtree they induce. `HifukuTree.split_arrays` returns the same
  pairs `split_lengths` holds, sorted, as arrays.
- The device archive is a grid index over an elite pool. The grid holds one `int32`
  slot id a cell, so an empty cell costs four bytes rather than a whole tree, and the
  trees cost occupancy rather than grid. Refining the grid now costs the index alone,
  which is what lets the cell follow the step one tree move makes. `chain_tree.index_bytes`
  gives the index cost and `chain_tree.fit_archive_capacity` sizes the pool from what the
  walkers, the index and the staging leave.
- A survey record carries the archive's `capacity` and the niches it dropped, in the file
  and in `Survey.index()`. An archive that fills drops further niches, warns once, and
  finishes: what it holds is still a survey of the region it covered.
- `docs/theory/algebra/kuhner1994-robinson1981-cell-resonance.py` derives the step one
  topological move makes in chart coordinates, `w / (2 d h (m - 3))`, and the ratio of it
  to the cell that decides whether a survey explores.
  `docs/theory/algebra/kuhner1994-robinson1981-chart-domain-bound.py` derives the bound on
  the chart domain, `d <= sqrt(2 - w)`, and the grid the two bounds imply.
- `n_walkers` and `checkpoint_every` take the word `auto`, which leaves the value to
  the engine. `Backend.fit` settles such a value before the driver allocates anything
  or counts a checkpoint, so the shape the driver plans against and the shape the
  backend launches are the same numbers. The device engine measures free memory and
  what one walker of the surveyed gene costs. The host engine has one shape and
  returns its parameters unchanged. A count that a plan file or a flag states is used
  as given, and a stated count the device cannot hold is refused rather than lowered.
  The fit never returns more than the tuned walker count, so a gene that already fits
  keeps the shape it has always run at. Neither field enters the task digest.
- A survey record carries the `n_walkers` and `checkpoint_every` each gene ran at, in
  the file and in `Survey.index()`. Two genes of one run may differ, because what one
  walker costs runs with the taxon count and the alignment width.
- A survey can stop and continue. `run_survey(resume=snapshot)` restores the elite
  archive and the random state in place of seeding, and continues the history and the
  halt window. Every illumination is written with a `RunSnapshot`, which holds the random
  state of the engine, the niche list in its draw order, and the counters of the driver.
  A resumed survey takes its own budget and not a total. It inherits the walker count and
  the checkpoint cadence of the leg it continues, and it runs only on the engine that
  wrote the snapshot.
- A batch work unit names a run to continue with `resume`, by label or by id. Each task
  records the parent run and the seal of the record it continues, and both enter the task
  digest. `Survey.check_lineage` returns a `BrokenLink` for each continuation whose
  parent changed, is missing, has no seal, or has an ancestor that is not sound.
- Every survey record is sealed as one link of a hash chain. The seal is a digest of the
  parent's seal, the inputs, the end state, and every other value the record states.
  The inputs are the task digest, every executed archive parameter, the device
  parameters, the engine, and the digest of the state the engine started from. The end
  state is every niche, tree, log-likelihood and residual, the history, the random
  state, the parent key list and the halt counters. `run_survey` reports the start
  state (`ArchiveResult.start_state`), so the origin of a record comes from the engine.
  A record is ab initio only when it has no parent, no parent seal and no start state.
  `hifuku.seal` computes and checks seals, and `Survey.verify` lists every problem.
- `hifuku.replay.replay_record` runs one stored leg again, from its parent's stored
  state or from the seed, and compares the state digest it ends in with the record. A
  seal shows that a record is unchanged. Only a replay shows that the end state follows
  from the inputs.
- `hifuku verify FILE [--replay RUN:GENE[:CHART]]` checks every seal, run id and link,
  runs the named replays, and exits 1 on any failure.
- The run provenance records `git_dirty`, `entry_point` and `entry_sha256`, the digest
  of the script that started the process.
- Each stored quantity carries the precision it was computed at. `Capabilities.precision`
  names the narrowest float type in the arithmetic behind `logL`, `z` and `edge_len`, each
  `SurveyRecord` copies it, and the survey file writes it. `hifuku.precision` compares two
  quantities at the coarser of their precisions and refuses a precision that was not
  recorded. `hifuku.precision.z_squared_tolerance` bounds how far two readings of the
  residual of one tree can differ, from Higham's model of floating-point arithmetic.
- `split_core.longest_masked_run` counts the most edges of a tree that restriction to a
  subset of its taxa merges into one edge.
- Every survey checkpoint records a landscape row and a move tally. The landscape row
  (`hifuku.landscape.landscape_row`, width 34) holds the gate floor, the best
  log-likelihood, the niche count and the volume above the floor, 21 quantiles of elite
  log-likelihood above the floor, and the three highest local peaks of the elite map.
  The move tally is a `(4, 14)` int64 array per checkpoint: one row per move type, with
  the columns of `constants.MOVE_COUNTERS`. Each checkpoint stores the change since the
  checkpoint before it. Both engines count moves, and `Backend.read_elites` returns the
  occupied niches and their log-likelihoods.
- A survey record holds the `landscape` and `moves` datasets, and its snapshot holds
  `moves_total`, the cumulative tally. A resumed survey restores its counters from
  `moves_total`, so it records the tally of an unbroken survey. The state digest covers
  all three, and a replay reports which of the landscape and the tally it did not
  reproduce.
- A survey record holds `checkpoint_seconds`, the seconds of each checkpoint. These
  vary between runs, so they are sealed as a fact and not as state, and a replay does
  not compare them.
- `hifuku halt-replay FILE` scores a grid of candidate halt rules against the landscape
  rows a survey file already holds, with `hifuku.halt.evaluate`. `--eps`, `--alpha` and
  `--ratio` set the grid. The halt rule a survey runs, and its default parameters, do
  not change.
- `EliteArchive.newick_at` returns the newick text of the elite in a niche. It writes a
  live tree once and keeps the text, and for an archive read from a file it returns the
  stored text without parsing the tree. The result digest and the survey file read
  through it.

### Changed
- The default halt rule is the QD-score rule. The rate rule, which halts on the
  windowed coverage and precision rates, stays available as `halt_rule = "rate"`.
- The rate-rule parameters have the prefix of their rule. `coverage_eps` is now
  `rate_coverage_eps`, `precision_eps` is now `rate_precision_eps`, and `gate_window` is
  now `rate_window`. The constants are `HALT_RATE_COVERAGE_EPS`,
  `HALT_RATE_PRECISION_EPS` and `HALT_RATE_WINDOW`. Their values do not change.
- The survey file schema is version 13. A record of schema 12 or earlier names no halt
  rule, and it is read under the rate rule. Its `coverage_eps`, `precision_eps` and
  `gate_window` are read as `rate_coverage_eps`, `rate_precision_eps` and
  `rate_window`. `ArchiveParams.from_record` does this mapping for verification and for
  replay.
- The task digest of a record hashes the digested fields of the record's own schema:
  `DIGESTED_FIELDS_V12` for schema 12 and earlier, `DIGESTED_FIELDS_V13` for schema 13.
  Thus the new fields do not change the digest of an older record. Every schema-11 and
  schema-12 record still verifies and replays to its recorded state.
- The host metric reads a pair on the taxa it shares by one masked sweep over each tree
  rather than by building the subtree the shared taxa induce. What the second tree of a
  pair contributes is remembered between calls, because a chart measures every tree
  against the same three anchors. The split maps are matched by searching two sorted key
  arrays rather than by looking each key up in a map. Every sum still goes through
  `sum`, in ascending key order, so the arithmetic is unchanged. Placing one tree of a
  few thousand taxa went from 182 ms to 3 ms.
- `split_lengths` reads its keys from one post-order sweep. Asking each edge for the leaf
  set below it collected that subtree, so the work summed to the tree's total path
  length.
- The archive readback copies a block of slots at a time rather than one row per
  transfer, and the node names and leaf indices every elite of a gene shares are read
  once rather than per tree.
- The checkpoint cadence follows the walker count. It holds the passes per checkpoint
  at the ratio the tuned constants give, and, when a halt is asked for, it is capped so
  that the budget holds a full `gate_window` of checkpoints.
- `init_chain_trees_2d` fills the device arrays one walker at a time and runs one
  Felsenstein pass for each distinct seed tree rather than one for each walker. What it
  holds on the host does not grow with the walker count.
- `finalize` and `read_trees` read the occupied niches. `new_device_archive` fills the
  archive on the device. Neither copies the whole niche allocation to the host.
- Sizing a run subtracts the costs that no walker count reduces before it divides what
  is left: the niche allocation, the chain set that seeding builds, and, on a device
  that shares the host's memory, the buffers the initializer stages there. The niche
  allocation reaches several gibibytes over a few thousand taxa.
- The archive places by slot rather than by cell. Placement resolves each candidate to a
  pool slot first, and a cell reached for the first time is given one slot by whichever
  candidate wins a compare-and-swap. A candidate the log-likelihood gate rejected claims
  nothing, because it cannot win the niche it would create. Seeding the packed reduction
  now touches the slots of the batch rather than sweeping the whole grid every pass.
- The survey file schema is version 12. Versions 6 to 11 still read, with the fields they
  predate reported as zero, absent, `AB_INITIO`, or unrecorded: 6 lacks the shape each
  gene ran at, 7 lacks the archive's capacity and what it dropped, 8 lacks the snapshot
  and the parent, 9 lacks the precision of each quantity, 10 lacks the parameters,
  digests and seal of each record, and 11 lacks the landscape, the move tally and the
  checkpoint seconds. An illumination with no snapshot cannot be continued. A record
  with no seal cannot be continued or written again.
- Each survey record states its own schema version, because `append_run` writes the
  current version to the file and keeps older records as they are. A schema-11 record
  still verifies, and its digests do not change. A schema-12 record that lacks its
  landscape, moves, checkpoint seconds or `snapshot/moves_total` is refused, with a
  message that names the dataset.
- With the gate off, the host engine no longer places a non-finite candidate. The floor
  is then `-inf`, and a `-inf` child could fill an empty niche before. The device engine
  never places such a candidate, so the two engines now agree.
- A survey file is never overwritten. `Survey.save` and `merge` refuse an output that
  exists. `save` and `append_run` refuse a record that is not sealed or does not match
  its seal, and a run whose id does not match. `Survey.load` checks every seal and run
  id and raises `ProvenanceError` on a mismatch. `load(path, verify=False)` reads a
  damaged file for inspection, and such a survey cannot be saved.
- `SurveyRecord` and `SurveyTask` have no default parent. A caller gives `AB_INITIO` or
  the run a record continues. The field `parent_result` is replaced by `parent_seal`.
- A run id is a digest over the framework, the seals of the run's records and the
  provenance. The provenance values are stored as text.
- The index has `seal` and `parent` columns.
- A resume that does not restore every niche of its snapshot raises `ValueError`. It
  continued with a warning from the niches that did land.
- Both engines use the leaf order of the neighbor-joining tree of the surveyed gene. The
  device used the gene's taxa sorted by global taxon index, which depended on which
  alignment a program read first.
- The elite archive holds every tree in canonical form: leaves in the shared leaf order,
  internal nodes in a left-first post-order, root last. The internal order is the order of
  `HifukuTree.compute_node_order` and of the device. `tree_io.canonical` gives the form,
  and a tree read back from newick is put into it.
- Newick branch lengths are written at 17 significant digits, the width at which a 64-bit
  float reads back exactly.
- The framework digest hashes the taxon namespace in its order, and a framework file
  writes the namespace in the order of its taxon table. A position in the namespace is a
  global taxon index, so a framework read back from its file numbers its taxa as the
  framework that wrote it did, and two orders of one set of taxa give two digests. Every
  stored framework digest changes, and with it every task digest and run id computed from
  one. A file written before this holds the namespace sorted by label, and a run made
  against a framework built again does not append to it.
- The digest scheme is `hifuku-digest-3`. A framework written under an older scheme reads
  with a warning. Its digest cannot be checked, so a new run does not append to it and an
  illumination in it cannot be continued.
- The device engine writes every tree it places in its elite pool in canonical form. The
  walk kernel reads the post-order it keeps for each walker into `canon_of`, one `int32`
  row per walker, and writes each candidate under that numbering. Seeds are renumbered on
  the host by `gpu_walk.canonical_flat`. A device survey resumed from a snapshot now
  reaches the elites of an unbroken survey of the same total length, from a snapshot in
  memory or from a file, as a host survey does. The kernel throughput does not change.
- The host places a tree on the chart with the device's closed form.
  `anchor_triangle.barycentric_from_squared` performs the operations of the device kernel
  in the order the kernel performs them, with the inverse matrices from
  `anchor_triangle.trilateration_arrays`, and `barycentric` squares its distances and calls
  it. Both engines map equal squared distances to equal positions and residuals, bit for
  bit. Host positions and residuals move in the last places.
- The device elite pool keeps the residual `z` of each elite, and `finalize` reads it back
  rather than measuring each elite again on the host. The stored residual is the device's
  reading, at float32 precision. A pool slot counts 24 bytes of scalars, up from 16.
- `tree_io.renumber` and `HifukuTree.compute_node_order` are compiled. Putting a tree of
  1957 taxa into canonical form takes 0.5 ms, where it took 4.8 ms.
- Newick is written from a compiled walk, and each taxon label is quoted once and kept.
  The text does not change, so no result digest changes. A tree of 1957 taxa is written
  in 1.8 ms, where it took 3.5 ms.
- Newick is read in one compiled pass over its bytes. The reader keeps every behavior of
  the previous one, including how it reads malformed text, and parses a tree of 1957 taxa
  in 1.3 ms, where it took 5.9 ms.
- `CudaBackend.resume` does not relabel a tree that is already in the leaf order of the
  survey, which is every tree of a snapshot.

### Removed
- The offline replay of the weighted hypsometric halt rule: `evaluate`,
  `band_distance`, `gain_ratio`, `volume_above`, `first_halt`, `yardstick` and the
  weights of `hifuku.halt`, the `hifuku halt-replay` command, and the `HALT_REPLAY_*`
  constants. The landscape rows and the move tally that the replay read stay in the
  survey record.

### Fixed
- A resumed host survey reads the same per-checkpoint elite gain as an unbroken survey,
  to the last bit. The engine gain counter restarted at zero on resume, so the float64
  sums rounded differently. `RunSnapshot.gain` records the counter, and
  `Backend.resume` continues from it on both engines.
- `Batch.to_toml` writes `resume`. A batch that continued a run was written as a batch
  that started from nothing.
- A batch that names a run to continue by its id finds it. The lookup by label raised
  before the lookup by id ran.
- A resumed device survey sizes its elite pool for the elites it restores as well as for
  the niches its budget can reach. `Backend.prepare` takes `n_restored`, and the driver
  passes the number of elites in the snapshot. A short leg that continued a long one got
  a pool sized by its own budget, and dropped most of the elites it restored.

## [0.21.1] - 2026-09-01

### Removed
- Four upstream report files from the distribution: the text of the two DendroPy
  issues as filed and the body of each pull request. They record work done on
  another project and are kept in the attic, as the numba reports are. Nothing in
  the package referenced them and no behavior changes.

## [0.21.0] - 2026-09-01

### Added
- `hifuku.ordination`. `split_coordinates` writes each tree as a point whose ordinary
  distance to another point is the tree distance, which makes `distances` exact rather
  than an approximation and lets a whole cloud be handled without subsampling. The
  coordinate width follows the number of distinct splits, which the taxon set bounds,
  so it does not grow with the number of trees. `mds` recovers a configuration by the
  classical construction, and `ScalingReport` carries the latent roots, the positive
  and negative mass, and the residual. Ref: gower1966pcoa.
- `faithfulness`, which scores an embedding against the distances it came from.
  `trustworthiness` penalizes a point the map drew in from far away, weighted by its
  true rank; `continuity` penalizes a true neighbor the map pushed away. A map that
  moves nothing scores 1 and the worst possible map scores 0. `neighbor_rank` reports,
  per point, the mean true rank of its map neighbors, so a reader sees where a map is
  untrustworthy and not only how much. Ref: venna2001neighborhood.
- `intrinsic_dimension`, the TWO-NN estimator. It uses only the first and second
  neighbor distances, so it needs local uniformity only at the scale of the second
  neighbor. Ref: facco2017twonn.
- `project_landmarks`, which places a tree that is not in the cloud into an existing
  embedding by distance-weighted interpolation, and `ordinate`, a convenience over
  t-SNE behind a lazy import.
- `hifuku.charts`. `chart_table` measures every triple a pool of anchors admits: the
  pairwise graph, the quality of each triple, and how flat each gene sits on it.
  Measurement needs no survey. `ChartTable.select` is one policy over that table, and
  a caller may filter `Q`, read a `fit` row, or choose by eye instead. Triples are
  stored canonically rather than as a dense tensor, which is six times redundant.
- `smacof`, weighted multidimensional scaling by majorization, where a weight of zero
  drops a pair. `ChartTable.reconstruction_error` re-embeds the pairs a candidate set
  covers and scores the result against every pair, including the uncovered ones.
  Ref: deleeuw2009smacof.
- `hifuku charts`, which selects charts and writes the plan file `hifuku survey`
  consumes, and `hifuku run`, which collapses the two with `--save-plan` to record the
  selection. `SelectionParams` gives the selection thresholds the same generated flag
  surface the survey parameters have.
- `anchor_distances`, the pairwise graph over any number of anchors, and
  `triple_quality`, which scores one triple of that graph.
- `split_lengths`, the public form of the split-to-length map, with its ascending key
  order stated as a contract.
- Schema v3: an `/ordinations` group holding stored embeddings with their parameters
  and faithfulness. `Survey.ordinations`, `Survey.ordination(label)` and
  `Survey.add_ordination` read and write it. An empty collection is valid output.
- `Survey.cloud_identity` and `Survey.cloud_digest`, which identify the points an
  embedding's rows line up with.
- `scikit-learn` in the `analysis` extra, imported lazily by `ordinate`.

### Changed
- `Survey.save` writes schema v3. `Survey.load` reads v2 and v3, and a v2 file loads
  with an empty ordination collection.
- Loading a survey checks each stored ordination against the cloud it was built for,
  by point count and by a digest of the `(gene, chart, i, j)` identities, and raises
  when either disagrees. Rows line up by position alone, so a survey that gained a
  chart would otherwise return an embedding belonging to different trees.
- Chart selection applies the quality and overlap thresholds
  `AnchorTriangle.from_anchors` enforces, so a chart it chooses is one the survey
  accepts.
- `chart_table` records NaN for a triple that embeds in the plane but leaves the
  barycentric solve singular, in the same way it records a triple with no quality.

### Added
- One survey driver (`driver.py`) for every engine. It owns the checkpoint cadence, the
  halt rule and the monitor. It queues the next chunk of work before it calls the
  monitor, so host work overlaps device work.
- The `Backend` protocol (`backend.py`) with `Capabilities`, `Stats` and `RunContext`.
  `cpu_backend.py` and `gpu_backend.py` implement it. A backend draws its own parent
  niches; the driver owns the cadence and the halt.
- Checkpoint monitors (`monitor.py`). A monitor names the values it wants as its
  parameters, and the driver passes exactly those. `iters`, `n_filled`, `best_logL`,
  `coverage`, `precision`, `converged`, `final`, `elapsed` and `task` are free.
  `logL_map` costs one bounded transfer and `trees` costs a state read, so each is read
  only when a monitor names it. An unknown name raises before the run starts. A
  `**kwargs` monitor receives the free values alone. `monitor=None` selects a reporter
  on stderr and `monitor=False` is silent.
- `ArchiveParams` and `GpuParams` (`params.py`). Every value that controls a survey is a
  field, a TOML key and a command-line flag. `resolve` merges ordered override layers:
  the backend defaults, then the plan file, then the flags. A field that admits `None`
  also accepts the string `"none"`, which turns the log-likelihood gate off from a plan
  file.
- `SurveyPlan.from_toml` and `SurveyPlan.to_toml`. A run is reproducible and shareable
  as one small text file. The plan validates its own labels: every anchor and gene names
  an entry of the alignment pool, and a chart names three distinct anchors.
- `SurveyRun` and `SurveyTask`. `prepare` builds every anchor triangle before any survey
  runs, so an unusable chart reports in seconds. A task holds a chart index, a gene label
  and a content digest, so it round-trips through JSON and travels to another host as
  data. Resume is `if task.key() in done: continue` in caller code.
- `Survey.metric`, the tree metric of the whole alignment pool. A chart normalizes
  against its own three anchors, so this is not the metric of any one chart.
- `hifuku.nj._neighbor_join`, a neighbor-joining implementation that is a function of the
  labels and the distance matrix. Ties break on the taxon label, row sums add from the
  smallest distance upward, and children are written in label order, so repeated calls,
  separate processes and permuted inputs all give one tree. Ref: saitou1987nj, with the
  identities verified in `docs/theory/algebra/saitou1987nj-neighbor-joining.py`.
- `EliteArchive.place_batch`, which merges a batch of candidates with the tie rules of
  the device place.
- `ARCHIVE_CHECKPOINT_EVERY`, the variations between two checkpoints.
- `--chart`, `--gene` and `--progress` flags, and a generated flag for every parameter
  field.
- `ARCHIVE_LOGL_MARGIN_COEFF`, the coefficient of the default log-likelihood gate.
  The gate is this many nats times the square root of the site count, because a
  log-likelihood is a sum over sites and a fixed margin is loose on a short alignment
  and tight on a long one. Over the ten NCLDV markers, 73 to 1128 patterns, a flat 100
  nats spans 2.1 percent of the total log-likelihood at one end and 0.15 percent at the
  other. Ref: kishino1989logl, verified in
  `docs/theory/algebra/kishino1989logl-margin-scaling.py`.
- `checkpoint_every` on `run_archive_gpu`, so a caller can set how often the device
  refreshes its parent niches.
- A warning at device setup when too many passes share one parent assignment. The
  message gives the measured cost and names three ways out: raise `n_walkers`, lower
  `checkpoint_every`, or run that shape on the CPU backend, which picks a parent per
  variation. `_MAX_PASSES_PER_SNAPSHOT` sets the threshold.
- `_UNIT_FLOAT32_SCALE`, and named floors for each operation that needs one:
  `_BOX_MULLER_U_FLOOR`, `_LEVY_U_FLOOR`, `_SITE_L_FLOOR`, `_MIN_SPLIT_EDGE`,
  `_SHEPARD_DIST_FLOOR`, `_Z_SCALE_FLOOR`, `_GDOP_NORM_FLOOR`, `_GDOP_DET_FLOOR` and
  `_ALIASING_VAR_EPS`. A floor is the smallest input one operation accepts, so two that
  share a magnitude are still separate values.

### Changed
- The `survey` command takes a plan file, or alignment paths with `--chart` and `--gene`.
  It surveys any number of alignments over any number of charts, and a gene may be
  surveyed on a chart it is not a vertex of.
- Both engines halt on the same rule: the trailing window of `gate_window` checkpoints.
  `gate_window`, `coverage_eps` and `precision_eps` therefore carry one meaning on either
  engine. GPU runs halt at different iteration counts than they did under the earlier
  two-rule arrangement.
- `gate_window` controls the halt on the GPU path.
- `SurveyPlan` carries one `params` mapping in place of the `cell`, `n_iters` and `seed`
  keywords, and gains `gpu_params` and `description`.
- `run_archive` and `run_archive_gpu` run through the shared driver. Their signatures are
  unchanged, and both take a `monitor` argument.
- The log-likelihood gate floor holds for a whole checkpoint on both engines.
- `_split_lengths` stores its keys in ascending order, so the branch score is a function
  of the unrooted tree and does not move when a tree is rooted on another edge or its
  children are written in another order.
- A device parameter given for a host run raises rather than being ignored.
- A survey whose budget holds fewer checkpoints than `gate_window` warns at setup, since
  its halt cannot fire. The default reporter shows progress toward the halt until the
  window fills.
- `METRIC_W` defaults to 0.5, giving the branch-score and topology terms equal weight.
  Branch length alone leaves some anchor triples near-collinear, and the topology term
  separates them.
- The log-likelihood gate scales with the alignment by default. Passing `logl_margin`
  explicitly still fixes it at that many nats.
- Chart selection scores a gene against a triple by `_chart_misfit`, which combines the
  out-of-plane residual with the anisotropy of the triangle. The residual alone is
  exactly zero on any chart a gene anchors, so it could not separate those.
- Both engines draw from published generators: `numpy.random.Generator` on the host and
  xoroshiro128+ from `numba.cuda.random` on the device. Neither implements a generator.
  The two agree in distribution rather than in stream, which `tests/test_random_draws.py`
  holds them to. Ref: blackman2021scrambled, lecuyer2007testu01.
- The device turns a draw into a float32 by keeping the top 24 bits, the width of a
  float32 significand, so the half-open range holds for every draw and the weak low bits
  of an additive scrambler are discarded. Ref: goualard2022drawing, verified in
  `docs/theory/algebra/goualard2022drawing-unit-float32.py`.
- Walkers separate by jump rather than by chance. Each is seeded 2**64 steps beyond the
  last, so no two can draw into one another however long a survey runs.
- The device selects among the valid prunes and then among the graft edges of what is
  left, as the host does. Drawing an index and rejecting an invalid pair instead
  weighted a prune by the number of grafts it admits and left the walker in place when
  the pair was dead: on the ten NCLDV markers that killed 12.8 percent of SPR proposals.
- The backend conformance tolerances are set from measured spread over eight seeds
  rather than by eye, and each test records what was measured.

### Fixed
- `nj_tree` returns one tree for one alignment. Twelve calls in one process returned two
  distinct trees before, because DendroPy iterates a set of identity-hashed taxa. The
  rooted representation sets the node order of the tree arrays, which set the order of
  the floating-point sums in the metric, so a tree sitting on a niche boundary moved to
  another niche and a whole survey was not reproducible.
- A device survey returns one archive for one seed at any walker count. The device stored
  the keys of a pass in the order its threads finished, and the driver hands that list
  back for parent selection, so the thread schedule reached the search.
- Transition probabilities are non-negative. `p_t` returned small negative entries at
  short branch lengths for every model, worst -6.79e-14 under WAG, and `log` of a
  negative site likelihood is NaN, which loses every comparison and so silently drops a
  candidate. 34.7 percent of likelihood calls on one marker returned NaN before; the
  rate is now zero and the same budget fills 334 niches against 245.
- The distance from a tree to itself is exactly zero on the host. The squared branch
  score is formed as `A - 2B + C`, and `A` and `C` were summed with `sum`, which
  compensates its rounding, while `B` accumulated in a plain loop, which does not. The
  device keeps a relative tolerance instead, because it maintains `A` and `B`
  incrementally and cannot compensate.
- The device offers the same prune edges as the host, including the two children of the
  root. It required a prune to have a grandparent, which is the host's rule everywhere
  else, and over the ten NCLDV markers that left it 940 of the host's 955 edges. The
  root keeps its array slot: the promoted sibling moves into it, and the slot the
  sibling leaves becomes the node the graft edge splits into.
- Reductions over elite values ignore NaN rather than propagating it.

### Removed
- `ARCHIVE_STREAM_CHECK` and `ARCHIVE_STREAM_HALT`. The cadence comes from
  `ArchiveParams.passes_per_checkpoint`, whose default gives the same eight passes per
  interval.
- The three-alignment guard of the `survey` command.

## [0.20.2] - 2026-08-08

### Fixed
- The `tests` package now imports under the plain `pytest` console script, not only under
  `python -m pytest`. The repo root is on the pytest path (`pythonpath = ["src", "."]`), so
  the shared helper `from tests.test_survey_io import _tiny_survey` resolves in continuous
  integration.

## [0.20.1] - 2026-08-07

### Fixed
- Declared the runtime dependency `h5py` (imported by `survey_io`) and the test and analysis
  extras `pandas`, `polars`, `hypothesis`, and `packaging`. The local environment already had
  these, so they were missing from the package metadata and a clean install failed.

## [0.20.0] - 2026-08-07

The elite-archive (MAP-Elites) survey replaces the metadynamics engines. The elevation of
the map is the measured alignment log-likelihood; the search only chooses which trees to
evaluate.

### Added
- The elite-archive survey (`archive.py`, MAP-Elites). The archive maps each niche of the
  barycentric chart to the best tree found there; a survey selects an occupied niche, varies
  its elite with one tree move, and stores the offspring when its niche is empty or it is
  better. No bias, temperature, or acceptance ratio. The elite surface is spatially coherent,
  seed-reproducible, and its reliability tracks the out-of-plane residual `z`.
- The archive constants `ARCHIVE_N_GRID`, `ARCHIVE_LO`, `ARCHIVE_HI`, `ARCHIVE_N_ITERS`.
- Auto-halt for the elite-archive survey on discovery saturation. The survey runs in batches
  and stops when the trailing-window coverage rate (new niches per batch) and precision rate
  (elite gain per batch as a fraction of the elite range) both fall below their thresholds. A
  `force_full_run` override runs the full budget. New constants `ARCHIVE_BATCH`,
  `ARCHIVE_GATE_WINDOW`, `ARCHIVE_COVERAGE_EPS`, `ARCHIVE_PRECISION_EPS`.
- The offline Shepard render of the elite archive (`archive_render.py`). It paints the sparse
  elite log-likelihoods into a raster by inverse-distance interpolation with a compact support
  radius, so a pixel with no nearby elite is blank; the residual `z` down-weights lossy elites.
  The render is an offline transform of the archive. The weight continuity is verified in
  `docs/theory/algebra/shepard1968-weight.py`.
- The GPU archive placement (`gpu_archive.py`, device-resident): three small kernels merge a
  batch of candidate trees into the archive with a single packed `atomicMax` winner-take-all
  per niche, then the winners write their state and append newly filled niches. Verified against
  a CPU reference and `compute-sanitizer` clean (memcheck and racecheck). Part 2 wires the tree
  state and the walk kernel.
- The GPU elite-archive survey (`gpu_walk.py`): the device walk kernel and the host driver
  `run_archive_gpu`. A batch selects an occupied niche for each block, copies its elite tree into
  the chain, and runs `K` unconditional tree moves; each step is a candidate that the packed
  placement merges into the device archive. The walk is unconditional, so the kernel has no bias,
  no Metropolis acceptance, no move modes, and no state save or restore. A niche's elite is a flat
  float32 vector of the tree state, so the placement is reused unchanged. Every seed tree is
  relabeled to one shared leaf order, which the single tip-partials array requires. The default
  `K` is 1 with large `M`, which is batched MAP-Elites and matches the CPU archive; a full
  Felsenstein per step gives no reuse for a longer walk to amortize, and a longer walk drifts off
  the elite set. The GPU archive matches the CPU archive on coverage, best log-likelihood, and the
  per-niche elite envelope. `compute-sanitizer` memcheck and racecheck are clean over the whole
  loop. New constants `ARCHIVE_WALK_M`, `ARCHIVE_WALK_K`.

- Chart coordinate helpers (`utils.py`).  `barycentric_to_cartesian` and
  `cartesian_to_barycentric` convert between the barycentric chart pair and the
  true Euclidean CBS plane, where the anchor triangle has its real shape rather
  than the right isoceles form that barycentric axes draw.  `out_of_plane_residual`
  returns the residual `z` from CBS distances.  `anchor_corners` and
  `triangle_path` give the anchor-triangle overlay in either coordinate system.
  `elite_arrays` and `elite_frame` extract an elite archive into NumPy columns or
  a pandas or polars dataframe.  The functions are vectorized over scalars, arrays,
  and Series, and take an `AnchorTriangle` or a `(3, 2)` point array.  The affine
  and residual identities are verified in
  `docs/theory/algebra/barycentric_cartesian.py`.

- A log-likelihood domain gate for the elite survey (`run_archive`,
  `run_archive_gpu`). A variation creates a niche only when its tree is within
  `logl_margin` nats of the best (a relative floor that follows the best) or scores
  at least `logl_floor` (an absolute floor, for a common domain across genes); the
  two are mutually exclusive and the gate is off by default. Seed trees are placed
  ungated. The gate bounds exploration on the data-driven log-likelihood contour
  rather than an arbitrary coordinate window, so the survey overshoots the usable
  region cheaply. `utils.usable_mask` clips an elite set to the usable domain
  offline, on a log-likelihood floor and an optional `z` ceiling. New constant
  `ARCHIVE_LOGL_MARGIN`.

- Removed the rectangular niche window from the elite archive.  The grid is now
  unbounded: `EliteArchive` takes a `cell` size and `origin`, `niche_of` always
  returns a key, and `run_archive`/`run_archive_gpu` take `cell` in place of
  `n_grid`, `lo`, `hi`.  The log-likelihood gate defaults on, so the domain is the
  data-driven contour rather than a coordinate box.  The GPU keeps an internal
  dense allocation of half-width `ARCHIVE_GPU_EXTENT` as a memory bound only, and
  warns if the filled region reaches its edge.  Render extents and
  `elevation_grid` come from the filled bounding box.  Constants `ARCHIVE_N_GRID`,
  `ARCHIVE_LO`, `ARCHIVE_HI` are replaced by `ARCHIVE_CELL` and
  `ARCHIVE_GPU_EXTENT`.

- Reworked the elite-archive output for analysis.  `EliteArchive` gains
  `points(coords)`, `records(coords)`, `frame(anchors, backend)`, and
  `surface(n, coords, anchors)`, which return scattered arrays, an `(N, 3)`
  elevation-records array for `tricontourf` and the like, a pandas or polars
  dataframe, and `(X, Y, Z)` meshgrids for `contourf`/`pcolormesh`/`plot_surface`,
  in barycentric or Cartesian
  coordinates.  The archive carries the anchor triangle it was built with (its
  `anchors` field), so the Cartesian accessors need no `anchors` argument and a
  later re-anchoring step can stitch archives on different anchor planes.  Shepard
  interpolation moves to `utils.shepard_grid` (with `density_radius`), a standalone
  utility.  The image-rendering module `archive_render.py` is removed: hifuku
  returns arrays and dataframes and leaves plotting to the caller.

- The elite-survey auto-halt is now scale-invariant.  Coverage is the fractional
  growth of the filled set per batch and precision is the mean per-niche elite
  gain per batch as a fraction of the range, so the halt settles whether the
  domain is tens or tens of thousands of niches.  On the log-likelihood-gated
  grid the survey stopped returning "not converged" and now halts once the domain
  growth is negligible.  `ARCHIVE_COVERAGE_EPS` and `ARCHIVE_PRECISION_EPS` are
  recalibrated to the relative scale.

- The GPU survey runs as a streaming, checkpointed loop.  It launches
  `ARCHIVE_STREAM_CHECK` walk-and-place pairs back to back on the default stream
  with no host sync inside the interval, then does one checkpoint (sync, fitness
  copy, stats, key and best refresh, halt test), cutting the loop's host
  round-trips about eightfold.  The packed-placement scratch is reused rather than
  reallocated each placement.  The halt debounces over consecutive quiet
  checkpoints.  New constants `ARCHIVE_STREAM_CHECK`, `ARCHIVE_STREAM_HALT`.
- The normalized branch-score tree metric `d^2 = (1 - w) CBS^2 / C_ref + w RF / R_ref`,
  combining the clade branch score with the Robinson-Foulds count under a weight `w` in
  `[0, 1]`. The chart owns one metric instance (`AnchorTriangle.from_anchors`), so a tree
  cannot be placed under a metric inconsistent with its chart. The GPU computes the RF term
  from a shared-split count and matches the CPU reference.
- The `survey` and `inspect` commands and a self-contained HDF5 format (`survey_io.py`,
  `field_type="survey"`, `schema_version=1`). `survey` charts several genes on one frame from
  their neighbor-joining anchors and writes one file; every niche's elite is stored as
  newick, so any elite is a real tree offline. `load_survey` rebuilds the namespace, the
  chart and its metric, and one `EliteArchive` per gene, and records provenance.
- The theory documentation, retargeted to the elite-archive engine. The theory overview
  covers illumination search, the survey and its discovery-saturation halt, the likelihood
  elevation, the metric, the three-anchor chart, the out-of-plane residual, and Shepard
  rendering. `naming.md` connects phylogenetics and quality-diversity, with a table for the
  words the two fields share. Each literature mini-review is written from its source.
- Continuous integration and packaging: GitHub Actions runs the test suite on aarch64 for
  Python 3.11 to 3.13, deploys the documentation to GitHub Pages, and provides a PyPI release
  workflow that uses trusted publishing. Coverage is measured with `pytest-cov`;
  `scripts/coverage.sh` uploads a full local run that includes the host-side device code.

### Changed
- The project license is BSD 3-Clause (`LICENSE`, and the SPDX `license` field in
  `pyproject.toml`), in place of the earlier GPL-3.0 declaration. The project reimplements
  algorithms from the primary literature and includes no GPL code.

### Removed
- The two superseded survey engines: the one-dimensional field metadynamics engine and the
  two-dimensional metadynamics surface engine, with their modules, tests, API pages, and
  demonstration notebooks. The elite-archive survey replaces both. The removed sources and
  the obsolete theory material are filed in the untracked `attic/`.

## [0.19.0] - 2026-07-29

The cartographic redesign (Phase 8). The elevation of the map is the measured alignment
log-likelihood; the metadynamics bias is an exploration diagnostic, never the elevation.

### Added
- Phase 8 (cartographic redesign) begun. The plan is `PLAN_CARTOGRAPHY.md`. The progress
  ledger is the "Phase 8" section of `CHECKPOINT.md`.
- Twelve prior-art references for the Phase 8 methods: adaptive mesh refinement, SPH
  particle split and merge, Shepard interpolation, basin hopping, Wang-Landau,
  Levy-flight search, and the documentation framing references.
- The Phase 8 engine constants in `constants.py`: the migration group, the reserve-queue
  constant, and the provisional interest-state group, each documented.
- A naming and terminology page (`docs/naming.md`) in the documentation navigation.
- `elevation_map` in `analysis2d`: map elevation from the measured per-sample
  log-likelihood, independent of the bias and of `delta_T`.
- `z_fidelity_map` in `analysis2d`: a per-cell aliasing indicator from the between-walker
  and within-walker variance of the out-of-plane residual `z`.
- The bias-surface migration monitor and conservative operations
  (`KernelParticleSurface.monitor`, `.merge`, `.split`), which preserve total weight and
  center of mass.
- The field-preserving migration phase (`KernelParticleSurface.migrate`), which
  equidistributes particles by resolution deficit and runs on a periodic schedule during a
  surface run.
- Reserve-queue void handling: a deposit into an empty region places a particle at the
  deposit point from a reserve of free slots, and migration refills the reserve.
- The interest-state module (`interest.py`): adaptive equal-occupancy elevation bands
  (`ElevationBands`) and the per-walker interest state (`InterestState`) for the exploration
  kernel. The band count and steering coefficient adapt to the landscape from a whole-run
  over per-walker variance ratio, and the bands warm-start from probe trees.
- The adaptive-band constants in `constants.py`: `INTEREST_N_BANDS_MIN`,
  `INTEREST_N_BANDS_MAX`, `INTEREST_BAND_RAMP_CAP`, `INTEREST_STD_WINDOW`,
  `INTEREST_GRADIENT_EMA`, and `INTEREST_BAND_RECOMPUTE_INTERVAL`. `INTEREST_N_ELEVATION_BANDS`
  is superseded by the adaptive band count.
- The move-mode controller (`modes.py`): four modes (basin, ramble, extremum, teleport) with
  per-mode proposals and acceptance rules, and the mode-controller constants. A stagnation
  count triggers a teleport reset; the elevation quantile and the band coefficient choose the
  other three modes.
- A `warm_logL` argument to the CPU surface loop that warm-starts the elevation bands from
  probe log-likelihoods.
- The Levy heavy-tailed teleport (`moves.levy_jump_move`): a Levy-distributed count of SPR
  moves gives ergodic coverage and reconnaissance of low-likelihood wastelands. The mode
  controller teleport uses it.
- A SymPy verification of the Levy flight-length sampler
  (`docs/theory/algebra/viswanathan1999levy-flight-length.py`).
- The 2D map-fidelity convergence gate (`convergence2d.ConvergenceMonitor`, `map_fidelity`):
  a count-weighted Pearson of the per-cell mean log-likelihood and a weighted Jaccard of the
  per-cell counts, compared between the last two windows on a fixed coarse grid. The gate
  uses only the measured log-likelihood and the sample counts, never the bias or the render
  waterline.
- In-loop auto-halt in the CPU surface loop, with a `force_full_run` override, plus the
  per-round convergence trace and the halt round on `LikelihoodSurface`.
- In-loop auto-halt in the GPU surface loop, matching the CPU path: the round loop runs the
  map-fidelity monitor on each round's downloaded samples, records the convergence trace, and
  halts (unless `force_full_run` is set) before the migration and band-recompute. No device
  code changes; `compute-sanitizer` memcheck is clean on the auto-halt path.
- The map-fidelity gate constants (`GATE_INTERIOR_PEARSON`, `GATE_FOOTPRINT_IOU`,
  `GATE_WINDOW_ROUNDS`, `GATE_N_GRID`, `GATE_GRID_MARGIN`).
- The GPU normalized two-pass scatter deposit (`gpu_surface._deposit_norm_yank_2d`,
  `deposit_scatter_2d`), matching the CPU `KernelParticleSurface.deposit` within float32
  tolerance, `compute-sanitizer` clean.
- The GPU reserve queue: a void deposit yanks a reserve particle with an atomic bump-pointer
  and places it at the deposit point, replacing the nearest-only void handling. The device
  owns the reserve across rounds; migration rebuilds it on the host with `migrate(refill=True)`.
- The GPU interest-state mode controller (`gpu_surface` device functions and kstep wiring):
  per-walker mode selection, per-mode proposal and acceptance, and host-side adaptive bands.
- The GPU Levy teleport (`gpu_surface._levy_length_device`): a stagnation-triggered teleport
  applies a Levy-distributed number of SPR moves on the device, matching the CPU jump.
  `compute-sanitizer` memcheck is clean on a full GPU run with modes and teleport.
- A generator script `scripts/generate_test_dataset.py` and the committed synthetic 2D-CV
  dataset `datasets/synthetic_2d/` (a scaled-down copy of the 2D demo notebook's data).
- A map-sanity smoke (`test_map_sanity.py` and `TestRealMapSanity`): elevation tracks the
  log-likelihood, the shoreline is a real coastline, the fidelity indicator is in range, and
  the convergence verdict matches the map-fidelity criteria, on both synthetic and real surfaces.
- A full-loop GPU/CPU parity harness (`TestGPUCPUParity`): the elevation topography, summit,
  offline convergence verdict, out-of-plane fidelity, and chart coverage agree statistically,
  and `compute-sanitizer` memcheck and racecheck are clean on the full GPU loop.
- The HDF5 surface schema note (`docs/theory/hdf5_schema.md`), which documents the v8 layout
  with mkdocstrings links to `save_surface` and `load_surface`.
- API reference pages for the 2D modules (`surface`, `anchor_triangle`, `nj`,
  `kernel_particle`, `interest`, `modes`, `convergence2d`, `analysis2d`), added to the
  navigation.
- Sections 9 to 13 of the theory overview: the two-dimensional chart, the elevation from the
  log-likelihood, the adaptive coverage mesh, interest-state exploration, and map-fidelity
  convergence.
- Two SymPy verifications: the GDOP dilution factor
  (`docs/theory/algebra/parkinson1996gdop-dilution.py`) and the thin-plate and membrane spline
  identities (`docs/theory/algebra/duchon1977-wahba1990-thin-plate.py`).

### Changed
- The bias-derived `analysis2d` renderers are renamed to exploration-diagnostic names:
  `movie_frames` to `bias_frames`, `movie_frames_from_cache` to `bias_frames_from_cache`,
  and `final_free_energy` to `reweighted_coverage`. Their docstrings no longer describe
  the output as a free energy.
- The bias-surface deposit (`KernelParticleSurface.deposit`) now scatters its weight onto
  fixed particles by kernel proximity, conserving total weight, instead of relocating the
  flattest particle.
- The CPU walker loop replaces the fixed move-type schedule with the interest-state mode
  controller: each walker selects a mode per step from its interest state and the adaptive
  bands, and the loop recomputes the bands on a periodic schedule. The probe (`probe_and_seed`)
  keeps the fixed schedule.
- `INTEREST_LEVY_ALPHA` is renamed `INTEREST_LEVY_MU` (the flight exponent of P(l) ~ l^(-mu))
  and set to 2.0, the sparse-target optimum of viswanathan1999levy. The mode controller
  teleport replaces the chained-SPR scramble with the Levy jump.
- The CPU surface loop checks convergence after each round, then re-balances the bias grid
  and adjusts the interest state. HDF5 schema is now v8: each gene stores a `convergence`
  group, and the cache group stores the fidelity trace and its attrs.
- The GPU surface loop uses the two-pass deposit and migrates on the host with the CPU
  `KernelParticleSurface`, replacing the old migrate-on-deposit and dead-particle relocation.
  `KernelParticleSurface.migrate` gains a `refill` flag that skips the reserve refill. The
  reserve lives on the device as a bump-pointer between migrations and is refilled on the host
  at each migration.
- The GPU kstep kernels replace the fixed move schedule with the interest-state mode dispatch;
  the probe uses a neutral mode so its statistics stay comparable to the CPU probe. Both the
  DNA and AA kstep kernels use the mode dispatch.
- The method documentation states the cartographic frame directly. The elevation is the
  measured alignment log-likelihood, and the bias is coverage. `docs/index.md` and the theory
  overview drop the posterior and free-energy-estimator framing from the metadynamics sections.
- `docs/theory/2d_cv.md` is renamed `docs/theory/hdf5_schema.md` and rewritten as the schema
  reference. The 2D method content moves into the theory overview.
- The literature mini-reviews describe the implemented behavior: the ModelFinder and IQ-TREE
  claims are removed, AliSim is attributed to the distributed test tooling, and the DendroPy and
  PhylomeDB uses are corrected. `kuhner1994.md` states the branch score as the tree-distance
  metric of the 2D chart, not as a one-dimensional collective variable.
- Five mini-reviews gain a reasoning-step section that links an executable SymPy derivation.

### Removed
- The `dF`-at-deepest-well convergence gate (`convergence2d.converged_2d`),
  `convergence_stats_2d`, and the rounds-to-converge estimate.
- The retired constants `BIAS_DEADBAND_QUANTILE`, `BIAS_DEAD_WEIGHT_FRAC`,
  `INTEREST_N_ELEVATION_BANDS`, and `MODE_TELEPORT_MOVES`, and the construction-scaffolding
  labels (phase and step IDs) from code, comments, and docstrings. `tests/test_phase8_constants.py`
  is renamed `tests/test_engine_constants.py` and `tests/test_smoke_e1.py` is renamed
  `tests/test_smoke_realdata.py`.

### Fixed
- The schema-version labels in `surface.py`, `cli.py`, and the smoke test are corrected from
  v7 to v8, and the provenance helper `_provenance_v7` is renamed `_provenance`.
- The `gdop` docstring value at the equilateral centroid is corrected from 0.58 to
  2/sqrt(3) ~= 1.155.
