---
hide:
  - navigation
  - toc
---

# Hifuku in your browser

!!! note hifuku-welcome "Welcome to Hifuku"

    Hifuku searches for trees with high likelihood for a multiple sequence
    alignment, and maps where it finds them in a 2D chart.

    1. Open your alignments, or choose an example.
    2. Choose a gene and a chart, and press **Illuminate**.
    3. Click a colored cell on the chart to see its tree.

    For more, open **Help**.

!!! note hifuku-help "Help"

    Hifuku searches for trees with high likelihood for a multiple sequence
    alignment, and maps where it finds them in a 2D chart.

    ### Open your alignments

    Drop FASTA alignments anywhere on the page, or a ZIP or TAR archive of
    them, or use **Open alignments…**. Each file is one gene, named by the
    file. The page builds a tree for each gene and chooses the charts, as
    `hifuku charts` does. A file that cannot be used shows in the **Gene**
    list with the reason. The examples and **Open alignments…** are also in
    the **⋮** menu. Your files stay on your computer.

    The files that you open together are one data set. If you open more
    files later, the page makes a new data set of the genes that are open
    and the new files, and keeps the earlier data set.
    If you open the same files again, the page goes to the data set that it
    holds, with no new chart search.

    Opening the page uses almost no CPU, GPU or storage. The work starts
    when you open data. While the page prepares a chart search, a window
    shows five steps: the read of the files, the tree of each gene, the
    distances of the anchor pairs, the placement of the genes on the charts,
    and the measurement of the walker count on your GPU. A figure shows
    the trees, the pairs and the charts as they come. The page does not take
    new actions until the last step ends. If a step fails, the window shows
    the reason and a **Close** button. **Esc** hides the window, and the
    work goes on.

    At the end, the window asks whether to keep the GPU measurements and
    the settings in this browser. **Keep** saves them, and **Don't keep**
    does not. If you pressed **Keep** on an earlier visit, or **Don't
    keep** earlier in this visit, the window closes by itself. **Don't
    keep** lasts only for this visit; the next visit asks again. Nothing is
    saved before you press **Keep**.

    ### Choose a metric, a gene and a chart

    The **Metric** list gives the tree metric of the charts: **Branch
    score** or **Quartet**. The page opens with **Quartet**. It builds the
    charts of a data set one time for each metric, when you first choose
    that metric. The quartet charts take longer to build than the
    branch-score charts.

    A quartet chart needs genes that share enough taxa. When the page finds
    no usable quartet chart for a data set, it opens the data set with the
    branch score, and the readout gives the reason. The three simulated
    genes of the first example open in this way.

    The **Chart** list shows the charts for the chosen gene, best first.
    The chart that the chart selection assigns the gene to is first, and is
    marked recommended. **More…** shows every chart.

    The data set, the metric, the gene and the chart are the address of a
    survey. Each address holds one survey. If you choose another data set,
    metric, gene or chart during a run, the page saves the survey at its
    next checkpoint and then shows the new address. When you return to an
    address, the page shows its survey as you left it. **Resume** and
    **Continue** go on with the survey from its saved state.

    ### Run a survey

    Press **Illuminate**. The chart fills as the survey finds trees. The
    same button stops the survey at its next checkpoint, and resumes it.
    **Restart** begins it again. **Download** saves the survey as JSON, with
    its tree metric and the identity of its data set. The **▾** of the
    download button opens a menu of every survey that the page holds, each
    with **JSON** and **Trees (Newick)**. The file names give the data set,
    the metric, the gene and the chart, joined by hyphens:
    `<data set>-<metric>-<gene>-<chart>.json` for the survey, and the same
    name with `.nwk` for its trees. The chart is its three anchors, joined
    by `+`. The name of a paused survey ends with `-paused`, before the
    extension.

    The **▾** beside **Illuminate** opens the run settings: the budget in
    variations, the tau of the halt rule, the checkpoint size, and the
    seed (the default, a random one, or your own). The budget is **Quick**
    at first: a first look at the chart, which ends before the halt rule
    can stop a survey of real data. **Full** is the budget of
    `hifuku run`, at which most surveys of data of the examples' size end
    at the halt rule. **Custom** is a budget that you type. The budget and
    tau can change during a pause, and the survey records each change as a
    new leg. The checkpoint size and the seed take effect when a survey
    starts.

    When a survey ends, **Continue** carries it on. A survey that the halt
    rule stopped runs on with the halt off, to its budget. A survey that
    used its budget gets a larger one; each Continue in a row raises the
    budget by twice as much as the one before. A survey that has not
    halted yet can still halt in the new budget.

    ### The surveys of this page

    The page keeps the data sets and the surveys while it is open. They
    are not saved in the browser. When you reload or close the page, they
    are gone. Download a survey to keep it.

    The **Surveys** tool lists the surveys by data set. Each row gives the
    metric, the gene and the chart, the number of elites, the state of the
    survey and its size. Press a row to go to its survey. **JSON** and
    **Trees** download the survey and the trees of its elites. **Show as
    layer** shows the trees of its elites as a layer on the chart that is
    open, as a dropped Newick file does. The footer gives the total size of
    the surveys and data sets.

    A survey shows only under its own data set and metric, and on its own
    charts. If the charts of its data set and metric are not the charts
    that it was made on, its row is marked refused, and the row offers only
    **JSON**.

    A survey goes on only where its saved state matches the new backend:
    the format of the saved state and its version, the GPU, the
    arithmetic, the walker count, the capacity of the pool, the task digest
    and the framework digest. In the tests, a survey that went on in this
    way was bit for bit the survey that never stopped. If one of these
    differs, the survey opens read-only, and the page gives the reason.
    **Restart** then makes a new survey on this GPU.

    The **Memory** section of the diagnostics gives the bytes that the page
    holds: the page and its code, the input data, the survey output, the
    total of the input data and the survey output, and the device memory
    of the survey shown. The total does not include the page and its
    code. When no survey is open on the GPU, the device line says "not
    open on the device". The browser heap is the figure that the browser
    reports, where it reports one.

    A saved survey holds its trace, the trees of each niche at each
    checkpoint where its elite changed, its download, and its saved device
    state. The saved device state holds the slots of the pool that the
    survey filled. Its largest size is that of the pool at its full
    capacity. The capacity of the pool grows with the budget, up to the
    largest storage buffer that the GPU can bind (128 MiB on llvmpipe).
    The trees have no such limit: they grow with the number of
    checkpoints, and a larger budget has more checkpoints.

    The page gives no warning about the size of the surveys. The figures
    below are for the Quick budget only. They are for one survey of
    `rnapol1`, the gene of the ten Nucleocytoviricota marker genes with
    the most taxa and sites:

    | GPU | Walkers | Survey held | Device state saved | Device state, pool at full capacity |
    |---|---|---|---|---|
    | NVIDIA GB10 | 253 | 11.6 MiB | 0.39 MiB | 88.9 MiB |
    | Mesa llvmpipe | 31 | 42.3 MiB | 0.37 MiB | 90.5 MiB |

    Both rows come from one machine with an NVIDIA GB10. The second row
    ran on Mesa's llvmpipe, a software GPU on the CPU of that machine. The
    walker count is the count that the page measured on each GPU. The
    survey held is the sum of the download, the trace and trees, and the
    saved device state. A survey with fewer walkers has more checkpoints
    in the same budget, and thus more trees.

    At the Quick budget, ten such surveys, each with the device state of
    a pool at full capacity, hold 1.0 GiB on the GB10 and 1.3 GiB on
    llvmpipe. Of these figures, only the saved device state has an upper
    limit; the trees do not. A session of long surveys at the Full budget
    was not measured.

    ### Read the chart

    Each colored cell is a niche: a region of the chart, whose corners are
    three anchor trees. Its color is the best log-likelihood of the trees
    found in it; the scale is in the chart's corner. **Cells** and
    **Contours** switch between the cells and a smoothed map of them.

    Hover over a niche to see its trace and its tree. Click it to keep
    them: they follow it as the survey runs, until you click it again,
    click an empty part of the chart, or press Escape. Drag the chart to
    pan it. Zoom with the wheel, a pinch, or the buttons in its corner; the
    fit button returns to the whole chart.

    The three anchor trees sit at the corners of the triangle. The
    **Anchors** button at the upper right of the chart shows them as
    squares, then with their names, then with the triangle, and then hides
    them. Click an anchor's square to see its neighbor-joining tree.

    The **Minimum spanning tree** button at the upper right of the chart
    joins the elites by the shortest set of lines that connects them by
    their true tree distances. Where the chart keeps those distances, the
    lines are short and join neighbors. Long lines across the chart join
    trees that are near in tree space but far apart on the chart. The
    diagnostics give the tree's extension factor: its length on the chart
    over the shortest such tree on the chart. The factor is 1 for a chart
    that keeps the tree. The page finds the tree again at each checkpoint.

    On a framework of the quartet metric, the tree uses the quartet
    distances of the elites on the sample that chart fidelity uses: the
    quartets of the taxa that every elite holds. The GPU finds the distance
    of each pair of elites, and the diagnostics show how many pairs are
    done. The survey also uses the GPU, so the page finds this tree at a
    pause and at the end of a survey, not at each checkpoint. While the GPU
    finds the distances, a **Stop** button shows beside the progress in
    the diagnostics. It stops the tree, and the survey stays paused.
    Resume, Continue, Restart, or a new gene, chart or data set also stops
    it. Resume and Continue clear the tree, and the next pause finds it
    again. If some elites hold taxa that others do not, the diagnostics give
    the number of taxa that the sample leaves out. If the elites share too few taxa for
    the quartet distance, the diagnostics give that reason in place of the
    tree. The GPU adds the distances in single precision. The tree is
    therefore a minimum spanning tree of the exact distances, apart from
    edges whose competing lengths differ by less than the bound of the
    single-precision error.

    ### Your own trees

    Drop a file of Newick trees on the page to see where the trees sit on
    the chart. Each tree is a dot, and each file is a layer, with a button
    at the upper right of the chart. A click on a layer's button shows it
    as dots, dots with each tree's number in the file, a line through the
    trees in file order, or that line with the numbers, and then hides it.
    The first button shows or hides the survey's cells. Click a dot to see
    its tree. A tree whose taxa the chart cannot measure has no dot, and
    the page says why. On a framework of the quartet metric, the page
    places each tree as it places the survey's trees: with the anchor
    distances on the placement taxa of the gene shown, which are the taxa
    that the gene shares with all three anchors. A tree that does not hold
    all of these taxa has no dot, and the page names the taxa it lacks.

    ### The trace

    The trace shows how the niche's best log-likelihood rose. Its playhead
    works like a video player's: click a point to see the niche's tree at
    that checkpoint, or drag along the trace to move through its trees. The
    buttons beside the niche's name rewind to the first point, replay
    each checkpoint from the playhead at an even pace (or pause the
    replay), and fast-forward to
    the latest tree. While the playhead is on the last point, the tree
    follows the run.

    ### The tree

    When the tree changes, it moves to its new shape, and the branches that
    change glow for a moment. Drag the tree to the right to make this
    faster, or to the left to make it slower. **Labels** shows the leaf
    names. Double-click or double-tap the tree to save it as a Newick file.

    ### Tools

    The buttons at the right edge open and close the trace, the tree and
    the diagnostics, open the settings, and open this help. On a phone, the
    trace and the tree share a sheet at the bottom of the screen: tap a
    niche, or the sheet's grip, to raise it, and tap or drag the grip to
    lower it. The diagnostics, the settings and this help are in the ⋮
    menu.

    ### Saved settings

    The page can save its settings in this browser for your next visit: the
    chart view, the open tools, the tree's labels and transition speed, and
    the walker counts it measured on this GPU, so that it does not measure
    them again. It saves nothing until you agree; until then, settings last
    for the visit. The window of the chart search asks you to agree (the
    **Keep** button), and **Settings** has the same choice. **Settings**
    also shows each setting and lets you change or clear it. **Clear all
    saved data** returns the page to its first state.

    ### What the page needs

    A browser with WebGPU: Chrome or Edge, Firefox with `dom.webgpu.enabled`
    set to `true` in `about:config`, or Safari. The
    survey runs on your machine; nothing is sent anywhere.

<link rel="stylesheet" href="../app/widgets/trace/vendor/uPlot.min.css">
<div class="hifuku-app" id="app"></div>
<script type="importmap">
{"imports": {"@hifuku/exact/": "../app/lib/exact/", "@hifuku/phylo/": "../app/lib/phylo/"}}
</script>
<script type="module" src="../app/main.js"></script>
