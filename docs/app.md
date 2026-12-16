---
hide:
  - navigation
  - toc
---

# Hifuku in your browser

!!! note hifuku-welcome "Welcome to Hifuku"

    Hifuku searches for trees with high likelihood for a multiple sequence
    alignment, and maps where it finds them in a 2D chart.

    1. Choose an example and a gene.
    2. Press **Illuminate**.
    3. Click a colored cell on the chart to see its tree.

    For more, open **Help**.

!!! note hifuku-help "Help"

    ### Run a survey

    Choose an example dataset and a gene, then press **Illuminate**. The
    chart fills as the survey finds trees. The same button stops the survey
    at its next checkpoint, and resumes it. **Restart** begins it again.
    **Download JSON** saves the survey.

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

    ### The trace

    The trace shows how the niche's best log-likelihood rose. Its playhead
    works like a video player's: click a point to see the niche's tree at
    that checkpoint, or drag along the trace to move through its trees. The
    buttons beside the niche's name rewind to the first point, replay the
    changes from the playhead (or pause the replay), and fast-forward to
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
    for the visit. **Settings** shows each setting and lets you change or
    clear it. **Clear all saved data** returns the page to its first state.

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
