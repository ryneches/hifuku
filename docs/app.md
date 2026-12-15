---
hide:
  - navigation
  - toc
---

# Hifuku in your browser

!!! note hifuku-help "About this page"

    This page runs a Hifuku survey on your computer's GPU, through WebGPU.
    Choose an example dataset and a gene, then press Illuminate, and watch
    the elite archive fill on the chart. The same button stops the survey at
    its next checkpoint and resumes it; Restart begins it again. Hover over a
    niche to see how the best log-likelihood in it rose and the tree of its
    elite. Click a niche to keep it: its trace and tree then follow it as the
    survey runs, until you click it again, click an empty part of the chart,
    or press Escape. Drag the chart to pan it, and zoom with the wheel, a
    pinch, or the buttons in its corner; the fit button returns to the whole
    chart. When the tree changes, it moves to its new shape, and the
    branches that change glow for a moment; drag the tree to the right to
    make this faster, or to the left to make it slower. The trace has a
    playhead, like a video player: click a point to see the niche's tree
    at that checkpoint, or drag along the trace to move through its trees.
    The buttons beside the niche's name rewind to the first point, replay
    the changes from the playhead (or pause the replay), and fast-forward
    to the latest tree; while the playhead is on the last point, the tree
    follows the run.
    Double-click or double-tap the tree to save it as a Newick file. The
    buttons at the right edge open and close the tools:
    the trace, the tree, the diagnostics and this help. On a phone the
    trace and the tree share a sheet at the bottom of the screen: tap a
    niche, or the sheet's grip, to raise it, and tap or drag the grip to
    lower it. The diagnostics and this help are in the ⋮ menu.

    The page can save its settings in this browser for your next visit:
    the chart view, the open tools, the tree's labels and transition
    speed, and the walker counts it measured on this GPU, so that it does
    not measure them again. It asks before it saves anything; until you
    agree, settings last for the visit. The Settings tool (in the ⋮ menu on
    a phone) shows each saved setting and lets you change or clear it.
    Clear all saved data returns the page to its first state: it asks
    again on your next visit before it saves anything.

    The page needs a browser with WebGPU: recent Chrome, Edge or Safari. The
    survey runs on your machine; nothing is sent anywhere.

<link rel="stylesheet" href="../app/widgets/trace/vendor/uPlot.min.css">
<div class="hifuku-app" id="app"></div>
<script type="module" src="../app/main.js"></script>
