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
    or press Escape. The buttons at the right edge open and close the tools:
    the trace, the tree, the diagnostics and this help. On a phone, tap a
    niche to open its trace and tree at the bottom of the screen; close them
    to clear the selection.

    The page needs a browser with WebGPU: recent Chrome, Edge or Safari. The
    survey runs on your machine; nothing is sent anywhere.

<link rel="stylesheet" href="../app/widgets/trace/vendor/uPlot.min.css">
<div class="hifuku-app" id="app"></div>
<script type="module" src="../app/main.js"></script>
