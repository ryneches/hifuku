---
hide:
  - navigation
  - toc
---

# Hifuku in your browser

This page runs a Hifuku survey on your computer's GPU, through WebGPU.
Choose an example dataset and a gene, then press Illuminate, and watch the
elite archive fill on the chart. The same button stops the survey at its
next checkpoint and resumes it; Restart begins it again. Hover over a niche
to see how the best log-likelihood in it rose; click a niche to see its
tree. On a phone, tap a niche to open its trace and tree at the bottom of
the screen.

The page needs a browser with WebGPU: recent Chrome, Edge or Safari. The
survey runs on your machine; nothing is sent anywhere.

<link rel="stylesheet" href="../app/widgets/trace/vendor/uPlot.min.css">
<div class="hifuku-app" id="app"></div>
<script type="module" src="../app/main.js"></script>
