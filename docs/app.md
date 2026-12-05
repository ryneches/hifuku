---
hide:
  - navigation
  - toc
---

# Hifuku in your browser

This page runs a Hifuku survey on your computer's GPU, through WebGPU.
Choose an example dataset and a gene, then press Illuminate, and watch the
elite archive fill on the chart. Hover over a niche to see how the best
log-likelihood in it rose; click a niche to see its tree.

The page needs a browser with WebGPU: recent Chrome, Edge or Safari. The
survey runs on your machine; nothing is sent anywhere.

<link rel="stylesheet" href="../app/widgets/trace/vendor/uPlot.min.css">
<div class="hifuku-app" id="app"></div>
<script type="module" src="../app/main.js"></script>
