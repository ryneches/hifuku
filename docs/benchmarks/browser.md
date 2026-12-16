---
hide:
  - toc
---

# Benchmark your browser

This page measures how your browser and its GPU run Hifuku, and writes the
result in the record format of `scripts/bench.py`, so that a phone, a tablet
or a laptop can be compared with the machines on the
[summary](summary.md) and [tested platforms](platforms.md) pages. It runs
three parts:

1. **Device profile**: what your GPU does where the WGSL specification
   leaves it a choice (the rounding mode, whether `fma` rounds once, whether
   tiny values are flushed to zero), how it meets the accuracy rules the
   specification fixes, and which float-float arithmetic it supports. The
   probes are the ones `python scripts/bench.py profile` runs.
2. **Calibration**: the copy bandwidth, the float32 fma throughput and the
   cost of one submission, with the kernels and sizes of `bench.py`'s
   `small` preset. Some browsers take long to report that the GPU has
   finished (Firefox about 0.1 s), so the page times an empty submission
   first, and runs each bandwidth and throughput submission for at least
   ten times that long.
3. **App survey**: the survey that [the app](../app.md) runs on gene B
   of the synthetic example, timed after one warm-up. `bench.py`'s
   `app_survey` workload times the same survey natively.

The app's survey is small: phones run it very quickly, with no visible effect
on other GPU work such as the interface's animation, and it is far too short
to warm a phone enough to slow it. A much larger problem could; the form
records whether the device was charging, for that case.

## Recorded information

Browsers hide much about the machine on purpose, so that a page cannot
recognize a visitor. The page reads what a browser does give: the client
hints of Chromium browsers (which name an Android phone's model), the
WebGPU adapter's vendor and architecture, WebGL's renderer, the number of
CPU cores, and the screen size. It does not ask for any permission except,
if you leave the box ticked, to keep the screen on during the run. Please
fill in the device and the GPU where the browser does not; a record is
useful only if it says what ran.

The records never hold a host name, and nothing leaves your browser unless
you send it. In Chrome, the flag
`chrome://flags/#enable-webgpu-developer-features` makes WebGPU report the
GPU and its driver in full; turn it on if you want the record to name them.

## Submitting runs

When the run ends, press **Submit on GitHub**. It copies the results, a
few kilobytes of JSON, and opens a [benchmark issue](https://github.com/ryneches/hifuku/issues/new?template=benchmark.yml) with the device
and the browser filled in; paste the results into its Records field and
submit. **Download records** saves the same results as a `.json` file, which
can be attached to the issue instead. A maintainer adds the run with
`python scripts/bench.py import <issue number>` and
`python scripts/bench_report.py`. On a phone, the link may open in the
GitHub app, which shows a plain issue in place of the form; paste the
results there all the same, since they hold everything the form asks for.

<div class="hifuku-app hifuku-bench" id="bench"></div>
<script type="importmap">
{"imports": {"@hifuku/exact/": "../../app/lib/exact/", "@hifuku/phylo/": "../../app/lib/phylo/"}}
</script>
<script type="module" src="../../app/bench.js"></script>
