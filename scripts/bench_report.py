"""Build the benchmark summary page from the recorded runs.

Reads every run in ``docs/benchmarks/runs/`` and writes
``docs/benchmarks/summary.md`` and its figures in ``docs/benchmarks/figures/``,
and ``docs/benchmarks/platforms.md``, which lists the platforms the runs come
from and what each device does where WGSL leaves it a choice.
Run it after adding a run::

    python scripts/bench_report.py

The page is generated, so it is never edited by hand.  A test compares the
committed page with what the recorded runs give, so a run added without
running this script fails the test suite.

Each value is the median of a run's timed repeats.  A machine is named by its
hardware, never by its host name.  Runs of different sizes measure different
work, so each table keeps the size as a column and each comparison stays
within one size.  The script runs outside the documentation build, so it works
with any site generator.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import polars as pl

ROOT =Path(__file__).resolve().parents[1]
RUNS = ROOT / "docs" / "benchmarks" / "runs"
OUT = ROOT / "docs" / "benchmarks"

#: The figures the page shows, by file stem in ``figures/``.
FIGURES = ["survey-rates", "survey-against-bandwidth"]

_ENGINE = {"cpu": "CPU", "cuda": "CUDA", "wgsl": "WGSL"}
_SIZES = ("smoke", "small", "medium", "large")


@functools.cache
def _bench():
    """The loader of ``scripts/bench.py``, which this script shares."""
    spec = importlib.util.spec_from_file_location(
        "hifuku_bench_for_report", Path(__file__).with_name("bench.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_runs(folder: Path) -> pl.DataFrame:
    """Every value of every run in ``folder``, with the run's file name and a
    machine label."""
    load = _bench().load
    parts = [load([path]).with_columns(pl.lit(path.name).alias("file"))
             for path in _bench().run_files(folder)]
    table = pl.concat(parts, how="diagonal_relaxed")
    return table.with_columns(
        pl.struct(pl.all()).map_elements(_machine_label, return_dtype=pl.String)
        .alias("machine"))


def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\((R|TM)\)", "", name)).strip()


def _machine_label(row: dict) -> str:
    """The GPU's name, or the CPU's on a machine with no GPU engine.

    A browser often hides the adapter's name, so a browser run falls back to
    the GPU its runner entered, the WebGL renderer, or the adapter's vendor
    and architecture."""
    vendor = " ".join(filter(None, (row.get("machine_adapter_vendor"),
                                    row.get("machine_adapter_architecture"))))
    for name in (row.get("machine_adapter_device"), row.get("machine_cuda_name"),
                 row.get("machine_user_gpu"), row.get("machine_adapter_renderer"),
                 vendor if row.get("machine_runtime") == "browser" else None,
                 row.get("machine_cpu")):
        if name:
            label = _clean(name)
            if row.get("machine_runtime") == "browser":
                label += f" in {row.get('machine_browser_name') or 'a browser'}"
            return label
    return "unknown machine"


def _os(name: str) -> str:
    if "-" not in name:           # a browser record names the OS as it is
        return name.strip()
    parts = name.split("-")
    arch = next((p for p in parts if p in ("x86_64", "aarch64", "arm64", "AMD64")), "")
    system = {"macOS": "macOS", "Linux": "Linux", "Windows": "Windows"}.get(
        parts[0], parts[0])
    version = parts[1] if len(parts) > 1 else ""
    return f"{system} {version} ({arch})" if arch else f"{system} {version}"


def _sig(x: float | None, digits: int = 3) -> str:
    if x is None:
        return ""
    return f"{x:.{digits}g}" if abs(x) < 10 ** digits else f"{x:,.0f}"


def _median(table, workload, metric, value_name):
    return (table.filter((pl.col("workload") == workload) & (pl.col("metric") == metric))
            .group_by("machine", "params_size", "engine")
            .agg(pl.col("value").median().alias(value_name)))


def _size_order(col="size"):
    return pl.col(col).replace_strict(
        {s: i for i, s in enumerate(_SIZES)}, default=len(_SIZES))


def runs_table(table: pl.DataFrame) -> pl.DataFrame:
    """One row per run: the machine, its GPU engines, the size and the commit."""
    rows = []
    for (file,), part in table.group_by(["file"], maintain_order=True):
        first = part.row(0, named=True)
        engines = []
        for engine in ("cuda", "wgsl"):
            if engine in set(part["engine"]):
                backend = first.get("machine_adapter_backend")
                engines.append("WGSL on " + backend if engine == "wgsl" and backend
                               else _ENGINE[engine])
        memory = first.get("machine_memory_bytes")
        rows.append({
            "machine": first["machine"], "gpu_engines": "; ".join(engines) or "none",
            "size": first["params_size"], "cpu": _clean(first["machine_cpu"] or ""),
            "cores": first["machine_cpus"],
            "memory": f"{memory / 2**30:.0f} GiB" if memory else "",
            "os": _os(first["machine_os"] or ""),
            "python": first.get("machine_python") or first.get("machine_browser_name") or "",
            "commit": (first["machine_commit"] or "")[:7], "file": file})
    return (pl.DataFrame(rows).with_columns(_size_order().alias("_order"))
            .sort("_order", "machine").drop("_order"))


def calibration(table: pl.DataFrame) -> pl.DataFrame:
    """Copy bandwidth, fma throughput and the cost of one submission, per
    machine, size and GPU engine."""
    bandwidth = _median(table, "copy_bandwidth", "bandwidth", "bandwidth_gbs")
    fma = _median(table, "fma_throughput", "fma_throughput", "fma_gflops")
    submission = _median(table, "submission", "seconds", "submission_s")
    keys = ["machine", "params_size", "engine"]
    out = bandwidth.join(fma, on=keys, how="full", coalesce=True).join(
        submission, on=keys, how="full", coalesce=True)
    return (out.rename({"params_size": "size"})
            .with_columns(_size_order().alias("_order"))
            .sort("_order", "machine", "engine").drop("_order"))


#: The survey figures of a run, by metric.  The illumination rate and the
#: setup time are recorded since the driver times the phases of a survey;
#: an older run has only the whole-survey time, setup included.
_SURVEY_METRICS = ("seconds_per_variation", "illumination_seconds_per_variation",
                   "setup_seconds")


def survey_rates(table: pl.DataFrame) -> pl.DataFrame:
    """The surveys of each engine: the time per variation of the illumination,
    the setup time, the time per variation of the whole survey, and the gain
    of each time per variation over the CPU engine of the same machine, at the
    same size, on the same dataset."""
    keys = ["machine", "params_size", "params_dataset", "engine"]
    parts = []
    for metric in _SURVEY_METRICS:
        rows = table.filter((pl.col("workload") == "survey") & (pl.col("metric") == metric))
        parts.append(rows.group_by(*keys).agg(pl.col("value").median().alias(metric))
                     if rows.height else None)
    rates = parts[0]
    if rates is None:
        return pl.DataFrame(schema={"machine": pl.String, "size": pl.String,
                                    "dataset": pl.String, "engine": pl.String,
                                    **{m: pl.Float64 for m in _SURVEY_METRICS},
                                    "gain_over_cpu": pl.Float64,
                                    "illumination_gain_over_cpu": pl.Float64})
    for part, metric in zip(parts[1:], _SURVEY_METRICS[1:]):
        rates = (rates.with_columns(pl.lit(None, dtype=pl.Float64).alias(metric)) if part is None
                 else rates.join(part, on=keys, how="left"))
    rates = rates.rename({"params_size": "size", "params_dataset": "dataset"})
    cpu = (rates.filter(pl.col("engine") == "cpu")
           .select("machine", "size", "dataset",
                   pl.col("seconds_per_variation").alias("_cpu"),
                   pl.col("illumination_seconds_per_variation").alias("_cpu_illumination")))
    return (rates.join(cpu, on=["machine", "size", "dataset"], how="left")
            .with_columns(
                (pl.col("_cpu") / pl.col("seconds_per_variation")).alias("gain_over_cpu"),
                (pl.col("_cpu_illumination") / pl.col("illumination_seconds_per_variation"))
                .alias("illumination_gain_over_cpu"))
            .drop("_cpu", "_cpu_illumination")
            .with_columns(_size_order().alias("_order"))
            .sort("_order", "dataset", "machine", "engine").drop("_order"))


def app_survey(table: pl.DataFrame) -> pl.DataFrame:
    """The app's survey on each machine: the time per variation of the whole
    survey and of its illumination, the setup time and the niches filled, by
    walker count.  The survey runs at the device's own limits, so a device
    that holds fewer walkers runs a different survey; its rows are apart.
    Runs recorded before the walker count was recorded have none."""
    rows = table.filter(pl.col("workload") == "app_survey")
    if not rows.height:
        return pl.DataFrame(schema={"machine": pl.String, "runtime": pl.String,
                                    "walkers": pl.Int64,
                                    **{m: pl.Float64 for m in (*_SURVEY_METRICS, "niches")}})
    runtime = (pl.when(pl.col("machine_runtime") == "browser")
               .then(pl.lit("browser")).otherwise(pl.lit("native")).alias("runtime")
               if "machine_runtime" in rows.columns else pl.lit("native").alias("runtime"))
    walkers = (pl.col("params_walkers").cast(pl.Int64) if "params_walkers" in rows.columns
               else pl.lit(None, dtype=pl.Int64)).alias("walkers")
    rows = rows.with_columns(runtime, walkers)
    out = (rows.group_by("machine", "runtime", "walkers", "metric")
           .agg(pl.col("value").median())
           .pivot(on="metric", index=["machine", "runtime", "walkers"], values="value"))
    for m in (*_SURVEY_METRICS, "niches"):
        if m not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(m))
    return out.sort("illumination_seconds_per_variation", "machine")


def _markdown(header: list, rows: list) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render(table: pl.DataFrame, figures: list) -> str:
    """The Markdown of the summary page."""
    runs = runs_table(table)
    cal = calibration(table)
    rates = survey_rates(table)
    app = app_survey(table)
    out = [
        "# Benchmark summary",
        "",
        "`scripts/bench_report.py` builds this page from the runs in "
        "`docs/benchmarks/runs/`, so do not edit it by hand. To add a run, copy "
        "its file into that folder and run `python scripts/bench_report.py`. "
        "Each value is the median of the timed repeats of one run. Runs of "
        "different sizes measure different work, so compare values only within "
        "one size. [Benchmarks](index.md) describes the workloads and the "
        "records.",
        "",
        "## Recorded runs",
        "",
        _markdown(["Machine", "GPU engines", "Size", "CPU", "Cores", "Memory", "OS",
                   "Python", "Commit", "Run"],
                  [[r["machine"], r["gpu_engines"], r["size"], r["cpu"], r["cores"],
                    r["memory"], r["os"], r["python"], f"`{r['commit']}`",
                    f"[`{r['file']}`](runs/{r['file']})"]
                   for r in runs.iter_rows(named=True)]),
        "",
        "## Device calibration",
        "",
        "Copy bandwidth and float32 fma throughput are measured with as many "
        "dispatches in one submission as take the calibration target time. One "
        "submission is the time of a submission that does nothing.",
        "",
        _markdown(["Machine", "Size", "Engine", "Copy bandwidth (GB/s)",
                   "fma throughput (GFLOP/s)", "One submission (ms)"],
                  [[r["machine"], r["size"], _ENGINE[r["engine"]],
                    _sig(r["bandwidth_gbs"]), _sig(r["fma_gflops"]),
                    _sig(r["submission_s"] * 1e3 if r["submission_s"] is not None
                         else None)]
                   for r in cal.iter_rows(named=True)]),
        "",
        "## Survey speed",
        "",
        "A survey has a setup (the engine's preparation and the log-likelihood "
        "of each walker's start tree), an illumination (the checkpoints) and a "
        "finish. The illumination is the work that grows with the survey, so its "
        "time per variation is the rate of a long survey. The setup is a fixed "
        "cost, which dominates a short survey such as these. The whole survey is "
        "the time of the call divided by its variations, setup included. Each "
        "gain is how many times faster an engine is than the CPU engine of the "
        "same machine, at the same size, on the same dataset. The random dataset "
        "has the taxa and sites of the size; the synthetic dataset is the "
        "eight-taxon genes of the study `synthetic-2d`. Runs recorded before the "
        "driver timed the phases of a survey have the whole-survey time only: "
        "their illumination and setup are not measured.",
        "",
        _markdown(["Machine", "Size", "Dataset", "Engine",
                   "Illumination per variation (ms)", "Gain (illumination)",
                   "Setup (s)", "Whole survey per variation (ms)", "Gain (whole survey)"],
                  [[r["machine"], r["size"], r["dataset"], _ENGINE[r["engine"]],
                    _sig(r["illumination_seconds_per_variation"] * 1e3)
                    if r["illumination_seconds_per_variation"] is not None else "not measured",
                    _sig(r["illumination_gain_over_cpu"]),
                    _sig(r["setup_seconds"]) if r["setup_seconds"] is not None else "not measured",
                    _sig(r["seconds_per_variation"] * 1e3),
                    _sig(r["gain_over_cpu"])]
                   for r in rates.iter_rows(named=True)]),
    ]
    if app.height:
        out += [
            "",
            "## App survey",
            "",
            "The survey that [the app](../app.md) runs, gene B of the synthetic "
            "example, timed natively by `bench.py`'s `app_survey` workload and in "
            "a browser by the [browser benchmark](browser.md). It runs with the "
            "walker count that the device's walker probe chooses, at most 512: the "
            "smallest count within 90% of the best throughput the device holds. "
            "Rows with the same walker count are the same survey, so they compare "
            "phones, browsers and native runs directly; a device that chooses "
            "another count runs a different survey, and its row stands apart. Runs "
            "that did not record the walker count leave it blank. In a browser, the "
            "illumination is the time of the survey after its setup.",
            "",
            _markdown(["Machine", "Runtime", "Walkers", "Illumination per variation (µs)",
                       "Setup (s)", "Whole survey per variation (µs)", "Niches"],
                      [[r["machine"], r["runtime"],
                        "" if r["walkers"] is None else str(r["walkers"]),
                        _sig(r["illumination_seconds_per_variation"] * 1e6)
                        if r["illumination_seconds_per_variation"] is not None else "",
                        _sig(r["setup_seconds"]),
                        _sig(r["seconds_per_variation"] * 1e6)
                        if r["seconds_per_variation"] is not None else "",
                        _sig(r["niches"])]
                       for r in app.iter_rows(named=True)]),
        ]
    captions = {
        "survey-rates": "Time per variation of the illumination of surveys of the "
                        "random dataset, by machine and engine, on a logarithmic "
                        "scale. A hatched bar is the whole survey, setup included, "
                        "for a run that did not time the phases of its surveys.",
        "survey-against-bandwidth": "Time per variation of the illumination of WGSL "
                                    "surveys of the random dataset against the copy "
                                    "bandwidth of the same device, by size. A hollow "
                                    "mark is the whole survey, setup included.",
    }
    if figures:
        out += ["", "## Figures", ""]
        for name in figures:
            out += [f"![{captions[name]}](figures/{name}.svg)", "",
                    f"*{captions[name]}* [PDF](figures/{name}.pdf)", ""]
        out.pop()
    return "\n".join(out) + "\n"


def draw(table: pl.DataFrame, folder: Path) -> None:
    """Write the figures of the page as PNG and PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    # Plain numbers on a logarithmic axis, which read faster than powers of
    # ten.  A minor tick is labeled only at 2 and 5 of each decade.
    def plain(x, _pos):
        lead = x / 10 ** np.floor(np.log10(x)) if x > 0 else 0
        return f"{x:g}" if np.isclose(lead, (1, 2, 5)).any() else ""
    _plain = FuncFormatter(plain)

    folder.mkdir(parents=True, exist_ok=True)
    # Colors of the site's Material theme: teal (its primary color), blue and
    # blue grey.
    colors = {"cpu": "#78909c", "cuda": "#1e88e5", "wgsl": "#009688"}
    # The page shows SVG, which stays sharp at any screen density, and links the
    # PDF.  A fixed salt and no dates make a figure of the same data the same file.
    plt.rcParams["svg.hashsalt"] = "hifuku-bench"
    meta = {"pdf": {"CreationDate": None, "Producer": None},
            "svg": {"Date": None}}

    def save(fig, name):
        for ext in ("svg", "pdf"):
            fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight",
                        metadata=meta[ext])
        plt.close(fig)

    # The illumination rate where a run measured it; else the whole survey,
    # setup included, drawn apart so the two are not read as one quantity.
    rates = (survey_rates(table).filter(pl.col("dataset") == "random")
             .with_columns(
                 pl.col("illumination_seconds_per_variation").is_null().alias("whole"),
                 pl.coalesce("illumination_seconds_per_variation", "seconds_per_variation")
                 .alias("shown")))
    groups = rates.select("machine", "size").unique(maintain_order=True)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(rates) + 1.2))
    y, ticks, labels = 0, [], []
    for machine, size in groups.iter_rows():
        part = rates.filter((pl.col("machine") == machine) & (pl.col("size") == size))
        start = y
        for r in part.iter_rows(named=True):
            ax.barh(y, r["shown"] * 1e3, color=colors[r["engine"]],
                    hatch="///" if r["whole"] else None, edgecolor="white",
                    alpha=0.55 if r["whole"] else 1.0)
            y += 1
        ticks.append((start + y - 1) / 2)
        # A long device name wraps, so it does not narrow the plot.
        labels.append(f"{textwrap.fill(machine, 26)}\n({size})")
        y += 0.6
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(_plain)
    ax.set_xlabel("time per variation (ms)")
    present = [e for e in ("cpu", "cuda", "wgsl") if e in set(rates["engine"])]
    handles = [Patch(color=colors[e]) for e in present]
    names = [_ENGINE[e] for e in present]
    if rates["whole"].any():
        handles.append(Patch(facecolor="#bbbbbb", hatch="///", edgecolor="white"))
        names.append("whole survey, setup included")
    ax.legend(handles, names, frameon=False, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=min(len(names), 3))
    fig.tight_layout()
    save(fig, "survey-rates")

    wgsl = (rates.filter(pl.col("engine") == "wgsl")
            .join(calibration(table).filter(pl.col("engine") == "wgsl")
                  .select("machine", "size", "bandwidth_gbs"),
                  on=["machine", "size"], how="inner"))
    fig, ax = plt.subplots(figsize=(6, 4))
    markers = {"smoke": "v", "small": "o", "medium": "s", "large": "D"}
    points = []
    for size in _SIZES:
        part = wgsl.filter(pl.col("size") == size)
        if part.height == 0:
            continue
        for whole in (False, True):
            dots = part.filter(pl.col("whole") == whole)
            if dots.height == 0:
                continue
            ax.scatter(dots["bandwidth_gbs"], dots["shown"] * 1e3, marker=markers[size], s=50,
                       facecolors="none" if whole else colors["wgsl"],
                       edgecolors=colors["wgsl"],
                       label=f"{size}, whole survey" if whole else size)
        points += [(r["machine"], r["bandwidth_gbs"], r["shown"] * 1e3)
                   for r in part.iter_rows(named=True)]
    ax.set_xscale("log")
    ax.set_yscale("log")
    # Room inside the axes for the labels of the points nearest the edges.
    ax.margins(x=0.25, y=0.2)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(_plain)
        axis.set_minor_formatter(_plain)
    ax.set_xlabel("copy bandwidth (GB/s)")
    ax.set_ylabel("time per variation (ms)")
    ax.legend(title="size", frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    _label_points(fig, ax, points)
    save(fig, "survey-against-bandwidth")


def _label_points(fig, ax, points, fontsize=7):
    """Name each point beside it, inside the axes, clear of the other labels.

    ``points`` holds (text, x, y) in data coordinates.  Each label takes the
    first of eight positions around its point whose box lies inside the axes
    and overlaps no label placed before it and no point.  A label that fits
    nowhere takes the first position.
    """
    from matplotlib.transforms import Bbox
    # Offsets in points, with the alignment that puts the text on that side.
    spots = [((6, 3), "left", "bottom"), ((6, -3), "left", "top"),
             ((-6, 3), "right", "bottom"), ((-6, -3), "right", "top"),
             ((0, 8), "center", "bottom"), ((0, -8), "center", "top"),
             ((8, 0), "left", "center"), ((-8, 0), "right", "center")]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    pad = 6 * fig.dpi / 72
    marks = [Bbox.from_bounds(*(ax.transData.transform((x, y)) - pad), 2 * pad, 2 * pad)
             for _t, x, y in points]
    placed = []
    for text, x, y in points:
        label = None
        for offset, ha, va in spots:
            if label is not None:
                label.remove()
            label = ax.annotate(textwrap.fill(text, 22), (x, y), xytext=offset,
                                textcoords="offset points", ha=ha, va=va,
                                fontsize=fontsize)
            box = label.get_window_extent(renderer)
            inside = (box.x0 >= frame.x0 and box.x1 <= frame.x1
                      and box.y0 >= frame.y0 and box.y1 <= frame.y1)
            if inside and not any(box.overlaps(b) for b in placed + marks):
                break
        else:
            label.remove()
            offset, ha, va = spots[0]
            label = ax.annotate(textwrap.fill(text, 22), (x, y), xytext=offset,
                                textcoords="offset points", ha=ha, va=va,
                                fontsize=fontsize)
        placed.append(label.get_window_extent(renderer))


# -- the platforms page -------------------------------------------------------

#: The rule probes whose worst error the platforms page shows: the functions
#: with an error bound, where devices differ.  The others are exact or
#: correctly rounded, and the page shows only whether every rule was met.
_BOUNDED = ("divide", "exp", "log", "cos", "inverse_sqrt", "sqrt")

PLATFORMS_INTRO = """\
# Tested platforms

`scripts/bench_report.py` builds this page from the runs in
`docs/benchmarks/runs/`, so do not edit it by hand. Each run records the
profile of its WebGPU device (`hifuku.wgsl.profile`): what the device does
where the WGSL specification leaves it a choice, how it meets the accuracy
rules the specification fixes, and which float-float variants it supports.
`python scripts/bench.py profile` prints the profile of the machine it runs
on, and the [browser benchmark](browser.md) records the same profile for a
browser and its GPU. A run made before the profile was recorded shows
"not recorded".
"""

PLATFORMS_GLOSSARY = """\
## Columns

- **Rounding**: the rounding mode of f32 addition. WGSL does not specify one
  (section 15.7.2), and every float-float variant needs `nearest-even` or
  `nearest-away`.
- **fma**: whether `fma(x, y, z)` rounds once. WGSL lets it round twice
  ("Inherited from x * y + z"), and a compiler may fuse in one kernel and not
  in another, so the profile tries three settings: the expression written
  out, inside a function as the `fma` TwoProduct has it, and with the
  product's rounding read from memory, where the compiler cannot cancel it.
  `mixed` means the settings disagree. Production uses the `fma`
  TwoProduct only where `hifuku.wgsl.device.fused_fma` finds fusion and the
  self-test passes; the Variant column shows the outcome.
- **Subnormals**: whether subnormal values survive a load, an addition, a
  multiplication and `ldexp`. WGSL lets a device flush them to zero.
  `mixed` means some survive and some do not.
- **Reassociation**: whether the compiler regrouped `(x + y) - x` as `y` in
  FastTwoSum written without the float-float library's opaque zero.
  WGSL allows it (section 15.7.5); the library's TwoSum forms are immune.
- **Rules**: whether every accuracy rule of the profile held, and the worst
  error of each function with an error bound, as a fraction of what the
  specification allows. A value above 1 is outside the specification.
- **Variant**: the float-float variant that production chooses.

## Possible differences on untested platforms

The profile records each of these rather than assuming it, because the
specification allows each to differ, and the devices tested so far are few.

- **Rounding mode.** The GPUs tested so far round f32 addition and
  multiplication to nearest, ties to even. A device that rounds another way
  cannot run the float-float arithmetic, and is refused.
- **fma fusion.** Hardware with a fused multiply-add may still return an
  unfused result when the compiler splits `fma` or cancels its terms. Metal
  compiles with fast math unless the WebGPU implementation turns it off, and
  Direct3D's HLSL `mad` may be fused or not, so Apple and Windows platforms
  can differ from Linux on the same GPU family.
- **Subnormal values.** Whether f32 subnormal values are kept depends on the
  driver's floating-point controls (for Vulkan, `shaderDenormPreserveFloat32`
  and `shaderDenormFlushToZeroFloat32`), so it can differ between drivers for
  one GPU, and between a load and an arithmetic result on one driver. Mobile
  GPUs may flush where desktop GPUs keep them.
- **Reassociation and contraction.** Shader compilers that optimize
  floating-point expressions aggressively, such as Metal's with fast math or
  a mobile driver's, may regroup more than the compilers tested here.
- **Accuracy of built-in functions.** `exp`, `log`, `cos`, `inverseSqrt` and
  division are approximations whose error differs between vendors, and
  software adapters (SwiftShader, WARP, llvmpipe) differ again.
- **Limits and features.** Phones and browsers often grant only the WebGPU
  default limits, and may lack `timestamp-query`, `shader-f16` or subgroups.
  Subgroup sizes differ by vendor, from 4 to 128.
- **Sustained speed.** Phones run the app's surveys very quickly, with no
  visible effect on other GPU work, and the surveys are too short to warm
  them. A problem much larger than these could slow a phone as it warms, so
  a long run of a large survey may not match a short one.
"""


def _first_records(folder: Path) -> list:
    """The file name and the first record of every run in ``folder``."""
    out = []
    bench = _bench()
    for path in bench.run_files(folder):
        records = bench.read_records(path)
        if records:
            out.append((path.name, records[0]))
    return out


def _platform_label(machine: dict) -> str:
    """The GPU's name, from the adapter, CUDA, the person who ran the browser
    benchmark, or the CPU, in that order."""
    adapter = machine.get("adapter") or {}
    user = machine.get("user") or {}
    for name in (adapter.get("device"), (machine.get("cuda") or {}).get("name"),
                 user.get("gpu"), adapter.get("renderer"),
                 " ".join(filter(None, (adapter.get("vendor"), adapter.get("architecture")))),
                 machine.get("cpu")):
        if name:
            return _clean(name)
    return "unknown machine"


def _runtime(machine: dict) -> str:
    browser = machine.get("browser") or {}
    if machine.get("runtime") == "browser":
        return f"{browser.get('name', 'browser')} {browser.get('version', '')}".strip()
    return f"wgpu {machine['wgpu']}" if machine.get("wgpu") else "Python"


def _cell(value) -> str:
    return "" if value is None else str(value).replace("|", "/")


def platform_rows(folder: Path) -> list:
    """One row per run: the platform, and its profile's summary."""
    rows = []
    for name, record in _first_records(folder):
        m = record["machine"]
        adapter = m.get("adapter") or {}
        profile = m.get("profile") if isinstance(m.get("profile"), dict) else None
        info = (profile or {}).get("info") or {}
        device = (m.get("user") or {}).get("device")
        row = {"platform": _platform_label(m) + (f" ({device})" if device else ""),
               "os": _os(m.get("os") or ""), "runtime": _runtime(m),
               "backend": adapter.get("backend") or info.get("backend_type") or "",
               "driver": adapter.get("description") or info.get("description") or "",
               "file": name}
        if profile is None or "error" in profile:
            row["profile"] = None
            row["reason"] = (profile or {}).get("error", "not recorded")
        else:
            row["profile"] = profile
        rows.append(row)
    return sorted(rows, key=lambda r: (r["platform"], r["file"]))


def render_platforms(folder: Path) -> str:
    """The Markdown of the platforms page."""
    rows = platform_rows(folder)
    features = []
    accuracy = []
    for r in rows:
        p = r["profile"]
        head = [r["platform"], r["os"], r["runtime"], r["backend"], _cell(r["driver"])]
        if p is None:
            features.append(head + [r["reason"]] + [""] * 6)
            continue
        b, s = p["behavior"], p["summary"]
        broken = [k for k, v in p["rules"].items() if v["violations"]]
        features.append(head + [
            b.get("rounding_add", ""), s.get("fma", ""), s.get("subnormals", ""),
            b.get("signed_zero", ""), b.get("reassociation", ""),
            "all met" if not broken else "outside: " + ", ".join(broken),
            p.get("chosen") or "none"])
        accuracy.append([r["platform"], r["runtime"]]
                        + [_sig(p["rules"].get(k, {}).get("worst"), 2) for k in _BOUNDED])
    out = [PLATFORMS_INTRO, "## Platforms", "",
           _markdown(["Platform", "OS", "Runtime", "Backend", "Driver", "Rounding", "fma",
                      "Subnormals", "Signed zero", "Reassociation", "Rules", "Variant"],
                     features), ""]
    if accuracy:
        out += ["## Accuracy of bounded functions", "",
                "The worst error of each function on the profile's inputs, as a "
                "fraction of what the specification allows.", "",
                _markdown(["Platform", "Runtime", *_BOUNDED], accuracy), ""]
    out += [PLATFORMS_GLOSSARY.rstrip(), ""]
    return "\n".join(out)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, default=RUNS,
                        help="the folder of recorded runs (default %(default)s)")
    parser.add_argument("--out", type=Path, default=OUT,
                        help="the folder for summary.md and figures/ "
                             "(default %(default)s)")
    args = parser.parse_args(argv)
    table = load_runs(args.runs)
    draw(table, args.out / "figures")
    (args.out / "summary.md").write_text(render(table, FIGURES))
    (args.out / "platforms.md").write_text(render_platforms(args.runs))
    print(f"wrote {args.out / 'summary.md'}, {args.out / 'platforms.md'} and "
          f"{len(FIGURES)} figures from {table['file'].n_unique()} runs")


if __name__ == "__main__":
    main()
