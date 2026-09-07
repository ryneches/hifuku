#!/usr/bin/env python
"""Survey the NCLDV markers for the ordination cloud and cache to HDF5.

The chart set comes from ``notebooks/chart-selection.py``, section 2
(``consolidated_charts``): the fewest high-quality anchor triangles whose
vertices cover every gene.  Each gene is surveyed on the chart it fits best.
``primase`` anchors no good triangle, so it rides its best-fitting chart as the
off-plane hard case.

One framework holds all four charts, and each chart is surveyed by its own
batch.  The four runs are then merged into the cached file.  Surveying each
chart separately is how the work would be split across machines, and merging
them back is the step that check that they share a coordinate system, so the
cached file is a worked example of both rather than only a cloud.

The run is idempotent at the file level: it skips when the cache already exists.
Delete the cache to re-survey.  Run this standalone; the ordination notebook
loads the cache with ``Survey.load``.

    python scripts/survey_ncldv_ordination.py
"""
import tempfile
import time
from pathlib import Path

import polars as pl

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.merge import duplicate_report, merge
from hifuku.survey_io import Survey

_ROOT = Path(__file__).resolve().parents[1]
CORE = _ROOT / "notebooks" / "data" / "ncldv_markers" / "core"
OUT = CORE / "ncldv_ordination.h5"

MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]

#: Each chart as its three anchors and the genes surveyed on it.  A gene need
#: not anchor the chart it is surveyed on: ``primase`` anchors nothing.
CHARTS = [
    (("capsid-polinto", "tf2s", "vltf3"),
     ["capsid-polinto", "primase", "tf2s", "vltf3"]),
    (("dnapol", "pATPase", "rnapol2"),
     ["dnapol", "pATPase", "rnapol2"]),
    (("capsid", "pATPase-polinto", "vltf3"),
     ["capsid", "pATPase-polinto"]),
    (("capsid-polinto", "rnapol1", "vltf3"),
     ["rnapol1"]),
]

MODEL = "lg"
METRIC_W = 0.5
# Every value that controls a survey, in one mapping.  A field the mapping does
# not name keeps the default the backend and constants.py supply.
PARAMS = dict(cell=0.02, n_iters=2_500_000, seed=0)

DESCRIPTION = (
    "Ten nucleocytoplasmic large DNA virus marker genes over the 49 taxa they "
    "share, each surveyed on an automatically selected anchor chart. "
    "Alignments from Guglielmini et al. 2019, PNAS 116:19585, "
    "doi:10.1073/pnas.1912006116. LG substitution model, tree metric weight "
    "0.5, niche side 0.02 in barycentric units.")


def main():
    if OUT.exists():
        print(f"{OUT} exists; nothing to do (delete it to re-survey).")
        return
    missing = [m for m in MARKERS if not (CORE / f"{m}.faa").exists()]
    if missing:
        raise SystemExit(f"missing core alignments: {missing}")

    spec = FrameworkSpec(
        alignments={m: str(CORE / f"{m}.faa") for m in MARKERS},
        charts=[anchors for anchors, _genes in CHARTS],
        model=MODEL, w=METRIC_W)

    print(f"building the framework: {len(MARKERS)} alignments, "
          f"{len(CHARTS)} charts ...", flush=True)
    t0 = time.perf_counter()
    framework = Framework.build(spec)
    print(f"  framework {framework.digest()[:12]}, {framework.n_taxa} taxa, "
          f"built in {framework.wall_seconds:.1f} s", flush=True)
    for chart in framework.charts:
        print(f"    {chart.label}", flush=True)

    n_surveys = sum(len(genes) for _anchors, genes in CHARTS)
    print(f"surveying {n_surveys} genes over {len(CHARTS)} batches "
          f"(model={MODEL}, cell={PARAMS['cell']}, "
          f"n_iters={PARAMS['n_iters']:,}) ...", flush=True)

    with tempfile.TemporaryDirectory() as scratch:
        parts = []
        for i, (_anchors, genes) in enumerate(CHARTS):
            label = framework.charts[i].label
            print(f"[{i + 1}/{len(CHARTS)}] {label}: {', '.join(genes)}",
                  flush=True)
            batch = Batch(framework=spec, label=label,
                          work=[WorkSpec(chart=i, genes=genes)],
                          params=PARAMS, gpu_params={})
            started = time.perf_counter()
            survey = Survey.run(batch, framework, device="cuda", monitor=None)
            part = Path(scratch) / f"chart{i}.h5"
            survey.save(part, device="cuda")
            parts.append(part)
            for _run, rec in survey.records():
                print(f"    {rec.gene:16s} niches={rec.archive.n_filled:5d}  "
                      f"best logL={rec.archive.best_logL():.0f}", flush=True)
            print(f"    batch done in "
                  f"{(time.perf_counter() - started) / 60.0:.1f} min",
                  flush=True)

        print(f"merging {len(parts)} runs into {OUT} ...", flush=True)
        merge(parts, OUT, label="ncldv-ordination", description=DESCRIPTION)

    minutes = (time.perf_counter() - t0) / 60.0
    survey = Survey.load(OUT)
    print(f"done in {minutes:.1f} min -> {OUT}", flush=True)
    print(f"  {len(survey.runs)} runs, {survey.index().height} surveys, "
          f"{len(survey.points())} elites", flush=True)
    print()
    # The run label is the chart label here, since each batch surveys one
    # chart, so listing both would say the same thing twice.
    with pl.Config(tbl_rows=-1, fmt_str_lengths=40, tbl_width_chars=120):
        print(survey.index().select(
            ["chart_label", "gene", "n_filled", "best_logL", "cell"]))
    print()
    print(duplicate_report(survey.index()))


if __name__ == "__main__":
    main()
