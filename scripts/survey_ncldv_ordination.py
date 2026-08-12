#!/usr/bin/env python
"""Survey the NCLDV markers for the ordination cloud and cache to HDF5.

Ten gene surveys across four anchor charts.  Each gene is surveyed on a good
anchor triangle, its own where it is a vertex, otherwise the nearby high-quality
triangle its NJ tree sits closest to.  ``primase`` is kept on its best available
chart even though its tree lies far off that plane, as a deliberately hard case.

The run is idempotent at the file level: it skips when the cache already exists.
Delete the cache to re-survey.  Run this standalone; the ordination notebook loads
the cache with ``Survey.load``.

    python scripts/survey_ncldv_ordination.py
"""
import time
from pathlib import Path

from hifuku.survey_io import Survey, SurveyPlan, ChartSpec

_ROOT = Path(__file__).resolve().parents[1]
CORE = _ROOT / "notebooks" / "data" / "ncldv_markers" / "core"
OUT = CORE / "ncldv_ordination.h5"

MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]

CHARTS = [
    ChartSpec(anchors=("capsid-polinto", "tf2s", "vltf3"),
              genes=["capsid-polinto", "tf2s", "vltf3"]),
    ChartSpec(anchors=("capsid", "tf2s", "vltf3"),
              genes=["capsid", "rnapol1", "primase"]),      # rnapol1, primase off their anchors
    ChartSpec(anchors=("pATPase", "rnapol2", "tf2s"),
              genes=["pATPase", "rnapol2", "pATPase-polinto"]),   # pATPase-polinto off its anchors
    ChartSpec(anchors=("dnapol", "pATPase", "tf2s"),
              genes=["dnapol"]),
]

PARAMS = dict(model="lg", cell=0.03, n_iters=1_000_000, seed=0, w=0.5)


def main():
    if OUT.exists():
        print(f"{OUT} exists; nothing to do (delete it to re-survey).")
        return
    missing = [m for m in MARKERS if not (CORE / f"{m}.faa").exists()]
    if missing:
        raise SystemExit(f"missing core alignments: {missing}")

    plan = SurveyPlan(
        sequence_alignments={m: str(CORE / f"{m}.faa") for m in MARKERS},
        charts=CHARTS, **PARAMS,
    )
    n_surveys = sum(len(c.genes) for c in CHARTS)
    print(f"surveying {n_surveys} genes on {len(CHARTS)} charts "
          f"(model={PARAMS['model']}, cell={PARAMS['cell']}) ...")

    t0 = time.perf_counter()
    survey = Survey.run(plan, device="cuda")
    minutes = (time.perf_counter() - t0) / 60.0
    survey.save(OUT, device="cuda")

    print(f"done in {minutes:.1f} min -> {OUT}")
    for chart in survey.charts:
        for gene in chart.genes:
            arch = chart.archive(gene)
            print(f"  {gene:16s} on {'+'.join(chart.anchors):28s} "
                  f"niches={arch.n_filled:5d}  best logL={arch.best_logL():.0f}")


if __name__ == "__main__":
    main()
