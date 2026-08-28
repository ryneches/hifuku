#!/usr/bin/env python
"""Survey the NCLDV markers for the ordination cloud and cache to HDF5.

The chart set comes from ``notebooks/chart-selection.py``, section 2
(``consolidated_charts``): the fewest high-quality anchor triangles whose
vertices cover every gene.  Each gene is surveyed on the chart it fits best.
``primase`` anchors no good triangle, so it rides its best-fitting chart as the
off-plane hard case.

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
              genes=["capsid-polinto", "primase", "tf2s", "vltf3"]),  # primase off-plane
    ChartSpec(anchors=("dnapol", "pATPase", "rnapol2"),
              genes=["dnapol", "pATPase", "rnapol2"]),
    ChartSpec(anchors=("capsid", "pATPase-polinto", "vltf3"),
              genes=["capsid", "pATPase-polinto"]),
    ChartSpec(anchors=("capsid-polinto", "rnapol1", "vltf3"),
              genes=["rnapol1"]),
]

MODEL = "lg"
METRIC_W = 0.5
# Every value that controls the survey, in one mapping.  A field the mapping
# does not name keeps the default the backend and constants.py supply.
PARAMS = dict(cell=0.02, n_iters=2_500_000, seed=0)


def main():
    if OUT.exists():
        print(f"{OUT} exists; nothing to do (delete it to re-survey).")
        return
    missing = [m for m in MARKERS if not (CORE / f"{m}.faa").exists()]
    if missing:
        raise SystemExit(f"missing core alignments: {missing}")

    plan = SurveyPlan(
        sequence_alignments={m: str(CORE / f"{m}.faa") for m in MARKERS},
        charts=CHARTS, model=MODEL, w=METRIC_W, params=PARAMS,
        description="NCLDV core markers, the ordination cloud",
    )
    n_surveys = sum(len(c.genes) for c in CHARTS)
    print(f"surveying {n_surveys} genes on {len(CHARTS)} charts "
          f"(model={MODEL}, cell={PARAMS['cell']}) ...")

    t0 = time.perf_counter()
    survey = Survey.run(plan, device="cuda", monitor=None)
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
