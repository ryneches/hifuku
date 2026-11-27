#!/usr/bin/env python
"""Survey the ten NCLDV marker genes for the ordination map.

The chart set comes from ``notebooks/chart-selection.py``: the selection
policy of ``hifuku.charts`` with a triangle-quality floor of 0.5, which
``hifuku charts --q-min 0.5`` also gives.  Every gene is surveyed on a chart
it anchors.

One framework holds all four charts, and each chart is surveyed by its own
batch.  The four runs are then merged into one file.  Surveying each chart
separately is how the work would be split across machines, and the merge
checks that the runs share one coordinate system.

The survey settings are those of the NCLDV move-mix surveys
(``scripts/move_mix.sh``): niche side "auto", one nearest-neighbor
interchange; 384 walkers of one step, with a checkpoint every 8 passes; 15%
topological moves; the QD-score rule at tau = 0.1; and a budget of 24 million
variations, the cap of the move-mix surveys.  At tau = 0.1 a survey of some
genes can use the whole budget without stopping.

Each launch writes a new directory, ``datasets/ncldv-ordination/<UTC time>``.
It holds the run file of each chart, ``chart<i>.h5``, the merged file
``ncldv_ordination.h5``, and ``launch.txt``, which records the commit and the
settings.  The script never writes into an existing directory.

    python scripts/survey_ncldv_ordination.py [OUT_DIR]
"""
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from hifuku.batch import Batch, WorkSpec
from hifuku.framework import Framework, FrameworkSpec
from hifuku.merge import duplicate_report, merge
from hifuku.survey_io import Survey

_ROOT = Path(__file__).resolve().parents[1]
CORE = _ROOT / "notebooks" / "data" / "ncldv_markers" / "core"

MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]

#: Each chart as its three anchors and the genes surveyed on it, as
#: notebooks/chart-selection.py assigns them at a quality floor of 0.5.
CHARTS = [
    (("capsid", "primase", "tf2s"),
     ["capsid", "primase"]),
    (("capsid-polinto", "rnapol2", "vltf3"),
     ["capsid-polinto", "vltf3"]),
    (("dnapol", "pATPase-polinto", "rnapol2"),
     ["dnapol", "pATPase-polinto", "rnapol2"]),
    (("pATPase", "rnapol1", "tf2s"),
     ["pATPase", "rnapol1", "tf2s"]),
]

MODEL = "lg"
METRIC_W = 0.5
WALKERS = 384
WALK_STEPS = 1
PASSES_PER_CHECKPOINT = 8
# Every value that controls a survey, in one mapping.  A field the mapping does
# not name keeps the default the backend and constants.py supply.  The move
# mix is prune-regraft, interchange, branch slide and branch scale: 15%
# topological moves, split 2:5 between the first two.
PARAMS = dict(
    cell="auto",
    n_iters=24_000_000,
    n_walkers=WALKERS,
    walk_steps=WALK_STEPS,
    checkpoint_every=WALKERS * WALK_STEPS * PASSES_PER_CHECKPOINT,
    seed=0,
    p_move_spr=0.043,
    p_move_nni=0.107,
    p_move_slide=0.800,
    p_move_scale=0.050,
    qd_tau=0.1,
)

DESCRIPTION = (
    "Ten nucleocytoplasmic large DNA virus marker genes over the 49 taxa they "
    "share, each surveyed on an anchor chart it anchors, chosen with a "
    "triangle-quality floor of 0.5. Alignments from Guglielmini et al. 2019, "
    "PNAS 116:19585, doi:10.1073/pnas.1912006116. LG substitution model, tree "
    "metric weight 0.5, 15% topological moves, QD-score halt at tau 0.1.")


def _commit():
    """The commit of the working tree, with "-dirty" if it has changes."""
    def git(*args):
        return subprocess.run(["git", "-C", str(_ROOT), *args],
                              capture_output=True, text=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain",
                                                       "--untracked-files=no")
                                       else "")


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = (Path(sys.argv[1]) if len(sys.argv) > 1
           else _ROOT / "datasets" / "ncldv-ordination" / stamp)
    if out.exists():
        raise SystemExit(f"{out} exists; this script does not write into an "
                         "existing directory")
    missing = [m for m in MARKERS if not (CORE / f"{m}.faa").exists()]
    if missing:
        raise SystemExit(f"missing core alignments: {missing}")
    out.mkdir(parents=True)
    (out / "launch.txt").write_text(
        f"started {stamp}\ncommit {_commit()}\nmodel {MODEL}\nw {METRIC_W}\n"
        + "".join(f"chart {'+'.join(a)}: {', '.join(g)}\n" for a, g in CHARTS)
        + "".join(f"{k} {v}\n" for k, v in PARAMS.items()))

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
        part = out / f"chart{i}.h5"
        survey.save(part, device="cuda")
        parts.append(part)
        for _run, rec in survey.records():
            print(f"    {rec.gene:16s} niches={rec.archive.n_filled:5d}  "
                  f"best logL={rec.archive.best_logL():.0f}  "
                  f"stopped={'halt' if rec.converged else 'budget'}",
                  flush=True)
        print(f"    batch done in "
              f"{(time.perf_counter() - started) / 60.0:.1f} min", flush=True)

    merged = out / "ncldv_ordination.h5"
    print(f"merging {len(parts)} runs into {merged} ...", flush=True)
    merge(parts, merged, label="ncldv-ordination", description=DESCRIPTION)

    minutes = (time.perf_counter() - t0) / 60.0
    survey = Survey.load(merged)
    print(f"done in {minutes:.1f} min -> {merged}", flush=True)
    print(f"  {len(survey.runs)} runs, {survey.index().height} surveys, "
          f"{len(survey.points())} elites", flush=True)
    print()
    with pl.Config(tbl_rows=-1, fmt_str_lengths=40, tbl_width_chars=120):
        print(survey.index().select(
            ["chart_label", "gene", "n_filled", "best_logL", "cell"]))
    print()
    print(duplicate_report(survey.index()))


if __name__ == "__main__":
    main()
