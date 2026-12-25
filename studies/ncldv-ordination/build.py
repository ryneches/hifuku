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
(``studies/move-mix/build.sh``): niche side "auto", one nearest-neighbor
interchange; 384 walkers of one step, with a checkpoint every 8 passes; 15%
topological moves; the QD-score rule at tau = 0.1; and a budget of 24 million
variations, the cap of the move-mix surveys.  At tau = 0.1 a survey of some
genes can use the whole budget without stopping.

The variants in ``VARIANTS`` differ in their charts and in the min_occupancy
of their neighbor-joining trees, so that the effect of a poorly resolved
anchor tree on the surveys and the map can be measured.

The alignments are a named run of the core step of the study ncldv-markers
(``CORE``).  Each launch writes a new directory,
``results_survey/<UTC time>-<variant>`` in this study, with ``-s<seed>``
added for a seed other than 0.  It holds the run file of each chart that
carries a gene, ``chart<i>.h5``, the merged file ``ncldv_ordination.h5``, and
``launch.txt``, which records the commit and the settings.  The script never
writes into an existing directory.  ``--genes`` surveys only the genes it
names, as replicates of part of a variant need.  The surveys import hifuku
from this checkout's ``src/``.

    python studies/ncldv-ordination/build.py [--variant NAME] [--seed N]
        [--genes GENE ...] [OUT_DIR]
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

import polars as pl  # noqa: E402

from hifuku.batch import Batch, WorkSpec  # noqa: E402
from hifuku.framework import Framework, FrameworkSpec  # noqa: E402
from hifuku.merge import duplicate_report, merge  # noqa: E402
from hifuku.survey_io import Survey  # noqa: E402

STUDY = Path(__file__).resolve().parent
CORE = (_ROOT / "studies" / "ncldv-markers" / "results_core" / "20261211T084338Z")

MARKERS = ["capsid", "capsid-polinto", "dnapol", "pATPase", "pATPase-polinto",
           "primase", "rnapol1", "rnapol2", "tf2s", "vltf3"]

#: Each variant of the survey: its charts, as three anchors and the genes
#: surveyed on each, and the min_occupancy of its neighbor-joining trees.
#: Every variant selects its charts with a triangle-quality floor of 0.5.
#:
#: - "all-anchors": every gene may anchor a chart, as notebooks/chart-selection.py
#:   selects them.  primase anchors a chart, though 127 of its 1176 taxon pairs
#:   are too divergent for the distance correction and are capped.
#: - "no-primase-anchor": the same selection with primase removed from the
#:   anchor pool.  primase is still surveyed, on the chart it fits best.
#: - "occupancy-0.8": every tree leaves out the taxa that carry less than 80%
#:   of the gene, as ``hifuku charts --min-occupancy 0.8 --q-min 0.5`` selects
#:   the charts.  The primase tree then has no capped pairs, and the taxa common
#:   to all ten trees fall from 49 to 27.
VARIANTS = {
    "all-anchors": dict(
        min_occupancy=0.0,
        charts=[
            (("capsid", "primase", "tf2s"),
             ["capsid", "primase"]),
            (("capsid-polinto", "rnapol2", "vltf3"),
             ["capsid-polinto", "vltf3"]),
            (("dnapol", "pATPase-polinto", "rnapol2"),
             ["dnapol", "pATPase-polinto", "rnapol2"]),
            (("pATPase", "rnapol1", "tf2s"),
             ["pATPase", "rnapol1", "tf2s"]),
        ]),
    "no-primase-anchor": dict(
        min_occupancy=0.0,
        charts=[
            (("capsid", "tf2s", "vltf3"),
             ["capsid"]),
            (("capsid-polinto", "tf2s", "vltf3"),
             ["capsid-polinto", "primase", "vltf3"]),
            (("dnapol", "pATPase-polinto", "rnapol2"),
             ["dnapol", "pATPase-polinto", "rnapol2"]),
            (("pATPase", "rnapol1", "tf2s"),
             ["pATPase", "rnapol1", "tf2s"]),
        ]),
    "occupancy-0.8": dict(
        min_occupancy=0.8,
        charts=[
            (("capsid", "pATPase-polinto", "tf2s"),
             ["capsid"]),
            (("capsid-polinto", "primase", "vltf3"),
             ["capsid-polinto", "primase", "vltf3"]),
            (("dnapol", "pATPase", "rnapol2"),
             ["dnapol", "pATPase", "rnapol2"]),
            (("pATPase-polinto", "rnapol1", "tf2s"),
             ["pATPase-polinto", "rnapol1", "tf2s"]),
        ]),
}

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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", choices=sorted(VARIANTS),
                        default="all-anchors")
    parser.add_argument("--seed", type=int, default=PARAMS["seed"])
    parser.add_argument("--genes", nargs="+", choices=MARKERS,
                        help="survey only these genes; every chart stays in "
                             "the framework, so the coordinates do not change")
    parser.add_argument("out_dir", nargs="?", type=Path)
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    params = dict(PARAMS, seed=args.seed)
    wanted = set(args.genes or MARKERS)
    # Every chart of the variant, with the genes this launch surveys on each.
    charts = [(anchors, [g for g in genes if g in wanted])
              for anchors, genes in variant["charts"]]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = f"{stamp}-{args.variant}" + (f"-s{args.seed}" if args.seed else "")
    out = args.out_dir or (STUDY / "results_survey" / name)
    if out.exists():
        raise SystemExit(f"{out} exists; this script does not write into an "
                         "existing directory")
    missing = [m for m in MARKERS if not (CORE / f"{m}.faa").exists()]
    if missing:
        raise SystemExit(f"missing core alignments: {missing}")
    out.mkdir(parents=True)
    (out / "launch.txt").write_text(
        f"started {stamp}\ncommit {_commit()}\nvariant {args.variant}\n"
        f"model {MODEL}\nw {METRIC_W}\n"
        f"min_occupancy {variant['min_occupancy']}\n"
        + "".join(f"chart {'+'.join(a)}: {', '.join(g) or '(none)'}\n"
                  for a, g in charts)
        + "".join(f"{k} {v}\n" for k, v in params.items()))

    spec = FrameworkSpec(
        alignments={m: str(CORE / f"{m}.faa") for m in MARKERS},
        charts=[anchors for anchors, _genes in charts],
        model=MODEL, w=METRIC_W, min_occupancy=variant["min_occupancy"],
        metric="branch_score")

    print(f"building the framework: {len(MARKERS)} alignments, "
          f"{len(charts)} charts ...", flush=True)
    t0 = time.perf_counter()
    framework = Framework.build(spec)
    print(f"  framework {framework.digest()[:12]}, {framework.n_taxa} taxa, "
          f"built in {framework.wall_seconds:.1f} s", flush=True)

    parts = []
    for i, (_anchors, genes) in enumerate(charts):
        if not genes:
            continue
        label = framework.charts[i].label
        print(f"[{i + 1}/{len(charts)}] {label}: {', '.join(genes)}",
              flush=True)
        batch = Batch(framework=spec, label=label,
                      work=[WorkSpec(chart=i, genes=genes)],
                      params=params, gpu_params={})
        started = time.perf_counter()
        survey = Survey.run(batch, framework, device="cuda", monitor=None)
        part = out / f"chart{i}.h5"
        survey.save(part, device="cuda")
        parts.append(part)
        for _run, rec in survey.records():
            print(f"    {rec.gene:16s} niches={rec.archive.n_filled:5d}  "
                  f"best logL={rec.archive.best_logL():.0f}  "
                  f"stopped={'halt' if rec.halted else 'budget'}",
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
