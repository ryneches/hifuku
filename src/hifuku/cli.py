"""
Command-line interface for Hifuku.

The survey command drives the elite-archive engine, sampling tree space by
likelihood over a 2D chart defined by three-anchor triangulation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hifuku.constants import MIN_TAXON_OCCUPANCY

#: Shared by the three commands that build a plan.  The flag exists because a
#: run that warns about capped distances usually wants it raised, and the
#: warning says so.
_OCCUPANCY_HELP = (
    "fraction of a gene's alignment a taxon must carry to enter that gene's "
    "tree (default %(default)g). A taxon carrying none of the gene is left out "
    "whatever this is set to. Raise it when a gene reports capped distances: "
    "those usually come from taxa that overlap the rest on too little of the "
    "alignment, and this drops them, at the cost of the taxa it drops."
)


def _resolve_model(name, seq_type):
    """Resolve a model name to a model object and human-readable label.

    The name is case-insensitive.  An unknown name raises ``ValueError``, so a
    library caller gets an ordinary exception rather than a process exit.
    """
    from hifuku.substitution import jc69, lg, wag, jtt
    key = name.lower()
    if key == "auto":
        return (jc69(), "jc69 (auto)") if seq_type == "DNA" else (lg(), "lg (auto)")
    table = {"jc69": jc69, "lg": lg, "wag": wag, "jtt": jtt}
    if key in table:
        return table[key](), key
    raise ValueError(f"unsupported model {name!r}; use one of {sorted(table)} or 'auto'")


def _cmd_inspect(args):
    """Execute the inspect command: print a summary of a survey file."""
    from hifuku.anchor_triangle import triangle_quality
    from hifuku.survey_io import Survey
    s = Survey.load(args.file)
    print(f"description: {s.description or '(none)'}")
    print("provenance:")
    for k in ("author", "hostname", "os", "python_version", "numba_version",
              "cuda_version", "hifuku_version", "git_sha", "timestamp"):
        print(f"  {k}: {s.provenance.get(k, '')}")
    print(f"namespace: {s.n_taxa} taxa")
    print("sequence alignments:")
    for a in s.alignments:
        print(f"  {a.label}: {a.alignment_path or '(no path)'}  "
              f"taxa-present={a.nj_tree.n_leaves}  sha={a.alignment_sha256[:12]}")
    for ci, chart in enumerate(s.charts):
        tri = chart.triangle
        m = tri.tree_metric
        Q, _, _ = triangle_quality(tri.P1, tri.P2, tri.P3)
        b01, b02, b12 = tri.qual[0, 1], tri.qual[0, 2], tri.qual[1, 2]
        print(f"chart {ci}: anchors={'/'.join(chart.anchors)}  "
              f"w={m.w:g}  Q={Q:.4g}")
        print(f"  anchor B_frac: (0,1)={b01:.4g}  (0,2)={b02:.4g}  (1,2)={b12:.4g}")
        for rec in chart.surveys:
            a = rec.archive
            print(f"  {rec.gene}: n_filled={a.n_filled}  best_logL={a.best_logL():.2f}  "
                  f"converged={rec.converged}  halt_iter={rec.halt_iter}")


def _param_overrides(args, cls) -> dict:
    """The values the user gave on the command line for one parameter class.

    A flag the user did not give holds ``UNSET``, which
    :meth:`~hifuku.params.ArchiveParams.resolve` skips, so the plan file and the
    backend defaults keep their say.
    """
    import dataclasses

    from hifuku.params import UNSET
    return {f.name: getattr(args, f.name, UNSET)
            for f in dataclasses.fields(cls)
            if getattr(args, f.name, UNSET) is not UNSET}


def _plan_from_flags(args):
    """Build a plan from alignment paths and the chart flags.

    A label is the file stem, or ``gene-N`` under ``--relabel gene-N``.  Each
    ``--chart`` names three anchor labels, separated by commas.  Without one,
    the first three labels make a single chart.  ``--gene`` names the genes to
    survey on every chart, and defaults to the whole pool.
    """
    from hifuku.survey_io import ChartSpec, SurveyPlan

    paths = args.alignments
    if args.relabel == "gene-N":
        labels = [f"gene-{i}" for i in range(len(paths))]
    else:
        labels = [Path(p).stem for p in paths]
    pool = dict(zip(labels, (str(p) for p in paths)))

    if args.chart:
        anchor_sets = [tuple(c.split(",")) for c in args.chart]
    else:
        if len(labels) < 3:
            raise ValueError(
                f"a chart needs three anchors, and only {len(labels)} "
                "alignments were given; add more or name a plan file")
        anchor_sets = [tuple(labels[:3])]
    genes = list(args.gene) if args.gene else list(labels)

    return SurveyPlan(
        sequence_alignments=pool,
        charts=[ChartSpec(anchors=a, genes=genes) for a in anchor_sets],
        model=args.model, w=args.w,
        min_occupancy=getattr(args, "min_occupancy", MIN_TAXON_OCCUPANCY),
        description=args.description,
        params=_param_overrides(args, _archive_params_cls()),
        gpu_params=_param_overrides(args, _gpu_params_cls()),
    )


def _archive_params_cls():
    from hifuku.params import ArchiveParams
    return ArchiveParams


def _gpu_params_cls():
    from hifuku.params import GpuParams
    return GpuParams


def _selection_params_cls():
    from hifuku.params import SelectionParams
    return SelectionParams


def _labels_for(paths, relabel):
    """One label per alignment: the file stem, or gene-N."""
    if relabel == "gene-N":
        return [f"gene-{i}" for i in range(len(paths))]
    return [Path(p).stem for p in paths]


def _load_pool(paths, labels, model_name):
    """Load alignments into one namespace and build an NJ tree for each.

    The same step ``SurveyRun.prepare`` performs.  Chart selection needs trees
    and not paths, so that ``hifuku.charts`` stays a pure function of trees and
    distances.
    """
    from hifuku.alignment import load_alignment, peek_seq_type
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable

    tt = TaxonTable()
    alignments = [load_alignment(str(p), tt) for p in paths]
    _model, model_label = _resolve_model(model_name, peek_seq_type(str(paths[0])))
    # The file name names the gene here, so a warning about one alignment says
    # which of them it came from.
    trees = [nj_tree(a, tt, label=Path(p).stem)
             for a, p in zip(alignments, paths)]
    return tt, trees, model_label


def _select_plan(args, paths, labels):
    """Measure every candidate chart, choose a set, and build the plan."""
    from hifuku.charts import assign_genes, chart_table
    from hifuku.metric import CBSMetric
    from hifuku.survey_io import SurveyPlan

    _tt, trees, _model_label = _load_pool(paths, labels, args.model)
    metric = CBSMetric(w=args.w)
    table = chart_table(trees, labels, metric)
    selection = _selection_params_cls().resolve(
        _param_overrides(args, _selection_params_cls()))
    chosen = table.select(tol=selection.tol, q_min=selection.q_min,
                          b_frac_min=selection.b_frac_min)
    specs = assign_genes(table, chosen)

    plan = SurveyPlan(
        sequence_alignments=dict(zip(labels, (str(p) for p in paths))),
        charts=specs, model=args.model, w=args.w,
        min_occupancy=getattr(args, "min_occupancy", MIN_TAXON_OCCUPANCY),
        description=args.description,
        params=_param_overrides(args, _archive_params_cls()),
        gpu_params=_param_overrides(args, _gpu_params_cls()))
    return plan, table, chosen


def _cmd_survey(args):
    """Execute the survey command from a plan file or from alignment paths."""
    from hifuku.survey_io import SurveyPlan, SurveyRun

    device = args.device
    if device == "cuda":
        from numba import cuda
        if not cuda.is_available():
            print("warning: CUDA unavailable; falling back to CPU.",
                  file=sys.stderr)
            device = "cpu"

    inputs = args.alignments
    try:
        if len(inputs) == 1 and str(inputs[0]).endswith(".toml"):
            plan = SurveyPlan.from_toml(inputs[0])
            # A flag wins over the plan file.
            plan.params = {**plan.params,
                           **_param_overrides(args, _archive_params_cls())}
            plan.gpu_params = {**plan.gpu_params,
                               **_param_overrides(args, _gpu_params_cls())}
            if args.description:
                plan.description = args.description
        else:
            plan = _plan_from_flags(args)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    if device == "cpu":
        plan.gpu_params = {}

    try:
        run = SurveyRun.prepare(plan, device=device)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    for task in run.tasks:
        run.execute(task, monitor=None if args.progress else False)
    survey = run.survey()
    survey.save(args.output, device=device, author=args.author)
    n_elites = sum(rec.archive.n_filled
                   for chart in survey.charts for rec in chart.surveys)
    print(f"wrote {args.output}: {len(run.tasks)} surveys, "
          f"{len(survey.charts)} charts, {n_elites} elites.")


def _optional_float(text):
    """Parse a float, or ``none`` for a parameter that turns a gate off."""
    if text.lower() in ("none", "null", ""):
        return None
    return float(text)


def _add_parameter_flags(parser, classes=None) -> None:
    """Generate one flag per field of the parameter classes.

    The flag name is the field name with each underscore written as a dash, so
    ``n_iters`` becomes ``--n-iters``.  The type comes from the field.  The
    default is ``UNSET``, so a flag the user does not give leaves the plan file
    and the backend defaults in charge.

    Generating the flags is what keeps the three surfaces in step.  A
    hand-written list drifts from the dataclass, and the result is a parameter
    that exists, accepts a value, and changes nothing.
    """
    import dataclasses

    from hifuku.params import UNSET, ArchiveParams, GpuParams, SelectionParams

    if classes is None:
        classes = ((ArchiveParams, "survey parameters"),
                   (GpuParams, "device parameters"))

    readers = {"int": int, "float": float, "float | None": _optional_float}
    for cls, group_name in classes:
        group = parser.add_argument_group(group_name)
        for f in dataclasses.fields(cls):
            flag = "--" + f.name.replace("_", "-")
            if f.type == "bool":
                group.add_argument(
                    flag, dest=f.name, default=UNSET,
                    action=argparse.BooleanOptionalAction,
                    help=f"default {getattr(cls(), f.name)}")
            else:
                group.add_argument(
                    flag, dest=f.name, default=UNSET, type=readers[f.type],
                    metavar=f.type.split(" ")[0].upper(),
                    help=f"default {getattr(cls(), f.name)}")


def _cmd_charts(args):
    """Execute the charts command: choose charts and write a plan file."""
    paths = args.alignments
    labels = _labels_for(paths, args.relabel)
    try:
        plan, table, chosen = _select_plan(args, paths, labels)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    plan.to_toml(args.out)
    error = table.reconstruction_error(chosen)
    print(f"wrote {args.out}: {len(plan.charts)} charts over {len(labels)} "
          f"alignments, reconstruction error {error:.4f}.")
    for spec in plan.charts:
        print(f"  chart {'/'.join(spec.anchors)}: {', '.join(spec.genes)}")


def _cmd_run(args):
    """Execute the run command: choose charts, then survey them."""
    from hifuku.survey_io import SurveyRun

    device = _resolve_device(args.device)
    paths = args.alignments
    labels = _labels_for(paths, args.relabel)
    try:
        plan, _table, _chosen = _select_plan(args, paths, labels)
        if device == "cpu":
            plan.gpu_params = {}
        if args.save_plan:
            plan.to_toml(args.save_plan)
            print(f"wrote {args.save_plan}: {len(plan.charts)} charts.")
        run = SurveyRun.prepare(plan, device=device)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    for task in run.tasks:
        run.execute(task, monitor=None if args.progress else False)
    survey = run.survey()
    survey.save(args.output, device=device, author=args.author)
    n_elites = sum(rec.archive.n_filled
                   for chart in survey.charts for rec in chart.surveys)
    print(f"wrote {args.output}: {len(run.tasks)} surveys, "
          f"{len(survey.charts)} charts, {n_elites} elites.")
    if not args.save_plan:
        print("  (pass --save-plan to record which charts were chosen)",
              file=sys.stderr)


def _resolve_device(name):
    """Fall back to the host engine when the device is not there."""
    if name == "cuda":
        from numba import cuda
        if not cuda.is_available():
            print("warning: CUDA unavailable; falling back to CPU.",
                  file=sys.stderr)
            return "cpu"
    return name


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="hifuku",
        description="Phylogenetic tree-space survey by likelihood.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    from hifuku.constants import METRIC_W, MIN_TAXON_OCCUPANCY
    p = sub.add_parser(
        "survey",
        help="Survey genes onto charts, from a plan file or from alignments.")
    p.add_argument("alignments", nargs="+",
                   help="a plan file (.toml), or the FASTA alignments to pool")
    p.add_argument("output", help="output survey file (.h5)")
    p.add_argument("--model", default="auto",
                   choices=["auto", "jc69", "lg", "wag", "jtt"])
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--w", type=float, default=METRIC_W,
                   help="topology weight of the tree metric, in [0, 1]")
    p.add_argument("--min-occupancy", type=float, default=MIN_TAXON_OCCUPANCY,
                   metavar="FRAC", help=_OCCUPANCY_HELP)
    p.add_argument("--chart", action="append", default=[], metavar="A,B,C",
                   help="three anchor labels for one chart; repeat for more")
    p.add_argument("--gene", action="append", default=[], metavar="LABEL",
                   help="a gene to survey on every chart; repeat for more")
    p.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    p.add_argument("--author", default=None)
    p.add_argument("--description", default="")
    p.add_argument("--progress", action="store_true",
                   help="report survey statistics to stderr while running")
    _add_parameter_flags(p)
    p.set_defaults(func=_cmd_survey)

    from hifuku.params import ArchiveParams, GpuParams, SelectionParams

    pc = sub.add_parser(
        "charts",
        help="Choose anchor charts from a pool of alignments and write a plan.")
    pc.add_argument("alignments", nargs="+", help="the FASTA alignments to pool")
    pc.add_argument("--out", required=True, metavar="PLAN.toml",
                    help="plan file to write, which 'hifuku survey' consumes")
    pc.add_argument("--model", default="auto",
                    choices=["auto", "jc69", "lg", "wag", "jtt"])
    pc.add_argument("--w", type=float, default=METRIC_W,
                    help="topology weight of the tree metric, in [0, 1]")
    pc.add_argument("--min-occupancy", type=float,
                    default=MIN_TAXON_OCCUPANCY, metavar="FRAC",
                    help=_OCCUPANCY_HELP)
    pc.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    pc.add_argument("--description", default="")
    _add_parameter_flags(pc, ((SelectionParams, "selection thresholds"),))
    pc.set_defaults(func=_cmd_charts)

    pr = sub.add_parser(
        "run", help="Choose charts and survey them in one step.")
    pr.add_argument("alignments", nargs="+", help="the FASTA alignments to pool")
    pr.add_argument("output", help="output survey file (.h5)")
    pr.add_argument("--model", default="auto",
                    choices=["auto", "jc69", "lg", "wag", "jtt"])
    pr.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    pr.add_argument("--w", type=float, default=METRIC_W,
                    help="topology weight of the tree metric, in [0, 1]")
    pr.add_argument("--min-occupancy", type=float,
                    default=MIN_TAXON_OCCUPANCY, metavar="FRAC",
                    help=_OCCUPANCY_HELP)
    pr.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    pr.add_argument("--author", default=None)
    pr.add_argument("--description", default="")
    pr.add_argument("--progress", action="store_true",
                    help="report survey statistics to stderr while running")
    pr.add_argument("--save-plan", default=None, metavar="PLAN.toml",
                    dest="save_plan",
                    help="write the chosen charts, so the run can be repeated")
    _add_parameter_flags(pr, ((ArchiveParams, "survey parameters"),
                              (GpuParams, "device parameters"),
                              (SelectionParams, "selection thresholds")))
    pr.set_defaults(func=_cmd_run)

    p_inspect = sub.add_parser(
        "inspect", help="Print a summary of a survey file.")
    p_inspect.add_argument("file", help="survey HDF5 written by 'hifuku survey'")
    p_inspect.set_defaults(func=_cmd_inspect)

    return parser


def main(argv: "list[str] | None" = None) -> None:
    """Entry point for the ``hifuku`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help(sys.stderr)
        sys.exit(1)
    func(args)


if __name__ == "__main__":
    main()
