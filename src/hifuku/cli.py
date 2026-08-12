"""
Command-line interface for Hifuku.

The survey command drives the elite-archive engine, sampling tree space by
likelihood over a 2D chart defined by three-anchor triangulation.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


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
              f"w={m.w:g} c_ref={m.c_ref:.4g} r_ref={m.r_ref:.4g}  Q={Q:.4g}")
        print(f"  anchor B_frac: (0,1)={b01:.4g}  (0,2)={b02:.4g}  (1,2)={b12:.4g}")
        for rec in chart.surveys:
            a = rec.archive
            print(f"  {rec.gene}: n_filled={a.n_filled}  best_logL={a.best_logL():.2f}  "
                  f"converged={rec.converged}  halt_iter={rec.halt_iter}")


def _cmd_survey(args):
    """Execute the survey command: run elite-archive across three genes."""
    from hifuku.alignment import load_alignment, peek_seq_type
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable
    from hifuku.survey_io import (
        Survey, Chart, AlignmentInfo, SurveyRecord, _sha256)

    paths = args.alignments
    if len(paths) != 3:
        print("error: survey requires exactly three alignments (three anchors).",
              file=sys.stderr)
        sys.exit(1)

    device = args.device
    if device == "cuda":
        from numba import cuda
        if not cuda.is_available():
            print("warning: CUDA unavailable; falling back to CPU.", file=sys.stderr)
            device = "cpu"

    tt = TaxonTable()
    alns = [load_alignment(p, tt) for p in paths]
    model, model_label = _resolve_model(args.model, peek_seq_type(paths[0]))
    anchors = [nj_tree(a, tt) for a in alns]
    r1, r2, r3 = anchors
    try:
        triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=args.w)
    except ValueError as exc:
        print(f"error: anchor validation failed:\n  {exc}", file=sys.stderr)
        sys.exit(1)

    if args.relabel == "gene-N":
        labels = [f"gene-{i}" for i in range(3)]
    else:
        labels = [Path(p).stem for p in paths]

    results = []
    for i, aln in enumerate(alns):
        if device == "cuda":
            from hifuku.gpu_walk import run_archive_gpu
            res = run_archive_gpu(r1, r2, r3, aln, model, [anchors[i]], triangle,
                                  tt, cell=args.cell, seed=args.seed,
                                  n_iters=args.n_iters, logl_margin=args.logl_margin)
        else:
            from hifuku.archive import run_archive
            res = run_archive(r1, r2, r3, aln, model, [anchors[i]], triangle, tt,
                              cell=args.cell, seed=args.seed, n_iters=args.n_iters,
                              logl_margin=args.logl_margin)
        results.append(res)

    alignments = [AlignmentInfo(labels[i], anchors[i], str(paths[i]),
                                _sha256(paths[i])) for i in range(3)]
    surveys = [SurveyRecord(gene=labels[i], archive=results[i].archive,
                            history=results[i].history,
                            converged=results[i].converged,
                            halt_iter=results[i].halt_iter, model=model_label,
                            n_iters=args.n_iters, seed=args.seed, device=device)
               for i in range(3)]
    chart = Chart(triangle=triangle, anchors=tuple(labels), surveys=surveys)
    survey = Survey(taxon_table=tt, alignments=alignments, charts=[chart],
                    description=args.description,
                    metric_w=triangle.tree_metric.w)
    survey.save(args.output, device=device, author=args.author)
    print(f"wrote {args.output}: 3 genes, 1 chart, "
          f"{sum(r.archive.n_filled for r in results)} elites.")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="hifuku",
        description="Phylogenetic tree-space survey by likelihood.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    from hifuku.constants import ARCHIVE_CELL, ARCHIVE_N_ITERS, ARCHIVE_LOGL_MARGIN, METRIC_W
    p = sub.add_parser("survey", help="Survey three genes into one chart (HDF5).")
    p.add_argument("alignments", nargs="+", help="exactly three FASTA alignments")
    p.add_argument("output", help="output survey file (.h5)")
    p.add_argument("--model", default="auto",
                   choices=["auto", "jc69", "lg", "wag", "jtt"])
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--w", type=float, default=METRIC_W)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-iters", type=int, default=ARCHIVE_N_ITERS, dest="n_iters")
    p.add_argument("--logl-margin", type=float, default=ARCHIVE_LOGL_MARGIN,
                   dest="logl_margin")
    p.add_argument("--cell", type=float, default=ARCHIVE_CELL)
    p.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    p.add_argument("--author", default=None)
    p.add_argument("--description", default="")
    p.set_defaults(func=_cmd_survey)

    pi = sub.add_parser("inspect", help="Print a summary of a survey file.")
    pi.add_argument("file", help="survey HDF5 written by 'hifuku survey'")
    pi.set_defaults(func=_cmd_inspect)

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
