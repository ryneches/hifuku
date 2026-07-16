"""
Command-line interface for Hifuku.

Sub-commands
------------
run      Run well-tempered metadynamics on one alignment and write a field HDF5.
inspect  Print provenance and summary statistics from a saved field HDF5.
"""
from __future__ import annotations

import argparse
import sys


def _s_max_type(v: str) -> "float | str":
    """Argparse type for --s-max: accepts a float or the literal 'auto'."""
    if v.lower() == "auto":
        return "auto"
    try:
        return float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--s-max must be a number or 'auto'; got {v!r}")


# ---------------------------------------------------------------------------
# run

def _cmd_run(args: argparse.Namespace) -> None:
    import numpy as np

    from hifuku.alignment import peek_seq_type
    from hifuku.field import run_field, save_field
    from hifuku.substitution import gtr, jc69, lg, wag, jtt
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree

    if args.model is None:
        seq_type = peek_seq_type(args.alignment)
        model = jc69() if seq_type == "DNA" else lg()
        model_label = f"jc69 (auto)" if seq_type == "DNA" else f"lg (auto)"
    elif args.model == "jc69":
        model = jc69()
        model_label = "jc69"
    elif args.model == "wag":
        model = wag()
        model_label = "wag"
    elif args.model == "lg":
        model = lg()
        model_label = "lg"
    elif args.model == "jtt":
        model = jtt()
        model_label = "jtt"
    else:  # gtr
        if args.rates is None or args.freqs is None:
            print(
                "error: --rates and --freqs are required for --model gtr",
                file=sys.stderr,
            )
            sys.exit(1)
        try:
            rates = np.array([float(x) for x in args.rates.split(",")])
            freqs = np.array([float(x) for x in args.freqs.split(",")])
        except ValueError as exc:
            print(f"error: cannot parse model parameters: {exc}", file=sys.stderr)
            sys.exit(1)
        model = gtr(rates, freqs)
        model_label = "gtr"

    # Resolve M (number of chains) and n_rounds from CLI arguments.
    # --chains/-M is the canonical GPU-path name; --walkers is the legacy alias.
    M = args.chains if args.chains is not None else args.walkers
    n_rounds = args.rounds if args.rounds is not None else args.steps

    # Build shared TaxonTable when extra trees are given (D-012 contract).
    taxon_table: TaxonTable | None = None
    if args.also_register:
        taxon_table = TaxonTable()
        read_tree(args.tree, taxon_table)
        for extra in args.also_register:
            read_tree(extra, taxon_table)

    print(
        f"hifuku run  alignment={args.alignment}  tree={args.tree}",
        file=sys.stderr,
    )
    print(
        f"            device={args.device}  M={M}  rounds={n_rounds}  K={args.K}"
        f"  seed={args.seed}  model={model_label}",
        file=sys.stderr,
    )

    field = run_field(
        args.alignment,
        args.tree,
        model,
        taxon_table=taxon_table,
        M=M,
        K=args.K,
        n_rounds=n_rounds,
        seed=args.seed,
        device=args.device,
        s_max=args.s_max,
        n_bias_bins=args.bias_bins,
        sigma=args.sigma,
        w=args.w,
        gamma=args.gamma,
        kT=args.kT,
        scale_width=args.scale_width,
        slide_sigma=args.slide_sigma,
        fe_n_bins=args.fe_bins,
    )
    save_field(field, args.output)
    acc = field.accepted.sum() / field.n_samples
    print(
        f"wrote {args.output}  "
        f"samples={field.n_samples}  global_taxa={field.n_global}  "
        f"acceptance={acc:.1%}",
        file=sys.stderr,
    )


# ---------------------------------------------------------------------------
# inspect

def _cmd_inspect(args: argparse.Namespace) -> None:
    import json

    import numpy as np

    from hifuku.field import load_field

    field = load_field(args.field)

    fe_finite = field.fe_values[np.isfinite(field.fe_values)]

    schema_v = getattr(field, "schema_version", 1)

    info: dict = {
        "provenance": {
            "alignment_path": field.alignment_path,
            "ref_tree_path":  field.ref_tree_path,
            "M":              field.M,
            "K":              field.K,
            "n_rounds":       field.n_rounds,
            "seed":           field.seed,
            "schema_version": schema_v,
            "device":         getattr(field, "record_mode", "SCALARS"),
        },
        "namespace": {
            "n_global":         field.n_global,
            "n_alignment_taxa": len(field.alignment_labels),
            "taxon_names":      field.taxon_names,
            "alignment_labels": field.alignment_labels,
        },
        "samples": {
            "n_samples":       field.n_samples,
            "acceptance_rate": round(field.accepted.sum() / field.n_samples, 4),
            "logL_min":        round(float(np.min(field.logL)), 4),
            "logL_mean":       round(float(np.mean(field.logL)), 4),
            "logL_max":        round(float(np.max(field.logL)), 4),
            "s_min":           round(float(field.s_history.min()), 4),
            "s_mean":          round(float(field.s_history.mean()), 4),
            "s_max":           round(float(field.s_history.max()), 4),
        },
        "free_energy": {
            "n_bins":     len(field.fe_centers),
            "cv_range":   [round(float(field.fe_centers[0]), 4),
                           round(float(field.fe_centers[-1]), 4)],
            "F_min":      round(float(fe_finite.min()), 4) if len(fe_finite) else None,
            "F_max":      round(float(fe_finite.max()), 4) if len(fe_finite) else None,
            "n_empty_bins": int(np.sum(~np.isfinite(field.fe_values))),
        },
    }

    if field.provenance:
        info["provenance"].update(field.provenance)

    if args.json:
        print(json.dumps(info, indent=2))
        return

    # Human-readable output
    p = info["provenance"]
    n = info["namespace"]
    s = info["samples"]
    f = info["free_energy"]
    print(f"field:       {args.field}")
    print(f"alignment:   {p['alignment_path']}")
    print(f"ref tree:    {p['ref_tree_path']}")
    print(
        f"run:         M={p['M']} chains x {p['n_rounds']} rounds"
        f"  K={p['K']}  seed={p['seed']}  schema=v{p['schema_version']}"
    )
    print(f"namespace:   {n['n_global']} global taxa  ({n['n_alignment_taxa']} in alignment)")
    print(f"samples:     {s['n_samples']}  acceptance {s['acceptance_rate']:.1%}")
    print(f"logL:        min {s['logL_min']}  mean {s['logL_mean']}  max {s['logL_max']}")
    print(f"CV (s):      min {s['s_min']}  mean {s['s_mean']}  max {s['s_max']}")
    if f["F_min"] is not None:
        print(
            f"F(s):        range [{f['cv_range'][0]}, {f['cv_range'][1]}]  "
            f"F in [{f['F_min']}, {f['F_max']}]  empty bins={f['n_empty_bins']}"
        )
    if "created_at" in p:
        print(f"created:     {p['created_at']}  host={p.get('hostname', '?')}")


# ---------------------------------------------------------------------------
# Argument parser

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hifuku",
        description="GPU-accelerated phylogenetic likelihood field mapping.",
    )
    parser.add_argument(
        "--version", action="version",
        version=f"%(prog)s {_get_version()}",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    sub.required = True

    # --- run ---
    p_run = sub.add_parser(
        "run",
        help="run metadynamics on one alignment and write a field HDF5",
    )
    p_run.add_argument("alignment", help="FASTA alignment file")
    p_run.add_argument("tree",      help="reference Newick tree (IQ-TREE ML)")
    p_run.add_argument("output",    help="output field file (.h5)")

    # Model
    mg = p_run.add_argument_group("substitution model")
    mg.add_argument(
        "--model", choices=["jc69", "gtr", "wag", "lg", "jtt"], default=None,
        help="substitution model: jc69/gtr (DNA) or wag/lg/jtt (protein) "
             "[default: jc69 for DNA, lg for protein]",
    )
    mg.add_argument(
        "--rates", metavar="r1,r2,r3,r4,r5,r6",
        help="GTR exchangeability rates (AC,AG,AT,CG,CT,GT); required for --model gtr",
    )
    mg.add_argument(
        "--freqs", metavar="fA,fC,fG,fT",
        help="GTR stationary frequencies; required for --model gtr",
    )

    # Multi-gene
    p_run.add_argument(
        "--also-register", nargs="+", metavar="TREE",
        help=(
            "additional reference tree files to pre-register into the shared "
            "TaxonTable before running (required for commensurable multi-gene fields)"
        ),
    )

    # Metadynamics
    md = p_run.add_argument_group("metadynamics")
    md.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                    help="compute device: cpu (default) or cuda")
    md.add_argument("--chains", "-M", type=int, default=None, metavar="M",
                    help="number of chains (GPU path) / walkers (CPU path)")
    md.add_argument("--walkers", type=int, default=2, metavar="N",
                    help="legacy alias for --chains (default: 2)")
    md.add_argument("--rounds", type=int, default=None, metavar="N",
                    help="number of metadynamics rounds (GPU path)")
    md.add_argument("--steps", type=int, default=500, metavar="N",
                    help="legacy alias for --rounds (default: 500)")
    md.add_argument("--K", type=int, default=1, metavar="N",
                    help="MCMC steps per round per chain (GPU path; default: 1)")
    md.add_argument("--seed",         type=int,   default=0,    metavar="N",
                    help="RNG seed (default: 0)")
    md.add_argument("--s-max",        type=_s_max_type, default="auto", metavar="F|auto",
                    help="CV upper bound, or 'auto' to derive from warmup (default: auto)")
    md.add_argument("--sigma",        type=float, default=0.2,  metavar="F",
                    help="Gaussian deposition width (default: 0.2)")
    md.add_argument("--w",            type=float, default=1.0,  metavar="F",
                    help="initial Gaussian height (default: 1.0)")
    md.add_argument("--gamma",        type=float, default=5.0,  metavar="F",
                    help="well-tempered bias factor (default: 5.0)")
    md.add_argument("--kT",           type=float, default=1.0,  metavar="F",
                    help="temperature in logL units (default: 1.0)")
    md.add_argument("--bias-bins",    type=int,   default=100,  metavar="N",
                    help="BiasGrid resolution (default: 100)")
    md.add_argument("--scale-width",  type=float, default=0.3,  metavar="F",
                    help="branch_scale_move Uniform half-width (default: 0.3)")
    md.add_argument("--slide-sigma",  type=float, default=0.05, metavar="F",
                    help="branch_slide_move Normal std (default: 0.05)")
    md.add_argument("--fe-bins",      type=int,   default=50,   metavar="N",
                    help="free-energy histogram bins (default: 50)")

    p_run.set_defaults(func=_cmd_run)

    # --- inspect ---
    p_ins = sub.add_parser(
        "inspect",
        help="print provenance and summary statistics from a field HDF5",
    )
    p_ins.add_argument("field", help="field HDF5 file written by 'hifuku run'")
    p_ins.add_argument(
        "--json", action="store_true",
        help="output as JSON instead of human-readable text",
    )
    p_ins.set_defaults(func=_cmd_inspect)

    return parser


def _get_version() -> str:
    try:
        from hifuku._version import __version__
        return __version__
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Entry point

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
