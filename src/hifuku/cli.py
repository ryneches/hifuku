"""
Command-line interface for Hifuku.

The survey command drives the elite-archive engine, sampling tree space by
likelihood over a 2D chart defined by three-anchor triangulation.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from hifuku.constants import DEFAULT_METRIC, MIN_TAXON_OCCUPANCY

#: Shared by the three commands that build a plan.  The flag exists because a
#: run that warns about capped distances usually wants it raised, and the
#: warning says so.
_DEVICE_HELP = (
    "the engine (default %(default)s: CUDA when it is there, then a GPU "
    "through WebGPU, then the CPU)")

_THREADS_HELP = (
    "the most CPU threads that BLAS and Numba each use (default: each CPU "
    "that the process can run on, or the environment variable "
    "HIFUKU_THREADS). Give 1 when many processes share the CPUs")

_DATA_HELP = (
    "a folder to search for an alignment that the survey file does not hold "
    "and that is not at its recorded path; the file is found by its digest. "
    "Repeatable. The environment variable HIFUKU_DATA names more folders")

_OCCUPANCY_HELP = (
    "fraction of a gene's alignment a taxon must carry to enter that gene's "
    "tree (default %(default)g). A taxon carrying none of the gene is left out "
    "whatever this is set to. Raise it when a gene reports capped distances: "
    "those usually come from taxa that overlap the rest on too little of the "
    "alignment, and this drops them, at the cost of the taxa it drops."
)

_METRIC_HELP = (
    "the tree metric of the charts (default %(default)s). 'quartet' is the "
    "quartet Jensen-Shannon distance, whose scale constant comes from the tree "
    "of every gene. 'branch_score' is the normalized branch score, which takes "
    "seconds where the quartet metric takes minutes on a large data set. --w "
    "applies to 'branch_score' only")

_FIDELITY_HELP = (
    "do not measure how faithfully each chart shows its elites. By default the "
    "measure is printed and stored in the survey file: trustworthiness and "
    "continuity (estimated from a sample above 4,000 elites, or above 800 "
    "with the quartet metric), the "
    "fraction of squared tree distance the chart keeps, the out-of-plane "
    "residual, and the tree distance between elites within one cell side. "
    "With the branch score this takes seconds. With the quartet metric each "
    "distance is a sum over the quartet sample: on the 20 CPU threads of an "
    "NVIDIA GB10, up to about "
    "21 s for a record of 800 elites and about 25 ms for each elite above it "
    "(4 minutes for 10,000 elites), at a sample of 16,384 quartets. The "
    "estimated count of distances is printed first")


def _report_fidelity(survey, runs) -> None:
    """Measure the chart fidelity of the records of ``runs``, and print it.

    T and C are the trustworthiness and continuity of the chart positions, and
    "kept" is the fraction of squared tree distance that the chart keeps.  A
    value estimated from a sample of elites carries its standard error.
    "in cell" is the median tree distance between elites within one cell side
    of each other, over the median over all pairs.

    For the branch score, the measures come from the split coordinates of
    the elites.  For the quartet metric, they come from the distances of
    pairs of elites on one quartet sample (:func:`hifuku.fidelity.distance_fidelity`).
    Each quartet distance costs one divergence for each quartet of the
    sample, so for the quartet metric this prints the number of distances
    before it measures, and a progress line after each record once the
    measurement takes more than ``FIDELITY_PROGRESS_SECONDS``.
    """
    import time

    from hifuku.constants import FIDELITY_PROGRESS_SECONDS
    from hifuku.fidelity import distance_pairs
    from hifuku.metric import QuartetMetric

    progress = None
    if isinstance(survey.metric, QuartetMetric):
        todo = [rec for run in runs for rec in run.surveys
                if survey.fidelity_of(run, rec) is None]
        counts = [distance_pairs(len(rec.archive.elites)) for rec in todo]
        total = sum(counts)
        if total:
            print(f"chart fidelity: {total:,} quartet distances over "
                  f"{len(todo)} records, each on a sample of up to "
                  f"{survey.metric.n:,} quartets", file=sys.stderr, flush=True)
            started = time.perf_counter()
            done_pairs = [0]

            def progress(_run, rec, done, n_records):
                done_pairs[0] += counts[done - 1]
                elapsed = time.perf_counter() - started
                if elapsed < FIDELITY_PROGRESS_SECONDS:
                    return
                left = elapsed * (total - done_pairs[0]) / max(done_pairs[0], 1)
                print(f"  chart fidelity: {done} of {n_records} records "
                      f"({rec.gene}), {elapsed:.0f} s, about {left:.0f} s left",
                      file=sys.stderr, flush=True)

    made = survey.measure_fidelity(runs, progress=progress)
    if not made:
        return
    print("chart fidelity, against the exact tree distances between elites:")
    print(f"  {'chart':>5s} {'gene':<18s} {'elites':>6s} {'T':>13s} "
          f"{'C':>13s} {'kept':>6s} {'z median':>8s} {'z p90':>6s} {'in cell':>7s}")

    def value(v, se):
        return f"{v:.3f}" + (f" ± {se:.3f}" if se > 0 else "")

    for (_run, rec), f in made:
        print(f"  {rec.chart:5d} {rec.gene:<18s} {f.n:6d} "
              f"{value(f.trustworthiness, f.trustworthiness_se):>13s} "
              f"{value(f.continuity, f.continuity_se):>13s} "
              f"{f.squared_distance_kept:6.3f} {f.z_median:8.3f} {f.z_p90:6.3f} "
              f"{f.cell_ratio:7.3f}",
              flush=True)
    print("  'in cell' is the median tree distance between elites within one "
          "cell side, over the median over all pairs: near 1, one cell side "
          "spans a typical distance in the cloud.")
    print("  A distance on the chart is an order, not a magnitude: the chart "
          "keeps the fraction 'kept' of the squared tree distance.")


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
    from hifuku.metric import QuartetMetric
    from hifuku.survey_io import Survey
    s = Survey.load(args.file)
    fw = s.framework
    print(f"description: {s.description or '(none)'}")
    print("framework:")
    print(f"  digest: {fw.digest()[:12]}")
    for k in ("built", "host", "os", "python_version", "numba_version",
              "cuda_version", "device_arch", "hifuku_version", "git_sha"):
        print(f"  {k}: {fw.provenance.get(k, '')}")
    print(f"namespace: {s.n_taxa} taxa")
    print("sequence alignments:")
    for a in s.alignments:
        held = ("held in this file" if a.source is not None
                else "found by digest")
        print(f"  {a.label}: {a.alignment_path or '(no path)'}  "
              f"taxa-present={a.nj_tree.n_leaves}  sha={a.alignment_sha256[:12]}  "
              f"{held}")
    for ci, chart in enumerate(s.charts):
        tri = chart.triangle
        m = tri.tree_metric
        Q, _, _ = triangle_quality(tri.P1, tri.P2, tri.P3)
        b01, b02, b12 = tri.qual[0, 1], tri.qual[0, 2], tri.qual[1, 2]
        weight = f"w={m.w:g}" if hasattr(m, "w") else f"metric={type(m).__name__}"
        print(f"chart {ci} {chart.label}: anchors={'/'.join(chart.anchors)}  "
              f"{weight}  Q={Q:.4g}")
        # The quality of a pair is B_frac for the branch score, and
        # 1 - d_shape^2 / E0 for the quartet metric.
        quality = "quartet quality" if isinstance(m, QuartetMetric) else "B_frac"
        print(f"  anchor {quality}: (0,1)={b01:.4g}  (0,2)={b02:.4g}  (1,2)={b12:.4g}")
    # One block per run rather than per chart.  Two runs may hold the same gene
    # on the same chart, and printing them under the chart would stack two
    # answers with nothing to tell them apart.
    for run in s.runs:
        print(f"run {run.group_name}: {run.provenance.get('device', '')} on "
              f"{run.provenance.get('hostname', '')}, "
              f"{run.provenance.get('timestamp', '')}")
        for rec in run.surveys:
            a = rec.archive
            print(f"  chart {rec.chart} {rec.gene}: n_filled={a.n_filled}  "
                  f"best_logL={a.best_logL():.2f}  cell={rec.cell:g}  "
                  f"halted={rec.halted}  halt_iter={rec.halt_iter}")
            f = s.fidelity_of(run, rec)
            if f is not None:
                how = "exact" if f.exact else f"from {f.rows} sampled elites"
                print(f"    fidelity: T={f.trustworthiness:.3f}  "
                      f"C={f.continuity:.3f} ({how}, k={f.k})  "
                      f"kept={f.squared_distance_kept:.3f}  "
                      f"z median={f.z_median:.3f}  z p90={f.z_p90:.3f}  "
                      f"in cell={f.cell_ratio:.3f} ({f.cell_pairs} pairs)")
    if not s.runs:
        print("no runs: this file holds a framework nobody has surveyed in yet")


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


def _spec_and_batch_from_flags(args):
    """Build a framework spec and a batch from alignment paths and flags.

    A label is the file stem, or ``gene-N`` under ``--relabel gene-N``.  Each
    ``--chart`` names three anchor labels, separated by commas.  Without one,
    the first three labels make a single chart.  ``--gene`` names the genes to
    survey on every chart, and defaults to the whole pool.
    """
    from hifuku.batch import Batch, WorkSpec
    from hifuku.framework import FrameworkSpec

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
                "alignments were given; add more or name a batch file")
        anchor_sets = [tuple(labels[:3])]
    genes = list(args.gene) if args.gene else list(labels)

    spec = FrameworkSpec(
        alignments=pool, charts=anchor_sets, model=args.model, w=args.w,
        min_occupancy=getattr(args, "min_occupancy", MIN_TAXON_OCCUPANCY),
        metric=getattr(args, "metric", DEFAULT_METRIC))
    batch = Batch(
        framework=spec, label=getattr(args, "label", None) or "",
        work=[WorkSpec(chart=i, genes=genes)
              for i in range(len(anchor_sets))],
        params=_param_overrides(args, _archive_params_cls()),
        gpu_params=_param_overrides(args, _gpu_params_cls()))
    return spec, batch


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


def _load_pool(paths, labels, model_name,
               min_occupancy=MIN_TAXON_OCCUPANCY):
    """Load alignments into one namespace and build an NJ tree for each.

    The same step ``Framework.build`` performs, with the same
    ``min_occupancy``, so that the charts are chosen on the anchor trees the
    survey builds.  Chart selection needs trees and not paths, so that
    ``hifuku.charts`` stays a pure function of trees and distances.
    """
    from hifuku.alignment import load_alignment, peek_seq_type
    from hifuku.nj import nj_tree
    from hifuku.taxa import TaxonTable

    tt = TaxonTable()
    alignments = [load_alignment(str(p), tt) for p in paths]
    _model, model_label = _resolve_model(model_name, peek_seq_type(str(paths[0])))
    # The file name names the gene here, so a warning about one alignment says
    # which of them it came from.
    trees = [nj_tree(a, tt, label=Path(p).stem, min_occupancy=min_occupancy)
             for a, p in zip(alignments, paths)]
    return tt, trees, model_label


@dataclass(frozen=True)
class ChartChoice:
    """What choosing the charts produced, for the commands that then use it.

    Each caller reads a different part: writing the framework file needs the
    recipe and the batch, reporting needs the table and the chosen rows, and
    only the charts command needs the search. Naming them keeps a caller from
    depending on their order, and lets a later field reach the one caller that
    wants it.

    Attributes
    ----------
    spec : FrameworkSpec
        The recipe: the alignments, the charts, and the settings that fix the
        coordinates.
    batch : Batch
        Which genes go on which chart.
    table : ChartTable
        The candidate table the charts were chosen from. For a searched
        framework this is the chosen pool's table, not the whole gene set's.
    chosen : numpy.ndarray
        The rows of ``table.triples`` that became charts.
    search : SearchResult or None
        What the anchor search did, or ``None`` when every alignment was an
        anchor and no search ran.
    """

    spec: object
    batch: object
    table: object
    chosen: object
    search: object = None


def _select_charts(args, paths, labels):
    """Measure every candidate chart, choose a set, and split the result.

    The anchors become a framework spec and the gene assignment becomes a batch,
    because a chart is a coordinate system and the genes put on it are work done
    inside one.

    The alignments are taken in the sorted order of their labels, which is the
    order ``Framework.build`` reads them in.  The chart selection and the
    gene assignment break ties by position, and the order of a chart's anchors
    fixes which corner is which, so alignments taken in the order they were
    given would make the charts depend on that order: two orders of one set of
    files could choose different charts, or one chart mirrored.

    ``--metric quartet`` computes the scale constant k_F of the quartet metric
    from the tree of every gene before the chart search.  The spec records the
    metric and k_F, so ``Framework.build`` uses the same value.
    """
    from hifuku.batch import Batch, WorkSpec
    from hifuku.charts import assign_genes, chart_table
    from hifuku.framework import FrameworkSpec
    from hifuku.metric import BranchScoreMetric, QuartetMetric

    pairs = sorted(zip(labels, paths), key=lambda pair: pair[0])
    labels = [label for label, _path in pairs]
    paths = [path for _label, path in pairs]
    occupancy = getattr(args, "min_occupancy", MIN_TAXON_OCCUPANCY)
    _tt, trees, _model_label = _load_pool(paths, labels, args.model,
                                          min_occupancy=occupancy)
    metric_name = getattr(args, "metric", DEFAULT_METRIC)
    if metric_name == "quartet":
        metric = QuartetMetric.from_anchors(trees, labels=labels)
        quartet = dict(metric="quartet", quartet_k=metric.k)
    else:
        metric = BranchScoreMetric(w=args.w)
        quartet = dict(metric="branch_score")
    selection = _selection_params_cls().resolve(
        _param_overrides(args, _selection_params_cls()))

    result = None
    if getattr(args, "anchors", None) is not None:
        from hifuku.framework_search import search_frameworks

        result = search_frameworks(
            trees, labels, metric, k=args.anchors, draws=args.draws,
            quantile=args.quantile, confidence=args.confidence,
            seed=args.seed, tol=selection.tol, q_min=selection.q_min,
            b_frac_min=selection.b_frac_min)
        table, chosen = result.table, result.chosen
        anchor_sets, gene_sets = result.anchors, result.genes
    else:
        table = chart_table(trees, labels, metric)
        chosen = table.select(tol=selection.tol, q_min=selection.q_min,
                              b_frac_min=selection.b_frac_min)
        anchor_sets, gene_sets = assign_genes(table, chosen)

    spec = FrameworkSpec(
        alignments=dict(zip(labels, (str(p) for p in paths))),
        charts=anchor_sets, model=args.model, w=args.w,
        min_occupancy=occupancy, **quartet)
    batch = Batch(
        framework=spec, label=getattr(args, "label", None) or "",
        work=[WorkSpec(chart=i, genes=names)
              for i, names in enumerate(gene_sets)],
        params=_param_overrides(args, _archive_params_cls()),
        gpu_params=_param_overrides(args, _gpu_params_cls()))
    return ChartChoice(spec=spec, batch=batch, table=table, chosen=chosen,
                       search=result)


def _cmd_framework_write(args):
    """Write a framework recipe from alignment paths and the chart flags.

    Nothing is read and no tree is built.  A recipe is text, and turning it into
    a coordinate system is what ``framework build`` does, which is the step that
    costs minutes.
    """
    from hifuku.framework import FrameworkSpec

    paths = args.alignments
    labels = _labels_for(paths, args.relabel)
    if args.chart:
        anchor_sets = [tuple(c.split(",")) for c in args.chart]
    else:
        if len(labels) < 3:
            raise SystemExit(
                f"error: a chart needs three anchors, and only {len(labels)} "
                "alignments were given")
        anchor_sets = [tuple(labels[:3])]
    if args.chart_label and len(args.chart_label) != len(anchor_sets):
        raise SystemExit(
            f"error: {len(args.chart_label)} chart labels were given for "
            f"{len(anchor_sets)} charts; give one for each or none at all")
    try:
        spec = FrameworkSpec(
            alignments=dict(zip(labels, (str(p) for p in paths))),
            charts=anchor_sets, chart_labels=list(args.chart_label),
            model=args.model, w=args.w, min_occupancy=args.min_occupancy,
            metric=args.metric)
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    spec.to_toml(args.out)
    print(f"wrote {args.out}: {len(spec.charts)} charts over "
          f"{len(labels)} alignments.")
    for anchors, label in zip(spec.charts, spec.chart_labels):
        print(f"  {label}: {'/'.join(anchors)}")


def _cmd_framework_build(args):
    """Build a framework recipe into a project file that holds no runs yet."""
    from hifuku.framework import Framework, FrameworkSpec
    from hifuku.survey_io import Survey

    try:
        framework = Framework.build(FrameworkSpec.from_toml(args.spec))
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    survey = Survey(framework=framework, label=args.project or "",
                    description=args.description)
    try:
        survey.save(args.out, device="cpu", author=args.author)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"wrote {args.out}: framework {framework.digest()[:12]}, "
          f"{len(framework.charts)} charts, {framework.n_taxa} taxa, no runs.")
    print(f"  built in {framework.wall_seconds:.1f} s; "
          f"survey into it with 'hifuku survey BATCH.toml {args.out}'")


def _cmd_verify(args):
    """Check every digest of a survey file, and replay the legs named."""
    from hifuku.replay import replay_record
    from hifuku.seal import ProvenanceError
    from hifuku.survey_io import Survey

    try:
        survey = Survey.load(args.file, verify=False)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    problems = survey.verify()
    n_records = sum(len(run.surveys) for run in survey.runs)
    for problem in problems:
        print(f"  {problem}")
    print(f"{args.file}: {len(survey.runs)} runs, {n_records} records, "
          f"{len(problems)} problems")

    failed = bool(problems)
    for target in args.replay:
        parts = target.split(":")
        if len(parts) not in (2, 3):
            print(f"error: give a replay as RUN:GENE or RUN:GENE:CHART, not "
                  f"{target!r}", file=sys.stderr)
            sys.exit(2)
        chart = int(parts[2]) if len(parts) == 3 else 0
        try:
            replay = replay_record(survey, parts[0], parts[1], chart,
                                   data_dirs=args.data)
        except (ProvenanceError, KeyError, ValueError) as exc:
            print(f"  replay {target}: not replayed: {exc}")
            failed = True
            continue
        if replay.matches:
            print(f"  replay {target}: ends in the recorded state "
                  f"{replay.recorded[:12]}")
        else:
            elites = ("the same elites" if
                      replay.recorded_result == replay.replayed_result
                      else "other elites")
            if replay.differs:
                elites += f"; a different {' and '.join(replay.differs)}"
            print(f"  replay {target}: ends in state {replay.replayed[:12]}, "
                  f"and the record holds {replay.recorded[:12]} ({elites})")
            failed = True
    sys.exit(1 if failed else 0)


def _cmd_merge(args):
    """Combine survey files that share a framework."""
    from hifuku.merge import duplicate_report, merge
    from hifuku.survey_io import Survey

    try:
        merge(args.inputs, args.output, link=args.link, label=args.project,
              description=args.description)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    survey = Survey.load(args.output)
    print(f"wrote {args.output}: {len(survey.runs)} runs, "
          f"{survey.index().height} surveys.")
    if args.link:
        print("  not self-contained: the runs are links, so this file reads "
              "only while every source stays where it is.")
    if args.report:
        print()
        print(duplicate_report(survey.index()))


def _cmd_survey(args):
    """Execute the survey command from a batch file or from alignment paths."""
    from hifuku.batch import Batch
    from hifuku.framework import Framework
    from hifuku.survey_io import Survey, SurveyRun

    device = _resolve_device(args.device)

    inputs = args.alignments
    try:
        if len(inputs) == 1 and str(inputs[0]).endswith(".toml"):
            batch = Batch.from_toml(inputs[0])
            spec = batch.resolve_framework()
            # A flag wins over the batch file.
            batch.params = {**batch.params,
                            **_param_overrides(args, _archive_params_cls())}
            batch.gpu_params = {**batch.gpu_params,
                                **_param_overrides(args, _gpu_params_cls())}
            if args.label:
                batch.label = args.label
        else:
            spec, batch = _spec_and_batch_from_flags(args)
        if device == "cpu":
            batch.gpu_params = {}
        # An output file that already exists is authoritative about the
        # coordinates.  Its framework is read rather than rebuilt, which saves
        # a neighbor-joining pass per alignment, and the batch is checked
        # against it so that the saving cannot quietly substitute one
        # coordinate system for another.
        existing = Path(args.output).exists()
        survey = Survey.load(args.output) if existing else None
        if existing:
            survey.framework.check_spec(spec)
            framework = survey.framework
        else:
            framework = Framework.build(spec)
        # The project file is where a batch that resumes finds its parents.
        run = SurveyRun.prepare(batch, framework, device=device, survey=survey,
                                data_dirs=args.data)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    for task in run.tasks:
        record = run.execute(task, monitor=None if args.progress else False)
        # The engine may have sized this gene to the device, so say what it ran
        # at.  Two genes of one batch can differ, and a reader comparing their
        # elite counts needs to know which shape produced each.
        # Flushed, because a log that holds both streams otherwise collects
        # every one of these at the end.  Redirected to a file, stdout is block
        # buffered and stderr is not, so the progress lines arrive as they happen
        # and the summaries wait for the buffer to fill or the process to exit.
        print(f"  {task.gene}: {record.n_walkers} walkers, checkpoint every "
              f"{record.checkpoint_every}, {record.archive.n_filled} elites "
              f"in {record.wall_seconds:.0f} s", flush=True)
    finished = run.finish(author=args.author)
    if not existing:
        survey = Survey(framework=framework, runs=[finished],
                        label=args.project or "",
                        description=args.description)
    if args.fidelity:
        _report_fidelity(survey, [finished])
    try:
        if existing:
            survey.append_run(args.output, finished)
        else:
            survey.save(args.output, device=device, author=args.author)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    n_elites = sum(rec.archive.n_filled for rec in finished.surveys)
    print(f"{'appended to' if existing else 'wrote'} {args.output}: "
          f"{len(run.tasks)} surveys, {len(framework.charts)} charts, "
          f"{n_elites} elites.")
    print(f"  project {survey.label!r}, run {finished.label!r}; "
          f"the file now holds {len(survey.runs)} runs")


def _optional_float(text):
    """Parse a float, or ``none`` for a parameter that turns a gate off."""
    if text.lower() in ("none", "null", ""):
        return None
    return float(text)


def _width_or_auto(text):
    """Parse a width, or ``auto`` to take it from the chart and the gene.

    The cell, the origin and the extent are set by the metric rather than by
    the caller: a cell wider than the step one nearest-neighbor interchange
    makes is a cell the survey cannot leave, and the reachable part of the chart
    is bounded.  A width given here overrides that.
    """
    from hifuku.params import AUTO
    if text.lower() == AUTO:
        return AUTO
    return float(text)


def _count_or_auto(text):
    """Parse a count, or ``auto`` to leave the value to the engine.

    An engine that can measure what it holds sizes such a value to the machine
    and to the gene under survey.  A count given here is law, and a run that
    cannot hold it is refused rather than quietly given a smaller one.
    """
    from hifuku.params import AUTO
    if text.lower() == AUTO:
        return AUTO
    return int(text)


def _search_report(result, gene_count: int) -> str:
    """What the search did, in lines a reader can act on.

    The claim is about rank.  The sample says where the chosen pool stands
    among all the pools, and it says nothing about how much better the best
    pool would be, so the wording never calls this the best framework.
    """
    from hifuku.constants import FRAMEWORK_SCORE_QUANTILE

    anchors = len(result.pool)
    share = 100.0 * anchors / gene_count if gene_count else 0.0
    lines = []
    if result.exhaustive:
        lines.append(
            f"  scored every one of the {result.draws} pools of {anchors} "
            f"anchors, so these are the best of them.")
    else:
        lines.append(
            f"  scored {result.draws} pools of {anchors} anchors drawn at "
            f"random. The pool chosen ranks in the best "
            f"{result.quantile:.0%} of all pools, with "
            f"{result.confidence:.0%} probability.")
        lines.append(
            "  How much better the best pool would be is not part of that "
            "claim.")
    lines.append(
        f"  Its score is {result.score:.4f}, the "
        f"{round(FRAMEWORK_SCORE_QUANTILE * 100)}th percentile of how flatly "
        f"each gene sits on its chart. Lower is better.")
    if result.heuristic_won:
        lines.append(
            "  A pool chosen to spread over the gene set scored as well, so "
            "the draws found nothing it would not have.")
    elif math.isfinite(result.heuristic_score):
        lines.append(
            f"  A pool chosen to spread over the gene set scored "
            f"{result.heuristic_score:.4f}, which the draws beat.")
    if result.discarded:
        was = "pool was" if result.discarded == 1 else "pools were"
        lines.append(
            f"  A further {result.discarded} {was} drawn and discarded, for "
            f"making no usable chart or leaving a gene on none of its charts. "
            f"Each was replaced, so it is not part of the sample above.")
    lines.append(
        f"  The {anchors} anchors are {share:.0f}% of the {gene_count} genes, "
        f"and they are scored along with the rest.")
    if result.loose_frame:
        lines.append(
            "  Part of the anchor set is free to turn: read each chart on its "
            "own rather than stitched.")
    return "\n".join(lines)


def _add_search_flags(parser) -> None:
    """Flags that search for the anchors instead of using every alignment.

    Without ``--anchors`` every alignment is an anchor, which is what the
    command has always done.  With it, the anchors are drawn from the
    alignments and the rest are charted on them.
    """
    from hifuku.constants import SEARCH_CONFIDENCE, SEARCH_QUANTILE

    group = parser.add_argument_group("searching for the anchors")
    group.add_argument("--anchors", type=int, default=None, metavar="K",
                       help="how many of the alignments anchor the charts. "
                            "Left out, every alignment is an anchor, which "
                            "costs about the fifth power of their number and "
                            "gives a chart for roughly every two or three of "
                            "them. Set it to a few dozen for a large gene set")
    group.add_argument("--draws", type=int, default=None, metavar="M",
                       help="how many candidate anchor pools to score; "
                            "defaults to what --quantile and --confidence ask "
                            "for")
    group.add_argument("--quantile", type=float, default=SEARCH_QUANTILE,
                       metavar="Q",
                       help=f"the fraction of all pools the chosen one is "
                            f"claimed to rank in (default {SEARCH_QUANTILE})")
    group.add_argument("--confidence", type=float, default=SEARCH_CONFIDENCE,
                       metavar="C",
                       help=f"the probability of that claim "
                            f"(default {SEARCH_CONFIDENCE})")
    group.add_argument("--seed", type=int, default=0,
                       help="fixes the draws, so a search repeats")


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

    readers = {"int": int, "float": float, "str": str,
               "float | None": _optional_float,
               "int | str": _count_or_auto, "float | str": _width_or_auto}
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


def _exit_with_error(exc, args):
    """Print an error and exit with status 1.

    When the quartet metric finds no usable chart, the message also says that
    the branch score can chart the data.
    """
    from hifuku.charts import NoUsableChartError
    print(f"error: {exc}", file=sys.stderr)
    if isinstance(exc, NoUsableChartError) and args.metric == "quartet":
        print("The quartet metric needs genes that share more taxa. "
              "Use --metric branch_score to chart these genes.",
              file=sys.stderr)
    sys.exit(1)


def _cmd_charts(args):
    """Execute the charts command: choose charts and write the two files.

    The framework file holds the anchors and the settings that fix the
    coordinates; the batch file holds which genes go on which chart.  Splitting
    them is what lets a second batch be run later on the same coordinates.
    """
    paths = args.alignments
    labels = _labels_for(paths, args.relabel)
    try:
        choice = _select_charts(args, paths, labels)
        spec, batch, result = choice.spec, choice.batch, choice.search
    except (ValueError, KeyError) as exc:
        _exit_with_error(exc, args)

    out = Path(args.out)
    batch_path = Path(args.batch) if getattr(args, "batch", None) \
        else out.with_name(f"{out.stem}-batch{out.suffix}")
    from hifuku.framework import search_toml_lines
    spec.to_toml(out, extra_lines=None if result is None
                 else search_toml_lines(result))
    batch.framework = out.name
    batch.label = batch.label or out.stem
    batch.to_toml(batch_path)

    error = choice.table.reconstruction_error(choice.chosen)
    print(f"wrote {out} and {batch_path}: {len(spec.charts)} charts over "
          f"{len(labels)} alignments, reconstruction error {error:.4f}.")
    if result is not None:
        print(_search_report(result, len(labels)))
    for unit in batch.work:
        anchors = spec.charts[unit.chart]
        print(f"  chart {'/'.join(anchors)}: {', '.join(unit.genes)}")


def _cmd_run(args):
    """Execute the run command: choose charts, then survey them."""
    from hifuku.framework import Framework
    from hifuku.survey_io import Survey, SurveyRun

    device = _resolve_device(args.device)
    paths = args.alignments
    labels = _labels_for(paths, args.relabel)
    try:
        choice = _select_charts(args, paths, labels)
        spec, batch = choice.spec, choice.batch
        if device == "cpu":
            batch.gpu_params = {}
        if args.save_plan:
            out = Path(args.save_plan)
            batch_path = out.with_name(f"{out.stem}-batch{out.suffix}")
            spec.to_toml(out)
            batch.framework = out.name
            batch.label = batch.label or out.stem
            batch.to_toml(batch_path)
            print(f"wrote {out} and {batch_path}: {len(spec.charts)} charts.")
        framework = Framework.build(spec)
        run = SurveyRun.prepare(batch, framework, device=device)
    except (ValueError, KeyError) as exc:
        _exit_with_error(exc, args)

    for task in run.tasks:
        run.execute(task, monitor=None if args.progress else False)
    survey = Survey(framework=framework, runs=[run.finish(author=args.author)],
                    label=args.project or "", description=args.description)
    if args.fidelity:
        _report_fidelity(survey, survey.runs)
    try:
        survey.save(args.output, device=device, author=args.author)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
    n_elites = sum(rec.archive.n_filled for _run, rec in survey.records())
    print(f"wrote {args.output}: {len(run.tasks)} surveys, "
          f"{len(framework.charts)} charts, {n_elites} elites.")
    print(f"  project {survey.label!r}, run {survey.runs[0].label!r}")
    if not args.save_plan:
        print("  (pass --save-plan to record which charts were chosen)",
              file=sys.stderr)


_ENGINE_LABEL = {"cpu": "CPU", "cuda": "CUDA", "wgsl": "WGSL"}


def _resolve_device(name):
    """Choose the engine for ``--device``, and check a WebGPU device before
    any work.

    ``auto`` takes CUDA when it is there, then a hardware WebGPU adapter, then
    the CPU, and names the engine it takes.  A machine without a GPU engine is
    a normal case, so that line is not a warning.  An explicit ``cuda`` falls
    back to the CPU only, with a warning, because the user asked for CUDA.  A
    WGSL engine that cannot run stops the command with one line, rather than
    with a traceback after the framework is built.  A software adapter, which
    runs the kernels on the CPU, gives a warning.
    """
    from hifuku import system
    if name == "auto":
        chosen = system.auto_engine()
        if chosen.name == "cpu":
            print("Using the CPU engine. No GPU engine can run on this machine; "
                  "hifuku info shows each engine.", file=sys.stderr)
        else:
            print(f"Using the {_ENGINE_LABEL[chosen.name]} engine on "
                  f"{chosen.note}.", file=sys.stderr)
        return chosen.name
    if name == "cuda":
        cuda = system.cuda_status()
        if cuda.usable:
            return "cuda"
        print(f"warning: --device cuda was given, but the CUDA engine {cuda.note}. "
              f"Using the CPU engine; hifuku info shows each engine.",
              file=sys.stderr)
        return "cpu"
    if name == "wgsl":
        wgsl = system.wgsl_status()
        if not wgsl.usable:
            print(f"error: the WGSL engine {wgsl.note}", file=sys.stderr)
            sys.exit(1)
        if wgsl.software:
            print(f"warning: the WGSL engine runs on {wgsl.note}; a survey will "
                  f"be slow.", file=sys.stderr)
    return name


def _cmd_info(args) -> None:
    from hifuku import system
    print(system.report())


def _show_warning(message, category, filename, lineno, file=None, line=None):
    """Print a warning as one line, ``warning: <message>``.

    Python's default format adds the file, the line number, the category and
    a line of source, which reads as a crash to a user of the command line.
    """
    print(f"warning: {message}", file=file or sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="hifuku",
        description="Phylogenetic tree-space survey by likelihood.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")
    # Each command takes --threads.
    threads = argparse.ArgumentParser(add_help=False)
    threads.add_argument("--threads", type=int, default=None, metavar="N",
                         help=_THREADS_HELP)

    from hifuku.constants import METRIC_W, MIN_TAXON_OCCUPANCY
    p = sub.add_parser(
        "survey", parents=[threads],
        help="Survey genes onto charts, from a plan file or from alignments.")
    p.add_argument("alignments", nargs="+",
                   help="a batch file (.toml), or the FASTA alignments to pool")
    p.add_argument("output", help="output survey file (.h5)")
    p.add_argument("--model", default="auto",
                   choices=["auto", "jc69", "lg", "wag", "jtt"])
    p.add_argument("--device", default="auto",
                   choices=["auto", "cpu", "cuda", "wgsl"], help=_DEVICE_HELP)
    p.add_argument("--w", type=float, default=METRIC_W,
                   help="topology weight of the tree metric, in [0, 1]")
    p.add_argument("--metric", default=DEFAULT_METRIC,
                   choices=["branch_score", "quartet"], help=_METRIC_HELP)
    p.add_argument("--min-occupancy", type=float, default=MIN_TAXON_OCCUPANCY,
                   metavar="FRAC", help=_OCCUPANCY_HELP)
    p.add_argument("--chart", action="append", default=[], metavar="A,B,C",
                   help="three anchor labels for one chart; repeat for more")
    p.add_argument("--gene", action="append", default=[], metavar="LABEL",
                   help="a gene to survey on every chart; repeat for more")
    p.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    p.add_argument("--author", default=None)
    p.add_argument("--label", default=None,
                   help="a name for this run inside the survey file; "
                        "defaults to the batch file's name, or the project's")
    p.add_argument("--project", default=None,
                   help="a name for the survey file as a whole; "
                        "defaults to the output file's name")
    p.add_argument("--description", default="")
    p.add_argument("--data", action="append", default=[], metavar="DIR",
                   help=_DATA_HELP)
    p.add_argument("--progress", action="store_true",
                   help="report survey statistics to stderr while running")
    p.add_argument("--no-fidelity", action="store_false", dest="fidelity",
                   help=_FIDELITY_HELP)
    _add_parameter_flags(p)
    p.set_defaults(func=_cmd_survey)

    from hifuku.params import ArchiveParams, GpuParams, SelectionParams

    pc = sub.add_parser(
        "charts", parents=[threads],
        help="Choose anchor charts from a pool of alignments and write a plan.")
    pc.add_argument("alignments", nargs="+", help="the FASTA alignments to pool")
    pc.add_argument("--out", required=True, metavar="FRAMEWORK.toml",
                    help="framework file to write, holding the chosen anchors")
    pc.add_argument("--batch", default=None, metavar="BATCH.toml",
                    help="batch file to write, holding the gene assignment; "
                         "defaults to the framework name with '-batch' added, "
                         "and 'hifuku survey' consumes it")
    pc.add_argument("--model", default="auto",
                    choices=["auto", "jc69", "lg", "wag", "jtt"])
    pc.add_argument("--w", type=float, default=METRIC_W,
                    help="topology weight of the tree metric, in [0, 1]")
    pc.add_argument("--metric", default=DEFAULT_METRIC,
                    choices=["branch_score", "quartet"], help=_METRIC_HELP)
    pc.add_argument("--min-occupancy", type=float,
                    default=MIN_TAXON_OCCUPANCY, metavar="FRAC",
                    help=_OCCUPANCY_HELP)
    pc.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    pc.add_argument("--description", default="")
    _add_search_flags(pc)
    _add_parameter_flags(pc, ((SelectionParams, "selection thresholds"),))
    pc.set_defaults(func=_cmd_charts)

    pr = sub.add_parser(
        "run", parents=[threads],
        help="Choose charts and survey them in one step.")
    pr.add_argument("alignments", nargs="+", help="the FASTA alignments to pool")
    pr.add_argument("output", help="output survey file (.h5)")
    pr.add_argument("--model", default="auto",
                    choices=["auto", "jc69", "lg", "wag", "jtt"])
    pr.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "wgsl"], help=_DEVICE_HELP)
    pr.add_argument("--w", type=float, default=METRIC_W,
                    help="topology weight of the tree metric, in [0, 1]")
    pr.add_argument("--metric", default=DEFAULT_METRIC,
                    choices=["branch_score", "quartet"], help=_METRIC_HELP)
    pr.add_argument("--min-occupancy", type=float,
                    default=MIN_TAXON_OCCUPANCY, metavar="FRAC",
                    help=_OCCUPANCY_HELP)
    pr.add_argument("--relabel", default="stems", choices=["stems", "gene-N"])
    pr.add_argument("--author", default=None)
    pr.add_argument("--label", default=None,
                    help="a name for this run inside the survey file")
    pr.add_argument("--project", default=None,
                    help="a name for the survey file as a whole; "
                         "defaults to the output file's name")
    pr.add_argument("--description", default="")
    pr.add_argument("--progress", action="store_true",
                    help="report survey statistics to stderr while running")
    pr.add_argument("--save-plan", default=None, metavar="PLAN.toml",
                    dest="save_plan",
                    help="write the chosen charts, so the run can be repeated")
    pr.add_argument("--no-fidelity", action="store_false", dest="fidelity",
                    help=_FIDELITY_HELP)
    _add_parameter_flags(pr, ((ArchiveParams, "survey parameters"),
                              (GpuParams, "device parameters"),
                              (SelectionParams, "selection thresholds")))
    pr.set_defaults(func=_cmd_run)

    # The framework command has two verbs, 'write' and 'build', rather than a
    # bare form that takes alignments directly.  A bare form would have to
    # accept a list of file names, and the parser would then have no way to
    # tell whether the word "build" was the second verb or the name of the
    # first alignment.  Naming both verbs removes the guess.
    pf = sub.add_parser(
        "framework",
        help="Write a coordinate system, or build one into a project file.")
    pf_sub = pf.add_subparsers(dest="framework_command", metavar="<verb>")

    pfw = pf_sub.add_parser(
        "write", parents=[threads],
        help="Write a framework recipe from a pool of alignments.")
    pfw.add_argument("alignments", nargs="+",
                     help="the FASTA alignments to pool")
    pfw.add_argument("--out", required=True, metavar="FRAMEWORK.toml")
    pfw.add_argument("--chart", action="append", default=[], metavar="A,B,C",
                     help="three anchor labels for one chart; repeat for more")
    pfw.add_argument("--chart-label", action="append", default=[],
                     metavar="NAME", dest="chart_label",
                     help="a name for one chart, in the order the charts are "
                          "given; without one a chart is named for its anchors")
    pfw.add_argument("--model", default="auto",
                     choices=["auto", "jc69", "lg", "wag", "jtt"])
    pfw.add_argument("--w", type=float, default=METRIC_W,
                     help="topology weight of the tree metric, in [0, 1]")
    pfw.add_argument("--metric", default=DEFAULT_METRIC,
                     choices=["branch_score", "quartet"], help=_METRIC_HELP)
    pfw.add_argument("--min-occupancy", type=float,
                     default=MIN_TAXON_OCCUPANCY, metavar="FRAC",
                     help=_OCCUPANCY_HELP)
    pfw.add_argument("--relabel", default="stems",
                     choices=["stems", "gene-N"])
    pfw.set_defaults(func=_cmd_framework_write)

    pfb = pf_sub.add_parser(
        "build", parents=[threads],
        help="Build a framework recipe into a project file holding no runs.")
    pfb.add_argument("spec", metavar="FRAMEWORK.toml")
    pfb.add_argument("--out", required=True, metavar="PROJECT.h5")
    pfb.add_argument("--project", default=None,
                     help="a name for the project file; "
                          "defaults to the output file's name")
    pfb.add_argument("--description", default="")
    pfb.add_argument("--author", default=None)
    pfb.set_defaults(func=_cmd_framework_build)

    pm = sub.add_parser(
        "merge", parents=[threads],
        help="Combine survey files that share a framework.")
    pm.add_argument("output", metavar="OUT.h5")
    pm.add_argument("inputs", nargs="+", metavar="IN.h5")
    pm.add_argument("--link", action="store_true",
                    help="link the runs instead of copying them; the result is "
                         "not self-contained and reads only while every source "
                         "stays where it is")
    pm.add_argument("--report", action="store_true",
                    help="print what was surveyed more than once")
    pm.add_argument("--project", default=None,
                    help="a name for the merged file; "
                         "defaults to the output file's name")
    pm.add_argument("--description", default="")
    pm.set_defaults(func=_cmd_merge)

    p_info = sub.add_parser(
        "info", parents=[threads],
        help="Print this machine, the engines that can run on it, and the "
             "installed packages.")
    p_info.set_defaults(func=_cmd_info)

    p_inspect = sub.add_parser(
        "inspect", parents=[threads],
        help="Print a summary of a survey file.")
    p_inspect.add_argument("file", help="survey HDF5 written by 'hifuku survey'")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_verify = sub.add_parser(
        "verify", parents=[threads],
        help="Check every seal, run id and link of a survey file, and replay "
             "the legs named.")
    p_verify.add_argument("file", help="survey HDF5 written by 'hifuku survey'")
    p_verify.add_argument(
        "--replay", action="append", default=[], metavar="RUN:GENE[:CHART]",
        help="run this leg again from its parent's stored state, or from the "
             "seed, and compare where it ends; RUN is a run label or id; "
             "repeatable")
    p_verify.add_argument("--data", action="append", default=[], metavar="DIR",
                          help=_DATA_HELP)
    p_verify.set_defaults(func=_cmd_verify)

    return parser


def main(argv: "list[str] | None" = None) -> None:
    """Entry point for the ``hifuku`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help(sys.stderr)
        sys.exit(1)
    if args.threads is not None:
        if args.threads < 1:
            parser.error(f"--threads must be at least 1, not {args.threads}")
        from hifuku.threads import set_threads
        set_threads(args.threads)
    import warnings
    with warnings.catch_warnings():
        warnings.showwarning = _show_warning
        func(args)


if __name__ == "__main__":
    main()
