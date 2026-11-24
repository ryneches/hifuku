import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # The QD-score halt on the move-mix surveys

    This notebook reads the NCLDV move-mix surveys, each continued past its halt
    to four times the variations at the halt. Figure 1 shows how the hypsometric
    curve of each survey's archive changes through the whole run. Figure 2 shows
    the halt on the growth exponent of the QD-score, which is the default halt of
    a hifuku survey.
    """)
    return


@app.cell(hide_code=True)
def analysis_functions():
    import re

    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from matplotlib.lines import Line2D
    from matplotlib.ticker import (FuncFormatter, MaxNLocator,
                                   MultipleLocator)
    from hifuku.analysis import explored_edge
    from hifuku.params import ArchiveParams
    from hifuku.replay import replay_record
    from hifuku.survey_io import Survey
    from hifuku.utils import barycentric_to_cartesian

    # The analysis of a move-mix run, as functions, so that every dataset is read,
    # checked, summarized and drawn the same way.


    def read_surveys(*runs):
        """Every project file of the given run directories, by directory and stem.

        A run directory holds one project file per replicate survey, or one
        project.h5 that holds every survey.  Every file is read with its seals checked, so a
        damaged or edited file stops here.
        """
        return {f"{_run.name}/{_path.stem}": Survey.load(_path)
                for _run in runs for _path in sorted(_run.glob("*.h5"))}


    def segment_table(projects):
        """One row per segment: its file, label, segment number, size and halt.

        A run past the stop is not a segment, and has no row.
        """
        return (pl.concat([
                    _project.index()
                    .select("label", "gene", "n_filled", "best_logL",
                            "converged", "n_iters", "seed", "n_walkers",
                            "checkpoint_every")
                    .with_columns(pl.lit(_file).alias("file"))
                    for _file, _project in projects.items()])
                .with_columns(pl.col("label").str.extract(r"L(\d+)$")
                              .cast(pl.Int64).alias("segment"))
                .filter(pl.col("segment").is_not_null())
                .sort("file", "segment"))


    #: A label reads <gene>__m<mix>-s<seed>-L<segment>, or m<mix>-s<seed>-L<segment>
    #: in runs made before labels carried the gene.  L numbers the segment.
    _LABEL = re.compile(r"(?:.+__)?m(\d+)-s(\d+)-L(\d+)$")

    #: A continuation reads <gene>__m<mix>-s<seed>-C<factor>.  It is one run, made
    #: with the halt off from the segment that halted, to <factor> times the
    #: variations at the halt.
    _CONTINUATION = re.compile(r"(?:.+__)?m(\d+)-s(\d+)-C(\d+)$")

    #: A post-stop segment reads <gene>__m<mix>-s<seed>-P<k>.  A survey runs a
    #: fixed number of them after it halts or reaches its cap, each with the halt
    #: off and each restarting from the one before.
    _POST = re.compile(r"(?:.+__)?m(\d+)-s(\d+)-P(\d+)$")


    def segment_runs(project):
        """The segments of a survey's project file, in order of their numbers."""
        return sorted((_r for _r in project.runs if _LABEL.match(_r.label)),
                      key=lambda _r: int(_LABEL.match(_r.label).group(3)))


    def continuation_runs(project):
        """The runs of a survey past its stop, in order.

        These are the post-stop segments, ordered by number, or the one
        continuation run.  The list is empty for a survey that has neither.
        """
        _post = sorted((_r for _r in project.runs if _POST.match(_r.label)),
                       key=lambda _r: int(_POST.match(_r.label).group(3)))
        if _post:
            return _post
        return [_r for _r in project.runs if _CONTINUATION.match(_r.label)]


    def continuation_run(project):
        """The last run of a survey past its stop, or None if it has none."""
        _runs = continuation_runs(project)
        return _runs[-1] if _runs else None


    def build_curves(projects):
        """One row per checkpoint of every replicate survey, after checking each.

        A survey runs in segments by checkpoint and restart.  The gene is read from
        the record, and the mix, seed and segment from the label; the segment
        becomes a number, so segments sort as numbers.  Each segment's history
        carries the rows of the segment it restarted from, so the last segment
        holds the whole curve.  The runs past the stop are left out.  The
        continuity of the segments is checked, not assumed: every segment must
        restart from the segment before it, and its history must begin with that
        segment's history.  Two files holding the same gene, mix and seed are
        refused, not merged.
        """
        _surveys, _anchors, _owner = {}, set(), {}
        for _file, _project in projects.items():
            _anchors |= set(_project.framework.charts[0].anchors)
            for _run in _project.runs:
                if (_CONTINUATION.match(_run.label)
                        or _POST.match(_run.label)):
                    continue
                _mix, _seed, _segment = map(int, _LABEL.match(_run.label).groups())
                _key = (_run.surveys[0].gene, _mix, _seed)
                if _owner.setdefault(_key, _file) != _file:
                    raise ValueError(f"{_key} is a survey in both "
                                     f"{_owner[_key]} and {_file}")
                _surveys.setdefault(_key, []).append((_segment, _run))

        _rows = []
        for (_gene, _mix, _seed), _segments in sorted(_surveys.items()):
            _segments.sort(key=lambda _pair: _pair[0])
            _name = f"{_gene}, mix {_mix}, seed {_seed}"
            for (_k, _parent), (_next_k, _child) in zip(_segments, _segments[1:]):
                _prior = _parent.surveys[0].history
                _later = _child.surveys[0].history
                if _child.surveys[0].parent != _parent.run_id:
                    raise ValueError(f"segment {_next_k} of {_name} does not "
                                     f"restart from segment {_k}")
                if not np.array_equal(_later[:len(_prior)], _prior,
                                      equal_nan=True):
                    raise ValueError(f"the history of segment {_next_k} of "
                                     f"{_name} does not begin with segment "
                                     f"{_k}'s")
            _ends = [int(_run.surveys[0].snapshot.variations)
                     for _k, _run in _segments]
            _last = _segments[-1][1].surveys[0]
            _p = _last.params
            for _variations, _filled, _best, _coverage, _precision in \
                    _last.history:
                _rows.append({
                    "gene": _gene,
                    "role": "anchor" if _gene in _anchors else "non-anchor",
                    "mix": _mix, "seed": _seed,
                    "topological": round(_p["p_move_spr"] + _p["p_move_nni"], 3),
                    "segment": 1 + int(np.searchsorted(_ends, _variations)),
                    "halted": bool(_last.converged),
                    "p_spr": _p["p_move_spr"], "p_nni": _p["p_move_nni"],
                    "p_slide": _p["p_move_slide"], "p_scale": _p["p_move_scale"],
                    "checkpoint_every": _p["checkpoint_every"],
                    "variations": int(_variations), "n_filled": int(_filled),
                    "best_logL": float(_best), "coverage_rate": float(_coverage),
                    "precision_rate": float(_precision)})
        return pl.DataFrame(_rows)


    def replicate_summary(curves):
        """One row per replicate survey: segments, depth, niches, best tree, halt."""
        return (curves.group_by("gene", "role", "topological", "seed")
                .agg(pl.col("segment").max().alias("segments"),
                     pl.col("variations").max().alias("variations"),
                     pl.col("n_filled").last().alias("n_filled"),
                     pl.col("best_logL").last().alias("best_logL"),
                     pl.col("halted").first())
                .sort("role", "gene", "topological", "seed"))


    def mix_table(curves):
        """The move frequencies of each mix, with plain headings."""
        return (curves.select("topological", "p_spr", "p_nni", "p_slide",
                              "p_scale").unique().sort("topological")
                .with_columns((pl.col("p_spr") / pl.col("topological"))
                              .round(3).alias("spr_share"))
                .select(pl.col("topological").alias("Topological share"),
                        pl.col("p_spr").alias("Prune-regraft"),
                        pl.col("p_nni").alias("Interchange"),
                        pl.col("p_slide").alias("Branch slide"),
                        pl.col("p_scale").alias("Branch scale"),
                        pl.col("spr_share")
                        .alias("Prune-regraft share of topological moves")))


    def cell_table(curves):
        """Per gene and mix, over seeds: niches and best tree at the halt.

        The best log-likelihood is given as median, lowest and highest.  Over a
        few replicates these show the spread as it is, without the assumption of
        a symmetric distribution that a mean and a standard deviation carry.
        """
        return (replicate_summary(curves)
                .group_by("gene", "role", "topological")
                .agg(pl.len().alias("Seeds"),
                     pl.col("n_filled").mean().round(0).alias("Niches, mean"),
                     pl.col("n_filled").std().round(0).alias("Niches, sd"),
                     pl.col("best_logL").median().round(1)
                     .alias("Best log-likelihood, median"),
                     pl.col("best_logL").min().round(1)
                     .alias("Best log-likelihood, lowest"),
                     pl.col("best_logL").max().round(1)
                     .alias("Best log-likelihood, highest"),
                     pl.col("variations").min().alias("Halt, earliest"),
                     pl.col("variations").max().alias("Halt, latest"))
                .sort("role", "gene", "topological")
                .rename({"gene": "Gene", "role": "Role",
                         "topological": "Topological share"}))


    def plot_best(curves):
        """Best log-likelihood at the stop of every replicate survey.

        One panel per gene, because the genes' log-likelihoods differ by
        thousands of units.  One point per survey, at its topological share,
        spread sideways by seed so that equal values stay visible.  A filled
        point is a survey that halted; an open point is one whose last segment
        ended without a halt.
        """
        _summary = replicate_summary(curves)
        _shares = sorted(_summary["topological"].unique().to_list())
        _color = share_colors(_shares)
        _genes = (_summary.select("gene", "role").unique()
                  .sort("role", "gene").rows())
        _seeds = sorted(_summary["seed"].unique().to_list())
        _offset = {_s: 0.25 * (_i / max(1, len(_seeds) - 1) - 0.5)
                   for _i, _s in enumerate(_seeds)}
        _fig, _axes = plt.subplots(1, len(_genes),
                                   figsize=(3.5 * len(_genes), 3.6),
                                   squeeze=False)
        for _ax, (_gene, _role) in zip(_axes[0], _genes):
            for _r in _summary.filter(pl.col("gene") == _gene).iter_rows(
                    named=True):
                _x = _shares.index(_r["topological"]) + _offset[_r["seed"]]
                _c = _color[_r["topological"]]
                _ax.plot(_x, _r["best_logL"], "o", ms=6, mec=_c,
                         mfc=_c if _r["halted"] else "none")
            _ax.set_xticks(range(len(_shares)),
                           [f"{_s:.2f}" for _s in _shares])
            _ax.set_xlim(-0.5, len(_shares) - 0.5)
            _ax.set_title(f"{_gene} ({_role})", fontsize=10)
            _ax.set_xlabel("topological share")
            for _side in ("top", "right"):
                _ax.spines[_side].set_visible(False)
        _axes[0][0].set_ylabel("best log-likelihood")
        _handles = [Line2D([], [], ls="none", marker="o", ms=6, mec=_color[_s],
                           mfc=_color[_s], label=f"{_s:.0%} topological")
                    for _s in _shares]
        if not _summary["halted"].all():
            _handles.append(Line2D([], [], ls="none", marker="o", ms=6,
                                   mec="0.3", mfc="none",
                                   label="last segment ended, no halt"))
        _fig.legend(handles=_handles, loc="lower center", ncol=len(_handles),
                    frameon=False, fontsize=8)
        _fig.tight_layout(rect=(0, 0.07, 1, 1))
        return _fig


    def last_archives(projects):
        """The archive at the stop of every replicate survey.

        One row per survey: gene, role on the chart, topological share, seed and
        the archive of its last segment.  Segments are ordered by number, not by
        label text, in which L10 sorts before L9.  A run past the stop is not a
        segment, so the archive is the one at the stop.
        """
        _rows = []
        for _project in projects.values():
            _anchors = set(_project.framework.charts[0].anchors)
            _s = segment_runs(_project)[-1].surveys[0]
            _rows.append({
                "gene": _s.gene,
                "role": "anchor" if _s.gene in _anchors else "non-anchor",
                "topological": round(_s.params["p_move_spr"]
                                     + _s.params["p_move_nni"], 3),
                "seed": _s.seed, "archive": _s.archive})
        return sorted(_rows, key=lambda _r: (_r["role"], _r["gene"],
                                             _r["topological"], _r["seed"]))


    def plot_extent(projects):
        """The explored region of every replicate survey, one panel per gene.

        Each survey contributes the edge of its filled niches and an open circle
        at the niche of its best tree, in Cartesian chart coordinates and in the
        color of its topological share.  The anchor triangle of each gene's chart
        fixes the coordinates, so the panels carry no axes.  Every panel has the
        same size and one Cartesian scale, set so that the largest anchor
        triangle fills its panel.
        """
        _surveys = last_archives(projects)
        _color = share_colors({_r["topological"] for _r in _surveys})
        _genes = list(dict.fromkeys((_r["gene"], _r["role"]) for _r in _surveys))
        _corners = {_r["gene"]: np.array([_r["archive"].anchors.P1,
                                          _r["archive"].anchors.P2,
                                          _r["archive"].anchors.P3])
                    for _r in _surveys}
        _span = max(np.ptp(_c, axis=0).max() for _c in _corners.values())
        _half = 0.54 * _span
        _fig, _axes = plt.subplots(1, len(_genes),
                                   figsize=(3.8 * len(_genes), 4.2),
                                   squeeze=False)
        for _ax, (_gene, _role) in zip(_axes[0], _genes):
            for _r in _surveys:
                if _r["gene"] != _gene:
                    continue
                _a, _c = _r["archive"], _color[_r["topological"]]
                for _x, _y in explored_edge(_a, _a.anchors):
                    _ax.plot(_x, _y, color=_c, lw=0.9, alpha=0.8)
                _best = max(_a.elites, key=lambda _k: _a.elites[_k].logL)
                _bx, _by = barycentric_to_cartesian(*_a.niche_center(_best),
                                                    _a.anchors)
                _ax.plot(_bx, _by, "o", ms=7, mfc="none", mec=_c, mew=1.2,
                         zorder=3)
            _triangle = np.vstack([_corners[_gene], _corners[_gene][:1]])
            _ax.plot(_triangle[:, 0], _triangle[:, 1], color="0.6", lw=0.8)
            _cx, _cy = (_corners[_gene].min(axis=0)
                        + _corners[_gene].max(axis=0)) / 2
            _ax.set_xlim(_cx - _half, _cx + _half)
            _ax.set_ylim(_cy - _half, _cy + _half)
            _ax.set_aspect("equal")
            _ax.set_axis_off()
            _ax.set_title(f"{_gene} ({_role})", fontsize=10)
        _handles = [Line2D([], [], color=_color[_s], lw=1.2,
                           label=f"{_s:.0%} topological")
                    for _s in sorted(_color)]
        _handles.append(Line2D([], [], ls="none", marker="o", ms=7,
                               mfc="none", mec="0.3", mew=1.2,
                               label="best tree"))
        _fig.legend(handles=_handles, loc="lower center", ncol=len(_handles),
                    frameon=False, fontsize=8)
        _fig.tight_layout(rect=(0, 0.07, 1, 1))
        return _fig

    def plot_hypsometry(projects):
        """The absolute hypsometric curve of every replicate survey's archive.

        The construction is Strahler's area-altitude curve (Ref:
        strahler1952hypsometry), kept in absolute units.  Every niche covers the
        same area of the chart, so the area above an elevation is a count of
        niches: each curve plots the log-likelihood of an elite against the number
        of filled niches whose elites reach it.  One column per gene.  The top row
        uses every niche of each archive.  The bottom row uses only the niches
        that every survey of the gene fills, so that its curves describe one
        region of the chart and compare niche for niche.

        Returns the figure and, for each gene, the number of niches its surveys
        all fill.
        """
        _surveys = last_archives(projects)
        _color = share_colors({_r["topological"] for _r in _surveys})
        _genes = list(dict.fromkeys((_r["gene"], _r["role"]) for _r in _surveys))
        _common = {}
        for _gene, _role in _genes:
            _keys = [set(_r["archive"].elites) for _r in _surveys
                     if _r["gene"] == _gene]
            _common[_gene] = set.intersection(*_keys)
        _fig, _axes = plt.subplots(2, len(_genes),
                                   figsize=(3.8 * len(_genes), 7.4),
                                   squeeze=False)
        for _col, (_gene, _role) in enumerate(_genes):
            for _r in _surveys:
                if _r["gene"] != _gene:
                    continue
                _elites = _r["archive"].elites
                for _row, _keys in enumerate((list(_elites), _common[_gene])):
                    _logL = np.sort([_elites[_k].logL for _k in _keys])[::-1]
                    _axes[_row][_col].plot(np.arange(1, len(_logL) + 1), _logL,
                                           color=_color[_r["topological"]],
                                           lw=0.9, alpha=0.8)
            _axes[0][_col].set_title(f"{_gene} ({_role})", fontsize=10)
            _axes[1][_col].set_xlabel("niches at or above")
            for _ax in _axes[:, _col]:
                for _side in ("top", "right"):
                    _ax.spines[_side].set_visible(False)
        _axes[0][0].set_ylabel("log-likelihood\n(every filled niche)")
        _axes[1][0].set_ylabel("log-likelihood\n(niches every survey fills)")
        _handles = [Line2D([], [], color=_color[_s], lw=1.2,
                           label=f"{_s:.0%} topological")
                    for _s in sorted(_color)]
        _fig.legend(handles=_handles, loc="lower center", ncol=len(_handles),
                    frameon=False, fontsize=8)
        _fig.tight_layout(rect=(0, 0.04, 1, 1))
        return _fig, {_g: len(_k) for _g, _k in _common.items()}


    def replicate_table(curves):
        """One row per replicate survey, with plain headings."""
        return replicate_summary(curves).rename({
            "gene": "Gene", "role": "Role", "topological": "Topological share",
            "seed": "Seed", "segments": "Segments",
            "variations": "Variations at stop",
            "n_filled": "Niches", "best_logL": "Best log-likelihood",
            "halted": "Halted"})


    def halt_params(projects):
        """The parameters of the first survey, which carry the halt rule.

        The stored parameters are read under the record's own schema, so the
        names are the current ones for every file.
        """
        _record = next(iter(projects.values())).runs[0].surveys[0]
        return ArchiveParams.from_record(_record.params, _record.schema_version)


    def run_commits(runs):
        """For each run directory: the commit that made it, as its code.txt says."""
        return pl.DataFrame([
            {"Run directory": _run.name,
             "Commit": (_run / "code.txt").read_text().split()[1][:12],
             "Project files": len(list(_run.glob("*.h5")))}
            for _run in runs])


    def alignment_width(path):
        """Columns in the first sequence of a FASTA alignment."""
        _width, _seen = 0, 0
        for _line in open(path):
            if _line.startswith(">"):
                _seen += 1
                if _seen > 1:
                    break
            else:
                _width += len(_line.strip())
        return _width


    def share_colors(shares):
        """One color per topological share, the same in every figure."""
        _shares = sorted(shares)
        return dict(zip(_shares,
                        plt.cm.viridis(np.linspace(0.15, 0.85, len(_shares)))))


    def _variations(_x, _pos):
        return f"{_x / 1e6:g}M" if _x >= 1e6 else f"{_x / 1e3:g}k"


    def plot_curves(curves, *, tick_step=None):
        """Niches filled and the two halt rates, one row per gene.

        One line per replicate survey, colored by mix.  Every axis is linear, which reads
        most easily; a rate of exactly zero (no new niche in the window) is
        common, and a logarithmic axis cannot show it.  A vertical line in a
        survey's color marks where it stopped: dotted where the halt fired, dashed
        where its last segment ended without one.  ``tick_step`` spaces the
        variations ticks; without it each axis carries about six, labelled in
        thousands or millions.

        Returns the figure, the number of surveys that halted, and the number of
        surveys.
        """
        _shares = sorted(curves["topological"].unique().to_list())
        _color = share_colors(_shares)
        _halt_style, _end_style = (0, (1, 2)), (0, (4, 2))
        _genes = (curves.select("gene", "role").unique()
                  .sort("role", "gene").rows())

        _fig, _axes = plt.subplots(len(_genes), 3,
                                   figsize=(14, 3.3 * len(_genes) + 1.1),
                                   squeeze=False)
        _halts, _total = 0, 0
        for _row, (_gene, _role) in enumerate(_genes):
            _niches, _cover, _refine = _axes[_row]
            _shown = set()
            for (_share, _seed), _c in (curves
                                        .filter(pl.col("gene") == _gene,
                                                pl.col("variations") > 0)
                                        .group_by("topological", "seed",
                                                  maintain_order=True)):
                _x = _c["variations"].to_numpy()
                _name = None if _share in _shown else f"{_share:.0%} topological"
                _shown.add(_share)
                _niches.plot(_x, _c["n_filled"].to_numpy(), color=_color[_share],
                             lw=1.2, label=_name)
                _cover.plot(_x, _c["coverage_rate"].to_numpy(),
                            color=_color[_share], lw=1.0)
                _refine.plot(_x, _c["precision_rate"].to_numpy(),
                             color=_color[_share], lw=1.0)
                _halted = _c["halted"][0]
                _halts += int(_halted)
                _total += 1
                for _ax in (_niches, _cover, _refine):
                    _ax.axvline(_x[-1], color=_color[_share], lw=0.9, alpha=0.8,
                                ls=_halt_style if _halted else _end_style)
            _niches.set_ylabel(f"{_gene}\n({_role})", fontsize=10)
            for _ax in (_niches, _cover, _refine):
                if tick_step:
                    _ax.xaxis.set_major_locator(MultipleLocator(tick_step))
                else:
                    _ax.xaxis.set_major_locator(MaxNLocator(6))
                    _ax.xaxis.set_major_formatter(FuncFormatter(_variations))
                for _side in ("top", "right"):
                    _ax.spines[_side].set_visible(False)
            _cover.set_ylim(bottom=0)
            _refine.set_ylim(bottom=0)

            #_niches.set_yscale("log")
            #_cover.set_yscale("log")
            #_refine.set_yscale("log")

        for _ax in _axes[-1]:
            _ax.set_xlabel("variations")
        _axes[0][0].set_title("Niches filled", fontsize=10)
        _axes[0][1].set_title("Growth rate", fontsize=10)
        _axes[0][2].set_title("Refinement rate", fontsize=10)
        _handles, _names = _axes[0][0].get_legend_handles_labels()
        _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_halt_style))
        _names.append("where the halt fired")
        if _halts < _total:
            _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_end_style))
            _names.append("last segment ended, no halt")
        _axes[0][0].legend(_handles, _names, frameon=False, fontsize=8,
                           loc="lower right")
        _fig.tight_layout()
        return _fig, _halts, _total



    return (
        Line2D,
        build_curves,
        continuation_runs,
        np,
        pl,
        plt,
        read_surveys,
        replicate_summary,
        segment_runs,
    )


@app.cell(hide_code=True)
def halt_data(build_curves, mo, read_surveys):
    NCLDV_RUNS = [
        mo.notebook_dir().parent / "datasets/move-mix/explore-20261102T065035Z",
    ]
    ncldv_projects = read_surveys(*NCLDV_RUNS)
    ncldv_curves = build_curves(ncldv_projects)
    return ncldv_curves, ncldv_projects


@app.cell
def ncldv_hypsometric_evolution(
    continuation_runs,
    mo,
    ncldv_curves,
    ncldv_projects,
    np,
    plt,
    replicate_summary,
    segment_runs,
):
    # The hypsometric curve of every NCLDV survey through the whole run, after
    # the halt as well, from the exact archives a survey stores at each segment
    # end and at the end of its continuation.  The segments double in length, so
    # their ends are spaced about evenly in log variations.  Each curve plots the
    # log-likelihood of every elite in the archive against the niches at or above
    # it.  No niche is ever lost or worsened, so a survey's curve moves only up or
    # to the right.  One figure per gene: a row per mix and a column per seed.
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm

    _surveys = {}
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _halt = _segments[-1].surveys[0]
        _share = round(_halt.params["p_move_spr"] + _halt.params["p_move_nni"], 3)
        _surveys[(_halt.gene, _share, _halt.seed)] = {
            "ends": [(float(_run.surveys[0].snapshot.variations),
                      np.sort([_e.logL for _e in
                               _run.surveys[0].archive.elites.values()])[::-1])
                     for _run in _segments + continuation_runs(_project)],
            "halted": bool(_halt.converged)}
    _genes = (replicate_summary(ncldv_curves).select("gene", "role").unique()
              .sort("role", "gene").rows())
    _shares = sorted({_s for _g, _s, _seed in _surveys})
    _seeds = sorted({_seed for _g, _s, _seed in _surveys})
    _ends_all = [_v for _x in _surveys.values() for _v, _c in _x["ends"]]
    _norm = LogNorm(vmin=min(_ends_all), vmax=max(_ends_all))
    _cmap = plt.cm.Blues

    _figures = []
    for _gene, _role in _genes:
        _fig, _axes = plt.subplots(len(_shares), len(_seeds),
                                   figsize=(2.9 * len(_seeds),
                                            2.4 * len(_shares) + 0.6),
                                   sharex=True, sharey=True, squeeze=False)
        for _r, _share in enumerate(_shares):
            for _c, _seed in enumerate(_seeds):
                _ax = _axes[_r][_c]
                _x = _surveys.get((_gene, _share, _seed))
                if _x is None:
                    _ax.set_axis_off()
                    continue
                for _v, _curve in _x["ends"]:
                    _ax.plot(np.arange(1, len(_curve) + 1), _curve,
                             color=_cmap(0.25 + 0.75 * _norm(_v)), lw=0.9)
                _n_segments = len(_x["ends"]) - (1 if _x["halted"] else 0)
                if _x["halted"]:
                    _v_h, _curve = _x["ends"][_n_segments - 1]
                    _ax.plot(np.arange(1, len(_curve) + 1), _curve, color="0.1",
                             lw=1.3, ls=(0, (4, 2)))
                _note = "" if _x["halted"] else ", no halt"
                _ax.set_title(f"{_share:.0%} topological, seed {_seed}{_note}",
                              fontsize=8)
                if _c == 0:
                    _ax.set_ylabel("log-likelihood", fontsize=8)
                if _r == len(_shares) - 1:
                    _ax.set_xlabel("niches at or above", fontsize=8)
                _ax.tick_params(labelsize=7)
                for _side in ("top", "right"):
                    _ax.spines[_side].set_visible(False)
        _fig.suptitle(f"{_gene} ({_role})", fontsize=11)
        _fig.tight_layout(rect=(0, 0, 0.94, 1))
        _bar = _fig.colorbar(ScalarMappable(norm=_norm, cmap=_cmap),
                             ax=_axes.ravel().tolist(), fraction=0.015, pad=0.01)
        _bar.set_label("variations", fontsize=8)
        _figures.append(_fig)

    mo.vstack([
        mo.md(f"""
    **Figure 1.** The hypsometric curve of each of the {len(_surveys)} NCLDV
    surveys through the whole run, the continuation past the halt included, from
    the exact archives stored at each segment end: every elite in the archive,
    against the niches at or above it. One figure per gene, with a row per mix
    and a column per seed, and one vertical scale within a gene. Each panel holds
    one curve per segment end, from light (early) to dark (late), on one color
    scale for every survey. The segments double in length, so the curves are
    spaced about evenly in log variations. The dashed black curve is the archive
    at the survey's halt under the rate rule; the curves after it come from the
    continuation with the halt off. A panel marked "no halt" is a survey whose
    last segment ended without a halt. Where successive curves lie close
    together, the archive changed little over that doubling of the run.
    """),
        *_figures,
    ])
    return


@app.cell
def ncldv_qd_halt(
    Line2D,
    continuation_runs,
    mo,
    ncldv_projects,
    np,
    pl,
    plt,
    segment_runs,
):
    # A halt on the QD-score of the archive (Pugh et al. 2016): the sum over the
    # filled niches of each elite's log-likelihood above the lowest elite the
    # survey has held, so the whole archive counts.  Between two stored archives
    # at v0 < v, the growth exponent is
    #     beta = log2(Q(v) / Q(v0)) / log2(v / v0),
    # the slope of Q against v on log axes of any base.  A doubling of effort
    # multiplies Q by 2**beta.  A survey halts at the first stored archive where
    # beta <= tau, counting only archives at least two doublings past its first
    # stored archive, so that beta is never judged on the first stretch of a
    # run.  Each survey was run on past its halt.  The three accumulation
    # functions of Soberon and Llorente (1993) are fitted to the archives up to
    # the halt and judged by how well they predict the last archive, as Colwell
    # and Coddington (1994) advise.  Only exact archives at segment ends are read.
    from matplotlib.ticker import FuncFormatter as _Formatter
    from scipy.optimize import curve_fit as _curve_fit

    _tau = 0.25
    _taus = (0.4, 0.3, 0.25, 0.2, 0.15, 0.1)
    _guard = 2.0
    _gene_color = dict(zip(["capsid-polinto", "vltf3", "primase", "rnapol2"],
                           ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    _mix_marker = {0.15: "o", 0.35: "s", 0.65: "^"}
    _models = {
        "negative exponential":
            (lambda _v, _a, _b: _a * (1.0 - np.exp(-_b * _v)),
             lambda _v, _q: (2.0 * _q[-1], 1.0 / _v[-1])),
        "Clench (Michaelis-Menten)":
            (lambda _v, _a, _b: _a * _v / (1.0 + _b * _v),
             lambda _v, _q: (2.0 * _q[0] / _v[0], 1.0 / _v[-1])),
        "logarithmic":
            (lambda _v, _a, _z: np.log1p(_z * _a * _v) / _z,
             lambda _v, _q: (2.0 * _q[0] / _v[0], 1.0 / _q[-1])),
    }

    _surveys = []
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _runs = _segments + continuation_runs(_project)
        _offset, _arch = np.inf, []
        for _r in _runs:
            _l = np.array([_e.logL for _e in _r.surveys[0].archive.elites.values()])
            _offset = min(_offset, float(_l.min()))
            _arch.append((float(_r.surveys[0].snapshot.variations), _l))
        _q = [(_v, float(np.sum(_l - _offset))) for _v, _l in _arch]
        _beta = [(_q[_k][0], np.log2(_q[_k][1] / _q[_k - 1][1])
                  / np.log2(_q[_k][0] / _q[_k - 1][0]))
                 for _k in range(1, len(_q))]
        _first = _segments[0].surveys[0]
        _surveys.append({"gene": _first.gene, "seed": _first.seed,
                         "topological": round(_first.params["p_move_spr"]
                                              + _first.params["p_move_nni"], 3),
                         "q": _q, "beta": _beta})


    def _halt(_s, _t):
        """The variations at the halt under the guard, or None within the record."""
        _start = _s["q"][0][0]
        return next((_v for _v, _b in _s["beta"]
                     if _b <= _t and np.log2(_v / _start) >= _guard), None)


    _rows = []
    for _s in _surveys:
        for _t in _taus:
            _rows.append({"gene": _s["gene"], "topological": _s["topological"],
                          "seed": _s["seed"], "tau": _t,
                          "variations_at_halt": _halt(_s, _t),
                          "end_of_record": _s["q"][-1][0]})
    ncldv_qd_halt = pl.DataFrame(_rows)

    _checks = []
    for _s in _surveys:
        _h = _halt(_s, _tau)
        if _h is None or _h >= _s["q"][-1][0]:
            continue
        _fit = [(_v, _qq) for _v, _qq in _s["q"] if _v <= _h]
        _v_fit = np.array([_v for _v, _qq in _fit])
        _q_fit = np.array([_qq for _v, _qq in _fit])
        _v_end, _q_end = _s["q"][-1]
        for _name, (_f, _p0) in _models.items():
            # A trial step of the fit can leave the model's domain; such steps
            # give NaN and are rejected, so their warnings are not reported.
            try:
                with np.errstate(invalid="ignore", divide="ignore",
                                 over="ignore"):
                    _p, _ = _curve_fit(
                        lambda _v, _a, _b: np.log(_f(_v, _a, _b)), _v_fit,
                        np.log(_q_fit), p0=_p0(_v_fit, _q_fit), maxfev=20000)
                _pred = float(_f(_v_end, *_p))
            except (RuntimeError, ValueError, FloatingPointError):
                _pred = float("nan")
            _checks.append({"gene": _s["gene"], "topological": _s["topological"],
                            "seed": _s["seed"], "model": _name,
                            "archives_fitted": len(_fit),
                            "doublings_ahead": float(np.log2(_v_end / _h)),
                            "predicted_over_observed": _pred / _q_end})
    ncldv_qd_checks = pl.DataFrame(_checks)

    _pow2 = _Formatter(lambda _x, _p: f"$2^{{{int(round(np.log2(_x)))}}}$")
    _fig, _axes = plt.subplots(2, 2, figsize=(12, 9.6))
    _a, _b, _c, _d = _axes.ravel()
    for _s in _surveys:
        _col = _gene_color[_s["gene"]]
        _mk = _mix_marker[_s["topological"]]
        _v, _qv = zip(*_s["q"])
        _a.plot(_v, _qv, color=_col, lw=0.8, alpha=0.6)
        _bv, _bb = zip(*_s["beta"])
        _b.plot(_bv, _bb, color=_col, lw=0.8, alpha=0.6)
        _h = _halt(_s, _tau)
        if _h is not None:
            _a.plot(_h, dict(_s["q"])[_h], _mk, ms=5, color=_col, mec="white",
                    mew=0.6, zorder=3)
            _b.plot(_h, dict(_s["beta"])[_h], _mk, ms=5, color=_col,
                    mec="white", mew=0.6, zorder=3)
    for _ax in (_a, _b):
        _ax.set_xscale("log", base=2)
        _ax.xaxis.set_major_formatter(_pow2)
        _ax.set_xlabel("variations")
    _a.set_yscale("log", base=2)
    _a.yaxis.set_major_formatter(_pow2)
    _a.set_ylabel("QD-score")
    _a.set_title("(a) QD-score against variations", fontsize=10)
    _b.axhline(_tau, color="0.25", lw=1.0)
    _b.text(_b.get_xlim()[1], _tau, f"  $\\tau$ = {_tau}", va="center",
            ha="left", fontsize=9, color="0.25")
    _b.set_ylabel("growth exponent $\\beta$")
    _b.set_title("(b) Growth exponent $\\beta$ against variations", fontsize=10)

    _model_names = list(_models)
    for _r in ncldv_qd_checks.iter_rows(named=True):
        if not np.isfinite(_r["predicted_over_observed"]):
            continue
        _x = (_model_names.index(_r["model"])
              + 0.07 * (list(_gene_color).index(_r["gene"]) - 1.5)
              + 0.03 * (_r["seed"] - 2))
        _c.plot(_x, _r["predicted_over_observed"], _mix_marker[_r["topological"]],
                ms=4.5, color=_gene_color[_r["gene"]], alpha=0.85)
    _c.axhline(1.0, color="0.25", lw=1.0)
    _c.set_yscale("log", base=2)
    _c.set_xticks(range(len(_model_names)),
                  ["negative\nexponential", "Clench\n(Michaelis–Menten)",
                   "logarithmic"], fontsize=9)
    _c.set_ylabel("predicted / observed QD-score\nat the last archive")
    _c.set_title("(c) Prediction of the last archive from fits up to "
                 "the halt", fontsize=10)

    for _r in ncldv_qd_halt.iter_rows(named=True):
        _x = (_taus.index(_r["tau"])
              + 0.17 * (list(_gene_color).index(_r["gene"]) - 1.5)
              + 0.05 * (list(_mix_marker).index(_r["topological"]) - 1))
        _col = _gene_color[_r["gene"]]
        _mk = _mix_marker[_r["topological"]]
        if _r["variations_at_halt"] is not None:
            _d.plot(_x, _r["variations_at_halt"], _mk, ms=4, color=_col,
                    alpha=0.8)
        else:
            _d.plot(_x, _r["end_of_record"], _mk, ms=4, color=_col, mfc="none",
                    alpha=0.8)
    _d.set_yscale("log", base=2)
    _d.yaxis.set_major_formatter(_pow2)
    _d.set_xticks(range(len(_taus)), [f"{_t}" for _t in _taus])
    _d.set_xlabel("$\\tau$")
    _d.set_ylabel("variations at the halt")
    _d.set_title("(d) Variations at the halt against $\\tau$", fontsize=10)
    for _ax in _axes.ravel():
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _handles = [Line2D([], [], color=_col, lw=1.5, label=_g)
                for _g, _col in _gene_color.items()]
    _handles += [Line2D([], [], ls="none", marker=_mk, color="0.4", ms=5,
                        label=f"{_share:.0%} topological moves")
                 for _share, _mk in _mix_marker.items()]
    _handles += [Line2D([], [], ls="none", marker="o", color="0.4", mfc="none",
                        ms=5, label="record ended before a halt")]
    _fig.legend(handles=_handles, loc="lower center", ncol=4, frameon=False,
                fontsize=9)
    _fig.tight_layout(rect=(0, 0.07, 1, 1))

    _main = ncldv_qd_halt.filter(pl.col("tau") == _tau)
    _halted = _main.filter(pl.col("variations_at_halt").is_not_null())
    _spread = (ncldv_qd_checks.filter(pl.col("predicted_over_observed").is_finite())
               .group_by("model")
               .agg(pl.col("predicted_over_observed").median().alias("median"),
                    pl.col("predicted_over_observed").min().alias("low"),
                    pl.col("predicted_over_observed").max().alias("high"),
                    pl.len().alias("n")))
    _by_tau = (ncldv_qd_halt.group_by("tau")
               .agg(pl.col("variations_at_halt").is_not_null().sum()
                    .alias("Surveys that halt"),
                    pl.col("variations_at_halt").median()
                    .alias("Median variations at the halt"))
               .sort("tau", descending=True)
               .rename({"tau": "τ"}))
    mo.vstack([
        mo.md(f"""
    **Figure 2.** A halt on the QD-score, on the {len(_surveys)} NCLDV surveys.
    The QD-score $Q$ is the sum over the filled niches of each elite's
    log-likelihood above the lowest elite the survey has held. Between two stored
    archives, $\\beta = \\log_2[Q(v)/Q(v_0)]/\\log_2(v/v_0)$, so each doubling of
    effort multiplies $Q$ by $2^\\beta$. A survey halts at the first archive where
    $\\beta \\le \\tau$, here $\\tau$ = {_tau}, counting only archives at least
    {_guard:.0f} doublings past its first. Marker shapes show the share of
    topological moves in the move mix.

    (a) $Q$ against variations, on doubling axes, so the slope of a curve is
    $\\beta$; markers show the halts. (b) $\\beta$ at each stored archive; a
    survey halts where its curve first reaches the line. (c) Three standard
    accumulation functions (Soberón and Llorente 1993) fitted to each survey's
    archives up to its halt, each predicting the survey's last archive, which was
    not used in the fit; a point on the line is a correct prediction.
    (d) Variations at the halt for each value of $\\tau$, one point per survey;
    an open point is a survey whose record ended before it halted, drawn at the
    end of its record, so it halts later than shown.

    {_halted.height} of {_main.height} surveys halt within their records at
    $\\tau$ = {_tau}. Predicted over observed $Q$ at the last archive, median and
    range: {"; ".join(f"{_r['model']} {_r['median']:.2f} ({_r['low']:.2f} to {_r['high']:.2f}, {_r['n']} surveys)" for _r in _spread.sort("model").iter_rows(named=True))}.
    """),
        _fig,
        mo.accordion({"Halts for each τ": _by_tau,
                      "Predictive check, every survey and model": ncldv_qd_checks,
                      "Every survey and τ": ncldv_qd_halt}),
    ])
    return


if __name__ == "__main__":
    app.run()
