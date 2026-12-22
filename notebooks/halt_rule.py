import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(halt_params, mo, ncldv_projects, ncldv_stops):
    mo.md(rf"""
    # The QD-score halt on the *Nucleocytoviricota* move-mix surveys

    This notebook asks how well the QD-score halt, the default halt of a hifuku
    survey, decides when a survey should stop. It reads the
    {ncldv_stops.height} *Nucleocytoviricota* move-mix surveys
    ({ncldv_stops["gene"].n_unique()} genes, {ncldv_stops["topological"].n_unique()}
    move mixes, {ncldv_stops["seed"].n_unique()} seeds), which ran with
    $\tau$ = {halt_params(ncldv_projects).qd_tau:g} and a cap of
    {ncldv_stops["segments"].max()} segments, and then
    {ncldv_stops["post_stop_segments"].max()} more segments past the stop with the
    halt turned off. Every survey records its QD-score at each checkpoint, so the
    halt at any other $\tau$ can be found exactly, and the segments past the stop
    show what a later stop would have added. How the move mixes compare is the
    subject of the move-mix notebook (`move_mix_explore.py`).

    Figure 1 shows the QD-score and its growth exponent at every checkpoint.
    Figure 2 finds the halt at each $\tau$ and what the archive still gained
    after it. Figure 3 asks whether accumulation functions fitted up to the halt
    predict what the archive goes on to reach. Figure 4 shows how each archive
    changed through the run and past the stop. Figure 5 compares the halt with
    the rate rule on the same surveys.
    """)
    return


@app.cell(hide_code=True)
def analysis_functions():
    # The helpers this notebook's cells use: reading the survey files, ordering a
    # project's segments and its runs past the stop, the parameters the surveys
    # ran with, the colors of the mixes, and the commit behind each run directory.
    import re

    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    from hifuku.params import ArchiveParams
    from hifuku.survey_io import Survey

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



    def read_surveys(*runs):
        """Every project file of the given run directories, by directory and stem.

        A run directory holds one project file per replicate survey, or one
        project.h5 that holds every survey.  Every file is read with its seals checked, so a
        damaged or edited file stops here.
        """
        return {f"{_run.name}/{_path.stem}": Survey.load(_path)
                for _run in runs for _path in sorted(_run.glob("*.h5"))}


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


    def halt_params(projects):
        """The parameters of the first survey, which carry the halt rule.

        The stored parameters are read under the record's own schema, so the
        names are the current ones for every file.
        """
        _record = next(iter(projects.values())).runs[0].surveys[0]
        return ArchiveParams.from_record(_record.params)


    def share_colors(shares):
        """One color per topological share, the same in every figure."""
        _shares = sorted(shares)
        return dict(zip(_shares,
                        plt.cm.viridis(np.linspace(0.15, 0.85, len(_shares)))))


    def run_commits(runs):
        """For each run directory: the commits that made it, as its code.txt says.

        A launch records one commit, and each resume of the launch adds the commit
        it resumed from, after the time it resumed.
        """
        def _commits(_text):
            _out, _note = [], ""
            for _line in _text.splitlines():
                if _line.startswith("resumed "):
                    _note = f" (resumed {_line.split()[1]})"
                elif _line.startswith("commit "):
                    _out.append(_line.split()[1][:12] + _note)
                    _note = ""
            return "; ".join(_out)

        return pl.DataFrame([
            {"Run directory": _run.name,
             "Commits": _commits((_run / "code.txt").read_text()),
             "Project files": len(list(_run.glob("*.h5")))}
            for _run in runs])


    return (
        FuncFormatter,
        Line2D,
        continuation_runs,
        halt_params,
        np,
        pl,
        plt,
        read_surveys,
        run_commits,
        segment_runs,
        share_colors,
    )


@app.cell(hide_code=True)
def figure_files(mo):
    # Where this notebook writes its figures, and the helper that writes one.  The
    # theory pages of the documentation show the PNG files and link the PDF files,
    # so a rerun of the notebook updates the figures in the documentation.
    FIGURE_DIR = mo.notebook_dir().parent / "docs/theory/figures"

    #: The resolution of the PNG files, in dots per inch.
    _PNG_DPI = 150


    def save_figure(fig, name):
        """Write ``fig`` to FIGURE_DIR as ``<name>.pdf`` and ``<name>.png``.

        The PDF file states no creation date, so a figure that does not change
        writes the same bytes again.  The figure is returned, so a cell can save
        the figure and show it in one expression.
        """
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight",
                    metadata={"CreationDate": None})
        fig.savefig(FIGURE_DIR / f"{name}.png", bbox_inches="tight", dpi=_PNG_DPI)
        return fig


    return (save_figure,)


@app.cell(hide_code=True)
def halt_data(
    continuation_runs,
    halt_params,
    mo,
    np,
    pl,
    read_surveys,
    segment_runs,
):
    # Every survey's record, checkpoint by checkpoint, from its last segment, whose
    # history covers the whole run and the segments past the stop.  The growth
    # exponent at a checkpoint is read as the survey reads it: against its half
    # checkpoint, the earlier checkpoint nearest half its variations, with both
    # QD-scores taken at the running minimum of that checkpoint.  beta_half is the
    # same reading at the half checkpoint, which the persistent rule also requires.
    # The halt at any tau is the first checkpoint past the guard where both are at
    # or below tau.  The walk does not depend on tau, so this is exact for every
    # tau, and the check at the end of the cell reproduces each recorded halt.
    from hifuku.constants import HALT_QD_GUARD_DOUBLINGS as _GUARD

    # This figure needs the longest walk available, because it locates the halt
    # at each tau from the recorded checkpoints and can only find a halt the
    # walk reached. Every survey in this run ran to the 24-segment cap without
    # halting at its tau of 0.1, so the sweep covers every tau the figure
    # reports. The run of 20261218T200222Z halts near segment 5 of 24 under a
    # tau of 0.25 and reaches 11 segments, which is too short.
    #
    # This run belongs to the move-mix surveys that the present investigation
    # restarted, and it is read here only until a run at tau 0.1 replaces it.
    # Read the halts it reports, not the surveys it was first made to compare.
    NCLDV_RUN = (mo.notebook_dir().parent
                 / "studies/move-mix/results_survey/20261207T050920Z")
    ncldv_projects = read_surveys(NCLDV_RUN)


    def _half_index(_v):
        """The half checkpoint of every checkpoint; -1 for the first."""
        _n, _t = len(_v), _v / 2.0
        _k = np.minimum(np.searchsorted(_v, _t, side="left"), np.arange(_n) - 1)
        _lo, _hi = np.maximum(_k - 1, 0), np.maximum(_k, 0)
        _pick = np.where(np.abs(_v[_lo] - _t) <= np.abs(_v[_hi] - _t), _lo, _hi)
        _pick[0] = -1
        return _pick


    def _exponent(_v, _s, _n, _off, _i, _j):
        """beta between checkpoints _j < _i, both QD-scores read at offset _off."""
        _qi, _qj = _s[_i] - _n[_i] * _off, _s[_j] - _n[_j] * _off
        _ok = (_j >= 0) & (_v[np.maximum(_j, 0)] > 0) & (_qi > 0) & (_qj > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            _b = np.log2(_qi / _qj) / np.log2(_v[_i] / _v[np.maximum(_j, 0)])
        return np.where(_ok, _b, np.nan)


    def halt_at(rows, tau):
        """Variations at the first checkpoint of ``rows`` (one survey, in order)
        where the persistent QD-score rule halts at ``tau``; None if it never does."""
        _hit = rows.filter(pl.col("past_guard") & (pl.col("beta") <= tau)
                           & (pl.col("beta_half") <= tau))
        return None if _hit.is_empty() else int(_hit["variations"][0])


    _tables, _stops = [], []
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _past = continuation_runs(_project)
        _stop = _segments[-1].surveys[0]
        _last = (_past or _segments)[-1].surveys[0]
        _h = np.array(list(_last.history), float)
        _q = np.asarray(_last.qd, float)
        _v, _s, _n, _m = _h[:, 0], _q[:, 0], _q[:, 1], _q[:, 2]
        _idx = np.arange(len(_v))
        _half = _half_index(_v)
        _half2 = np.where(_half >= 0, _half_index(_v)[np.maximum(_half, 0)], -1)
        _positive = _v[_v > 0]
        _share = round(_stop.params["p_move_spr"] + _stop.params["p_move_nni"], 3)
        _stop_v = int(_stop.snapshot.variations)
        _tables.append(pl.DataFrame({
            "gene": _stop.gene, "topological": _share, "seed": _stop.seed,
            "variations": _v.astype(np.int64),
            "qd": _s - _n * _m[-1],
            "beta": _exponent(_v, _s, _n, _m, _idx, _half),
            "beta_half": _exponent(_v, _s, _n, _m, np.maximum(_half, 0), _half2),
            "past_guard": _v >= _positive[0] * 2.0 ** _GUARD,
            "n_filled": _h[:, 1].astype(np.int64), "best_logL": _h[:, 2],
            "growth_rate": _h[:, 3], "refinement_rate": _h[:, 4],
            "past_stop": _v > _stop_v}))
        _stops.append({"gene": _stop.gene, "topological": _share,
                       "seed": _stop.seed, "stop": _stop_v, "halted": bool(_stop.halted),
                       "segments": len(_segments), "post_stop_segments": len(_past),
                       "end": int(_last.snapshot.variations)})
    ncldv_checkpoints = pl.concat(_tables)
    ncldv_stops = pl.DataFrame(_stops).sort("gene", "topological", "seed")

    # The rule recomputed from these columns must give each recorded halt.
    _tau_run = float(halt_params(ncldv_projects).qd_tau)
    _agree = sum(
        halt_at(ncldv_checkpoints.filter((pl.col("gene") == _r["gene"])
                                         & (pl.col("topological") == _r["topological"])
                                         & (pl.col("seed") == _r["seed"])), _tau_run)
        == _r["stop"]
        for _r in ncldv_stops.filter(pl.col("halted")).iter_rows(named=True))
    mo.md(f"""
    {ncldv_stops.height} surveys, {ncldv_checkpoints.height:,} checkpoints.
    {ncldv_stops["halted"].sum()} stopped at the halt and
    {(~ncldv_stops["halted"]).sum()} at the cap of {ncldv_stops["segments"].max()}
    segments; each then ran {ncldv_stops["post_stop_segments"].max()} segments past
    its stop. Recomputing the rule at $\\tau$ = {_tau_run:g} from the checkpoint
    rows gives the recorded halt for {_agree} of {ncldv_stops["halted"].sum()}
    halted surveys.
    """)

    return NCLDV_RUN, halt_at, ncldv_checkpoints, ncldv_projects, ncldv_stops


@app.cell(hide_code=True)
def halt_rule_text(halt_params, mo, ncldv_projects):
    from hifuku.constants import HALT_QD_GUARD_DOUBLINGS as _GUARD

    _p = halt_params(ncldv_projects)
    mo.md(rf"""
    ## The QD-score halt

    **The QD-score.** At each checkpoint the survey records the sum $S$ and the
    count $N$ of the log-likelihoods of the elites in its archive, and $m$, the
    lowest elite log-likelihood it has held so far. The QD-score is

    $$Q = S - N\,m,$$

    the sum over the filled niches of each elite's log-likelihood above the lowest
    elite the survey has held (Pugh et al. 2016). Every term is zero or more, so
    $Q$ counts both new niches and better elites in old ones.

    **The growth exponent.** At a checkpoint with $v$ variations, the half
    checkpoint is the earlier checkpoint whose variation count $v_h$ is nearest
    $v/2$. The growth exponent is

    $$\beta(v) = \frac{{\log_2 \left( Q_v / Q_h \right)}}{{\log_2 \left( v / v_h \right)}},$$

    with both QD-scores read at the same offset, the running minimum $m$ of the
    later checkpoint. It is the slope of $Q$ against $v$ on logarithmic axes, so
    each doubling of effort multiplies $Q$ by $2^\beta$. As the archive settles,
    $Q$ grows more slowly and $\beta$ falls.

    **The halt.** A survey halts at the first checkpoint where
    $\beta \le \tau$, and where the reading at its half checkpoint is at or below
    $\tau$ as well, so that the low reading holds across two consecutive doublings.
    The rule judges no checkpoint before {_GUARD} doublings past the first
    checkpoint. These surveys ran with $\tau$ = {_p.qd_tau:g}.

    The walk does not read $\tau$; $\tau$ only decides where a survey stops. So the
    checkpoint at which any other $\tau$ would have halted the same survey can be
    found exactly from its recorded QD-scores, and the segments each survey ran
    past its stop show what a later stop would have added.
    """)

    return


@app.cell(hide_code=True)
def qd_halt_figure(
    FuncFormatter,
    Line2D,
    halt_at,
    halt_params,
    mo,
    ncldv_checkpoints,
    ncldv_projects,
    ncldv_stops,
    pl,
    plt,
    save_figure,
    share_colors,
):
    # The QD-score and its growth exponent at every checkpoint of every survey,
    # through the stop and the segments past it.  beta is drawn only past the
    # guard, where the rule reads it.  The stop is where the run halted at tau, or
    # the cap; the tau = 0.25 halt is found from the same records with halt_at.
    _TAU_HIGH = 0.25
    _tau = float(halt_params(ncldv_projects).qd_tau)
    _anchors = set(next(iter(ncldv_projects.values())).framework.charts[0].anchors)
    _genes = sorted(ncldv_stops["gene"].unique().to_list(),
                    key=lambda _g: (_g not in _anchors, _g))
    _color = share_colors(ncldv_stops["topological"].unique().to_list())
    _beta_top = 1.0


    def _draw_gene(_ax_q, _ax_b, _gene):
        """Draw one gene's row of the figure, and return its tau = 0.25 halts."""
        _halts = 0
        for _s in ncldv_stops.filter(pl.col("gene") == _gene).iter_rows(named=True):
            _rows = ncldv_checkpoints.filter(
                (pl.col("gene") == _gene) & (pl.col("topological") == _s["topological"])
                & (pl.col("seed") == _s["seed"]) & (pl.col("variations") > 0))
            _col = _color[_s["topological"]]
            for _past, _lw, _alpha in ((False, 0.9, 0.85), (True, 0.7, 0.35)):
                _part = _rows.filter(pl.col("past_stop") == _past)
                _ax_q.plot(_part["variations"], _part["qd"], color=_col, lw=_lw,
                           alpha=_alpha)
                _judged = _part.filter(pl.col("past_guard"))
                _ax_b.plot(_judged["variations"], _judged["beta"], color=_col,
                           lw=_lw, alpha=_alpha)
            _at_stop = _rows.filter(pl.col("variations") == _s["stop"]).row(0, named=True)
            _mk = dict(marker="o", ms=5, mec="white", mew=0.6) if _s["halted"] else \
                dict(marker="x", ms=5, mew=1.2)
            _ax_q.plot(_s["stop"], _at_stop["qd"], color=_col, ls="none", zorder=3, **_mk)
            _ax_b.plot(_s["stop"], min(_at_stop["beta"], _beta_top), color=_col,
                       ls="none", zorder=3, **_mk)
            _high = halt_at(_rows, _TAU_HIGH)
            if _high is not None:
                _halts += 1
                _at_high = _rows.filter(pl.col("variations") == _high).row(0, named=True)
                _ax_b.plot(_high, _at_high["beta"], marker="D", ms=4, mfc="none",
                           mec=_col, mew=1.0, ls="none", zorder=3)
        _ax_q.set_title(f"{_gene} ({'anchor' if _gene in _anchors else 'not an anchor'})",
                        loc="left", fontsize=10)
        _ax_q.set_yscale("log")
        _ax_q.set_ylabel("QD-score $Q$")
        _ax_b.set_ylim(0, _beta_top)
        _ax_b.set_ylabel(r"$\beta$")
        for _t in (_tau, _TAU_HIGH):
            _ax_b.axhline(_t, color="0.35", lw=0.8, ls=(0, (4, 2)))
            _ax_b.text(1.0, _t, rf" $\tau$ = {_t:g}", transform=_ax_b.get_yaxis_transform(),
                       va="center", ha="left", fontsize=8, color="0.3")
        for _ax in (_ax_q, _ax_b):
            _ax.set_xscale("log")
            _ax.xaxis.set_major_formatter(FuncFormatter(
                lambda _x, _pos: f"{_x / 1e6:g}M" if _x >= 1e6 else f"{_x / 1e3:g}k"))
            for _side in ("top", "right"):
                _ax.spines[_side].set_visible(False)
        return _halts


    _handles = [Line2D([], [], color=_color[_sh], lw=1.5,
                       label=f"{_sh:.0%} topological moves") for _sh in sorted(_color)]
    _handles += [
        Line2D([], [], color="0.3", lw=0.7, alpha=0.4, label="past the stop"),
        Line2D([], [], color="0.3", marker="o", ls="none", mec="white", ms=5,
               label=f"halt at τ = {_tau:g}"),
        Line2D([], [], color="0.3", marker="x", ls="none", mew=1.2, ms=5,
               label="cap, no halt"),
        Line2D([], [], color="0.3", marker="D", ls="none", mfc="none", ms=4,
               label=f"halt at τ = {_TAU_HIGH:g}")]

    _fig, _axes = plt.subplots(len(_genes), 2, figsize=(12, 2.8 * len(_genes) + 0.8),
                               sharex=True, squeeze=False)
    _high_halts = sum(_draw_gene(*_axes[_row], _gene)
                      for _row, _gene in enumerate(_genes))
    for _ax in _axes[-1]:
        _ax.set_xlabel("variations")
    _fig.legend(handles=_handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    _fig.tight_layout(rect=(0, 0.06, 0.97, 1))
    save_figure(_fig, "halt-qd-growth")

    # The first anchor gene alone, for the theory overview.  It is saved and not
    # shown here.
    _one, _one_axes = plt.subplots(1, 2, figsize=(12, 3.9), sharex=True)
    _draw_gene(*_one_axes, _genes[0])
    for _ax in _one_axes:
        _ax.set_xlabel("variations")
    _one.legend(handles=_handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    _one.tight_layout(rect=(0, 0.16, 0.97, 1))
    save_figure(_one, "halt-qd-growth-one-gene")
    plt.close(_one)

    mo.vstack([
        mo.md(rf"""
    **Figure 1.** The QD-score $Q$ (left) and its growth exponent $\beta$ (right)
    at every checkpoint of the {ncldv_stops.height} *Nucleocytoviricota* surveys, one row per
    gene, anchor genes first, one line per survey colored by its share of
    topological moves. Both axes of $Q$ are logarithmic, so the slope of a curve
    is $\beta$. $\beta$ is drawn from the guard on, where the rule reads it;
    values above {_beta_top:g} are clipped. Circles mark the halts at
    $\tau$ = {_tau:g} ({ncldv_stops["halted"].sum()} surveys), crosses the
    surveys that reached the cap without halting
    ({(~ncldv_stops["halted"]).sum()}), and open diamonds the checkpoint at which
    $\tau$ = {_TAU_HIGH:g} would have halted the same survey ({_high_halts}
    surveys). Faint lines are the {ncldv_stops["post_stop_segments"].max()}
    segments each survey ran past its stop.
    """),
        _fig,
    ])

    return


@app.cell(hide_code=True)
def tau_sweep(
    FuncFormatter,
    Line2D,
    halt_at,
    mo,
    ncldv_checkpoints,
    ncldv_stops,
    pl,
    plt,
    save_figure,
):
    # The halt at each tau, found exactly from every survey's record with halt_at,
    # and what the archive still gained after it.  The record runs past the stop,
    # so a survey stopped by the cap can still show where a tau would have halted
    # it.  The final archive is the archive at the end of the record, after the
    # segments past the stop.  A survey with no halt at a tau within its record is
    # kept, drawn at the end of its record, since its halt lies later still.
    _taus = (0.4, 0.3, 0.25, 0.2, 0.15, 0.1)
    _gene_color = dict(zip(["capsid-polinto", "vltf3", "primase", "rnapol2"],
                           ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    _mix_marker = {0.01: "v", 0.05: "D", 0.15: "o", 0.35: "s", 0.65: "^"}

    _rows = []
    for _s in ncldv_stops.iter_rows(named=True):
        _rec = ncldv_checkpoints.filter(
            (pl.col("gene") == _s["gene"]) & (pl.col("topological") == _s["topological"])
            & (pl.col("seed") == _s["seed"]))
        _final = _rec.row(-1, named=True)
        for _t in _taus:
            _h = halt_at(_rec, _t)
            _at = (_final if _h is None
                   else _rec.filter(pl.col("variations") == _h).row(0, named=True))
            _rows.append({
                "gene": _s["gene"], "topological": _s["topological"],
                "seed": _s["seed"], "tau": _t, "halts": _h is not None,
                "variations": _at["variations"],
                "niche_share": _at["n_filled"] / _final["n_filled"],
                "gain_after": _final["best_logL"] - _at["best_logL"]})
    ncldv_tau_sweep = pl.DataFrame(_rows)

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.6))
    _panels = [("variations", "variations at the halt", "log"),
               ("niche_share", "share of the final archive's niches", "linear"),
               ("gain_after", "best log-likelihood gained after the halt", "symlog")]
    for _ax, (_col, _label, _scale) in zip(_axes, _panels):
        for _r in ncldv_tau_sweep.iter_rows(named=True):
            _x = (_taus.index(_r["tau"])
                  + 0.16 * (list(_gene_color).index(_r["gene"]) - 1.5)
                  + 0.03 * (list(_mix_marker).index(_r["topological"])
                             - (len(_mix_marker) - 1) / 2))
            _c = _gene_color[_r["gene"]]
            _ax.plot(_x, _r[_col], _mix_marker[_r["topological"]], ms=4, alpha=0.8,
                     color=_c, mfc=_c if _r["halts"] else "none", mec=_c)
        _ax.set_xticks(range(len(_taus)), [f"{_t:g}" for _t in _taus])
        _ax.set_xlabel(r"$\tau$")
        _ax.set_ylabel(_label)
        if _scale == "log":
            _ax.set_yscale("log")
            _ax.yaxis.set_major_formatter(FuncFormatter(
                lambda _y, _pos: f"{_y / 1e6:g}M" if _y >= 1e6 else f"{_y / 1e3:g}k"))
        elif _scale == "symlog":
            _ax.set_yscale("symlog", linthresh=1.0)
            # The best log-likelihood never falls, so the gain is zero or more.
            _ax.set_ylim(bottom=0.0)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[1].axhline(1.0, color="0.35", lw=0.8)
    _handles = [Line2D([], [], color=_c, lw=0, marker="o", ms=5, label=_g)
                for _g, _c in _gene_color.items()]
    _handles += [Line2D([], [], ls="none", marker=_mk, color="0.4", ms=5,
                        label=f"{_sh:.0%} topological moves")
                 for _sh, _mk in _mix_marker.items()]
    _handles += [Line2D([], [], ls="none", marker="o", color="0.4", mfc="none", ms=5,
                        label="no halt within the record")]
    _fig.legend(handles=_handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    _fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(_fig, "halt-tau-sweep")

    _by_tau = (ncldv_tau_sweep.group_by("tau")
               .agg(pl.col("halts").sum().alias("Surveys that halt within the record"),
                    pl.col("variations").filter(pl.col("halts")).median()
                    .alias("Median variations at the halt"),
                    pl.col("niche_share").filter(pl.col("halts")).median()
                    .alias("Median share of the final niches"),
                    pl.col("gain_after").filter(pl.col("halts")).median()
                    .alias("Median best log-likelihood gained after"))
               .sort("tau", descending=True).rename({"tau": "τ"}))
    _low = _by_tau.row(-1, named=True)
    mo.vstack([
        mo.md(rf"""
    **Figure 2.** The halt at each value of $\tau$, found exactly from the record
    of every survey, one point per survey and $\tau$, colored by gene, with
    marker shapes for the mix. (a) Variations at the halt. (b) Niches filled at
    the halt, as a share of the niches in the final archive, the archive at the
    end of the record, after the segments past the stop. (c) The best
    log-likelihood the survey still gained between the halt and the end of its
    record, on an axis linear below 1 and logarithmic above. An open point is a
    survey with no halt at that $\tau$ within its record, drawn at the end of the
    record, so its halt lies later and its share is a bound. At $\tau$ =
    {_low["τ"]:g}, {_low["Surveys that halt within the record"]} of
    {ncldv_stops.height} surveys halt within their records.
    """),
        _fig,
        mo.accordion({"Medians for each τ, over the surveys that halt": _by_tau,
                      "Every survey and τ": ncldv_tau_sweep}),
    ])

    return (ncldv_tau_sweep,)


@app.cell(hide_code=True)
def predictive_check(
    FuncFormatter,
    Line2D,
    halt_at,
    halt_params,
    mo,
    ncldv_checkpoints,
    ncldv_projects,
    ncldv_stops,
    np,
    pl,
    plt,
    save_figure,
):
    # Do the accumulation functions, fitted up to the halt, predict what the
    # archive goes on to reach?  hifuku.halt.fit_models fits each function to a
    # survey's QD-scores up to its halt, as the budget projections do, and each
    # fitted model predicts the QD-score at the end of the record, which the fit
    # never saw.  Fit and target read the QD-score at one offset, the lowest elite
    # of the whole record, so the comparison is like for like.  It is made at the
    # run's tau and at tau = 0.25, where every survey halts early in its record.
    from hifuku.halt import MODELS, fit_models

    _tau = float(halt_params(ncldv_projects).qd_tau)
    _check_taus = (0.25, _tau)
    _gene_color = dict(zip(["capsid-polinto", "vltf3", "primase", "rnapol2"],
                           ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    _names = list(MODELS)

    _rows = []
    for _s in ncldv_stops.iter_rows(named=True):
        _rec = ncldv_checkpoints.filter(
            (pl.col("gene") == _s["gene"]) & (pl.col("topological") == _s["topological"])
            & (pl.col("seed") == _s["seed"]))
        _end = _rec.row(-1, named=True)
        for _t in _check_taus:
            _h = halt_at(_rec, _t)
            if _h is None or _h >= _end["variations"]:
                continue
            _fit = _rec.filter(pl.col("variations") <= _h)
            _params = fit_models(_fit["variations"].to_numpy(), _fit["qd"].to_numpy())
            for _name in _names:
                _pred = (float(MODELS[_name](float(_end["variations"]), *_params[_name]))
                         if _name in _params else float("nan"))
                _rows.append({
                    "gene": _s["gene"], "topological": _s["topological"],
                    "seed": _s["seed"], "tau": _t, "model": _name,
                    "doublings_ahead": float(np.log2(_end["variations"] / _h)),
                    "predicted_over_observed": _pred / _end["qd"]})
    ncldv_predictive = pl.DataFrame(_rows)

    from matplotlib.ticker import FixedLocator as _FixedLocator

    _fig, _axes = plt.subplots(1, len(_check_taus), figsize=(12, 4.6), sharey=True,
                               squeeze=False)
    for _ax, _t in zip(_axes[0], _check_taus):
        _part = ncldv_predictive.filter((pl.col("tau") == _t)
                                        & pl.col("predicted_over_observed").is_finite())
        for _r in _part.iter_rows(named=True):
            _x = (_names.index(_r["model"])
                  + 0.1 * (list(_gene_color).index(_r["gene"]) - 1.5)
                  + 0.025 * (_r["seed"] - 2))
            _ax.plot(_x, _r["predicted_over_observed"], "o", ms=3.5, alpha=0.8,
                     color=_gene_color[_r["gene"]])
        _ax.axhline(1.0, color="0.35", lw=0.8)
        _ax.set_yscale("log", base=2)
        # Every ratio is labeled as a decimal, at each quarter of a doubling.
        _ax.yaxis.set_major_formatter(FuncFormatter(lambda _y, _pos: f"{_y:g}"))
        _ax.yaxis.set_minor_locator(_FixedLocator(2.0 ** (np.arange(-8, 9) / 4)))
        _ax.yaxis.set_minor_formatter(FuncFormatter(lambda _y, _pos: f"{_y:.2f}"))
        _ax.tick_params(axis="y", which="minor", labelsize=8, labelcolor="0.35")
        _ax.set_xticks(range(len(_names)), [_n.replace(" (", "\n(") for _n in _names],
                       fontsize=9)
        _ahead = _part["doublings_ahead"]
        _ax.set_title(rf"(${'a' if _t == _check_taus[0] else 'b'}$) fitted to the halt at "
                      rf"$\tau$ = {_t:g}, predicting {_ahead.min():.1f} to "
                      rf"{_ahead.max():.1f} doublings ahead", loc="left", fontsize=10)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0][0].set_ylabel("predicted / observed QD-score\nat the end of the record")
    _handles = [Line2D([], [], color=_c, lw=0, marker="o", ms=5, label=_g)
                for _g, _c in _gene_color.items()]
    _fig.legend(handles=_handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    _fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(_fig, "halt-predictive-check")

    _summary = (ncldv_predictive.filter(pl.col("predicted_over_observed").is_finite())
                .group_by("tau", "model")
                .agg(pl.len().alias("Surveys"),
                     pl.col("predicted_over_observed").median().alias("Median"),
                     pl.col("predicted_over_observed").min().alias("Lowest"),
                     pl.col("predicted_over_observed").max().alias("Highest"))
                .sort("tau", "model", descending=[True, False]).rename({"tau": "τ"}))
    _failed = ncldv_predictive.filter(~pl.col("predicted_over_observed").is_finite()).height
    mo.vstack([
        mo.md(rf"""
    **Figure 3.** Whether the accumulation functions of Soberón and Llorente
    (1993), fitted to a survey's QD-scores up to its halt, predict the QD-score
    the survey reaches at the end of its record, which the fit did not see. Each
    point is one survey and one function, colored by gene; a point on the line is
    a correct prediction, and a point below it an underestimate. The fits are
    those of `hifuku.halt.fit_models`, which the budget projections use. (a) Fits
    up to the halt at $\tau$ = {_check_taus[0]:g}; (b) up to the halt at
    $\tau$ = {_check_taus[1]:g}, for the surveys that halt there within their
    record. {_failed} fits failed and are not drawn.
    """),
        _fig,
        mo.accordion({"Predicted over observed, by τ and function": _summary,
                      "Every survey, τ and function": ncldv_predictive}),
    ])

    return


@app.cell(hide_code=True)
def post_stop_hypsometry(
    continuation_runs,
    mo,
    ncldv_projects,
    np,
    plt,
    save_figure,
    segment_runs,
):
    # The hypsometric curve of every Nucleocytoviricota survey through the whole record, past
    # the stop as well, from the exact archives a survey stores at each segment end.
    # The segments are of equal length, so the archives drawn are the segment ends
    # nearest 1, 2, 4, 8, 16 ... million variations, which are spaced about evenly
    # in log variations, with the archive at the stop and the final archive marked.
    # Each curve plots the log-likelihood of every elite in the archive against the
    # niches at or above it.  No niche is ever lost or worsened, so a survey's
    # curve moves only up or to the right.  One figure per gene: a row per mix and
    # a column per seed.
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap, LogNorm


    def _curve(_record):
        return np.sort([_e.logL for _e in _record.archive.elites.values()])[::-1]


    _anchors = set(next(iter(ncldv_projects.values())).framework.charts[0].anchors)
    _surveys = {}
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _runs = _segments + continuation_runs(_project)
        _v = np.array([float(_r.surveys[0].snapshot.variations) for _r in _runs])
        _targets = 1e6 * 2.0 ** np.arange(0, int(np.log2(_v[-1] / 1e6)) + 1)
        _picked = sorted({int(np.argmin(np.abs(np.log2(_v / _t)))) for _t in _targets})
        _stop = _segments[-1].surveys[0]
        _share = round(_stop.params["p_move_spr"] + _stop.params["p_move_nni"], 3)
        _surveys[(_stop.gene, _share, _stop.seed)] = {
            "doubling": [(_v[_k], _curve(_runs[_k].surveys[0])) for _k in _picked],
            "stop": _curve(_stop), "final": _curve(_runs[-1].surveys[0]),
            "halted": bool(_stop.halted)}
    _genes = sorted({_g for _g, _s, _seed in _surveys},
                    key=lambda _g: (_g not in _anchors, _g))
    _shares = sorted({_s for _g, _s, _seed in _surveys})
    _seeds = sorted({_seed for _g, _s, _seed in _surveys})
    _all_v = [_v for _x in _surveys.values() for _v, _c in _x["doubling"]]
    _norm = LogNorm(vmin=min(_all_v), vmax=max(_all_v))
    _cmap = plt.cm.Blues
    # The curves use the darker three quarters of the map, so that the earliest
    # archive stays visible, and the color bar shows the same range.
    _LIGHTEST = 0.25
    _bar_cmap = ListedColormap(_cmap(np.linspace(_LIGHTEST, 1.0, 256)))
    _bar_ticks = [_t for _t in 1e6 * 2.0 ** np.arange(0, 12)
                  if _norm.vmin <= _t <= _norm.vmax]

    _figures = []
    for _gene in _genes:
        _fig, _axes = plt.subplots(len(_shares), len(_seeds),
                                   figsize=(2.9 * len(_seeds), 2.4 * len(_shares) + 0.6),
                                   sharex=True, sharey=True, squeeze=False)
        for _r, _share in enumerate(_shares):
            for _c, _seed in enumerate(_seeds):
                _ax = _axes[_r][_c]
                _x = _surveys.get((_gene, _share, _seed))
                if _x is None:
                    _ax.set_axis_off()
                    continue
                for _v, _y in _x["doubling"]:
                    _ax.plot(np.arange(1, len(_y) + 1), _y,
                             color=_cmap(_LIGHTEST + (1.0 - _LIGHTEST) * _norm(_v)), lw=0.9)
                _ax.plot(np.arange(1, len(_x["stop"]) + 1), _x["stop"], color="0.1",
                         lw=1.3, ls=(0, (4, 2)))
                _ax.plot(np.arange(1, len(_x["final"]) + 1), _x["final"],
                         color="#c0392b", lw=1.1)
                _note = "" if _x["halted"] else ", cap"
                _ax.set_title(f"{_share:.0%} topological, seed {_seed}{_note}", fontsize=8)
                if _c == 0:
                    _ax.set_ylabel("log-likelihood", fontsize=8)
                if _r == len(_shares) - 1:
                    _ax.set_xlabel("niches at or above", fontsize=8)
                _ax.tick_params(labelsize=7)
                for _side in ("top", "right"):
                    _ax.spines[_side].set_visible(False)
        _fig.suptitle(f"{_gene} ({'anchor' if _gene in _anchors else 'not an anchor'})",
                      fontsize=11)
        _fig.tight_layout(rect=(0, 0, 0.94, 1))
        _bar = _fig.colorbar(ScalarMappable(norm=_norm, cmap=_bar_cmap),
                             ax=_axes.ravel().tolist(), fraction=0.015, pad=0.01)
        _bar.set_label("variations", fontsize=8)
        _bar.minorticks_off()
        _bar.set_ticks(_bar_ticks, labels=[f"{_t / 1e6:g}M" for _t in _bar_ticks])
        _bar.ax.tick_params(labelsize=7)
        save_figure(_fig, f"halt-post-stop-hypsometry-{_gene}")
        _figures.append(_fig)

    mo.vstack([
        mo.md(f"""
    **Figure 4.** The hypsometric curve of each of the {len(_surveys)}
    *Nucleocytoviricota* surveys through the whole record, the segments past the stop included, from
    the exact archives stored at segment ends: every elite in the archive, against
    the niches at or above it. One figure per gene, with a row per mix and a
    column per seed, and one vertical scale within a gene. The blue curves are the
    archives at the segment ends nearest 1, 2, 4, 8 and 16 million variations, from
    light (early) to dark (late), on one color scale for every survey, so they are
    spaced about evenly in log variations. The dashed black curve is the archive
    at the survey's stop, at the halt or, in a panel marked "cap", at the cap; the
    red curve is the final archive, after the segments past the stop. Where the
    red curve lies on the dashed one, the archive changed little after the stop.
    """),
        *_figures,
    ])

    return


@app.cell(hide_code=True)
def rate_rule(
    FuncFormatter,
    Line2D,
    halt_params,
    mo,
    ncldv_checkpoints,
    ncldv_projects,
    ncldv_stops,
    ncldv_tau_sweep,
    pl,
    plt,
    save_figure,
):
    # Where the rate rule would have halted the same surveys.  Every checkpoint
    # records the two trailing-window rates whatever rule the survey ran under, and
    # the rate rule halts at the first checkpoint where both are at or below their
    # thresholds (hifuku.driver.survey_halted), with no guard.  The thresholds
    # are the ones these surveys carry in their parameters.
    _p = halt_params(ncldv_projects)
    _eps_c, _eps_p = float(_p.rate_coverage_eps), float(_p.rate_precision_eps)
    _tau = float(_p.qd_tau)
    _gene_color = dict(zip(["capsid-polinto", "vltf3", "primase", "rnapol2"],
                           ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))

    _rows = []
    for _s in ncldv_stops.iter_rows(named=True):
        _rec = ncldv_checkpoints.filter(
            (pl.col("gene") == _s["gene"]) & (pl.col("topological") == _s["topological"])
            & (pl.col("seed") == _s["seed"]))
        _final = _rec.row(-1, named=True)
        _hit = _rec.filter((pl.col("growth_rate") <= _eps_c)
                           & (pl.col("refinement_rate") <= _eps_p))
        _row = {"gene": _s["gene"], "topological": _s["topological"], "seed": _s["seed"],
                "rate_halts": not _hit.is_empty(),
                "rate_halt": None if _hit.is_empty() else int(_hit["variations"][0]),
                "rate_niche_share": (None if _hit.is_empty()
                                     else _hit["n_filled"][0] / _final["n_filled"])}
        for _t in (0.25, _tau):
            _q = ncldv_tau_sweep.filter(
                (pl.col("gene") == _s["gene"]) & (pl.col("topological") == _s["topological"])
                & (pl.col("seed") == _s["seed"]) & (pl.col("tau") == _t)).row(0, named=True)
            _row[f"qd_halt_{_t:g}"] = _q["variations"] if _q["halts"] else None
            _row[f"qd_niche_share_{_t:g}"] = _q["niche_share"] if _q["halts"] else None
        _rows.append(_row)
    ncldv_rate_rule = pl.DataFrame(_rows)

    _fmt = FuncFormatter(lambda _x, _pos: f"{_x / 1e6:g}M" if _x >= 1e6 else f"{_x / 1e3:g}k")
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(12, 4.8))
    _both = ncldv_rate_rule.filter(pl.col("rate_halts"))
    for _r in _both.iter_rows(named=True):
        _c = _gene_color[_r["gene"]]
        for _t, _filled in ((0.25, False), (_tau, True)):
            _y = _r[f"qd_halt_{_t:g}"]
            if _y is not None:
                _a.plot(_r["rate_halt"], _y, "o", ms=4.5, color=_c,
                        mfc=_c if _filled else "none", mec=_c, alpha=0.85)
    _lims = [min(_both["rate_halt"].min(), ncldv_rate_rule["qd_halt_0.25"].min()) / 1.3,
             ncldv_checkpoints["variations"].max() * 1.3]
    _a.plot(_lims, _lims, color="0.35", lw=0.8)
    _a.set_xscale("log"); _a.set_yscale("log")
    _a.set_xlim(_lims); _a.set_ylim(_lims)
    _a.xaxis.set_major_formatter(_fmt); _a.yaxis.set_major_formatter(_fmt)
    _a.set_xlabel("rate-rule halt (variations)")
    _a.set_ylabel("QD-score halt (variations)")
    _a.set_title(r"(a) open: $\tau$ = 0.25; filled: $\tau$ = " + f"{_tau:g}", loc="left",
                 fontsize=10)

    _cols = [("rate_niche_share", "rate rule"), ("qd_niche_share_0.25", r"$\tau$ = 0.25"),
             (f"qd_niche_share_{_tau:g}", rf"$\tau$ = {_tau:g}")]
    for _k, (_col, _label) in enumerate(_cols):
        for _r in ncldv_rate_rule.iter_rows(named=True):
            if _r[_col] is None:
                continue
            _x = _k + 0.1 * (list(_gene_color).index(_r["gene"]) - 1.5)
            _b.plot(_x, _r[_col], "o", ms=3.5, alpha=0.8, color=_gene_color[_r["gene"]])
    _b.set_xticks(range(len(_cols)), [_l for _c, _l in _cols])
    _b.axhline(1.0, color="0.35", lw=0.8)
    _b.set_ylabel("share of the final archive's niches")
    _b.set_title("(b) niches filled at each halt", loc="left", fontsize=10)
    for _ax in (_a, _b):
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _handles = [Line2D([], [], color=_c, lw=0, marker="o", ms=5, label=_g)
                for _g, _c in _gene_color.items()]
    _fig.legend(handles=_handles, loc="lower center", ncol=4, frameon=False, fontsize=9)
    _fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(_fig, "halt-rate-rule")

    _ratio_high = (_both.filter(pl.col("qd_halt_0.25").is_not_null())
                   .select((pl.col("qd_halt_0.25") / pl.col("rate_halt")).median()).item())
    _ratio_low = (_both.filter(pl.col(f"qd_halt_{_tau:g}").is_not_null())
                  .select((pl.col(f"qd_halt_{_tau:g}") / pl.col("rate_halt")).median()).item())
    mo.vstack([
        mo.md(rf"""
    **Figure 5.** The rate rule on the same surveys. Every checkpoint records the
    growth rate and the refinement rate over the last {_p.rate_window}
    checkpoints, whatever rule the survey ran under, so the checkpoint at which
    the rate rule would have halted each survey is found exactly: the first where
    the growth rate is at or below {_eps_c:g} and the refinement rate at or below
    {_eps_p:g}. The rate rule halts {_both.height} of {ncldv_rate_rule.height}
    surveys within their records. (a) The QD-score halt against the rate-rule
    halt, one point per survey and $\tau$, colored by gene; the line marks equal
    halts. Over the surveys that halt under both, the QD-score halt is a median
    {_ratio_high:.2f} times the rate-rule halt at $\tau$ = 0.25 and
    {_ratio_low:.2f} times at $\tau$ = {_tau:g}. (b) Niches filled at each halt,
    as a share of the final archive's niches, for the surveys that halt within
    their records.
    """),
        _fig,
        mo.accordion({"Every survey": ncldv_rate_rule}),
    ])

    return


@app.cell(hide_code=True)
def warning_estimates(
    Line2D,
    continuation_runs,
    halt_at,
    mo,
    ncldv_checkpoints,
    ncldv_projects,
    ncldv_stops,
    np,
    pl,
    plt,
    save_figure,
    segment_runs,
):
    # Does the budget warning point a user the right way?  A user who chose
    # tau = 0.25 and a budget short of the halt sees hifuku's warning, with each
    # model's projected total variations to the halt.  Each estimate is compared
    # with the actual halt, so only the surveys that reach the 0.25 halt within
    # their records are used; the rest have no actual halt and are left out.
    # Budgets
    # are log-spaced, BUDGETS_PER_DOUBLING per doubling, from the guard to the last
    # checkpoint before the halt.  At each, the warning is rebuilt as the driver
    # builds it (hifuku.driver._qd_decision): the QD-scores so far at the running
    # minimum of the budget's checkpoint, and beta there if past the guard.  Each
    # model's raw estimate is the variations at which its growth exponent reaches
    # tau, doubled for the persistence clause, as hifuku.halt.projected_totals
    # computes it; "shown" marks the estimates the warning reports after its
    # filter.  Each estimate is compared with the actual halt.
    from hifuku.halt import (MODELS as _MODELS, fit_models as _fit_models,
                             growth_exponent as _growth_exponent,
                             past_guard as _past_guard, qd_scores as _qd_scores,
                             variations_to_tau as _variations_to_tau)

    _TAU = 0.25
    BUDGETS_PER_DOUBLING = 8
    _gene_color = dict(zip(["capsid-polinto", "vltf3", "primase", "rnapol2"],
                           ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]))
    _models = list(_MODELS)

    _rows, _left_out = [], 0
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _last = (continuation_runs(_project) or _segments)[-1].surveys[0]
        _stop = _segments[-1].surveys[0]
        _share = round(_stop.params["p_move_spr"] + _stop.params["p_move_nni"], 3)
        _rec = ncldv_checkpoints.filter(
            (pl.col("gene") == _stop.gene) & (pl.col("topological") == _share)
            & (pl.col("seed") == _stop.seed))
        _actual = halt_at(_rec, _TAU)
        if _actual is None:
            _left_out += 1
            continue
        _v_all = np.array([_h[0] for _h in _last.history], float)
        _q_all = np.asarray(_last.qd, float)
        _start = _v_all[_v_all > 0][0] * 4.0
        _targets = _start * 2.0 ** (np.arange(0, 64) / BUDGETS_PER_DOUBLING)
        _idx = sorted({int(np.searchsorted(_v_all, _t, side="right")) - 1
                       for _t in _targets if _t < _actual})
        for _i in _idx:
            _v, (_s, _c, _m) = _v_all[:_i + 1], _q_all[:_i + 1].T
            _used = float(_v[-1])
            if _used >= _actual or not _past_guard(_v, _i):
                continue
            _qd = _qd_scores(_s, _c, _m[-1])
            _beta = _growth_exponent(_v, _qd, _i)
            _fits = _fit_models(_v, _qd)
            for _name in _models:
                _target = None
                if _name in _fits:
                    try:
                        _target = _variations_to_tau(_name, _fits[_name], _TAU)
                    except (ValueError, ZeroDivisionError, OverflowError, RuntimeError):
                        _target = None
                if _target is None or not np.isfinite(_target):
                    _est, _shown = None, False
                else:
                    _est = 2.0 * _target
                    _shown = not (_target <= _used and (_beta is None or _beta > _TAU)) \
                        and _est > _used
                _rows.append({
                    "gene": _stop.gene, "topological": _share, "seed": _stop.seed,
                    "budget": _used, "actual": float(_actual), "model": _name,
                    "estimate": _est, "shown": _shown})
    ncldv_warning = pl.DataFrame(_rows).with_columns(
        (pl.col("budget") / pl.col("actual")).alias("budget_fraction"),
        (pl.col("estimate") / pl.col("actual")).alias("ratio"),
        (2.0 * pl.col("budget") / pl.col("actual")).alias("naive_ratio"))

    _est = ncldv_warning.filter(pl.col("ratio").is_not_null()).with_columns(
        ((pl.col("ratio") >= 0.1) & (pl.col("ratio") <= 10.0)).alias("within_10"),
        (pl.col("ratio").log().abs() < pl.col("naive_ratio").log().abs()).alias("beats_naive"))


    def _rates(_frame):
        return _frame.group_by("model").agg(
            pl.len().alias("Estimates"),
            pl.col("within_10").mean().alias("Within a factor of 10"),
            pl.col("beats_naive").mean().alias("Beats twice the budget"),
            pl.col("ratio").log10().abs().median().alias("Median |log10 ratio|"),
        ).sort("model")


    _raw_rates = _rates(_est)
    _shown_rates = _rates(_est.filter(pl.col("shown")))
    _naive_median = float(_est.select(pl.col("naive_ratio").log10().abs().median()).item())


    def _bracket(_frame):
        _b = (_frame.group_by("gene", "topological", "seed", "budget")
              .agg(pl.col("ratio").min().alias("lo"), pl.col("ratio").max().alias("hi"),
                   pl.len().alias("n")))
        _two = _b.filter(pl.col("n") >= 2)
        return _b.height, _two.height, int(((_two["lo"] <= 1.0) & (_two["hi"] >= 1.0)).sum())


    _raw_b = _bracket(_est)
    _shown_b = _bracket(_est.filter(pl.col("shown")))
    _n_budgets = ncldv_warning.select("gene", "topological", "seed", "budget").unique().height
    _n_surveys = ncldv_warning.select("gene", "topological", "seed").unique().height

    _fig, _axes = plt.subplots(1, len(_models), figsize=(15, 5), sharey=True, squeeze=False)
    for _ax, _name in zip(_axes[0], _models):
        _part = _est.filter(pl.col("model") == _name)
        for (_g, _sh, _sd), _sv in _part.group_by(["gene", "topological", "seed"]):
            _sv = _sv.sort("budget")
            _col = _gene_color[_g]
            _ax.plot(_sv["budget_fraction"], _sv["ratio"], color=_col, lw=0.6, alpha=0.2)
            _on = _sv.filter(pl.col("shown"))
            _ax.plot(_on["budget_fraction"], _on["ratio"], "o", ms=2.2, color=_col, alpha=0.85)
            _off = _sv.filter(~pl.col("shown"))
            _ax.plot(_off["budget_fraction"], _off["ratio"], "o", ms=2.2, color=_col, alpha=0.15)
        _x = np.array([_est["budget_fraction"].min(), 1.0])
        _ax.axhspan(0.1, 10.0, color="0.92", zorder=0)
        _ax.axhline(1.0, color="0.3", lw=0.8)
        _ax.plot(_x, 2.0 * _x, color="0.3", lw=0.9, ls=(0, (4, 2)))
        _ax.set_xscale("log"); _ax.set_yscale("log")
        _side_of_line = _ax.get_yaxis_transform()
        _ax.text(0.02, 1.25, "pessimistic", transform=_side_of_line, ha="left",
                 va="bottom", fontsize=8, color="0.25")
        _ax.text(0.02, 0.8, "optimistic", transform=_side_of_line, ha="left",
                 va="top", fontsize=8, color="0.25")
        _ax.set_title(_name, loc="left", fontsize=10)
        _ax.set_xlabel("budget / actual halt")
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _axes[0][0].set_ylabel("estimated halt / actual halt")
    _handles = [Line2D([], [], color=_c, lw=0, marker="o", ms=5, label=_g)
                for _g, _c in _gene_color.items()]
    _handles += [Line2D([], [], color="0.3", lw=0.9, ls=(0, (4, 2)),
                        label="naive guess: twice the budget")]
    _fig.legend(handles=_handles, loc="lower center", ncol=5, frameon=False, fontsize=9)
    _fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(_fig, "halt-warning-estimates")

    mo.vstack([
        mo.md(rf"""
    ## Does the budget warning point the right way?

    A user who chooses $\tau$ = {_TAU:g} and a budget that runs out before the halt
    sees hifuku's budget warning, which gives, for each accumulation function, its
    projected total variations to the halt. These are estimates; they only need to
    point in the right direction. Three criteria are reported, each as how often it
    is met: an estimate within a factor of 10 of the actual halt; an estimate
    closer to the actual halt than the naive guess that the halt lies at twice the
    budget spent (the persistence clause needs at least one more doubling); and
    the estimates of one warning bracketing the actual halt.

    {_n_surveys} of {ncldv_stops.height} surveys reached the $\tau$ = {_TAU:g}
    halt within their records, so their actual halt is exact. The other
    {_left_out} have no halt at $\tau$ = {_TAU:g} within their records, and so no
    actual halt to compare an estimate with; they are left out. Budgets are spaced {BUDGETS_PER_DOUBLING} per doubling,
    from the guard to the last checkpoint before the halt: {_n_budgets} budgets on
    {_n_surveys} surveys (a survey that halts within its first doublings gives
    few). At each, each function's estimate is computed as the warning computes
    it, before its filter; faint points are estimates the warning would not show.

    **Figure 6.** Estimated over actual halt against the budget as a fraction of
    the actual halt, one line per survey and function, colored by gene. An
    estimate above the line at 1 is pessimistic about the run budget: it asks for
    more variations than the halt needed. An estimate below it is optimistic: it
    asks for fewer, so a run given that budget would stop short. The grey
    band is a factor of 10 either side of the actual halt; the dashed line is the
    naive guess, whose median error is a factor of {10 ** _naive_median:.1f}.
    Estimates of one warning bracket the halt at {_raw_b[2]} of {_raw_b[1]}
    budgets with two or more estimates, and at {_shown_b[2]} of {_shown_b[1]}
    counting only the estimates the warning shows.
    """),
        _fig,
        mo.md("**How often each criterion is met, over every estimate:**"),
        _raw_rates,
        mo.md("**Over the estimates the warning shows:**"),
        _shown_rates,
        mo.accordion({"Every survey, budget and function": ncldv_warning}),
    ])

    return (ncldv_warning,)


@app.cell(hide_code=True)
def warning_guidance(mo, ncldv_checkpoints, ncldv_warning, pl):
    # Guidance for reading the budget warning, from the estimates of Figure 6.
    # Two tables: how often each function's estimate is within a factor of 10 of
    # the halt, by variations per niche filled at the budget, which a user can see
    # when the warning appears; and the median estimate over the actual halt, by
    # the fraction of the halt already spent, which shows the direction of the
    # error at each stage.  A function is called reliable from the lowest band
    # from which every later band has at least RELIABLE of its estimates within a
    # factor of 10.
    RELIABLE = 0.9
    _niche_edges = [50, 100, 200, 400, 800, 1600]
    _niche_labels = ["under 50", "50 to 100", "100 to 200", "200 to 400",
                     "400 to 800", "800 to 1,600", "over 1,600"]
    _stage_edges = [1 / 256, 1 / 64, 1 / 16, 1 / 4, 1 / 2]
    _stage_labels = ["under 1/256", "1/256 to 1/64", "1/64 to 1/16", "1/16 to 1/4",
                     "1/4 to 1/2", "1/2 to 1"]
    _models = sorted(ncldv_warning["model"].unique().to_list())

    _cp = ncldv_checkpoints.select(
        "gene", "topological", "seed",
        pl.col("variations").cast(pl.Float64).alias("budget"), "n_filled")
    _w = (ncldv_warning.filter(pl.col("ratio").is_not_null())
          .join(_cp, on=["gene", "topological", "seed", "budget"], how="left")
          .with_columns(
              # Enum keeps the bands in their numeric order; a cut gives a Categorical,
              # which would sort alphabetically.
              (pl.col("budget") / pl.col("n_filled")).cut(_niche_edges, labels=_niche_labels)
              .cast(pl.Enum(_niche_labels)).alias("per_niche"),
              pl.col("budget_fraction").cut(_stage_edges, labels=_stage_labels)
              .cast(pl.Enum(_stage_labels)).alias("stage"),
              ((pl.col("ratio") >= 0.1) & (pl.col("ratio") <= 10.0)).alias("within_10")))

    _by_niche = (_w.group_by("per_niche", "model").agg(pl.col("within_10").mean())
                 .pivot(on="model", index="per_niche", values="within_10")
                 .sort("per_niche").select("per_niche", *_models)
                 .rename({"per_niche": "Variations per niche filled"}))
    _by_stage = (_w.group_by("stage", "model").agg(pl.col("ratio").median())
                 .pivot(on="model", index="stage", values="ratio")
                 .sort("stage").select("stage", *_models)
                 .rename({"stage": "Share of the halt spent"}))


    def _reliable_from(_model):
        """The lowest per-niche band from which every later band meets RELIABLE."""
        _rates = _by_niche.select("Variations per niche filled", _model).drop_nulls().rows()
        for _k in range(len(_rates)):
            if all(_r >= RELIABLE for _b, _r in _rates[_k:]):
                return _rates[_k][0]
        return None


    _from = {_m: (f"{_b} variations per niche" if (_b := _reliable_from(_m))
                  else "no band of these surveys") for _m in _models}
    _stage = {_m: dict(_by_stage.select("Share of the halt spent", _m).rows()) for _m in _models}
    _log, _clench, _negexp = "logarithmic", "Clench (Michaelis-Menten)", "negative exponential"
    _first, _last = _stage_labels[0], _stage_labels[-1]
    mo.vstack([
        mo.md(rf"""
    ### Reading the budget warning

    **When each estimate can be trusted.** The share of estimates within a factor
    of 10 of the actual halt, by the variations spent per niche filled when the
    budget ran out, a quantity the user can read off the run. A function is
    reliable from the band at which {RELIABLE:.0%} or more of its estimates fall
    within a factor of 10 and stay there: the logarithmic estimate from
    {_from[_log]}, the Clench estimate from {_from[_clench]}, and the
    negative-exponential estimate from {_from[_negexp]}.
    """),
        _by_niche,
        mo.md(rf"""
    **Which way each estimate errs.** The median estimate over the actual halt, by
    the share of the halt already spent. Above 1 an estimate is pessimistic about
    the budget, below 1 optimistic.
    """),
        _by_stage,
        mo.md(rf"""
    **Guidance**, at $\tau$ = 0.25 on these surveys:

    - The logarithmic estimate is the one to budget from. It is within a factor of
      10 from the first budgets, starts slightly optimistic (a median
      {_stage[_log][_first]:.2f} of the halt in the first band) and turns
      pessimistic as the run proceeds (a median {_stage[_log][_last]:.2f} in the
      last), so a budget taken from it usually reaches the halt with a modest
      margin.
    - The Clench and negative-exponential estimates are optimistic from
      {_stage_labels[1].split(" to ")[0]} of the halt on, from a median
      {_stage[_clench][_stage_labels[1]]:.2f} and
      {_stage[_negexp][_stage_labels[1]]:.2f} of the halt there to
      {_stage[_clench][_last]:.2f} and {_stage[_negexp][_last]:.2f} late. Before
      that the negative-exponential estimate is erratic (a median
      {_stage[_negexp][_first]:.1f} of the halt in the first band). Read them as
      lower bounds, and not before the variations per niche they need to be
      reliable.
    - The halt usually lies between the saturating estimates and the logarithmic
      one.
    """),
    ])

    return


@app.cell(hide_code=True)
def appendix(NCLDV_RUN, mo, ncldv_stops, run_commits):
    mo.vstack([
        mo.md(r"""
    ## Appendix

    The run directory this notebook reads, with the commits of the code that made
    it: the commit of the launch, and the commit of each resume of it. Every
    survey's stop. The helper functions are in the `analysis_functions` cell.
    """),
        run_commits([NCLDV_RUN]),
        mo.accordion({"Every survey's stop": ncldv_stops}),
    ])
    return


if __name__ == "__main__":
    app.run()
