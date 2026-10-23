import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell
def analysis_functions():
    import re

    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from matplotlib.lines import Line2D
    from matplotlib.ticker import (FuncFormatter, MaxNLocator,
                                   MultipleLocator)
    from hifuku.survey_io import Survey

    # The analysis of a move-mix run, as functions, so that every dataset in the
    # sequence is read, checked and drawn the same way.


    def read_chains(*runs):
        """Every project file of the given run directories, by directory and stem.

        A run directory holds one project file per chain, or one project.h5 that
        holds every chain.  Every file is read with its seals checked, so a
        damaged or edited file stops here.
        """
        return {f"{_run.name}/{_path.stem}": Survey.load(_path)
                for _run in runs for _path in sorted(_run.glob("*.h5"))}


    def leg_table(projects):
        """One row per leg: its file, label, numeric leg, size and halt."""
        return (pl.concat([
                    _project.index()
                    .select("label", "gene", "n_filled", "best_logL",
                            "converged", "n_iters", "seed", "n_walkers",
                            "checkpoint_every")
                    .with_columns(pl.lit(_file).alias("file"))
                    for _file, _project in projects.items()])
                .with_columns(pl.col("label").str.extract(r"L(\d+)$")
                              .cast(pl.Int64).alias("leg"))
                .sort("file", "leg"))


    #: A label reads <gene>__m<mix>-s<seed>-L<leg>, or m<mix>-s<seed>-L<leg> in
    #: runs made before labels carried the gene.
    _LABEL = re.compile(r"(?:.+__)?m(\d+)-s(\d+)-L(\d+)$")


    def build_curves(projects):
        """One row per checkpoint of every chain, after checking each chain.

        The gene is read from the record, and the mix, seed and leg from the
        label; the leg becomes a number, so legs sort as numbers.  Each leg's
        history carries its parent's rows, so the last leg holds the whole curve.
        That is checked, not assumed: every leg must continue the leg before it,
        and its history must begin with that leg's history.  Two files holding the
        same gene, mix and seed are refused, not merged.
        """
        _chains, _anchors, _owner = {}, set(), {}
        for _file, _project in projects.items():
            _anchors |= set(_project.framework.charts[0].anchors)
            for _run in _project.runs:
                _mix, _seed, _leg = map(int, _LABEL.match(_run.label).groups())
                _key = (_run.surveys[0].gene, _mix, _seed)
                if _owner.setdefault(_key, _file) != _file:
                    raise ValueError(f"{_key} is a chain in both {_owner[_key]} "
                                     f"and {_file}")
                _chains.setdefault(_key, []).append((_leg, _run))

        _rows = []
        for (_gene, _mix, _seed), _chain in sorted(_chains.items()):
            _chain.sort(key=lambda _pair: _pair[0])
            _name = f"{_gene}, mix {_mix}, seed {_seed}"
            for (_k, _parent), (_next_k, _child) in zip(_chain, _chain[1:]):
                _prior = _parent.surveys[0].history
                _later = _child.surveys[0].history
                if _child.surveys[0].parent != _parent.run_id:
                    raise ValueError(f"leg {_next_k} of {_name} does not "
                                     f"continue leg {_k}")
                if not np.array_equal(_later[:len(_prior)], _prior,
                                      equal_nan=True):
                    raise ValueError(f"the history of leg {_next_k} of {_name} "
                                     f"does not begin with leg {_k}'s")
            _ends = [int(_run.surveys[0].snapshot.variations)
                     for _k, _run in _chain]
            _last = _chain[-1][1].surveys[0]
            _p = _last.params
            for _variations, _filled, _best, _coverage, _precision in \
                    _last.history:
                _rows.append({
                    "gene": _gene,
                    "role": "anchor" if _gene in _anchors else "rider",
                    "mix": _mix, "seed": _seed,
                    "leg": 1 + int(np.searchsorted(_ends, _variations)),
                    "halted": bool(_last.converged),
                    "p_spr": _p["p_move_spr"], "p_nni": _p["p_move_nni"],
                    "p_slide": _p["p_move_slide"], "p_scale": _p["p_move_scale"],
                    "checkpoint_every": _p["checkpoint_every"],
                    "variations": int(_variations), "n_filled": int(_filled),
                    "best_logL": float(_best), "coverage_rate": float(_coverage),
                    "precision_rate": float(_precision)})
        return pl.DataFrame(_rows)


    def chain_summary(curves):
        """One row per chain: legs, depth reached, niches, best tree, halt."""
        return (curves.group_by("gene", "role", "mix", "seed")
                .agg(pl.col("leg").max().alias("legs"),
                     pl.col("variations").max().alias("variations"),
                     pl.col("n_filled").last().alias("n_filled"),
                     pl.col("best_logL").last().alias("best_logL"),
                     pl.col("halted").first())
                .sort("role", "gene", "mix", "seed"))


    def halt_params(projects):
        """The parameters of the first survey, which carry the halt rule."""
        return next(iter(projects.values())).runs[0].surveys[0].params


    def _variations(_x, _pos):
        return f"{_x / 1e6:g}M" if _x >= 1e6 else f"{_x / 1e3:g}k"


    def plot_curves(curves, *, tick_step=None):
        """Niches filled and the two halt rates, one row per gene.

        One line per chain, colored by mix.  Every axis is linear, which reads
        most easily; a rate of exactly zero (no new niche in the window) is
        common, and a logarithmic axis cannot show it.  A vertical line in a
        chain's color marks where it stopped: dotted where the halt fired, dashed
        where its last leg ended without one.  ``tick_step`` spaces the
        variations ticks; without it each axis carries about six, labelled in
        thousands or millions.

        Returns the figure, the number of chains that halted, and the number of
        chains.
        """
        _mixes = sorted(curves["mix"].unique().to_list())
        _color = dict(zip(_mixes, plt.cm.viridis([0.15, 0.5, 0.85][:len(_mixes)])))
        _label = {m: (f"{_r['p_spr'] + _r['p_nni']:.2f} topological "
                      f"({_r['p_spr']:.3f} SPR, {_r['p_nni']:.3f} NNI)")
                  for m in _mixes
                  for _r in [curves.filter(pl.col("mix") == m).row(0, named=True)]}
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
            for (_mix, _seed), _c in (curves
                                      .filter(pl.col("gene") == _gene,
                                              pl.col("variations") > 0)
                                      .group_by("mix", "seed",
                                                maintain_order=True)):
                _x = _c["variations"].to_numpy()
                _name = None if _mix in _shown else _label[_mix]
                _shown.add(_mix)
                _niches.plot(_x, _c["n_filled"].to_numpy(), color=_color[_mix],
                             lw=1.2, label=_name)
                _cover.plot(_x, _c["coverage_rate"].to_numpy(),
                            color=_color[_mix], lw=1.0)
                _refine.plot(_x, _c["precision_rate"].to_numpy(),
                             color=_color[_mix], lw=1.0)
                _halted = _c["halted"][0]
                _halts += int(_halted)
                _total += 1
                for _ax in (_niches, _cover, _refine):
                    _ax.axvline(_x[-1], color=_color[_mix], lw=0.9, alpha=0.8,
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
        _axes[0][1].set_title("Growth: new niches per checkpoint,\n"
                              "per niche filled", fontsize=10)
        _axes[0][2].set_title("Refinement: elite gain per checkpoint,\n"
                              "per niche, per log-likelihood range", fontsize=10)
        _handles, _names = _axes[0][0].get_legend_handles_labels()
        _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_halt_style))
        _names.append("where the halt fired")
        if _halts < _total:
            _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_end_style))
            _names.append("last leg ended, no halt")
        _axes[0][0].legend(_handles, _names, frameon=False, fontsize=8,
                           loc="lower right")
        _fig.tight_layout()
        return _fig, _halts, _total


    def halt_note(params, halts, total):
        """Markdown that says what the two rates are and how the halt reads them."""
        _window = params["gate_window"]
        return f"""
    A survey halts when two rates, each taken over the last {_window} checkpoints,
    are both at or below a threshold:

    - **Growth** is the number of new niches found in the window, divided by
      {_window} times the niches filled. It reads how fast the archive is still
      growing, relative to its size. Threshold {params['coverage_eps']:g}.
    - **Refinement** is the elite log-likelihood gained in the window, divided by
      {_window} times the niches filled times the range of elite log-likelihoods.
      It reads how fast existing elites are still improving, relative to their
      spread. Threshold {params['precision_eps']:g}.

    The thresholds are a fraction of a percent of the early rates, too small to
    draw on these axes, so each chain's stop is marked instead: {halts} of
    {total} chains halted. Neither rate exists until a survey has made
    {_window} checkpoints, so both start late. The two rates measure different
    things in different units, which is why they have separate panels.
    """

    return (
        build_curves,
        chain_summary,
        halt_note,
        halt_params,
        leg_table,
        plot_curves,
        read_chains,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Synthetic stage

    Three move mixes, three seeds, on the synthetic three-gene set (8 taxa). This
    stage tests the run script and this notebook: whether every leg resumes,
    seals and verifies, and whether the analysis reads the project file and draws
    it legibly. The dataset is too small to say anything about the move mix.
    """)
    return


@app.cell
def synthetic_load(leg_table, mo, read_chains):
    SYNTHETIC_RUN = (mo.notebook_dir().parent
                     / "datasets/move-mix/explore-20261001T071003Z")
    synthetic_projects = read_chains(SYNTHETIC_RUN)
    synthetic_legs = leg_table(synthetic_projects)
    mo.vstack([
        mo.md(f"{synthetic_legs.height} legs from `{SYNTHETIC_RUN.name}`, "
              f"{synthetic_legs['converged'].sum()} of them converged."),
        synthetic_legs,
    ])
    return (synthetic_projects,)


@app.cell
def synthetic_chains(build_curves, chain_summary, mo, synthetic_projects):
    synthetic_curves = build_curves(synthetic_projects)
    _summary = chain_summary(synthetic_curves)
    mo.vstack([
        mo.md(f"{_summary.height} chains, {synthetic_curves.height} checkpoint "
              f"rows. Every leg continues the leg before it, and every history "
              f"begins with its parent's."),
        _summary,
    ])
    return (synthetic_curves,)


@app.cell
def synthetic_plots(
    halt_note,
    halt_params,
    mo,
    plot_curves,
    synthetic_curves,
    synthetic_projects,
):
    _fig, _halts, _total = plot_curves(synthetic_curves, tick_step=50000)
    mo.vstack([
        mo.md("**Synthetic data.** These curves test the pipeline from the "
              "project file to a plot, and say nothing about the move mix.\n"
              + halt_note(halt_params(synthetic_projects), _halts, _total)),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## NCLDV, chart 0: first look

    Chart 0 of the NCLDV chart set, anchored by capsid-polinto, tf2s and vltf3.
    Four genes: capsid-polinto and vltf3 anchor the chart; primase and rnapol2
    ride it. Three move mixes, the prune-regraft share of topological moves held
    at 0.286. Every gene runs at 384 walkers and a checkpoint every 3072
    variations, the same for every mix, and each chain runs in legs that double
    from two checkpoints until the survey halts.

    This dataset generates hypotheses. Nothing here is evidence for one; the
    test of a hypothesis is the GTDB dataset.
    """)
    return


@app.cell
def ncldv_load(leg_table, mo, read_chains):
    NCLDV_RUNS = [
        mo.notebook_dir().parent / "datasets/move-mix/explore-20261023T023641Z",
    ]
    ncldv_projects = read_chains(*NCLDV_RUNS)
    ncldv_legs = leg_table(ncldv_projects)
    mo.vstack([
        mo.md(f"{len(ncldv_projects)} chain files and {ncldv_legs.height} legs "
              f"from {', '.join(f'`{_r.name}`' for _r in NCLDV_RUNS)}; "
              f"{ncldv_legs['converged'].sum()} legs report a halt."),
        ncldv_legs,
    ])
    return (ncldv_projects,)


@app.cell
def ncldv_chains(build_curves, chain_summary, mo, ncldv_projects):
    ncldv_curves = build_curves(ncldv_projects)
    _summary = chain_summary(ncldv_curves)
    mo.vstack([
        mo.md(f"{_summary.height} chains, {ncldv_curves.height} checkpoint "
              f"rows. Every leg continues the leg before it, and every history "
              f"begins with its parent's."),
        _summary,
    ])
    return (ncldv_curves,)


@app.cell
def ncldv_plots(
    halt_note,
    halt_params,
    mo,
    ncldv_curves,
    ncldv_projects,
    plot_curves,
):
    _fig, _halts, _total = plot_curves(ncldv_curves)
    mo.vstack([
        mo.md("**NCLDV, chart 0: exploration.** These curves generate hypotheses "
              "about the move mix. They are not evidence for one: the test of a "
              "hypothesis is the GTDB dataset.\n"
              + halt_note(halt_params(ncldv_projects), _halts, _total)),
        _fig,
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
