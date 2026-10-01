import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo

    return (mo,)


@app.cell
def load_project(mo):
    import polars as pl
    from hifuku.survey_io import Survey

    RUN = mo.notebook_dir().parent / "datasets/move-mix/explore-20261001T071003Z"
    project = Survey.load(RUN / "project.h5")
    legs = (project.index()
            .select("label", "n_filled", "best_logL", "converged",
                    "n_iters", "seed", "n_walkers", "checkpoint_every")
            .sort("label"))
    mo.vstack([
        mo.md(f"{len(project.runs)} legs from `{RUN.name}`, "
              f"{legs['converged'].sum()} of them converged."),
        legs,
    ])
    return pl, project


@app.cell
def chain_curves(mo, pl, project):
    import re

    import numpy as np

    # A label reads m<mix>-s<seed>-L<leg>.  The leg becomes a number, so legs
    # sort as numbers and not as text.
    _label = re.compile(r"m(\d+)-s(\d+)-L(\d+)$")
    _chains = {}
    for _run in project.runs:
        _mix, _seed, _leg = map(int, _label.match(_run.label).groups())
        _chains.setdefault((_mix, _seed), []).append((_leg, _run))

    # Each leg's history carries its parent's rows, so the last leg holds the
    # whole curve.  That is checked, not assumed: every leg must continue the
    # leg before it, and its history must begin with that leg's history.
    _rows = []
    for (_mix, _seed), _chain in sorted(_chains.items()):
        _chain.sort(key=lambda _pair: _pair[0])
        for (_k, _parent), (_next_k, _child) in zip(_chain, _chain[1:]):
            _prior = _parent.surveys[0].history
            _later = _child.surveys[0].history
            if _child.surveys[0].parent != _parent.run_id:
                raise ValueError(f"leg {_next_k} of mix {_mix} seed {_seed} "
                                 f"does not continue leg {_k}")
            if not np.array_equal(_later[:len(_prior)], _prior, equal_nan=True):
                raise ValueError(f"the history of leg {_next_k} of mix {_mix} "
                                 f"seed {_seed} does not begin with leg {_k}'s")
        _ends = [int(_run.surveys[0].snapshot.variations) for _k, _run in _chain]
        _last = _chain[-1][1].surveys[0]
        _p = _last.params
        for _variations, _filled, _best, _coverage, _precision in _last.history:
            _rows.append({
                "mix": _mix, "seed": _seed,
                "leg": 1 + int(np.searchsorted(_ends, _variations)),
                "p_spr": _p["p_move_spr"], "p_nni": _p["p_move_nni"],
                "p_slide": _p["p_move_slide"], "p_scale": _p["p_move_scale"],
                "checkpoint_every": _p["checkpoint_every"],
                "variations": int(_variations), "n_filled": int(_filled),
                "best_logL": float(_best), "coverage_rate": float(_coverage),
                "precision_rate": float(_precision)})
    curves = pl.DataFrame(_rows)

    _final = (curves.group_by("mix", "seed")
              .agg(pl.col("leg").max().alias("legs"),
                   pl.col("variations").max().alias("variations"),
                   pl.col("n_filled").last().alias("n_filled"))
              .sort("mix", "seed"))
    mo.vstack([
        mo.md(f"{_final.height} chains, {curves.height} checkpoint rows. Every "
              f"leg continues the leg before it, and every history begins with "
              f"its parent's."),
        _final,
    ])
    return (curves,)


@app.cell
def curve_plots(curves, mo, pl, project):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    # One line per chain, colored by mix: the niches filled, and the two rates the
    # halt reads.  Every axis is linear, which reads most easily; a rate of exactly
    # zero (no new niche in the window) is common, and a logarithmic axis cannot
    # show it.  A vertical line in a chain's color marks where it stopped: dotted
    # where the halt fired, dashed where its last leg ended without one.
    _params = project.runs[0].surveys[0].params
    _window = _params["gate_window"]
    _mixes = sorted(curves["mix"].unique().to_list())
    _color = dict(zip(_mixes, plt.cm.viridis([0.15, 0.5, 0.85][:len(_mixes)])))
    _label = {m: (f"{_r['p_spr'] + _r['p_nni']:.2f} topological "
                  f"({_r['p_spr']:.3f} SPR, {_r['p_nni']:.3f} NNI)")
              for m in _mixes
              for _r in [curves.filter(pl.col("mix") == m).row(0, named=True)]}
    _halt_style, _end_style = (0, (1, 2)), (0, (4, 2))

    _fig, (_niches, _cover, _refine) = plt.subplots(1, 3, figsize=(14, 4.4))
    _shown, _halts, _unhalted = set(), 0, 0
    for (_mix, _seed), _c in curves.filter(pl.col("variations") > 0).group_by(
            "mix", "seed", maintain_order=True):
        _x = _c["variations"].to_numpy()
        _name = None if _mix in _shown else _label[_mix]
        _shown.add(_mix)
        _niches.plot(_x, _c["n_filled"].to_numpy(), color=_color[_mix], lw=1.2,
                     label=_name)
        _cover.plot(_x, _c["coverage_rate"].to_numpy(), color=_color[_mix],
                    lw=1.0)
        _refine.plot(_x, _c["precision_rate"].to_numpy(), color=_color[_mix],
                     lw=1.0)
        _last = project.run_by_label(f"m{_mix}-s{_seed}-L{_c['leg'].max()}")
        _halted = _last.surveys[0].converged
        _halts += int(_halted)
        _unhalted += int(not _halted)
        for _ax in (_niches, _cover, _refine):
            _ax.axvline(_x[-1], color=_color[_mix], lw=0.9, alpha=0.8,
                        ls=_halt_style if _halted else _end_style)

    for _ax in (_niches, _cover, _refine):
        _ax.set_xlabel("variations")
        _ax.xaxis.set_major_locator(MultipleLocator(50000))
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _cover.set_ylim(bottom=0)
    _refine.set_ylim(bottom=0)

    #_niches.set_yscale("log")
    #_cover.set_yscale("log")
    #_refine.set_yscale("log")

    _niches.set_title("Niches filled", fontsize=10)
    _cover.set_title("Growth: new niches per checkpoint,\n"
                     "per niche filled", fontsize=10)
    _refine.set_title("Refinement: elite gain per checkpoint,\n"
                      "per niche, per log-likelihood range", fontsize=10)
    _handles, _names = _niches.get_legend_handles_labels()
    _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_halt_style))
    _names.append("where the halt fired")
    if _unhalted:
        _handles.append(Line2D([], [], color="0.3", lw=0.9, ls=_end_style))
        _names.append("last leg ended, no halt")
    _niches.legend(_handles, _names, frameon=False, fontsize=8,
                   loc="lower right")
    _fig.tight_layout()

    mo.vstack([
        mo.md(f"""
    **Synthetic data.** These curves test the pipeline from the project file to a
    plot, and say nothing about the move mix.

    A survey halts when two rates, each taken over the last {_window} checkpoints,
    are both at or below a threshold:

    - **Growth** is the number of new niches found in the window, divided by
      {_window} times the niches filled. It reads how fast the archive is still
      growing, relative to its size. Threshold {_params['coverage_eps']:g}.
    - **Refinement** is the elite log-likelihood gained in the window, divided by
      {_window} times the niches filled times the range of elite log-likelihoods.
      It reads how fast existing elites are still improving, relative to their
      spread. Threshold {_params['precision_eps']:g}.

    The thresholds are a fraction of a percent of the early rates, too small to
    draw on these axes, so each chain's stop is marked instead: {_halts} of
    {_halts + _unhalted} chains halted. Neither rate exists until a survey has made
    {_window} checkpoints, so both start late. The two rates measure different
    things in different units, which is why they have separate panels.
    """),
        _fig,
    ])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
