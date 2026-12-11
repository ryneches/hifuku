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
    # How the move mix shapes a hifuku survey

    A hifuku survey fills an elite archive over a chart of tree space. At each step
    a walker takes a parent from the archive and changes it by one of four moves.
    Two moves change the topology and two change only branch lengths. The **move
    mix** is the probability of each move. This notebook asks how the mix changes
    the way a survey fills its archive: how fast it reaches niches it has not
    reached before, and how fast it improves the trees in niches it has already
    reached, as the survey goes on. The question has a second part, which mix the
    software should use by default, and that part depends on the answer to the
    first.

    The work uses three datasets of increasing size, each for one purpose.
    Simulated alignments validate the survey protocol. Conserved core genes of the
    *Nucleocytoviricota* are used for exploratory analysis,
    to suggest hypotheses about the dynamics. Those hypotheses are then tested on
    an independent and larger dataset: the nine RNA polymerase genes among the
    122 conserved genes that the Genome Taxonomy Database (GTDB, release 202)
    aligns over its archaeal species-representative genomes. That analysis will
    be added to this notebook as a third section when its surveys are complete.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The move mix

    A move is applied to the parent tree to make one candidate, called a
    variation. The four moves are:

    - **Prune-regraft (SPR).** A subtree is detached and attached again on an edge
      of the remaining tree, which splits that edge in two. The topology changes,
      and every split on the path between the old and the new attachment point
      can change with it.
    - **Nearest-neighbor interchange (NNI).** For a non-root internal node, one of
      its children is exchanged with the node's sibling across the edge above the
      node. The topology changes by exactly one split, and no branch length
      changes.
    - **Branch slide.** One branch length is changed by a draw from a normal
      distribution (standard deviation 0.01 by default), reflected at zero. The
      topology does not change.
    - **Branch scale.** Every branch length is multiplied by one factor
      exp(U), with U uniform on [-0.1, 0.1] by default. The topology and the
      proportions between branch lengths do not change.

    A mix is set by three numbers. The **topological share** is the probability
    of a move that changes the topology, prune-regraft or interchange. The
    prune-regraft share of the topological moves is held fixed, at the ratio of
    the default mix (0.10 prune-regraft to 0.25 interchange), because the two
    topological moves change a tree by very different amounts and varying their
    balance would confound the comparison. The branch-scale probability is held at
    0.05, because the scale is the move that keeps branch lengths in proportion
    as a topology changes. The branch slide takes the remainder. The frequencies
    are kept in whole thousandths, as hifuku requires a mix to sum to exactly 1.
    The default mix of the software is the middle row of the table below; it has
    not been measured.
    """)
    return


@app.cell(hide_code=True)
def mix_table_view(mix_table, synthetic_curves):
    mix_table(synthetic_curves)
    return


@app.cell(hide_code=True)
def protocol(
    NCLDV_RUNS,
    SYNTHETIC_RUN,
    continuation_runs,
    halt_params,
    mo,
    ncldv_projects,
    ncldv_segments,
    synthetic_projects,
    synthetic_segments,
):
    _syn = halt_params(synthetic_projects)
    _ncl = halt_params(ncldv_projects)


    def _schedule(segments, projects, run_dir, surveys):
        """How one dataset's surveys were segmented, read from what they stored."""
        _budgets = sorted({int(_n) for _n in segments["n_iters"].to_list()})
        if len(_budgets) == 1:
            _text = (f"{surveys} ran in fixed segments of {_budgets[0]:,} "
                     f"variations")
        else:
            _text = (f"{surveys} ran in segments that each doubled the budget of "
                     f"the one before, from {_budgets[0]:,} variations")
        _env = run_dir / "launch.env"
        if _env.exists():
            _settings = dict(_line.split("=", 1)
                             for _line in _env.read_text().splitlines()
                             if "=" in _line)
            if "MAX_SEGMENTS" in _settings:
                _text += f", up to a cap of {_settings['MAX_SEGMENTS']} segments"
        _past = [_r for _p in projects.values() for _r in continuation_runs(_p)]
        # A post-stop segment's label ends -P<k>, a continuation's -C<factor>.
        _post = [_r for _r in _past if _r.label.rsplit("-", 1)[1].startswith("P")]
        _text += "."
        if _post:
            _k = max(int(_r.label.rsplit("-P", 1)[1]) for _r in _post)
            _text += (f" Past its stop, each survey ran {_k} more segment"
                      f"{'s' if _k != 1 else ''} of the same budget with the halt "
                      f"turned off, labeled `P`.")
        elif _past:
            _text += (" Past its stop, each survey was continued once with the "
                      "halt turned off, labeled `C`.")
        return _text


    def _stop(params, surveys):
        """The stopping rule one dataset ran under, from its stored parameters."""
        if params.halt_rule == "qd_score":
            return f"{surveys} ran under the QD-score rule at τ = {params.qd_tau:g}"
        return f"{surveys} ran under the rate rule"


    if (_syn.halt_rule, _syn.qd_tau) == (_ncl.halt_rule, _ncl.qd_tau):
        _stopping = _stop(_syn, "All surveys")
    else:
        _stopping = (_stop(_syn, "The simulated-data surveys") + "; "
                     + _stop(_ncl, "the *Nucleocytoviricota* surveys"))

    if (_syn.n_walkers, _syn.checkpoint_every) == (_ncl.n_walkers,
                                                   _ncl.checkpoint_every):
        _cadence = (f"{_syn.n_walkers} walkers, one move per walker per pass, and "
                    f"a checkpoint every {_syn.checkpoint_every} variations "
                    f"({_syn.checkpoint_every // _syn.n_walkers} passes)")
    else:
        _cadence = (f"{_syn.n_walkers} walkers and a checkpoint every "
                    f"{_syn.checkpoint_every} variations for the simulated data, "
                    f"and {_ncl.n_walkers} walkers and a checkpoint every "
                    f"{_ncl.checkpoint_every} variations for the "
                    f"*Nucleocytoviricota* genes")

    mo.md(rf"""
    ## Survey protocol

    **Replicates and segments.** Each combination of gene, mix and random seed is
    one replicate survey. A survey runs in segments by checkpoint and restart:
    each segment is one hifuku run that restarts from the checkpoint written at
    the end of the segment before it, which holds the elite archive, the random
    state, the list of parents and the counters of the halt rule. A survey run in
    segments therefore ends in the same state as one run without interruption,
    which the hifuku test suite checks for every part of that state. A survey
    stops when the halt rule fires or when it reaches the cap. In the run labels,
    `L` numbers the segment.
    {_schedule(synthetic_segments, synthetic_projects, SYNTHETIC_RUN, "The simulated-data surveys")}
    {_schedule(ncldv_segments, ncldv_projects, NCLDV_RUNS[0], "The *Nucleocytoviricota* surveys")}

    **Walkers and checkpoint cadence.** On the GPU engine, a walker draws its
    parent from the list of occupied niches as it stood at the last checkpoint,
    so the checkpoint cadence sets how soon a newly filled niche can become a
    parent. Left to the engine, the cadence of a survey run in segments would
    follow the budget of its first segment. Every survey here therefore pins the
    walker count and the cadence, the same for every gene, mix and segment:
    {_cadence}.

    **Stopping.** {_stopping}. How the rule decides, and whether the
    landscape a survey reported when it stopped had settled, are the subject of
    the halt-rule notebook (`halt_rule.py`). Here the stop marks where each survey
    ended, so that the mixes can be compared over the same surveys.

    **Provenance.** Every segment is a sealed record. Its seal is a hash of the
    seal of the segment it restarts from, its inputs (the start state reported by
    the engine among them), its whole end state, and every value it states. Each
    replicate survey is kept in its own project file, and each run directory keeps
    the commit of the code that made it and a copy of the run script. Reading a
    file checks every seal. On reading, this notebook also checks that every
    segment restarts from the segment before it and that its history begins with
    that segment's history.
    """)

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Validation of the survey protocol

    **Data.** Three simulated DNA alignments of 8 taxa and 250 sites, generated
    under the Jukes-Cantor model. The first gene evolves on a base tree; the second
    and third evolve on trees two and four nearest-neighbor interchanges away from
    it. The three genes anchor one chart, and the second gene is surveyed under the
    three mixes, each with three seeds.
    """)
    return


@app.cell
def synthetic_load(build_curves, mo, read_surveys, segment_table):
    SYNTHETIC_RUN = (mo.notebook_dir().parent
                     / "studies/move-mix/results_survey/20261211T090602Z")
    synthetic_projects = read_surveys(SYNTHETIC_RUN)
    synthetic_segments = segment_table(synthetic_projects)
    synthetic_curves = build_curves(synthetic_projects)
    return (
        SYNTHETIC_RUN,
        synthetic_curves,
        synthetic_projects,
        synthetic_segments,
    )


@app.cell
def synthetic_plots(mo, plot_curves, save_figure, synthetic_curves):
    _fig, _halts, _total = plot_curves(synthetic_curves, tick_step=50000)
    save_figure(_fig, "move-mix-synthetic")
    mo.vstack([
        mo.md(r"**Figure 1.** Simulated data, second gene. Niches filled and "
              r"$\beta$ against variations, one line per replicate survey, colored "
              r"by topological share. $\beta$ is the slope of the log of the "
              r"QD-score against the log of the variations; it falls as the "
              r"QD-score's growth slows, and a survey halts when it reaches the "
              r"dashed line at $\tau$. Dotted vertical lines mark the halts."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def synthetic_limits(
    halt_params,
    mo,
    pl,
    replicate_summary,
    synthetic_curves,
    synthetic_projects,
):
    _summary = replicate_summary(synthetic_curves)
    _rates = synthetic_curves.filter(pl.col("coverage_rate").is_not_nan())
    _zeros = (_rates["coverage_rate"] == 0).sum()
    _window = halt_params(synthetic_projects).rate_window
    mo.md(f"""
    **What these runs show, and what they do not.** They show that the protocol
    behaves as described: each segment restarts exactly where the one before it
    ended, every record is sealed and verifies, the schedule of segments does not
    change the cadence of the walk, and a stored segment can be run again to the
    same end state. This makes a survey run in segments as trustworthy as one run
    without interruption, and lets any segment be checked independently.

    They do not bear on the move mix. With eight taxa a survey fills at most
    {_summary["n_filled"].max()} niches, too few for curves whose shape could be
    compared between mixes. The growth rate is also a count in disguise: it is a
    whole number of new niches in a window of {_window} checkpoints, divided by the
    size of the archive. As growth slows, a window more and more often holds no
    new niche at all ({_zeros} of {_rates.height} windows here). How often that
    happens depends on the length of the window, not on the survey, so a model of
    how the rates decay has to treat growth as a count.
    """)
    return


@app.cell(hide_code=True)
def ncldv_data(alignment_width, mo, ncldv_curves, pl):
    _core = (mo.notebook_dir().parent
             / "studies/ncldv-markers/results_core/20261211T084338Z")
    _genes = [
        ("capsid-polinto", "major capsid protein, from the alignment built with the Polinton outgroup", "anchor"),
        ("vltf3", "VLTF3-like late transcription factor", "anchor"),
        ("primase", "D5-like primase-helicase", "non-anchor"),
        ("rnapol2", "one of the two largest subunits of the DNA-dependent RNA polymerase", "non-anchor"),
    ]
    ncldv_genes = pl.DataFrame([
        {"Gene": _g, "Protein": _protein, "Role on the chart": _role,
         "Alignment columns": alignment_width(_core / f"{_g}.faa")}
        for _g, _protein, _role in _genes])
    mo.vstack([mo.md(rf"""
    ## Exploratory analysis: *Nucleocytoviricota* core genes

    **Data.** Ten conserved genes used to infer the phylogeny of the
    *Nucleocytoviricota*, aligned over 49 taxa (Guglielmini et al. 2019, *PNAS*
    116:19585). Eight are the genes of the core set. The other two, capsid-polinto and
    pATPase-polinto, are alignments of the major capsid protein and the packaging
    ATPase that also hold the Polinton homologs which root the viral tree. The
    restriction to the 49 shared taxa removes the Polinton sequences, so each of
    these is the same protein as capsid or pATPase, in a second alignment.

    The surveys run on one chart, fixed for this study: the chart anchored by
    capsid-polinto, the TFIIS transcription elongation factor and the VLTF3-like
    transcription factor. Four genes are surveyed on it. Two anchor it. Two do
    not: the D5-like primase-helicase and one of the RNA polymerase large
    subunits. Whether a gene
    anchors the chart it is surveyed on may change how its survey responds to the
    mix. With two genes of each kind this is a lead to follow, not a factor that
    can be estimated. Every gene is surveyed under the
    {ncldv_curves["mix"].n_unique()} mixes, from
    {ncldv_curves["topological"].min():.0%} to
    {ncldv_curves["topological"].max():.0%} topological moves, each with
    {ncldv_curves["seed"].n_unique()} seeds, with the same protocol.
    """), ncldv_genes])
    return


@app.cell
def ncldv_load(build_curves, mo, read_surveys, segment_table):
    NCLDV_RUNS = [
        mo.notebook_dir().parent / "studies/move-mix/results_survey/20261207T050920Z",
    ]
    ncldv_projects = read_surveys(*NCLDV_RUNS)
    ncldv_segments = segment_table(ncldv_projects)
    ncldv_curves = build_curves(ncldv_projects)
    return NCLDV_RUNS, ncldv_curves, ncldv_projects, ncldv_segments


@app.cell(hide_code=True)
def ncldv_results(
    cell_table,
    mo,
    ncldv_curves,
    ncldv_segments,
    ncldv_topology,
    pl,
    replicate_summary,
):
    _surveys = replicate_summary(ncldv_curves)
    _cells = cell_table(ncldv_curves)
    _seeds = _surveys["seed"].n_unique()
    # The topology of each survey's best tree against its gene's best survey, and
    # how far each survey's best log-likelihood falls short of that survey's.
    _topo = (ncldv_topology
             .join(_surveys.select("gene", "role", "topological", "seed",
                                   "best_logL", "n_filled", "variations",
                                   "halted"),
                   on=["gene", "topological", "seed"])
             .with_columns((pl.col("best_logL").max().over("gene")
                            - pl.col("best_logL")).alias("short")))
    # One row per gene: the numbers the prose below reads from.
    _genes = (_topo.group_by("gene", "role")
              .agg(pl.len().alias("Surveys"),
                   pl.col("halted").sum().alias("Halted"),
                   pl.col("n_filled").min().alias("Niches at the stop, fewest"),
                   pl.col("n_filled").max().alias("Niches at the stop, most"),
                   pl.col("short").median().round(3)
                   .alias("Shortfall from the best, median"),
                   pl.col("short").max().round(2)
                   .alias("Shortfall from the best, largest"),
                   pl.col("same_topology").sum().alias("Best topology found"),
                   pl.col("short").filter(~pl.col("same_topology")).median()
                   .round(3).alias("Shortfall on another topology, median"),
                   pl.corr("best_logL", "variations", method="spearman").round(2)
                   .alias("Spearman, best log-likelihood and variations"))
              .sort("role", "gene")
              .rename({"gene": "Gene", "role": "Role"}))
    _all_same = _genes.filter(pl.col("Best topology found") == pl.col("Surveys"))
    _shares = sorted(_topo["topological"].unique().to_list())
    _one = None if _all_same.is_empty() else _all_same["Gene"][0]
    _one_short = ({} if _one is None else dict(
        _topo.filter(pl.col("gene") == _one).group_by("topological")
        .agg(pl.col("short").median()).rows()))
    _worst = _topo.sort("short", descending=True).row(0, named=True)
    _halted = int(_surveys["halted"].sum())
    _cap = int(_surveys["variations"].max())
    # Surveys that fall well short of the best, more than _FAR log-likelihood units.
    _FAR = 0.5
    _far = _topo.filter(pl.col("short") > _FAR)
    _mostly_other = _genes.filter(pl.col("Best topology found")
                                  < pl.col("Surveys") / 2)
    mo.vstack([mo.md(f"""
    **Results.** {_surveys.height} replicate surveys ran: {_surveys["gene"].n_unique()}
    genes, {_surveys["topological"].n_unique()} mixes and {_seeds} seeds, in
    {ncldv_segments.height} segments. {_halted} halted; the other
    {_surveys.height - _halted} used their whole budget of {_cap:,} variations
    without halting. The first table gives the counts for each gene, and the
    second for each gene and mix.

    Within a gene, the best log-likelihoods of all its surveys lie close
    together: the median survey falls short of the gene's best survey by at most
    {_genes["Shortfall from the best, median"].max():.2f} log-likelihood units on any
    gene. {_far.height} surveys fall more than {_FAR:g} units short, up to
    {_worst["short"]:.1f} units, and {"every one of them" if not _far["halted"].any() else f"{int((~_far['halted']).sum())} of them"}
    used its whole budget.

    **The topology of the best tree.** A survey can stop short of its gene's best
    tree in two ways: on another topology, or on the same topology with branch
    lengths it has not yet refined. Figure 2 tells them apart, and the first table
    counts the surveys that found the topology of the gene's best survey. On
    {_mostly_other.height} of the {_genes.height} genes, most surveys stopped on
    another topology, yet those surveys fell short by a median of at most
    {_mostly_other["Shortfall on another topology, median"].max():.2f}
    log-likelihood units: replicate surveys of one gene can report different
    topologies that the log-likelihood barely separates.
    {"" if _one is None else f"On {_one}, every survey found the best topology, so each shortfall lies in the branch lengths. It grows with the topological share, from a median of {_one_short[_shares[0]]:.3f} at {_shares[0]:.0%} to {_one_short[_shares[-1]]:.2f} at {_shares[-1]:.0%}, where the fewest moves change branch lengths."}

    For a user, two things follow. The best tree of one survey need not be the
    best tree of its gene: replicate surveys are what show whether the topology is
    settled. And the moves that change branch lengths set how far a survey refines
    a topology it has found, so a survey with few of them can report the right
    topology with a log-likelihood several units short.

    These are {_seeds} technical replicates per gene and mix. They describe the
    spread of outcomes; they cannot show whether it is divided into distinct
    outcomes, nor estimate an effect of the mix.
    """),
        mo.md("**For each gene.** The shortfall is the best log-likelihood of the "
              "gene's best survey less that of each survey. The Spearman rank "
              "correlation is between best log-likelihood and variations at the "
              "stop. It is undefined (NaN) for a gene whose surveys all stopped "
              "at the same number of variations."),
        _genes,
        mo.md("**For each gene and mix**, over seeds: niches filled at the stop, "
              "the best log-likelihood, and the earliest and latest stop."),
        _cells])

    return


@app.cell(hide_code=True)
def ncldv_best(
    BEST_LINEAR,
    best_topologies,
    mo,
    ncldv_curves,
    ncldv_projects,
    plot_best,
    save_figure,
):
    ncldv_topology = best_topologies(ncldv_projects)
    _fig = plot_best(ncldv_curves, ncldv_topology)
    save_figure(_fig, "move-mix-best-logl")
    mo.vstack([
        mo.md("**Figure 2.** *Nucleocytoviricota* core genes. Best log-likelihood at the stop "
              "of every replicate survey, below the best survey of its gene, "
              "against topological share, spread "
              "sideways by seed. Filled points halted; open points reached their "
              "last segment without a halt. A triangle marks a survey whose best "
              "tree has a topology other than that of the gene's best survey; a "
              "circle, the same topology. The vertical axis is linear within "
              f"{BEST_LINEAR:g} of zero and logarithmic beyond. Each panel has "
              "its own vertical scale, and its title gives the log-likelihood of "
              "the gene's best survey."),
        _fig,
    ])
    return (ncldv_topology,)


@app.cell
def ncldv_plots(mo, ncldv_curves, plot_curves, save_figure):
    _fig, _halts, _total = plot_curves(ncldv_curves)
    save_figure(_fig, "move-mix-ncldv-growth")
    mo.vstack([
        mo.md("**Figure 3.** *Nucleocytoviricota* core genes, one row per gene, anchor genes "
              "first. Panels, lines and colors as in Figure 1. Dashed vertical "
              "lines mark surveys that reached the cap without halting."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def ncldv_extent(mo, ncldv_projects, plot_extent, save_figure):
    _fig = plot_extent(ncldv_projects)
    save_figure(_fig, "move-mix-explored-region")
    mo.vstack([
        mo.md("**Figure 4.** *Nucleocytoviricota* core genes. The explored region of every "
              "replicate survey at its stop, on the anchor plane in Cartesian "
              "chart coordinates: each line is the edge of one survey's filled "
              "niches, and each open circle the niche of its best tree, "
              "colored by topological share. The gray triangle is the anchor "
              "triangle of the chart, which fixes the coordinates. All panels "
              "have one scale."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def ncldv_hypsometry(mo, ncldv_projects, plot_hypsometry, save_figure):
    _fig, _common = plot_hypsometry(ncldv_projects)
    save_figure(_fig, "move-mix-hypsometry")
    mo.vstack([
        mo.md("**Figure 5.** *Nucleocytoviricota* core genes. The absolute hypsometric curve "
              "(Strahler 1952) of every replicate survey's archive at its stop: "
              "the log-likelihood of an elite against the number of filled niches "
              "whose elites reach it, colored by topological share. Every niche "
              "covers the same area of the chart. Top row: every filled niche of "
              "each archive. Bottom row: only the niches that every survey of the "
              "gene fills ("
              + ", ".join(f"{_g} {_n}" for _g, _n in _common.items())
              + "), so that the curves of one gene compare niche for niche. Each "
              "panel has its own scales."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Appendix

    The run directories each analysis reads, with the commit of the code that
    made them; every segment of every replicate survey; and the functions this
    notebook uses.
    """)
    return


@app.cell(hide_code=True)
def synthetic_checks(
    continuation_run,
    continuation_runs,
    mo,
    pl,
    replay_record,
    replicate_summary,
    segment_runs,
    synthetic_curves,
    synthetic_projects,
    synthetic_segments,
    warnings,
    warnings_panel,
):
    # The protocol's claims, checked on this run: the cadence holds in every
    # segment, segment ends fall on the segment schedule, the runs past the stop
    # start from the survey's last segment and follow one another, and a first, a
    # middle and a last segment of one survey, with its last run past the stop,
    # replay to the end state they recorded.  The schedule is read from the
    # segment budgets: equal budgets are fixed-length segments, otherwise each
    # segment doubles the one before.
    _cadences = synthetic_segments["checkpoint_every"].unique().to_list()
    _budgets = {int(_n) for _n in synthetic_segments["n_iters"].to_list()}
    _fixed = len(_budgets) == 1
    _first = int(synthetic_segments["n_iters"].min()
                 // synthetic_segments["checkpoint_every"][0])


    def _on_schedule(_k, _run):
        """True when segment _k ends where the schedule puts it."""
        _x = _run.surveys[0]
        if _fixed:
            return int(_x.snapshot.variations) == _k * int(_x.params["n_iters"])
        return (int(_x.snapshot.variations)
                == _first * (2 ** _k - 1) * int(_x.params["checkpoint_every"]))


    _schedule_ok = all(
        _on_schedule(_k, _run)
        for _project in synthetic_projects.values()
        for _k, _run in enumerate(segment_runs(_project), start=1)
        if not _run.surveys[0].halted)

    _continued = []
    for _project in synthetic_projects.values():
        _past = continuation_runs(_project)
        if not _past:
            continue
        _last = segment_runs(_project)[-1]
        _chain = [_last] + _past
        # A post-stop segment's label ends -P<k>, a continuation's -C<factor>.
        _is_post = _past[0].label.rsplit("-", 1)[1].startswith("P")
        _continued.append({
            "post": _is_post,
            "count": len(_past),
            "n_iters": int(_past[0].surveys[0].params["n_iters"]),
            "factor": (None if _is_post
                       else int(_past[0].label.rsplit("-C", 1)[1])),
            "from_stop": all(_b.surveys[0].parent == _a.run_id
                             for _a, _b in zip(_chain, _chain[1:])),
            "variations": int(_past[-1].surveys[0].snapshot.variations)})

    if _fixed:
        _schedule_text = (f"every segment had a budget of {next(iter(_budgets)):,} "
                          f"variations, and every segment that did not halt ended "
                          f"on a whole multiple of it")
    else:
        _schedule_text = (f"each segment was twice as long as the one before, "
                          f"from {_first} checkpoints, and every segment that did "
                          f"not halt ended exactly on that schedule")
    if not _continued:
        _continuation_text = "No survey was continued past its stop."
    elif all(_c["post"] for _c in _continued):
        _counts = sorted({_c["count"] for _c in _continued})
        _sizes = sorted({_c["n_iters"] for _c in _continued})
        _continuation_text = (
            f"{len(_continued)} "
            f"{'survey was' if len(_continued) == 1 else 'surveys were'} "
            f"continued past {'its' if len(_continued) == 1 else 'their'} "
            f"stop, at the "
            f"halt or at the cap, with {' or '.join(str(_n) for _n in _counts)} "
            f"segments of {' or '.join(f'{_n:,}' for _n in _sizes)} variations "
            f"each and the halt off, up to "
            f"{max(_c['variations'] for _c in _continued):,} variations. Each "
            f"continuation starts from the survey's last segment, and each "
            f"segment of it from the one before "
            f"({'yes' if all(_c['from_stop'] for _c in _continued) else 'no'}).")
    else:
        _factors = sorted({_c["factor"] for _c in _continued
                           if _c["factor"] is not None})
        _continuation_text = (
            f"{len(_continued)} surveys were continued with the halt off, to "
            f"{' or '.join(str(_f) for _f in _factors)} times their variations at "
            f"the halt (up to {max(_c['variations'] for _c in _continued):,} "
            f"variations), and every continuation starts from the segment that "
            f"halted "
            f"({'yes' if all(_c['from_stop'] for _c in _continued) else 'no'}).")

    _project = next(iter(synthetic_projects.values()))
    _segments = segment_runs(_project)
    # A short survey's middle segment can be its first or last; each is replayed once.
    _chosen = list({_r.run_id: _r for _r in (
        _segments[0], _segments[len(_segments) // 2], _segments[-1])}.values())
    _n_segments_replayed = len(_chosen)
    if continuation_run(_project) is not None:
        _chosen.append(continuation_run(_project))
    # A replay repeats the advisories its segment gave when it ran.  They are
    # caught here and listed below the table rather than printed as console output.
    with warnings.catch_warnings(record=True) as _caught:
        warnings.simplefilter("always")
        synthetic_replays = pl.DataFrame([
            {"Run": _run.label, "Replays to its recorded state":
             replay_record(_project, _run.label, _run.surveys[0].gene).matches}
            for _run in _chosen])
    _summary = replicate_summary(synthetic_curves)
    mo.vstack([
        mo.md(f"""
    **Checks on the simulated-data run.** {_summary.height} replicate surveys in
    {synthetic_segments.height} segments, every segment sealed, every file read
    with its seals checked, and every survey continuous from segment to segment.
    Every segment ran with a checkpoint every
    {", ".join(str(_c) for _c in _cadences)} variations, and {_schedule_text}
    ({"yes" if _schedule_ok else "no"}). {_summary["halted"].sum()} of
    {_summary.height} surveys halted, between {_summary["variations"].min():,} and
    {_summary["variations"].max():,} variations, with
    {_summary["n_filled"].min()} to {_summary["n_filled"].max()} niches filled.
    {_continuation_text} {_n_segments_replayed}
    {"segment" if _n_segments_replayed == 1 else "segments"} of one survey and its
    last run past the stop were run again from their stored start states:
    """),
        synthetic_replays,
        warnings_panel(_caught, "Replaying a segment repeats the advisories the "
                       "survey gave when that segment ran. A segment that ends "
                       "before the halt reports what its budget allows and, where "
                       "it can, a projected cost to the halt. They do not bear on "
                       "whether a replay matches its recorded state."),
    ])
    return


@app.cell(hide_code=True)
def appendix_runs(
    NCLDV_RUNS,
    SYNTHETIC_RUN,
    mo,
    ncldv_curves,
    ncldv_segments,
    replicate_table,
    run_commits,
    synthetic_segments,
):
    mo.vstack([
        mo.md("**Run directories.**"),
        run_commits([SYNTHETIC_RUN, *NCLDV_RUNS]),
        mo.md("**Segments of the simulated-data surveys.**"),
        synthetic_segments,
        mo.md("**Segments of the *Nucleocytoviricota* surveys.**"),
        ncldv_segments,
        mo.md("**Replicate surveys of the *Nucleocytoviricota* analysis.**"),
        replicate_table(ncldv_curves),
    ])
    return


@app.cell
def analysis_functions(mo):
    import re
    import warnings

    import dendropy
    from dendropy.calculate import treecompare

    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from matplotlib.lines import Line2D
    from matplotlib.ticker import (FuncFormatter, MaxNLocator,
                                   MultipleLocator)
    from hifuku.analysis import explored_edge
    from hifuku.halt import growth_exponent, past_guard, qd_scores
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
                            "halted", "n_iters", "seed", "n_walkers",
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


    def growth_exponents(record):
        """The growth exponent the QD-score rule read at each history row.

        Each checkpoint is read with the offset of that checkpoint, as the rule
        reads it.  The value is NaN where the record holds no QD-score row,
        before the guard, while the exponent is undecided, and while a row
        counts no elites.
        """
        _history = np.asarray(record.history, float)
        _beta = np.full(len(_history), np.nan)
        if getattr(record, "qd", None) is None or len(record.qd) == 0:
            return _beta
        _rows = np.asarray(record.qd, float)
        _start = len(_history) - len(_rows)
        _v = _history[_start:, 0]
        for _i in range(len(_rows)):
            if _rows[_i, 1] == 0.0 or not past_guard(_v, _i):
                continue
            _b = growth_exponent(
                _v, qd_scores(_rows[:, 0], _rows[:, 1], _rows[_i, 2]), _i)
            if _b is not None:
                _beta[_start + _i] = _b
        return _beta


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
            _rule = ArchiveParams.from_record(_p)
            _beta = growth_exponents(_last)
            for _k, (_variations, _filled, _best, _coverage, _precision) in \
                    enumerate(_last.history):
                _rows.append({
                    "gene": _gene,
                    "role": "anchor" if _gene in _anchors else "non-anchor",
                    "mix": _mix, "seed": _seed,
                    "topological": round(_p["p_move_spr"] + _p["p_move_nni"], 3),
                    "segment": 1 + int(np.searchsorted(_ends, _variations)),
                    "halted": bool(_last.halted),
                    "p_spr": _p["p_move_spr"], "p_nni": _p["p_move_nni"],
                    "p_slide": _p["p_move_slide"], "p_scale": _p["p_move_scale"],
                    "checkpoint_every": _p["checkpoint_every"],
                    "variations": int(_variations), "n_filled": int(_filled),
                    "best_logL": float(_best), "coverage_rate": float(_coverage),
                    "precision_rate": float(_precision),
                    "halt_rule": _rule.halt_rule, "qd_tau": float(_rule.qd_tau),
                    "growth_exponent": float(_beta[_k])})
        return pl.DataFrame(_rows)


    #: How far below a gene's best survey the vertical axis of Figure 2 stays
    #: linear, in log-likelihood units.
    BEST_LINEAR = 0.01


    def best_topologies(projects):
        """Whether the best tree of each survey, at its stop, has the topology of
        the best tree of its gene's best survey.

        One row per survey: the gene, the topological share, the seed, the
        Robinson-Foulds distance between the two unrooted topologies, and
        ``same_topology``.  A survey whose best log-likelihood falls short with
        the same topology falls short in its branch lengths; one with another
        topology has stopped on a different tree.
        """
        _rows = []
        for _project in projects.values():
            _record = segment_runs(_project)[-1].surveys[0]
            _archive = _record.archive
            _key = max(_archive.elites, key=lambda _k: _archive.elites[_k].logL)
            _rows.append({
                "gene": _record.gene,
                "topological": round(_record.params["p_move_spr"]
                                     + _record.params["p_move_nni"], 3),
                "seed": _record.seed,
                "best_logL": _archive.elites[_key].logL,
                "newick": _archive.newick_at(_key)})
        _out = []
        for _gene in sorted({_r["gene"] for _r in _rows}):
            _of_gene = [_r for _r in _rows if _r["gene"] == _gene]
            _taxa = dendropy.TaxonNamespace()
            _trees = [dendropy.Tree.get(data=_r["newick"], schema="newick",
                                        taxon_namespace=_taxa,
                                        rooting="force-unrooted")
                      for _r in _of_gene]
            _best = _trees[int(np.argmax([_r["best_logL"] for _r in _of_gene]))]
            for _r, _t in zip(_of_gene, _trees):
                _rf = treecompare.symmetric_difference(_best, _t)
                _out.append({"gene": _gene, "topological": _r["topological"],
                             "seed": _r["seed"], "rf_to_best": _rf,
                             "same_topology": _rf == 0})
        return pl.DataFrame(_out)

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


    def plot_best(curves, topology=None):
        """Best log-likelihood at the stop of every replicate survey, below the
        best survey of its gene.

        One panel per gene, because the genes' log-likelihoods differ by
        thousands of units.  Each panel plots the difference from the gene's best
        survey, so that the spread reads directly, and its title gives that
        survey's log-likelihood.  One point per survey, at its topological share,
        spread sideways by seed so that equal values stay visible.  A filled
        point is a survey that halted; an open point is one whose last segment
        ended without a halt.

        The vertical axis is linear within BEST_LINEAR of zero and logarithmic
        beyond, so that the surveys close to the best stay apart from one another
        and a survey far below it stays on the panel.  ``topology``, from
        ``best_topologies``, marks each survey whose best tree has a topology other
        than that of the gene's best survey with a triangle in place of a circle.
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
        _other = set() if topology is None else {
            (_r["gene"], _r["topological"], _r["seed"])
            for _r in topology.filter(~pl.col("same_topology")).iter_rows(named=True)}
        for _ax, (_gene, _role) in zip(_axes[0], _genes):
            _of_gene = _summary.filter(pl.col("gene") == _gene)
            _top = float(_of_gene["best_logL"].max())
            for _r in _of_gene.iter_rows(named=True):
                _x = _shares.index(_r["topological"]) + _offset[_r["seed"]]
                _c = _color[_r["topological"]]
                _key = (_gene, _r["topological"], _r["seed"])
                _ax.plot(_x, _r["best_logL"] - _top,
                         "v" if _key in _other else "o", ms=6, mec=_c,
                         mfc=_c if _r["halted"] else "none")
            _ax.set_yscale("symlog", linthresh=BEST_LINEAR)
            _ax.set_ylim(top=0.5 * BEST_LINEAR)
            _ax.axhline(0.0, color="0.75", lw=0.6, zorder=0)
            _ax.set_xticks(range(len(_shares)),
                           [f"{_s:.2f}" for _s in _shares])
            _ax.set_xlim(-0.5, len(_shares) - 0.5)
            _ax.set_title(f"{_gene} ({_role})\nbest {_top:.2f}", fontsize=10)
            _ax.set_xlabel("topological share")
            for _side in ("top", "right"):
                _ax.spines[_side].set_visible(False)
        _axes[0][0].set_ylabel("best log-likelihood\nbelow the best survey")
        _handles = [Line2D([], [], ls="none", marker="o", ms=6, mec=_color[_s],
                           mfc=_color[_s], label=f"{_s:.0%} topological")
                    for _s in _shares]
        if _other:
            _handles.append(Line2D([], [], ls="none", marker="v", ms=6,
                                   mec="0.3", mfc="0.3",
                                   label="best tree of another topology"))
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
        fixes the coordinates, so the panels carry no axes, and each corner is
        labeled with the anchor gene it stands for.  Every panel has the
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
        # A chart's triangle places its anchors at P1, P2 and P3 in the order the
        # chart names them.
        _anchor_names = {id(_chart.triangle): _chart.anchors
                         for _project in projects.values()
                         for _chart in _project.framework.charts}
        _names = {_r["gene"]: _anchor_names[id(_r["archive"].anchors)]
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
            _middle = _corners[_gene].mean(axis=0)
            for _corner, _name in zip(_corners[_gene], _names[_gene]):
                _out = _corner - _middle
                _at = _corner + 0.06 * _span * _out / np.linalg.norm(_out)
                _ax.text(_at[0], _at[1], _name, ha="center", va="center",
                         fontsize=8, color="0.35")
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
        return ArchiveParams.from_record(_record.params)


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
        if _x == 0:
            return "0"
        return f"{_x / 1e6:g}M" if _x >= 1e6 else f"{_x / 1e3:g}k"


    def plot_curves(curves, *, tick_step=None):
        """Niches filled and what the halt rule read, one row per gene.

        Under the QD-score rule the second panel is beta, the growth exponent of
        the QD-score, labeled with its symbol alone, with a horizontal line at
        ``qd_tau``.  Under the rate rule the
        second and third panels are the growth rate and the refinement rate.
        Surveys that ran under different rules are refused.

        One line per replicate survey, colored by mix.  Every axis is linear, which reads
        most easily; a rate of exactly zero (no new niche in the window) is
        common, and a logarithmic axis cannot show it.  A vertical line in a
        survey's color marks where it stopped: dotted where the halt fired, dashed
        where its last segment ended without one.  The tau line carries its value
        as a label.  ``tick_step`` spaces the variations ticks; without it each
        axis carries about six.  The ticks are labeled in thousands or millions.

        Returns the figure, the number of surveys that halted, and the number of
        surveys.
        """
        _shares = sorted(curves["topological"].unique().to_list())
        _color = share_colors(_shares)
        _halt_style, _end_style = (0, (1, 2)), (0, (4, 2))
        _genes = (curves.select("gene", "role").unique()
                  .sort("role", "gene").rows())
        _rules = sorted(curves["halt_rule"].unique().to_list())
        if len(_rules) != 1:
            raise ValueError(f"the surveys ran under more than one halt rule: "
                             f"{_rules}")
        _qd = _rules[0] == "qd_score"
        _n_panels = 2 if _qd else 3

        _fig, _axes = plt.subplots(len(_genes), _n_panels,
                                   figsize=(14 * _n_panels / 3,
                                            3.3 * len(_genes) + 1.1),
                                   squeeze=False)
        _halts, _total = 0, 0
        for _row, (_gene, _role) in enumerate(_genes):
            _niches, *_panels = _axes[_row]
            _shown = set()
            for (_share, _seed), _c in (curves
                                        .filter(pl.col("gene") == _gene,
                                                pl.col("variations") > 0)
                                        # By share, so the legend lists the
                                        # mixes in order.
                                        .sort("topological", "seed",
                                              maintain_order=True)
                                        .group_by("topological", "seed",
                                                  maintain_order=True)):
                _x = _c["variations"].to_numpy()
                _name = None if _share in _shown else f"{_share:.0%} topological"
                _shown.add(_share)
                _niches.plot(_x, _c["n_filled"].to_numpy(), color=_color[_share],
                             lw=1.2, label=_name)
                if _qd:
                    _panels[0].plot(_x, _c["growth_exponent"].to_numpy(),
                                    color=_color[_share], lw=1.0)
                else:
                    _panels[0].plot(_x, _c["coverage_rate"].to_numpy(),
                                    color=_color[_share], lw=1.0)
                    _panels[1].plot(_x, _c["precision_rate"].to_numpy(),
                                    color=_color[_share], lw=1.0)
                _halted = _c["halted"][0]
                _halts += int(_halted)
                _total += 1
                for _ax in (_niches, *_panels):
                    _ax.axvline(_x[-1], color=_color[_share], lw=0.9, alpha=0.8,
                                ls=_halt_style if _halted else _end_style)
            _niches.set_title(f"{_gene} ({_role})", loc="left", fontsize=10)
            _labels = (["niches filled", r"$\beta$"] if _qd
                       else ["niches filled", "growth rate", "refinement rate"])
            for _ax, _label in zip((_niches, *_panels), _labels):
                _ax.set_ylabel(_label, fontsize=9)
            for _ax in (_niches, *_panels):
                _ax.xaxis.set_major_locator(MultipleLocator(tick_step)
                                            if tick_step else MaxNLocator(6))
                _ax.xaxis.set_major_formatter(FuncFormatter(_variations))
                for _side in ("top", "right"):
                    _ax.spines[_side].set_visible(False)
            if _qd:
                _tau = curves["qd_tau"][0]
                _panels[0].axhline(_tau, color="0.3", lw=0.9, ls=(0, (6, 3)))
                # The label sits just past the right edge of the axes, clear of
                # the curves.
                _panels[0].annotate(rf" $\tau$ = {_tau:g}", xy=(1.0, _tau),
                                    xycoords=("axes fraction", "data"),
                                    ha="left", va="center", fontsize=8,
                                    color="0.3", annotation_clip=False)
            else:
                for _ax in _panels:
                    _ax.set_ylim(bottom=0)

        for _ax in _axes[-1]:
            _ax.set_xlabel("variations")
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

    def warnings_panel(caught, note):
        """Caught warnings, each distinct message once, in a closed accordion.

        ``caught`` is the list that ``warnings.catch_warnings(record=True)`` fills.
        Each distinct message is listed once, with the number of times it was
        raised, as wrapped text rather than as console output, and ``note`` says
        what the warnings are.  Nothing is shown when nothing was caught.
        """
        if not caught:
            return mo.md("")
        counts = {}
        for _w in caught:
            _key = f"{_w.category.__name__}: {_w.message}"
            counts[_key] = counts.get(_key, 0) + 1
        _items = "\n".join(
            "- " + _msg.replace("_", r"\_") + (f" (raised {_n} times)" if _n > 1 else "")
            for _msg, _n in counts.items())
        return mo.accordion({f"Warnings ({len(caught)})": mo.md(note + "\n\n" + _items)})


    return (
        BEST_LINEAR,
        alignment_width,
        best_topologies,
        build_curves,
        cell_table,
        continuation_run,
        continuation_runs,
        halt_params,
        mix_table,
        pl,
        plot_best,
        plot_curves,
        plot_extent,
        plot_hypsometry,
        read_surveys,
        replay_record,
        replicate_summary,
        replicate_table,
        run_commits,
        segment_runs,
        segment_table,
        warnings,
        warnings_panel,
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


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
