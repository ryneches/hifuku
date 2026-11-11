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
    nucleocytoplasmic large DNA viruses (NCLDV) are used for exploratory analysis,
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
def protocol(halt_params, mo, synthetic_projects):
    _p = halt_params(synthetic_projects)
    _window = _p["gate_window"]
    mo.md(rf"""
    ## Survey protocol

    **Replicates and segments.** Each combination of gene, mix and random seed is
    one replicate survey. A survey runs in segments by checkpoint and restart:
    each segment is one hifuku run that restarts from the checkpoint written at
    the end of the segment before it, which holds the elite archive, the random
    state, the list of parents and the counters of the halt rule. A survey run in
    segments therefore ends in the same state as one run without interruption,
    which the hifuku test suite checks for every part of that state. The first
    segment makes two checkpoints and each later segment twice as many as the one
    before, so the stored archives are evenly spaced on a logarithmic scale of
    variations. A survey ends when the halt rule fires. In the run labels, `L`
    numbers the segment.

    **Walkers and checkpoint cadence.** On the GPU engine, a walker draws its
    parent from the list of occupied niches as it stood at the last checkpoint,
    so the checkpoint cadence sets how soon a newly filled niche can become a
    parent. Left to the engine, the cadence of a survey run in segments would
    follow the budget of its first segment. Every survey here therefore pins the
    walker count and the cadence, the same for every gene, mix and segment:
    {_p["n_walkers"]} walkers, one move per walker per pass, and a checkpoint
    every {_p["checkpoint_every"]} variations ({_p["checkpoint_every"] // _p["n_walkers"]}
    passes).

    **Halt rule.** A survey halts when two rates, each taken over the last
    {_window} checkpoints, are both at or below a threshold.

    - The **growth rate** is the number of new niches filled in the window,
      divided by {_window} times the number of niches filled. It reads how fast the
      archive is still growing, relative to its size. Threshold
      {_p["coverage_eps"]:g}.
    - The **refinement rate** is the log-likelihood the elites gained in the
      window, divided by {_window} times the number of niches filled times the
      range of elite log-likelihoods. It reads how fast existing elites are still
      improving, relative to their spread. Threshold {_p["precision_eps"]:g}.

    Neither rate exists until a survey has made {_window} checkpoints. The
    thresholds are a fraction of a percent of the early rates, too small to draw
    on the figures below, so each figure marks where each survey stopped instead.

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
                     / "datasets/move-mix/explore-20261102T060226Z")
    synthetic_projects = read_surveys(SYNTHETIC_RUN)
    synthetic_segments = segment_table(synthetic_projects)
    synthetic_curves = build_curves(synthetic_projects)
    return (
        SYNTHETIC_RUN,
        synthetic_curves,
        synthetic_projects,
        synthetic_segments,
    )


@app.cell(hide_code=True)
def synthetic_checks(
    continuation_run,
    mo,
    pl,
    replay_record,
    replicate_summary,
    segment_runs,
    synthetic_curves,
    synthetic_projects,
    synthetic_segments,
):
    # The protocol's claims, checked on this run: the cadence holds in every
    # segment, segment ends fall on the doubling schedule, each continuation
    # starts from the segment that halted, and a first, a middle and a last
    # segment of one survey, with its continuation, replay to the end state they
    # recorded.
    _cadences = synthetic_segments["checkpoint_every"].unique().to_list()
    _first = int(synthetic_segments["n_iters"].min()
                 // synthetic_segments["checkpoint_every"][0])
    _on_schedule = all(
        int(_run.surveys[0].snapshot.variations)
        == _first * (2 ** _k - 1) * int(_run.surveys[0].params["checkpoint_every"])
        for _project in synthetic_projects.values()
        for _k, _run in enumerate(segment_runs(_project), start=1)
        if not _run.surveys[0].converged)
    _continued = []
    for _project in synthetic_projects.values():
        _run = continuation_run(_project)
        if _run is None:
            continue
        _halt = segment_runs(_project)[-1]
        _continued.append({
            "from_halt": (_halt.surveys[0].converged
                          and _run.surveys[0].parent == _halt.run_id),
            "factor": int(_run.label.rsplit("-C", 1)[1]),
            "variations": int(_run.surveys[0].snapshot.variations)})
    _factors = sorted({_c["factor"] for _c in _continued})
    _project = next(iter(synthetic_projects.values()))
    _segments = segment_runs(_project)
    _chosen = [_segments[0], _segments[len(_segments) // 2], _segments[-1],
               continuation_run(_project)]
    synthetic_replays = pl.DataFrame([
        {"Run": _run.label, "Replays to its recorded state":
         replay_record(_project, _run.label, _run.surveys[0].gene).matches}
        for _run in _chosen])
    _summary = replicate_summary(synthetic_curves)
    mo.vstack([
        mo.md(f"""
    **Results.** {_summary.height} replicate surveys in
    {synthetic_segments.height} segments, every segment sealed, every file read
    with its seals checked, and every survey continuous from segment to segment.
    Every segment ran with a checkpoint every
    {", ".join(str(_c) for _c in _cadences)} variations, and every segment that
    did not halt ended exactly on the doubling schedule
    ({"yes" if _on_schedule else "no"}). {_summary["halted"].sum()} of
    {_summary.height} surveys halted, between {_summary["variations"].min():,} and
    {_summary["variations"].max():,} variations, with
    {_summary["n_filled"].min()} to {_summary["n_filled"].max()} niches filled.
    {len(_continued)} surveys were continued with the halt off, to
    {" or ".join(str(_f) for _f in _factors)} times their variations at the halt
    (up to {max(_c["variations"] for _c in _continued):,} variations), and every
    continuation starts from the segment that halted
    ({"yes" if all(_c["from_halt"] for _c in _continued) else "no"}). Three
    segments of one survey and its continuation were run again from their stored
    start states:
    """),
        synthetic_replays,
    ])
    return


@app.cell
def synthetic_plots(mo, plot_curves, synthetic_curves):
    _fig, _halts, _total = plot_curves(synthetic_curves, tick_step=50000)
    mo.vstack([
        mo.md("**Figure 1.** Simulated data, second gene. Niches filled, growth "
              "rate and refinement rate against variations, one line per "
              "replicate survey, colored by topological share. Dotted vertical "
              "lines mark where each survey halted."),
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
    _window = halt_params(synthetic_projects)["gate_window"]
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
def _(mo):
    mo.md(r"""
    ### Halt rules judged by continued surveys

    **Has the landscape stopped changing?**

    At each checkpoint, a survey's archive holds one elite tree in each niche it
    has filled. For any log-likelihood $L$, let $a(L)$ be the number of niches
    whose elite reaches $L$. Plotted against $L$, this count is the archive's
    hypsometric curve (Strahler 1952), kept in absolute units. It falls from $N$,
    the number of niches above the gate floor, to 1 at the best tree.

    As a survey continues, its curve changes in two ways: new niches add to the
    count, and elites that improve move it to higher $L$. Two numbers set how much
    change is tolerated between an earlier curve $a$ and a later curve $a'$:
    $\varepsilon$, a log-likelihood, is how far an elite may improve, and
    $\alpha$, a share, is the part of the later archive that may be new. The later
    curve lies within the tolerance $(\varepsilon, \alpha)$ of the earlier curve
    when, at every $L$ above the floor,

    $$a'(L) \le a(L - \varepsilon) + \alpha N'.$$

    The same condition can be read on ranks. Sort each archive's elites from
    highest to lowest, and set aside the top $k = \lfloor \alpha N' \rfloor$
    elites of the later archive. Each remaining elite, at rank $r$, may be at most
    $\varepsilon$ above the elite at rank $r - k$ of the earlier archive. The
    smallest $\varepsilon$ that satisfies this is the **band distance** between
    the two curves. It is infinite when the later archive has more than $k$
    niches beyond the size of the earlier one.

    **The hypsometric rule.** At a checkpoint at $v$ variations, the rule
    compares the curve with the curve at the earlier checkpoint nearest $v/2$. It also compares how
    fast the curve is still changing. The volume $V$ above the floor $F$ is the
    area under the curve, which is the sum over elites of $l - F$. Let
    $A_1 = V(v) - V(v/2)$ and $A_0 = V(v/2) - V(v/4)$ be the gains in volume over
    two successive doubling windows, and $R = A_1 / A_0$. The survey halts at $v$
    when three things hold:

    1. the rate rule is met: the growth and refinement rates over the trailing
       window are both at or below their thresholds;
    2. the band distance is at most $\varepsilon$;
    3. $R$ is at most $R^*$.

    **The yardstick.** A halt at $v$ is right if the survey would have found
    little more had it continued. To judge that, each survey that halted was
    continued to four times its variations at the halt. At a checkpoint at $v$,
    the survey had **settled** if its curve at $4v$ lies within the tolerance
    $(\varepsilon_0, \alpha_0)$ of its curve at $v$.

    One yardstick judges every setting of the rule: $\varepsilon_0$ is 0.1 of the
    gate margin, and $\alpha_0$ is 0.1. The value of $\varepsilon_0$ lies below
    the typical 95% half-width of a log-likelihood difference between two trees,
    which is about 0.14 of the margin for data like those of Kishino and Hasegawa
    (1989). That half-width has not been measured for these alignments.
    $\alpha_0$ is the precision in extent: a tenth of the region may be new.

    The yardstick has two biases:

    - It limits all growth, including growth at the basin floor, so it calls a
      survey unsettled more readily than a reader of its peaks and plateaus would.
    - It lets a new high region of fewer than $\alpha_0 N$ niches pass. This is
      why each early halt reports what it hid.

    Two more yardsticks, at $\alpha_0$ = 0.03 and 0.2 with the same
    $\varepsilon_0$, show how far a conclusion depends on the choice. These values
    are defaults for the common reading of a landscape, not a correct precision. A
    user who needs another precision sets another yardstick.

    **Scoring.** The rate rule halted each survey at $v_h$ variations. A setting
    that requires the rate rule cannot halt before $v_h$, and the continuation
    reaches only $4v_h$, so the yardstick can judge no later checkpoint. So each
    setting is judged at one decision point per survey: the earlier of its first
    halt and $v_h$.

    There are four outcomes:

    - A setting that halts where the survey had settled makes a **sound halt**.
    - One that halts where the survey had not settled makes an **early halt**.
      This is the error that can hide landscape from a reader. For each early
      halt, the score reports what the survey found by $4v$:
        - new niches above the floor;
        - the gain of the best tree;
        - the shift of the highest peak, in steps on the niche grid divided by
          $\sqrt{N}$ at $v$ (about the width of the region).
    - A setting that continues at $v_h$ where the survey had not settled makes a
      **sound continuation**.
    - One that continues where the survey had settled makes an **unneeded
      continuation**. That costs only variations: those from $v_h$ to the
      setting's first halt within the continuation.

    The rate rule alone is scored the same way, as the baseline.
    """)
    return


@app.cell(hide_code=True)
def synthetic_continuation(
    halt_rule_summary,
    judge_halt_rules,
    mo,
    np,
    pl,
    synthetic_curves,
    synthetic_projects,
):
    # The hypsometric rule judged at the decision it changes, by the surveys
    # continued past their halt.  The grid of settings and the yardsticks were
    # fixed before the NCLDV evaluation: the primary yardstick first, then the two
    # sensitivity values of alpha0.  The NCLDV section uses the same names.
    from hifuku.constants import (HALT_REPLAY_ALPHAS, HALT_REPLAY_EPS_SHARES,
                                  HALT_REPLAY_RATIOS)

    HALT_SETTINGS = [(_e, _a, _r) for _e in HALT_REPLAY_EPS_SHARES
                     for _a in HALT_REPLAY_ALPHAS
                     for _r in HALT_REPLAY_RATIOS + (np.inf,)]
    HALT_YARDSTICKS = [(0.1, 0.1), (0.1, 0.03), (0.1, 0.2)]
    synthetic_halt_judged = judge_halt_rules(synthetic_projects, HALT_SETTINGS,
                                             HALT_YARDSTICKS)
    synthetic_halt_summary = halt_rule_summary(synthetic_halt_judged)


    def _at(_summary, _y):
        return _summary.filter(pl.col("eps0_share") == _y[0],
                               pl.col("alpha0") == _y[1])


    def _span(_column):
        _lo, _hi = _column.min(), _column.max()
        return f"{_lo}" if _lo == _hi else f"{_lo} to {_hi}"


    def _form_line(_rows, _form):
        _r = _rows.filter(pl.col("form") == _form)
        _hid = _r.filter(pl.col("Early halts") > 0)
        _hidden = ("none" if _hid.is_empty() else
                   f"at most {_hid['Most niches hidden'].max()} niches, a best-tree "
                   f"gain of at most {_hid['Largest best gain hidden'].max():.2f}, "
                   f"and a summit shift of at most "
                   f"{_hid['Largest summit shift hidden'].max():.2f} of the "
                   f"region's width")
        _extra = _r["Median extra, share of v_h"].drop_nulls()
        _cost = ("" if _extra.is_empty() else
                 f", at a median extra cost of {_extra.min():.2f} to "
                 f"{_extra.max():.2f} times $v_h$")
        return (f"- **{_form}**, over {_r.height} "
                f"setting{'' if _r.height == 1 else 's'}: "
                f"{_span(_r['Early halts'])} early halts, which hid {_hidden}; "
                f"{_span(_r['Unneeded continuations'])} unneeded "
                f"continuations{_cost}.")


    _primary = _at(synthetic_halt_summary, HALT_YARDSTICKS[0])
    _base = _primary.row(0, named=True)
    _sensitivity = [(_y, _at(synthetic_halt_summary, _y).row(0, named=True))
                    for _y in HALT_YARDSTICKS[1:]]
    mo.vstack([
        mo.md(f"""
    **Does the hypsometric rule halt before the landscape is found?** Under the
    primary yardstick ($\\varepsilon_0$ = {HALT_YARDSTICKS[0][0]} of the margin,
    $\\alpha_0$ = {HALT_YARDSTICKS[0][1]}), {_base["Settled at the halt"]} of the
    {_base["Surveys"]} surveys had settled at $v_h$, the variations at which the
    rate rule halted them, so the rate rule alone made
    {_base["Rate-rule early halts"]} early halts. Each form of the hypsometric
    rule, over the grid:

    {chr(10).join(_form_line(_primary, _f) for _f in ("rate rule and hypsometric rule", "hypsometric rule alone"))}

    With nothing for the hypsometric rule to remove, these surveys show only what
    it costs. The sensitivity values of $\\alpha_0$ change the baseline:
    {"; ".join(f"at $\\alpha_0$ = {_y[1]}, {_r['Settled at the halt']} of {_r['Surveys']} surveys had settled at the halt and the rate rule made {_r['Rate-rule early halts']} early halts" for _y, _r in _sensitivity)}.

    These surveys fill at most {synthetic_curves["n_filled"].max()} niches by
    their halt and all reach the same best tree before it, so they check the
    computation, not the rule. The test of the rule is on the NCLDV surveys.
    """),
        mo.accordion({"Every setting, under each yardstick":
                      synthetic_halt_summary}),
    ])
    return HALT_SETTINGS, HALT_YARDSTICKS


@app.cell(hide_code=True)
def ncldv_data(alignment_width, mo, pl):
    _core = mo.notebook_dir() / "data/ncldv_markers/core"
    _genes = [
        ("capsid-polinto", "Polinton-encoded homolog of the major capsid protein", "anchor"),
        ("vltf3", "VLTF3-like late transcription factor", "anchor"),
        ("primase", "D5-like primase-helicase", "non-anchor"),
        ("rnapol2", "one of the two largest subunits of the DNA-dependent RNA polymerase", "non-anchor"),
    ]
    ncldv_genes = pl.DataFrame([
        {"Gene": _g, "Protein": _protein, "Role on the chart": _role,
         "Alignment columns": alignment_width(_core / f"{_g}.faa")}
        for _g, _protein, _role in _genes])
    mo.vstack([mo.md(r"""
    ## Exploratory analysis: NCLDV core genes

    **Data.** Ten conserved genes used to infer the phylogeny of the NCLDV,
    aligned over 49 taxa (Guglielmini et al. 2019, *PNAS* 116:19585). Eight are
    the genes of the NCLDV core set; the other two are the Polinton-encoded
    homologs of the major capsid protein and the packaging ATPase, which serve as
    the outgroup that roots the viral tree. hifuku's
    chart selection covers the ten genes with four anchor triangles. This analysis
    uses one of them, anchored by the Polinton-encoded capsid homolog, the TFIIS
    transcription elongation factor and the VLTF3-like transcription factor.

    Four genes are surveyed on that chart. Two anchor it. Two do not: the D5-like
    primase-helicase anchors no high-quality triangle of the set, and one of the
    RNA polymerase large subunits anchors a different triangle. Whether a gene
    anchors the chart it is surveyed on may change how its survey responds to the
    mix. With two genes of each kind this is a lead to follow, not a factor that
    can be estimated. Every gene is surveyed under the three mixes with the same
    protocol.
    """), ncldv_genes])
    return (ncldv_genes,)


@app.cell
def ncldv_load(build_curves, mo, read_surveys, segment_table):
    NCLDV_RUNS = [
        mo.notebook_dir().parent / "datasets/move-mix/explore-20261102T065035Z",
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
    pl,
    replicate_summary,
):
    _surveys = replicate_summary(ncldv_curves)
    _cells = cell_table(ncldv_curves)
    _seeds = _surveys["seed"].n_unique()
    _spread = (_surveys.group_by("gene")
               .agg((pl.col("best_logL").max() - pl.col("best_logL").min())
                    .alias("range"),
                    pl.corr("best_logL", "variations", method="spearman")
                    .alias("rho"),
                    pl.len().alias("n"))
               .sort("range", descending=True))
    _widest = _spread.row(0, named=True)
    _unhalted = _surveys.filter(~pl.col("halted"))
    mo.vstack([mo.md(f"""
    **Results.** {_surveys.height} replicate surveys ({_surveys["gene"].n_unique()}
    genes, 3 mixes, {_seeds} seeds) in {ncldv_segments.height} segments;
    {_surveys["halted"].sum()} halted, between {_surveys["variations"].min():,}
    and {_surveys["variations"].max():,} variations.
    {"" if _unhalted.is_empty() else "The surveys that did not halt by their last segment are " + "; ".join(f"{_r['gene']} at share {_r['topological']:.2f}, seed {_r['seed']}" for _r in _unhalted.iter_rows(named=True)) + "."}
    The table gives, for each gene and mix, the number of niches filled when the
    survey stopped, as mean and standard deviation over seeds; the best
    log-likelihood, as median, lowest and highest; and the earliest and latest
    stop.

    The genes differ from one another far more than the mixes differ within a
    gene: niches at the stop range from {_surveys["n_filled"].min()} to
    {_surveys["n_filled"].max()} across genes. Over all the surveys of one gene,
    the best log-likelihood spans
    {", ".join(f"{_r['gene']} {_r['range']:.1f}" for _r in _spread.sort("gene").iter_rows(named=True))}
    log-likelihood units. The spread of {_widest["gene"]} is the widest, and
    Figure 2 shows each of its surveys. Across its {_widest["n"]} surveys, a lower
    best log-likelihood goes with a longer survey (Spearman rank correlation
    {_widest["rho"]:.2f} between best log-likelihood and variations at the stop).

    These are {_seeds} technical replicates per gene and mix. They describe the
    spread of outcomes; they cannot show whether it is divided into distinct
    outcomes, nor estimate an effect of the mix. Whether the surveys that end
    lower reach qualitatively different trees, and whether that falls within the
    expected behavior of the search, is the next question.
    """), _cells])
    return


@app.cell(hide_code=True)
def ncldv_best(mo, ncldv_curves, plot_best):
    _fig = plot_best(ncldv_curves)
    mo.vstack([
        mo.md("**Figure 2.** NCLDV core genes. Best log-likelihood at the stop "
              "of every replicate survey, against topological share, spread "
              "sideways by seed. Filled points halted; open points reached their "
              "last segment without a halt. Each panel has its own vertical "
              "scale."),
        _fig,
    ])
    return


@app.cell
def ncldv_plots(mo, ncldv_curves, plot_curves):
    _fig, _halts, _total = plot_curves(ncldv_curves)
    mo.vstack([
        mo.md("**Figure 3.** NCLDV core genes, one row per gene (anchor genes "
              "first). Niches filled, growth rate and refinement rate against "
              "variations, one line per replicate survey, colored by topological "
              "share. Dotted vertical lines mark where each survey halted."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def ncldv_extent(mo, ncldv_projects, plot_extent):
    _fig = plot_extent(ncldv_projects)
    mo.vstack([
        mo.md("**Figure 4.** NCLDV core genes. The explored region of every "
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
def ncldv_hypsometry(mo, ncldv_projects, plot_hypsometry):
    _fig, _common = plot_hypsometry(ncldv_projects)
    mo.vstack([
        mo.md("**Figure 5.** NCLDV core genes. The absolute hypsometric curve "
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


@app.cell
def gene_contrast(
    last_archives,
    ncldv_curves,
    ncldv_genes,
    ncldv_projects,
    pl,
):
    # The quantities that might set one gene apart from the others, for every
    # replicate survey: the gain from the best tree of the seeded archive to the
    # best tree found; the number of distinct topologies among all elites and
    # among the highest tenth of them; and the niches filled (the genes share one
    # chart, so this is the explored area).
    _top_share = 0.1
    _widths = dict(zip(ncldv_genes["Gene"], ncldv_genes["Alignment columns"]))
    _rows = []
    for _r in last_archives(ncldv_projects):
        _a = _r["archive"]
        _ranked = sorted(_a.elites, key=lambda _k: -_a.elites[_k].logL)
        _top = _ranked[:max(1, round(_top_share * len(_ranked)))]
        _topology = {_k: frozenset(_a.tree_at(_k).split_lengths()) for _k in _ranked}
        _c = ncldv_curves.filter(pl.col("gene") == _r["gene"],
                                 pl.col("topological") == _r["topological"],
                                 pl.col("seed") == _r["seed"])
        _best = _c["best_logL"].max()
        _rows.append({
            "gene": _r["gene"], "role": _r["role"],
            "start_logL": _c["best_logL"][0], "best_logL": _best,
            "topologies": len(set(_topology.values())),
            "top_topologies": len({_topology[_k] for _k in _top}),
            "niches": _a.n_filled})
    _per_survey = pl.DataFrame(_rows)


    def _span(_col, _digits=0):
        return (pl.col(_col).min().round(_digits).cast(pl.String) + " to "
                + pl.col(_col).max().round(_digits).cast(pl.String))


    gene_contrast = (
        _per_survey.group_by("gene", "role")
        .agg(pl.len().alias("Surveys"),
             (pl.col("best_logL") - pl.col("start_logL")).median().round(1)
             .alias("Gain from seeded best, median"),
             pl.col("topologies").median().alias("Distinct topologies, median"),
             _span("topologies").alias("Distinct topologies, range"),
             pl.col("top_topologies").median()
             .alias(f"Distinct topologies in top {_top_share:.0%}, median"),
             _span("niches").alias("Niches, range"))
        .with_columns(pl.col("gene").replace_strict(_widths, default=None)
                      .alias("Alignment columns"))
        .sort("role", "gene")
        .rename({"gene": "Gene", "role": "Role"}))
    gene_contrast
    return (gene_contrast,)


@app.cell
def consistency(
    Counter,
    gene_contrast,
    last_archives,
    mo,
    ncldv_curves,
    ncldv_projects,
    pl,
    replicate_summary,
):
    # Test of the account of summit sharpness by conflict among informative sites.
    # Conflict is measured as the consistency index over parsimony-informative
    # sites on each gene's highest-likelihood tree among all its surveys: the sum
    # over those sites of the minimum number of changes (observed states minus
    # one), divided by their Fitch parsimony length on the tree.  Gaps and every
    # ambiguity code count as missing, so a site's states are the twenty amino
    # acids only.  A site is informative when at least two states each occur in
    # at least two taxa.  A higher index is less conflict.
    import dendropy
    from dendropy.calculate import treescore

    _amino = set("ACDEFGHIKLMNPQRSTVWY")
    _core = mo.notebook_dir() / "data/ncldv_markers/core"


    def _read_fasta(_path):
        _seqs, _name = {}, None
        for _line in open(_path):
            _line = _line.strip()
            if _line.startswith(">"):
                _name = _line[1:].split()[0]
                _seqs[_name] = []
            elif _line:
                _seqs[_name].append(_line.upper())
        return {_n: "".join(_s) for _n, _s in _seqs.items()}


    def _consistency_index(_newick, _seqs):
        _masked = {_n: "".join(_c if _c in _amino else "?" for _c in _s)
                   for _n, _s in _seqs.items()}
        _taxa = dendropy.TaxonNamespace()
        _chars = dendropy.ProteinCharacterMatrix.from_dict(
            _masked, taxon_namespace=_taxa)
        _tree = dendropy.Tree.get(data=_newick, schema="newick",
                                  taxon_namespace=_taxa,
                                  preserve_underscores=True)
        if {_t.label for _t in _tree.taxon_namespace} != set(_masked):
            raise ValueError("the tree and the alignment name different taxa")
        _steps = []
        treescore.parsimony_score(_tree, _chars, gaps_as_missing=True,
                                  score_by_character_list=_steps)
        _minimum, _length, _informative = 0, 0, 0
        for _site, _changes in enumerate(_steps):
            _counts = Counter(_s[_site] for _s in _masked.values()
                              if _s[_site] != "?")
            if sum(1 for _n in _counts.values() if _n >= 2) < 2:
                continue
            _informative += 1
            _minimum += len(_counts) - 1
            _length += _changes
        return _minimum / _length, _informative


    _best = {}
    for _r in last_archives(ncldv_projects):
        _a = _r["archive"]
        _key = max(_a.elites, key=lambda _k: _a.elites[_k].logL)
        if _r["gene"] not in _best or _a.elites[_key].logL > _best[_r["gene"]][0]:
            _best[_r["gene"]] = (_a.elites[_key].logL, _a.newick_at(_key))
    _spread = {_g: _r for _g, _r in
               replicate_summary(ncldv_curves).group_by("gene")
               .agg((pl.col("best_logL").max() - pl.col("best_logL").min())
                    .alias("spread")).iter_rows()}
    _rows = []
    for _gene, (_logL, _newick) in _best.items():
        _ci, _informative = _consistency_index(
            _newick, _read_fasta(_core / f"{_gene}.faa"))
        _rows.append({"Gene": _gene, "Consistency index": round(_ci, 3),
                      "Informative sites": _informative,
                      "Best log-likelihood": round(_logL, 1),
                      "Spread of replicates' best": round(_spread[_gene], 1)})
    consistency = (pl.DataFrame(_rows)
                   .join(gene_contrast.select(
                             "Gene", "Alignment columns",
                             pl.col("Distinct topologies in top 10%, median")),
                         on="Gene")
                   .sort("Consistency index", descending=True))
    consistency
    return


@app.cell
def primase_summit(
    Line2D,
    barycentric_to_cartesian,
    mo,
    ncldv_projects,
    np,
    pl,
    plt,
    segment_runs,
    share_colors,
):
    # Where the high region of each primase archive lies, and how it moves.  The
    # high region of an archive is its highest tenth of niches by elite
    # log-likelihood, and its location is the centroid of their centers in
    # Cartesian chart coordinates.  The reference is the median location of the
    # high regions of the nine surveys with the highest best log-likelihood, at
    # their last segments.  Each of those nine is also measured against the median
    # of the other eight, which gives the spread among surveys that do not lag.
    # The segment-end archives trace each survey's distance from the reference as
    # it ran.
    _top_share = 0.1


    def _high_region(_archive):
        _ranked = sorted(_archive.elites, key=lambda _k: -_archive.elites[_k].logL)
        _top = _ranked[:max(1, round(_top_share * len(_ranked)))]
        _lam = np.array([_archive.niche_center(_k) for _k in _top])
        _x, _y = barycentric_to_cartesian(_lam[:, 0], _lam[:, 1],
                                          _archive.anchors)
        return np.array([_x.mean(), _y.mean()]), _archive.best_logL()


    _traces = {}
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _last = _segments[-1].surveys[0]
        if _last.gene != "primase":
            continue
        _share = round(_last.params["p_move_spr"] + _last.params["p_move_nni"], 3)
        _traces[(_share, _last.seed)] = [
            (int(_run.surveys[0].snapshot.variations),
             *_high_region(_run.surveys[0].archive)) for _run in _segments]
    _order = sorted(_traces, key=lambda _k: _traces[_k][-1][2])
    _lower, _upper = _order[:6], _order[6:]
    _final = {_k: _traces[_k][-1][1] for _k in _traces}
    _reference = np.median([_final[_k] for _k in _upper], axis=0)
    _spread = {_k: float(np.linalg.norm(
                   _final[_k] - np.median([_final[_u] for _u in _upper
                                           if _u != _k], axis=0)))
               for _k in _upper}
    _triangle_side = float(np.linalg.norm(
        next(iter(ncldv_projects.values())).runs[0].surveys[0].archive.anchors.P2
        - next(iter(ncldv_projects.values())).runs[0].surveys[0].archive.anchors.P1))

    primase_summit = pl.DataFrame([
        {"Topological share": _k[0], "Seed": _k[1],
         "Compared as": "lowest six" if _k in _lower else "other nine",
         "Best log-likelihood": round(_traces[_k][-1][2], 1),
         "Distance from reference": round(float(
             np.linalg.norm(_final[_k] - _reference)), 4),
         "Distance from the other eight": (round(_spread[_k], 4)
                                           if _k in _spread else None)}
        for _k in _order[::-1]])

    _color = share_colors({_k[0] for _k in _traces})
    _fig, (_ax_d, _ax_l) = plt.subplots(1, 2, figsize=(12, 4.2))
    for _k, _trace in _traces.items():
        _v = np.array([_t[0] for _t in _trace])
        _d = np.array([np.linalg.norm(_t[1] - _reference) for _t in _trace])
        _l = np.array([_t[2] for _t in _trace])
        _style = dict(color=_color[_k[0]], lw=1.6 if _k in _lower else 0.8,
                      ls="-" if _k in _lower else (0, (3, 2)), marker="o", ms=3)
        _ax_d.plot(_v, _d, **_style)
        _ax_l.plot(_v, _l, **_style)
    _ax_d.axhline(max(_spread.values()), color="0.5", lw=0.8)
    for _ax in (_ax_d, _ax_l):
        _ax.set_xscale("log")
        _ax.set_xlabel("variations at the end of the segment")
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
    _ax_d.set_ylabel("distance of high region from reference")
    _ax_l.set_ylabel("best log-likelihood")
    _ax_l.set_ylim(bottom=float(np.percentile(
        [_t[2] for _tr in _traces.values() for _t in _tr], 25)))
    _handles = [Line2D([], [], color=_color[_s], lw=1.2,
                       label=f"{_s:.0%} topological") for _s in sorted(_color)]
    _handles += [Line2D([], [], color="0.3", lw=1.6, label="lowest six"),
                 Line2D([], [], color="0.3", lw=0.8, ls=(0, (3, 2)),
                        label="other nine"),
                 Line2D([], [], color="0.5", lw=0.8,
                        label="largest distance among the other nine")]
    _fig.legend(handles=_handles, loc="lower center", ncol=3, frameon=False,
                fontsize=8)
    _fig.tight_layout(rect=(0, 0.12, 1, 1))
    mo.vstack([
        mo.md(f"""
    **Figure 6.** primase. Left: the distance, in chart coordinates, of each
    survey's high region (its highest {_top_share:.0%} of niches) from the median
    high region of the nine surveys with the highest best log-likelihood, at the
    end of each segment. Right: the best log-likelihood at the end of each
    segment, from the lower quartile of all values upward. Solid lines are the six
    surveys with the lowest best log-likelihood. The gray line is the largest
    distance of any of the other nine from the median of the remaining eight. The
    anchor triangle's first side is {_triangle_side:.3f} chart units long.
    """),
        _fig,
        primase_summit,
    ])
    return


@app.cell
def halt_replay(
    barycentric_to_cartesian,
    mo,
    ncldv_curves,
    ncldv_genes,
    ncldv_projects,
    np,
    pl,
    replicate_summary,
    segment_runs,
):
    # Replay of two candidate halt rules over the stored segment ends.  Every
    # survey that halted is evaluated between its last two segment ends: the
    # archive where it halted, and the one at the end of the segment before.
    #
    # Location rule: continue when the high region (the centroid of the highest
    # tenth of niches, Cartesian chart coordinates) moved more than one cell edge
    # in chart units, the cell side times the length of the first anchor side.
    #
    # Summit-refinement rule: the niches whose elites lie within half the gate
    # margin of the best tree at the halt, and that were filled at the earlier
    # segment end, gained log-likelihood at some rate per niche, per checkpoint and
    # per margin; continue when that rate exceeds the present refinement threshold.
    #
    # The lagging surveys are the six primase surveys with the lowest best
    # log-likelihood, as in the cells above; five of them halted.


    def _centroid(_archive, _share=0.1):
        _ranked = sorted(_archive.elites, key=lambda _k: -_archive.elites[_k].logL)
        _top = _ranked[:max(1, round(_share * len(_ranked)))]
        _lam = np.array([_archive.niche_center(_k) for _k in _top])
        _x, _y = barycentric_to_cartesian(_lam[:, 0], _lam[:, 1],
                                          _archive.anchors)
        return np.array([_x.mean(), _y.mean()])


    _widths = dict(zip(ncldv_genes["Gene"], ncldv_genes["Alignment columns"]))
    _rows = []
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _end, _before = _segments[-1].surveys[0], _segments[-2].surveys[0]
        if not _end.converged:
            continue
        _a, _b = _end.archive, _before.archive
        _p = _end.params
        _delta = _a.cell * float(np.linalg.norm(_a.anchors.P2 - _a.anchors.P1))
        _moved = float(np.linalg.norm(_centroid(_a) - _centroid(_b)))
        _margin = _p["logl_margin_coeff"] * np.sqrt(_widths[_end.gene])
        _best = _a.best_logL()
        _high = [_k for _k, _e in _a.elites.items()
                 if _e.logL >= _best - _margin / 2 and _k in _b.elites]
        _checkpoints = ((int(_end.snapshot.variations)
                         - int(_before.snapshot.variations))
                        / _p["checkpoint_every"])
        _gain = sum(_a.elites[_k].logL - _b.elites[_k].logL for _k in _high)
        _rate = _gain / (len(_high) * _margin * _checkpoints)
        _rows.append({
            "gene": _end.gene,
            "topological": round(_p["p_move_spr"] + _p["p_move_nni"], 3),
            "seed": _end.seed, "best_logL": _best,
            "moved": _moved, "delta": _delta,
            "location_continue": bool(_moved > _delta),
            "summit_rate": float(_rate),
            "summit_continue": bool(_rate > _p["precision_eps"])})
    _replay = pl.DataFrame(_rows)
    _primase_order = (replicate_summary(ncldv_curves)
                      .filter(pl.col("gene") == "primase")
                      .sort("best_logL").head(6)
                      .select("topological", "seed").rows())
    halt_replay = _replay.with_columns(
        pl.struct("gene", "topological", "seed").map_elements(
            lambda _s: _s["gene"] == "primase"
            and (_s["topological"], _s["seed"]) in _primase_order,
            return_dtype=pl.Boolean).alias("lagging"))
    _lag = halt_replay.filter(pl.col("lagging"))
    _rest = halt_replay.filter(~pl.col("lagging"))
    mo.vstack([
        mo.md(f"""
    Of the {_lag.height} lagging primase surveys that halted, the location rule
    says continue for {_lag["location_continue"].sum()} and the summit-refinement
    rule for {_lag["summit_continue"].sum()}. Of the other {_rest.height} surveys
    that halted, the location rule says halt for
    {(~_rest["location_continue"]).sum()} ({(~_rest["location_continue"]).mean():.0%})
    and the summit-refinement rule for {(~_rest["summit_continue"]).sum()}
    ({(~_rest["summit_continue"]).mean():.0%}).
    """),
        halt_replay.sort("lagging", "gene", "topological", "seed",
                         descending=[True, False, False, False])
        .with_columns(pl.col("moved").round(4), pl.col("delta").round(4),
                      pl.col("best_logL").round(1),
                      pl.col("summit_rate").map_elements(
                          lambda _v: float(f"{_v:.3g}"), return_dtype=pl.Float64)),
    ])
    return


@app.cell
def halt_replay_stated(
    barycentric_to_cartesian,
    mo,
    ncldv_curves,
    ncldv_projects,
    np,
    pl,
    replicate_summary,
    segment_runs,
):
    # The location rule replayed as it was stated: the high region at the halt is
    # compared with the high region at the stored segment end nearest half the
    # variations at the halt, not with the segment end just before the halt.  The
    # segment ends are roughly geometric, so one lies near half.  The threshold is
    # one cell edge in chart units, as before.


    def _high_centroid(_archive, _share=0.1):
        _ranked = sorted(_archive.elites, key=lambda _k: -_archive.elites[_k].logL)
        _top = _ranked[:max(1, round(_share * len(_ranked)))]
        _lam = np.array([_archive.niche_center(_k) for _k in _top])
        _x, _y = barycentric_to_cartesian(_lam[:, 0], _lam[:, 1],
                                          _archive.anchors)
        return np.array([_x.mean(), _y.mean()])


    _lagging = (replicate_summary(ncldv_curves).filter(pl.col("gene") == "primase")
                .sort("best_logL").head(6).select("topological", "seed").rows())
    _rows = []
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _end = _segments[-1].surveys[0]
        if not _end.converged:
            continue
        _v_end = int(_end.snapshot.variations)
        _earlier = min(_segments[:-1], key=lambda _r: abs(
            int(_r.surveys[0].snapshot.variations) - _v_end / 2))
        _v_then = int(_earlier.surveys[0].snapshot.variations)
        _a = _end.archive
        _delta = _a.cell * float(np.linalg.norm(_a.anchors.P2 - _a.anchors.P1))
        _moved = float(np.linalg.norm(_high_centroid(_a)
                                      - _high_centroid(_earlier.surveys[0].archive)))
        _share = round(_end.params["p_move_spr"] + _end.params["p_move_nni"], 3)
        _rows.append({
            "gene": _end.gene, "topological": _share, "seed": _end.seed,
            "lagging": _end.gene == "primase" and (_share, _end.seed) in _lagging,
            "window_start_share": round(_v_then / _v_end, 3),
            "moved": round(_moved, 4), "delta": round(_delta, 4),
            "continue": bool(_moved > _delta)})
    halt_replay_stated = pl.DataFrame(_rows)
    _lag = halt_replay_stated.filter(pl.col("lagging"))
    _rest = halt_replay_stated.filter(~pl.col("lagging"))
    mo.vstack([
        mo.md(f"""
    Replayed as stated, over a window that starts at
    {halt_replay_stated["window_start_share"].min():.2f} to
    {halt_replay_stated["window_start_share"].max():.2f} of the variations at the
    halt, the location rule says continue for {_lag["continue"].sum()} of the
    {_lag.height} lagging primase surveys that halted, and halt for
    {(~_rest["continue"]).sum()} of the other {_rest.height}
    ({(~_rest["continue"]).mean():.0%}).
    """),
        halt_replay_stated.sort("lagging", "gene", "topological", "seed",
                                descending=[True, False, False, False]),
    ])
    return


@app.cell
def hypsometric_replay(
    mo,
    ncldv_curves,
    ncldv_genes,
    ncldv_projects,
    np,
    pl,
    replicate_summary,
    segment_runs,
):
    # Replay of a halt rule conditioned on the hypsometric curve.  For an archive
    # at v variations, the curve counts the niches above the gate floor whose
    # elite reaches each log-likelihood.  The band distance eps_hat(v) is the
    # smallest eps such that the curve at v lies within eps (in log-likelihood)
    # of the curve at s, the stored segment end nearest v/2, beyond a share alpha
    # of the niches.  In ranks: with k = floor(alpha N_v), eps_hat is the largest
    # gain l_v(r) - l_s(r - k) over ranks r > k, and is infinite when the archive
    # grew by more than k niches.  eps_prime is the slope of log eps_hat against
    # log v over the last three segment ends.  A survey that halted may halt under
    # the rule when eps_hat at the halt is at most eps (a share of the gate margin)
    # and eps_prime is at most s_star.  The grid is fixed in the conjecture.
    import itertools

    _eps_shares = (0.05, 0.1, 0.2)
    _alphas = (0.01, 0.03, 0.1)
    _slopes = (-0.5, 0.0, 0.5, None)
    _widths = dict(zip(ncldv_genes["Gene"], ncldv_genes["Alignment columns"]))


    def _curve(_archive, _margin):
        _l = np.sort([_e.logL for _e in _archive.elites.values()])[::-1]
        return _l[_l >= _l[0] - _margin]


    def _band(_now, _then, _alpha):
        _k = int(np.floor(_alpha * len(_now)))
        if len(_now) - _k > len(_then):
            return np.inf
        _gain = _now[_k:] - _then[:len(_now) - _k]
        return max(float(_gain.max()), 0.0) if len(_gain) else 0.0


    _lagging = (replicate_summary(ncldv_curves).filter(pl.col("gene") == "primase")
                .sort("best_logL").head(6).select("topological", "seed").rows())
    _surveys = []
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _end = _segments[-1].surveys[0]
        if not _end.converged:
            continue
        _margin = _end.params["logl_margin_coeff"] * np.sqrt(_widths[_end.gene])
        _v = [int(_r.surveys[0].snapshot.variations) for _r in _segments]
        _curves = [_curve(_r.surveys[0].archive, _margin) for _r in _segments]
        _band_at = {}
        for _alpha in _alphas:
            _points = []
            for _j in range(len(_segments) - 3, len(_segments)):
                _i = min(range(_j), key=lambda _i: abs(_v[_i] - _v[_j] / 2))
                _points.append((_v[_j], _band(_curves[_j], _curves[_i], _alpha)))
            _eps_end = _points[-1][1]
            if any(np.isinf(_b) for _v_j, _b in _points):
                _slope = np.inf
            else:
                _x = np.log([_v_j for _v_j, _b in _points])
                _y = np.log([max(_b, 1e-6) for _v_j, _b in _points])
                _slope = float(np.polyfit(_x, _y, 1)[0])
            _band_at[_alpha] = (_eps_end, _slope)
        _share = round(_end.params["p_move_spr"] + _end.params["p_move_nni"], 3)
        _surveys.append({
            "gene": _end.gene, "topological": _share, "seed": _end.seed,
            "lagging": _end.gene == "primase" and (_share, _end.seed) in _lagging,
            "margin": _margin, "band": _band_at})

    _settings = []
    for _f, _alpha, _s in itertools.product(_eps_shares, _alphas, _slopes):
        _lag_continue, _rest_halt, _rest = 0, 0, 0
        for _r in _surveys:
            _eps_hat, _slope = _r["band"][_alpha]
            _halt = _eps_hat <= _f * _r["margin"] and (_s is None
                                                        or _slope <= _s)
            if _r["lagging"]:
                _lag_continue += not _halt
            else:
                _rest += 1
                _rest_halt += _halt
        _settings.append({
            "eps (share of margin)": _f, "alpha": _alpha,
            "s_star": "none" if _s is None else _s,
            "lagging continue (of 5)": _lag_continue,
            "others halt": _rest_halt, "others": _rest,
            "others halt share": round(_rest_halt / _rest, 2),
            "passes": bool(_lag_continue == 5 and _rest_halt >= 0.8 * _rest)})
    hypsometric_replay = pl.DataFrame(_settings)
    hypsometric_bands = pl.DataFrame([
        {"gene": _r["gene"], "topological": _r["topological"], "seed": _r["seed"],
         "lagging": _r["lagging"], "margin": round(_r["margin"], 1),
         **{f"eps_hat a={_a}": round(_r["band"][_a][0], 1) for _a in _alphas},
         **{f"eps_prime a={_a}": round(_r["band"][_a][1], 2) for _a in _alphas}}
        for _r in _surveys])
    _passing = hypsometric_replay.filter(pl.col("passes"))
    mo.vstack([
        mo.md(f"""
    Of the {hypsometric_replay.height} settings, {_passing.height} pass both
    clauses: continue for all 5 lagging primase surveys and halt for at least 80%
    of the other {_settings[0]["others"]} surveys that halted.
    """),
        hypsometric_replay,
        hypsometric_bands.sort("lagging", "gene", "topological", "seed",
                               descending=[True, False, False, False]),
    ])
    return


@app.cell
def ncldv_halt_test(
    HALT_SETTINGS,
    HALT_YARDSTICKS,
    judge_halt_rules,
    lagging_primase,
    mo,
    ncldv_curves,
    ncldv_projects,
    pl,
):
    # The test of the hypsometric halt rule on the NCLDV surveys continued to four
    # times their halt, with the settings, the yardsticks and the scoring fixed in
    # the synthetic subsection.  Each clause of the expected result is reported as
    # a number: no clause is judged here.  A clause about surveys that had
    # settled cannot be tested when none had; it is then null, not false.
    ncldv_halt_judged = judge_halt_rules(ncldv_projects, HALT_SETTINGS,
                                         HALT_YARDSTICKS)
    _lag = pl.DataFrame([("primase", _t, _s, True)
                         for _t, _s in lagging_primase(ncldv_curves)],
                        schema={"gene": pl.String, "topological": pl.Float64,
                                "seed": pl.Int64, "lagging": pl.Boolean},
                        orient="row")
    _judged = (ncldv_halt_judged
               .join(_lag, on=["gene", "topological", "seed"], how="left")
               .with_columns(pl.col("lagging").fill_null(False)))
    _yard = ["eps0_share", "alpha0"]
    _setting = ["eps_share", "alpha", "r_star"]
    _base = (_judged.filter(pl.col("form") == "rate rule alone")
             .group_by(_yard)
             .agg(pl.len().alias("surveys"),
                  pl.col("settled").sum().alias("settled_at_halt"),
                  (pl.col("outcome") == "early halt").sum().alias("rate_early"),
                  pl.col("lagging").sum().alias("lagging"),
                  (pl.col("lagging") & ~pl.col("settled")).sum()
                  .alias("lagging_unsettled"),
                  pl.col("new_niches").max().alias("rate_niches"),
                  pl.col("best_gain").max().alias("rate_gain"),
                  pl.col("summit_shift").max().alias("rate_shift")))
    ncldv_halt_test = (
        _judged.filter(pl.col("form") == "rate rule and hypsometric rule")
        .group_by(_yard + _setting)
        .agg((pl.col("outcome") == "early halt").sum().alias("Early halts"),
             (pl.col("lagging") & (pl.col("outcome") == "sound continuation"))
             .sum().alias("Unsettled lagging surveys kept"),
             (pl.col("outcome") == "unneeded continuation").sum()
             .alias("Unneeded continuations"),
             (pl.col("extra_variations") / pl.col("v_h")).median().round(2)
             .alias("Median extra, share of v_h"),
             pl.col("new_niches").max().alias("Most niches hidden"),
             pl.col("best_gain").max().round(2).alias("Largest best gain hidden"),
             pl.col("summit_shift").max().round(2)
             .alias("Largest summit shift hidden"))
        .join(_base, on=_yard)
        .with_columns(
            pl.when(pl.col("rate_early") > 0)
            .then(1 - pl.col("Early halts") / pl.col("rate_early")).round(2)
            .alias("Rate-rule early halts removed"),
            pl.when(pl.col("settled_at_halt") > 0)
            .then(pl.col("Unneeded continuations") / pl.col("settled_at_halt"))
            .round(2).alias("Settled surveys continued"))
        .with_columns(
            ((pl.col("Rate-rule early halts removed") >= 0.5)
             & (pl.col("Unsettled lagging surveys kept")
                == pl.col("lagging_unsettled"))
             & (pl.col("Settled surveys continued") <= 0.2))
            .alias("Meets the first two clauses"))
        .sort(_yard + _setting))

    # The gain-ratio clause: does a finite R_star change a verdict that the band
    # alone gives, and does it remove early halts that the band alone allows?
    _with = ncldv_halt_test.filter(pl.col("r_star").is_finite())
    _alone = (ncldv_halt_test.filter(pl.col("r_star").is_infinite())
              .select(_yard + ["eps_share", "alpha",
                               pl.col("Early halts").alias("band_early")]))
    _ratio = (_with.join(_alone, on=_yard + ["eps_share", "alpha"])
              .group_by(_yard)
              .agg((pl.col("Early halts") < pl.col("band_early")).sum()
                   .alias("ratio_removes")))
    _changed = (_judged.filter(pl.col("form") == "rate rule and hypsometric rule")
                .group_by(_yard + ["file", "eps_share", "alpha"])
                .agg(pl.col("halts").n_unique().alias("verdicts"))
                .group_by(_yard).agg((pl.col("verdicts") > 1).sum()
                                     .alias("ratio_changes")))
    _passing = (ncldv_halt_test.group_by(_yard)
                .agg(pl.col("Meets the first two clauses").sum().alias("passing"),
                     pl.col("Meets the first two clauses").is_null().sum()
                     .alias("untestable"),
                     pl.len().alias("settings"))
                .join(_ratio, on=_yard).join(_changed, on=_yard)
                .join(_base, on=_yard))


    def _yardstick(_y):
        return _passing.filter(pl.col("eps0_share") == _y[0],
                               pl.col("alpha0") == _y[1]).row(0, named=True)


    _p = _yardstick(HALT_YARDSTICKS[0])
    _meets = ncldv_halt_test.filter(
        pl.col("eps0_share") == HALT_YARDSTICKS[0][0],
        pl.col("alpha0") == HALT_YARDSTICKS[0][1],
        pl.col("Meets the first two clauses").fill_null(False))
    _hid = _meets.filter(pl.col("Early halts") > 0)
    mo.vstack([
        mo.md(f"""
    **The hypsometric rule on the NCLDV surveys.** {_p["surveys"]} surveys halted
    under the rate rule and were continued to four times their variations at the
    halt. Under the primary yardstick ($\\varepsilon_0$ =
    {HALT_YARDSTICKS[0][0]} of the margin, $\\alpha_0$ = {HALT_YARDSTICKS[0][1]}),
    {_p["settled_at_halt"]} had settled at $v_h$. The rate rule alone made
    {_p["rate_early"]} early halts, which hid at most {_p["rate_niches"]} niches, a
    best-tree gain of at most {_p["rate_gain"]:.2f} and a summit shift of at most
    {_p["rate_shift"]:.2f} of the region's width. Of the {_p["lagging"]} lagging
    primase surveys that halted, {_p["lagging_unsettled"]} had not settled at
    $v_h$.

    - **Early halts removed, lagging surveys kept, settled surveys continued.**
      {_p["passing"]} of the {_p["settings"]} settings of the rate rule with the
      hypsometric rule remove at least half of the rate rule's early halts, keep
      every unsettled lagging survey running, and continue no more than 20% of
      the surveys that had settled.
      {"" if _meets.is_empty() else ("Their remaining early halts hid at most " + str(_hid["Most niches hidden"].max()) + " niches, a best-tree gain of at most " + f"{_hid['Largest best gain hidden'].max():.2f}" + " and a summit shift of at most " + f"{_hid['Largest summit shift hidden'].max():.2f}" + " of the region's width." if not _hid.is_empty() else "They make no early halt.")}
    - **The gain ratio.** A finite $R^*$ changes the decision of the band alone
      for {_p["ratio_changes"]} pairs of survey and ($\\varepsilon$, $\\alpha$),
      and removes early halts that the band alone allows for
      {_p["ratio_removes"]} of the {_p["settings"] - _p["settings"] // 4}
      settings with a finite $R^*$.
    - **Sensitivity.** {"; ".join(f"at $\\alpha_0$ = {_y[1]}, {_r['settled_at_halt']} surveys had settled at $v_h$, the rate rule made {_r['rate_early']} early halts, and {_r['passing']} settings meet the first two clauses" + (f", while for {_r['untestable']} settings the clause on settled surveys cannot be tested, because no survey had settled" if _r['untestable'] else "") for _y in HALT_YARDSTICKS[1:] for _r in [_yardstick(_y)])}.

    This evaluates the NCLDV part of the expected result. The GTDB part needs its
    own surveys, with one setting chosen before they run.
    """),
        ncldv_halt_test.filter(pl.col("eps0_share") == HALT_YARDSTICKS[0][0],
                               pl.col("alpha0") == HALT_YARDSTICKS[0][1])
        .drop("eps0_share", "alpha0", "surveys", "settled_at_halt", "rate_early",
              "lagging", "lagging_unsettled", "rate_niches", "rate_gain",
              "rate_shift"),
        mo.accordion({"Every setting, under each yardstick": ncldv_halt_test}),
    ])
    return


@app.cell
def ncldv_weight_sweep(
    HALT_YARDSTICKS,
    continuation_run,
    mo,
    ncldv_projects,
    np,
    pl,
    plt,
    segment_runs,
):
    # Exploration: how the end weights of the hypsometric rule trade early halts
    # against the variations a survey spends.  The rule is the one fixed in the
    # review of the halt-rule test: the rate rule and the hypsometric rule at eps
    # 0.1 of the margin, alpha 0.2 and R_star 0.75.  The first weight belongs to
    # the edge of the archive, at the gate floor, and the last to the summit.
    # Every other weight is 1.  The yardstick takes no weights, so every
    # weighting is judged at the same precision.  No conjecture is tested here.
    from hifuku.constants import LANDSCAPE_QUANTILES
    from hifuku.driver import survey_converged
    from hifuku.halt import first_halt, yardstick

    _setting = (0.1, 0.2, 0.75)
    _steps = np.round(np.linspace(0.0, 1.0, 11), 1)
    _surveys = []
    for _project in ncldv_projects.values():
        _run = continuation_run(_project)
        if _run is None:
            continue
        _record = _run.surveys[0]
        _v, _land, _p = _record.history[:, 0], _record.landscape, _record.params
        _h = int(np.flatnonzero(
            _v == segment_runs(_project)[-1].surveys[0].snapshot.variations)[0])
        _rates = np.array([bool(survey_converged(_c, _r, _p["coverage_eps"],
                                                 _p["precision_eps"]))
                           for _c, _r in _record.history[:, 3:5]])
        _margin = float(_land[_h, 1] - _land[_h, 0])
        _later = int(np.argmin(np.abs(_v - 4 * _v[_h])))
        _surveys.append({
            "record": _record, "v": _v, "h": _h, "rates": _rates,
            "settled": {_y: yardstick(_record, _record, _y[0] * _margin,
                                      _y[1])[_h] for _y in HALT_YARDSTICKS},
            "gain": float(_land[_later, 1] - _land[_h, 1])})

    _rows = []
    for _edge in _steps:
        for _summit in _steps:
            _w = np.ones(LANDSCAPE_QUANTILES)
            _w[0], _w[-1] = _edge, _summit
            for _s in _surveys:
                _f = first_halt(_s["record"], _setting, _w, _s["rates"])
                for _y in HALT_YARDSTICKS:
                    _early = _f == _s["h"] and not _s["settled"][_y]
                    _rows.append({
                        "w_edge": _edge, "w_summit": _summit, "alpha0": _y[1],
                        "early": _early,
                        "hidden_gain": _s["gain"] if _early else None,
                        "spent": float(_s["v"][_f] if _f is not None
                                       else _s["v"][-1]),
                        "never": _f is None, "v_h": float(_s["v"][_s["h"]])})
    ncldv_weight_sweep = (
        pl.DataFrame(_rows)
        .group_by("w_edge", "w_summit", "alpha0")
        .agg(pl.col("early").sum().alias("early_halts"),
             pl.col("hidden_gain").max().alias("largest_gain_hidden"),
             (pl.col("spent").sum() / pl.col("v_h").sum()).alias("work"),
             pl.col("never").sum().alias("never_halt"))
        .sort("alpha0", "w_edge", "w_summit"))


    def _grid(_column, _alpha0):
        _t = ncldv_weight_sweep.filter(pl.col("alpha0") == _alpha0)
        return (_t.pivot(on="w_edge", index="w_summit", values=_column)
                .sort("w_summit").drop("w_summit").to_numpy().astype(float))


    _panels = [
        ("work", HALT_YARDSTICKS[0][1],
         "Variations spent, as a multiple\nof the rate rule (a lower bound)", "{:.2f}"),
        ("never_halt", HALT_YARDSTICKS[0][1],
         "Surveys that do not halt\nby four times their rate-rule halt", "{:.0f}"),
        ("largest_gain_hidden", HALT_YARDSTICKS[0][1],
         "Largest best-tree gain hidden by\nan early halt (alpha0 = 0.1)", "{:.1f}"),
    ] + [("early_halts", _y[1], f"Early halts, alpha0 = {_y[1]}", "{:.0f}")
         for _y in sorted(HALT_YARDSTICKS, key=lambda _y: _y[1])]
    _fig, _axes = plt.subplots(2, 3, figsize=(15, 9.6))
    for _ax, (_column, _alpha0, _title, _fmt) in zip(_axes.ravel(), _panels):
        _z = _grid(_column, _alpha0)
        _im = _ax.imshow(_z, origin="lower", cmap="viridis", aspect="equal",
                         extent=(-0.05, 1.05, -0.05, 1.05))
        for (_r, _c), _val in np.ndenumerate(_z):
            if np.isfinite(_val):
                _ax.text(_steps[_c], _steps[_r], _fmt.format(_val), ha="center",
                         va="center", fontsize=5.5,
                         color="white" if _val < np.nanmean(_z) else "black")
        _ax.set_title(_title, fontsize=10)
        _ax.set_xlabel("edge weight, w[0]")
        _ax.set_ylabel("summit weight, w[-1]")
        _ax.set_xticks(_steps[::2])
        _ax.set_yticks(_steps[::2])
    _fig.tight_layout()
    _rate = ncldv_weight_sweep.filter(pl.col("alpha0") == HALT_YARDSTICKS[0][1])
    _corner = lambda _e, _s: _rate.filter(pl.col("w_edge") == _e,
                                          pl.col("w_summit") == _s).row(0, named=True)
    _full, _none = _corner(1.0, 1.0), _corner(0.0, 0.0)
    mo.vstack([
        mo.md(f"""
    **Figure 7.** The end weights of the hypsometric rule on the
    {len(_surveys)} NCLDV surveys that halted, at $\\varepsilon$ = 0.1 of the
    margin, $\\alpha$ = 0.2 and $R^*$ = 0.75, with the rate rule required. Each
    cell is one weighting: the edge weight $w_0$ across, the summit weight
    $w_{{-1}}$ up, every other weight 1. The top right cell is the unweighted rule:
    it spends {_full["work"]:.2f} times the variations of the rate rule alone,
    with {_full["early_halts"]} early halts under the primary yardstick. The
    bottom left cell, both end weights 0, spends {_none["work"]:.2f} times, with
    {_none["early_halts"]} early halts. A survey that does not halt by four times
    its rate-rule halt counts at four times, so the variations spent are a lower
    bound.
    """),
        _fig,
        mo.accordion({"Every weighting, under each yardstick":
                      ncldv_weight_sweep}),
    ])
    return LANDSCAPE_QUANTILES, first_halt, survey_converged


@app.cell
def ncldv_hypsometric_evolution(
    LANDSCAPE_QUANTILES,
    continuation_run,
    first_halt,
    mo,
    ncldv_curves,
    ncldv_projects,
    np,
    plt,
    replicate_summary,
    segment_runs,
    survey_converged,
):
    # The hypsometric curve of every NCLDV survey through the whole run, after
    # the halt as well, from the exact archives a survey stores at each segment
    # end and at the end of its continuation.  The segments double in length, so
    # their ends are spaced about evenly in log variations.  Each curve plots the
    # log-likelihood of every elite in the archive against the niches at or above
    # it.  No niche is ever lost or worsened, so a survey's curve moves only up or
    # to the right.  One figure per gene: a row per mix and a column per seed.
    # The halt of the hypsometric rule, at the setting fixed for it (with the rate
    # rule required), falls between segment ends, where no archive is stored.  Its
    # curve is rebuilt from the landscape row at that checkpoint, by linear
    # interpolation of the stored quantiles at evenly spaced ranks.  The row holds
    # only the elites above that checkpoint's gate floor.
    _hypsometric_setting = (0.1, 0.2, 0.75)
    _levels = np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LogNorm

    _surveys = {}
    for _project in ncldv_projects.values():
        _segments = segment_runs(_project)
        _continued = continuation_run(_project)
        _halt = _segments[-1].surveys[0]
        _share = round(_halt.params["p_move_spr"] + _halt.params["p_move_nni"], 3)
        _hyp = None
        if _continued is not None:
            _rec = _continued.surveys[0]
            _p = _rec.params
            _rates = np.array([bool(survey_converged(_a, _b, _p["coverage_eps"],
                                                     _p["precision_eps"]))
                               for _a, _b in _rec.history[:, 3:5]])
            _f = first_halt(_rec, _hypsometric_setting, None, _rates)
            if _f is not None:
                _row = _rec.landscape[_f]
                _hyp = np.interp(np.linspace(0.0, 1.0, int(_row[2])), _levels,
                                 _row[4:4 + LANDSCAPE_QUANTILES])[::-1]
        _surveys[(_halt.gene, _share, _halt.seed)] = {
            "hypsometric": _hyp,
            "ends": [(float(_run.surveys[0].snapshot.variations),
                      np.sort([_e.logL for _e in
                               _run.surveys[0].archive.elites.values()])[::-1])
                     for _run in _segments + ([_continued] if _continued else [])],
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
                if _x["hypsometric"] is not None:
                    _curve = _x["hypsometric"]
                    _ax.plot(np.arange(1, len(_curve) + 1), _curve, color="0.1",
                             lw=1.5, ls=(0, (1, 1.5)))
                _note = ("" if _x["hypsometric"] is not None
                         else ", no halt" if not _x["halted"]
                         else ", no hypsometric halt")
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
    **Figure 8.** The hypsometric curve of each of the {len(_surveys)} NCLDV
    surveys through the whole run, the continuation past the halt included, from
    the exact archives stored at each segment end: every elite in the archive,
    against the niches at or above it. One figure per gene, with a row per mix
    and a column per seed, and one vertical scale within a gene. Each panel holds
    one curve per segment end, from light (early) to dark (late), on one color
    scale for every survey. The segments double in length, so the curves are
    spaced about evenly in log variations. The dashed black curve is the archive
    at the survey's halt under the rate rule; the curves after it come from the
    continuation with the halt off. The dotted black curve is where the
    hypsometric rule ($\\varepsilon$ = {_hypsometric_setting[0]} of the margin,
    $\\alpha$ = {_hypsometric_setting[1]}, $R^*$ = {_hypsometric_setting[2]},
    with the rate rule required) halts. It is rebuilt from the 21 stored
    quantiles of that checkpoint, so its shape is approximate, and it stops at
    that checkpoint's gate floor. A panel marked "no hypsometric halt" is a
    survey that rule does not halt within four times its rate-rule halt. Curves
    bunched together mean the curve changes little per doubling of the run.
    """),
        *_figures,
    ])
    return


@app.cell
def ncldv_qd_halt(
    Line2D,
    continuation_run,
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
        _continued = continuation_run(_project)
        _runs = _segments + ([_continued] if _continued else [])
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
    _a.set_title("(a) The QD-score grows ever more slowly", fontsize=10)
    _b.axhline(_tau, color="0.25", lw=1.0)
    _b.text(_b.get_xlim()[1], _tau, f"  $\\tau$ = {_tau}", va="center",
            ha="left", fontsize=9, color="0.25")
    _b.set_ylabel("growth exponent $\\beta$")
    _b.set_title("(b) A survey halts when $\\beta$ falls to $\\tau$", fontsize=10)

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
    _c.set_title("(c) Growth models fitted up to the halt, "
                 "checked against later data", fontsize=10)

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
    _d.set_title("(d) Effort to halt, against $\\tau$", fontsize=10)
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
    **Figure 9.** A halt on the QD-score, on the {len(_surveys)} NCLDV surveys.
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


@app.cell
def primase_founders(mo, ncldv_projects, pl, segment_runs):
    # Test of the founder-lineage account of the lower primase outcomes.  A split
    # is distinctive for a survey when it is in a majority of that survey's elites
    # at its last segment and in a minority of the elites of every survey it is
    # compared against.  The six primase surveys with the lowest best
    # log-likelihood are compared against the other nine; each of those nine, as a
    # control, against the other eight.  For a survey with a distinctive split, the
    # segment-end archives give the first segment at whose end such a split held a
    # majority of the survey's elites.
    from collections import Counter


    def _segments_of(_project):
        return segment_runs(_project)


    def _split_shares(_archive):
        _counts = Counter()
        for _key in _archive.elites:
            _counts.update(_archive.tree_at(_key).split_lengths().keys())
        return {_s: _n / _archive.n_filled for _s, _n in _counts.items()}


    _primase = {}
    for _project in ncldv_projects.values():
        _segments = _segments_of(_project)
        _last = _segments[-1].surveys[0]
        if _last.gene == "primase":
            _share = round(_last.params["p_move_spr"] + _last.params["p_move_nni"], 3)
            _primase[(_share, _last.seed)] = _segments
    _final = {_k: _split_shares(_v[-1].surveys[0].archive)
              for _k, _v in _primase.items()}
    _best = {_k: _v[-1].surveys[0].archive.best_logL()
             for _k, _v in _primase.items()}
    _order = sorted(_primase, key=lambda _k: _best[_k])
    _lower, _upper = _order[:6], _order[6:]

    _rows = []
    for _k in _order:
        _against = _upper if _k in _lower else [_u for _u in _upper if _u != _k]
        _splits = [_s for _s, _f in _final[_k].items()
                   if _f > 0.5 and all(_final[_u].get(_s, 0.0) < 0.5
                                       for _u in _against)]
        _first, _at, _share4 = None, None, None
        for _n, _run in enumerate(_primase[_k], 1):
            if not _splits:
                break
            _shares = _split_shares(_run.surveys[0].archive)
            _top = max(_shares.get(_s, 0.0) for _s in _splits)
            if _n == 4:
                _share4 = round(_top, 3)
            if _first is None and _top > 0.5:
                _first = _n
                _at = int(_run.surveys[0].snapshot.variations)
        _rows.append({
            "Topological share": _k[0], "Seed": _k[1],
            "Best log-likelihood": round(_best[_k], 1),
            "Compared as": "lowest six" if _k in _lower else "other nine",
            "Distinctive splits": len(_splits),
            "First segment with a majority": _first,
            "Variations at that segment end": _at,
            "Largest share at end of segment 4": _share4})
    primase_founders = pl.DataFrame(_rows)
    _low = primase_founders.filter(pl.col("Compared as") == "lowest six")
    _high = primase_founders.filter(pl.col("Compared as") == "other nine")
    mo.vstack([
        mo.md(f"""
    Of the six lowest primase surveys, {(_low["Distinctive splits"] > 0).sum()}
    carry a distinctive split, and
    {(_low["First segment with a majority"] <= 4).sum()} had one in a majority of
    their elites by the end of segment 4. Of the other nine, compared among
    themselves, {(_high["Distinctive splits"] > 0).sum()} carry a distinctive split.
    """),
        primase_founders,
    ])
    return (Counter,)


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
        mo.md("**Segments of the NCLDV surveys.**"),
        ncldv_segments,
        mo.md("**Replicate surveys of the NCLDV analysis.**"),
        replicate_table(ncldv_curves),
    ])
    return


@app.cell
def analysis_functions():
    import re

    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from matplotlib.lines import Line2D
    from matplotlib.ticker import (FuncFormatter, MaxNLocator,
                                   MultipleLocator)
    from contourpy import contour_generator
    from scipy.ndimage import binary_fill_holes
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

        A continuation past the halt is not a segment, and has no row.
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


    def segment_runs(project):
        """The segments of a survey's project file, in order of their numbers."""
        return sorted((_r for _r in project.runs if _LABEL.match(_r.label)),
                      key=lambda _r: int(_LABEL.match(_r.label).group(3)))


    def continuation_run(project):
        """The continuation of a survey past its halt, or None if it has none."""
        return next((_r for _r in project.runs
                     if _CONTINUATION.match(_r.label)), None)


    def build_curves(projects):
        """One row per checkpoint of every replicate survey, after checking each.

        A survey runs in segments by checkpoint and restart.  The gene is read from
        the record, and the mix, seed and segment from the label; the segment
        becomes a number, so segments sort as numbers.  Each segment's history
        carries the rows of the segment it restarted from, so the last segment
        holds the whole curve.  A continuation past the halt is left out.  The
        continuity of the segments is checked, not assumed: every segment must
        restart from the segment before it, and its history must begin with that
        segment's history.  Two files holding the same gene, mix and seed are
        refused, not merged.
        """
        _surveys, _anchors, _owner = {}, set(), {}
        for _file, _project in projects.items():
            _anchors |= set(_project.framework.charts[0].anchors)
            for _run in _project.runs:
                if _CONTINUATION.match(_run.label):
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
        label text, in which L10 sorts before L9.  A continuation past the halt
        is not a segment, so the archive is the one at the stop.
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


    def _extent_lines(archive):
        """The edge of the filled niches, as Cartesian lines on the chart.

        The niches form a grid in barycentric coordinates.  Holes inside the
        filled region are filled first, so the lines trace its outer edge, and a
        separate island of filled niches gets a line of its own.  The contour of
        the occupancy grid at one half runs along the cell edges between filled
        and empty niches.
        """
        _keys = np.array(list(archive.elites))
        _lo, _hi = _keys.min(axis=0) - 1, _keys.max(axis=0) + 1
        _occupied = np.zeros((_hi[1] - _lo[1] + 1, _hi[0] - _lo[0] + 1))
        _occupied[_keys[:, 1] - _lo[1], _keys[:, 0] - _lo[0]] = 1.0
        _occupied = binary_fill_holes(_occupied).astype(float)
        _i, _j = np.meshgrid(np.arange(_lo[0], _hi[0] + 1),
                             np.arange(_lo[1], _hi[1] + 1))
        _lines = []
        for _line in contour_generator(_i, _j, _occupied).lines(0.5):
            _lam1 = archive.origin + (_line[:, 0] + 0.5) * archive.cell
            _lam2 = archive.origin + (_line[:, 1] + 0.5) * archive.cell
            _lines.append(barycentric_to_cartesian(_lam1, _lam2,
                                                   archive.anchors))
        return _lines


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
                for _x, _y in _extent_lines(_a):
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
        """The parameters of the first survey, which carry the halt rule."""
        return next(iter(projects.values())).runs[0].surveys[0].params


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


    def judge_halt_rules(projects, settings, yardsticks, weights=None):
        """Judge halt settings at the decision each one changes.

        Each survey that halted and was continued past its halt is judged.  The
        rate rule halted it at v_h.  Each setting ``(eps_share, alpha, r_star)``
        of the hypsometric rule is judged in two forms: with the rate rule
        required, and alone.  An ``r_star`` of infinity is the band with no
        gain-ratio condition.  The decision point of a setting is the earlier of
        its first halt and v_h.  The rate rule alone halts at v_h.

        ``yardsticks`` holds ``(eps0_share, alpha0)`` pairs.  Each one judges
        every decision.  A survey had settled at a checkpoint at v when its curve
        near 4v lies within the band (eps0 times the margin, alpha0) of its
        curve at v.  ``weights``, one per quantile level, weight the hypsometric
        rule as :func:`hifuku.halt.evaluate` describes.  They never weight the
        yardstick.

        The result has one row per survey, form, setting and yardstick.  The
        outcome is one of four.  An early halt halts where the survey had not
        settled.  A sound halt halts where it had settled.  A sound continuation
        continues where it had not settled.  An unneeded continuation continues
        where it had settled.  An early halt carries what the survey found by
        4v: new niches above the floor, the gain of the best tree, and the
        shift of the highest peak.  The shift is in steps on the niche grid, a
        diagonal step counting as one, divided by the square root of the niches
        above the floor at v.  An unneeded continuation carries the variations
        from v_h to the first halt of the setting within the continuation.  It
        is null when the setting does not halt there, and for every other
        outcome.  Every row also carries the variations at the setting's first
        halt, null when it does not halt within the continuation, and the
        variations the continuation reached.
        """
        from hifuku.driver import survey_converged
        from hifuku.halt import evaluate, yardstick

        _rows = []
        for _file, _project in projects.items():
            _run = continuation_run(_project)
            if _run is None:
                continue
            _halted = segment_runs(_project)[-1].surveys[0]
            _record = _run.surveys[0]
            _history, _land = _record.history, _record.landscape
            if len(_history) != len(_land):
                raise ValueError(f"{_file}: history and landscape differ in length")
            _v = _history[:, 0]
            _at = np.flatnonzero(_v == _halted.snapshot.variations)
            if not _halted.converged or _at.size != 1:
                raise ValueError(f"{_file}: the continuation does not hold one "
                                 f"checkpoint at the halt")
            _h = int(_at[0])
            _p = _record.params
            _rates = np.array([bool(survey_converged(_c, _r, _p["coverage_eps"],
                                                     _p["precision_eps"]))
                               for _c, _r in _history[:, 3:5]])
            if int(np.flatnonzero(_rates)[0]) != _h:
                raise ValueError(f"{_file}: the rate rule is first met at a "
                                 f"checkpoint other than the halt")
            _table = evaluate(_record, settings, weights).sort("checkpoint")
            _margins = _table["margin"].unique().to_list()
            if len(_margins) != 1:
                raise ValueError(f"{_file}: the margin varies, {_margins}")
            _settled = {_y: yardstick(_record, _record, _y[0] * _margins[0], _y[1])
                        for _y in yardsticks}

            def _found(_i):
                _j = int(np.argmin(np.abs(_v - 4 * _v[_i])))
                return {"new_niches": int(_land[_j, 2] - _land[_i, 2]),
                        "best_gain": float(_land[_j, 1] - _land[_i, 1]),
                        "summit_shift": float(
                            np.max(np.abs(_land[_j, 25:27] - _land[_i, 25:27]))
                            / np.sqrt(_land[_i, 2]))}

            _survey = {"file": _file, "gene": _record.gene, "seed": _record.seed,
                       "topological": round(_p["p_move_spr"] + _p["p_move_nni"], 3),
                       "v_h": float(_v[_h])}

            def _judge(_form, _setting, _halts):
                _first = np.flatnonzero(_halts)
                _f = int(_first[0]) if _first.size else None
                _stops = _f is not None and _f <= _h
                _d = _f if _stops else _h
                for _y in yardsticks:
                    _s = _settled[_y][_d]
                    if _s is None:
                        raise ValueError(f"{_file}: the continuation does not "
                                         f"reach 4v at checkpoint {_d}")
                    _extra = (float(_v[_f] - _v[_h])
                              if not _stops and _s and _f is not None
                              else None)
                    _rows.append({
                        **_survey, "form": _form, "eps_share": _setting[0],
                        "alpha": _setting[1], "r_star": _setting[2],
                        "eps0_share": _y[0], "alpha0": _y[1],
                        "decision_v": float(_v[_d]), "halts": _stops,
                        "settled": bool(_s),
                        "outcome": ("early halt" if _stops and not _s
                                    else "sound halt" if _stops
                                    else "unneeded continuation" if _s
                                    else "sound continuation"),
                        "extra_variations": _extra,
                        "stop_v": None if _f is None else float(_v[_f]),
                        "reach_v": float(_v[-1]),
                        **(_found(_d) if _stops and not _s
                           else {"new_niches": None, "best_gain": None,
                                 "summit_shift": None})})

            _judge("rate rule alone", (np.nan, np.nan, np.nan), _rates)
            for _setting in settings:
                _hyp = (_table.filter(pl.col("eps_share") == _setting[0],
                                      pl.col("alpha") == _setting[1],
                                      pl.col("r_star") == _setting[2])
                        ["halt"].fill_null(False).to_numpy().astype(bool))
                _judge("rate rule and hypsometric rule", _setting, _hyp & _rates)
                _judge("hypsometric rule alone", _setting, _hyp)
        return pl.DataFrame(_rows)


    def halt_rule_summary(judged):
        """Per form, setting and yardstick: the counts a halt rule is judged by.

        Early halts are counted against those of the rate rule alone under the
        same yardstick, and the share removed is null when the rate rule had
        none to remove.  Unneeded continuations are counted against the surveys
        that had settled at the halt.  The extra variations of an unneeded
        continuation are given as a multiple of v_h.  What the early halts hid is
        the largest over them.
        """
        _rate = (judged.filter(pl.col("form") == "rate rule alone")
                 .group_by("eps0_share", "alpha0")
                 .agg((pl.col("outcome") == "early halt").sum()
                      .alias("rate_early"),
                      pl.col("settled").sum().alias("settled_at_halt")))
        return (judged.group_by("form", "eps_share", "alpha", "r_star",
                                "eps0_share", "alpha0")
                .agg(pl.len().alias("Surveys"),
                     (pl.col("outcome") == "early halt").sum()
                     .alias("Early halts"),
                     (pl.col("outcome") == "unneeded continuation").sum()
                     .alias("Unneeded continuations"),
                     (pl.col("extra_variations") / pl.col("v_h")).median()
                     .round(2).alias("Median extra, share of v_h"),
                     ((pl.col("outcome") == "unneeded continuation")
                      & pl.col("extra_variations").is_null()).sum()
                     .alias("Never halts by 4 v_h"),
                     pl.col("new_niches").max().alias("Most niches hidden"),
                     pl.col("best_gain").max().round(2)
                     .alias("Largest best gain hidden"),
                     pl.col("summit_shift").max().round(2)
                     .alias("Largest summit shift hidden"))
                .join(_rate, on=["eps0_share", "alpha0"])
                .with_columns(
                    pl.when(pl.col("rate_early") > 0)
                    .then(1 - pl.col("Early halts") / pl.col("rate_early"))
                    .round(2).alias("Rate-rule early halts removed"),
                    (pl.col("Unneeded continuations")
                     / pl.col("settled_at_halt")).round(2)
                    .alias("Settled surveys continued"))
                .rename({"rate_early": "Rate-rule early halts",
                         "settled_at_halt": "Settled at the halt"})
                .sort("eps0_share", "alpha0", "form", "eps_share", "alpha",
                      "r_star"))


    def lagging_primase(curves):
        """The six primase surveys with the lowest best log-likelihood at the stop.

        Returned as a set of ``(topological share, seed)`` pairs.  This is the
        one definition for every cell that singles these surveys out.  It was
        fixed when the gap between them and the other primase surveys was first
        seen, before any halt rule was judged against them.
        """
        return set(replicate_summary(curves).filter(pl.col("gene") == "primase")
                   .sort("best_logL").head(6).select("topological", "seed")
                   .rows())


    return (
        Line2D,
        alignment_width,
        barycentric_to_cartesian,
        build_curves,
        cell_table,
        continuation_run,
        halt_params,
        halt_rule_summary,
        judge_halt_rules,
        lagging_primase,
        last_archives,
        mix_table,
        np,
        pl,
        plot_best,
        plot_curves,
        plot_extent,
        plot_hypsometry,
        plt,
        read_surveys,
        replay_record,
        replicate_summary,
        replicate_table,
        run_commits,
        segment_runs,
        segment_table,
        share_colors,
    )


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
