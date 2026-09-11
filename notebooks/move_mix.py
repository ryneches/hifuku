import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def intro(mo):
    mo.md(r"""
    # How often should a walk step take each move?

    A survey walks tree space by repeatedly varying an elite it has already
    found.  Each step takes one of four moves: a prune-regraft, a
    nearest-neighbor interchange, a branch slide, or a branch scale.  The first
    two rewrite the topology.  The last two rewrite branch lengths.  How often a
    step takes each is the *move mix*, and it is a survey parameter with a
    default this notebook measures.

    The mix matters because the two kinds of move do different work, and only one
    of them crosses the chart.  A survey's niche side is set to the step one
    nearest-neighbor interchange makes for that gene, so a topological move is
    what carries a walk into a niche it has not occupied.  A branch move changes
    where a tree sits inside its niche and rarely leaves it.  A mix weighted
    toward branch moves therefore spends most of its variations refining, and a
    mix weighted the other way explores but stops improving what it finds.

    This is a sweep on **early-run conditions**.  Every run here is a small
    fraction of the budget a production survey is given, which is deliberate and
    is the limit of what these results support.  A mix that finds niches fastest
    in the first few thousand variations need not be the mix that finds the most
    by the end: the rate at which a survey reaches new niches decays as it runs,
    and two mixes whose early rates differ may converge or cross.  Nothing here
    speaks to that.  A separate sweep on late-run conditions is designed from
    what this one shows, and is the one that settles a production default.

    Read the result as *which mixes explore fastest from a standing start*, which
    is the question this design can answer.

    ## Design

    We vary two factors : the share of steps that take a topological move, and how
    that share divides between the prune-regraft and the interchange. Prune-regraft
    and the interchange are both topological but move a tree very differently. An
    interchange tends to move by about one niche, while a prune-regraft can move
    across the chart.

    The branch scale is held fixed rather than swept.  It is a small share of
    steps and it is the move that keeps a tree's branch lengths in proportion as
    its topology changes, so a mix without it loses likelihood quickly.

    Every point is repeated across seeds, because a single survey is a single
    draw from a stochastic search and the differences between neighboring mixes
    are not always larger than the differences between seeds.
    """)
    return


@app.cell
def imports():
    import marimo as mo
    import importlib.util
    import json
    from pathlib import Path

    import numpy as np
    import polars as pl
    import matplotlib.pyplot as plt

    from hifuku import alignment as alignment_mod
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import resonant_cell
    from hifuku.archive import locate_tree
    from hifuku.taxa import TaxonTable

    plt.rcParams["figure.dpi"] = 130

    # use Lato (matches the poster) for every figure in this notebook
    from matplotlib import font_manager as _fm
    for _fp in _fm.findSystemFonts():
        if "lato-" in _fp.rsplit("/", 1)[-1].lower():
            try:
                _fm.fontManager.addfont(_fp)
            except Exception:
                pass
    plt.rcParams["font.family"] = "Lato"

    return (
        Path,
        TaxonTable,
        alignment_mod,
        importlib,
        json,
        load_alignment,
        locate_tree,
        mo,
        np,
        pl,
        plt,
        resonant_cell,
    )


@app.cell
def design(importlib, mo):
    # The grid is defined by the script that runs the sweep and imported here, so
    # there is one definition of the design and this notebook cannot describe a
    # sweep that was not the one run.
    _spec = importlib.util.spec_from_file_location(
        "move_mix_sweep", "scripts/move_mix_sweep.py")
    sweep_script = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sweep_script)

    GRID = sweep_script.GRID
    SEEDS = sweep_script.SEEDS
    N_ITERS = sweep_script.N_ITERS
    TOPOLOGICAL = sweep_script.TOPOLOGICAL
    SPR_PART = sweep_script.SPR_PART
    P_SCALE = sweep_script.P_SCALE
    BASELINE = sweep_script.BASELINE

    _grid_rows = "\n".join(
        f"| {t:.2f} | {s:.3f} | {m['p_move_spr']:.3f} | {m['p_move_nni']:.3f} "
        f"| {m['p_move_slide']:.3f} | {m['p_move_scale']:.3f} |"
        for t, s, m in GRID)

    mo.md(f"""
    ## Design

    Two factors.  **Topological** is the part of steps taking a move that rewrites
    the topology.  **SPR part** is how much of that goes to the prune-regraft, the
    interchange taking the rest.  Both are topological and both move a tree, but an
    interchange moves it about one niche and a prune-regraft can move it across the
    chart, so a design that varied them together could not tell their effects apart.

    The branch scale is held at {P_SCALE}.  It is the move that keeps a tree's
    branch lengths in proportion as its topology changes, and a mix without it loses
    likelihood quickly.

    {len(TOPOLOGICAL)} topological levels by {len(SPR_PART)} splits is {len(GRID)}
    mixes, each run at {len(SEEDS)} seeds over {N_ITERS:,} variations.  Every point
    is repeated across seeds because a single survey is a single draw from a
    stochastic search, and neighboring mixes can differ by less than two seeds of
    the same mix do.

    The first point is the shipped default, `{BASELINE['p_move_spr']} /
    {BASELINE['p_move_nni']} / {BASELINE['p_move_slide']} /
    {BASELINE['p_move_scale']}`, so the baseline sits inside the grid rather than
    beside it.

    | topological | SPR part | SPR | NNI | slide | scale |
    |---|---|---|---|---|---|
    {_grid_rows}
    """)

    return GRID, N_ITERS, SPR_PART, TOPOLOGICAL, sweep_script


@app.cell
def dataset(Path, mo, sweep_script):
    # Both the paths and the run come from the sweep script, so the notebook reads
    # exactly the configuration the sweep was measured through.
    DATA_DIR = sweep_script.DATA_DIR
    OUT_DIR = sweep_script.OUT_DIR
    survey_run = sweep_script.prepare(device="cuda")

    mo.md(f"""
    ## The data

    The alignments are the archaeal marker genes of GTDB release 202, from
    [data.gtdb.ecogenomic.org](https://data.gtdb.ecogenomic.org/releases/release202/202.0/).
    They are not committed to this repository.  Fetch and stage them with

    ```
    scripts/fetch_gtdb_archaea.sh
    ```

    which downloads all 122 archaeal markers over the species representative
    genomes, plus the marker information table and the taxonomy, and stages the
    subset used here under `{DATA_DIR.relative_to(Path.cwd())}`.  Build the project
    file it surveys into with `scripts/survey_gtdb_rnapol.sh`.

    The subset is the RNA polymerase set: every marker whose description in GTDB's
    own `ar122_marker_info_r202.tsv` names an RNA polymerase.  That is nine of the
    122, and the fetch script applies the rule rather than carrying the list.  They
    are the subunits of one enzyme, which is what makes them worth surveying
    together: a chart anchored by three of them is a coordinate system the other six
    are read against, so disagreement between them is disagreement about one shared
    history rather than between unrelated genes.

    | marker | GTDB name | description |
    |---|---|---|
    | TIGR02390 | RNA_pol_rpoA1 | DNA-directed RNA polymerase subunit A' |
    | TIGR03670 | rpoB_arch | DNA-directed RNA polymerase subunit B |
    | TIGR02389 | RNA_pol_rpoA2 | DNA-directed RNA polymerase, subunit A'' |
    | TIGR00448 | rpoE | DNA-directed RNA polymerase |
    | PF03874 | RNA_pol_Rpb4 | RNA polymerase Rpb4 |
    | PF01000 | RNA_pol_A_bac | RNA polymerase Rpb3/RpoA insert domain |
    | PF13656 | RNA_pol_L_2 | RNA polymerase Rpb3/Rpb11 dimerisation domain |
    | PF01191 | RNA_pol_Rpb5_C | RNA polymerase Rpb5, C-terminal domain |
    | PF01194 | RNA_pol_N | RNA polymerases N / 8 kDa subunit |
    """)

    return DATA_DIR, OUT_DIR, survey_run


@app.cell
def markers(
    DATA_DIR,
    TaxonTable,
    alignment_mod,
    load_alignment,
    mo,
    np,
    resonant_cell,
    survey_run,
):
    # GTDB aligns every marker over the same representative genomes, so a marker a
    # genome does not carry is an all-gap row rather than an absent one.  All nine
    # files hold the same number of rows, and the taxa a tree is built over are the
    # rows carrying at least one residue.  A column with no residue in any row is
    # likewise not a site.  The two counts are independent: a row with no residues
    # contributes to no column, so dropping empty rows cannot empty a column.
    def residue_mask(alignment):
        """True where a taxon carries an unambiguous residue at a pattern.

        The rule is the one ``hifuku.nj.taxon_occupancy`` applies, so a taxon
        counted present here is a taxon a distance can be estimated from.
        """
        if alignment.seq_type == "DNA":
            return np.isin(alignment.patterns, list(alignment_mod._DNA_UNAMBIG))
        return alignment.patterns < alignment_mod._AA_AMBIG_CODE


    MARKERS = []
    for _task in survey_run.tasks:
        _aln = load_alignment(f"{DATA_DIR}/{_task.gene}.faa", TaxonTable())
        _res = residue_mask(_aln)
        _ctx = survey_run.context(_task)
        MARKERS.append(dict(
            gene=_task.gene,
            rows=int(_aln.patterns.shape[0]),
            taxa=int(_res.any(axis=1).sum()),
            columns=int(_aln.weights.sum()),
            real_columns=int(_aln.weights[_res.any(axis=0)].sum()),
            patterns=int(_aln.patterns.shape[1]),
            cell=float(resonant_cell(_ctx.triangle, _ctx.start_trees[0],
                                     _ctx.taxon_table)),
        ))

    MARKERS.sort(key=lambda m: -m["columns"])

    _n_rows = MARKERS[0]["rows"]
    _min_taxa = min(m["taxa"] for m in MARKERS)
    _max_taxa = max(m["taxa"] for m in MARKERS)
    _empty_cols = [m for m in MARKERS if m["real_columns"] < m["columns"]]
    _table = "\n".join(
        f"| {m['gene']} | {m['rows']} | {m['taxa']} | {m['columns']} | "
        f"{m['real_columns']} | {m['patterns']} | {m['cell']:.3e} |"
        for m in MARKERS)

    mo.md(f"""
    ## The markers

    Every file holds {_n_rows} rows, one per representative genome, so a row count
    says nothing about a marker.  **Taxa** counts the rows carrying a residue, which
    is what the tree is built over.  It runs from {_min_taxa} to {_max_taxa}, so
    between {_n_rows - _max_taxa} and {_n_rows - _min_taxa} genomes are missing a
    given marker.

    **Columns** is the aligned width and **real columns** drops any column with no
    residue in any row: {"none of the nine has an empty column" if not _empty_cols
    else f"{len(_empty_cols)} of the nine carry empty columns"}.  **Patterns**
    counts distinct site patterns, which is what one Felsenstein pass walks and so
    what a variation costs.

    The **niche side** is per gene, because it is the step one interchange makes for
    that gene and falls as the taxon count rises.  All nine ride one chart and share
    one extent, so the side alone sets how fine each grid is.

    | marker | rows | taxa | columns | real columns | patterns | niche side |
    |---|---|---|---|---|---|---|
    {_table}
    """)

    return (MARKERS,)


@app.cell
def sweep_status(OUT_DIR, Path, json, mo, survey_run, sweep_script):
    WORK, TODO = sweep_script.plan(survey_run)
    RECORDS = [json.loads(_p.read_text())
               for _p in sorted(Path(OUT_DIR).glob("*__t*__p*__s*.json"))]

    mo.md(f"""
    ## Running the sweep

    The sweep is a separate script, because it is hours long: a cell running it
    would hold the kernel, and would re-enter on any edit above.

    ```
    scripts/move_mix_sweep.py              # everything still missing
    scripts/move_mix_sweep.py --dry-run    # say what is left, run nothing
    scripts/move_mix_sweep.py --gene PF01194
    ```

    It writes one file per run under `{OUT_DIR.relative_to(Path.cwd())}` and skips
    what is already there, so it resumes after an interrupt and re-entering it costs
    nothing.  Everything below reads those files.

    **{len(RECORDS):,} of {len(WORK):,} runs recorded, {len(TODO):,} remaining.**
    """)

    return (RECORDS,)


@app.cell
def results(GRID, N_ITERS, RECORDS, SPR_PART, TOPOLOGICAL, mo, np, pl):
    # One row per survey.  Elites are counted at a fixed budget, so a mix that finds
    # more of them found more per variation, and the wall time is carried beside
    # them to show that no mix bought its niches with extra work.
    RUNS = pl.DataFrame([{
        "gene": r["gene"],
        "topological": r["topological"],
        "spr_part": r["spr_part"],
        "seed": r["seed"],
        "elites": r["n_filled"],
        "best_logL": r["best_logL"],
        "wall_s": r["wall_seconds"],
        "walkers": r["n_walkers"],
        "spr": r["mix"]["p_move_spr"],
        "nni": r["mix"]["p_move_nni"],
        "slide": r["mix"]["p_move_slide"],
    } for r in RECORDS]).sort("gene", "topological", "spr_part", "seed")

    # A gene's elite count depends on the gene as much as on the mix, and its
    # log-likelihood is a number of its own size entirely, so both are read against
    # the same gene under the baseline mix before genes are pooled.  The baseline is
    # the shipped default, which is the grid's first point.
    _base = (RUNS.filter((pl.col("topological") == TOPOLOGICAL[0])
                         & (pl.col("spr_part") == SPR_PART[0]))
             .group_by("gene")
             .agg(pl.col("elites").mean().alias("base_elites"),
                  pl.col("best_logL").mean().alias("base_logL")))

    BY_MIX = (RUNS.group_by("gene", "topological", "spr_part")
              .agg(pl.col("elites").mean().alias("elites"),
                   pl.col("elites").std().alias("elites_sd"),
                   pl.col("best_logL").mean().alias("best_logL"),
                   pl.col("wall_s").mean().alias("wall_s"),
                   pl.col("spr").first(), pl.col("nni").first(),
                   pl.col("slide").first(),
                   pl.len().alias("n_seeds"))
              .join(_base, on="gene")
              .with_columns(
                  (pl.col("elites") / pl.col("base_elites")).alias("relative"),
                  (pl.col("elites_sd") / pl.col("base_elites")).alias("relative_sd"),
                  (pl.col("best_logL") - pl.col("base_logL")).alias("d_logL"))
              .sort("gene", "topological", "spr_part"))

    # The seed spread is what any claim about neighboring mixes has to clear.
    SEED_SPREAD = float((BY_MIX["elites_sd"] / BY_MIX["elites"]).mean())

    # The curve behind every run: niches occupied against variations made.  One row
    # per checkpoint, so a run is a group rather than a single number.  Every run of
    # a gene shares a checkpoint grid, because the cadence follows the walker count
    # and that is fitted per gene, so curves average across replicates directly.
    CURVES = pl.DataFrame([
        {"gene": r["gene"], "topological": r["topological"],
         "spr_part": r["spr_part"], "seed": r["seed"],
         "variations": int(v), "elites": int(n)}
        for r in RECORDS
        for v, n, *_ in r["history"] if v > 0
    ]).sort("gene", "topological", "spr_part", "seed", "variations")

    # Each curve is described by a power law, fitted in logarithms and written
    # against a reference budget:  n = height * (V / N_ITERS) ** b.
    #
    # The reference matters.  Writing it as n = a * V**b instead makes the
    # coefficient the value at a single variation, which is three orders of
    # magnitude outside the data, so a small change in the exponent swings it
    # wildly: the same nine markers gave coefficient ratios from 0.90 to 4.40 that
    # way, against 1.52 to 1.71 here, and the spread was entirely the parameters
    # trading against each other.  Centring on a budget inside the measured range
    # makes the height the predicted niche count at that budget, which is a quantity
    # rather than an artifact.
    #
    # The first checkpoint is dropped.  The archive is seeded before any variation
    # is made, so the first reading carries that head start and sits above the curve
    # the rest of the run follows.  Keeping it drops the median R^2 from 0.98 to
    # 0.89.
    def power_law(variations, elites, reference=None):
        """Exponent, height at the reference budget, and R^2."""
        reference = N_ITERS if reference is None else reference
        lx = np.log(variations[1:]) - np.log(reference)
        ly = np.log(elites[1:])
        b, log_height = np.polyfit(lx, ly, 1)
        resid = ly - (log_height + b * lx)
        r2 = 1.0 - resid.var() / ly.var()
        return b, float(np.exp(log_height)), float(r2)


    FITS = pl.DataFrame([
        dict(zip(("gene", "topological", "spr_part", "seed",
                  "exponent", "height", "r2"),
                 (g, t, p, s) + power_law(
                     _c["variations"].to_numpy(), _c["elites"].to_numpy())))
        for (g, t, p, s), _c in
        CURVES.sort("variations").group_by("gene", "topological", "spr_part",
                                           "seed", maintain_order=True)
    ])

    mo.md(f"""
    ## Results

    {RUNS.height:,} surveys: {RUNS["seed"].n_unique()} seeds at each of
    {len(GRID)} mixes for each of {RUNS["gene"].n_unique()} markers,
    {RUNS["wall_s"].sum() / 3600:.1f} hours of device time in total.

    Two responses are read.  **Coverage** is the elite count at a fixed budget, so a
    mix that finds more found more per variation.  **Likelihood** is the best tree
    found, in nats above the baseline.  Both are taken relative to the same gene
    under the baseline mix, because a gene's elite count and its log-likelihood are
    both quantities of its own size.

    Repeating a mix at a different seed moves its elite count by
    {100 * SEED_SPREAD:.1f}% on average.  That is the floor: two mixes closer than
    that are not distinguishable here, however their means order.
    """)

    return CURVES, FITS


@app.cell
def summary(FITS, MARKERS, N_ITERS, SPR_PART, TOPOLOGICAL, mo, pl):
    # Per biological replicate.  The two factors act on different parameters of the
    # same curve, so the table reports the slope against the factor that moves it
    # and the height against the factor that moves that.
    _by_spr = (FITS.group_by("gene", "spr_part")
               .agg(pl.col("exponent").mean()).sort("gene", "spr_part"))
    _height = (FITS.filter(pl.col("spr_part") == min(SPR_PART))
               .group_by("gene", "topological").agg(pl.col("height").mean()))
    _lo = _height.filter(pl.col("topological") == min(TOPOLOGICAL)) \
        .select("gene", pl.col("height").alias("h_default"))
    _hi = _height.filter(pl.col("topological") == max(TOPOLOGICAL)) \
        .select("gene", pl.col("height").alias("h_best"))

    PER_MARKER = (
        pl.DataFrame({"gene": [m["gene"] for m in MARKERS],
                      "taxa": [m["taxa"] for m in MARKERS],
                      "columns": [m["columns"] for m in MARKERS]})
        .join(_by_spr.pivot("spr_part", index="gene", values="exponent"), on="gene")
        .join(_lo, on="gene").join(_hi, on="gene")
        .join(FITS.group_by("gene").agg(pl.col("r2").mean()), on="gene")
        .with_columns((pl.col("h_best") / pl.col("h_default")).alias("ratio"))
        .select(
            "gene", "taxa", "columns",
            *[pl.col(str(p)).round(3).alias(f"b at {p}") for p in SPR_PART],
            pl.col("h_default").round(0).alias("niches, default"),
            pl.col("h_best").round(0).alias("niches, most topological"),
            pl.col("ratio").round(2),
            pl.col("r2").round(3).alias("R²"),
        ))

    _b = FITS.group_by("spr_part").agg(pl.col("exponent").mean().round(2))
    _b_lo = _b.filter(pl.col("spr_part") == min(SPR_PART))["exponent"][0]
    _b_hi = _b.filter(pl.col("spr_part") == max(SPR_PART))["exponent"][0]
    _ratios = PER_MARKER["ratio"]

    mo.vstack([mo.md(f"""
    ### Per marker

    Fitting each curve as `n = height · (V / {N_ITERS:,})^b` separates what the two
    factors do.

    **The prune-regraft part sets the exponent.**  Averaged over the nine markers, b
    falls from {_b_lo} to {_b_hi} as the prune-regraft part rises, while moving the
    topological part across its whole range moves b by less than the technical
    replicates do.

    **The topological part sets the height.**  It multiplies the niche count at a
    given budget by between {_ratios.min():.2f} and {_ratios.max():.2f}, and the
    nine markers agree closely on that figure.

    The two behave differently as a budget grows, which is why the distinction is
    worth more than a count of niches.  A height advantage is a fixed multiplier.  A
    slope difference compounds: an interchange-heavy mix does not only start ahead,
    it keeps pulling away, while a prune-regraft-heavy one falls further behind the
    longer it runs.

    Each marker keeps its own exponent under every mix, and the markers differ from
    each other by more than any treatment moves any one of them.  The exponent is a
    property of the marker's landscape.  The mix decides where along that landscape
    a survey of a given length has reached.

    Fits use every checkpoint but the first, mean R² {PER_MARKER["R²"].mean():.3f}.
    """), PER_MARKER])

    return


@app.cell
def predictors(
    FITS,
    MARKERS,
    N_ITERS,
    SPR_PART,
    TOPOLOGICAL,
    locate_tree,
    mo,
    np,
    pl,
    plt,
    survey_run,
):
    # Where each marker sits on the chart, beside what its alignment looks like.
    # The anchors define the chart, so each sits exactly at a vertex, at no distance
    # from itself and with no residual off the plane.  That is not a measurement of
    # them, it is what being an anchor means, and it is the thing to keep in view
    # below.
    GEOMETRY = pl.DataFrame([
        dict(gene=_t.gene,
             d_mean=float(np.mean([survey_run.context(_t).triangle.metric(
                 survey_run.context(_t).start_trees[0], _a)[0]
                 for _a in survey_run.context(_t).anchors])),
             residual=float(locate_tree(survey_run.context(_t).start_trees[0],
                                        survey_run.context(_t).taxon_table,
                                        survey_run.context(_t).triangle)[2]))
        for _t in survey_run.tasks
    ]).with_columns((pl.col("d_mean") < 0.5).alias("anchors_the_chart"))

    PROPS = (pl.DataFrame([{k: m[k] for k in ("gene", "taxa", "columns")}
                           for m in MARKERS])
             .join(GEOMETRY, on="gene"))

    _hi = FITS.filter((pl.col("spr_part") == min(SPR_PART))
                      & (pl.col("topological") == max(TOPOLOGICAL)))
    _lo = FITS.filter((pl.col("spr_part") == min(SPR_PART))
                      & (pl.col("topological") == min(TOPOLOGICAL)))
    RESPONSE = (_lo.select("gene", "seed", pl.col("height").alias("lo"))
                .join(_hi.select("gene", "seed", pl.col("height").alias("hi")),
                      on=["gene", "seed"])
                .with_columns((pl.col("hi") / pl.col("lo")).alias("ratio")))


    def _spread(frame, column):
        return frame.group_by("gene").agg(pl.col(column).mean().alias("mean"),
                                          pl.col(column).std().alias("sd"))


    def _corr(x, y):
        return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


    _rows = [("exponent b",
              _spread(FITS.filter(pl.col("spr_part") == min(SPR_PART)), "exponent")),
             (f"height at {N_ITERS // 1000}k", _spread(_hi, "height")),
             ("height ratio", _spread(RESPONSE, "ratio"))]
    _cols = [("taxa", "taxa", False), ("columns", "alignment columns", True),
             ("d_mean", "mean distance to anchors", False),
             ("residual", "residual off the chart plane", False)]

    _fig, _axes = plt.subplots(len(_rows), len(_cols), figsize=(11.2, 7.4))
    _within = {}
    for _i, (_ylabel, _stat) in enumerate(_rows):
        _d = PROPS.join(_stat, on="gene")
        _riders = _d.filter(~pl.col("anchors_the_chart"))
        for _j, (_col, _xlabel, _logx) in enumerate(_cols):
            _ax = _axes[_i, _j]
            for _sub, _marker, _face in ((_d.filter(pl.col("anchors_the_chart")), "s", "none"),
                                         (_riders, "o", "#3b528b")):
                _ax.errorbar(_sub[_col].to_numpy().astype(float),
                             _sub["mean"].to_numpy(), yerr=_sub["sd"].to_numpy(),
                             fmt=_marker, ms=5, lw=0, elinewidth=1, capsize=2,
                             color="#3b528b", markerfacecolor=_face)
            _x = _d[_col].to_numpy().astype(float)
            _xs = np.log(_x) if _logx else _x
            _all = _corr(_xs, _d["mean"])
            _rx = _riders[_col].to_numpy().astype(float)
            _ronly = _corr(np.log(_rx) if _logx else _rx, _riders["mean"])
            _within[(_ylabel, _col)] = (_all, _ronly)
            _ax.set_title(f"r = {_all:+.2f}   riders {_ronly:+.2f}", fontsize=7.5,
                          color="0.35", loc="right")
            if _logx:
                _ax.set_xscale("log")
            if _i == len(_rows) - 1:
                _ax.set_xlabel(_xlabel, fontsize=8)
            if _j == 0:
                _ax.set_ylabel(_ylabel, fontsize=9)
            for _side in ("top", "right"):
                _ax.spines[_side].set_visible(False)
            _ax.grid(color="0.93", lw=0.5)
            _ax.set_axisbelow(True)
            _ax.tick_params(labelsize=7)

    _fig.suptitle("Curve parameters against alignment and chart properties. "
                  "Open squares anchor the chart, filled circles ride it.",
                  fontsize=10)
    _fig.tight_layout()

    _conf = {p: _corr(PROPS["anchors_the_chart"].cast(pl.Float64),
                      np.log(PROPS[p].to_numpy().astype(float)) if p == "columns"
                      else PROPS[p].to_numpy().astype(float))
             for p in ("columns", "d_mean", "residual", "taxa")}
    _h = PROPS.join(_spread(_hi, "height"), on="gene")

    mo.vstack([mo.md(f"""
    ### Can the outcome be predicted from the alignment or the chart?

    No, and the reason is worth more than a fit would have been.

    Every predictor that looks like it works is measuring the same thing: whether a
    marker anchors the chart.  The three anchors are the three longest alignments,
    because the chart was built by anchoring on the widest subunits, and an anchor
    sits at a vertex by construction, at no distance from itself and with no
    residual.  So across the nine markers, alignment length correlates with anchor
    status at r = {_conf["columns"]:+.2f}, mean anchor distance at
    {_conf["d_mean"]:+.2f}, and the residual at {_conf["residual"]:+.2f}.  Those are
    not four predictors.  They are one three-against-six split wearing four labels.

    The split is real: anchors reach a height of
    {_h.filter(pl.col("anchors_the_chart"))["mean"].mean():.0f} against
    {_h.filter(~pl.col("anchors_the_chart"))["mean"].mean():.0f} for riders.  A
    marker charted against itself has nowhere to be but the plane, and one charted
    against three others does.

    **Within the six riders alone, every relationship disappears.**  The second
    figure on each panel is that correlation, and none exceeds
    {max(abs(v[1]) for v in _within.values()):.2f} in absolute value.  Taxon count,
    alignment length, anchor distance and residual all stop predicting anything once
    the anchors are out of the sample.

    So the marker-to-marker term in the exponent, which runs from
    {_rows[0][1]["mean"].min():.2f} to {_rows[0][1]["mean"].max():.2f} and is far
    larger than the technical replicates, remains unexplained.  Separating these
    predictors needs a design that breaks the confound: a chart anchored on markers
    that are not the longest, or several charts with different anchors, so that
    length and anchor status vary independently.  Nine markers on one chart cannot
    do it.

    The one thing that does generalize is the part that needs no model.  The mix
    multiplies the niche count by about
    {RESPONSE.group_by("gene").agg(pl.col("ratio").mean())["ratio"].mean():.2f}
    whatever the marker, anchor or rider, wide or narrow.
    """), _fig])

    return


@app.cell
def step_sizes(OUT_DIR, Path, json, mo, np, pl):
    # Measured by scripts/move_step_sizes.py, which applies moves to each marker's
    # seed tree and reads where the chart puts the result.  Kept beside the sweep
    # because it takes minutes rather than seconds.
    _steps_file = Path(OUT_DIR) / "step_sizes.json"
    STEP_SIZES = pl.DataFrame([
        {"gene": _r["gene"], "cell": _r["cell"],
         "overlap": _r["overlap_best"], "residual": _r["residual"],
         "nni_step": _r["nni"]["step_median"], "nni_blind": _r["nni"]["insensitive"],
         "nni_effective": _r["nni"]["effective"],
         "spr_step": _r["spr"]["step_median"], "spr_blind": _r["spr"]["insensitive"]}
        for _r in json.loads(_steps_file.read_text())
    ]) if _steps_file.exists() else pl.DataFrame()

    STEP_TABLE = STEP_SIZES.select(
        "gene",
        pl.col("overlap").round(3).alias("best taxon overlap"),
        pl.col("nni_step").round(2).alias("NNI step, cells"),
        pl.col("nni_blind").round(2).alias("NNI blind"),
        pl.col("nni_effective").round(2).alias("NNI effective"),
        pl.col("spr_step").round(1).alias("SPR step, cells"),
        pl.col("spr_blind").round(2).alias("SPR blind"),
    ) if STEP_SIZES.height else STEP_SIZES

    _blind = STEP_SIZES["nni_blind"] if STEP_SIZES.height else None
    _r_overlap = (float(np.corrcoef(STEP_SIZES["overlap"].to_numpy(),
                                    1 - STEP_SIZES["nni_blind"].to_numpy())[0, 1])
                  if STEP_SIZES.height else float("nan"))

    mo.vstack([mo.md(f"""
    ## How far does one move go?

    The niche side is set so that one nearest-neighbor interchange covers about one
    cell.  Measuring it directly, by applying moves to each marker's seed tree and
    reading where the chart puts the result, says how well that holds and turns up
    two design problems.

    **The interchange step is about right.**  When a move registers at all it
    carries the tree {STEP_SIZES["nni_step"].min():.2f} to
    {STEP_SIZES["nni_step"].max():.2f} cells, against the one it is set to.  That is
    the derivation working.

    **A fraction of moves the metric cannot see.**  Between
    {100 * _blind.min():.0f}% and {100 * _blind.max():.0f}% of interchanges leave a
    marker's chart position exactly where it was.  The metric compares two trees
    over the taxa they share, so an interchange acting on a split that vanishes
    under that restriction changes no distance at all.  The tree changes.  The chart
    does not move.

    That fraction is set by taxon overlap, at r = {_r_overlap:+.2f} against the
    share of taxa a marker holds in common with its nearest anchor.  The three
    markers that anchor the chart are compared against themselves, overlap exactly
    one, and never make a move the metric misses.  The six that ride it overlap
    {STEP_SIZES.filter(pl.col("overlap") < 1)["overlap"].min():.2f} to
    {STEP_SIZES.filter(pl.col("overlap") < 1)["overlap"].max():.2f} and miss a
    quarter to two fifths of theirs.

    ### Two design problems

    **A niche holds one tree.  Its coordinates hold a fiber.**  A distance reads only
    the splits two trees share and the lengths on them, so two trees land on the same
    point when those agree against all three anchors, however they differ elsewhere.
    Sharing a taxon set is necessary for the comparison to be defined and is not
    sufficient: two trees over the same taxa separate as soon as a shared split or
    one of its lengths differs.

    The map from tree to coordinates is therefore many-to-one.  One family sitting
    over a single point is the placements of the taxa an anchor does not carry, when
    the placement leaves the paths between shared taxa alone: `2**k` times a rising
    factorial in the shared count.  The blind interchanges above are moves along that
    family, which is why they change the tree and not its position.

    No cell width separates a fiber, because the metric does not measure the
    direction it runs along, so this is not a resolution a finer grid would recover.
    What it costs is that a coverage count counts occupied coordinates rather than
    distinct trees, and that a move along a fiber can improve the elite without
    filling a niche, so it shows in the precision rate and not the coverage rate.
    The log-likelihood does read every taxon, so the one tree a niche keeps is the
    best member of its fiber that the survey has found.

    **The step-length derivation is incomplete.**  It covers the interchange and
    argues the branch moves are far smaller, which the measurement supports.  It
    never covers the prune-regraft, and that move carries a tree
    {STEP_SIZES["spr_step"].min():.1f} to {STEP_SIZES["spr_step"].max():.1f} cells,
    three to thirty-six times the quantum the cell is set to.  The derivation's own
    step 3 names that regime, where a move crosses many cells at once and
    neighboring cells hold uncorrelated trees, and the shipped mix spends a tenth of
    its steps there.  It is also the factor that halves the discovery exponent as
    the prune-regraft part rises, which makes it the largest single effect in this
    sweep and the one furthest outside what was derived.
    """), STEP_TABLE])

    return


@app.cell
def chart(CURVES, MARKERS, N_ITERS, SPR_PART, TOPOLOGICAL, mo, np, pl, plt):
    # One panel per biological replicate, five technical replicates behind each line.
    # Both axes are logarithmic, so a mix that changed only the height of the curve
    # would show as a parallel shift and one that changed its shape would not.
    _order = [m["gene"] for m in MARKERS]
    _fig, _axes = plt.subplots(3, 3, figsize=(9.6, 8.2), sharex=True)
    _colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(TOPOLOGICAL)))

    for _ax, _gene in zip(_axes.ravel(), _order):
        for _i, _t in enumerate(TOPOLOGICAL):
            _sel = CURVES.filter((pl.col("gene") == _gene)
                                 & (pl.col("topological") == _t)
                                 & (pl.col("spr_part") == min(SPR_PART)))
            _stat = (_sel.group_by("variations")
                     .agg(pl.col("elites").mean().alias("mean"),
                          pl.col("elites").min().alias("lo"),
                          pl.col("elites").max().alias("hi"))
                     .sort("variations"))
            _x = _stat["variations"].to_numpy()
            _ax.fill_between(_x, _stat["lo"].to_numpy(), _stat["hi"].to_numpy(),
                             color=_colors[_i], alpha=0.18, lw=0)
            _ax.plot(_x, _stat["mean"].to_numpy(), lw=1.5, color=_colors[_i],
                     label=f"{_t:.2f}")
        _ax.set_xscale("log")
        _ax.set_yscale("log")
        _ax.set_title(_gene, fontsize=9)
        for _side in ("top", "right"):
            _ax.spines[_side].set_visible(False)
        _ax.grid(which="both", color="0.92", lw=0.5)
        _ax.set_axisbelow(True)

    for _ax in _axes[-1]:
        _ax.set_xlabel("variations")
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("niches occupied")
    _axes[0, 0].legend(title="topological", fontsize=7, title_fontsize=7,
                       frameon=False, loc="lower right")
    _fig.suptitle("Saturation curves by marker. Band spans the five technical "
                  f"replicates; prune-regraft part held at {min(SPR_PART)}",
                  fontsize=10)
    _fig.tight_layout()

    mo.vstack([mo.md(f"""
    ### The curves

    Nine biological replicates, five technical replicates a line, on logarithmic
    axes.  The prune-regraft part is held at {min(SPR_PART)}, so the only factor
    varying here is the topological part, and it moves a curve up the page without
    changing its slope.  A straight line on these axes is a power law, and a
    parallel shift is a change in its coefficient alone.

    The other factor does the opposite.  Raising the prune-regraft part flattens
    these lines rather than lowering them, which the table below reports and this
    figure deliberately holds still.

    Each marker has a slope of its own, and it differs between markers by more than
    any treatment moves it within one.

    The curves bend upward near the left rather than flattening, which is the
    archive's seeded head start washing out over the first checkpoint.  After that
    they are straight, and none of these markers has begun to saturate at
    {N_ITERS:,} variations.  That is what makes this the early regime, and it is why
    these results cannot be read as a production default.
    """), _fig])

    return


if __name__ == "__main__":
    app.run()
