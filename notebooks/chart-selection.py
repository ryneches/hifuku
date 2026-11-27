import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Chart selection

    A survey needs a chart: three anchor trees whose pairwise distances place a
    plane through tree space.  With ten marker genes there are 120 candidate
    triples, and the survey runs on a handful of them.  This notebook is a worked
    example of how that handful is chosen, using `hifuku.charts` directly so each
    step is visible.

    `hifuku charts` does the same thing from the command line and writes the
    chosen charts to a framework file and the genes on each to a batch file.  The value of doing it here is the intermediate table: every
    candidate triple, scored, before a policy reduces it to a set.

    The choice answers two questions in order.  Which charts, taken together, keep
    the geometry of the whole anchor set?  And then, for each gene, which of the
    chosen charts places it best?  The first is a property of the anchors alone.
    The second reads a gene against a chart.
    """)
    return


@app.cell
def imports():
    import marimo as mo
    import itertools
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt

    from hifuku.alignment import load_alignment
    from hifuku.charts import ChartTable, assign_genes, chart_table
    from hifuku.metric import BranchScoreMetric
    from hifuku.nj import nj_tree
    from hifuku.params import SelectionParams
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
        BranchScoreMetric,
        Path,
        SelectionParams,
        TaxonTable,
        assign_genes,
        chart_table,
        load_alignment,
        mo,
        nj_tree,
        np,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## The pool

    The ten marker alignments cover overlapping but unequal sets of taxa.  A chart
    places trees by the distances between them, and a distance needs a common leaf
    set, so the first step restricts every alignment to the taxa all ten share and
    writes the result to `notebooks/data/ncldv_markers/core`.  The other two
    notebooks read that directory, so this cell is the step that makes them
    comparable.

    Each restricted alignment then gets a neighbor-joining tree.  Those ten trees
    are the pool: every candidate chart is three of them.
    """)
    return


@app.cell
def prepare_pool(BranchScoreMetric, TaxonTable, load_alignment, mo, nj_tree):
    # Restrict every alignment to the taxa all of them share, so the pool lives on
    # one leaf set and its pairwise distances are defined.
    # Relative to this notebook, so the cell reads the same files whatever the
    # working directory of the kernel.
    nc_dir = mo.notebook_dir() / "data" / "ncldv_markers"
    nc_markers = sorted(p.stem for p in nc_dir.glob("*.faa"))

    def _read_faa(path):
        seqs, name = {}, None
        for line in open(path):
            line = line.rstrip("\n")
            if line.startswith(">"):
                name = line[1:].strip(); seqs[name] = []
            elif name:
                seqs[name].append(line)
        return {k: "".join(v) for k, v in seqs.items()}

    nc_fa = {m: _read_faa(nc_dir / f"{m}.faa") for m in nc_markers}
    nc_common = sorted(set.intersection(*(set(s) for s in nc_fa.values())))

    nc_core = nc_dir / "core"; nc_core.mkdir(exist_ok=True)
    for _m in nc_markers:
        (nc_core / f"{_m}.faa").write_text(
            "".join(f">{_t}\n{nc_fa[_m][_t]}\n" for _t in nc_common))

    nc_tt = TaxonTable()
    nc_alns = {m: load_alignment(str(nc_core / f"{m}.faa"), nc_tt) for m in nc_markers}
    nc_trees = [nj_tree(nc_alns[m], nc_tt) for m in nc_markers]

    # The metric compares each pair of trees on the taxa the two share, and both
    # of its terms lie in [0, 1] for any pair, so distances are on one scale
    # whichever chart they are read on.
    nc_metric = BranchScoreMetric(w=0.5)

    mo.md(
        "%d marker genes over %d shared taxa, one neighbor-joining tree each."
        % (len(nc_markers), len(nc_common)) + chr(10) + chr(10)
        + "The tree metric (w=%g) compares each pair of trees on the taxa the two "
        "share, and both of its terms lie between 0 and 1 for any pair, so the "
        "distances of every candidate chart are on one scale.  That is what lets "
        "the charts be compared with each other and later drawn in one frame."
        % nc_metric.w
    )
    return nc_core, nc_markers, nc_metric, nc_trees


@app.cell
def _(mo):
    mo.md(r"""
    ## The candidate table

    `chart_table` measures every triple the pool admits and returns the result as
    arrays.  It holds the pairwise anchor distances `D`, the per-pair length
    overlap `B`, the triangle quality `Q` of each triple, and `fit`, the misfit of
    each gene on each triple.

    `Q` is the ratio of the smaller to the larger eigenvalue of the anchor
    covariance: 1 for an equilateral triangle, 0 for collinear anchors.  A triple
    with `NaN` there admits no planar triangle at all, because its three distances
    violate the triangle inequality.

    The next cell builds the table and reports how much of it survives two
    floors.  The overlap floor is the one a survey enforces.  The quality floor is
    set higher than the survey's: a survey accepts a chart of quality 0.05, and
    this study keeps only charts of quality 0.5 or more, for the reason the next
    cell states.
    """)
    return


@app.cell
def build_table(
    SelectionParams,
    chart_table,
    mo,
    nc_markers,
    nc_metric,
    nc_trees,
    np,
):
    nc_table = chart_table(nc_trees, nc_markers, nc_metric)

    # The library's quality floor, 0.05, is the floor at which a survey accepts a
    # chart at all.  This study asks more of the charts it prefers: at 0.05 the
    # selection puts capsid-polinto on a chart of quality 0.24, where it fits
    # three times worse than any other gene, and a floor of 0.5 removes that
    # chart at almost no cost in reconstruction error.
    nc_sel = SelectionParams(q_min=0.5)
    _planar = np.isfinite(nc_table.Q)
    _quality = _planar & (nc_table.Q >= nc_sel.q_min)
    _overlap = np.array([
        min(nc_table.B[_a, _b], nc_table.B[_a, _c], nc_table.B[_b, _c]) >= nc_sel.b_frac_min
        for _a, _b, _c in nc_table.triples])
    nc_usable = np.where(_quality & _overlap)[0]

    mo.md(
        "| | triples |" + chr(10) + "|---|---|" + chr(10)
        + "| candidates | %d |" % nc_table.triples.shape[0] + chr(10)
        + "| admit a planar triangle | %d |" % int(_planar.sum()) + chr(10)
        + "| quality Q at least %.2f | %d |" % (nc_sel.q_min, int(_quality.sum())) + chr(10)
        + "| every pair overlapping at least %.2f | %d |" % (nc_sel.b_frac_min, int(_overlap.sum())) + chr(10)
        + "| usable | %d |" % nc_usable.size + chr(10) + chr(10)
        + "Quality runs from %.3f to %.3f over all %d planar triples, and from "
        "%.3f over the usable ones.  The floor removes %d triples whose triangles "
        "are too far from equilateral: on such a chart the second axis carries "
        "too little information to place a tree on."
        % (nc_table.Q[_planar].min(), nc_table.Q[_planar].max(), int(_planar.sum()),
           nc_table.Q[nc_usable].min(), int(_planar.sum()) - nc_usable.size)
    )
    return nc_sel, nc_table, nc_usable


@app.cell
def _(mo):
    mo.md(r"""
    ## Reading one gene against the charts

    `fit[m, t]` is the misfit of gene `m` on triple `t`, as a length in the units
    of the metric.  It combines two quantities.  The out-of-plane residual says how
    far the gene's own tree sits from the chart's plane.  The anisotropy of the
    triangle, the difference between the semi-axes of the anchor spread, says how
    evenly the chart resolves its two directions.

    A gene that anchors a chart lies in the plane it helps define, so its residual
    there is zero and the anisotropy carries the whole score.  That is what lets a
    gene prefer a well-formed chart it does not anchor over a near-collinear one it
    does.

    The next cell shows, for each gene, the best chart it anchors and the best it
    does not.
    """)
    return


@app.cell
def gene_misfit(mo, nc_table, nc_usable, np):
    _lab = {l: i for i, l in enumerate(nc_table.labels)}
    _rows = []
    for _gi, _g in enumerate(nc_table.genes):
        _li = _lab[_g]
        _anch = [(nc_table.fit[_gi, _r], _r) for _r in nc_usable
                 if np.isfinite(nc_table.fit[_gi, _r]) and _li in nc_table.triples[_r]]
        _other = [(nc_table.fit[_gi, _r], _r) for _r in nc_usable
                  if np.isfinite(nc_table.fit[_gi, _r]) and _li not in nc_table.triples[_r]]
        _ba, _ra = min(_anch) if _anch else (float("nan"), None)
        _bo, _ro = min(_other) if _other else (float("nan"), None)
        _rows.append("| %s | %d | %.4f | %.4f | %s |" % (
            _g, len(_anch), _ba, _bo,
            "+".join(nc_table.labels[_k] for _k in nc_table.triples[_ra]) if _ra is not None else "-"))

    mo.md(
        "| gene | charts it anchors | best anchoring | best other | its best chart |"
        + chr(10) + "|---|---|---|---|---|" + chr(10) + chr(10).join(_rows)
        + chr(10) + chr(10)
        + "Every gene here prefers a chart it anchors, which is what well-conditioned "
        "anchors give.  The scores still separate, so the criterion distinguishes "
        "among the charts a gene anchors rather than tying them at zero, and a pool "
        "whose anchoring triangles were poorly shaped would send that gene elsewhere."
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Choosing a set

    A single chart cannot carry ten genes, and every extra chart costs a survey.
    `ChartTable.select` covers every anchor first.  At each step it takes the
    triangle that covers the most anchors not yet covered, and among those the one
    with the lowest reconstruction error.  It then keeps adding the triangle that
    lowers the error most, while each further chart earns its place.

    `reconstruction_error` is what it minimizes: re-embed the anchors using only
    the distances the chosen charts contain, and measure how far the result falls
    from the full distance matrix.  A set that keeps the geometry of the pool
    reconstructs it closely.

    The policy is one of several a caller might apply.  The table is the durable
    part, and a different rule can read the same arrays.
    """)
    return


@app.cell
def select_charts(mo, nc_sel, nc_table, nc_usable, np):
    nc_chosen = nc_table.select(tol=nc_sel.tol, q_min=nc_sel.q_min,
                                b_frac_min=nc_sel.b_frac_min)

    # What the chosen set costs against two references: every usable triple, and
    # the same number of triples drawn at random.
    _all_err = nc_table.reconstruction_error(nc_usable)
    _chosen_err = nc_table.reconstruction_error(nc_chosen)
    _rng = np.random.default_rng(0)
    _rand = [nc_table.reconstruction_error(_rng.choice(nc_usable, nc_chosen.size, replace=False))
             for _ in range(200)]

    _rows = ["| %s | %.4f |" % ("+".join(nc_table.labels[_k] for _k in nc_table.triples[_r]),
                                nc_table.Q[_r]) for _r in nc_chosen]
    mo.md(
        "%d charts chosen from %d usable." % (nc_chosen.size, nc_usable.size)
        + chr(10) + chr(10) + "| chart | Q |" + chr(10) + "|---|---|" + chr(10)
        + chr(10).join(_rows) + chr(10) + chr(10)
        + "Reconstruction error **%.4f**, against %.4f for all %d usable triples "
        "together.  Drawing %d triples at random instead gives %.4f on median over "
        "200 draws, so the policy is buying its accuracy from which triples it "
        "takes rather than from how many."
        % (_chosen_err, _all_err, nc_usable.size, nc_chosen.size, float(np.median(_rand)))
    )
    return (nc_chosen,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Assigning the genes

    `assign_genes` puts each gene on the chart, among those chosen, that it fits
    best.  It returns the anchors of each chart, which a framework holds, and the
    genes on each chart, which a batch holds.  A chart no gene chose is left out,
    so no chart is built with nothing to survey.

    This assignment is what the survey runs on.
    """)
    return


@app.cell
def assign(assign_genes, mo, nc_chosen, nc_table):
    # Each chosen chart that some gene sits flattest on, with its genes.  A chart
    # that no gene chose is left out.
    _anchors, _genes = assign_genes(nc_table, nc_chosen)
    nc_charts = list(zip(_anchors, _genes))

    _rows = ["| %s | %s | %d |" % ("+".join(_a), ", ".join(_g), len(_g))
             for _a, _g in nc_charts]
    mo.md(
        "| chart | genes | count |" + chr(10) + "|---|---|---|" + chr(10)
        + chr(10).join(_rows) + chr(10) + chr(10)
        + "%d of the %d chosen charts carry %d gene surveys in total.  Each gene "
        "appears once: the assignment is a partition of the genes over the chosen "
        "charts, not a score for every pairing."
        % (len(nc_charts), nc_chosen.size, sum(len(_g) for _a, _g in nc_charts))
    )
    return (nc_charts,)


@app.cell
def _(mo):
    mo.md(r"""
    ## The same plan from the command line

    Everything above is one command.  `hifuku charts` measures the pool, applies
    the policy, and writes the chosen anchors to a framework file and the genes on
    each chart to a batch file; `hifuku survey` then surveys the batch.

    ```
    hifuku charts notebooks/data/ncldv_markers/core/*.faa \
        --model lg --w 0.5 --q-min 0.5 --out plan.toml
    ```

    The cell below runs that command against the same pool and compares the plan
    it writes with the assignment derived above.  Agreement is what makes this a
    worked example of the shipped behavior rather than a second implementation of
    it that happens to resemble it.
    """)
    return


@app.cell
def cli_equivalent(Path, mo, nc_charts, nc_core, nc_markers, nc_sel):
    import subprocess
    import tempfile
    import tomllib

    # Shell out rather than call the selection functions again: repeating the
    # calls this notebook already made would agree by construction and check
    # nothing.  The command reloads the alignments, rebuilds the trees and the
    # metric, and applies the policy itself.  It writes the chosen anchors to a
    # framework file and the genes on each chart to a batch file beside it.
    with tempfile.TemporaryDirectory() as _tmp:
        _plan_path = Path(_tmp) / "plan.toml"
        _cmd = (["hifuku", "charts"]
                + [str(nc_core / f"{_m}.faa") for _m in nc_markers]
                + ["--model", "lg", "--w", "0.5", "--q-min", str(nc_sel.q_min),
                   "--out", str(_plan_path)])
        _proc = subprocess.run(_cmd, capture_output=True, text=True)
        _ok = _proc.returncode == 0
        _framework = tomllib.loads(_plan_path.read_text()) if _ok else {}
        _batch = (tomllib.loads((Path(_tmp) / "plan-batch.toml").read_text())
                  if _ok else {})

    _anchors = [tuple(_c["anchors"]) for _c in _framework.get("charts", [])]
    _cli = [(_anchors[_w["chart"]], tuple(_w["genes"])) for _w in _batch.get("work", [])]
    _here = [(tuple(_a), tuple(_g)) for _a, _g in nc_charts]
    _same = _cli == _here

    mo.md(
        "`hifuku charts` returned %d and wrote %d charts.  They match the "
        "assignment above: **%s**."
        % (_proc.returncode, len(_cli), "yes" if _same else "no")
        + chr(10) + chr(10)
        + ("" if _same else
           "The two differ, which means this notebook and the command line no "
           "longer describe one computation:" + chr(10) + chr(10)
           + "```" + chr(10) + "notebook: %r" % (_here,) + chr(10)
           + "cli:      %r" % (_cli,) + chr(10) + "```" + chr(10) + chr(10))
        + "`illumination.py` surveys one hand-picked chart to show what a chart "
        "does to the genes on it.  `scripts/survey_ncldv_ordination.py` surveys the "
        "assignment above, and `ordination.py` reads its surveys to draw the ten "
        "genes on one map."
    )
    return


if __name__ == "__main__":
    app.run()
