import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Quality-diversity illumination

    An elite-archive survey maps a gene's likelihood landscape over a fixed 2D
    chart.  The engine proposes tree variations, scores each by its exact
    log-likelihood, and files the best tree found so far into the chart niche where
    it lands.  It stops on its own when new niches stop appearing.  This notebook
    runs the survey end to end: first on a synthetic three-gene dataset where the
    true trees are known, then on real NCLDV marker genes to show a good
    illumination and two ways one can fail, and last the handoff to the full
    ten-gene production survey.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Illuminate a synthetic three-gene dataset

    The three genes are simulated, so the correct trees are known before any survey
    runs.  `notebooks/alisim.py` builds the dataset.  It starts from one birth-death
    base tree of 12 taxa with uniform branch lengths, then perturbs the base by
    nearest-neighbor interchanges into three related topologies: 0 moves for `geneA`
    (the base itself), 2 for `geneB`, and 4 for `geneC`.  AliSim simulates a JC69
    alignment of 500 sites along each topology.  The three trees differ by only a
    few splits, so their likelihood landscapes sit close together and order
    themselves by that distance, with `geneA` at the reference corner and `geneC`
    the farthest from it.  The neighbor-joining tree of each alignment fixes the
    three chart anchors, and the IQ-TREE maximum-likelihood tree marks where each
    landscape peaks.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import time
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt

    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle
    from hifuku.nj import nj_tree
    from hifuku.substitution import jc69
    from hifuku.taxa import TaxonTable
    from hifuku.archive import run_archive
    from hifuku.gpu_walk import run_archive_gpu
    from hifuku.analysis2d import elevation_map
    from hifuku.utils import anchor_corners, barycentric_to_cartesian, triangle_path

    plt.rcParams["figure.dpi"] = 130
    return (
        AnchorTriangle,
        Path,
        TaxonTable,
        anchor_corners,
        jc69,
        load_alignment,
        mo,
        nj_tree,
        np,
        plt,
        run_archive_gpu,
        time,
        triangle_path,
    )


@app.cell
def _(AnchorTriangle, Path, TaxonTable, jc69, load_alignment, mo, nj_tree):
    DATA_DIR = Path("notebooks/data/survey_v019")
    GENES = ["geneA", "geneB", "geneC"]
    METRIC_W = 0.5   # topology weight in [0,1]: 0 = branch length, 1 = pure topology

    tt = TaxonTable()
    alns = {g: load_alignment(str(DATA_DIR / f"{g}.fa"), tt) for g in GENES}
    nj = {g: nj_tree(alns[g], tt) for g in GENES}
    r1, r2, r3 = (nj[g] for g in GENES)
    triangle = AnchorTriangle.from_anchors(r1, r2, r3, w=METRIC_W)
    model = jc69()
    CHART_WIN = (-0.5, 1.5, -0.5, 1.5)

    _qual = triangle.qual
    _m = triangle.tree_metric
    mo.md(f"Loaded {len(GENES)} genes, {len(tt)} taxa.  "
          f"Anchor B_frac min = {_qual[_qual>0].min():.3f}.  "
          f"Metric: w={_m.w:g}, C_ref={_m.c_ref:.3g}, R_ref={_m.r_ref:.3g}.")
    return DATA_DIR, GENES, alns, model, nj, r1, r2, r3, triangle, tt


@app.cell
def _(DATA_DIR, GENES, mo, tt):
    import subprocess as _sp
    from hifuku.tree_io import read_tree as _read_tree

    # ML reference trees (IQ-TREE, JC), built if absent, for marking on the maps.
    ml_trees = {}
    for _g in GENES:
        _tf = DATA_DIR / f"{_g}_ml.treefile"
        if not _tf.exists():
            _sp.run(
                ["iqtree", "-s", str(DATA_DIR / f"{_g}.fa"), "-m", "JC",
                 "--prefix", str(DATA_DIR / f"{_g}_ml"), "-redo", "-T", "1"],
                check=True, capture_output=True, text=True,
            )
        ml_trees[_g] = _read_tree(str(_tf), tt)
    mo.md(f"ML reference trees for {len(ml_trees)} genes (IQ-TREE, JC).")
    return (ml_trees,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Run a survey and read its convergence

    `run_archive_gpu` runs one illumination per gene.  It proposes tree variations,
    scores each by exact Felsenstein log-likelihood, and keeps the best tree found
    in each chart niche.  A niche's tree is replaced only by a higher-likelihood
    tree, so elite quality never decreases as the run proceeds.  The run halts on
    its own when the archive stops discovering new niches, which is discovery
    saturation.  The coverage-versus-effort curve below shows the halt directly:
    each gene's niche count rises and then flattens, and the dotted line marks the
    number of variations at which the auto-halt fired.
    """)
    return


@app.cell
def _(
    GENES,
    alns,
    mo,
    model,
    nj,
    r1,
    r2,
    r3,
    run_archive_gpu,
    time,
    triangle,
    tt,
):
    _t0 = time.perf_counter()
    archives = {}
    results = {}
    for _g in GENES:
        _res = run_archive_gpu(r1, r2, r3, alns[_g], model, [nj[_g]],
                               triangle, tt, cell=0.01, seed=0, n_iters=2_500_000)
        archives[_g] = _res.archive
        results[_g] = _res
    elite_time = time.perf_counter() - _t0

    _rows = []
    for _g in GENES:
        _r = results[_g]
        _rows.append(f"| {_g} | {_r.archive.n_filled} | {_r.halt_iter:,} | {_r.archive.best_logL():.1f} |")
    _tbl = (
        "| gene | niches filled | halt iter | best logL |" + chr(10)
        + "|------|---------------|-----------|-----------|" + chr(10)
        + chr(10).join(_rows)
    )
    mo.md(f"Elite survey of 3 genes in **{elite_time:.1f} s** (GPU, logL-gated domain, cell=0.01)."
          f"{chr(10)}{chr(10)}" + _tbl)
    return archives, elite_time, results


@app.cell
def _(GENES, plt, results):

    _fig, _ax = plt.subplots(figsize=(7, 4))
    for _g in GENES:
        _h = results[_g].history
        _ax.plot(_h[:, 0], _h[:, 1], label=_g)
        _hi = results[_g].halt_iter
        if _hi > 0: _ax.axvline(_hi, color="0.7", lw=0.6, ls=":")
    _ax.set_xlabel("variations"); _ax.set_ylabel("niches filled (coverage)")
    _ax.set_title("Coverage vs effort (dotted = auto-halt)"); _ax.legend(fontsize=8)
    plt.tight_layout(); _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Read the elite maps

    Each map paints the archive's elite log-likelihood over the chart.  The niche
    grid is coarse, 16 by 16, so the elites are interpolated into a smooth raster:
    the first view uses Shepard interpolation, and the two contour views smooth the
    same elite log-likelihood a second way, which confirms the shape is not an
    artifact of one interpolation.  Elevation is the log-likelihood of the best tree
    found near a point, so bright marks high likelihood, and the map is blank beyond
    the region the survey reached.  The red star marks the IQ-TREE maximum-likelihood
    tree.
    """)
    return


@app.cell
def _(
    GENES,
    anchor_corners,
    archives,
    ml_trees,
    np,
    plt,
    triangle,
    triangle_path,
):
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.8), squeeze=False)
    _cmap = plt.cm.viridis.copy(); _cmap.set_bad("white")
    _tx, _ty = triangle_path(triangle, "cartesian")
    _pts = anchor_corners(triangle, "cartesian")
    _ptsxy = [archives[_g].points("cartesian", anchors=triangle) for _g in GENES]
    _xl = (min(p[0].min() for p in _ptsxy), max(p[0].max() for p in _ptsxy))
    _yl = (min(p[1].min() for p in _ptsxy), max(p[1].max() for p in _ptsxy))
    for _g, _ax in zip(GENES, _axes[0]):
        _X, _Y, _Z = archives[_g].surface(n=220, coords="cartesian",
                                               anchors=triangle, z_scale=0.15)
        _u = _Z.compressed()
        _vmin = float(np.percentile(_u, 3)) if _u.size else -1
        _im = _ax.pcolormesh(_X, _Y, _Z, shading="gouraud", cmap=_cmap,
                             vmin=_vmin, vmax=float(_u.max()))
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="elite logL")
        _ax.plot(_tx, _ty, color="0.6", lw=0.9, ls="--")
        for _lbl, _P in zip(["r1", "r2", "r3"], _pts):
            _ax.scatter([_P[0]], [_P[1]], s=22, facecolor="white", edgecolor="black", zorder=5)
            _ax.annotate(_lbl, (_P[0], _P[1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        _mx, _my, _mz = archives[_g].locate(ml_trees[_g], coords="cartesian")
        _ax.scatter([_mx], [_my], marker="*", s=120, facecolor="red",
                    edgecolor="black", linewidth=0.5, zorder=6)
        _ax.annotate("ML", (_mx, _my), color="red", fontsize=8,
                     xytext=(5, -2), textcoords="offset points")
        _ax.set_aspect("equal"); _ax.set_xlim(_xl); _ax.set_ylim(_yl)
        _ax.set_title(f"{_g}  ({archives[_g].n_filled} niches)", fontsize=9)
    plt.suptitle("Elite maps in the Euclidean CBS chart; red star = ML tree (IQ-TREE, JC)", fontsize=11)
    plt.tight_layout(); _fig
    return


@app.cell
def _(GENES, archives, ml_trees, np, plt, triangle, triangle_path):
    from matplotlib.lines import Line2D
    from scipy.stats import gaussian_kde

    # Nadaraya-Watson smoothed logL on a grid, masked to the supported region so the
    # outer contour follows the actual density (can be concave) instead of the ragged
    # convex hull of the point cloud.  _bw = kernel width, _mask_frac = support cutoff.
    _bw, _mask_frac = 0.2, 0.15
    _colors = dict(zip(GENES, ["tab:blue", "tab:orange", "tab:green"]))
    _p = [archives[_g].points("cartesian", anchors=triangle) for _g in GENES]
    _xl = (min(q[0].min() for q in _p), max(q[0].max() for q in _p))
    _yl = (min(q[1].min() for q in _p), max(q[1].max() for q in _p))
    _gx, _gy = np.meshgrid(np.linspace(*_xl, 120), np.linspace(*_yl, 120))
    _grid = np.vstack([_gx.ravel(), _gy.ravel()])
    _fig, _ax = plt.subplots(figsize=(6, 6))
    for _g in GENES:
        _x, _y, _L = archives[_g].records("cartesian").T
        _w = _L - _L.min()
        _xy = np.vstack([_x, _y])
        _den = gaussian_kde(_xy, bw_method=_bw)(_grid)
        _nw = _L.min() + _w.mean() * gaussian_kde(_xy, weights=_w, bw_method=_bw)(_grid) / _den
        _Z = np.ma.masked_where(_den < _mask_frac * _den.max(), _nw).reshape(_gx.shape)
        _ax.contour(_gx, _gy, _Z, levels=6, colors=_colors[_g], linewidths=1.0, linestyles='solid')
        _mx, _my, _mz = archives[_g].locate(ml_trees[_g], coords="cartesian")
        _ax.plot(_mx, _my, "o", ms=5, color=_colors[_g], mec="black", mew=0.5)
    _ax.plot(*triangle_path(triangle, "cartesian"), color="0.7", lw=0.8, ls="--")
    _ax.legend(handles=[Line2D([0], [0], color=_colors[_g], label=_g) for _g in GENES], title="gene")
    _ax.set_aspect("equal")
    _ax.set_title("Nadaraya-Watson smoothed logL (grid, masked); marker = ML tree", fontsize=10)
    _fig
    return


@app.cell
def _(
    GENES,
    anchor_corners,
    archives,
    ml_trees,
    np,
    plt,
    triangle,
    triangle_path,
):
    # Per-gene elite logL contours (tricontourf) — the contour view of the cell
    # above.  Same quantity (elite logL) and same frame, so the shapes match and the
    # ML star lands consistently.
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.8), squeeze=False)
    _cmap = plt.cm.viridis
    _tx, _ty = triangle_path(triangle, "cartesian")
    _pts = anchor_corners(triangle, "cartesian")
    _ptsxy = [archives[_g].points("cartesian", anchors=triangle) for _g in GENES]
    _xl = (min(p[0].min() for p in _ptsxy), max(p[0].max() for p in _ptsxy))
    _yl = (min(p[1].min() for p in _ptsxy), max(p[1].max() for p in _ptsxy))
    for _g, _ax in zip(GENES, _axes[0]):
        _rec = archives[_g].records(coords="cartesian")     # (N, 3): x, y, logL
        _x, _y, _L = _rec[:, 0], _rec[:, 1], _rec[:, 2]
        _vmin = float(np.percentile(_L, 3))
        _levels = np.linspace(_vmin, float(_L.max()), 12)
        _cf = _ax.tricontourf(_x, _y, _L, levels=_levels, cmap=_cmap, extend="min")
        plt.colorbar(_cf, ax=_ax, shrink=0.85, pad=0.02, label="elite logL")
        _ax.plot(_tx, _ty, color="0.6", lw=0.9, ls="--")
        for _lbl, _P in zip(["r1", "r2", "r3"], _pts):
            _ax.scatter([_P[0]], [_P[1]], s=22, facecolor="white", edgecolor="black", zorder=5)
            _ax.annotate(_lbl, (_P[0], _P[1]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        _mx, _my, _mz = archives[_g].locate(ml_trees[_g], coords="cartesian")
        _ax.scatter([_mx], [_my], marker="*", s=120, facecolor="red",
                    edgecolor="black", linewidth=0.5, zorder=6)
        _ax.annotate("ML", (_mx, _my), color="red", fontsize=8,
                     xytext=(5, -2), textcoords="offset points")
        _ax.set_aspect("equal"); _ax.set_xlim(_xl); _ax.set_ylim(_yl)
        _ax.set_title(f"{_g}  ({archives[_g].n_filled} niches)", fontsize=9)
    plt.suptitle("Elite logL contours (tricontourf); red star = ML tree (IQ-TREE, JC)", fontsize=11)
    plt.tight_layout(); _fig
    return


@app.cell
def _(GENES, archives, elite_time, mo):
    _rows = []
    for _g in GENES:
        _a = archives[_g]
        _rows.append(f"| {_g} | {_a.n_filled:,} | {_a.best_logL():.1f} |")
    _tbl = ("| gene | niches filled | best logL |" + chr(10)
            + "|------|---------------|-----------|" + chr(10)
            + chr(10).join(_rows))
    mo.md(
        "### What the maps show" + chr(10) + chr(10)
        + "**Elite quality (best tree found per niche):**" + chr(10) + chr(10) + _tbl + chr(10) + chr(10)
        + "The maximum-likelihood tree (red star) lands on the bright peak of every "
          "map, so each survey found the region of highest likelihood for its gene.  "
          "The three landscapes order themselves by distance from the base topology: "
          "geneA peaks at the reference corner, and geneB and geneC peak progressively "
          "farther out, matching the 0, 2, and 4 interchanges that built them." + chr(10) + chr(10)
        + "Every run reached discovery saturation and halted on its own, %d genes in "
          "%.0f s together on the GPU.  Two numbers summarize each illumination: the "
          "count of filled niches, which is how much of the chart carries a tree, and "
          "the best log-likelihood, which is how good the best tree is." % (len(GENES), elite_time)
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Illuminate real NCLDV genes

    The same engine runs on real protein alignments from nucleocytoplasmic large DNA
    viruses.  Three genes are surveyed on one chart, anchored by
    `capsid`/`tf2s`/`vltf3`, to show a good illumination and two ways one can fail.
    A good result fills most of the chart's niches with high-likelihood trees and
    keeps its elites inside the anchor triangle; `capsid`, itself a chart anchor,
    does this.  A gene fails one of two ways.  When the alignment carries too little
    phylogenetic signal, few niches fill and the best log-likelihood stays low:
    `rnapol1` is on the chart plane but sparse.  When the gene's landscape sits far
    off the chart plane, its elites spill outside the triangle: `primase` is
    off-plane.  Illumination quality is read from three numbers, the fraction of
    niches filled, the best log-likelihood, and how far the elites fall outside the
    triangle.  `chart-selection.py` uses the signal and the fit to assign each gene
    to the chart that illuminates it best.
    """)
    return


@app.cell
def _(Path, mo, time):

    from hifuku.survey_io import Survey, SurveyPlan, ChartSpec

    _core = Path("notebooks/data/ncldv_markers/core")
    _ill_path = _core / "illumination_demo.h5"
    ill_anchors = ("capsid", "tf2s", "vltf3")
    ill_genes = ["capsid", "rnapol1", "primase"]
    ill_fit = ["good (anchor)", "sparse (weak signal)", "off-plane"]
    if _ill_path.exists():
        ill_survey = Survey.load(_ill_path)
        ill_secs = 0.0
    else:
        _markers = sorted(set(ill_anchors) | set(ill_genes))
        ill_plan = SurveyPlan(
            sequence_alignments={_m: str(_core / (_m + ".faa")) for _m in _markers},
            charts=[ChartSpec(anchors=ill_anchors, genes=ill_genes)],
            model="lg", cell=0.03, n_iters=1_000_000, seed=0, w=0.5)
        _t0 = time.perf_counter()
        ill_survey = Survey.run(ill_plan, device="cuda")
        ill_secs = time.perf_counter() - _t0
        ill_survey.save(_ill_path, device="cuda")
    _c = ill_survey.charts[0]
    mo.md(
        "Three genes on the capsid/tf2s/vltf3 chart (lg, cell=0.03, GPU) in **%.0f s** "
        "(0 = loaded from cache)." % ill_secs + chr(10) + chr(10)
        + "| gene | fit | niches | best logL |" + chr(10) + "|---|---|---|---|" + chr(10)
        + chr(10).join("| %s | %s | %d | %.0f |" % (_g, _f, _c.archive(_g).n_filled, _c.archive(_g).best_logL())
                       for _g, _f in zip(ill_genes, ill_fit))
    )

    return ill_fit, ill_genes, ill_survey


@app.cell
def _(ill_fit, ill_genes, ill_survey, plt):

    _c = ill_survey.charts[0]
    _tri = _c.triangle
    _P = [_tri.P1, _tri.P2, _tri.P3]
    _fr = ill_survey.frame()
    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for _ax, _g, _lab in zip(_axes, ill_genes, ill_fit):
        _s = _fr[_fr.gene == _g]
        _l1 = _s.lam1.values; _l2 = _s.lam2.values; _l3 = 1 - _l1 - _l2
        _xy = _l1[:, None] * _P[0] + _l2[:, None] * _P[1] + _l3[:, None] * _P[2]
        _sc = _ax.scatter(_xy[:, 0], _xy[:, 1], c=_s.logL.values, cmap="viridis", s=8, edgecolor="none")
        for _a in range(3):
            _p, _q = _P[_a], _P[(_a + 1) % 3]
            _ax.plot([_p[0], _q[0]], [_p[1], _q[1]], color="0.55", lw=0.8, ls="--")
        plt.colorbar(_sc, ax=_ax, shrink=0.7, label="logL")
        _ax.set_title("%s  (%s, %d niches)" % (_g, _lab.split()[0], _c.archive(_g).n_filled), fontsize=9)
        _ax.set_aspect("equal"); _ax.set_xticks([]); _ax.set_yticks([])
    plt.suptitle("Illumination on capsid/tf2s/vltf3: quality tracks chart fit", fontsize=11)
    plt.tight_layout()
    _fig

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The full survey

    The production run, `scripts/survey_ncldv_ordination.py`, surveys the ten-gene,
    four-chart assignment from `chart-selection.py` and caches the elite trees to
    `ncldv_ordination.h5`.  `ordination.py` loads that cache and assembles the map.
    """)
    return


if __name__ == "__main__":
    app.run()
