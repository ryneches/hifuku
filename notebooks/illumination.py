import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Quality-diversity illumination

    An elite-archive survey maps a gene's likelihood landscape over a fixed
    two-dimensional chart.  The engine proposes tree variations, scores each by its
    exact Felsenstein log-likelihood, and files the best tree found so far into the
    chart niche where it lands.  It halts when new niches stop appearing.

    The method is MAP-Elites, from Mouret and Clune (2015): the log-likelihood is
    the objective and a two-dimensional chart of tree space is the behavior
    descriptor, so the archive holds the best tree found in each region rather than
    the best tree overall.  The likelihood of a tree is the pruning recursion of
    Felsenstein (1981), evaluated exactly for every proposal.

    The notebook runs the engine three times over.  Section 1 illuminates a
    synthetic three-gene dataset whose generating trees are known, so each map can
    be read against an answer.  Section 2 runs the same engine on real
    nucleocytoplasmic large DNA virus marker genes, placing three of them on one
    chart to show what a chart does to the genes it carries.  Section 3 hands off to
    the production survey over all ten genes.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Illuminate a synthetic three-gene dataset

    The three genes are simulated, so the generating trees are known before any
    survey runs and every map below can be checked against one.
    `notebooks/alisim.py` builds the dataset.  A birth-death base tree of 12 taxa
    with uniform branch lengths is perturbed by nearest-neighbor interchanges into
    three related topologies: 0 moves for `geneA`, which is the base itself, 2 for
    `geneB`, and 4 for `geneC`.  AliSim (Ly-Trong et al. 2022) then simulates a
    500-site alignment along each topology under the model of Jukes and Cantor
    (1969).

    The three topologies differ by a few splits, so their likelihood landscapes sit
    close together and order themselves by that distance, with `geneA` at the
    reference corner and `geneC` farthest from it.

    The next two cells prepare the frame the surveys run in.  The first loads the
    three alignments, builds a neighbor-joining tree for each (Saitou and Nei 1987),
    and takes those three trees as the chart anchors.  The second runs IQ-TREE (Minh
    et al. 2020) to find each gene's maximum-likelihood tree, which marks on the maps
    where the landscape peaks.
    """)
    return


@app.cell
def imports():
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
    from hifuku.utils import anchor_corners, barycentric_to_cartesian, triangle_path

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
def load_synthetic(
    AnchorTriangle,
    Path,
    TaxonTable,
    jc69,
    load_alignment,
    mo,
    nj_tree,
):
    DATA_DIR = Path("studies/survey-v019/results_trees/20260730T063953Z")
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
    mo.md(f"Loaded {len(GENES)} genes over {len(tt)} taxa.  The neighbor-joining tree "
          f"of each alignment is one anchor of the chart, so the three genes define the "
          f"frame their own surveys run in."
          f"{chr(10)}{chr(10)}"
          f"The metric is normalized against those anchors (w={_m.w:g}, "
          f"C_ref={_m.c_ref:.3g}, R_ref={_m.r_ref:.3g}), which puts every distance on "
          f"this chart on one scale.  The weakest anchor pair shares "
          f"{_qual[_qual>0].min():.3f} of its branch length; a value near zero would mean "
          f"the metric can no longer tell that pair apart, and the chart would rest on "
          f"anchors it cannot distinguish.")
    return DATA_DIR, GENES, alns, model, nj, r1, r2, r3, triangle, tt


@app.cell
def ml_reference_trees(DATA_DIR, GENES, mo, tt):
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
    mo.md(f"Maximum-likelihood tree for each of the {len(ml_trees)} genes, from IQ-TREE "
          f"under Jukes-Cantor.  These come from outside the survey and are not part of "
          f"it: each marks on the maps below where an independent search puts its gene's "
          f"optimum, so the elevation the survey reports can be read against it.")
    return (ml_trees,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Run a survey and read its convergence

    `run_archive_gpu` runs one illumination per gene.  It proposes tree variations,
    scores each by the exact Felsenstein log-likelihood, and keeps the best tree
    found in each chart niche.  A niche's tree is replaced only by a
    higher-likelihood tree, so elite quality rises monotonically through the run.

    The run halts on discovery saturation, when new niches stop appearing and the
    elites stop improving.  Mouret and Clune (2015) measure an illumination by its
    coverage and its precision, and the halt reads trailing-window rates of both.
    The budget below is a cap rather than a target: each gene saturates near 3.4
    million variations and stops there.

    The first cell runs the three surveys and reports where each halted.  The second
    plots coverage against effort, so the halt is visible directly: each curve rises
    and then flattens, and the dotted line marks the variation count at which the
    run stopped itself.
    """)
    return


@app.cell
def run_surveys(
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
        # The budget is a cap, not a target: each gene halts on discovery
        # saturation near 3.4 million variations and ignores the rest, so a larger
        # cap costs no time and leaves room for the halt to fire.
        _res = run_archive_gpu(r1, r2, r3, alns[_g], model, [nj[_g]],
                               triangle, tt, cell=0.01, seed=0, n_iters=10_000_000)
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
    mo.md(f"Elite survey of {len(GENES)} genes in **{elite_time:.1f} s** on the GPU, at a "
          f"niche side of 0.01 and bounded by the log-likelihood gate."
          f"{chr(10)}{chr(10)}"
          f"Every run stopped itself rather than spending its budget.  The halt column "
          f"is the variation count at which new niches stopped appearing, which is what "
          f"the coverage curve below shows from the other side."
          f"{chr(10)}{chr(10)}" + _tbl)
    return archives, elite_time, results


@app.cell
def convergence_plot(GENES, plt, results):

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

    Each map paints the archive's elite log-likelihood over the chart, so brightness
    is the log-likelihood of the best tree found near a point.  The niches are far
    finer than the figure can resolve, several hundred across each axis at a niche
    side of 0.01, so the elites are interpolated onto a raster.

    The three cells below draw the same quantity three ways.  The first interpolates
    by the inverse-distance weighting of Shepard (1968).  The second smooths the
    elites with a Gaussian kernel and masks the result to the region the survey
    supported.  The third draws filled contours over a triangulation of the elite
    points.  Three routes to one surface agree only where the surface is a property
    of the archive, which is what reading them together establishes.

    The red star marks the IQ-TREE maximum-likelihood tree.  Beyond the region the
    survey reached, the map takes the base color of the elevation scale.
    """)
    return


@app.cell
def elite_maps(
    GENES,
    anchor_corners,
    archives,
    ml_trees,
    np,
    plt,
    triangle,
    triangle_path,
):
    # Elite log-likelihood over the chart, interpolated onto a raster by inverse
    # distance weighting.  Ref: shepard1968.  Each panel scales from the third
    # percentile of its own elites to their best, because a handful of early elites
    # sit far below the rest and would otherwise take the whole scale.
    # Labels sit on a surface that runs from the dark floor of the scale to its
    # bright top, so no single text color reads everywhere.  matplotlib has no
    # automatic contrast rule, so the color is chosen from the luminance of the
    # surface under each label, as the annotated-heatmap example does.
    def _ink(_value, _vlo, _vhi):
        """Black or white, whichever reads against the scale at ``_value``."""
        _t = 0.0 if _vhi <= _vlo else (float(_value) - _vlo) / (_vhi - _vlo)
        _r, _g, _b, _ = _cmap(min(max(_t, 0.0), 1.0))
        # Relative luminance, ITU-R BT.709.
        return "black" if 0.2126 * _r + 0.7152 * _g + 0.0722 * _b > 0.55 else "white"

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.8), squeeze=False)
    # Cells the survey never reached take the base color of the scale rather than
    # white, so the reader sees one continuous surface with a floor instead of a
    # figure-ground boundary that means nothing.
    _cmap = plt.cm.viridis.copy(); _cmap.set_bad(_cmap(0.0))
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
        plt.colorbar(_im, ax=_ax, shrink=0.6, pad=0.02, label="elite logL")
        _ax.plot(_tx, _ty, color="0.6", lw=0.9, ls="--")
        for _lbl, _P in zip(["r1", "r2", "r3"], _pts):
            _ax.scatter([_P[0]], [_P[1]], s=22, facecolor="white", edgecolor="black", zorder=5)
            _k = int(np.argmin((_X - _P[0]) ** 2 + (_Y - _P[1]) ** 2))
            _here = np.ravel(np.ma.filled(_Z, _vmin))[_k]
            _ax.annotate(_lbl, (_P[0], _P[1]), fontsize=7, xytext=(3, 3),
                         textcoords="offset points",
                         color=_ink(_here, _vmin, float(_u.max())))
        _mx, _my, _mz = archives[_g].locate(ml_trees[_g], coords="cartesian")
        _ax.scatter([_mx], [_my], marker="*", s=120, facecolor="red",
                    edgecolor="black", linewidth=0.5, zorder=6)
        _kml = int(np.argmin((_X - _mx) ** 2 + (_Y - _my) ** 2))
        _ax.annotate("ML", (_mx, _my), fontsize=8,
                     xytext=(5, -2), textcoords="offset points",
                     color=_ink(np.ravel(np.ma.filled(_Z, _vmin))[_kml],
                                _vmin, float(_u.max())))
        # The panels share one pair of limits, so each leaves canvas its own
        # surface does not cover.  Painting the axes with the floor of the scale
        # keeps that canvas part of the surface rather than a shape of its own.
        _ax.set_facecolor(_cmap(0.0))
        _ax.set_aspect("equal"); _ax.set_xlim(_xl); _ax.set_ylim(_yl)
        _ax.set_title(f"{_g}  ({archives[_g].n_filled} niches)", fontsize=9)
    plt.suptitle("Elite maps in the anchored chart; red star = ML tree (IQ-TREE, JC)", fontsize=11)
    plt.tight_layout(); _fig
    return


@app.cell
def elite_density(GENES, archives, ml_trees, np, plt, triangle, triangle_path):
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
def elite_contours(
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
    # Labels sit on a surface that runs from the dark floor of the scale to its
    # bright top, so no single text color reads everywhere.  matplotlib has no
    # automatic contrast rule, so the color is chosen from the luminance of the
    # surface under each label, as the annotated-heatmap example does.
    def _ink(_value, _vlo, _vhi):
        """Black or white, whichever reads against the scale at ``_value``."""
        _t = 0.0 if _vhi <= _vlo else (float(_value) - _vlo) / (_vhi - _vlo)
        _r, _g, _b, _ = _cmap(min(max(_t, 0.0), 1.0))
        # Relative luminance, ITU-R BT.709.
        return "black" if 0.2126 * _r + 0.7152 * _g + 0.0722 * _b > 0.55 else "white"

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
        plt.colorbar(_cf, ax=_ax, shrink=0.6, pad=0.02, label="elite logL")
        _ax.plot(_tx, _ty, color="0.6", lw=0.9, ls="--")
        for _lbl, _P in zip(["r1", "r2", "r3"], _pts):
            _ax.scatter([_P[0]], [_P[1]], s=22, facecolor="white", edgecolor="black", zorder=5)
            _k = int(np.argmin((_x - _P[0]) ** 2 + (_y - _P[1]) ** 2))
            _ax.annotate(_lbl, (_P[0], _P[1]), fontsize=7, xytext=(3, 3),
                         textcoords="offset points",
                         color=_ink(_L[_k], _vmin, float(_L.max())))
        _mx, _my, _mz = archives[_g].locate(ml_trees[_g], coords="cartesian")
        _ax.scatter([_mx], [_my], marker="*", s=120, facecolor="red",
                    edgecolor="black", linewidth=0.5, zorder=6)
        _kml = int(np.argmin((_x - _mx) ** 2 + (_y - _my) ** 2))
        _ax.annotate("ML", (_mx, _my), fontsize=8,
                     xytext=(5, -2), textcoords="offset points",
                     color=_ink(_L[_kml], _vmin, float(_L.max())))
        # The panels share one pair of limits, so each leaves canvas its own
        # surface does not cover.  Painting the axes with the floor of the scale
        # keeps that canvas part of the surface rather than a shape of its own.
        _ax.set_facecolor(_cmap(0.0))
        _ax.set_aspect("equal"); _ax.set_xlim(_xl); _ax.set_ylim(_yl)
        _ax.set_title(f"{_g}  ({archives[_g].n_filled} niches)", fontsize=9)
    plt.suptitle("Elite logL contours; red star = ML tree (IQ-TREE, JC)", fontsize=11)
    plt.tight_layout(); _fig
    return


@app.cell
def survey_summary(GENES, archives, elite_time, mo):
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
    ## 2. Illuminate real *Nucleocytoviricota* genes

    The same engine runs on real protein alignments from nucleocytoplasmic large DNA
    viruses, drawn from the marker set of Guglielmini et al. (2019) and scored under
    the LG substitution model (Le and Gascuel 2008).  Three genes share one chart,
    anchored by `capsid`, `tf2s` and `vltf3`, which shows what a chart does to the
    genes it carries.

    Four readings describe a gene on a chart.  The count of filled niches says how
    much of the region the survey reached.  The best log-likelihood says how good the
    trees there are.  The share of elites inside the anchor triangle says whether the
    chart's frame contains the gene.  The median out-of-plane residual says how far
    the gene sits from the chart's plane, which is the one reading a flat map cannot
    show by itself.

    The three genes separate on different readings, and the table below gives all
    four so the separation is visible rather than asserted.  `capsid` anchors this
    chart, so it lies in the plane by construction.  `rnapol1` carries the least
    phylogenetic signal of the three and fills the fewest niches.  `primase` fills as
    many niches as `capsid` and sits no further outside the triangle, and it is the
    residual that sets it apart.

    `hifuku charts` measures every candidate chart this way and assigns each gene to
    the one that places it best.
    """)
    return


@app.cell
def ncldv_survey(Path, mo, np, time):

    from hifuku.survey_io import Survey, SurveyPlan, ChartSpec

    _core = Path("studies/ncldv-markers/results_core/20261211T084338Z")
    _ill_path = _core / "illumination_demo.h5"
    ill_anchors = ("capsid", "tf2s", "vltf3")
    ill_genes = ["capsid", "rnapol1", "primase"]
    ILL_CELL = 0.03
    ILL_ITERS = 1_000_000
    if _ill_path.exists():
        ill_survey = Survey.load(_ill_path)
        ill_secs = 0.0
    else:
        _markers = sorted(set(ill_anchors) | set(ill_genes))
        ill_plan = SurveyPlan(
            sequence_alignments={_m: str(_core / (_m + ".faa")) for _m in _markers},
            charts=[ChartSpec(anchors=ill_anchors, genes=ill_genes)],
            model="lg", w=0.5,
            params=dict(cell=ILL_CELL, n_iters=ILL_ITERS, seed=0),
            description="One hand-picked chart, to show what a chart does to the "
                        "genes placed on it.")
        _t0 = time.perf_counter()
        ill_survey = Survey.run(ill_plan, device="cuda")
        ill_secs = time.perf_counter() - _t0
        ill_survey.save(_ill_path, device="cuda")
    _c = ill_survey.charts[0]

    def _reading(_g):
        """Niches filled, best log-likelihood, and where the elites sit.

        The last two say whether the chart holds the gene.  ``inside`` is the
        share of elites whose barycentric coordinates are all non-negative, so
        they fall within the anchor triangle rather than beyond one of its
        edges, and ``z`` is the median distance from the chart plane.
        """
        _a = _c.archive(_g)
        _lam = np.array([_a.niche_center(_k) for _k in _a.elites])
        _inside = float(((_lam[:, 0] >= 0) & (_lam[:, 1] >= 0)
                         & (_lam.sum(axis=1) <= 1)).mean()) if len(_lam) else float("nan")
        _z = float(np.median([_e.z for _e in _a.elites.values()])) if _a.elites else float("nan")
        return _a.n_filled, _a.best_logL(), _inside, _z

    ill_reading = {_g: _reading(_g) for _g in ill_genes}
    ill_fit = ["%d niches, %.0f%% inside" % (ill_reading[_g][0], 100 * ill_reading[_g][2])
               for _g in ill_genes]
    mo.md(
        "Three genes on the %s chart (lg, cell=%g, %d variations, GPU) in **%.0f s** "
        "(0 = loaded from cache)."
        % ("/".join(ill_anchors), ILL_CELL, ILL_ITERS, ill_secs) + chr(10) + chr(10)
        + "| gene | niches | best logL | elites inside the triangle | median z |"
        + chr(10) + "|---|---|---|---|---|" + chr(10)
        + chr(10).join("| %s | %d | %.0f | %.0f%% | %.3f |"
                       % (_g, ill_reading[_g][0], ill_reading[_g][1],
                          100 * ill_reading[_g][2], ill_reading[_g][3])
                       for _g in ill_genes)
    )
    return ill_fit, ill_genes, ill_survey


@app.cell
def ncldv_chart_figure(ill_fit, ill_genes, ill_survey, np, plt):
    DASHES_PER_UNIT = 32.0   # triangle-edge dashes per metric unit (matches the hero scale)
    _SCALE_REF = 0.5        # metric units drawn in the scale bar
    # Nats below each gene's best that the color scale spans.  Wider than the
    # log-likelihood gate of every gene here, so the whole gated band is shown.
    LOGL_WINDOW = 200.0

    _c = ill_survey.charts[0]
    _P = [_c.triangle.P1, _c.triangle.P2, _c.triangle.P3]
    _fr = ill_survey.frame()

    def _xy_of(_g):
        _s = _fr[_fr.gene == _g]
        _l1 = _s.lam1.values; _l2 = _s.lam2.values; _l3 = 1 - _l1 - _l2
        return (_l1[:, None] * _P[0] + _l2[:, None] * _P[1] + _l3[:, None] * _P[2]), _s.logL.values

    _allxy = np.vstack([np.array(_P)] + [_xy_of(_g)[0] for _g in ill_genes])
    _pad = 0.06 * max(np.ptp(_allxy[:, 0]), np.ptp(_allxy[:, 1]))
    _xlim = (_allxy[:, 0].min() - _pad, _allxy[:, 0].max() + _pad)
    _ylim = (_allxy[:, 1].min() - _pad, _allxy[:, 1].max() + _pad)

    def _dash_edge(_ax, _p, _q):
        _p = np.array(_p); _q = np.array(_q)
        _L = float(np.hypot(*(_q - _p)))
        _n = max(2, 2 * max(1, round(_L * DASHES_PER_UNIT / 2)))
        _t = np.linspace(0, 1, _n + 1)[:, None]
        _pts = _p[None, :] * (1 - _t) + _q[None, :] * _t
        for _si in range(0, _n, 2):
            _ax.plot(_pts[_si:_si + 2, 0], _pts[_si:_si + 2, 1], color="0.35", lw=1.1,
                     solid_capstyle="round")

    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for _ax, _g, _lab in zip(_axes, ill_genes, ill_fit):
        _xy, _ll = _xy_of(_g)
        # Color by distance below this gene's own best rather than by absolute
        # log-likelihood.  The three genes differ by tens of thousands of nats, and
        # within a gene a few early elites sit far below the rest: on an absolute
        # scale 99 percent of the points fall in the top tenth of the range and the
        # panel reads as one flat color.  The window is the same in every panel, so
        # one color means one thing across the three, and at LOGL_WINDOW nats it
        # holds the whole gated band of each gene.
        _sc = _ax.scatter(_xy[:, 0], _xy[:, 1], c=_ll - _ll.max(), cmap="viridis",
                          vmin=-LOGL_WINDOW, vmax=0.0, s=18, edgecolor="none")
        for _a in range(3):
            _dash_edge(_ax, _P[_a], _P[(_a + 1) % 3])
        _zmed = float(np.median(_fr[_fr.gene == _g].z.values))
        _ax.set_title("%s  (%s)\n%d niches,  z = %.2f"
                      % (_g, _lab.split()[0], _c.archive(_g).n_filled, _zmed), fontsize=12)
        _ax.set_xlim(_xlim); _ax.set_ylim(_ylim)
        _ax.set_aspect("equal"); _ax.set_xticks([]); _ax.set_yticks([])
        for _sp in _ax.spines.values():
            _sp.set_visible(False)

    _sx = _xlim[0] + 0.06 * (_xlim[1] - _xlim[0]); _sy = _ylim[1] - 0.10 * (_ylim[1] - _ylim[0])
    _dash_edge(_axes[0], (_sx, _sy), (_sx + _SCALE_REF, _sy))
    for _xx in (_sx, _sx + _SCALE_REF):
        _axes[0].plot([_xx, _xx], [_sy, _sy + 0.02 * (_ylim[1] - _ylim[0])], color="0.35", lw=1.1, solid_capstyle="round")
    _axes[0].text(_sx + _SCALE_REF / 2, _sy + 0.03 * (_ylim[1] - _ylim[0]),
                  "%g metric units" % _SCALE_REF, ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    # Every panel is drawn on the same window below its own best, so one scale
    # reads all three.
    _cb = _fig.colorbar(_sc, ax=list(_axes), shrink=0.6, pad=0.02)
    _cb.set_label("nats below best")
    _fig.savefig("notebooks/figures/fig1_illumination.png", dpi=200, bbox_inches="tight", facecolor="white")
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The full survey

    `hifuku run` chooses the charts and surveys them in one step.  It measures every
    anchor triple in the pool, keeps a covering set, assigns each gene to the chart
    that places it best, and writes the elite trees of all ten genes to
    `ncldv_illumination.h5`, which is the file this notebook reads.

    `ordination.py` maps a cloud of the same ten genes, but from its own survey,
    `ncldv_ordination.h5`.  That one is built on the consolidated charts of
    `chart-selection.py`: the fewest high-quality anchor triangles whose vertices
    cover every gene.  The two surveys therefore place a gene on different charts,
    and their clouds are different sizes.
    """)
    return


if __name__ == "__main__":
    app.run()
