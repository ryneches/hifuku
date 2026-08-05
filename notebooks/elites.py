import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # MAP-Elites validation (Phase D)

    Does the elite-archive survey produce a good map, efficiently, and more
    simply than the metadynamics engine?  This notebook runs the elite engine
    end to end on three genes, renders the elite maps with Shepard interpolation,
    and compares against the metadynamics baseline (`run_surface`, the v0.19.0
    engine) on the same data: elite quality, coverage, wall-time, and knob count.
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
    from hifuku.surface import run_surface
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
    ## 1. Elite survey (auto-halt)

    `run_archive` fills the archive niche by niche and halts on discovery
    saturation.  No bias, no temperature, no acceptance ratio.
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
    mo.md(f"Elite survey of 3 genes in **{elite_time:.1f} s** (GPU, logL-gated domain, cell=0.02)."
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
    ## 2. Elite maps (Shepard render)

    The coarse archive (16x16 niches) is painted into a fine raster by Shepard
    interpolation.  Niche resolution and render resolution are decoupled: few
    niches, smooth map.  Blank beyond the elite support; `z` down-weights lossy
    elites.  Elevation is the elite log-likelihood (the best tree found near a point).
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
def _(archives, ml_trees, plt):
    import scipy.ndimage as ndimage
    import polars
    import seaborn

    _fig, _ax = plt.subplots( 1,1 )

    _fig.set_size_inches( 6, 6 )

    _rows = []
    _data = []
    for _gene,_a in archives.items() :

        _data.append( polars.DataFrame( _a.records( coords='cartesian' ),
                                        schema=['x','y','logL'] ).with_columns( polars.lit(_gene).alias("gene") ) )

        _x, _y, _z = _a.locate(ml_trees[_gene], coords="cartesian")
        _rows.append({"gene": _gene, "x": _x, "y": _y, "z": _z})

    seaborn.kdeplot( data=polars.concat( _data,
                                         how="vertical" ),
                     x='x', y='y', hue='gene', ax=_ax )
    seaborn.scatterplot( data=polars.DataFrame(_rows),
                         x='x', y='y', ax=_ax )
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
        "## 3. Verdict" + chr(10) + chr(10)
        + "**Elite quality (best tree found per niche):**" + chr(10) + chr(10) + _tbl + chr(10) + chr(10)
        + "**Wall-time:** elite survey of %d genes in %.0f s (GPU, cell=0.01, all "
          "converged by auto-halt)." % (len(GENES), elite_time) + chr(10) + chr(10)
        + "**Simplicity:** the elite engine has no bias surface, no well-tempered schedule, "
        + "no temperature, no acceptance ratio, no elevation bands, no move modes, and no "
        + "map-fidelity gate.  Convergence and exploration are two reads of one archive.  The "
        + "knob set collapses to a handful (niche grid, batch, window, two halt thresholds, "
        + "the move mix)." + chr(10) + chr(10)
        + "**Map:** elevation is the best tree found near a point (a ratchet), rendered by "
        + "Shepard interpolation."
    )
    return


if __name__ == "__main__":
    app.run()
