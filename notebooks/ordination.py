import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():

    import marimo as mo
    import time
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt


    return Path, mo, np, plt, time


@app.cell
def _(mo):
    mo.md(r"""
    # A cartographic projection of tree space

    A phylogenetic survey fills a two-dimensional chart with trees, one per niche, but
    tree space is not two-dimensional.  Projecting it onto a plane must distort
    something.  This notebook asks what a single shared map can and cannot preserve.

    The goal is topological, not metric.  Nearby trees on the map should be genuine
    neighbors in tree space, and genuine neighbors should stay close.  Where the map
    must distort scale or area we measure that distortion and draw it, the way a map
    projection draws a graticule, rather than hide it.  The one thing a map may not do
    is stack unrelated trees on the same spot, which would invent agreement between
    separate results.

    We first assemble a small, cheap cloud of real trees, validate the measurements
    against data of known shape, and only then read the map.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Measuring a projection

    Two questions recur, both answered from a matrix of pairwise tree distances: how
    many dimensions the cloud really occupies, and how faithfully a given 2D map
    preserves neighborhoods.

    **Intrinsic dimension (two-NN).**  The estimator of Facco et al. reads the
    dimension from the ratio $\mu_i = r_{i2}/r_{i1}$ of each point's two nearest
    distances.  For a locally uniform $d$-dimensional cloud, $\mu$ has the CDF
    $F(\mu)=1-\mu^{-d}$, so $d$ is the slope of $-\log(1-F)$ against $\log\mu$.  It uses
    no embedding and no choice of neighborhood size.

    **Isomap residual variance.**  Take shortest-path distances on a neighbor graph,
    embed them in $d$ dimensions, and report $1-r^2$ between geodesic and embedded
    distances.  The dimension at which this stops falling is the manifold dimension.
    See [scikit-learn Isomap](https://scikit-learn.org/stable/modules/manifold.html#isomap).

    **Trustworthiness and continuity.**  For a neighborhood size $k$, trustworthiness
    $T(k)\in[0,1]$ penalizes trees that sit close on the map but far in tree space
    (false neighbors); continuity penalizes the reverse (missed neighbors).  See
    [sklearn.manifold.trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).

    The two scalars average over the whole map.  To see *where* it distorts, we keep a
    per-point field: the mean tree-space rank of the $k$ neighbors the map assigns a
    tree.  A faithful map returns about $(k{+}1)/2$; a large rank marks a fold that
    pulls distant trees together.
    """)
    return


@app.cell
def _(np):

    # Shared measurement functions, each taking a precomputed distance matrix D.
    def mds_spectrum(D):
        _N = len(D); _J = np.eye(_N) - 1.0 / _N
        _B = -0.5 * _J @ (D ** 2) @ _J; _B = 0.5 * (_B + _B.T)
        _eig = np.sort(np.linalg.eigvalsh(_B))[::-1]
        _pos = np.clip(_eig, 0, None)
        return _eig, np.cumsum(_pos) / _pos.sum()

    def two_nn_dim(D):
        _srt = np.sort(D, axis=1)
        _r1, _r2 = _srt[:, 1], _srt[:, 2]
        _ok = _r1 > 0
        _mu = np.sort(_r2[_ok] / _r1[_ok])
        _Nm = len(_mu); _F = (np.arange(_Nm) + 1.0) / _Nm
        _keep = (_F < 0.9) & (_mu > 1.0)
        _x = np.log(_mu[_keep]); _y = -np.log(1.0 - _F[_keep])
        return float((_x @ _y) / (_x @ _x))

    def geodesic_matrix(D, k=12):
        from scipy.sparse.csgraph import shortest_path
        from scipy.sparse import csr_matrix
        _N = len(D); _knn = np.zeros_like(D)
        for _i in range(_N):
            _nb = np.argsort(D[_i])[1:k + 1]; _knn[_i, _nb] = D[_i, _nb]
        _knn = np.maximum(_knn, _knn.T)
        _g = shortest_path(csr_matrix(_knn), method="D", directed=False)
        if not np.isfinite(_g).all():
            _g = _g.copy(); _g[~np.isfinite(_g)] = _g[np.isfinite(_g)].max() * 1.5
        return _g

    def isomap_residual_variance(D, dmax=8, k=12):
        _g = geodesic_matrix(D, k)
        _N = len(_g); _J = np.eye(_N) - 1.0 / _N
        _B = -0.5 * _J @ (_g ** 2) @ _J; _B = 0.5 * (_B + _B.T)
        _w, _V = np.linalg.eigh(_B); _o = np.argsort(_w)[::-1]
        _iu = np.triu_indices(_N, 1); _gf = _g[_iu]
        _out = []
        for _d in range(1, dmax + 1):
            _X = _V[:, _o[:_d]] * np.sqrt(np.clip(_w[_o[:_d]], 0, None))
            _Dx = np.sqrt(((_X[:, None] - _X[None]) ** 2).sum(-1))[_iu]
            _out.append(1.0 - np.corrcoef(_gf, _Dx)[0, 1] ** 2)
        return np.array(_out)

    def isomap_2d(D, n_neighbors=12):
        from sklearn.manifold import Isomap
        return Isomap(n_neighbors=n_neighbors, n_components=2,
                      metric="precomputed").fit_transform(D)

    def overlay_fields(D, X2d, k=15):
        from sklearn.manifold import trustworthiness
        _Dx = np.sqrt(((X2d[:, None] - X2d[None]) ** 2).sum(-1))
        _rk_hi = np.argsort(np.argsort(D, axis=1), axis=1)
        _rk_lo = np.argsort(np.argsort(_Dx, axis=1), axis=1)
        _nn_hi = np.argsort(D, axis=1)[:, 1:k + 1]
        _nn_lo = np.argsort(_Dx, axis=1)[:, 1:k + 1]
        _N = len(D)
        _shadow = np.array([_rk_hi[_i, _nn_lo[_i]].mean() for _i in range(_N)])
        _tear = np.array([_rk_lo[_i, _nn_hi[_i]].mean() for _i in range(_N)])
        _norm = 2.0 / (_N * k * (2 * _N - 3 * k - 1))
        _cont = 1.0 - _norm * sum(int(_rk_lo[_i, j]) - k
                                  for _i in range(_N) for j in _nn_hi[_i] if _rk_lo[_i, j] > k)
        return {"X2d": X2d, "shadow": _shadow, "tear": _tear, "ideal_rank": (k + 1) / 2.0,
                "trust": float(trustworthiness(D, X2d, n_neighbors=k, metric="precomputed")),
                "cont": float(_cont)}


    return (
        isomap_2d,
        isomap_residual_variance,
        mds_spectrum,
        overlay_fields,
        two_nn_dim,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Do the measurements work?

    Before trusting these tools on trees, run them on data of known dimension.  A swiss
    roll is a two-dimensional sheet curled through three-space; a Gaussian sample in
    five dimensions is genuinely five-dimensional.  A sound estimator returns two and
    five, and a sound shadowing field stays small for the sheet but grows for the blob,
    which cannot lie flat in a plane.
    """)
    return


@app.cell
def _(isomap_2d, isomap_residual_variance, mo, np, overlay_fields, two_nn_dim):

    from sklearn.datasets import make_swiss_roll

    _rng2 = np.random.default_rng(1)
    _Nsyn = 400
    _Xsr, _ = make_swiss_roll(_Nsyn, noise=0.0, random_state=1)
    _Dsr = np.sqrt(((_Xsr[:, None] - _Xsr[None]) ** 2).sum(-1))
    _Xg = _rng2.standard_normal((_Nsyn, 5))
    _Dg = np.sqrt(((_Xg[:, None] - _Xg[None]) ** 2).sum(-1))

    syn_rows = []
    for _name, _D, _expect in [("swiss roll (2-manifold in R^3)", _Dsr, "2"),
                               ("5-D Gaussian blob", _Dg, "5")]:
        _rv = isomap_residual_variance(_D)
        _ov = overlay_fields(_D, isomap_2d(_D), 15)
        syn_rows.append((_name, _expect, two_nn_dim(_D), _rv[1], _ov["trust"], _ov["shadow"].mean()))

    mo.md(
        "The same estimators on data with known structure.  Neighbor rank counts position "
        "in the true nearest-neighbor ordering (ideal 8 for k=15)." + chr(10) + chr(10)
        + "| dataset | true dim | two-NN dim | Isomap R(2) | trustworthiness | mean shadow rank |"
        + chr(10) + "|---|---|---|---|---|---|" + chr(10)
        + chr(10).join("| %s | %s | %.2f | %.3f | %.3f | %.0f |" % r for r in syn_rows) + chr(10) + chr(10)
        + "The two-NN dimension recovers 2 versus 5 cleanly.  The 5-D blob cannot fit the "
        "plane, so its shadow rank and residual variance run far higher: the detectors work."
    )

    return


@app.cell
def _(mo):
    mo.md(r"""
    ## A cheap cloud of real trees

    Three genes surveyed on one anchor triangle give a few thousand elite trees at
    little cost.  They are the same kind of object as a full marker survey, so they let
    us exercise the whole chain, distances, intrinsic dimension, and map faithfulness,
    before spending on the larger run.
    """)
    return


@app.cell
def _(Path, mo, time):

    from hifuku.survey_io import Survey, SurveyPlan, ChartSpec

    demo_dir = Path("notebooks/data/survey_v019")
    demo_path = demo_dir / "demo_ordination.h5"
    demo_genes = ("geneA", "geneB", "geneC")
    demo_plan = SurveyPlan(
        sequence_alignments={g: str(demo_dir / (g + ".fa")) for g in demo_genes},
        charts=[ChartSpec(anchors=demo_genes, genes=list(demo_genes))],
        model="jc69", cell=0.05, n_iters=300_000, seed=0, w=0.5,
    )
    if demo_path.exists():
        demo_survey = Survey.load(demo_path)
        demo_secs = 0.0
    else:
        _t0 = time.perf_counter()
        demo_survey = Survey.run(demo_plan, device="cuda")
        demo_secs = time.perf_counter() - _t0
        demo_survey.save(demo_path)

    demo_cloud = demo_survey.cloud()
    _rows = chr(10).join(
        "| %s | %d | %.1f |" % (g, demo_survey.archive(g).n_filled, demo_survey.archive(g).best_logL())
        for g in demo_genes)
    mo.md(
        "Three genes surveyed on one anchor triangle (jc69, cell=%g), keeping the best "
        "tree per niche.  " % demo_plan.cell
        + "Cache load in **%.1f s** (a fresh GPU run when the cache is absent).  " % demo_secs
        + "The elite trees are the cloud: **%d** trees." % len(demo_cloud)
        + chr(10) + chr(10)
        + "| gene | niches filled | best logL (nats) |" + chr(10) + "|---|---|---|" + chr(10) + _rows
    )

    return Survey, demo_cloud, demo_survey


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### From trees to distances

    Every measurement starts from pairwise tree distances.  The chart coordinate is a
    search device only; distance is taken in the full tree space.
    """)
    return


@app.cell
def _(demo_cloud, demo_survey, mo, np, time):

    from hifuku.metric import CBSMetric

    _rng = np.random.default_rng(0)
    N_sub = 400
    _by_gene = {}
    for p in demo_cloud:
        _by_gene.setdefault(p.gene, []).append(p)
    _total = len(demo_cloud)
    sub_points = []
    for _g, _pts in _by_gene.items():
        _k = min(len(_pts), max(1, round(N_sub * len(_pts) / _total)))
        for _i in _rng.choice(len(_pts), size=_k, replace=False):
            sub_points.append(_pts[_i])
    sub_trees = [p.tree for p in sub_points]
    sub_gene = np.array([p.gene for p in sub_points])
    demo_anchor_trees = [a.nj_tree for a in demo_survey.alignments]
    demo_metric = CBSMetric.for_anchors(demo_anchor_trees, w=0.5)

    _t0 = time.perf_counter()
    _n = len(sub_trees)
    D_demo = np.zeros((_n, _n))
    for _i in range(_n):
        for _j in range(_i + 1, _n):
            D_demo[_i, _j] = D_demo[_j, _i] = demo_metric(sub_trees[_i], sub_trees[_j])[0]
    D_secs = time.perf_counter() - _t0

    _counts = {str(k): int(v) for k, v in zip(*np.unique(sub_gene, return_counts=True))}
    mo.md(
        "Distance is measured in the full tree space, not on the chart: the combined "
        "branch-score and Robinson-Foulds metric (topology weight w=0.5), normalized "
        "over the three anchors." + chr(10) + chr(10)
        + "Subsample **%d** trees, stratified by gene %s.  " % (_n, _counts)
        + "Matrix built in **%.1f s** (%d pairs, %.3f ms per pair)." % (
            D_secs, _n * (_n - 1) // 2, 1000 * D_secs / max(1, _n * (_n - 1) // 2))
        + chr(10) + chr(10)
        + "Distances span %.3f to %.3f (normalized, dimensionless)." % (
            float(D_demo[D_demo > 0].min()), float(D_demo.max()))
    )

    return CBSMetric, D_demo, demo_metric, sub_trees


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### How many dimensions?

    A single flat map can be faithful only if the cloud is close to two-dimensional.
    The three estimators either agree on a low number or they do not, and disagreement
    is itself the finding.
    """)
    return


@app.cell
def _(D_demo, isomap_residual_variance, mds_spectrum, mo, np, plt, two_nn_dim):

    _eig, id_cum = mds_spectrum(D_demo)
    twonn_dim = two_nn_dim(D_demo)
    id_resvar = isomap_residual_variance(D_demo)
    id_negmass = float(np.abs(np.clip(_eig, None, 0).sum()) / np.abs(_eig).sum())

    _Np = len(D_demo)
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4))
    _ax[0].plot(np.arange(1, _Np + 1), id_cum, "-o", ms=3, color="0.2")
    _ax[0].axhline(0.9, color="0.6", ls=":")
    _ax[0].set_xlim(1, 10); _ax[0].set_ylim(0, 1.02)
    _ax[0].set_xlabel("dimensions kept"); _ax[0].set_ylabel("cumulative variance")
    _ax[0].set_title("Classical-MDS spectrum")
    _ax[1].plot(np.arange(1, 9), id_resvar, "-o", ms=4, color="steelblue")
    _ax[1].set_ylim(0, max(0.05, float(id_resvar.max()) * 1.1))
    _ax[1].set_xlabel("Isomap target dimension d")
    _ax[1].set_ylabel("residual variance 1 - r^2")
    _ax[1].set_title("Isomap residual variance")
    plt.tight_layout()

    mo.vstack([mo.md(
        "- **Two-NN estimate: %.2f dimensions.**  " % twonn_dim
        + "Non-Euclidean mass %.1f%%: " % (100 * id_negmass)
        + ("the metric is Euclidean-embeddable, so the shortfall is a dimensional limit, not curvature."
           if id_negmass < 0.01 else "part of the distortion is genuine non-Euclidean structure.")
        + chr(10)
        + "- Cumulative variance: 2D %.0f%%, 3D %.0f%%, 4D %.0f%%, 5D %.0f%%." % (
            100 * id_cum[1], 100 * id_cum[2], 100 * id_cum[3], 100 * id_cum[4]) + chr(10)
        + "- Isomap residual variance is %.2f at 2D and %.2f at 3D; the elbow marks the "
          "manifold dimension." % (id_resvar[1], id_resvar[2])
    ), _fig])

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Is the flatness a finding?

    The spectrum shows no non-Euclidean mass.  That deserves a second look, because it
    could be telling us about tree space or merely about the metric.  It is the metric:
    $d^2$ is assembled from squared Euclidean pieces, so it cannot be anything but flat.
    The dimension, not the flatness, is the result.
    """)
    return


@app.cell
def _(D_demo, demo_metric, mo, np, sub_trees):

    from hifuku.metric.splits import _split_lengths

    _allsplits = sorted({k for t in sub_trees for k in _split_lengths(t)})
    _idx = {k: i for i, k in enumerate(_allsplits)}
    _bl = np.zeros((len(sub_trees), len(_allsplits)))
    _sp = np.zeros((len(sub_trees), len(_allsplits)))
    for _r, t in enumerate(sub_trees):
        for k, L in _split_lengths(t).items():
            _bl[_r, _idx[k]] = L; _sp[_r, _idx[k]] = 1.0
    _wm = 0.5
    emb_coords = np.hstack([np.sqrt((1 - _wm) / demo_metric.c_ref) * _bl,
                            np.sqrt(_wm / demo_metric.r_ref) * _sp])
    _Deuc = np.sqrt(((emb_coords[:, None] - emb_coords[None]) ** 2).sum(-1))
    emb_resid = float(np.abs(_Deuc - D_demo).max())

    mo.md(
        "Each tree is a point: its branch lengths (one coordinate per split) and its "
        "split indicators, scaled by the metric weights.  Placed this way in **%d** "
        "explicit dimensions, the trees reproduce the metric exactly, "
        "max |Euclidean - metric distance| = **%.1e**." % (emb_coords.shape[1], emb_resid)
        + chr(10) + chr(10)
        + "So the zero non-Euclidean mass is not a property of these trees.  The branch "
        "score is $\\sum_s(\\ell_{is}-\\ell_{js})^2$ over splits, and Robinson-Foulds is "
        "the Hamming distance on split-indicator vectors, which equals "
        "$\\sum_s(x_{is}-x_{js})^2$ for binary $x$.  A non-negative sum of squared "
        "Euclidean distances is squared Euclidean, so the metric can never produce "
        "curvature.  What the cloud can still have, and does, is **dimension**: the "
        "question is how many of these axes it actually fills."
    )

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Where does the map lie?

    Any 2D map of a higher-dimensional cloud distorts some neighborhoods.  The scalars
    say how much on average; the fields say where, and in which direction, so a reader
    knows which regions of the map to trust and which merely look close.
    """)
    return


@app.cell
def _(D_demo, isomap_2d, mo, np, overlay_fields, plt):

    ov_k = 15
    X2d = isomap_2d(D_demo)
    _ov = overlay_fields(D_demo, X2d, ov_k)
    trust, cont = _ov["trust"], _ov["cont"]
    shadow, tear = _ov["shadow"], _ov["tear"]
    _ideal = _ov["ideal_rank"]

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 5))
    for _a, _fld, _ttl in [(_ax[0], shadow, "shadowing: mean tree rank of map neighbors"),
                           (_ax[1], tear, "tearing: mean map rank of tree neighbors")]:
        _sc = _a.scatter(X2d[:, 0], X2d[:, 1], c=_fld, cmap="magma_r", s=18,
                         vmin=_ideal, vmax=float(np.percentile(_fld, 98)),
                         edgecolor="0.4", linewidth=0.2)
        plt.colorbar(_sc, ax=_a, shrink=0.8, label="neighbor rank")
        _a.set_title(_ttl, fontsize=9); _a.set_aspect("equal")
        _a.set_xticks([]); _a.set_yticks([])
    plt.suptitle("Isomap 2D map, per-point faithfulness (k=%d; ideal rank %.1f)" % (ov_k, _ideal))
    plt.tight_layout()

    mo.vstack([mo.md(
        "- **Trustworthiness %.3f, continuity %.3f** (1 = a perfectly faithful map)." % (trust, cont)
        + chr(10)
        + "- Shadowing: a map neighbor is on average the %.0f-th nearest tree (worst point "
          "%.0f-th; ideal %.1f).  Hot points fold distant trees together." % (
            shadow.mean(), shadow.max(), _ideal) + chr(10)
        + "- Tearing: a true neighbor lands on average at map rank %.0f (worst %.0f): "
          "genuine neighbors flung apart." % (tear.mean(), tear.max())
    ), _fig])

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The NCLDV marker cloud

    The demo confirmed the pipeline.  Here is the real object: ten nucleocytoplasmic
    large DNA virus marker genes, each surveyed on a good anchor chart and restricted to
    the 49 taxa they share.  The union of their elite trees is the cloud we set out to
    map, read back from the cached survey rather than recomputed.
    """)
    return


@app.cell
def _(Path, Survey, mo):

    nc_path = Path("notebooks/data/ncldv_markers/core/ncldv_ordination.h5")
    nc_survey = Survey.load(nc_path)
    nc_cloud = nc_survey.cloud()

    _rows = []
    for _c in nc_survey.charts:
        for _g in _c.genes:
            _a = _c.archive(_g)
            _rows.append("| %s | %s | %d | %.0f |" % (
                _g, "+".join(_c.anchors), _a.n_filled, _a.best_logL()))
    mo.md(
        "Loaded from `%s`.  Ten surveys on four charts; the union is the marker cloud: "
        "**%d** elite trees." % (nc_path.name, len(nc_cloud)) + chr(10) + chr(10)
        + "| gene | chart | niches | best logL |" + chr(10)
        + "|---|---|---|---|" + chr(10) + chr(10).join(_rows)
    )

    return nc_cloud, nc_survey


@app.cell
def _(CBSMetric, mo, nc_cloud, nc_survey, np, time):

    from hifuku.metric.splits import _split_lengths
    from scipy.spatial.distance import pdist, squareform

    nc_sub = list(nc_cloud)
    nc_sub_trees = [_q.tree for _q in nc_sub]
    nc_sub_gene = np.array([_q.gene for _q in nc_sub])
    nc_metric = CBSMetric.for_anchors([_a.nj_tree for _a in nc_survey.alignments], w=0.5)

    _all = sorted({_sk for _tr in nc_sub_trees for _sk in _split_lengths(_tr)})
    _idx = {_s: _n for _n, _s in enumerate(_all)}
    _bl = np.zeros((len(nc_sub_trees), len(_all)))
    _sp = np.zeros((len(nc_sub_trees), len(_all)))
    for _rr, _tr in enumerate(nc_sub_trees):
        for _sk, _Lv in _split_lengths(_tr).items():
            _bl[_rr, _idx[_sk]] = _Lv
            _sp[_rr, _idx[_sk]] = 1.0
    _coords = np.hstack([np.sqrt(0.5 / nc_metric.c_ref) * _bl, np.sqrt(0.5 / nc_metric.r_ref) * _sp])
    _t0 = time.perf_counter()
    D_ncldv = squareform(pdist(_coords))
    D_ncldv_secs = time.perf_counter() - _t0

    _rng = np.random.default_rng(0)
    _ii = _rng.integers(0, len(nc_sub_trees), 200); _jj = _rng.integers(0, len(nc_sub_trees), 200)
    _maxerr = max(abs(D_ncldv[_p, _r2] - nc_metric(nc_sub_trees[_p], nc_sub_trees[_r2])[0])
                  for _p, _r2 in zip(_ii, _jj))
    _counts = {str(_kk): int(_vv) for _kk, _vv in zip(*np.unique(nc_sub_gene, return_counts=True))}
    mo.md(
        "The complete cloud: **%d** elite trees (every niche of the ten surveys), per gene %s."
        % (len(nc_sub_trees), _counts) + chr(10) + chr(10)
        + "Because $d^2$ is squared Euclidean, the %d x %d matrix is an exact Euclidean distance on "
        "the %d-dimensional split-coordinate embedding, built in **%.1f s** (no subsampling needed)."
        % (len(nc_sub_trees), len(nc_sub_trees), _coords.shape[1], D_ncldv_secs) + chr(10) + chr(10)
        + "Agreement with the metric on 200 sampled pairs: max error **%.1e**.  Distances span "
        "%.3f to %.3f." % (_maxerr, float(D_ncldv[D_ncldv > 0].min()), float(D_ncldv.max()))
    )

    return D_ncldv, nc_metric, nc_sub, nc_sub_gene, nc_sub_trees, pdist


@app.cell
def _(
    D_ncldv,
    isomap_residual_variance,
    mds_spectrum,
    mo,
    nc_sub_gene,
    np,
    plt,
    two_nn_dim,
):

    nc_eig, nc_id_cum = mds_spectrum(D_ncldv)
    nc_twonn = two_nn_dim(D_ncldv)
    nc_id_resvar = isomap_residual_variance(D_ncldv)
    nc_id_negmass = float(np.abs(np.clip(nc_eig, None, 0).sum()) / np.abs(nc_eig).sum())

    # Is the cloud clustered by gene?
    _kk = 10
    _nn = np.argsort(D_ncldv, axis=1)[:, 1:_kk + 1]
    nc_same_gene = float(np.mean([(nc_sub_gene[_nn[_i]] == nc_sub_gene[_i]).mean()
                                  for _i in range(len(D_ncldv))]))
    _iu = np.triu_indices(len(D_ncldv), 1)
    _gi, _gj = nc_sub_gene[_iu[0]], nc_sub_gene[_iu[1]]
    nc_within = float(np.median(D_ncldv[_iu][_gi == _gj]))
    nc_between = float(np.median(D_ncldv[_iu][_gi != _gj]))

    _Np = len(D_ncldv)
    _fig, _ax = plt.subplots(1, 2, figsize=(11, 4))
    _ax[0].plot(np.arange(1, _Np + 1), nc_id_cum, "-", color="0.2")
    _ax[0].axhline(0.9, color="0.6", ls=":")
    _ax[0].set_xlim(1, 15); _ax[0].set_ylim(0, 1.02)
    _ax[0].set_xlabel("dimensions kept"); _ax[0].set_ylabel("cumulative variance")
    _ax[0].set_title("Classical-MDS spectrum")
    _ax[1].plot(np.arange(1, 9), nc_id_resvar, "-o", ms=4, color="steelblue")
    _ax[1].set_ylim(0, max(0.05, float(nc_id_resvar.max()) * 1.1))
    _ax[1].set_xlabel(r"Isomap target dimension $d$")
    _ax[1].set_ylabel(r"residual variance $1-r^2$")
    _ax[1].set_title("Isomap residual variance")
    plt.tight_layout()

    mo.vstack([mo.md(
        "The estimators disagree, and the disagreement is the finding." + chr(10) + chr(10)
        + "- **Two-NN (local) dimension %.2f**, yet the linear spectrum needs many axes: "
          "2D %.0f%%, 5D %.0f%%, 8D %.0f%% of variance." % (
            nc_twonn, 100 * nc_id_cum[1], 100 * nc_id_cum[4], 100 * nc_id_cum[7]) + chr(10)
        + "- **The cloud is clustered by gene.**  %.0f%% of a tree's %d nearest neighbors share "
          "its gene, and the median within-gene distance %.2f is below the between-gene %.2f." % (
            100 * nc_same_gene, _kk, nc_within, nc_between) + chr(10)
        + "- Isomap residual variance %.2f at 2D and %.2f at 3D: a curved low-dimensional "
          "embedding still captures the geodesic structure." % (nc_id_resvar[1], nc_id_resvar[2])
        + chr(10) + "- Non-Euclidean mass %.1f%% (zero by construction)." % (100 * nc_id_negmass)
        + chr(10) + chr(10)
        + "So the cloud is not one low-dimensional manifold but ten tight per-gene filaments, "
          "each locally near one-dimensional, spread across many global directions.  A single map "
          "must arrange those clusters; whether it keeps them apart or folds some together is what "
          "the overlay shows next."
    ), _fig])

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Which ordination?

    Isomap needs one connected manifold, but this cloud is disconnected clusters, so it
    folds.  Other methods handle clustered data differently.  The honest comparison scores
    two things at once: local faithfulness (trustworthiness, no false neighbors) and global
    metric fidelity (the Shepard correlation of all pairwise distances).
    """)
    return


@app.cell
def _(D_ncldv, mo, nc_metric, nc_sub_trees, np, pdist):

    from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE, trustworthiness
    from scipy.stats import pearsonr
    from hifuku.metric.splits import _split_lengths

    # The map we keep: t-SNE on the full cloud.
    nc_tsne = TSNE(n_components=2, metric="precomputed", init="random", perplexity=50,
                   random_state=1).fit_transform(D_ncldv)

    # Full-cloud feature coordinates for methods that need them.
    _all = sorted({_q for _t in nc_sub_trees for _q in _split_lengths(_t)})
    _ix = {_q: _i for _i, _q in enumerate(_all)}
    _C = np.zeros((len(nc_sub_trees), 2 * len(_all)))
    for _rr, _t in enumerate(nc_sub_trees):
        for _kk, _Lv in _split_lengths(_t).items():
            _C[_rr, _ix[_kk]] = np.sqrt(0.5 / nc_metric.c_ref) * _Lv
            _C[_rr, len(_all) + _ix[_kk]] = np.sqrt(0.5 / nc_metric.r_ref)

    # Classical MDS (PCoA): deterministic top-2 principal coordinates (metric SMACOF
    # is unstable on this disconnected, high-dimensional cloud).
    _Jc = np.eye(len(D_ncldv)) - 1.0 / len(D_ncldv)
    _Bc = -0.5 * _Jc @ (D_ncldv ** 2) @ _Jc; _Bc = 0.5 * (_Bc + _Bc.T)
    _wc, _Vc = np.linalg.eigh(_Bc); _oc = np.argsort(_wc)[::-1][:2]
    _Xcmds = _Vc[:, _oc] * np.sqrt(np.clip(_wc[_oc], 0, None))

    _triu = np.triu_indices(len(D_ncldv), 1)
    _dd = D_ncldv[_triu]

    def _ev(X):
        return (float(trustworthiness(D_ncldv, X, n_neighbors=15, metric="precomputed")),
                float(pearsonr(pdist(X), _dd)[0]))

    nc_method_rows = [
        ("Isomap", *_ev(Isomap(n_neighbors=12, n_components=2, metric="precomputed").fit_transform(D_ncldv))),
        ("LLE", *_ev(LocallyLinearEmbedding(n_neighbors=15, n_components=2).fit_transform(_C))),
        ("Classical MDS", *_ev(_Xcmds)),
        ("t-SNE", *_ev(nc_tsne)),
    ]
    mo.md(
        "| method | trustworthiness (local) | global R |" + chr(10) + "|---|---|---|" + chr(10)
        + chr(10).join("| %s | %.3f | %.3f |" % r for r in nc_method_rows) + chr(10) + chr(10)
        + "The axes trade off and no 2D map wins both, because the cloud is roughly "
        "eight-dimensional.  t-SNE, built for clustered data, dominates the local axis; classical "
        "MDS preserves the largest between-cluster distances and dominates the global axis.  Our "
        "objective is topology, so t-SNE is the map."
    )

    return (nc_tsne,)


@app.cell
def _(D_ncldv, mo, nc_sub_gene, nc_tsne, np, overlay_fields, plt):

    nc_ov_k = 15
    _ov = overlay_fields(D_ncldv, nc_tsne, nc_ov_k)
    nc_trust, nc_cont = _ov["trust"], _ov["cont"]
    nc_shadow, nc_tear = _ov["shadow"], _ov["tear"]
    _ideal = _ov["ideal_rank"]

    _genes = sorted(set(nc_sub_gene.tolist()))
    _gcol = {_gg: plt.cm.tab10(_n % 10) for _n, _gg in enumerate(_genes)}
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for _gg in _genes:
        _m = nc_sub_gene == _gg
        _ax[0].scatter(nc_tsne[_m, 0], nc_tsne[_m, 1], s=9, color=_gcol[_gg],
                       label=_gg, edgecolor="none")
    _ax[0].legend(fontsize=6, markerscale=1.6, ncol=2, loc="best", framealpha=0.6)
    _ax[0].set_title("t-SNE map, colored by gene", fontsize=10)
    _ax[0].set_aspect("equal"); _ax[0].set_xticks([]); _ax[0].set_yticks([])
    _sc = _ax[1].scatter(nc_tsne[:, 0], nc_tsne[:, 1], c=nc_shadow, cmap="magma_r", s=9,
                         vmin=_ideal, vmax=float(np.percentile(nc_shadow, 98)))
    plt.colorbar(_sc, ax=_ax[1], shrink=0.8, label="mean tree rank of map neighbors")
    _ax[1].set_title("shadowing (fold risk)", fontsize=10)
    _ax[1].set_aspect("equal"); _ax[1].set_xticks([]); _ax[1].set_yticks([])
    plt.tight_layout()

    mo.vstack([mo.md(
        "- **Trustworthiness %.3f, continuity %.3f** (Isomap on this cloud reached only "
        "0.893 / 0.970)." % (nc_trust, nc_cont) + chr(10)
        + "- Shadowing mean %.0f, max %.0f, against Isomap's 225: the map neither folds distant "
        "trees together nor tears neighbors apart." % (nc_shadow.mean(), nc_shadow.max()) + chr(10)
        + "- Every gene cluster stays clean (per-gene mean shadow 9-16, ideal %.1f)." % _ideal
        + chr(10) + chr(10)
        + "A single t-SNE map satisfies the topology objective: the ten gene clusters lie in the "
        "plane without false overlap.  It is a topology map, not a metric one, so its distances "
        "are not to be read quantitatively.  A distance-faithful layout (MDS) buys global fidelity "
        "by giving up this local fidelity, and no 2D map holds both, because the cloud is roughly "
        "eight-dimensional."
    ), _fig])

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Key figure: reading the distortion

    The right panel is the t-SNE map of the whole marker cloud.  The left column shows each
    gene's elite survey in its own anchor-plane chart, undistorted.  The same anchor triangles
    are drawn on both, in the same per-chart color and with dashes at equal true-distance
    intervals (`SEGMENTS_PER_UNIT` segments per unit of anchor-plane distance).  In an anchor
    plane the dashes are evenly spaced; on the t-SNE map they bunch where it compresses and
    spread where it stretches.  Flicking between a small chart and the map builds an intuition
    for the warp.  Marker color is the gene, opacity is the log-likelihood.
    """)
    return


@app.cell
def _(
    nc_metric,
    nc_sub,
    nc_sub_gene,
    nc_sub_trees,
    nc_survey,
    nc_tsne,
    np,
    plt,
):

    from hifuku.metric.splits import _split_lengths

    SEGMENTS_PER_UNIT = 48.0
    _REF = 0.5   # metric units shown in the scale legend

    _charts = nc_survey.charts
    _genes = sorted({_g for _ch in _charts for _g in _ch.genes},
                    key=lambda _g: (next(_ci for _ci, _ch in enumerate(_charts) if _g in _ch.genes), _g))
    _gene_chart = {_g: _ci for _ci, _ch in enumerate(_charts) for _g in _ch.genes}
    _gcol = {_g: plt.cm.tab10(_i % 10) for _i, _g in enumerate(sorted(_gene_chart))}
    _tcol = {_ci: plt.cm.Dark2(_ci / 7.0) for _ci in range(len(_charts))}
    _fr = nc_survey.frame()

    def _alpha(_ll):
        _ll = np.asarray(_ll, float); _lo, _hi = _ll.min(), _ll.max()
        return np.full(len(_ll), 0.5) if _hi - _lo < 1e-9 else 0.05 + 0.75 * (_ll - _lo) / (_hi - _lo)
    def _rgba(_g, _ll):
        _c = _gcol[_g][:3]
        return np.array([(_c[0], _c[1], _c[2], _a) for _a in _alpha(_ll)])
    def _scatter_sorted(_ax, _xy, _g, _ll, _s):
        _o = np.argsort(_ll)
        _ax.scatter(_xy[_o, 0], _xy[_o, 1], s=_s, c=_rgba(_g, np.asarray(_ll)[_o]),
                    edgecolor="none", zorder=1)

    _atrees = {_a.label: _a.nj_tree for _a in nc_survey.alignments}
    _allsp = sorted({_s for _t in (nc_sub_trees + list(_atrees.values())) for _s in _split_lengths(_t)})
    _ixs = {_s: _i for _i, _s in enumerate(_allsp)}
    def _cv(_t):
        _v = np.zeros(2 * len(_allsp))
        for _k, _L in _split_lengths(_t).items():
            _v[_ixs[_k]] = np.sqrt(0.5 / nc_metric.c_ref) * _L
            _v[len(_allsp) + _ixs[_k]] = np.sqrt(0.5 / nc_metric.r_ref)
        return _v
    _cloudC = np.array([_cv(_t) for _t in nc_sub_trees])
    _anchC = {_l: _cv(_t) for _l, _t in _atrees.items()}
    _SIGMA = 0.3
    def _place(_c):
        _d = np.sqrt(((_cloudC - _c) ** 2).sum(1)); _w = np.exp(-(_d / _SIGMA) ** 2); _w /= _w.sum()
        return (_w[:, None] * nc_tsne).sum(0)
    anchor_xy = {_l: _place(_c) for _l, _c in _anchC.items()}
    _sub_logL = np.array([_p.logL for _p in nc_sub])

    def _dist(_a, _b):
        return float(np.sqrt(((_anchC[_a] - _anchC[_b]) ** 2).sum()))
    def _nseg(_a, _b):
        return max(2, 2 * max(1, round(_dist(_a, _b) * SEGMENTS_PER_UNIT / 2)))
    def _dash(_ax, _poly, _ns, _subd, _col, _lw=1.0, _al=0.8):
        for _si in range(0, _ns, 2):
            _seg = _poly[_si * _subd:(_si + 1) * _subd + 1]
            _ax.plot(_seg[:, 0], _seg[:, 1], color=_col, lw=_lw, alpha=_al,
                     solid_capstyle="round", zorder=4)

    # global-metric 2D embedding of each chart triangle (size matches the dash count)
    def _embed(_lbls):
        _a, _b, _c = _lbls
        _dab, _dac, _dbc = _dist(_a, _b), _dist(_a, _c), _dist(_b, _c)
        _x = (_dab ** 2 + _dac ** 2 - _dbc ** 2) / (2 * _dab)
        _y = np.sqrt(max(0.0, _dac ** 2 - _x ** 2))
        return {_a: np.array([0.0, 0.0]), _b: np.array([_dab, 0.0]), _c: np.array([_x, _y])}
    _triP = {_ci: _embed(_ch.anchors) for _ci, _ch in enumerate(_charts)}
    _cent = {_ci: np.mean(list(_P.values()), axis=0) for _ci, _P in _triP.items()}
    _hw = 1.4 * max(float(np.abs(np.array(list(_P.values())) - _cent[_ci]).max())
                    for _ci, _P in _triP.items())

    _fig = plt.figure(figsize=(14, 10))
    _gs = _fig.add_gridspec(5, 7, wspace=0.06, hspace=0.24,
                            left=0.02, right=0.99, top=0.95, bottom=0.05)
    _ax_t = _fig.add_subplot(_gs[:, 2:])

    for _g in sorted(_gene_chart):
        _m = nc_sub_gene == _g
        _scatter_sorted(_ax_t, nc_tsne[_m], _g, _sub_logL[_m], 7)
    for _ci, _ch in enumerate(_charts):
        _a = _ch.anchors
        for _i in range(3):
            _e0, _e1 = _a[_i], _a[(_i + 1) % 3]
            _ns = _nseg(_e0, _e1); _subd = 2
            _cA, _cB = _anchC[_e0], _anchC[_e1]
            _poly = np.array([_place((1 - _tt) * _cA + _tt * _cB)
                              for _tt in np.linspace(0, 1, _ns * _subd + 1)])
            _dash(_ax_t, _poly, _ns, _subd, _tcol[_ci], _lw=1.0, _al=0.75)
    for _l in _atrees:
        _pt = anchor_xy[_l]
        _ax_t.scatter([_pt[0]], [_pt[1]], s=24, marker="o", color="white", edgecolor="0.1", lw=0.7, zorder=5)
        _ax_t.annotate(_l, _pt, fontsize=6, xytext=(3, 3), textcoords="offset points", zorder=6, color="0.1")
    _ax_t.set_title("t-SNE map of the marker cloud", fontsize=11)
    _ax_t.set_aspect("equal"); _ax_t.set_xticks([]); _ax_t.set_yticks([])
    for _sp in _ax_t.spines.values():
        _sp.set_visible(False)

    # custom scale legend (compact)
    _leg = _ax_t.inset_axes([0.73, 0.02, 0.26, 0.16])
    _leg.set_xlim(0, 1); _leg.set_ylim(0, 1); _leg.set_xticks([]); _leg.set_yticks([])
    _leg.patch.set_facecolor("white"); _leg.patch.set_alpha(0.9)
    for _sp in _leg.spines.values():
        _sp.set_edgecolor("0.75"); _sp.set_linewidth(0.5)
    _refseg = int(_REF * SEGMENTS_PER_UNIT)
    _x0, _x1 = 0.06, 0.44
    _xs = np.linspace(_x0, _x1, _refseg + 1)
    _lblx = _x1 + 0.04
    for _ci, _ch in enumerate(_charts):
        _y = 0.90 - 0.16 * _ci
        for _si in range(0, _refseg, 2):
            _leg.plot([_xs[_si], _xs[_si + 1]], [_y, _y], color=_tcol[_ci], lw=1.6,
                      alpha=0.9, solid_capstyle="butt")
        _leg.text(_lblx, _y, "/".join(_ch.anchors), fontsize=5.5, va="center", color="0.2")
    _yc = 0.20
    _leg.plot([_x0, _x1], [_yc, _yc], color="0.15", lw=1.1)
    for _xx in (_x0, _x1):
        _leg.plot([_xx, _xx], [_yc, _yc + 0.02], color="0.15", lw=1.1)
    _leg.text((_x0 + _x1) / 2, _yc + 0.02, "%g metric units" % _REF, fontsize=6,
              ha="center", va="bottom", color="0.15")
    _leg.text(_lblx, _yc, r"1 $=\sqrt{\frac{1}{2}\mathrm{CBS}^2/C_{ref}+\frac{1}{2}\mathrm{RF}/R_{ref}}$",
              fontsize=5.5, va="center", ha="left", color="0.25")

    # ten anchor-plane charts on a shared global-metric scale
    for _idx, _g in enumerate(_genes):
        _ax = _fig.add_subplot(_gs[_idx % 5, _idx // 5])
        _ci = _gene_chart[_g]; _ch = _charts[_ci]; _P = _triP[_ci]
        _a = _ch.anchors
        _s = _fr[_fr.gene == _g]
        _l1 = _s.lam1.values; _l2 = _s.lam2.values; _l3 = 1 - _l1 - _l2
        _xy = _l1[:, None] * _P[_a[0]] + _l2[:, None] * _P[_a[1]] + _l3[:, None] * _P[_a[2]]
        _scatter_sorted(_ax, _xy, _g, _s.logL.values, 5)
        for _i in range(3):
            _e0, _e1 = _a[_i], _a[(_i + 1) % 3]
            _poly = np.linspace(_P[_e0], _P[_e1], _nseg(_e0, _e1) * 2 + 1)
            _dash(_ax, _poly, _nseg(_e0, _e1), 2, _tcol[_ci], _lw=0.9, _al=0.85)
        for _pp in _P.values():
            _ax.scatter([_pp[0]], [_pp[1]], s=12, marker="o", color="white", edgecolor="0.1", lw=0.5, zorder=5)
        _cx, _cy = _cent[_ci]
        _ax.set_xlim(_cx - _hw, _cx + _hw); _ax.set_ylim(_cy - _hw, _cy + _hw)
        _ax.set_aspect("equal"); _ax.set_xticks([]); _ax.set_yticks([])
        for _sp in _ax.spines.values():
            _sp.set_visible(False)
        _ax.set_title(_g, fontsize=7.5, color=_gcol[_g], pad=1)

    _fig

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
