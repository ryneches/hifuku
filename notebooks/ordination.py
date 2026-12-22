import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def imports():
    import marimo as mo
    import time
    import warnings
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt

    from scipy.spatial.distance import squareform
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    from hifuku.ordination import (
        distances, faithfulness, intrinsic_dimension, mds, project_landmarks,
        split_coordinates,
    )
    from hifuku.survey_io import Survey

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
        Survey,
        connected_components,
        csr_matrix,
        distances,
        faithfulness,
        intrinsic_dimension,
        mds,
        mo,
        np,
        plt,
        project_landmarks,
        split_coordinates,
        squareform,
        time,
        warnings,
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
                    metadata={"CreationDate": None}, facecolor="white")
        fig.savefig(FIGURE_DIR / f"{name}.png", bbox_inches="tight", dpi=_PNG_DPI,
                    facecolor="white")
        return fig

    return (save_figure,)


@app.cell
def _(mo):
    mo.md(r"""
    # Projecting tree space onto a plane

    A phylogenetic survey fills a two-dimensional chart with trees, one per niche, but tree
    space is not two-dimensional.  Any projection onto a plane must distort something.  This
    notebook measures what one shared projection preserves and what it does not.

    The objective is topological rather than metric.  Trees close together on the plane
    should be neighbors in tree space, and neighbors in tree space should stay close on the
    plane.  Where the projection distorts scale or area, the distortion is measured and
    plotted rather than left implicit.  The one error it may not make is placing unrelated
    trees at the same position, which would present separate results as though they agreed.

    This is the third of three steps.  `chart-selection.py` chooses the anchor charts,
    `illumination.py` surveys each gene on its chart, and this notebook assembles those
    surveys into one projection of the ten *Nucleocytoviricota* marker genes and measures
    its fidelity.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The metric is Euclidean by construction

    One property of the distance matters before any measurement.  The metric is
    $d^2=(1-w)\,\mathrm{CBS}^2/C_{ref}+w\,\mathrm{RF}/R_{ref}$.  Its branch-score term
    $\mathrm{CBS}^2=\sum_s(\ell_{is}-\ell_{js})^2$ is a squared Euclidean distance on
    branch-length vectors, and Robinson-Foulds is the Hamming distance on split-indicator
    vectors, $\sum_s(x_{is}-x_{js})^2$ for binary $x$, which is also squared Euclidean.  A
    non-negative sum of squared Euclidean distances is squared Euclidean, so $d^2$ is of
    negative type for *any* set of trees (verified in `docs/theory/algebra/`).

    Classical scaling of these distances therefore cannot return negative eigenvalues above
    rounding error.  A spectrum that reads zero there confirms the metric and says nothing
    about the data.  What a set of trees can still have is dimension, and that is what the
    estimators below measure.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Measuring a projection

    Two questions recur, both answered from a matrix of pairwise tree distances: how
    many dimensions the cloud occupies, and how faithfully a given two-dimensional
    projection preserves neighborhoods.

    **Intrinsic dimension (two-NN).**  The estimator of Facco et al. reads the
    dimension from the ratio $\mu_i = r_{i2}/r_{i1}$ of each point's two nearest
    distances.  For a locally uniform $d$-dimensional sample, $\mu$ has the CDF
    $F(\mu)=1-\mu^{-d}$, so $d$ is the slope of $-\log(1-F)$ against $\log\mu$.  It requires
    no embedding and no choice of neighborhood size.

    **Isomap residual variance.**  Take shortest-path distances on a neighbor graph,
    embed them in $d$ dimensions, and report $1-r^2$ between geodesic and embedded
    distances.  The dimension at which this stops falling estimates the manifold
    dimension.  See [scikit-learn Isomap](https://scikit-learn.org/stable/modules/manifold.html#isomap).

    **Trustworthiness and continuity.**  For a neighborhood size $k$, trustworthiness
    $T(k)\in[0,1]$ penalizes trees that sit close on the plane but far apart in tree space
    (false neighbors); continuity penalizes the reverse (missed neighbors).  See
    [sklearn.manifold.trustworthiness](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.trustworthiness.html).

    Those two scalars average over the whole projection.  To locate the distortion rather
    than summarize it, we also retain a per-point value, the neighbor rank: the mean
    tree-space rank of the $k$ neighbors the projection assigns a tree.  A faithful
    projection returns about $(k{+}1)/2$; a large value marks a region where distant trees
    have been placed together.
    """)
    return


@app.cell
def spectrum_helpers(np):
    # Isomap diagnostics, which hifuku.ordination does not provide.  Dimension,
    # trustworthiness, continuity and neighbor rank all come from the package, so
    # they are not repeated here: a second copy of an estimator is a second thing to
    # keep correct, and this cell previously held one that filtered the ratios
    # before forming their cumulative distribution, which biases the fit low.
    def geodesic_matrix(D, k=12):
        """Shortest-path distances on the k-nearest-neighbor graph of ``D``.

        A graph that falls into several components leaves infinite entries.  They
        are replaced by half again the largest finite distance, which keeps the
        embedding finite and marks the pairs the graph cannot reach.
        """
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
        """``1 - r^2`` between geodesic and embedded distances, for 1 to ``dmax``.

        The dimension at which the sequence stops falling estimates the dimension
        of the manifold the geodesics describe.
        """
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
        """The two-dimensional Isomap embedding of a precomputed distance matrix."""
        from sklearn.manifold import Isomap
        return Isomap(n_neighbors=n_neighbors, n_components=2,
                      metric="precomputed").fit_transform(D)


    return isomap_2d, isomap_residual_variance


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Validation on data of known dimension

    Before applying these estimators to trees, they are run on data whose dimension is
    known.  A swiss roll is a flat two-dimensional sheet rolled up in three dimensions, and
    a Gaussian sample in five dimensions is five-dimensional.  A correct estimator returns
    two and five.  An embedding that follows distance along the sheet can lay the swiss
    roll out in a plane with no distortion, and no plane can hold the Gaussian sample, so
    the neighbor rank should be close to its ideal value for the sheet and well above it
    for the sample.
    """)
    return


@app.cell
def validate_on_swiss_roll(
    faithfulness,
    intrinsic_dimension,
    isomap_2d,
    isomap_residual_variance,
    mo,
    np,
):

    from sklearn.datasets import make_swiss_roll

    _rng2 = np.random.default_rng(1)
    # Isomap needs a sample dense enough that its 12-neighbor graph follows the
    # sheet.  At 400 points 33 edges of that graph join adjacent turns of the
    # roll and Isomap does not unroll it; at 1000 points no edge does.
    _Nsyn = 1000
    _Xsr, _ = make_swiss_roll(_Nsyn, noise=0.0, random_state=1)
    _Dsr = np.sqrt(((_Xsr[:, None] - _Xsr[None]) ** 2).sum(-1))
    _Xg = _rng2.standard_normal((_Nsyn, 5))
    _Dg = np.sqrt(((_Xg[:, None] - _Xg[None]) ** 2).sum(-1))

    syn_rows = []
    syn_ideal = None
    for _name, _D, _expect in [("swiss roll (2-manifold in R^3)", _Dsr, "2"),
                               ("5-D Gaussian sample", _Dg, "5")]:
        _rv = isomap_residual_variance(_D)
        _f = faithfulness(_D, isomap_2d(_D), k=15)
        syn_ideal = _f.ideal_rank
        syn_rows.append((_name, _expect, intrinsic_dimension(_D), _rv[1],
                         _f.trustworthiness, float(_f.neighbor_rank.mean())))

    mo.md(
        "The same estimators on data of known structure.  Neighbor rank is a position in "
        "the true nearest-neighbor ordering, and a faithful embedding returns %.1f at "
        "k = 15." % syn_ideal + chr(10) + chr(10)
        + "| dataset | true dim | two-NN dim | Isomap R(2) | trustworthiness | mean neighbor rank |"
        + chr(10) + "|---|---|---|---|---|---|" + chr(10)
        + chr(10).join("| %s | %s | %.2f | %.3f | %.3f | %.1f |" % r for r in syn_rows) + chr(10) + chr(10)
        + "The two-NN estimate returns %.2f for the sheet and %.2f for the Gaussian "
        "sample, against true dimensions of 2 and 5.  The swiss roll is a flat sheet "
        "rolled up, so Isomap, which measures distance along the sheet, lays it out in a "
        "plane: residual variance %.3f and mean neighbor rank %.1f, against %.1f for a "
        "faithful embedding.  No plane holds a five-dimensional sample, which gives "
        "residual variance %.3f and mean neighbor rank %.1f."
        % (syn_rows[0][2], syn_rows[1][2], syn_rows[0][3], syn_rows[0][5], syn_ideal,
           syn_rows[1][3], syn_rows[1][5])
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The marker cloud

    The object to project: ten nucleocytoplasmic large DNA virus marker genes, each surveyed
    on an anchor chart that passes the quality thresholds, and restricted to the 49 taxa the
    alignments share.  The union of their elite trees is the cloud, read from the stored
    survey rather than recomputed.
    """)
    return


@app.cell
def load_marker_cloud(Survey, mo):
    # The survey this notebook maps, a run of the study ncldv-ordination.  Two
    # variants hold all 49 taxa and give comparable maps: "no-primase-anchor", read
    # here, and "all-anchors", in which primase anchors a chart.  The file is only
    # read; nothing here saves the survey.
    NC_RUN = "20261222T064651Z-no-primase-anchor"
    nc_path = (mo.notebook_dir().parent / "studies" / "ncldv-ordination"
               / "results_survey" / NC_RUN / "ncldv_ordination.h5")
    nc_survey = Survey.load(nc_path)
    nc_cloud = nc_survey.points()

    _index = nc_survey.index().sort("chart", "gene")
    _rows = ["| %s | %s | %d | %.1f | %s |" % (
        _r["gene"], _r["chart_label"], _r["n_filled"], _r["best_logL"],
        "halt" if _r["halted"] else "budget") for _r in _index.iter_rows(named=True)]
    mo.md(
        "Loaded `%s` from run `%s`.  %d surveys on %d charts, each gene on a chart; "
        "the union of their elites is the marker cloud, **%d** trees."
        % (nc_path.name, NC_RUN, _index.height, len(nc_survey.framework.charts),
           len(nc_cloud)) + chr(10) + chr(10)
        + "| gene | chart | niches | best logL | stopped by |" + chr(10)
        + "|---|---|---|---|---|" + chr(10) + chr(10).join(_rows)
    )
    return nc_cloud, nc_survey


@app.cell
def chart_set_replicates(Survey, mo, nc_survey):
    # Whether an anchor built from a poor neighbor-joining tree changes the best
    # trees a survey finds.  Seeds 0 to 4 of each chart set surveyed the four genes
    # whose chart differs between them.  For each gene, the best tree of each run is compared with the best
    # tree of highest log-likelihood over all ten runs.  A split shorter than
    # REPLICATE_MIN_SPLIT is a resolution of a zero-length branch and is not
    # counted as a difference.
    import re as _re
    import dendropy as _dp

    REPLICATE_MIN_SPLIT = 1e-3
    _root = (mo.notebook_dir().parent / "studies" / "ncldv-ordination"
             / "results_survey")
    _variants = {"all-anchors": "all anchors", "no-primase-anchor": "no primase anchor"}
    _runs = {}
    for _d in sorted(_root.iterdir()):
        _v = next((_k for _k in _variants if _k in _d.name), None)
        if not _d.is_dir() or (_v is None and "-" in _d.name):
            continue
        _m = _re.search(r"-s(\d+)$", _d.name)
        # The merged file is written when a run finishes, so a directory
        # without one is a run still going or one that stopped early.  Taking
        # it would hide the finished run of the same variant and seed.
        _merged = _d / "ncldv_ordination.h5"
        if not _merged.exists():
            continue
        _runs[(_v or "all-anchors", int(_m.group(1)) if _m else 0)] = _merged
    _seeds = sorted({_s for _v, _s in _runs})

    _tns = _dp.TaxonNamespace()
    _rec = {}
    _revisions = {}
    for (_v, _s), _p in _runs.items():
        _sv = Survey.load(_p)
        _revisions[(_v, _s)] = {(_r.provenance.get("git_sha", "unknown"),
                                 _r.provenance.get("git_dirty", "unknown"))
                                for _r in _sv.runs}
        _idx = {_r["gene"]: _r for _r in _sv.index().iter_rows(named=True)}
        _best = {}
        for _pt in _sv.points():
            if _pt.gene not in _best or _pt.logL > _best[_pt.gene].logL:
                _best[_pt.gene] = _pt
        for _g, _pt in _best.items():
            _t = _dp.Tree.get(data=_pt.tree.as_newick(), schema="newick",
                              taxon_namespace=_tns, rooting="force-unrooted")
            _t.encode_bipartitions()
            _splits = {_e.bipartition: _e.length for _e in _t.postorder_edge_iter()
                       if _e.head_node.child_nodes() and _e.tail_node is not None}
            _rec[(_g, _v, _s)] = dict(logL=_idx[_g]["best_logL"], halted=_idx[_g]["halted"],
                                      niches=_idx[_g]["n_filled"], chart=_idx[_g]["chart_label"],
                                      splits=_splits)
    # This table reads a difference between two runs as a difference between
    # their seeds, so every run in it must come from one revision of Hifuku.
    # The metric has changed between revisions: the branch-score terms are
    # summed with fsum, an anchor's sum of squared split lengths is a correctly
    # rounded sum, and a walker within rounding of an anchor reads as that
    # anchor.  A seed surveyed under one revision and a seed under another
    # therefore differ by the metric as well, and the table would report that
    # as variation between seeds.  The runs above are taken newest-first for
    # each pair of variant and seed, which does not by itself make them one
    # revision, so the revision is read from each run and checked here.
    _by_revision = {}
    for (_v, _s), _marks in _revisions.items():
        for _mark in _marks:
            _by_revision.setdefault(_mark, []).append("%s-s%d" % (_v, _s))
    _named = "; ".join(
        "%s%s surveyed %s" % (_sha[:7], "" if _clean == "false" else " (dirty)",
                              ", ".join(sorted(_who)))
        for (_sha, _clean), _who in sorted(_by_revision.items()))
    if len(_by_revision) != 1:
        raise RuntimeError(
            "the runs read here span %d revisions, and a difference between "
            "runs of different revisions is not a difference between their "
            "seeds: %s.  Survey the missing seeds at one revision, or narrow "
            "the runs this cell reads." % (len(_by_revision), _named))
    if any(_clean != "false" for _sha, _clean in _by_revision):
        raise RuntimeError(
            "a run read here was made from a modified working tree, so its "
            "revision does not say what code produced it: %s" % _named)
    REPLICATE_REVISION = next(iter(_by_revision))[0]

    # The genes surveyed under every seed of both variants.
    _genes = sorted(_g for _g in {_k[0] for _k in _rec}
                    if all((_g, _v, _s) in _rec for _v in _variants for _s in _seeds))

    _rows = []
    _stat = {}
    for _g in _genes:
        _keys = [(_g, _v, _s) for _v in _variants for _s in _seeds]
        _top = max(_keys, key=lambda _k: _rec[_k]["logL"])
        _ref = _rec[_top]["splits"]
        for _v in _variants:
            _k = [(_g, _v, _s) for _s in _seeds]
            _below = [_rec[_top]["logL"] - _rec[_x]["logL"] for _x in _k]
            _same = sum(not any(_L > REPLICATE_MIN_SPLIT and _b not in _ref
                                for _b, _L in _rec[_x]["splits"].items()) for _x in _k)
            _st = _stat[(_g, _v)] = dict(
                lo=abs(min(_below)), hi=max(_below), same=_same, n=len(_k),
                halted=sum(_rec[_x]["halted"] for _x in _k),
                nmin=min(_rec[_x]["niches"] for _x in _k),
                nmax=max(_rec[_x]["niches"] for _x in _k), chart=_rec[_k[0]]["chart"])
            _rows.append("| %s | %s | %s | %.1f to %.1f | %d of %d | %d of %d | %d to %d |" % (
                _g, _variants[_v], _st["chart"], _st["lo"], _st["hi"], _st["same"], _st["n"],
                _st["halted"], _st["n"], _st["nmin"], _st["nmax"]))

    # The anchor tree in question, and how its distance correction compares with
    # the other genes'.
    _corr = {_a.label: _a.correction for _a in nc_survey.alignments}
    _pc = _corr["primase"]
    _other_max = max(_c.n_saturated for _l, _c in _corr.items() if _l != "primase")
    # Runs that miss the best tree, by chart set.
    _miss = {_v: sum(_stat[(_g, _v)]["n"] - _stat[(_g, _v)]["same"] for _g in _genes)
             for _v in _variants}
    _n_runs = sum(_stat[(_g, _v)]["n"] for _g in _genes for _v in _variants)
    _pa, _pn = _stat[("primase", "all-anchors")], _stat[("primase", "no-primase-anchor")]
    _budget = int(nc_survey.index()["n_iters"].max())

    mo.md(
        "### Whether a poor anchor tree changes the best trees" + chr(10) + chr(10)
        + "Each chart is framed by the neighbor-joining trees of three genes.  The primase "
        "tree is the poorest of the ten: %d of its %d taxon pairs are too divergent for the "
        "distance correction and are capped, against at most %d for any other gene, and "
        "%.0f%% of its quartets hold two capped pairs.  Chart selection with every gene in "
        "the anchor pool makes primase an anchor; with primase left out of the pool it does "
        "not, and that second chart set is the one this notebook maps.  A user who meets a "
        "poor neighbor-joining tree needs to know whether to keep it out of the anchor pool, "
        "which depends on whether such an anchor changes the trees a survey finds or only "
        "how fast it finds them."
        % (_pc.n_saturated, _pc.n_pairs, _other_max, 100 * _pc.quartets_with_two_caps)
        + chr(10) + chr(10)
        + "Seeds %s of each chart set surveyed the %d genes whose chart differs between the "
        "two, every run at revision `%s`, so a difference between two of them is a "
        "difference between their seeds and not between two metrics.  For each gene the "
        "table compares the best tree of each run with the best tree over all %d runs of "
        "that gene.  A run has the same tree when its best tree has no split longer than %g "
        "that the overall best tree lacks; a shorter split resolves a branch of zero length "
        "and is not a difference in topology."
        % (", ".join(str(_s) for _s in _seeds), len(_genes), REPLICATE_REVISION[:7],
           len(_variants) * len(_seeds), REPLICATE_MIN_SPLIT)
        + chr(10) + chr(10)
        + "| gene | chart set | chart | log-likelihood below the best | same tree | halted | niches |"
        + chr(10) + "|---|---|---|---|---|---|---|" + chr(10) + chr(10).join(_rows)
        + chr(10) + chr(10)
        + "Of the %d runs, %d reach the same tree as the best.  %s"
        % (_n_runs, _n_runs - sum(_miss.values()),
           ("The %d that do not are %d with all anchors and %d with no primase anchor, so "
            "they are variation between seeds and not an effect of the chart set."
            % (sum(_miss.values()), _miss["all-anchors"], _miss["no-primase-anchor"]))
           if all(_miss.values()) else
           ("All %d that do not come from the %s chart set."
            % (sum(_miss.values()), _variants[max(_miss, key=_miss.get)]))
           if sum(_miss.values()) else "")
        + chr(10) + chr(10)
        + "The difference that follows the chart set is in primase itself, on the chart "
        "%s that it anchors.  There %d of %d runs find the topology of the best tree, %s fall %.1f to %.1f "
        "below the best in log-likelihood, halt in %d of %d runs, and fill %d to %d "
        "niches.  On %s the same gene falls %.1f to %.1f below, halts in %d of %d, and "
        "fills %d to %d.  %s"
        % (_pa["chart"], _pa["same"], _pa["n"],
           "but" if _pa["same"] == _pa["n"] else "and",
           _pa["lo"], _pa["hi"], _pa["halted"], _pa["n"], _pa["nmin"], _pa["nmax"],
           _pn["chart"], _pn["lo"], _pn["hi"], _pn["halted"], _pn["n"], _pn["nmin"], _pn["nmax"],
           ("In this study the poor anchor costs the refinement of primase's branch "
            "lengths and its halt within %s variations, and not its topology, so leaving "
            "the tree out of the anchor pool saves survey time and does not change the "
            "trees found." % format(_budget, ","))
           if _pa["same"] == _pa["n"] and _pn["same"] == _pn["n"] else
           "The poor anchor changes the best tree of primase in some runs.")
    )

    return


@app.cell
def cloud_distances(
    distances,
    mo,
    nc_cloud,
    nc_survey,
    np,
    split_coordinates,
    time,
):

    from scipy.spatial.distance import pdist

    nc_sub = list(nc_cloud)
    nc_sub_trees = [_pt.tree for _pt in nc_sub]
    nc_sub_gene = np.array([_pt.gene for _pt in nc_sub])
    nc_metric = nc_survey.metric

    _t0 = time.perf_counter()
    nc_coords = split_coordinates(nc_sub_trees, nc_metric)
    D_ncldv = distances(nc_sub_trees, nc_metric)
    D_ncldv_secs = time.perf_counter() - _t0

    _rng = np.random.default_rng(0)
    _ii = _rng.integers(0, len(nc_sub_trees), 200)
    _jj = _rng.integers(0, len(nc_sub_trees), 200)
    _maxerr = max(abs(D_ncldv[_a, _b] - nc_metric(nc_sub_trees[_a], nc_sub_trees[_b])[0])
                  for _a, _b in zip(_ii, _jj))
    _counts = {str(_k): int(_v) for _k, _v in zip(*np.unique(nc_sub_gene, return_counts=True))}
    _n_surveys = nc_survey.index().height
    mo.md(
        "The complete cloud: **%d** elite trees (every niche of the %d surveys), per gene %s."
        % (len(nc_sub_trees), _n_surveys, _counts) + chr(10) + chr(10)
        + "`split_coordinates` writes each tree as a point whose ordinary distance to another "
        "point is the tree distance, because $d^2$ is squared Euclidean.  The %d x %d matrix is "
        "therefore exact rather than approximate, built from a %d-column embedding in **%.1f s**, "
        "and no subsampling is needed."
        % (len(nc_sub_trees), len(nc_sub_trees), nc_coords.shape[1], D_ncldv_secs)
        + chr(10) + chr(10)
        + "The metric comes from `nc_survey.metric`, the one the charts were built with "
        "(w=%g, weighting the topology term against the branch-length term).  Every tree of "
        "this cloud holds the same %d taxa, so the cloud is one taxon set and the coordinates "
        "are exact; on trees with different taxa, `split_coordinates` would read them all on "
        "the taxa they share."
        % (nc_metric.w, len(set(nc_sub_trees[0].leaf_labels))) + chr(10) + chr(10)
        + "Agreement with the metric on 200 sampled pairs: max error **%.1e**.  Distances span "
        "%.3f to %.3f." % (_maxerr, float(D_ncldv[D_ncldv > 0].min()), float(D_ncldv.max()))
    )
    return (
        D_ncldv,
        nc_coords,
        nc_metric,
        nc_sub,
        nc_sub_gene,
        nc_sub_trees,
        pdist,
    )


@app.cell
def cloud_dimension(
    D_ncldv,
    connected_components,
    csr_matrix,
    intrinsic_dimension,
    isomap_residual_variance,
    mds,
    mo,
    nc_sub_gene,
    np,
    plt,
):


    # Neighbors per point, for every graph-based method below.
    nc_knn_k = 12

    _X2, nc_scaling = mds(D_ncldv, dim=2, report=True)
    nc_eig = nc_scaling.eigenvalues
    _pos = np.clip(nc_eig, 0, None)
    nc_id_cum = np.cumsum(_pos) / _pos.sum()
    nc_twonn = intrinsic_dimension(D_ncldv)
    nc_id_resvar = isomap_residual_variance(D_ncldv, k=nc_knn_k)
    nc_id_negmass = nc_scaling.negative_mass / max(
        nc_scaling.positive_mass + nc_scaling.negative_mass, np.finfo(float).tiny)

    # Connectivity of the neighbor graph.  Isomap builds its geodesics on this
    # graph, so its connectivity bounds what a geodesic method can measure.
    _order = np.argsort(D_ncldv, axis=1)

    def _knn_components(k):
        _g = np.zeros_like(D_ncldv)
        _nb = _order[:, 1:k + 1]
        _rows = np.repeat(np.arange(len(D_ncldv)), k)
        _g[_rows, _nb.ravel()] = D_ncldv[_rows, _nb.ravel()]
        return connected_components(csr_matrix(np.maximum(_g, _g.T)), directed=False)

    nc_components, _labels = _knn_components(nc_knn_k)
    nc_component_sizes = np.sort(np.bincount(_labels))[::-1]

    # What each component is made of, largest first.
    nc_component_makeup = []
    for _c in np.argsort(np.bincount(_labels))[::-1]:
        _m = _labels == _c
        _g2, _ct = np.unique(nc_sub_gene[_m], return_counts=True)
        _o = np.argsort(_ct)[::-1]
        nc_component_makeup.append((int(_m.sum()),
                                    ", ".join(f"{_g2[_i]} {_ct[_i]}" for _i in _o)))

    # Components each gene is spread over, and the genes sharing a component.
    nc_gene_fragments = {_gn: int(len(set(_labels[nc_sub_gene == _gn].tolist())))
                         for _gn in sorted(set(nc_sub_gene.tolist()))}
    nc_most_split = max(nc_gene_fragments, key=nc_gene_fragments.get)

    # The smallest neighborhood that joins the cloud into one piece.
    nc_knn_connected = None
    for _k in (25, 50, 100, 200, 300, 400, 500, 700, 1000):
        if _knn_components(_k)[0] == 1:
            nc_knn_connected = _k
            break

    # Is the cloud clustered by gene?
    _kk = 10
    _nn = np.argsort(D_ncldv, axis=1)[:, 1:_kk + 1]
    nc_same_gene = float(np.mean([(nc_sub_gene[_nn[_i]] == nc_sub_gene[_i]).mean()
                                  for _i in range(len(D_ncldv))]))
    _iu = np.triu_indices(len(D_ncldv), 1)
    _gi, _gj = nc_sub_gene[_iu[0]], nc_sub_gene[_iu[1]]
    nc_within = float(np.median(D_ncldv[_iu][_gi == _gj]))
    nc_between = float(np.median(D_ncldv[_iu][_gi != _gj]))
    _n_genes = len(set(nc_sub_gene.tolist()))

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
        "The local and the global estimates of dimension disagree.  That difference is what the measurements below describe." + chr(10) + chr(10)
        + "- **Two-NN (local) dimension %.2f**, yet the linear spectrum needs many axes: "
          "2D %.0f%%, 5D %.0f%%, 8D %.0f%% of variance." % (
            nc_twonn, 100 * nc_id_cum[1], 100 * nc_id_cum[4], 100 * nc_id_cum[7]) + chr(10)
        + "- The cloud is clustered by gene: %.0f%% of a tree's %d nearest neighbors share "
          "its gene, and the median within-gene distance %.2f is below the between-gene %.2f." % (
            100 * nc_same_gene, _kk, nc_within, nc_between) + chr(10)
        + "- Isomap residual variance %.2f at 2D and %.2f at 3D: a curved low-dimensional "
          "embedding still captures the geodesic structure." % (nc_id_resvar[1], nc_id_resvar[2])
        + chr(10)
        + "- The %d-nearest-neighbor graph has %d components rather than one.  The three "
          "largest are %s; the largest holds %d of the %d genes.  %s.  The graph does not "
          "join into one piece until k = %s, which is %.0f%% of the cloud." % (
            nc_knn_k, nc_components,
            "; ".join("%d points (%s)" % _r for _r in nc_component_makeup[:3]),
            nc_component_makeup[0][1].count(",") + 1, _n_genes,
            ("Spread over more than one component: " + ", ".join(
                "%s %d" % (_gn, _n) for _gn, _n in sorted(
                    nc_gene_fragments.items(), key=lambda _x: -_x[1]) if _n > 1))
            if max(nc_gene_fragments.values()) > 1
            else "Every gene lies in one component",
            nc_knn_connected, 100 * nc_knn_connected / len(D_ncldv))
        + chr(10)
        + "- Non-Euclidean mass %.1e, zero by construction: the metric is squared Euclidean, "
          "so classical scaling can carry no negative eigenvalue mass and a measured zero "
          "confirms the implementation." % nc_id_negmass
        + chr(10) + chr(10)
        + "The cloud is therefore not one low-dimensional manifold.  It is %d compact per-gene "
          "clusters, each locally about %.1f-dimensional, separated from one another along many "
          "independent directions.  A single projection has to place those clusters relative to "
          "one another, and the next section measures whether it keeps them separate or places "
          "some of them together." % (_n_genes, nc_twonn)
    ), _fig])
    return nc_components, nc_id_cum, nc_knn_connected, nc_knn_k, nc_twonn


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choosing among ordinations

    The methods below differ in what they assume and therefore in how they fail on this
    cloud.  Each is scored on two axes at once: local fidelity, as trustworthiness, which
    asks whether the plane introduces neighbors the data does not hold; and global fidelity,
    as the correlation between all pairwise distances in the plane and in tree space.  No
    single method leads on both, and the comparison is meant to show the trade rather than
    to rank them.
    """)
    return


@app.cell
def embeddings(
    D_ncldv,
    mds,
    mo,
    nc_components,
    nc_coords,
    nc_id_cum,
    nc_knn_connected,
    nc_knn_k,
    nc_sub_gene,
    np,
    pdist,
    squareform,
    warnings,
):

    from sklearn.manifold import Isomap, LocallyLinearEmbedding, TSNE, trustworthiness
    from scipy.stats import pearsonr

    # Classical scaling: deterministic top-2 principal coordinates.  Metric SMACOF
    # is unstable on this disconnected, high-dimensional cloud.
    _Xcmds = mds(D_ncldv, dim=2)

    # The map retained for the synthesis: t-SNE on the full cloud, set up to keep
    # the global structure.  It starts from the classical-scaling coordinates,
    # scaled so that the first has standard deviation 0.0001, the spread of a
    # random start, and runs at learning rate n/12 (Ref: kobak2019tsne;
    # belkina2019tsne).  The perplexity sets how many neighbors each point weighs
    # (Ref: wattenberg2016tsne).  This cloud is ten separated genes of a few
    # hundred to two thousand trees each, and a perplexity on that scale places
    # the genes in an order closer to their tree distances than 1% of the cloud,
    # the rule of kobak2019tsne, does.
    TSNE_PERPLEXITY = 500
    _n_trees = len(D_ncldv)
    _init = (_Xcmds / np.std(_Xcmds[:, 0]) * 1e-4).astype(np.float32)
    nc_tsne = TSNE(n_components=2, metric="precomputed", init=_init,
                   perplexity=TSNE_PERPLEXITY, learning_rate=_n_trees / 12,
                   random_state=1).fit_transform(D_ncldv)
    # The default settings, for comparison in the table.
    nc_tsne_default = TSNE(n_components=2, metric="precomputed", init="random",
                         perplexity=50, random_state=1).fit_transform(D_ncldv)

    # Record what each fit reports instead of writing it to the console, and
    # account for it in the text below.  The two fits are captured separately so
    # that a warning can be attributed to the method that raised it.
    def _fit_recording(build):
        with warnings.catch_warnings(record=True) as _caught:
            warnings.simplefilter("always")
            _X = build()
        return _X, sorted({_w.category.__name__ for _w in _caught})

    _Xiso, _iso_warnings = _fit_recording(
        lambda: Isomap(n_neighbors=nc_knn_k, n_components=2,
                       metric="precomputed").fit_transform(D_ncldv))
    _Xlle, _lle_warnings = _fit_recording(
        lambda: LocallyLinearEmbedding(n_neighbors=15,
                                       n_components=2).fit_transform(nc_coords))
    nc_fit_warnings = {"Isomap": _iso_warnings, "LLE": _lle_warnings}
    nc_warning_methods = [_m for _m, _w in nc_fit_warnings.items() if _w]

    # Two pairs of the ten are one protein in two alignments: capsid and
    # capsid-polinto, and pATPase and pATPase-polinto.  The -polinto alignments
    # were built with the Polinton sequences that root the Nucleocytoviricota tree,
    # and the restriction to the 49 shared taxa removes those sequences, so the two
    # alignments of a pair hold the same proteins, aligned and trimmed
    # differently.  Each reading is the share of a point's 15 nearest neighbors
    # that come from the other alignment of its pair, measured once in the plane
    # and once in tree space.  The reading runs from the smaller cloud of the
    # pair toward the larger, because the reverse direction is bounded by the
    # size ratio rather than by geometry.
    _NBR_K = 15
    _nbr_map = np.argsort(squareform(pdist(nc_tsne)), axis=1)[:, 1:_NBR_K + 1]
    _nbr_tree = np.argsort(D_ncldv, axis=1)[:, 1:_NBR_K + 1]

    nc_alignment_pairs = (("capsid-polinto", "capsid"), ("pATPase-polinto", "pATPase"))

    def _sibling_share(small, large, nbr):
        return float((nc_sub_gene[nbr[nc_sub_gene == small]] == large).mean())

    nc_pair_map = {_s: _sibling_share(_s, _l, _nbr_map) for _s, _l in nc_alignment_pairs}
    nc_pair_tree = {_s: _sibling_share(_s, _l, _nbr_tree) for _s, _l in nc_alignment_pairs}

    _triu = np.triu_indices(len(D_ncldv), 1)
    _dd = D_ncldv[_triu]

    def _ev(X):
        return (float(trustworthiness(D_ncldv, X, n_neighbors=15, metric="precomputed")),
                float(pearsonr(pdist(X), _dd)[0]))

    # LLE reads feature vectors rather than distances, so it takes the
    # split-coordinate embedding directly.
    nc_method_rows = [
        ("Isomap", *_ev(_Xiso)),
        ("LLE", *_ev(_Xlle)),
        ("Classical scaling", *_ev(_Xcmds)),
        ("t-SNE", *_ev(nc_tsne)),
        ("t-SNE, random start, perplexity 50", *_ev(nc_tsne_default)),
    ]
    _d90 = int(np.searchsorted(nc_id_cum, 0.9) + 1)
    _warns = ("%s warns" if len(nc_warning_methods) == 1 else "%s warn")
    _warns = _warns % ", ".join(nc_warning_methods)
    mo.md(
        "| method | trustworthiness (local) | global R |" + chr(10) + "|---|---|---|" + chr(10)
        + chr(10).join("| %s | %.3f | %.3f |" % r for r in nc_method_rows) + chr(10) + chr(10)
        + "No plane preserves both the local and the global structure of this cloud.  Two axes "
        "hold %.0f%% of the variance and %d axes are needed for 90%%.  t-SNE scores highest on "
        "the local measure and classical scaling on the global one, which is the trade-off the "
        "two columns record.  The objective here is topology, so the t-SNE map is the one "
        "retained.  It starts from the classical-scaling coordinates, with perplexity %d "
        "and learning rate n/12, settings chosen to keep the global structure (Kobak and "
        "Berens 2019; Belkina et al. 2019).  Against the default settings, in the last row, "
        "they raise the global correlation from %.3f to %.3f, and the local measure moves "
        "from %.3f to %.3f."
        % (100 * nc_id_cum[1], _d90, TSNE_PERPLEXITY,
           nc_method_rows[-1][2], nc_method_rows[-2][2],
           nc_method_rows[-1][1], nc_method_rows[-2][1]) + chr(10) + chr(10)
        + "Of the %d methods in the table, %s on this cloud.  Each method assumes something "
        "about the data, so a method that fails identifies an assumption the cloud does not "
        "satisfy." % (len(nc_method_rows), _warns)
        + chr(10) + chr(10)
        + "Isomap assumes the points sample one connected manifold, and rebuilds distance "
        "by walking a k-nearest-neighbor graph.  Whether that graph is connected is a "
        "property of the cloud and is testable on its own: at k = %d it has %d components, "
        "and it joins into one piece only at k = %d, which is %.0f%% of the cloud and no "
        "longer a neighborhood.  No k is both local and connected, so the assumption fails "
        "at every scale rather than at the one chosen here.  scikit-learn completes the "
        "graph before fitting and raises %s, which makes both numbers in the Isomap row "
        "describe the completed graph rather than the data.  The cloud is a set of separated "
        "regions rather than one sampled manifold, and the component composition above shows "
        "that those regions do not correspond one to a gene."
        % (nc_knn_k, nc_components, nc_knn_connected,
           100 * nc_knn_connected / len(D_ncldv), " and ".join(nc_fit_warnings["Isomap"]))
        + chr(10) + chr(10)
        + "t-SNE makes the opposite assumption.  It requires only that near points stay "
        "near, places every point in the plane whether or not a path to it exists, and "
        "therefore cannot report the disconnection Isomap encountered.  That limits what it "
        "can be read for.  It does preserve the neighborhoods it optimizes.  Two pairs of "
        "the ten genes are one protein in two alignments, one of them built with the Polinton "
        "outgroup, whose sequences the restriction to shared taxa removes.  Among the %d "
        "nearest neighbors of a %s point, %.1f%% are %s in the plane against %.1f%% in tree "
        "space, and for %s and %s the values are %.1f%% and %.1f%%.  %s  The distances "
        "between well-separated groups on a t-SNE map need not reflect tree distance "
        "(Wattenberg et al. 2016), so the map is read for which genes lie near one "
        "another and not for how far apart they are."
        % (_NBR_K, nc_alignment_pairs[0][0], 100 * nc_pair_map[nc_alignment_pairs[0][0]],
           nc_alignment_pairs[0][1], 100 * nc_pair_tree[nc_alignment_pairs[0][0]],
           nc_alignment_pairs[1][0], nc_alignment_pairs[1][1],
           100 * nc_pair_map[nc_alignment_pairs[1][0]],
           100 * nc_pair_tree[nc_alignment_pairs[1][0]],
           "In tree space the two alignments of each protein give largely separate "
           "clouds of trees, but the map mixes them more than tree space does, so the "
           "interleaving of the two clouds on the map overstates how alike their trees are."
           if max(nc_pair_map[_s] / max(nc_pair_tree[_s], 1e-9)
                  for _s, _l in nc_alignment_pairs) > 1.5 else
           "The plane places the two alignments of each protein about as close as tree "
           "space does, so how near they appear on the map is a property of the data and "
           "not of the projection: two alignments of the same proteins give largely "
           "separate clouds of trees.")
    )
    return nc_method_rows, nc_tsne, nc_tsne_default


@app.cell
def tsne_faithfulness(
    D_ncldv,
    faithfulness,
    mds,
    mo,
    nc_id_cum,
    nc_method_rows,
    nc_sub_gene,
    nc_tsne,
    nc_tsne_default,
    nc_twonn,
    np,
    plt,
    save_figure,
):
    # How much of the cloud's neighborhood structure the retained map keeps, and
    # where it fails.  neighbor_rank is the per-point mean true rank of the
    # neighbors the map puts around a point: ideal_rank where the map is faithful,
    # large where it has folded distant trees together.  Ref: venna2001neighborhood.
    nc_faith = faithfulness(D_ncldv, nc_tsne, k=15)
    # The same measures for the default settings, to state what the retained
    # settings cost at the local scale.
    _faith_default = faithfulness(D_ncldv, nc_tsne_default, k=15)

    _rank = nc_faith.neighbor_rank
    _ideal = nc_faith.ideal_rank
    _trust = {_r[0]: _r[1] for _r in nc_method_rows}
    _genes = sorted(set(nc_sub_gene.tolist()))
    _gcol = {_g: plt.cm.tab10(_n % 10) for _n, _g in enumerate(_genes)}
    _by_gene = {_g: float(_rank[nc_sub_gene == _g].mean()) for _g in _genes}
    _worst = max(_by_gene, key=_by_gene.get)
    _best = min(_by_gene, key=_by_gene.get)
    _spread = _by_gene[_worst] / max(_by_gene[_best], 1e-9)
    _weaker = ("trustworthiness" if nc_faith.trustworthiness <= nc_faith.continuity
               else "continuity")

    # The same measures on the classical-scaling map, the other end of the
    # trade-off in the method table.
    _cmds = mds(D_ncldv, dim=2)
    _faith_cmds = faithfulness(D_ncldv, _cmds, k=15)

    # Two maps in rows, t-SNE and classical scaling, and two colorings in columns,
    # gene and neighbor rank.  The four panels have the same size, each map at
    # equal aspect within its box.  The rank panels share one logarithmic color
    # scale, from a faithful neighborhood to RANK_TOP.
    RANK_TOP = 1000
    from matplotlib.colors import LogNorm as _LogNorm
    _norm = _LogNorm(vmin=_ideal, vmax=RANK_TOP)
    _maps = [("t-SNE", nc_tsne, nc_faith), ("classical scaling", _cmds, _faith_cmds)]
    _fig, _ax = plt.subplots(2, 2, figsize=(12, 10.5))
    for _row, (_name, _X, _f) in zip(_ax, _maps):
        for _g in _genes:
            _m = nc_sub_gene == _g
            _row[0].scatter(_X[_m, 0], _X[_m, 1], s=5, color=_gcol[_g], label=_g,
                            edgecolor="none")
        _row[0].set_title("%s, by gene" % _name, fontsize=10)
        _o = np.argsort(-_f.neighbor_rank)   # the most faithful points drawn on top
        _sc = _row[1].scatter(_X[_o, 0], _X[_o, 1], c=_f.neighbor_rank[_o], cmap="viridis_r",
                              norm=_norm, s=5, edgecolor="none")
        _row[1].set_title("%s, mean tree rank of map neighbors (mean %.1f)"
                          % (_name, float(_f.neighbor_rank.mean())), fontsize=10)
    _ax[0][0].legend(fontsize=7, markerscale=2.0, ncol=2, loc="best", framealpha=0.6)
    for _a in _ax.flat:
        _a.set_aspect("equal", adjustable="datalim")
        _a.set_xticks([]); _a.set_yticks([])
    _fig.subplots_adjust(left=0.02, right=0.88, wspace=0.06, hspace=0.12)
    # One color bar for the rank column, beside it, at half its height.
    _top, _bot = _ax[0][1].get_position(), _ax[1][1].get_position()
    _cax = _fig.add_axes([_top.x1 + 0.015, _bot.y0 + 0.25 * (_top.y1 - _bot.y0), 0.015,
                          0.5 * (_top.y1 - _bot.y0)])
    _cb = _fig.colorbar(_sc, cax=_cax, extend="max",
                        label="mean tree rank of map neighbors")
    _ticks = [_ideal] + [_t for _t in (20, 50, 100, 300, 1000) if _t <= RANK_TOP]
    _cb.set_ticks(_ticks)
    _cb.set_ticklabels(["%g" % _t for _t in _ticks])
    _cb.minorticks_off()
    save_figure(_fig, "ncldv-ordination-neighbor-rank")

    mo.vstack([mo.md(
        "The projection preserves neighborhood structure: **trustworthiness %.3f, "
        "continuity %.3f** at k = %d.  The %s score is the lower of the two, so the larger "
        "error is %s.  "
        "Against the methods other than t-SNE in the table above, the retained map scores "
        "highest on trustworthiness, at %.3f against %.3f for the best of the others."
        % (nc_faith.trustworthiness, nc_faith.continuity, nc_faith.k,
           _weaker,
           "the introduction of proximities the data does not hold, which a reader has no "
           "way to distinguish from real ones"
           if _weaker == "trustworthiness" else
           "the separation of neighbors the data does hold",
           _trust["t-SNE"], max(_v for _k2, _v in _trust.items()
                                if not _k2.startswith("t-SNE")))
        + chr(10) + chr(10)
        + "The right column locates the distortion rather than summarizing it.  A faithful "
        "point reads %.1f, the mean rank of a true neighborhood.  On the t-SNE map the cloud reads "
        "%.1f on average and %.0f at worst, and %.1f%% of map neighbors come from "
        "beyond true rank %d.  Per gene the mean runs from %.1f (%s) to %.1f (%s), "
        "a factor of %.1f, %s."
        % (_ideal, float(_rank.mean()), float(_rank.max()),
           100 * nc_faith.false_neighbor_rate, nc_faith.k,
           _by_gene[_best], _best, _by_gene[_worst], _worst, _spread,
           "so the distortion is distributed evenly across the genes"
           if _spread < 2.0 else
           "so most of it is concentrated in %s" % _worst)
        + "  On the classical-scaling map the cloud reads %.1f on average, and %.1f%% of "
        "map neighbors come from beyond true rank %d."
        % (float(_faith_cmds.neighbor_rank.mean()), 100 * _faith_cmds.false_neighbor_rate,
           _faith_cmds.k)
        + chr(10) + chr(10)
        + "The settings that keep the global structure cost some of the local structure.  "
        "With the default settings the mean rank is %.1f and %.1f%% of map neighbors come "
        "from beyond true rank %d, against %.1f and %.1f%% for the retained map."
        % (float(_faith_default.neighbor_rank.mean()),
           100 * _faith_default.false_neighbor_rate, nc_faith.k,
           float(_rank.mean()), 100 * nc_faith.false_neighbor_rate)
        + chr(10) + chr(10)
        + "The projection preserves neighborhoods and not distances, so separations on it "
        "carry no quantitative reading: the global correlation is %.3f, which is what the "
        "local fidelity above costs.  Classical scaling reverses the two, at %.3f global "
        "against %.3f local.  Neither plane holds both: each gene's cluster is locally about "
        "%.1f-dimensional by the two-NN estimate, but the clusters lie apart along many "
        "directions, and two axes account for only %.0f%% of the variance."
        % (dict((_r[0], _r[2]) for _r in nc_method_rows)["t-SNE"],
           dict((_r[0], _r[2]) for _r in nc_method_rows)["Classical scaling"],
           _trust["Classical scaling"], nc_twonn, 100 * nc_id_cum[1])
    ), _fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reading the distortion

    The right panel is the t-SNE projection of the whole marker cloud.  The left column
    shows the elites of each gene on its own chart, where the distance of each tree to the
    three anchor trees is kept.  Marker color is the gene and opacity is the
    log-likelihood.  On each chart the dashed triangle joins the three anchor trees, and
    the scale bar gives its size in tree distance.

    The graticule is a set of lines of constant barycentric coordinate on the chart of
    each gene, at the step that the legend gives, drawn only where the gene has elites.
    The same lines are drawn on the chart and on the map.  A point of a line is placed on
    the map by a weighted average of the map positions of the elites of the gene nearest
    to it on the chart.  Where the lines on the map keep the mesh of the chart, the
    projection keeps the coordinates of the chart.  Where the lines cross or fold, trees
    that are apart on the chart lie together on the map.  Where a line crosses a gap,
    trees that are adjacent on the chart lie apart on the map.

    Each anchor tree is placed on the map from its nearest elites.  The edges of the
    triangles are not drawn on the map.  The trees between the anchors of two genes are
    poor trees for each gene, so no survey finds elites there, and the map has no
    position for them.
    """)
    return


@app.cell
def chart_landmark_map(
    nc_metric,
    nc_sub,
    nc_sub_gene,
    nc_sub_trees,
    nc_survey,
    nc_tsne,
    np,
    plt,
    project_landmarks,
    save_figure,
    split_coordinates,
):

    # Each dash and each gap of a chart edge spans 1/SEGMENTS_PER_UNIT of tree
    # distance, so a dash and a gap together span 0.1.
    SEGMENTS_PER_UNIT = 20.0
    _REF = 0.5   # tree distance of the legend samples and scale bar

    _charts = nc_survey.framework.charts
    # The chart each gene was surveyed on, from the survey index.
    _gene_chart = {_r["gene"]: int(_r["chart"])
                   for _r in nc_survey.index().iter_rows(named=True)}
    # The small charts in two columns, each -polinto alignment beside the other
    # alignment of its protein, then the rest in chart order.
    _pairs = [_g for _p in (("capsid", "capsid-polinto"), ("pATPase", "pATPase-polinto"))
              for _g in _p]
    _genes = _pairs + sorted((_g for _g in _gene_chart if _g not in _pairs),
                             key=lambda _g: (_gene_chart[_g], _g))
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
    _alabels = list(_atrees)
    # Cloud and anchors in one call, so both land in the same basis: the columns
    # run over the union of their splits.  split_coordinates reads the topology
    # weight from the metric, where writing the concatenation out by hand fixes it
    # at one value.
    _coords = split_coordinates(
        nc_sub_trees + [_atrees[_l] for _l in _alabels], nc_metric)
    _cloudC = _coords[:len(nc_sub_trees)]
    _anchC = {_l: _coords[len(nc_sub_trees) + _i] for _i, _l in enumerate(_alabels)}
    # The anchors are placed with project_landmarks, at a kernel width fixed from
    # the distance of each anchor to its nearest elite.
    _anchor_rows = np.array([_anchC[_l] for _l in _alabels])
    _SIGMA = float(np.median([np.sqrt(((_cloudC - _c) ** 2).sum(1)).min()
                              for _c in _anchor_rows]))
    def _place_many(_cs):
        return project_landmarks(nc_tsne, _cloudC, np.atleast_2d(_cs), sigma=_SIGMA)
    anchor_xy = dict(zip(_alabels, _place_many(_anchor_rows)))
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

    # The graticule: on each gene's chart, the lines of constant barycentric
    # coordinate, every GRATICULE_STEP, over the region the gene's elites cover.
    # The same lines are drawn on the chart and on the map.  A point of a line is
    # carried onto the map by a Gaussian-weighted average of the map positions of
    # the gene's elites nearest it on the chart.  The width of the Gaussian is
    # GRATICULE_WIDTH times the median distance from an elite to its nearest
    # neighbor on the chart.  A point with fewer than GRATICULE_SUPPORT elites
    # within that width is left out, so a line stops where the gene has no elites.
    GRATICULE_STEP = 0.2
    GRATICULE_WIDTH = 4.0
    GRATICULE_SUPPORT = 5
    GRATICULE_NEIGHBORS = 40
    from scipy.spatial import cKDTree as _cKDTree
    def _dark(_g):
        # The gene's color, darkened so its graticule shows over its elites.
        return tuple(0.6 * _x for _x in _gcol[_g][:3])
    def _graticule(_B, _corners, _Ymap):
        """Lines of constant barycentric coordinate for one gene, as pairs of
        (chart-plane polyline, map polyline), with NaN where a line has no support."""
        _xy = _B @ _corners
        _tree = _cKDTree(_xy)
        _h = float(np.median(_tree.query(_xy, k=2)[0][:, 1]))
        _wid = GRATICULE_WIDTH * _h
        _k = min(GRATICULE_NEIGHBORS, len(_xy))
        _lines = []
        for _f in range(3):
            _o = (_f + 1) % 3; _r = 3 - _f - _o
            _c0 = np.ceil(_B[:, _f].min() / GRATICULE_STEP) * GRATICULE_STEP
            for _c in np.arange(_c0, _B[:, _f].max(), GRATICULE_STEP):
                _t = np.linspace(_B[:, _o].min(), _B[:, _o].max(), 150)
                _b = np.zeros((len(_t), 3))
                _b[:, _f] = _c; _b[:, _o] = _t; _b[:, _r] = 1 - _c - _t
                _pts = _b @ _corners
                _ok = np.array([len(_n) >= GRATICULE_SUPPORT
                                for _n in _tree.query_ball_point(_pts, _wid)])
                _d, _i = _tree.query(_pts, k=_k)
                _w = np.exp(-(_d / _wid) ** 2) + 1e-300
                _w /= _w.sum(1, keepdims=True)
                _onmap = np.einsum("nk,nkd->nd", _w, _Ymap[_i])
                _pts = _pts.copy(); _pts[~_ok] = np.nan; _onmap[~_ok] = np.nan
                _lines.append((_pts, _onmap))
        return _lines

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
        _scatter_sorted(_ax_t, nc_tsne[_m], _g, _sub_logL[_m], 15)
    _map_width = float(np.ptp(nc_tsne, axis=0).max())
    # Each gene's graticule, computed once and drawn on its chart and on the map.
    _gene_lines = {}
    for _g in _genes:
        _ci = _gene_chart[_g]; _a = _charts[_ci].anchors
        _corners = np.array([_triP[_ci][_x] for _x in _a])
        _m = nc_sub_gene == _g
        _l1 = _fr["lam1"].to_numpy()[_m]; _l2 = _fr["lam2"].to_numpy()[_m]
        _gene_lines[_g] = _graticule(np.c_[_l1, _l2, 1 - _l1 - _l2], _corners, nc_tsne[_m])
        for _pts, _onmap in _gene_lines[_g]:
            _ax_t.plot(_onmap[:, 0], _onmap[:, 1], color=_dark(_g), lw=0.9, alpha=0.9, zorder=3)
    # An anchor within a short distance of one already labeled takes its label
    # below its marker, so that the two labels do not overlap.
    _labeled = []
    for _l in _atrees:
        _pt = anchor_xy[_l]
        _ax_t.scatter([_pt[0]], [_pt[1]], s=36, marker="o", color="white", edgecolor="0.1", lw=0.7, zorder=5)
        _crowded = any(np.linalg.norm(_pt - _q) < 0.06 * _map_width for _q in _labeled)
        _ax_t.annotate(_l, _pt, fontsize=11, xytext=(3, -12) if _crowded else (3, 3),
                       textcoords="offset points", zorder=6, color="0.1")
        _labeled.append(_pt)
    #_ax_t.set_title("t-SNE map of the marker cloud", fontsize=11)
    _ax_t.set_aspect("equal"); _ax_t.set_xticks([]); _ax_t.set_yticks([])
    for _sp in _ax_t.spines.values():
        _sp.set_visible(False)

    # The legend, at fixed figure coordinates in the lower right corner.  Its data
    # coordinates are inches, so that a length in it is drawn at the scale of the
    # small charts: each sample line and the scale bar are _REF units of tree
    # distance long, with the dashes of the charts.
    _legpos = [0.755, 0.02, 0.235, 0.19]
    _fw, _fh = _fig.get_size_inches()
    _lw_in, _lh_in = _legpos[2] * _fw, _legpos[3] * _fh
    _leg = _fig.add_axes(_legpos)
    _leg.set_xlim(0, _lw_in); _leg.set_ylim(0, _lh_in)
    _leg.set_xticks([]); _leg.set_yticks([])
    _leg.patch.set_facecolor("white"); _leg.patch.set_alpha(0.9)
    for _sp in _leg.spines.values():
        _sp.set_edgecolor("0.75"); _sp.set_linewidth(0.5)
    _p0 = _gs[0, 0].get_position(_fig)
    _inch_per_unit = min(_p0.width * _fw, _p0.height * _fh) / (2 * _hw)
    _refseg = int(round(_REF * SEGMENTS_PER_UNIT))
    _x0 = 0.15
    _x1 = _x0 + _REF * _inch_per_unit
    _xs = np.linspace(_x0, _x1, _refseg + 1)
    _lblx = _x1 + 0.15
    _rows = np.linspace(_lh_in - 0.2, 0.55, len(_charts) + 2)
    for _ci, _ch in enumerate(_charts):
        _y = _rows[_ci]
        for _si in range(0, _refseg, 2):
            _leg.plot([_xs[_si], _xs[_si + 1]], [_y, _y], color=_tcol[_ci], lw=1.6,
                      alpha=0.9, solid_capstyle="butt")
        _leg.text(_lblx, _y, "/".join(_ch.anchors), fontsize=8, va="center", color="0.2")
    _yd = _rows[len(_charts)]
    _leg.plot([_x0, _x1], [_yd, _yd], color="0.3", lw=0.7)
    _leg.text(_lblx, _yd, "chart grid ($\\lambda$=$\\Delta$%g)" % GRATICULE_STEP, fontsize=8,
              va="center", ha="left", color="0.15")
    _yc = _rows[len(_charts) + 1]
    _leg.plot([_x0, _x1], [_yc, _yc], color="0.15", lw=1.1)
    for _xx in (_x0, _x1):
        _leg.plot([_xx, _xx], [_yc, _yc + 0.04], color="0.15", lw=1.1)
    _leg.text(_lblx, _yc, "%g of $d$ on the charts, %g per dash and gap"
              % (_REF, 2 / SEGMENTS_PER_UNIT), fontsize=8, va="center", ha="left", color="0.15")
    # The metric on a line of its own, centered at the bottom.
    def _coef(_v):
        # A metric weight as a small fraction, for the equation in the legend.
        from fractions import Fraction as _Fraction
        _f = _Fraction(_v).limit_denominator(100)
        return "%d" % _f.numerator if _f.denominator == 1 else \
            r"\frac{%d}{%d}" % (_f.numerator, _f.denominator)
    _leg.text(_lw_in / 2, 0.14, r"$d^2 = %s\,(1 - B/\sqrt{AC}) + %s\,\mathrm{RF}/(2m-6)$"
              % (_coef(1 - nc_metric.w), _coef(nc_metric.w)),
              fontsize=8, va="baseline", ha="center", color="0.25")

    # ten anchor-plane charts on a shared global-metric scale
    for _idx, _g in enumerate(_genes):
        _ax = _fig.add_subplot(_gs[_idx // 2, _idx % 2])
        _ci = _gene_chart[_g]; _ch = _charts[_ci]; _P = _triP[_ci]
        _a = _ch.anchors
        _m = _fr["gene"].to_numpy() == _g
        _l1 = _fr["lam1"].to_numpy()[_m]; _l2 = _fr["lam2"].to_numpy()[_m]
        _l3 = 1 - _l1 - _l2
        _xy = _l1[:, None] * _P[_a[0]] + _l2[:, None] * _P[_a[1]] + _l3[:, None] * _P[_a[2]]
        _scatter_sorted(_ax, _xy, _g, _fr["logL"].to_numpy()[_m], 1)
        for _i in range(3):
            _e0, _e1 = _a[_i], _a[(_i + 1) % 3]
            _poly = np.linspace(_P[_e0], _P[_e1], _nseg(_e0, _e1) * 2 + 1)
            _dash(_ax, _poly, _nseg(_e0, _e1), 2, _tcol[_ci], _lw=0.9, _al=0.85)
        for _pts, _onmap in _gene_lines[_g]:
            _ax.plot(_pts[:, 0], _pts[:, 1], color=_dark(_g), lw=0.6, alpha=0.9, zorder=3)
        for _pp in _P.values():
            _ax.scatter([_pp[0]], [_pp[1]], s=12, marker="o", color="white", edgecolor="0.1", lw=0.5, zorder=5)
        _cx, _cy = _cent[_ci]
        _ax.set_xlim(_cx - _hw, _cx + _hw); _ax.set_ylim(_cy - _hw, _cy + _hw)
        _ax.set_aspect("equal"); _ax.set_xticks([]); _ax.set_yticks([])
        for _sp in _ax.spines.values():
            _sp.set_visible(False)
        _ax.set_title(_g, fontsize=11, color=_gcol[_g], pad=1)

    save_figure(_fig, "ncldv-ordination-map")
    return


if __name__ == "__main__":
    app.run()
