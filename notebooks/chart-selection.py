import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Chart selection

    Which anchor charts should the survey use?  This notebook answers that, and its
    output, a set of charts each with the genes to illuminate on it, drives the other
    two notebooks: `illumination.py` runs the surveys and `ordination.py` assembles the
    map.

    Two questions shape the choice:

    1. **For each gene, which chart illuminates it best?**  A gene's landscape should
       sit on a well-conditioned anchor triangle (high triangle quality) with a small
       out-of-plane residual, whether or not the gene is one of that triangle's anchors.
    2. **Taken together, which set of charts and genes gives the best ordination?**  The
       charts must cover every gene and assemble into a faithful shared map.

    Once these are settled, illumination and ordination run on rails.

    *Work in progress.  This notebook first collects the chart-selection material moved
    out of `illumination.py` and `ordination.py` (the anchor-graph flattening analysis,
    the triangle-quality and out-of-plane-ratio scoring, and the minimal-triangulation
    and MDS diagnostics), then reworks the useful pieces into a single clean narrative
    around the two questions above and discards the dead ends.*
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
        load_alignment,
        mo,
        nj_tree,
        np,
        plt,
    )


@app.cell
def _(AnchorTriangle, Path, TaxonTable, load_alignment, mo, nj_tree):
    import itertools
    from hifuku.substitution import lg
    from hifuku.anchor_triangle import triangle_quality

    nc_dir = Path("notebooks/data/ncldv_markers")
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

    # Write each alignment restricted to the shared taxa, so the anchors and the
    # surveyed trees live on one common leaf set, then load and NJ them.
    nc_core = nc_dir / "core"; nc_core.mkdir(exist_ok=True)
    for m in nc_markers:
        (nc_core / f"{m}.faa").write_text("".join(f">{t}\n{nc_fa[m][t]}\n" for t in nc_common))
    nc_tt = TaxonTable()
    nc_alns = {m: load_alignment(str(nc_core / f"{m}.faa"), nc_tt) for m in nc_markers}
    nc_nj = {m: nj_tree(a, nc_tt) for m, a in nc_alns.items()}

    nc_scores = []
    for trio in itertools.combinations(nc_markers, 3):
        try:
            t = AnchorTriangle.from_anchors(*(nc_nj[g] for g in trio))
            nc_scores.append((triangle_quality(t.P1, t.P2, t.P3)[0],
                              min(t.qual[0, 1], t.qual[0, 2], t.qual[1, 2]), trio))
        except ValueError:
            pass
    nc_scores.sort(key=lambda r: -r[0])
    mo.md("**%d markers, %d shared taxa. Top triads by triangle quality Q** (of %d valid):\n\n"
          % (len(nc_markers), len(nc_common), len(nc_scores))
          + "| Q | B_frac | triad |\n|---|---|---|\n"
          + "\n".join("| %.3f | %.2f | %s |" % (Q, bf, ", ".join(tr)) for Q, bf, tr in nc_scores[:8]))
    return itertools, nc_markers, nc_nj, triangle_quality


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Which chart illuminates each gene best?

    A gene is best illuminated on a well-conditioned anchor plane that passes through
    the region of tree space that contains most of its high-likelihood trees. A gene's
    neighbor joining tree almost always found within that region. Anchor planes that
    pass near a gene's neighbor joining tree are necessary, and can be guaranteed to
    include the tree outright if one of the anchors *is* the that tree.

    Triangle quality Q measures the conditioning: it is the
    ratio of the smaller to the larger spread of the three anchors, so a compact,
    near-equilateral triangle scores high and a thin or near-collinear one scores
    low.  Out-of-plane fit measures the closeness: the gene's neighbor-joining tree
    is projected onto the triangle, and the residual z is its distance from the
    plane, reported relative to the triangle's size as a z-ratio.

    Because good triangles may overlap, the chart need not be anchored by the gene
    itself.  A gene that is a vertex of a good triangle charts there with z = 0, and
    among those it takes the highest-quality one.  A gene that anchors no good
    triangle takes the good triangle whose plane its tree lies closest to.  A weak
    or saturated marker is therefore still surveyable: it is dropped into a strong
    triangle it is not part of.
    """)
    return


@app.cell
def _(AnchorTriangle, itertools, mo, nc_markers, nc_nj, triangle_quality):
    from hifuku.anchor_triangle import barycentric

    # "Good" charts clear this quality floor.  Tunable: the metric validity floor
    # (ANCHOR_Q_MIN) is lower, so this keeps only the well-conditioned triangles a
    # gene can be dropped into.
    Q_GOOD = 0.30

    # Every valid three-anchor triangle, with its quality Q and mean anchor distance.
    cs_tris = {}
    for _trio in itertools.combinations(nc_markers, 3):
        try:
            _t = AnchorTriangle.from_anchors(*(nc_nj[_g] for _g in _trio))
        except ValueError:
            continue
        _Q = triangle_quality(_t.P1, _t.P2, _t.P3)[0]
        _md = (_t.dist[0, 1] + _t.dist[0, 2] + _t.dist[1, 2]) / 3.0
        cs_tris[_trio] = (_t, _Q, _md)
    cs_good = {tr: v for tr, v in cs_tris.items() if v[1] >= Q_GOOD}

    def _zratio(gene, trio):
        # Out-of-plane residual of the gene's NJ tree, relative to the chart's size.
        _t, _Q, _md = cs_tris[trio]
        _s = [float(_t.tree_metric(nc_nj[gene], _a)[0]) for _a in (_t.r1, _t.r2, _t.r3)]
        _, _z = barycentric(_s[0], _s[1], _s[2], _t)
        return _z / _md

    # For each gene, pick its best chart.  Vertex of a good triangle -> chart there
    # (z = 0), highest-quality such triangle.  Vertex of none -> nearest good plane.
    gene_charts = {}
    _rows = []
    for _g in nc_markers:
        _vgood = [tr for tr in cs_good if _g in tr]
        if _vgood:
            _best = max(_vgood, key=lambda tr: cs_good[tr][1])
            _case, _z = "anchor", 0.0
        else:
            _best = min(cs_good, key=lambda tr: _zratio(_g, tr))
            _case, _z = "off-plane", _zratio(_g, _best)
        gene_charts[_g] = _best
        _rows.append((_g, _case, _best, cs_good[_best][1], _z))

    cs_charts = {}
    for _g, _c, _tr, _Q, _z in _rows:
        cs_charts.setdefault(_tr, []).append(_g)

    mo.md(
        "**Per-gene chart selection** (Q_GOOD = %.2f, %d good triangles of %d valid).  "
        "Each gene takes the highest-quality triangle it anchors, or the nearest good "
        "plane if it anchors none." % (Q_GOOD, len(cs_good), len(cs_tris))
        + "\n\n| gene | case | chart (anchors) | Q | z-ratio |\n|---|---|---|---|---|\n"
        + "\n".join("| %s | %s | %s | %.3f | %.3f |" % (_g, _c, "+".join(_tr), _Q, _z)
                    for _g, _c, _tr, _Q, _z in _rows)
        + "\n\n**%d distinct charts** cover all %d genes:\n\n" % (len(cs_charts), len(nc_markers))
        + "\n".join("- **%s** -> %s" % ("+".join(tr), ", ".join(gs)) for tr, gs in cs_charts.items())
    )
    return barycentric, cs_charts, cs_good, cs_tris


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Which set of charts gives the best ordination?

    Section 1 chooses a chart for each gene, but the charts must also assemble into
    one shared map.  The ten marker trees form a complete graph, with an edge for
    every pairwise tree-distance, and a single 2D layout of that graph is the best
    one flat map can do for all the genes at once.  How faithfully the whole set
    flattens sets a floor on any ordination, and it decides whether many small
    charts should stay separate or consolidate.  This is offline analysis on the NJ
    trees; it does not require the survey engine.
    """)
    return


@app.cell
def _(mo, nc_markers, nc_nj, np):
    # Shared input: the complete weighted anchor graph.
    from hifuku.metric import CBSMetric

    ag_w = 0.5  # topology weight in [0,1] for the anchor-graph metric
    ag_markers = list(nc_markers)
    ag_trees = [nc_nj[m] for m in ag_markers]
    ag_metric = CBSMetric.for_anchors(ag_trees, w=ag_w)   # normalizers from all anchors

    ag_n = len(ag_trees)
    ag_D = np.zeros((ag_n, ag_n))   # pairwise tree-distance
    ag_B = np.eye(ag_n)             # pairwise B_frac reliability (1 on the diagonal)
    for _i in range(ag_n):
        for _j in range(_i + 1, ag_n):
            _s, _q = ag_metric(ag_trees[_i], ag_trees[_j])
            ag_D[_i, _j] = ag_D[_j, _i] = _s
            ag_B[_i, _j] = ag_B[_j, _i] = _q

    mo.md(
        f"Complete graph: **{ag_n} anchors**, {ag_n*(ag_n-1)//2} edges. "
        f"Metric w={ag_w:g}, normalizers from all anchors. "
        f"Distance {ag_D[ag_D>0].min():.2f}–{ag_D.max():.2f}, "
        f"B_frac {ag_B[ag_B<1].min():.2f}–{ag_B[ag_B<1].max():.2f}."
    )
    return ag_B, ag_D, ag_markers, ag_n


@app.cell
def _(np):
    # Embedding + distortion helpers for the anchor graph (offline analysis).
    from hifuku.utils import shepard_grid

    def ag_cmds(D, dim=2):
        _n = D.shape[0]; _J = np.eye(_n) - 1.0 / _n
        _B = -0.5 * _J @ (D ** 2) @ _J
        _w, _V = np.linalg.eigh(_B); _i = np.argsort(_w)[::-1][:dim]
        return _V[:, _i] * np.sqrt(np.clip(_w[_i], 0, None))

    def ag_smacof(D, W, X0=None, it=500, eps=1e-10):
        # Weighted stress majorization -> 2D positions honoring the W>0 edges.
        X = ag_cmds(D) if X0 is None else X0.copy()
        _V = -W.copy(); np.fill_diagonal(_V, 0); np.fill_diagonal(_V, -_V.sum(1))
        _Vp = np.linalg.pinv(_V)
        def _stress(X):
            _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
            return 0.5 * (W * (_Dx - D) ** 2).sum()
        _s = _stress(X)
        for _ in range(it):
            _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
            with np.errstate(divide="ignore", invalid="ignore"):
                _r = np.where(_Dx > 1e-9, W * D / _Dx, 0.0)
            _Bm = -_r; np.fill_diagonal(_Bm, 0); np.fill_diagonal(_Bm, -_Bm.sum(1))
            X = _Vp @ (_Bm @ X); _s2 = _stress(X)
            if abs(_s - _s2) < eps * (1 + _s): break
            _s = _s2
        return X, _s

    def ag_edge_residuals(X, D):
        _iu = np.triu_indices(D.shape[0], 1)
        _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        return _iu, 0.5 * (X[_iu[0]] + X[_iu[1]]), (_Dx[_iu] - D[_iu]) / D[_iu]

    def ag_distortion_field(X, D, npix=200, pad=0.12, radius=None):
        # radius=None -> grid diagonal, so the field fills the whole plotting area.
        _iu, _mid, _res = ag_edge_residuals(X, D)
        _ex = X[:, 0].max() - X[:, 0].min(); _ey = X[:, 1].max() - X[:, 1].min()
        _px, _py = pad * _ex, pad * _ey
        _gx, _gy = np.meshgrid(
            np.linspace(X[:, 0].min() - _px, X[:, 0].max() + _px, npix),
            np.linspace(X[:, 1].min() - _py, X[:, 1].max() + _py, npix))
        if radius is None:
            radius = float(np.hypot(_ex + 2 * _px, _ey + 2 * _py))
        return _gx, _gy, shepard_grid(_mid, _res, _gx, _gy, radius=radius), _res

    return (ag_smacof,)


@app.cell
def _(ag_D, ag_n, ag_smacof, mo, np, plt):

    # CLASSICAL MDS (Torgerson/Gower) eigenvalue spectrum of the anchor-distance
    # matrix.  Double-center B = -1/2 J (D^2) J; its eigenvalues are the squared MDS
    # axis scales.  A PSD B (all eigenvalues >= 0) means D is a Euclidean distance
    # matrix (Schoenberg 1935); negative eigenvalues would measure non-Euclidean
    # (negative-type) content.  Either way the top-2 positive eigenvalues are all a
    # 2D chart can keep, so the spectrum sets the flattening floor without any solver.
    def _norm_stress(X, D, W):
        _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        return np.sqrt((W * (_Dx - D) ** 2).sum() / (W * D ** 2).sum())

    _J = np.eye(ag_n) - 1.0 / ag_n
    _B = -0.5 * _J @ (ag_D ** 2) @ _J
    _B = 0.5 * (_B + _B.T)                        # symmetrize against round-off
    _w, _V = np.linalg.eigh(_B)
    _order = np.argsort(_w)[::-1]
    mds_eig = _w[_order]                           # eigenvalues, descending
    _Vd = _V[:, _order]

    _pos_mass = np.clip(mds_eig, 0, None).sum()
    _absni = np.abs(mds_eig).sum()
    mds_negmass = float(np.abs(np.clip(mds_eig, None, 0).sum()) / _absni)   # non-Euclidean share
    mds_cum = np.cumsum(np.clip(mds_eig, 0, None)) / _pos_mass              # variance explained by k dims
    mds_frac2d = float(mds_cum[1])

    # Classical-MDS 2D coordinates (strain-optimal) vs SMACOF 2D (stress-optimal).
    mds_X = _Vd[:, :2] * np.sqrt(np.clip(mds_eig[:2], 0, None))
    _Wfull = 1.0 - np.eye(ag_n)
    mds_err = float(_norm_stress(mds_X, ag_D, _Wfull))              # classical MDS, distance stress
    _smacof_floor = float(_norm_stress(ag_smacof(ag_D, _Wfull)[0], ag_D, _Wfull))

    _fig, _ax = plt.subplots(1, 2, figsize=(12, 4.4))
    _idx = np.arange(1, ag_n + 1)
    _col = ["steelblue" if v >= 0 else "firebrick" for v in mds_eig]
    _ax[0].bar(_idx, mds_eig, color=_col, edgecolor="k", linewidth=0.4)
    _ax[0].axhline(0, color="k", lw=0.6)
    _ax[0].axvspan(0.5, 2.5, color="gold", alpha=0.25, zorder=0, label="kept (2D)")
    _ax[0].set_xlabel("eigenvalue rank"); _ax[0].set_ylabel("eigenvalue")
    _ax[0].set_title("Classical-MDS spectrum of ag_D\n(blue >= 0 Euclidean, red < 0 non-Euclidean)", fontsize=10)
    _ax[0].legend(fontsize=8)

    _ax[1].plot(_idx, mds_cum, "-o", ms=4, color="0.2")
    _ax[1].axvline(2, color="goldenrod", lw=6, alpha=0.4)
    _ax[1].axhline(0.9, color="0.6", ls=":", lw=1); _ax[1].text(ag_n, 0.905, "90%", ha="right", fontsize=8, color="0.4")
    _ax[1].axhline(mds_frac2d, color="steelblue", ls=":", lw=1)
    _ax[1].set_ylim(0, 1.02); _ax[1].set_xlabel("dimensions kept")
    _ax[1].set_ylabel("cumulative variance explained")
    _ax[1].set_title("Euclidean mass captured by a k-D chart", fontsize=10)
    plt.tight_layout()

    _dims_line = ", ".join("%dD %.0f%%" % (_k + 1, 100 * mds_cum[_k]) for _k in range(1, 5))
    _euclid = ("PSD: **ag_D is Euclidean-embeddable**, Schoenberg satisfied; non-Euclidean mass %.1f%%."
               % (100 * mds_negmass)) if mds_negmass < 1e-6 else \
              ("non-Euclidean mass **%.1f%%** (negative eigenvalues present)." % (100 * mds_negmass))
    mds_summary = mo.md(
        "### Classical-MDS spectrum: what actually limits the 2D chart\n\n"
        "- **Sign of the spectrum.** " + _euclid + " The obstruction here is *dimensional*, "
        "not curvature.\n"
        "- **Dimensionality floor.** Cumulative variance explained: " + _dims_line
        + ". Two axes hold only %.1f%%; a faithful embedding wants ~5 dimensions, so the "
          "plane discards several independent axes of tree disagreement.\n"
        "- **Strain vs stress.** The eigenvalue ratio is the classical-MDS (strain) floor; its "
        "2D map scores norm@ALL 45 = **%.3f**. SMACOF optimizes distances directly and reaches "
        "**%.3f**. Read the plane's inadequacy from the spectrum's rank, but take the achievable "
        "distance error from SMACOF, not from 1 - variance-explained."
        % (100 * mds_frac2d, mds_err, _smacof_floor)
    )
    mo.vstack([mds_summary, _fig])

    return mds_cum, mds_frac2d, mds_negmass


@app.cell
def _(ag_B, ag_D, ag_n, ag_smacof, itertools, mo, np):

    # DIAGNOSTIC: is the "stress ~0.001" a real flattening win, or an edge-count
    # artifact?  Raw SMACOF stress is summed only over the RETAINED edges, so
    # dropping edges lowers it mechanically.  A minimal rigid (Laman) graph keeps
    # exactly 2n-3 edges -- the isostatic count -- which a generic framework can
    # realize in the plane almost exactly, even for non-Euclidean inputs.  The
    # honest score is reconstruction error over ALL pairwise distances (the ones we
    # kept AND the ones we dropped), normalized so edge counts are comparable.
    from scipy.spatial import Delaunay as _Delaunay

    def _norm_stress(X, D, W):
        _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        return np.sqrt((W * (_Dx - D) ** 2).sum() / (W * D ** 2).sum())

    def _edges_to_W(edges):
        _W = np.zeros((ag_n, ag_n))
        for _i, _j in edges:
            _W[_i, _j] = _W[_j, _i] = 1.0
        return _W

    _bthr = float(np.median(ag_B[np.triu_indices(ag_n, 1)]))
    _W_b = ((ag_B >= _bthr) & ~np.eye(ag_n, dtype=bool)).astype(float)

    _Xf, _ = ag_smacof(ag_D, 1.0 - np.eye(ag_n))   # complete-graph MDS layout
    _dt = _Delaunay(_Xf); _edt = set()
    for _s in _dt.simplices:
        for _a in range(3):
            _i, _j = int(_s[_a]), int(_s[(_a + 1) % 3]); _edt.add((min(_i, _j), max(_i, _j)))

    _seed = max(itertools.combinations(range(ag_n), 3),
                key=lambda t: min(ag_B[t[0], t[1]], ag_B[t[0], t[2]], ag_B[t[1], t[2]]))
    _cov = set(_seed); _em = set()
    for _a in range(3):
        _i, _j = _seed[_a], _seed[(_a + 1) % 3]; _em.add((min(_i, _j), max(_i, _j)))
    while len(_cov) < ag_n:
        _u, _i, _j = min(((u, i, j) for u in set(range(ag_n)) - _cov for (i, j) in _em),
                         key=lambda t: (ag_D[t[0], t[1]] + ag_D[t[0], t[2]]) /
                                       (min(ag_B[t[0], t[1]], ag_B[t[0], t[2]]) + 1e-6))
        _cov.add(_u); _em.add((min(_u, _i), max(_u, _i))); _em.add((min(_u, _j), max(_u, _j)))

    diag_strategies = [("complete", 1.0 - np.eye(ag_n)),
                       ("B_frac>=median", _W_b),
                       ("Delaunay", _edges_to_W(_edt)),
                       ("min-rigid", _edges_to_W(_em))]
    _Wfull = 1.0 - np.eye(ag_n)

    diag_rows = []
    for _name, _W in diag_strategies:
        _X, _raw = ag_smacof(ag_D, _W)
        diag_rows.append((_name, int(_W.sum() // 2), _raw,
                          _norm_stress(_X, ag_D, _W), _norm_stress(_X, ag_D, _Wfull)))

    mo.md(
        "### Diagnostic: honest flattening error\n\n"
        "`raw@kept` is the notebook's reported stress (summed over kept edges only). "
        "`norm@kept` normalizes it; `norm@ALL 45` scores every pairwise distance, "
        "including dropped edges -- the error that actually matters for a shared chart.\n\n"
        "| strategy | #edges | raw@kept | norm@kept | norm@ALL 45 |\n"
        "|---|---|---|---|---|\n"
        + "\n".join("| %s | %d | %.4f | %.4f | **%.4f** |" % r for r in diag_rows)
        + "\n\nThe reported `raw@kept` collapses as edges are dropped, but the real "
          "reconstruction error `norm@ALL 45` does **not** improve: min-rigid (0.38) is "
          "worse than Delaunay (0.32) and worse than the complete-graph MDS (0.20). "
          "The `~0.001` is the isostatic edge count realizing itself, not a faithful plane."
    )

    return (diag_rows,)


@app.cell
def _(ag_D, ag_markers, ag_n, ag_smacof, diag_rows, itertools, mo, np):

    # TRIANGLE SELECTION optimizing the honest objective: norm@ALL 45 (reconstruction
    # error over every pairwise distance), not raw stress over retained edges.  Each
    # candidate is scored by re-embedding its edge set with SMACOF and measuring the
    # residual against all 45 distances.  SMACOF on the complete graph already
    # minimizes this objective, so its value is the error floor; we find the fewest
    # triangles that approach it while keeping every anchor in >=1 triangle (so every
    # anchor can host a chart).
    def _norm_stress(X, D, W):
        _Dx = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1))
        return np.sqrt((W * (_Dx - D) ** 2).sum() / (W * D ** 2).sum())

    def _tris_to_W(tris):
        _W = np.zeros((ag_n, ag_n))
        for _a, _b, _c in tris:
            for _i, _j in ((_a, _b), (_a, _c), (_b, _c)):
                _W[_i, _j] = _W[_j, _i] = 1.0
        return _W

    _Wfull = 1.0 - np.eye(ag_n)
    _floor = _norm_stress(ag_smacof(ag_D, _Wfull)[0], ag_D, _Wfull)
    _cands = list(itertools.combinations(range(ag_n), 3))

    def _score(tris):
        _X, _ = ag_smacof(ag_D, _tris_to_W(tris))
        return _norm_stress(_X, ag_D, _Wfull)

    _chosen = []
    _covered = set()
    _prev = np.inf
    sel_hist = []   # (n_tri, n_edge, norm_all45, n_covered)
    _tol = 2e-3

    # Phase 1: cover every anchor, always taking the lowest-error covering triangle.
    while _covered != set(range(ag_n)):
        _best = None
        for _t in _cands:
            if _t in _chosen or not (set(_t) - _covered):
                continue
            _e = _score(_chosen + [_t])
            if _best is None or _e < _best[0]:
                _best = (_e, _t)
        _e, _t = _best
        _chosen.append(_t); _covered |= set(_t); _prev = _e
        sel_hist.append((len(_chosen), int(_tris_to_W(_chosen).sum() // 2), _e, len(_covered)))

    # Phase 2: keep adding triangles while each cuts error by more than _tol.
    while len(_chosen) < len(_cands):
        _best = None
        for _t in _cands:
            if _t in _chosen:
                continue
            _e = _score(_chosen + [_t])
            if _best is None or _e < _best[0]:
                _best = (_e, _t)
        _e, _t = _best
        if _prev - _e < _tol:
            break
        _chosen.append(_t); _prev = _e
        sel_hist.append((len(_chosen), int(_tris_to_W(_chosen).sum() // 2), _e, len(_covered)))

    sel_triangles = _chosen
    sel_W = _tris_to_W(_chosen)
    sel_X, _ = ag_smacof(ag_D, sel_W)
    sel_err = _norm_stress(sel_X, ag_D, _Wfull)

    _honest = {_r[0]: _r[4] for _r in diag_rows}
    _names = lambda t: "+".join(ag_markers[_k] for _k in t)

    mo.md(
        "### Triangulation selected by honest error (norm@ALL 45)\n\n"
        "Error floor (complete-graph MDS) = **%.3f**. Greedy triangle-cover result: "
        "**%d triangles / %d edges, norm@ALL 45 = %.3f** (all %d anchors covered).\n\n"
        % (_floor, len(sel_triangles), int(sel_W.sum() // 2), sel_err, ag_n)
        + "| step | #tri | #edge | norm@ALL 45 | covered |\n|---|---|---|---|---|\n"
        + "\n".join("| %d | %d | %d | %.3f | %d/%d |" % (s[0], s[0], s[1], s[2], s[3], ag_n) for s in sel_hist)
        + "\n\n**Chosen triangles:** " + "; ".join("(" + ", ".join(ag_markers[_k] for _k in t) + ")" for t in sel_triangles)
        + "\n\n**vs the notebook's min-rigid** (honest error %.3f): the min-rigid set "
          "reports raw stress ~0.001 but reconstructs all 45 distances at %.3f. Any "
          "sparse cover pays a real distortion cost above the %.3f floor; the question "
          "is only how close a chart-usable cover can get."
        % (_honest.get("min-rigid", float("nan")), _honest.get("min-rigid", float("nan")), _floor)
    )

    return


@app.cell
def _(ag_n, diag_rows, mds_cum, mds_frac2d, mds_negmass, mo):
    _h = {r[0]: r[4] for r in diag_rows}
    mo.md(
        "## No single flat map is faithful\n\n"
        "The spectrum sets a dimensional floor.  The anchor distances are "
        "Euclidean-embeddable (non-Euclidean mass %.1f%%), so the obstruction is not "
        "curvature but dimension: the ten anchors span roughly five effective "
        "dimensions (two axes capture %.0f%% of the variance, five capture %.0f%%), "
        "so a single 2D layout must discard several independent axes of tree "
        "disagreement.\n\n"
        "The honest-error diagnostic confirms the floor is real, not a solver "
        "artifact.  Scored over all %d pairwise distances, every sparse cover "
        "reconstructs worse than the complete-graph layout (min-rigid %.2f, Delaunay "
        "%.2f, complete %.2f).  Because no single flat map of all ten genes is "
        "faithful, the survey uses several overlapping charts and stitches them.  The "
        "consolidated set below is that set."
        % (100 * mds_negmass, 100 * mds_frac2d, 100 * mds_cum[4], ag_n * (ag_n - 1) // 2,
           _h["min-rigid"], _h["Delaunay"], _h["complete"])
    )
    return


@app.cell
def _(
    ag_D,
    ag_n,
    ag_smacof,
    barycentric,
    cs_charts,
    cs_good,
    cs_tris,
    mo,
    nc_markers,
    nc_nj,
    np,
):
    # The consolidated chart set (the answer to question 2).  Per-gene z-fit does not
    # decide the count: on this data almost every gene fits almost any high-quality
    # plane, so a z-tolerance cover collapses to one chart.  Minimizing distance
    # reconstruction alone (FilS) picks thin, low-quality triangles that are not
    # chartable.  The consolidated set therefore takes the fewest GOOD triangles whose
    # vertices cover every chartable gene, breaking ties by triangle quality and then
    # by assembled-map error (norm@ALL 45).  primase, which anchors no good triangle,
    # rides on its best-fitting chosen chart as the off-plane hard case.
    _idx = {m: i for i, m in enumerate(nc_markers)}

    def _map_err(trios):
        _W = np.zeros((ag_n, ag_n))
        for _tr in trios:
            _a, _b, _c = (_idx[_g] for _g in _tr)
            for _i, _j in ((_a, _b), (_a, _c), (_b, _c)):
                _W[_i, _j] = _W[_j, _i] = 1.0
        _X, _ = ag_smacof(ag_D, _W)
        _Wf = 1.0 - np.eye(ag_n)
        _Dx = np.sqrt(((_X[:, None] - _X[None]) ** 2).sum(-1))
        return np.sqrt((_Wf * (_Dx - ag_D) ** 2).sum() / (_Wf * ag_D ** 2).sum())

    def _zr(gene, trio):
        _t, _Q, _md = cs_tris[trio]
        _s = [float(_t.tree_metric(nc_nj[gene], _a)[0]) for _a in (_t.r1, _t.r2, _t.r3)]
        _, _z = barycentric(_s[0], _s[1], _s[2], _t)
        return _z / _md

    _vertex_genes = [g for g in nc_markers if any(g in tr for tr in cs_good)]
    _chosen, _cov = [], set()
    while set(_vertex_genes) - _cov:
        _chosen.append(max((tr for tr in cs_good if set(tr) - _cov),
                           key=lambda tr: (len(set(tr) - _cov), cs_good[tr][1],
                                           -_map_err(_chosen + [tr]))))
        _cov |= set(_chosen[-1])

    consolidated_charts = {}
    for _g in nc_markers:
        consolidated_charts.setdefault(min(_chosen, key=lambda tr: _zr(_g, tr)), []).append(_g)

    _prod = [("capsid-polinto", "tf2s", "vltf3"), ("capsid", "tf2s", "vltf3"),
             ("pATPase", "rnapol2", "tf2s"), ("dnapol", "pATPase", "tf2s")]
    mo.md(
        "### The consolidated chart set\n\n"
        "**%d good triangles cover all %d genes** (section 1's per-gene-optimal "
        "placement used %d).  Assembled-map error norm@ALL 45 = %.3f, better than the "
        "hand-built production set of four (%.3f).\n\n"
        % (len(_chosen), len(nc_markers), len(cs_charts), _map_err(_chosen), _map_err(_prod))
        + "| chart (anchors) | Q | genes |\n|---|---|---|\n"
        + "\n".join("| %s | %.3f | %s |" % ("+".join(tr), cs_good[tr][1], ", ".join(consolidated_charts[tr]))
                    for tr in _chosen)
        + "\n\nEach chart is a high-quality triangle, the charts share anchors so they "
          "stitch, and every gene sits on the chart it fits best.  `ordination.py` "
          "takes the elite trees surveyed on these charts, stitches them into one map, "
          "and measures how much of the tree topology the stitch preserves."
    )
    return


if __name__ == "__main__":
    app.run()
