import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md(r"""
    # Hifuku v0.19.0 - Cartographic Survey

    An end-to-end walkthrough of the 2D likelihood-landscape survey on the GPU.

    The **elevation** of the map is the measured alignment log-likelihood,
    computed exactly by Felsenstein pruning at every tree a walker visits.  The
    metadynamics **bias** is coverage only: it spreads the walkers across the
    chart, it is never read as elevation.

    Three synthetic genes (0, 2, and 4 NNI moves from a common base tree) are
    simulated with AliSim, surveyed with `run_surface(device="cuda")`, and
    rendered with `analysis2d`.
    """)
    return


@app.cell
def _():

    import marimo as mo
    import subprocess
    import random as stdlib_random
    from pathlib import Path

    import numpy as np
    import dendropy
    from dendropy.simulate import treesim as dendropy_treesim
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    plt.rcParams["figure.dpi"] = 150

    return (
        Path,
        dendropy,
        dendropy_treesim,
        mo,
        np,
        plt,
        stdlib_random,
        subprocess,
    )


@app.cell
def _(Path):

    # --- dataset ---
    DATA_DIR = Path("notebooks/data/survey_v019")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    IQTREE  = "iqtree"
    SEED    = 42
    N_TAXA  = 12
    N_SITES = 500
    MODEL   = "JC"

    # gene specs: (name, n_nni, nni_seed, branch_scale)
    GENE_SPECS = [
        ("geneA", 0,    0, 1.00),
        ("geneB", 2, 1001, 1.00),
        ("geneC", 4, 2002, 1.00),
    ]

    # --- GPU survey parameters (v0.19.0 cartographic surface) ---
    N_CHAINS         = 16
    N_ROUNDS         = 120
    STEPS_PER_ROUND  = 50
    N_PROBE          = 150
    N_MAX            = 256
    KBT              = 1.0
    DELTA_T          = "auto"
    MEMBRANE_TENSION = 5.0

    return (
        DATA_DIR,
        DELTA_T,
        GENE_SPECS,
        IQTREE,
        KBT,
        MEMBRANE_TENSION,
        MODEL,
        N_CHAINS,
        N_MAX,
        N_PROBE,
        N_ROUNDS,
        N_SITES,
        N_TAXA,
        SEED,
        STEPS_PER_ROUND,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Synthetic dataset

    A common base tree (12 taxa, uniform branch lengths) is perturbed by 0, 2,
    and 4 nearest-neighbor interchanges to make three related source topologies,
    then AliSim simulates a JC69 alignment (500 sites) along each.  All steps are
    idempotent and cache to `DATA_DIR`.
    """)
    return


@app.cell
def _(
    DATA_DIR,
    GENE_SPECS,
    N_TAXA,
    SEED,
    dendropy,
    dendropy_treesim,
    mo,
    stdlib_random,
):

    def _uniform_base(n_taxa, seed, blen=0.10):
        _tns  = dendropy.TaxonNamespace([f"T{i:02d}" for i in range(1, n_taxa + 1)])
        _tree = dendropy_treesim.birth_death_tree(
            birth_rate=1.0, death_rate=0.0,
            num_extant_tips=n_taxa, taxon_namespace=_tns,
            rng=stdlib_random.Random(seed),
        )
        for _e in _tree.preorder_edge_iter():
            if _e.length is not None:
                _e.length = blen
        return _tree


    def _nni_perturb(tree_nwk, n_nni, nni_seed, blen_scale):
        _tns  = dendropy.TaxonNamespace()
        _tree = dendropy.Tree.get(data=tree_nwk, schema="newick", taxon_namespace=_tns)
        _rng  = stdlib_random.Random(nni_seed)
        for _ in range(n_nni):
            _iedges = [
                (nd, nd.parent_node)
                for nd in _tree.preorder_node_iter()
                if (nd.parent_node is not None and nd.is_internal()
                    and nd.parent_node.is_internal())
            ]
            if not _iedges:
                break
            _v, _u = _rng.choice(_iedges)
            _sibs = [c for c in _u.child_nodes() if c is not _v]
            _vchs = list(_v.child_nodes())
            if not _sibs or not _vchs:
                continue
            _sib, _vc = _rng.choice(_sibs), _rng.choice(_vchs)
            _sel, _vel = _sib.edge.length, _vc.edge.length
            _u.remove_child(_sib);  _v.remove_child(_vc)
            _u.add_child(_vc);      _v.add_child(_sib)
            _vc.edge.length = _sel; _sib.edge.length = _vel
        if blen_scale != 1.0:
            for _e in _tree.preorder_edge_iter():
                if _e.length is not None:
                    _e.length *= blen_scale
        return _tree.as_string(schema="newick").strip()


    _base_path = DATA_DIR / "base.treefile"
    if not _base_path.exists():
        _bt = _uniform_base(N_TAXA, SEED)
        _bt.write(path=str(_base_path), schema="newick")
    base_nwk = _base_path.read_text().strip()

    src_tree_paths = {}
    _logs = []
    for _name, _n_nni, _nseed, _bscale in GENE_SPECS:
        _p = DATA_DIR / f"{_name}_src.treefile"
        if not _p.exists():
            _nwk = _nni_perturb(base_nwk, _n_nni, _nseed, _bscale)
            _p.write_text(_nwk + "\n")
            _logs.append(f"generated {_p.name}")
        else:
            _logs.append(f"cached {_p.name}")
        src_tree_paths[_name] = _p

    mo.md("Source trees: " + " | ".join(_logs))

    return (src_tree_paths,)


@app.cell
def _(
    DATA_DIR,
    GENE_SPECS,
    IQTREE,
    MODEL,
    N_SITES,
    SEED,
    mo,
    src_tree_paths,
    subprocess,
):

    fasta_paths = {}
    _logs = []
    for _name, *_ in GENE_SPECS:
        _fa = DATA_DIR / f"{_name}.fa"
        if not _fa.exists():
            _pfx = str(DATA_DIR / _name)
            _r = subprocess.run(
                [IQTREE, "--alisim", _pfx, "-m", MODEL,
                 "-t", str(src_tree_paths[_name]),
                 "--length", str(N_SITES), "--seqtype", "DNA",
                 "-af", "fasta", "--seed", str(SEED)],
                capture_output=True, text=True,
            )
            if _r.returncode != 0:
                raise RuntimeError(f"AliSim failed for {_name}:\n{_r.stderr}")
            _logs.append(f"simulated {_fa.name}")
        else:
            _logs.append(f"cached {_fa.name}")
        fasta_paths[_name] = _fa

    mo.md("Alignments: " + " | ".join(_logs))

    return (fasta_paths,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. The two-dimensional chart

    One neighbor-joining tree per gene fixes the three anchors of the chart.
    `validate_anchors` builds the triangle from the pairwise clade-branch-score
    (CBS) distances and reports the saturation quality `B_frac`.  Any tree is then
    located by its barycentric coordinates from its three CBS distances.  The
    source topologies are projected here to mark where the truth sits.
    """)
    return


@app.cell
def _(GENE_SPECS, fasta_paths, mo, src_tree_paths):

    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle, CBSMetric, barycentric, validate_anchors
    from hifuku.nj import nj_tree
    from hifuku.surface import _set_glidx as set_glidx
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree

    tt = TaxonTable()
    alns = {}
    for _name, *_ in GENE_SPECS:
        alns[_name] = load_alignment(str(fasta_paths[_name]), taxon_table=tt)

    nj_trees = {_name: nj_tree(alns[_name], tt) for _name, *_ in GENE_SPECS}
    gene_names = [g[0] for g in GENE_SPECS]
    r1, r2, r3 = (nj_trees[g] for g in gene_names)

    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3, dist=dist, qual=qual)
    metric = CBSMetric()

    def _project(htree):
        set_glidx(htree, tt)
        _s = [float(metric(htree, a)[0]) for a in (r1, r2, r3)]
        _lam, _z = barycentric(_s[0], _s[1], _s[2], triangle)
        return _lam[:2].copy(), float(_z)

    src_bary = {}
    for _name in gene_names:
        _t = read_tree(str(src_tree_paths[_name]), tt)
        src_bary[_name], _ = _project(_t)

    _q_min = float(qual[qual > 0].min())
    mo.md(
        f"Anchor triangle ready.  B_frac min = {_q_min:.3f}.  "
        f"Distances: d12 = {dist[0,1]:.4f}, d13 = {dist[0,2]:.4f}, d23 = {dist[1,2]:.4f}."
    )

    return alns, gene_names, nj_trees, r1, r2, r3, src_bary, triangle, tt


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. GPU survey

    `run_surface(device="cuda")` runs one well-tempered metadynamics survey per
    gene: a probe phase sets the support radius and auto-`delta_T`, then the
    walkers explore the chart while the in-loop map-fidelity gate watches for
    convergence.  The bias spreads the walkers; the elevation is measured `logL`.
    """)
    return


@app.cell
def _(
    DELTA_T,
    KBT,
    MEMBRANE_TENSION,
    N_CHAINS,
    N_MAX,
    N_PROBE,
    N_ROUNDS,
    SEED,
    STEPS_PER_ROUND,
    alns,
    gene_names,
    mo,
    nj_trees,
    r1,
    r2,
    r3,
    triangle,
    tt,
):

    from hifuku.substitution import jc69
    from hifuku.surface import run_surface

    _models = [jc69()] * 3
    _alns   = [alns[g] for g in gene_names]
    _starts = [nj_trees[g] for g in gene_names]

    surfaces, probe_result = run_surface(
        r1=r1, r2=r2, r3=r3,
        alignments=_alns, models=_models, start_trees=_starts,
        triangle=triangle, taxon_table=tt,
        n_chains=N_CHAINS, n_rounds=N_ROUNDS, steps_per_round=STEPS_PER_ROUND,
        n_probe=N_PROBE, n_max=N_MAX, seed=SEED,
        kT=KBT, delta_T=DELTA_T, membrane_tension=MEMBRANE_TENSION,
        device="cuda",
    )

    _n_samp   = surfaces[0].n_samples
    _acc_frac = float(surfaces[0].accepted.mean())
    mo.md(
        f"Survey complete.  {N_ROUNDS} rounds x {STEPS_PER_ROUND} steps x {N_CHAINS} chains "
        f"= **{_n_samp:,} samples** per gene.  Acceptance (geneA): {_acc_frac:.1%}.  "
        f"Support radius h = {probe_result.h:.4f}."
    )

    return (surfaces,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. The map: elevation from measured log-likelihood

    Each cell shows a high quantile of the measured `logL` over the samples that
    fell in it, referenced to the per-gene maximum (peak = 0, lower = deeper).
    This is the product.  It comes from the likelihood alone and does not depend
    on the bias or on `delta_T`.  The anchor corners are labeled; the star marks
    where each gene's true source topology projects.
    """)
    return


@app.cell
def _(gene_names, np, plt, src_bary, surfaces):

    from hifuku.analysis2d import elevation_map, grid_extent

    # Fixed display window around the simplex (shared by the chart plots below).
    # ~87% of samples fall here; a handful of far-off-chart walkers would otherwise
    # stretch the auto-extent and wash out the structure.  Off-chart is not an error.
    CHART_WIN = (-0.5, 1.5, -0.5, 1.5)
    DISPLAY_N_GRID = 64

    _M = 0.05
    _corners = {"r1 (geneA)": (1.0, 0.0), "r2 (geneB)": (0.0, 1.0), "r3 (geneC)": (0.0, 0.0)}
    _tri_x = np.array([1, 0, 0, 1]); _tri_y = np.array([0, 1, 0, 0])

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.6), squeeze=False)
    _cmap = plt.cm.viridis.copy(); _cmap.set_bad("white")

    for _gname, _surf, _ax in zip(gene_names, surfaces, _axes[0]):
        _datum = float(np.asarray(_surf.logL).max())
        _elev = elevation_map(_surf, n_grid=DISPLAY_N_GRID, extent=CHART_WIN, datum=_datum)
        _unmasked = _elev.compressed()
        _vmin = float(np.percentile(_unmasked, 5)) if len(_unmasked) else -1.0
        _disp = np.where(_elev.mask, np.nan, np.asarray(_elev))
        _im = _ax.imshow(_disp.T, origin="lower",
                         extent=[CHART_WIN[0], CHART_WIN[1], CHART_WIN[2], CHART_WIN[3]],
                         aspect="equal", cmap=_cmap, vmin=_vmin, vmax=0.0,
                         interpolation="bilinear")
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="nat below peak")
        _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=5)
        for _lbl, (_cx, _cy) in _corners.items():
            _ax.scatter([_cx], [_cy], marker="o", s=28, facecolor="white",
                        edgecolor="black", zorder=6)
            _ax.annotate(_lbl, (_cx, _cy), fontsize=7, zorder=7,
                         xytext=(3, 3), textcoords="offset points")
        _sx, _sy = src_bary[_gname]
        _ax.scatter([_sx], [_sy], marker="*", s=180, color="crimson",
                    edgecolor="white", linewidths=0.6, zorder=8, label="source tree")
        _ax.set_title(f"{_gname} - elevation (measured logL)", fontsize=9)
        _ax.set_xlabel("lambda1", fontsize=9); _ax.set_ylabel("lambda2", fontsize=9)
        _ax.set_xlim(CHART_WIN[0], CHART_WIN[1]); _ax.set_ylim(CHART_WIN[2], CHART_WIN[3])
        _ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    plt.suptitle("Map elevation from measured log-likelihood (star = true source topology)", fontsize=11)
    plt.tight_layout()
    _fig

    return CHART_WIN, DISPLAY_N_GRID


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Planar fidelity

    The chart projection is many-to-one, so distinct trees can share a chart
    point.  `z_fidelity_map` splits the variance of the out-of-plane residual `z`
    in each cell into a within-walker part (genuine roughness) and a
    between-walker part (aliasing: several sheets stacked at one point).  Bright
    cells are where the flat map is least faithful.  This is a diagnostic, read
    offline from the stored `z`.
    """)
    return


@app.cell
def _(CHART_WIN, DISPLAY_N_GRID, gene_names, np, plt, surfaces):

    from hifuku.analysis2d import z_fidelity_map

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.6), squeeze=False)
    _cmap = plt.cm.magma.copy(); _cmap.set_bad("white")
    _tri_x = np.array([1, 0, 0, 1]); _tri_y = np.array([0, 1, 0, 0])

    for _gname, _surf, _ax in zip(gene_names, surfaces, _axes[0]):
        _zf = z_fidelity_map(_surf, n_grid=DISPLAY_N_GRID, extent=CHART_WIN)
        _disp = np.where(_zf.mask, np.nan, np.asarray(_zf))
        _un = _zf.compressed()
        _vmax = float(np.percentile(_un, 95)) if len(_un) else 1.0
        _im = _ax.imshow(_disp.T, origin="lower",
                         extent=[CHART_WIN[0], CHART_WIN[1], CHART_WIN[2], CHART_WIN[3]],
                         aspect="equal", cmap=_cmap, vmin=0.0, vmax=max(_vmax, 1e-6),
                         interpolation="nearest")
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="aliasing fraction")
        _ax.plot(_tri_x, _tri_y, color="0.7", lw=0.8, ls="--", zorder=5)
        _ax.set_title(f"{_gname} - planar fidelity (z aliasing)", fontsize=9)
        _ax.set_xlabel("lambda1", fontsize=9); _ax.set_ylabel("lambda2", fontsize=9)
        _ax.set_xlim(CHART_WIN[0], CHART_WIN[1]); _ax.set_ylim(CHART_WIN[2], CHART_WIN[3])

    plt.suptitle("Planar fidelity: between-walker (aliasing) share of z variance", fontsize=11)
    plt.tight_layout()
    _fig

    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Convergence: the map, not the bias

    A survey is judged converged when the drawn map stops changing, not when the
    bias saturates.  The in-loop gate compares two trailing windows on a coarse
    grid: a count-weighted Pearson of the per-cell mean `logL` (has the elevation
    ordering settled?) and a weighted Jaccard of the per-cell counts (has the
    sampled footprint stopped moving?).  Both must clear 0.9.  When they do, the
    run auto-halts (unless `force_full_run`).
    """)
    return


@app.cell
def _(gene_names, mo, np, plt, surfaces):

    from hifuku.convergence2d import map_fidelity
    from hifuku.constants import GATE_INTERIOR_PEARSON

    _fig, _ax = plt.subplots(figsize=(8, 4.2))
    _colors = plt.cm.tab10(np.arange(len(gene_names)))
    _rows = []
    for _gname, _surf, _c in zip(gene_names, surfaces, _colors):
        _it = np.asarray(_surf.interior_trace, dtype=float)
        _ft = np.asarray(_surf.footprint_trace, dtype=float)
        _rr = np.arange(len(_it))
        _ax.plot(_rr, _it, color=_c, lw=1.5, label=f"{_gname} interior")
        _ax.plot(_rr, _ft, color=_c, lw=1.2, ls="--", label=f"{_gname} footprint")
        _off = map_fidelity(_surf)
        _tick = "PASS" if _surf.converged else "no"
        _halt = str(_surf.halt_round) if _surf.halt_round >= 0 else "-"
        _rows.append(f"| {_gname} | {_tick} | {_halt} | {_off['interior']:.3f} | {_off['footprint']:.3f} |")

    _ax.axhline(GATE_INTERIOR_PEARSON, color="0.4", lw=0.8, ls=":")
    _ax.annotate("gate = 0.9", (2, GATE_INTERIOR_PEARSON + 0.01), fontsize=8, color="0.4")
    _ax.set_xlabel("round"); _ax.set_ylabel("gate statistic")
    _ax.set_ylim(-0.05, 1.02)
    _ax.set_title("Map-fidelity gate over rounds (solid = interior Pearson, dashed = footprint Jaccard)", fontsize=9)
    _ax.legend(fontsize=7, ncol=len(gene_names), loc="lower right")
    plt.tight_layout()

    _hdr = ["| gene | converged | halt round | interior (offline) | footprint (offline) |",
            "|------|-----------|-----------|--------------------|---------------------|"]
    _table = chr(10).join(_hdr + _rows)
    mo.vstack([_fig, mo.md(_table)])

    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Coverage diagnostics (not the map)

    These read the bias, so they describe where the walkers travelled, not the
    elevation.  `bias_frames` replays the scaled deposited bias over rounds: the
    coverage mesh grows and migrates toward where the walkers are working.
    `reweighted_coverage` removes the bias by Tiwary-Parrinello weights and shows
    the density the walkers actually reached (low = well covered).
    """)
    return


@app.cell
def _(CHART_WIN, DISPLAY_N_GRID, np, plt, surfaces):

    from hifuku.analysis2d import bias_frames

    _surf = surfaces[0]
    _frames = bias_frames(_surf, DISPLAY_N_GRID)
    _allp = _surf.bias_round_positions.reshape(-1, 2)
    _h = float(_surf.h)
    _ext = (_allp[:,0].min()-_h, _allp[:,0].max()+_h, _allp[:,1].min()-_h, _allp[:,1].max()+_h)
    _n = _frames.shape[0] - 1
    _idx = [_n//4, _n//2, 3*_n//4, _n]

    _fig, _axes = plt.subplots(1, 4, figsize=(15, 3.8), squeeze=False)
    _cmap = plt.cm.cividis.copy(); _cmap.set_bad("white")
    _tri_x = np.array([1,0,0,1]); _tri_y = np.array([0,1,0,0])
    for _r, _ax in zip(_idx, _axes[0]):
        _fr = _frames[_r]
        _disp = np.where(_fr.mask, np.nan, np.asarray(_fr))
        _im = _ax.imshow(_disp.T, origin="lower",
                         extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
                         aspect="equal", cmap=_cmap, interpolation="bilinear")
        plt.colorbar(_im, ax=_ax, shrink=0.8, pad=0.02)
        _ax.plot(_tri_x, _tri_y, color="0.6", lw=0.8, ls="--")
        _ax.set_title(f"geneA bias, round {_r}", fontsize=8)
        _ax.set_xlim(CHART_WIN[0], CHART_WIN[1]); _ax.set_ylim(CHART_WIN[2], CHART_WIN[3])

    plt.suptitle("bias_frames: the coverage mesh over rounds (geneA) - a diagnostic, not elevation", fontsize=10)
    plt.tight_layout()
    _fig

    return


@app.cell
def _(CHART_WIN, gene_names, np, plt, surfaces):

    from hifuku.analysis2d import reweighted_coverage

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.4), squeeze=False)
    _cmap = plt.cm.bone_r.copy(); _cmap.set_bad("white")
    _tri_x = np.array([1,0,0,1]); _tri_y = np.array([0,1,0,0])
    for _gname, _surf, _ax in zip(gene_names, surfaces, _axes[0]):
        _cov = reweighted_coverage(_surf, 120)
        _allp = _surf.bias_round_positions.reshape(-1, 2)
        _sp = np.stack([np.asarray(_surf.lambda1), np.asarray(_surf.lambda2)], axis=1)
        _comb = np.concatenate([_allp, _sp], axis=0)
        _h = float(_surf.h)
        _ext = (_comb[:,0].min()-_h, _comb[:,0].max()+_h, _comb[:,1].min()-_h, _comb[:,1].max()+_h)
        _disp = np.where(_cov.mask, np.nan, np.asarray(_cov))
        _un = _cov.compressed()
        _vmax = float(np.percentile(_un, 90)) if len(_un) else 1.0
        _im = _ax.imshow(_disp.T, origin="lower",
                         extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
                         aspect="equal", cmap=_cmap, vmin=0.0, vmax=max(_vmax, 1e-6),
                         interpolation="bilinear")
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="-kT log rho (nat)")
        _ax.plot(_tri_x, _tri_y, color="0.6", lw=0.8, ls="--")
        _ax.set_title(f"{_gname} reweighted coverage", fontsize=9)
        _ax.set_xlabel("lambda1", fontsize=9); _ax.set_ylabel("lambda2", fontsize=9)
        _ax.set_xlim(CHART_WIN[0], CHART_WIN[1]); _ax.set_ylim(CHART_WIN[2], CHART_WIN[3])

    plt.suptitle("reweighted_coverage: bias-removed sampling density (low = well covered)", fontsize=11)
    plt.tight_layout()
    _fig

    return


if __name__ == "__main__":
    app.run()
