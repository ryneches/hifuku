import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import random as stdlib_random
    import subprocess
    from pathlib import Path

    import dendropy
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    from dendropy.simulate import treesim as dendropy_treesim
    from matplotlib.colors import Normalize

    plt.rcParams["figure.dpi"] = 150
    return (
        Path,
        dendropy,
        dendropy_treesim,
        mpatches,
        np,
        plt,
        stdlib_random,
        subprocess,
    )


@app.cell
def _(Path):
    DEMO_DIR = Path("notebooks/data/demo_2d")
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    IQTREE  = "iqtree"
    SEED    = 42
    N_TAXA  = 12
    N_SITES = 500
    MODEL   = "JC"

    # GPU surface parameters.  Compared with v1 (10 chains / 50 rounds / 25 steps),
    # the GPU path can afford 16 chains / 200 rounds / 50 steps = 160 000 samples per
    # gene in a fraction of the wall-clock time.  200 rounds gives GATE_N_WINDOWS=4
    # windows of 50 rounds each, which is the minimum the convergence gate needs.
    N_CHAINS        = 96
    N_ROUNDS        = 1600
    STEPS_PER_ROUND = 50
    N_PROBE         = 150
    N_MAX           = 256
    KBT             = 1.0
    # 'auto' infers delta_T = _GAMMA_AUTO_C * sigma_logL^2 from the per-gene probe
    # phase, mirroring the 1D gpu_metadynamics path.  For this demo dataset
    # (sigma_logL ~ 3.8) the result is delta_T ~ 29, which avoids volcano ejection
    # while still driving convergence within 1600 rounds.
    DELTA_T         = "auto"
    # Membrane tension scales support radius h = tension * delta_s_mean.  The default
    # (2.0) gives h ~ 0.017, too narrow (gaps between probe particles).  5.0 gives
    # h ~ 0.043, above particle spacing (~0.025) while preserving spatial resolution
    # of the bias surface.
    MEMBRANE_TENSION = 5.0

    # Frames to display from bias_frames (snapshot indices into bias_round_positions).
    # Snapshot r = surface state entering round r.  Index N_ROUNDS = final state.
    SNAP_INDICES = [N_ROUNDS // 4, N_ROUNDS // 2, 3 * N_ROUNDS // 4, N_ROUNDS]

    # Gene specs: (name, n_nni, nni_seed, branch_scale).
    # geneA = base topology; geneB and geneC are NNI-perturbed variants.
    GENE_SPECS = [
        ("geneA", 0,    0, 1.00),
        ("geneB", 2, 1001, 1.00),
        ("geneC", 4, 2002, 1.00),
    ]
    return (
        DELTA_T,
        DEMO_DIR,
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
        SNAP_INDICES,
        STEPS_PER_ROUND,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # 2D CV surface demo — v2 (GPU + convergence + analysis2d)

    This notebook extends the v1 CPU demo with three additions:

    1. **GPU path** (`device="cuda"`): the same MCMC loop runs in a single CUDA kernel
       with one block per chain.  16 chains × 200 rounds × 50 steps = 160 000 samples
       per gene at a fraction of the v1 wall-clock time.

    2. **Convergence gate** (`converged_2d`): the W3/W4 snapshot criterion checks whether
       the bias surface has stabilized.  For each gene, it reports whether `dF_max < 2 nat`
       over the top-90%-TW-mass accepted samples in the final quarter of rounds.

    3. **Offline analysis** (`analysis2d`): `elevation_map` renders the map elevation
       from the measured per-sample log-likelihood.  `bias_frames` shows the scaled
       deposited bias over rounds, and `reweighted_coverage` shows the reweighted
       sampling coverage.  Both are exploration diagnostics, not the map.

    The synthetic dataset is identical to v1: 12 taxa, 500 sites, JC69, three gene
    topologies related by 0, 2, and 4 NNI moves.  All dataset generation steps are
    idempotent and share the cached files in `notebooks/data/demo_2d/`.
    """)
    return


@app.cell
def _(
    DEMO_DIR,
    GENE_SPECS,
    N_TAXA,
    SEED,
    dendropy,
    dendropy_treesim,
    mo,
    stdlib_random,
):
    """Generate base tree and NNI-perturbed source trees (idempotent)."""

    def _uniform_base(n_taxa, seed, blen=0.10):
        tns  = dendropy.TaxonNamespace([f"T{i:02d}" for i in range(1, n_taxa + 1)])
        tree = dendropy_treesim.birth_death_tree(
            birth_rate=1.0, death_rate=0.0,
            num_extant_tips=n_taxa,
            taxon_namespace=tns,
            rng=stdlib_random.Random(seed),
        )
        for e in tree.preorder_edge_iter():
            if e.length is not None:
                e.length = blen
        return tree

    def _nni_perturb(tree_nwk, n_nni, nni_seed, blen_scale):
        tns  = dendropy.TaxonNamespace()
        tree = dendropy.Tree.get(data=tree_nwk, schema="newick",
                                 taxon_namespace=tns)
        rng  = stdlib_random.Random(nni_seed)
        for _ in range(n_nni):
            iedges = [
                (nd, nd.parent_node)
                for nd in tree.preorder_node_iter()
                if (nd.parent_node is not None
                    and nd.is_internal()
                    and nd.parent_node.is_internal())
            ]
            if not iedges:
                break
            v, u = rng.choice(iedges)
            sibs = [c for c in u.child_nodes() if c is not v]
            vchs = list(v.child_nodes())
            if not sibs or not vchs:
                continue
            sib, vc = rng.choice(sibs), rng.choice(vchs)
            sel, vel = sib.edge.length, vc.edge.length
            u.remove_child(sib);  v.remove_child(vc)
            u.add_child(vc);      v.add_child(sib)
            vc.edge.length = sel; sib.edge.length = vel
        if blen_scale != 1.0:
            for e in tree.preorder_edge_iter():
                if e.length is not None:
                    e.length *= blen_scale
        return tree.as_string(schema="newick").strip()

    _base_path = DEMO_DIR / "base.treefile"
    if not _base_path.exists():
        _bt = _uniform_base(N_TAXA, SEED)
        _bt.write(path=str(_base_path), schema="newick")
    base_nwk = _base_path.read_text().strip()

    src_tree_paths = {}
    _logs = []
    for _name, _n_nni, _seed, _bscale in GENE_SPECS:
        _p = DEMO_DIR / f"{_name}_src.treefile"
        if not _p.exists():
            _nwk = _nni_perturb(base_nwk, _n_nni, _seed, _bscale)
            _p.write_text(_nwk + "\n")
            _logs.append(f"generated {_p.name}")
        else:
            _logs.append(f"cached {_p.name}")
        src_tree_paths[_name] = _p

    mo.md("Source trees: " + " | ".join(_logs))
    return (src_tree_paths,)


@app.cell
def _(
    DEMO_DIR,
    GENE_SPECS,
    IQTREE,
    MODEL,
    N_SITES,
    SEED,
    mo,
    src_tree_paths,
    subprocess,
):
    """Simulate alignments with AliSim (idempotent)."""
    fasta_paths = {}
    _logs = []
    for _name, *_ in GENE_SPECS:
        _fa = DEMO_DIR / f"{_name}.fa"
        if not _fa.exists():
            _pfx = str(DEMO_DIR / _name)
            _r = subprocess.run(
                [IQTREE, "--alisim", _pfx,
                 "-m", MODEL,
                 "-t", str(src_tree_paths[_name]),
                 "--length", str(N_SITES),
                 "--seqtype", "DNA",
                 "-af", "fasta",
                 "--seed", str(SEED)],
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
def _(DEMO_DIR, GENE_SPECS, IQTREE, MODEL, SEED, fasta_paths, mo, subprocess):
    """Reconstruct ML trees with IQ-TREE (idempotent)."""
    ml_tree_paths = {}
    _logs = []
    for _name, *_ in GENE_SPECS:
        _tf = DEMO_DIR / f"{_name}_ml.treefile"
        if not _tf.exists():
            _pfx = str(DEMO_DIR / f"{_name}_ml")
            _r = subprocess.run(
                [IQTREE,
                 "-s", str(fasta_paths[_name]),
                 "-m", MODEL,
                 "--prefix", _pfx,
                 "--seed", str(SEED),
                 "--redo"],
                capture_output=True, text=True,
            )
            if _r.returncode != 0:
                raise RuntimeError(f"IQ-TREE failed for {_name}:\n{_r.stderr}")
            _logs.append(f"inferred {_tf.name}")
        else:
            _logs.append(f"cached {_tf.name}")
        ml_tree_paths[_name] = _tf
    mo.md("ML trees: " + " | ".join(_logs))
    return (ml_tree_paths,)


@app.cell
def _(GENE_SPECS, fasta_paths, ml_tree_paths, mo, src_tree_paths):
    """Load alignments, compute NJ anchor trees, validate anchors, project trees."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle, CBSMetric, barycentric, validate_anchors
    from hifuku.nj import nj_tree
    from hifuku.surface import _set_glidx as set_glidx
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree

    tt   = TaxonTable()
    alns = {}
    for _name, *_ in GENE_SPECS:
        alns[_name] = load_alignment(str(fasta_paths[_name]), taxon_table=tt)

    # nj_tree sets global_leaf_indices automatically
    nj_trees  = {_name: nj_tree(alns[_name], tt) for _name, *_ in GENE_SPECS}
    gene_names = [g[0] for g in GENE_SPECS]
    r1, r2, r3 = (nj_trees[g] for g in gene_names)

    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3,
                              r1=r1, r2=r2, r3=r3,
                              dist=dist, qual=qual)

    metric = CBSMetric()

    def _project(htree):
        # read_tree does not set global_leaf_indices; set_glidx wires up the tt mapping
        set_glidx(htree, tt)
        s1, s2, s3 = (float(metric(htree, a)[0]) for a in (r1, r2, r3))
        lam, z = barycentric(s1, s2, s3, triangle)
        return lam[:2].copy(), float(z)

    src_bary = {}
    for _name in gene_names:
        _t = read_tree(str(src_tree_paths[_name]), tt)
        src_bary[_name], _ = _project(_t)

    ml_bary = {}
    for _name in gene_names:
        _t = read_tree(str(ml_tree_paths[_name]), tt)
        ml_bary[_name], _ = _project(_t)

    _q_min = float(qual[qual > 0].min())
    mo.md(
        f"Anchor triangle ready.  "
        f"B_frac min = {_q_min:.3f}.  "
        f"Distances: d12 = {dist[0,1]:.4f}, d13 = {dist[0,2]:.4f}, "
        f"d23 = {dist[1,2]:.4f}."
    )
    return (
        alns,
        gene_names,
        ml_bary,
        nj_trees,
        r1,
        r2,
        r3,
        src_bary,
        triangle,
        tt,
    )


@app.cell
def _(gene_names, ml_bary, mpatches, np, plt, src_bary):
    """Plot: source trees and ML trees in the 2D barycentric coordinate system."""

    _COLORS = {"geneA": "#e63946", "geneB": "#2a9d8f", "geneC": "#f4a261"}

    _fig, _ax = plt.subplots(figsize=(5, 4.5))

    _tri_verts = np.array([[1, 0], [0, 1], [0, 0], [1, 0]])
    _ax.plot(_tri_verts[:, 0], _tri_verts[:, 1],
             color="0.6", lw=1.0, ls="--", zorder=1)

    for _name, (_lx, _ly), _ha, _va in [
        (gene_names[0], (1.02, -0.02), "left",  "top"),
        (gene_names[1], (-0.04, 1.02), "right", "bottom"),
        (gene_names[2], (-0.04, -0.04), "right", "top"),
    ]:
        _ax.text(_lx, _ly, f"NJ({_name})", ha=_ha, va=_va,
                 fontsize=8, color=_COLORS[_name])

    for _name in gene_names:
        _c  = _COLORS[_name]
        _sl = src_bary[_name]
        _ml = ml_bary[_name]
        _ax.scatter(*_sl, marker="o", s=70, color=_c, zorder=4,
                    edgecolors="white", linewidths=0.6)
        _ax.scatter(*_ml, marker="s", s=70, color=_c, zorder=4,
                    edgecolors="white", linewidths=0.6)
        _ax.plot([_sl[0], _ml[0]], [_sl[1], _ml[1]],
                 color=_c, lw=0.8, alpha=0.6, zorder=3)

    _patches = [
        mpatches.Patch(color="0.4", label="source tree (circle)"),
        mpatches.Patch(color="0.4", label="ML tree (square)"),
    ] + [mpatches.Patch(color=_COLORS[n], label=n) for n in gene_names]
    _ax.legend(handles=_patches, fontsize=7, loc="upper right", framealpha=0.7)

    _ax.set_xlabel("λ₁", fontsize=10)
    _ax.set_ylabel("λ₂", fontsize=10)
    _ax.set_title("2D CV coordinate system\nSource trees (○) and ML trees (□)",
                  fontsize=9)
    _ax.set_aspect("equal")
    plt.tight_layout()
    _fig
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
    """Run GPU 2D metadynamics for all three genes."""
    from hifuku.substitution import jc69
    from hifuku.surface import run_surface

    _model  = jc69()
    _models = [_model] * 3
    _alns   = [alns[g] for g in gene_names]
    _starts = [nj_trees[g] for g in gene_names]

    surfaces, probe_result = run_surface(
        r1=r1, r2=r2, r3=r3,
        alignments=_alns,
        models=_models,
        start_trees=_starts,
        triangle=triangle,
        taxon_table=tt,
        n_chains=N_CHAINS,
        n_rounds=N_ROUNDS,
        steps_per_round=STEPS_PER_ROUND,
        n_probe=N_PROBE,
        n_max=N_MAX,
        seed=SEED,
        kT=KBT,
        delta_T=DELTA_T,
        membrane_tension=MEMBRANE_TENSION,
        device="cuda",
    )

    _n_samp  = surfaces[0].n_samples
    _acc_frac = float(surfaces[0].accepted.mean())
    mo.md(
        f"GPU surface run complete.  "
        f"{N_ROUNDS} rounds × {STEPS_PER_ROUND} steps × {N_CHAINS} chains "
        f"= **{_n_samp:,} samples** per gene.  "
        f"Acceptance rate (geneA): {_acc_frac:.1%}.  "
        f"Support radius h = {probe_result.h:.4f}."
    )
    return (surfaces,)


@app.cell
def _(gene_names, mo, surfaces):
    """W3/W4 convergence gate: check whether the bias surface has stabilized."""
    from hifuku.convergence2d import converged_2d

    _rows = []
    _gate_results = []
    for _gname, _surf in zip(gene_names, surfaces):
        _passed, _df_max, _n = converged_2d(_surf)
        _gate_results.append((_gname, _passed, _df_max, _n))
        _tick = "PASS" if _passed else "FAIL"
        _n_str = str(_n) if _n is not None else "n/a"
        _rows.append(
            f"| {_gname} | {_tick} | {_df_max:.3f} nat | {_n_str} |"
        )

    _header = (
        "| gene | gate | dF_max | n_in_scope |\n"
        "|------|------|--------|------------|\n"
    )
    mo.md(
        "## Convergence gate (W3/W4, threshold = 2 nat)\n\n"
        + _header
        + "\n".join(_rows)
        + "\n\n"
        "dF_max is the maximum change in the scaled bias between the W3 and W4 snapshots "
        "at the accepted sample positions in the final quarter of rounds, weighted by "
        "the Tiwary-Parrinello weight exp(v_now / delta_T).  "
        "n_in_scope is the number of W4 accepted samples within the top-90% TW-mass cutoff."
    )
    return


@app.cell
def _(
    DEMO_DIR,
    SEED,
    fasta_paths,
    gene_names,
    mo,
    np,
    r1,
    r2,
    r3,
    surfaces,
    triangle,
    tt,
):
    """Save GPU surface results to HDF5 (schema v7)."""
    from hifuku.surface import save_surface

    _out = DEMO_DIR / "surfaces_v2.h5"
    save_surface(
        surfaces,
        _out,
        alignment_paths=[fasta_paths[g] for g in gene_names],
        gene_labels=gene_names,
        anchor_trees=[r1, r2, r3],
        taxon_names=tt.labels,
        anchor_distances=triangle.dist,
        metric_quality=triangle.qual,
        global_positions=np.stack([triangle.P1, triangle.P2, triangle.P3]),
        seed=SEED,
    )
    mo.md(f"Saved to `{_out}`  ({_out.stat().st_size // 1024} KB)")
    h5_path = _out
    return (h5_path,)


@app.cell
def _(h5_path, mo):
    """Pre-compute V_grid cache for fast plotting."""
    from hifuku.surface import postprocess_surface

    postprocess_surface(h5_path)
    h5_path_cached = h5_path
    mo.md(f"Postprocess cache written to `{h5_path_cached}`")
    return (h5_path_cached,)


@app.cell
def _(SNAP_INDICES, gene_names, h5_path_cached, np, plt):
    """
    bias_frames: the scaled deposited bias -(gamma/(gamma-1)) * V at four snapshots.

    Reads the precomputed V_grid cache instead of re-evaluating the bias kernel
    at every round.  Frames are shown as -F (non-negative, bright = stable).
    A shared color scale per gene reveals how the bias fills in.
    Masked cells (V == 0, no bias coverage) appear white.
    """
    from hifuku.analysis2d import bias_frames_from_cache as _mfc

    _tri_x = np.array([1, 0, 0, 1])
    _tri_y = np.array([0, 1, 0, 0])
    _M = 0.05

    _n_genes = len(gene_names)
    _n_snaps = len(SNAP_INDICES)

    _fig, _axes = plt.subplots(
        _n_genes, _n_snaps,
        figsize=(4.0 * _n_snaps, 3.5 * _n_genes),
        squeeze=False,
    )

    _cmap = plt.cm.plasma.copy()
    _cmap.set_bad("white")

    for _gi, _gname in enumerate(gene_names):
        _frames, _snap_rounds, _grid_lam1, _grid_lam2 = _mfc(h5_path_cached, gene_index=_gi)
        _ext = (
            float(_grid_lam1[0]), float(_grid_lam1[-1]),
            float(_grid_lam2[0]), float(_grid_lam2[-1]),
        )

        # Map requested round numbers to nearest available cache snapshot indices.
        # cache V_grid uses 'xy' indexing: V[snap, lam2_row, lam1_col] — no transpose.
        _snap_idx = [int(np.argmin(np.abs(_snap_rounds - _si))) for _si in SNAP_INDICES]
        _actual   = [int(_snap_rounds[_k]) for _k in _snap_idx]

        _neg_f_snaps = [-np.ma.filled(_frames[_k], 0.0) for _k in _snap_idx]
        _vmax = max(float(a.max()) for a in _neg_f_snaps)
        if _vmax == 0.0:
            _vmax = 1.0

        for _col, (_k, _neg_f, _ar) in enumerate(zip(_snap_idx, _neg_f_snaps, _actual)):
            _ax = _axes[_gi][_col]
            _display = np.where(_frames.mask[_k], np.nan, _neg_f)

            _im = _ax.imshow(
                _display,
                origin="lower",
                extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
                aspect="equal",
                cmap=_cmap,
                vmin=0.0,
                vmax=_vmax,
                interpolation="nearest",
            )
            plt.colorbar(_im, ax=_ax, shrink=0.8, pad=0.02,
                         label="-F (nat)" if _col == _n_snaps - 1 else "")

            _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=3)
            _label = f"round {_ar}" if _ar > 0 else "probe-seeded"
            _ax.set_title(f"{_gname}  ({_label})", fontsize=7, pad=3)
            _ax.set_xlabel("λ₁", fontsize=7)
            _ax.set_ylabel("λ₂", fontsize=7)
            _ax.set_xlim(min(_ext[0] - _M, -_M), max(_ext[1] + _M, 1.0 + _M))
            _ax.set_ylim(min(_ext[2] - _M, -_M), max(_ext[3] + _M, 1.0 + _M))

    plt.suptitle(
        r"Scaled bias surface over rounds"
        "\n(plasma colormap: bright = stable, white = unexplored)",
        fontsize=10, y=1.01,
    )
    plt.tight_layout()
    _fig
    return


@app.cell
def _(gene_names, h5_path_cached, np, plt):
    """Accumulated bias V(λ₁, λ₂) at the final round, read from the postprocess cache."""
    import h5py as _h5py

    _tri_x = np.array([1, 0, 0, 1])
    _tri_y = np.array([0, 1, 0, 0])
    _M = 0.05

    _fig, _axes = plt.subplots(
        1, len(gene_names),
        figsize=(5.0 * len(gene_names), 4.5),
        squeeze=False,
    )
    _cmap = plt.cm.hot_r.copy()
    _cmap.set_bad("white")

    for _gi, (_gname, _ax) in enumerate(zip(gene_names, _axes[0])):
        with _h5py.File(h5_path_cached, "r") as _f:
            _cg    = _f[f"triplets/0/genes/{_gi}/cache"]
            _V_all = _cg["V_grid"][:]       # (n_snap, n_grid, n_grid) float32
            _lam1  = _cg["grid_lam1"][:]    # (n_grid,) float32
            _lam2  = _cg["grid_lam2"][:]    # (n_grid,) float32

        _V_final  = _V_all[-1].astype(np.float64)
        _mask_v   = _V_final == 0.0
        _ext      = (float(_lam1[0]), float(_lam1[-1]), float(_lam2[0]), float(_lam2[-1]))
        _V_show   = np.where(_mask_v, np.nan, _V_final)
        _unmasked = _V_final[~_mask_v]
        _vmax     = float(np.percentile(_unmasked, 99)) if len(_unmasked) > 0 else 1.0

        _im = _ax.imshow(
            _V_show,
            origin="lower",
            extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
            aspect="equal",
            cmap=_cmap,
            vmin=0.0,
            vmax=_vmax,
            interpolation="bilinear",
        )
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="V (nat)")
        _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=3)
        _ax.set_title(f"{_gname}  (accumulated bias, final round)", fontsize=9)
        _ax.set_xlabel("λ₁", fontsize=9)
        _ax.set_ylabel("λ₂", fontsize=9)
        _ax.set_xlim(min(_ext[0] - _M, -_M), max(_ext[1] + _M, 1.0 + _M))
        _ax.set_ylim(min(_ext[2] - _M, -_M), max(_ext[3] + _M, 1.0 + _M))

    plt.suptitle(
        r"Accumulated bias  $V(\lambda_1, \lambda_2)$  at final round"
        "\n(hot_r: bright = heavily biased / most explored; white = unvisited)",
        fontsize=10, y=1.02,
    )
    plt.tight_layout()
    _fig
    return


@app.cell
def _(gene_names, np, plt, surfaces):
    """Log-likelihood landscape: accepted MCMC samples colored by their logL value."""
    _tri_x = np.array([1, 0, 0, 1])
    _tri_y = np.array([0, 1, 0, 0])
    _M = 0.05

    _fig, _axes = plt.subplots(
        1, len(gene_names),
        figsize=(5.0 * len(gene_names), 4.5),
        squeeze=False,
    )
    _cmap = plt.cm.viridis

    for _gi, (_gname, _surf, _ax) in enumerate(zip(gene_names, surfaces, _axes[0])):
        _acc  = _surf.accepted.astype(bool)
        _l1   = np.asarray(_surf.lambda1)[_acc]
        _l2   = np.asarray(_surf.lambda2)[_acc]
        _logL = np.asarray(_surf.logL)[_acc]

        # Thin to at most 5000 points for display speed.
        _step = max(1, len(_l1) // 5000)
        _l1d, _l2d, _Ld = _l1[::_step], _l2[::_step], _logL[::_step]

        _vmin = float(np.percentile(_Ld, 5))
        _vmax = float(np.percentile(_Ld, 95))

        _sc = _ax.scatter(
            _l1d, _l2d,
            c=_Ld, cmap=_cmap,
            vmin=_vmin, vmax=_vmax,
            s=2, alpha=0.4, linewidths=0, rasterized=True,
        )
        plt.colorbar(_sc, ax=_ax, shrink=0.85, pad=0.02, label="log L")
        _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=3)
        _ax.set_title(
            f"{_gname}  ({_acc.sum():,} accepted / {_surf.n_samples:,} total)",
            fontsize=9,
        )
        _ax.set_xlabel("λ₁", fontsize=9)
        _ax.set_ylabel("λ₂", fontsize=9)
        _margin = float(_surf.h) + _M
        _ax.set_xlim(min(float(_l1.min()) - _margin, -_M),
                     max(float(_l1.max()) + _margin, 1.0 + _M))
        _ax.set_ylim(min(float(_l2.min()) - _margin, -_M),
                     max(float(_l2.max()) + _margin, 1.0 + _M))

    plt.suptitle(
        r"Log-likelihood landscape  $\log L(\lambda_1, \lambda_2)$"
        "\n(accepted samples; viridis: bright = high log L)",
        fontsize=10, y=1.02,
    )
    plt.tight_layout()
    _fig
    return


@app.cell
def _(gene_names, np, plt, surfaces):
    """
    elevation_map: the map elevation from the measured per-sample log-likelihood.

    Each cell shows a high quantile of logL over the samples in it, referenced to
    the per-gene maximum, so the peak is 0 and lower is worse.  This is the map.
    It does not depend on the bias or on delta_T.
    """
    from hifuku.analysis2d import elevation_map as _elevation_map
    from hifuku.analysis2d import grid_extent as _grid_extent

    _N_GRID = 64
    _tri_x  = np.array([1, 0, 0, 1])
    _tri_y  = np.array([0, 1, 0, 0])
    _M = 0.08

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.5), squeeze=False)
    _cmap = plt.cm.viridis.copy()
    _cmap.set_bad("white")

    for _gname, _surf, _ax in zip(gene_names, surfaces, _axes[0]):
        _ext = _grid_extent(_surf)
        _datum = float(np.asarray(_surf.logL).max())
        _elev = _elevation_map(_surf, n_grid=_N_GRID, extent=_ext, datum=_datum)
        _unmasked = _elev.compressed()
        _vmin = float(np.percentile(_unmasked, 5)) if len(_unmasked) else -1.0
        _display = np.where(_elev.mask, np.nan, np.asarray(_elev))
        _im = _ax.imshow(
            _display.T,
            origin="lower",
            extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
            aspect="equal",
            cmap=_cmap,
            vmin=_vmin,
            vmax=0.0,
            interpolation="bilinear",
        )
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02,
                     label="elevation (nat below peak)")
        _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=5)
        _ax.set_xlabel("λ₁", fontsize=9)
        _ax.set_ylabel("λ₂", fontsize=9)
        _ax.set_title(f"{_gname} — elevation (measured logL)", fontsize=9)
        _ax.set_xlim(min(_ext[0] - _M, -_M), max(_ext[1] + _M, 1.0 + _M))
        _ax.set_ylim(min(_ext[2] - _M, -_M), max(_ext[3] + _M, 1.0 + _M))

    plt.suptitle("Map elevation from measured log-likelihood", fontsize=11)
    plt.tight_layout()
    _fig
    return


@app.cell
def _(gene_names, np, plt, surfaces):
    """
    reweighted_coverage: Tiwary-Parrinello reweighted KDE of the sample positions.

    This is an exploration diagnostic, not the map.  Each sample j is weighted by
    exp(v_now_j / delta_T), which removes the bias.  A Gaussian KDE (Scott
    bandwidth) gives the reweighted density rho.  The plotted surface is
    -kT * log(rho) + const, shifted so its minimum is 0, and a low value marks a
    well-covered region.  Accepted sample positions are overlaid as a scatter.
    """
    from hifuku.analysis2d import reweighted_coverage as _reweighted_coverage
    from hifuku.analysis2d import grid_extent as _grid_extent

    _N_GRID = 64
    _tri_x  = np.array([1, 0, 0, 1])
    _tri_y  = np.array([0, 1, 0, 0])
    #_COLORS = {"geneA": "#e63946", "geneB": "#2a9d8f", "geneC": "#f4a261"}
    _COLORS = {"geneA": "white", "geneB": "white", "geneC": "white"}
    _M = 0.08   # axis margin beyond data extent

    _fig, _axes = plt.subplots(1, 3, figsize=(14, 4.5), squeeze=False)

    _cmap = plt.cm.viridis_r.copy()
    _cmap.set_bad("white")

    for _gi, (_gname, _surf, _ax) in enumerate(
        zip(gene_names, surfaces, _axes[0])
    ):
        _F = _reweighted_coverage(_surf, n_grid=_N_GRID)
        _ext = _grid_extent(_surf)   # (l1min, l1max, l2min, l2max) data-driven

        # vmin = 0 (most stable), vmax = 95th percentile (clip outliers).
        # Use .compressed() to get a plain ndarray so np.percentile does not
        # trigger the MaskedArray partition warning.
        _unmasked = _F.compressed()
        _vmax = float(np.percentile(_unmasked, 95)) if len(_unmasked) > 0 else 1.0

        _display = np.where(_F.mask, np.nan, np.asarray(_F))

        _im = _ax.imshow(
            _display.T,
            origin="lower",
            extent=[_ext[0], _ext[1], _ext[2], _ext[3]],
            aspect="equal",
            cmap=_cmap,
            vmin=0.0,
            vmax=_vmax,
            interpolation="bilinear",
        )
        plt.colorbar(_im, ax=_ax, shrink=0.85, pad=0.02, label="coverage (nat)")

        # Accepted sample positions (thinned for readability)
        _acc  = _surf.accepted.astype(bool)
        _l1a  = _surf.lambda1[_acc]
        _l2a  = _surf.lambda2[_acc]
        _step = max(1, len(_l1a) // 2000)   # show at most ~2000 points
        _ax.scatter(_l1a[::_step], _l2a[::_step],
                    s=1.5, alpha=0.25, color=_COLORS[_gname],
                    linewidths=0, rasterized=True, zorder=4)

        # Simplex boundary
        _ax.plot(_tri_x, _tri_y, color="0.5", lw=0.8, ls="--", zorder=5)

        # Anchor labels
        for _n, _x, _y in zip(gene_names,
                               [1.03, -0.05, -0.05],
                               [0.00, 1.03, -0.05]):
            _ax.text(_x, _y, f"NJ({_n})", fontsize=6,
                     ha="left" if _x > 0.5 else "right")

        _ax.set_xlabel("λ₁", fontsize=9)
        _ax.set_ylabel("λ₂", fontsize=9)
        _ax.set_title(
            f"{_gname} — TP-reweighted KDE\n"
            f"({_acc.sum():,} accepted / {_surf.n_samples:,} total)",
            fontsize=9,
        )
        # Keep anchor triangle visible even when data is off-triangle
        _ax.set_xlim(min(_ext[0] - _M, -_M), max(_ext[1] + _M, 1.0 + _M))
        _ax.set_ylim(min(_ext[2] - _M, -_M), max(_ext[3] + _M, 1.0 + _M))

    plt.suptitle(
        r"Reweighted sampling coverage (Tiwary-Parrinello KDE)"
        "\n(viridis_r: dark = stable, bright = unstable; white = unsampled / no coverage)",
        fontsize=10, y=1.02,
    )
    plt.tight_layout()
    _fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
