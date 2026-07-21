import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import math
    import random as stdlib_random
    import subprocess
    from pathlib import Path

    import dendropy
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
    import seaborn as sns
    from matplotlib.colors import LogNorm, Normalize
    from matplotlib.ticker import MaxNLocator
    from dendropy.simulate import treesim as dendropy_treesim

    plt.rcParams["figure.dpi"] = 150
    return (
        LogNorm,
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

    # Surface run parameters (small for demo speed on CPU)
    N_CHAINS        = 10
    N_ROUNDS        = 50
    STEPS_PER_ROUND = 25
    N_PROBE         = 80
    KBT             = 1.0
    # delta_T = kT * (gamma - 1).  The GPU path auto-derives gamma from the
    # probe via gamma = 1 + 2*sigma_logL^2/kT.  For these 12-taxon/500-site
    # trees, sigma_logL ≈ 3.8 nats → gamma ≈ 30 → delta_T ≈ 29.
    # delta_T=4 (gamma=1.25) was 7x too small: bias grows nearly untempered,
    # builds a v≈49-nat volcano around each anchor, and ejects chains outward
    # on the first few rounds.  They cannot return (acceptance cost = -49/4 log
    # units) and spend the rest of the run in unexplored flat space.
    DELTA_T         = 30.0
    N_MAX           = 128
    # Override membrane tension for demo: default (2.0) gives h ≈ 0.017, too small
    # relative to the explored region (~2 lambda units). 15× gives h ≈ 0.13,
    # covering ~5-10% of exploration range with 128 particles.
    MEMBRANE_TENSION = 15.0

    # Gene specs: (name, n_nni, nni_seed, branch_scale)
    # geneA = base topology; geneB and geneC are NNI-perturbed variants.
    GENE_SPECS = [
        ("geneA", 0, 0,    1.00),
        ("geneB", 2, 1001, 1.00),
        ("geneC", 4, 2002, 1.00),
    ]
    return (
        DELTA_T,
        DEMO_DIR,
        GENE_SPECS,
        IQTREE,
        KBT,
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
    # 2D CV surface demo

    This notebook demonstrates the 2D collective-variable (2D-CV) metadynamics
    path on a small simulated dataset.

    **What it shows:**

    - Building the demo dataset: a random 8-taxon base tree, three gene-specific
      source trees derived by NNI permutation, AliSim-simulated DNA alignments,
      and IQ-TREE ML reconstructions.
    - The 2D coordinate system: source trees and ML trees plotted in the
      (lambda1, lambda2) barycentric chart defined by the three NJ anchor trees.
    - The bias surface evolution: seaborn heatmaps of V(lambda1, lambda2) at
      four rounds per gene, with particle positions overlaid as white markers.
    - The likelihood surfaces: scatter of accepted (lambda1, lambda2) samples
      colored by log-likelihood for each gene.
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
    """Load alignments, compute NJ trees, validate anchors, project source/ML trees."""
    from hifuku.alignment import load_alignment
    from hifuku.anchor_triangle import AnchorTriangle, CBSMetric, barycentric, validate_anchors
    from hifuku.nj import nj_tree
    from hifuku.surface import _set_glidx as set_glidx
    from hifuku.taxa import TaxonTable
    from hifuku.tree_io import read_tree

    # Shared taxon table; registering all genes in one pass
    tt   = TaxonTable()
    alns = {}
    for _name, *_ in GENE_SPECS:
        alns[_name] = load_alignment(str(fasta_paths[_name]), taxon_table=tt)

    # NJ anchor trees
    nj_trees  = {_name: nj_tree(alns[_name], tt) for _name, *_ in GENE_SPECS}
    gene_names = [g[0] for g in GENE_SPECS]
    r1, r2, r3 = (nj_trees[g] for g in gene_names)

    # Build the 2D coordinate system
    P1, P2, P3, dist, qual = validate_anchors(r1, r2, r3)
    triangle = AnchorTriangle(P1=P1, P2=P2, P3=P3, r1=r1, r2=r2, r3=r3, dist=dist, qual=qual)

    # Project a HifukuTree into barycentric coordinates
    metric = CBSMetric()

    def _project(htree):
        set_glidx(htree, tt)
        s1, s2, s3 = (float(metric(htree, a)[0]) for a in (r1, r2, r3))
        lam, z = barycentric(s1, s2, s3, triangle)
        return lam[:2].copy(), float(z)

    # Load and project source trees
    src_bary = {}
    for _name in gene_names:
        _t = read_tree(str(src_tree_paths[_name]), tt)
        src_bary[_name], _ = _project(_t)

    # Load and project ML trees
    ml_bary = {}
    for _name in gene_names:
        _t = read_tree(str(ml_tree_paths[_name]), tt)
        ml_bary[_name], _ = _project(_t)

    mo.md(
        "Anchor triangle built. "
        f"Triangle quality Q = {triangle.qual.min():.3f} (pairwise B_frac min)."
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

    # Draw the anchor triangle (unit triangle in the barycentric chart)
    _tri_verts = np.array([[1, 0], [0, 1], [0, 0], [1, 0]])
    _ax.plot(_tri_verts[:, 0], _tri_verts[:, 1],
             color="0.6", lw=1.0, ls="--", zorder=1)

    # Label anchor vertices
    for _name, (_lx, _ly), _ha, _va in [
        (gene_names[0], (1.02, -0.02), "left",   "top"),
        (gene_names[1], (-0.04, 1.02), "right",  "bottom"),
        (gene_names[2], (-0.04, -0.04), "right", "top"),
    ]:
        _ax.text(_lx, _ly, f"NJ({_name})", ha=_ha, va=_va,
                 fontsize=8, color=_COLORS[_name])

    # Scatter source trees and ML trees
    for _name in gene_names:
        _c  = _COLORS[_name]
        _sl = src_bary[_name]
        _ml = ml_bary[_name]
        _ax.scatter(*_sl, marker="o", s=70, color=_c, zorder=4,
                    edgecolors="white", linewidths=0.6)
        _ax.scatter(*_ml, marker="s", s=70, color=_c, zorder=4,
                    edgecolors="white", linewidths=0.6)
        # Connect source to ML tree with a thin line
        _ax.plot([_sl[0], _ml[0]], [_sl[1], _ml[1]],
                 color=_c, lw=0.8, alpha=0.6, zorder=3)

    # Legend
    _patches = [
        mpatches.Patch(color="0.4", label="source tree (circle)"),
        mpatches.Patch(color="0.4", label="ML tree (square)"),
    ] + [
        mpatches.Patch(color=_COLORS[n], label=n) for n in gene_names
    ]
    _ax.legend(handles=_patches, fontsize=7, loc="upper right",
               framealpha=0.7)

    _ax.set_xlabel("λ₁", fontsize=10)
    _ax.set_ylabel("λ₂", fontsize=10)
    _ax.set_title("2D CV coordinate system\nSource trees (○) and ML trees (□)", fontsize=9)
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
    """Run CPU 2D metadynamics for all three genes."""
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
    )

    _n_samp = surfaces[0].n_samples
    mo.md(
        f"Surface run complete.  "
        f"{N_ROUNDS} rounds × {STEPS_PER_ROUND} steps × {N_CHAINS} chains "
        f"= {_n_samp} samples per gene."
    )
    return (probe_result, surfaces)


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
    """Save surface results to HDF5 (schema v7, idempotent)."""
    from hifuku.surface import save_surface

    _out = DEMO_DIR / "surfaces.h5"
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
    mo.md(f"Saved → `{_out}`  ({_out.stat().st_size // 1024} KB)")
    return


@app.cell(hide_code=True)
def _(LogNorm, N_ROUNDS, gene_names, np, plt, surfaces):
    """Bias surface snapshots: viridis heatmap + particle overlay per gene per round."""

    def _bias_panel(ax, surface, snap_idx, title):
        from hifuku.kernel_particle import KernelParticleSurface

        pos = surface.bias_round_positions[snap_idx]  # (N_max, 2)
        wts = surface.bias_round_weights[snap_idx]    # (N_max,)
        h   = surface.h

        kps = KernelParticleSurface(pos.copy(), h)
        kps._weights[:] = wts

        # Grid bounds: particle extents + 20% margin on each side
        l1_all, l2_all = pos[:, 0], pos[:, 1]
        dx = max(l1_all.max() - l1_all.min(), 0.05)
        dy = max(l2_all.max() - l2_all.min(), 0.05)
        l1_lo, l1_hi = l1_all.min() - 0.2 * dx, l1_all.max() + 0.2 * dx
        l2_lo, l2_hi = l2_all.min() - 0.2 * dy, l2_all.max() + 0.2 * dy

        R   = 40
        l1v = np.linspace(l1_lo, l1_hi, R)
        l2v = np.linspace(l2_lo, l2_hi, R)
        pts = np.array([[a, b] for b in l2v for a in l1v])
        V   = kps.evaluate_batch(pts).reshape(R, R)

        # imshow with LogNorm; clip to a positive floor so zero-weight regions
        # don't break the log scale.  origin='lower' + extent puts data
        # coordinates on the axes, so particle scatter needs no pixel math.
        V_floor = max(V[V > 0].min(), 1e-9) if (V > 0).any() else 1e-9
        V_pos   = np.clip(V, V_floor, None)
        im = ax.imshow(
            V_pos,
            cmap="viridis",
            norm=LogNorm(vmin=V_floor, vmax=float(V_pos.max())),
            origin="lower",
            extent=[l1_lo, l1_hi, l2_lo, l2_hi],
            aspect="auto",
        )
        plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)

        # Particle positions in data coordinates
        ax.scatter(pos[:, 0], pos[:, 1], s=4, c="white", alpha=0.7,
                   linewidths=0, zorder=5)

        ax.set_title(title, fontsize=7, pad=3)
        ax.set_xlabel("λ₁", fontsize=7)
        ax.set_ylabel("λ₂", fontsize=7)

    _snap_rounds = [0,
                    N_ROUNDS // 3,
                    2 * N_ROUNDS // 3,
                    N_ROUNDS]
    _n_genes = len(gene_names)
    _n_snaps = len(_snap_rounds)

    _fig, _axes = plt.subplots(
        _n_genes, _n_snaps,
        figsize=(4.0 * _n_snaps, 3.5 * _n_genes),
    )

    for _gi, (_gname, _surf) in enumerate(zip(gene_names, surfaces)):
        for _si, _rnd in enumerate(_snap_rounds):
            _ax = _axes[_gi][_si]
            _label = "probe-seeded" if _rnd == 0 else f"round {_rnd}"
            _bias_panel(_ax, _surf, _rnd, f"{_gname}  ({_label})")

    plt.suptitle("Bias surface V(λ₁, λ₂) snapshots", fontsize=11, y=1.01)
    plt.tight_layout()
    _fig
    return


@app.cell
def _(gene_names, np, plt, surfaces):
    """Likelihood surfaces: accepted sample positions colored by log-likelihood."""

    # Draw triangle helper
    def _draw_triangle(ax):
        _v = np.array([[1, 0], [0, 1], [0, 0], [1, 0]])
        ax.plot(_v[:, 0], _v[:, 1], color="0.7", lw=0.8, ls="--", zorder=1)

    _fig, _axes = plt.subplots(1, 3, figsize=(13, 4))

    for _gi, (_gname, _surf, _ax) in enumerate(zip(gene_names, surfaces, _axes)):
        _acc = _surf.accepted.astype(bool)
        _l1  = _surf.lambda1[_acc]
        _l2  = _surf.lambda2[_acc]
        _ll  = _surf.logL[_acc]

        # Color by logL (viridis)
        _sc = _ax.scatter(
            _l1, _l2,
            c=_ll, cmap="viridis",
            s=4, alpha=0.5, linewidths=0, rasterized=True,
        )
        plt.colorbar(_sc, ax=_ax, label="log L", fraction=0.046, pad=0.04)

        _draw_triangle(_ax)

        # Mark the anchor vertices
        _ax.scatter([1, 0, 0], [0, 1, 0], marker="^", s=60,
                    color=["#e63946", "#2a9d8f", "#f4a261"],
                    edgecolors="white", linewidths=0.6, zorder=5)
        for _n, _x, _y in zip(gene_names, [1.03, -0.04, -0.04], [0, 1.03, -0.04]):
            _ax.text(_x, _y, f"NJ({_n})", fontsize=6,
                     ha="left" if _x > 0.5 else "right")

        _ax.set_xlabel("λ₁", fontsize=9)
        _ax.set_ylabel("λ₂", fontsize=9)
        _ax.set_title(f"{_gname} likelihood surface\n({_acc.sum()} accepted samples)",
                      fontsize=9)

    plt.suptitle("Likelihood surfaces  F(λ₁, λ₂) — accepted samples colored by log L",
                 fontsize=10, y=1.02)
    plt.tight_layout()
    _fig
    return


if __name__ == "__main__":
    app.run()
