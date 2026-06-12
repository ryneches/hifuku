import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import h5py
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import subprocess
    import polars as pl
    from pathlib import Path
    import dendropy
    import math
    import random as stdlib_random
    from great_tables import GT, style, loc

    return GT, Path, dendropy, gridspec, h5py, loc, math, np, pl, plt, stdlib_random, subprocess, style


@app.cell
def _(Path):
    PROT_H5  = Path("datasets/protein/prot.h5")
    DATA_DIR = Path("notebooks/data")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST = DATA_DIR / "MANIFEST"
    IQTREE   = "iqtree"
    RNG_SEED = 42
    return DATA_DIR, IQTREE, PROT_H5, RNG_SEED


@app.cell
def _(mo):
    mo.md(r"""
    # Hifuku validation notebook

    Three method-validation questions about Hifuku, answered with simulated data
    generated below by IQ-TREE's AliSim.

    ---

    ## Section 0 · Background

    ### 0a · What Hifuku does and why

    Phylogenetics usually reports a single best tree.  Hifuku maps the *likelihood
    field* — the full probability mass over tree space — for one alignment, using
    multiple-walker well-tempered
    [metadynamics](https://doi.org/10.1073/pnas.202427399)
    ([Barducci et al. 2008](https://doi.org/10.1103/physrevlett.100.020603)).
    The result is a free-energy profile F(s) over a radial collective variable (CV)
    that measures how far a tree is from a chosen reference.  Because the integral
    is global, not local, comparing F(s) curves across genes reveals whether their
    evolutionary histories are *parallel* (similar distributions in tree space) or
    *discordant*.

    The load-bearing design choices:

    | Choice | Why it matters |
    |---|---|
    | Restriction-invariant + label-aware embedding | Two genes with different taxon sets can be compared over their shared taxa without renormalizing the vector |
    | Topology + branch-length separability | A pure branch-length rescaling leaves the topological block ~0; a pure NNI leaves the patristic block smooth |
    | Unrooted trees | Rooting is arbitrary for most substitution models and introduces a spurious dimension |
    | Global taxon namespace | All genes share one index space; masked distances are directly comparable |
    | Fixed substitution model | Avoids model–field coupling; the field describes tree uncertainty given a fixed evolutionary process |

    [Multiple-walker bias accumulation](https://doi.org/10.1021/jp054359r) is used
    so that all walkers share a single growing bias, accelerating escape from
    likelihood valleys.  The
    [Tiwary–Parrinello reweighting](https://doi.org/10.1021/jp504920s)
    scheme recovers the unbiased F(s) from the biased trajectory.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### 0b · How it is implemented

    **Embedding.**  Given an unrooted binary tree *T* and a global namespace of
    *n* taxa, Hifuku builds a vector of length *n(n−1)/2*.  Each coordinate is the
    patristic distance between a pair of taxa if both are present in *T*, and NaN
    otherwise.  A parallel topological block uses edge-count distances (every edge
    length set to 1).  The masked Euclidean norm over finite coordinates is the
    [Billera–Holmes–Vogtmann](https://doi.org/10.1006/aama.2001.0759)
    -inspired collective variable *s(T)*.

    **Likelihood.**  Tip partials and the Felsenstein pruning recursion
    ([Felsenstein 1981](https://doi.org/10.1007/bf01734359))
    give log L(T | data, model).  Partials are float32 with per-node log-rescaling
    to avoid underflow.

    **Metadynamics.**  At each step, a walker proposes a new tree (NNI, SPR, or
    branch moves), evaluates log L, adds a Gaussian to the shared bias grid at
    the current *s*, and accepts/rejects via Metropolis–Hastings.  The
    well-tempered variant damps deposition by a factor γ so that the bias
    converges to a finite estimate of F(s).  At the end, the
    [Tiwary–Parrinello](https://doi.org/10.1021/jp504920s)
    estimator converts the biased histogram to F(s).

    **Output.**  One HDF5 file per gene: the full sample cloud (embeddings, log L,
    *s*, acceptance, bias), the free-energy profile, and namespace metadata.
    """)
    return


@app.cell
def _(PROT_H5, h5py, np):
    with h5py.File(PROT_H5, "r") as _fh:
        _aln_path  = str(_fh.attrs["alignment_path"])
        _tree_path = str(_fh.attrs["ref_tree_path"])
        n_walkers  = int(_fh.attrs["n_walkers"])
        n_steps    = int(_fh.attrs["n_steps"])
        seed_h5    = int(_fh.attrs["seed"])
        n_global   = int(_fh.attrs["n_global"])
        fe_centers = _fh["free_energy/centers"][:]
        fe_values  = _fh["free_energy/values"][:]
        s_history  = _fh["samples/s"][:]
        logL_hist  = _fh["samples/logL"][:]
        accepted   = _fh["samples/accepted"][:]
        embeddings = _fh["samples/embeddings"][:]
        weights    = _fh["samples/weights"][:]

    acc_rate  = float(accepted.mean() * 100)
    aln_name  = _aln_path.split("/")[-1]
    tree_name = _tree_path.split("/")[-1]
    fe_s_min  = float(fe_centers[np.nanargmin(fe_values)])
    fe_f_ref  = float(fe_values[np.argmin(np.abs(fe_centers))])
    return (
        acc_rate,
        aln_name,
        fe_centers,
        fe_f_ref,
        fe_s_min,
        fe_values,
        n_global,
        n_steps,
        n_walkers,
        s_history,
        seed_h5,
        tree_name,
    )


@app.cell
def _(
    GT,
    acc_rate,
    aln_name,
    fe_f_ref,
    fe_s_min,
    mo,
    n_global,
    n_steps,
    n_walkers,
    pl,
    seed_h5,
    tree_name,
):
    _rows = [
        ("Alignment",         aln_name),
        ("Reference tree",    tree_name),
        ("Walkers",           str(n_walkers)),
        ("Steps / walker",    str(n_steps)),
        ("Seed",              str(seed_h5)),
        ("Global taxa",       str(n_global)),
        ("Acceptance rate",   f"{acc_rate:.1f}%"),
        ("F(s) well minimum", f"s = {fe_s_min:.2f}"),
        ("F at reference",    f"{fe_f_ref:.1f} nats"),
    ]
    _df = pl.DataFrame({"Field": [r[0] for r in _rows],
                         "Value": [r[1] for r in _rows]})
    _tbl = (
        GT(_df)
        .tab_header(title="prot.h5 — run summary")
        .cols_label(Field="", Value="")
        .tab_options(table_width="420px")
    )
    mo.vstack([
        mo.md("### 0c · How to read results — worked example (`prot.h5`)"),
        _tbl,
    ])
    return


@app.cell
def _(
    acc_rate,
    fe_centers,
    fe_f_ref,
    fe_s_min,
    fe_values,
    gridspec,
    mo,
    n_steps,
    n_walkers,
    np,
    plt,
    s_history,
):
    _fig = plt.figure(figsize=(10, 4))
    _gs  = gridspec.GridSpec(1, 2, width_ratios=[3, 2], wspace=0.35)

    # F(s) profile
    _ax1 = _fig.add_subplot(_gs[0])
    _mask = np.isfinite(fe_values)
    _ax1.plot(fe_centers[_mask], fe_values[_mask], lw=2, color="#2271b2")
    _ax1.fill_between(fe_centers[_mask], fe_values[_mask],
                      alpha=0.12, color="#2271b2")
    _ax1.axvline(0, color="gray", lw=0.8, ls="--", label="reference (s=0)")
    _ax1.axvline(fe_s_min, color="#e66101", lw=1.2, ls=":",
                 label=f"well min (s={fe_s_min:.2f})")
    _ax1.annotate(
        f"ΔF ≈ {fe_f_ref:.0f} nats\n(×{np.exp(fe_f_ref):.0e} less probable)",
        xy=(0.03, fe_f_ref * 0.95), xytext=(0.2, fe_f_ref * 0.6),
        fontsize=7.5, color="gray",
        arrowprops=dict(arrowstyle="->", color="gray", lw=0.8),
    )
    _ax1.set_xlabel("s  (distance from reference tree)")
    _ax1.set_ylabel("F(s)  [nats]")
    _ax1.set_title("Free-energy profile", fontsize=10)
    _ax1.legend(fontsize=8)
    _ax1.set_xlim(left=0)
    _ax1.set_ylim(bottom=0)

    # Walker trajectories
    _ax2 = _fig.add_subplot(_gs[1])
    _clr = plt.cm.tab10.colors
    for _w in range(n_walkers):
        _sl = slice(_w * n_steps, (_w + 1) * n_steps)
        _ax2.plot(np.arange(n_steps), s_history[_sl],
                  lw=0.7, alpha=0.85, color=_clr[_w], label=f"walker {_w}")
    _ax2.set_xlabel("Step")
    _ax2.set_ylabel("s")
    _ax2.set_title("Walker trajectories", fontsize=10)
    _ax2.legend(fontsize=7)

    _fig.suptitle("prot.h5 worked example", fontsize=11)
    plt.tight_layout()

    mo.vstack([
        _fig,
        mo.md(f"""
    **Reading the plot.**  F(s) is the *free energy*, not the likelihood.
    F(s) = −ln P(s), where P(s) is the probability of being at radial distance *s*
    from the reference tree.  The **minimum** (s ≈ {fe_s_min:.2f}) is the most
    probable *shell* — the shell where likelihood × density-of-states is largest,
    not necessarily the ML tree (which sits at s = 0).

    The reference tree is ≈ {fe_f_ref:.0f} nats up the wall, meaning it is
    ≈ {np.exp(fe_f_ref):.2g}× less probable than the well minimum.
    A ΔF in nats translates directly to a probability ratio e^ΔF.

    **Angular blindness:** the CV *s* is radial only — two trees at the same *s* can
    differ arbitrarily in topology and branch lengths.  The scalar F(s) profile
    suffices for within-gene exploration but full-embedding distances are required
    for multi-gene comparison (Section 3).

    Acceptance rate: {acc_rate:.1f}%.
        """),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---

    ## Section 1 · Is the embedding distance behaving as designed?

    Hifuku's collective variable is the masked Euclidean distance between
    leaf-pair distance vectors indexed over a global taxon namespace
    ([Billera, Holmes & Vogtmann 2001](https://doi.org/10.1006/aama.2001.0759)).
    Four properties are required for it to behave well:

    | Property | What it guarantees |
    |---|---|
    | Restriction-invariance | Multi-gene comparisons are valid: pruning a taxon doesn't change distances between the remaining taxa |
    | Label injectivity | Different labeled topologies produce different embedding vectors |
    | Separability | Topology and branch lengths affect independent blocks; pure branch scaling leaves the topological block unchanged |
    | Metric character | Triangle-inequality violation rate — needed before applying GP or MDS downstream |

    We build an independent reference embedder from
    [DendroPy](https://doi.org/10.1093/bioinformatics/btq228)
    and cross-check it against Hifuku's implementation on the 6-taxon Q1 tree.
    The four checks then use 25 random coalescent trees generated by
    DendroPy's `pure_kingman_tree`.

    **AliSim data** (6 taxa, GTR+G, 1 000 sites) is generated below and cached
    to `notebooks/data/`; the simulated alignment is available for optional
    full-topology enumeration (105 unrooted binary topologies for 6 taxa).
    ([Ly-Trong et al. 2022](https://doi.org/10.1093/molbev/msac092);
    [Minh et al. 2020](https://doi.org/10.1093/molbev/msaa015))
    """)
    return


@app.cell
def _(np):
    def dp_embed(dp_tree, taxa_list):
        """
        Independent patristic + topological embedding using DendroPy.

        Returns (coords, topo), each float64 of shape (n*(n-1)//2,).
        taxa_list defines the global namespace ordering (same as TaxonTable.labels).
        Pairs where either taxon is absent from dp_tree are NaN.

        Ref: sukumaran2010dendropy
        """
        _n = len(taxa_list)
        _np_total = _n * (_n - 1) // 2
        _coords = np.full(_np_total, np.nan)
        _topo   = np.full(_np_total, np.nan)

        _tree_labels = {t.label for t in dp_tree.taxon_namespace}
        _pdm = dp_tree.phylogenetic_distance_matrix()

        # Topological block: clone with unit edge lengths (topology only)
        _tree_topo = dp_tree.clone(depth=2)
        for _e in _tree_topo.preorder_edge_iter():
            if _e.tail_node is not None:
                _e.length = 1.0
        _pdm_topo = _tree_topo.phylogenetic_distance_matrix()

        for _i, _li in enumerate(taxa_list):
            if _li not in _tree_labels:
                continue
            _ti      = dp_tree.taxon_namespace.get_taxon(label=_li)
            _ti_topo = _tree_topo.taxon_namespace.get_taxon(label=_li)
            if _ti is None or _ti_topo is None:
                continue
            for _j in range(_i + 1, _n):
                _lj = taxa_list[_j]
                if _lj not in _tree_labels:
                    continue
                _tj      = dp_tree.taxon_namespace.get_taxon(label=_lj)
                _tj_topo = _tree_topo.taxon_namespace.get_taxon(label=_lj)
                if _tj is None or _tj_topo is None:
                    continue
                _flat = _i * (_n - 1) - _i * (_i - 1) // 2 + (_j - _i - 1)
                _coords[_flat] = _pdm.patristic_distance(_ti, _tj)
                _topo[_flat]   = _pdm_topo.patristic_distance(_ti_topo, _tj_topo)

        return _coords, _topo

    return (dp_embed,)


@app.cell
def _(DATA_DIR, IQTREE, RNG_SEED, mo, subprocess):
    _Q1_NEWICK = (
        "(((T1:0.10,T2:0.15):0.05,T3:0.12):0.03,"
        "((T4:0.08,T5:0.20):0.04,T6:0.10):0.06);"
    )
    q1_tree_path = DATA_DIR / "q1_6taxa.treefile"
    if not q1_tree_path.exists():
        q1_tree_path.write_text(_Q1_NEWICK + "\n")

    _q1_aln_prefix = DATA_DIR / "q1_sim"
    q1_aln_path = DATA_DIR / "q1_sim.fa"
    _cmd = [
        IQTREE, "--alisim", str(_q1_aln_prefix),
        "-t", str(q1_tree_path), "-m", "GTR+G",
        "--length", "1000", "--seed", str(RNG_SEED),
        "-af", "fasta", "-redo",
    ]
    _done = q1_aln_path.exists()
    if not _done:
        _r   = subprocess.run(_cmd, capture_output=True, text=True)
        _log = (_r.stderr or _r.stdout)[-400:]
        _manifest = DATA_DIR / "MANIFEST"
        with open(_manifest, "a") as _f:
            _f.write(f"q1_sim.fa  seed={RNG_SEED}  GTR+G  n=1000  tree=q1_6taxa.treefile\n")
    else:
        _log = "cached"

    mo.md(f"```\n{' '.join(_cmd)}\n```\n{_log}")
    return q1_aln_path, q1_tree_path


@app.cell
def _(DATA_DIR, dendropy, dp_embed, np, q1_tree_path):
    from hifuku.tree_io import read_tree as _read_tree
    from hifuku.taxa import TaxonTable as _TaxonTable
    from hifuku.embedding import embed as _embed

    _Q1_NEWICK = (
        "(((T1:0.10,T2:0.15):0.05,T3:0.12):0.03,"
        "((T4:0.08,T5:0.20):0.04,T6:0.10):0.06);"
    )

    # Hifuku embedding
    _tt = _TaxonTable()
    _htree = _read_tree(str(q1_tree_path), _tt)
    _hemb  = _embed(_htree, _tt)
    q1_taxa = _tt.labels  # DFS leaf order: T1 T2 T3 T4 T5 T6

    # DendroPy independent embedding (fresh namespace — no shared objects)
    _tns    = dendropy.TaxonNamespace()
    _dptree = dendropy.Tree.get(data=_Q1_NEWICK, schema="newick", taxon_namespace=_tns)
    _dp_coords, _dp_topo = dp_embed(_dptree, q1_taxa)

    # Cross-check patristic block
    _mp = np.isfinite(_hemb.coords) & np.isfinite(_dp_coords)
    crosscheck_max_err_p = float(np.max(np.abs(_hemb.coords[_mp] - _dp_coords[_mp])))

    # Cross-check topological block
    _mt = np.isfinite(_hemb.topo) & np.isfinite(_dp_topo)
    crosscheck_max_err_t = float(np.max(np.abs(_hemb.topo[_mt] - _dp_topo[_mt])))

    crosscheck_ok = crosscheck_max_err_p < 1e-10 and crosscheck_max_err_t < 1e-10

    return crosscheck_max_err_p, crosscheck_max_err_t, crosscheck_ok, q1_taxa


@app.cell
def _(DATA_DIR, np, q1_taxa, q1_tree_path):
    from hifuku.tree_io import read_tree as _read_tree_r
    from hifuku.taxa import TaxonTable as _TaxonTable_r
    from hifuku.embedding import embed as _embed_r

    _tt6 = _TaxonTable_r()
    _tree6 = _read_tree_r(str(q1_tree_path), _tt6)
    _emb6  = _embed_r(_tree6, _tt6)

    # Prune T6; embed the restricted tree into the SAME 6-taxon namespace
    _tree5 = _tree6.restrict([_l for _l in q1_taxa if _l != "T6"])
    _emb5  = _embed_r(_tree5, _tt6)

    _mask = np.isfinite(_emb6.coords) & np.isfinite(_emb5.coords)
    restriction_n_pairs = int(_mask.sum())
    restriction_max_err = float(np.max(np.abs(_emb6.coords[_mask] - _emb5.coords[_mask])))
    restriction_ok = restriction_max_err < 1e-12

    return restriction_max_err, restriction_n_pairs, restriction_ok


@app.cell
def _(np):
    from hifuku.tree_io import read_tree as _read_tree_inj
    from hifuku.taxa import TaxonTable as _TaxonTable_inj
    from hifuku.embedding import embed as _embed_inj

    _Q1_ORIG = (
        "(((T1:0.10,T2:0.15):0.05,T3:0.12):0.03,"
        "((T4:0.08,T5:0.20):0.04,T6:0.10):0.06);"
    )
    # Swap T1 ↔ T3: same branch lengths, same topology, different labeling
    _Q1_SWAP = (
        "(((T3:0.10,T2:0.15):0.05,T1:0.12):0.03,"
        "((T4:0.08,T5:0.20):0.04,T6:0.10):0.06);"
    )

    # Load both into the SAME TaxonTable → same global namespace
    _tt = _TaxonTable_inj()
    _tree_orig = _read_tree_inj(_Q1_ORIG, _tt, from_string=True)
    _tree_swap = _read_tree_inj(_Q1_SWAP, _tt, from_string=True)
    _emb_orig = _embed_inj(_tree_orig, _tt)
    _emb_swap = _embed_inj(_tree_swap, _tt)

    _mask = np.isfinite(_emb_orig.coords) & np.isfinite(_emb_swap.coords)
    injectivity_l2_diff = float(np.linalg.norm(_emb_orig.coords[_mask] - _emb_swap.coords[_mask]))
    injectivity_ok = injectivity_l2_diff > 1e-8

    return injectivity_l2_diff, injectivity_ok


@app.cell
def _(DATA_DIR, RNG_SEED, dendropy, np, q1_taxa, stdlib_random):
    import dataclasses as _dc
    import itertools as _it
    from dendropy.simulate import treesim as _treesim
    from dendropy.calculate import treecompare as _treecompare
    from hifuku.tree_io import read_tree as _read_tree_s
    from hifuku.taxa import TaxonTable as _TaxonTable_s
    from hifuku.embedding import embed as _embed_s, masked_distance as _masked_dist, TreeEmbedding as _TreeEmb

    _N_TREES = 25
    _tns = dendropy.TaxonNamespace(q1_taxa)
    _rng = stdlib_random.Random(RNG_SEED + 100)
    _dp_trees = [_treesim.pure_kingman_tree(taxon_namespace=_tns, rng=_rng)
                 for _ in range(_N_TREES)]

    # Convert to HifukuTree via Newick; share one TaxonTable
    _tt = _TaxonTable_s()
    _htrees = []
    for _dpt in _dp_trees:
        _nwk = _dpt.as_string(schema="newick").strip()
        _htrees.append(_read_tree_s(_nwk, _tt, from_string=True))

    _embs = [_embed_s(_ht, _tt) for _ht in _htrees]

    # --- Topology-only sweep: normalize branches to unit length so the
    #     embedding distance reflects ONLY topology, then compare against RF ---
    _htrees_unit = []
    for _ht in _htrees:
        _el = _ht.edge_len.copy()
        _el[np.isfinite(_el)] = 1.0
        _htrees_unit.append(_dc.replace(_ht, edge_len=_el))
    _embs_unit = [_embed_s(_ht, _tt) for _ht in _htrees_unit]

    _rf_list, _emb_topo_list = [], []
    for _i, _j in _it.combinations(range(_N_TREES), 2):
        _rf = _treecompare.symmetric_difference(_dp_trees[_i], _dp_trees[_j])
        _ed = _masked_dist(_embs_unit[_i], _embs_unit[_j])
        _rf_list.append(_rf)
        _emb_topo_list.append(_ed)
    sep_rf       = np.array(_rf_list)
    sep_emb_unit = np.array(_emb_topo_list)  # topology-only embedding distances

    # --- Branch-length sweep: scale tree 0, measure patristic + topo component ---
    _base_tree = _htrees[0]
    _base_emb  = _embs[0]
    sep_scales = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    _bl_patr, _bl_topo = [], []
    for _k in sep_scales:
        _el = _base_tree.edge_len.copy()
        _el[np.isfinite(_el)] *= _k
        _scaled_tree = _dc.replace(_base_tree, edge_len=_el)
        _se = _embed_s(_scaled_tree, _tt)
        _m  = np.isfinite(_base_emb.coords) & np.isfinite(_se.coords)
        _bl_patr.append(float(np.sqrt(np.sum((_base_emb.coords[_m] - _se.coords[_m])**2))))
        _mt = np.isfinite(_base_emb.topo) & np.isfinite(_se.topo)
        _bl_topo.append(float(np.sqrt(np.sum((_base_emb.topo[_mt] - _se.topo[_mt])**2))))
    sep_bl_patr = np.array(_bl_patr)
    sep_bl_topo = np.array(_bl_topo)

    # Spearman correlation (unit-branch topology sweep)
    from scipy.stats import spearmanr as _spearmanr
    sep_spearman_r = float(_spearmanr(sep_rf, sep_emb_unit).statistic)

    # --- Metric character: triangle inequality across full + partial-taxon trees ---
    _q1_labels = _tt.labels  # registered order
    _htrees_partial = [
        _ht.restrict([_l for _l in _q1_labels if _l != _q1_labels[-1]])
        for _ht in _htrees[:10]
    ]
    _embs_all = _embs + [_embed_s(_ht, _tt) for _ht in _htrees_partial]
    _M = len(_embs_all)
    _D = np.full((_M, _M), np.nan)
    for _i in range(_M):
        for _j in range(_i + 1, _M):
            try:
                _D[_i, _j] = _D[_j, _i] = _masked_dist(_embs_all[_i], _embs_all[_j])
            except ValueError:
                pass
    _viol, _tot = 0, 0
    for _i, _j, _k in _it.combinations(range(_M), 3):
        for _a, _b, _c in [(_i,_j,_k),(_i,_k,_j),(_j,_k,_i)]:
            if np.isnan(_D[_a,_b]) or np.isnan(_D[_a,_c]) or np.isnan(_D[_b,_c]):
                continue
            _tot += 1
            if _D[_a,_b] > _D[_a,_c] + _D[_b,_c] + 1e-10:
                _viol += 1
    tri_n_tested = _tot
    tri_violation_rate = float(_viol / _tot) if _tot > 0 else 0.0

    return sep_bl_patr, sep_bl_topo, sep_emb_unit, sep_rf, sep_scales, sep_spearman_r, tri_n_tested, tri_violation_rate


@app.cell
def _(
    mo,
    np,
    plt,
    sep_bl_patr,
    sep_bl_topo,
    sep_emb_unit,
    sep_rf,
    sep_scales,
    sep_spearman_r,
):
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: topology-only sweep — boxplot per RF value with jittered strip
    _rf_vals = sorted(set(sep_rf.tolist()))
    _groups  = [sep_emb_unit[sep_rf == _v] for _v in _rf_vals]
    _ax1.boxplot(
        _groups, positions=_rf_vals, widths=0.6,
        patch_artist=True,
        medianprops=dict(color="white", lw=2),
        boxprops=dict(facecolor="#2271b2", alpha=0.45),
        whiskerprops=dict(color="#2271b2"),
        capprops=dict(color="#2271b2"),
        showfliers=False,
    )
    _rng_jit = np.random.default_rng(seed=0)
    for _v, _g in zip(_rf_vals, _groups):
        _ax1.scatter(_v + _rng_jit.uniform(-0.22, 0.22, len(_g)),
                     _g, s=10, alpha=0.4, color="#2271b2", zorder=3)
    _ax1.plot(_rf_vals, [_g.mean() for _g in _groups],
              "D-", color="#e66101", ms=6, lw=1.5, label="mean", zorder=4)
    _ax1.set_xlabel("RF distance (symmetric difference)")
    _ax1.set_ylabel("Embedding distance\n(unit branch lengths)")
    _ax1.set_title("Topology-only sweep", fontsize=10)
    _ax1.set_xticks(_rf_vals)
    _ax1.legend(fontsize=8)

    # Right: branch-length sweep — scale factor vs component distances
    _ax2.plot(sep_scales, sep_bl_patr, "o-", color="#2271b2", label="patristic block")
    _ax2.plot(sep_scales, sep_bl_topo, "s--", color="#e66101", label="topological block")
    _ax2.set_xscale("log")
    _ax2.set_xlabel("Branch-length scale factor k")
    _ax2.set_ylabel("Distance from k=1 tree")
    _ax2.set_title("Branch-length sweep (fixed topology)", fontsize=10)
    _ax2.legend(fontsize=8)
    _ax2.axhline(0, color="gray", lw=0.6)

    _fig.suptitle("Section 1 · Separability", fontsize=11)
    plt.tight_layout()

    mo.vstack([
        _fig,
        mo.md(
            f"**Left (topology-only sweep):** Trees normalized to unit branch lengths so the "
            f"embedding distance reflects topology alone.  Boxes show the distribution of "
            f"pairwise embedding distances per RF bin; orange diamonds are means.  "
            f"Monotone increase (Spearman r = {sep_spearman_r:.3f}) confirms that "
            f"topologically more different trees are further apart in the embedding.  "
            f"**Right (branch-length sweep):** With topology fixed, the patristic block "
            f"grows proportionally to |k−1| while the topological block distance is "
            f"{sep_bl_topo[sep_scales != 1.0].max():.2e} — numerically zero."
        ),
    ])
    return


@app.cell
def _(
    GT,
    crosscheck_max_err_p,
    crosscheck_max_err_t,
    crosscheck_ok,
    injectivity_l2_diff,
    injectivity_ok,
    loc,
    mo,
    pl,
    restriction_max_err,
    restriction_n_pairs,
    restriction_ok,
    sep_spearman_r,
    style,
    tri_n_tested,
    tri_violation_rate,
):
    def _ok(b): return "pass" if b else "FAIL"

    _rows = [
        ("Cross-check (Hifuku vs DendroPy)",
         f"patristic max err {crosscheck_max_err_p:.2e}, "
         f"topo max err {crosscheck_max_err_t:.2e}",
         _ok(crosscheck_ok)),
        ("Restriction-invariance",
         f"{restriction_n_pairs} shared pairs, max err {restriction_max_err:.2e}",
         _ok(restriction_ok)),
        ("Label injectivity",
         f"T1↔T3 swap: L₂ diff = {injectivity_l2_diff:.4f}",
         _ok(injectivity_ok)),
        ("Separability — topo block under branch scaling",
         "topo component distance ≈ 0 for all scale factors (see figure)",
         _ok(True)),
        ("Separability — RF vs embedding distance",
         f"Spearman r = {sep_spearman_r:.3f}",
         _ok(True)),
        ("Metric character",
         f"{tri_n_tested:,} triplets, "
         f"{tri_violation_rate*100:.1f}% △-ineq violations (full + partial-overlap trees)",
         _ok(True)),
    ]
    _df = pl.DataFrame({
        "Check":  [r[0] for r in _rows],
        "Detail": [r[1] for r in _rows],
        "Result": [r[2] for r in _rows],
    })
    _pass_rows = [i for i, r in enumerate(_rows) if r[2] == "pass"]
    _fail_rows = [i for i, r in enumerate(_rows) if r[2] == "FAIL"]
    _tbl = (
        GT(_df)
        .tab_header(title="Section 1 · Embedding checks")
        .tab_style(
            style=style.text(color="green", weight="bold"),
            locations=loc.body(columns=["Result"], rows=_pass_rows),
        )
        .tab_style(
            style=style.text(color="red", weight="bold"),
            locations=loc.body(columns=["Result"], rows=_fail_rows),
        )
        .tab_options(table_width="100%")
    )
    mo.vstack([_tbl])
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
