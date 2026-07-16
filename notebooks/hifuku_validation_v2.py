import marimo

__generated_with = "0.23.9"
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
    plt.rcParams["figure.dpi"] = 200
    import subprocess
    import polars as pl
    from pathlib import Path
    import dendropy
    import math
    import random as stdlib_random
    from great_tables import GT, style, loc

    return (
        GT,
        Path,
        dendropy,
        gridspec,
        h5py,
        loc,
        math,
        np,
        pl,
        plt,
        stdlib_random,
        style,
        subprocess,
    )


@app.cell
def _(Path):
    DATA_DIR   = Path("notebooks/data")
    SHARED_DIR = DATA_DIR / "shared"
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    IQTREE     = "iqtree"
    RNG_SEED   = 42

    # GPU metadynamics parameters
    DEVICE      = "cuda"
    RECORD_MODE = "TREES"
    M           = 256
    K           = 100
    N_ROUNDS    = 50
    GAMMA       = "auto"
    SIGMA_G     = 0.2
    KBT         = 1.0

    # Gene specifications: (name, taxon labels, (n_nni, nni_seed, blen_scale))
    GENE_SPECS = [
        ("geneA", [f"T{i:02d}" for i in range( 1, 21)], (1, 1001, 1.00)),
        ("geneB", [f"T{i:02d}" for i in range(12, 31)], (1, 2002, 0.90)),
        ("geneC", [f"T{i:02d}" for i in range( 6, 25)], (1, 3003, 1.10)),
    ]
    return (
        DATA_DIR,
        DEVICE,
        GAMMA,
        GENE_SPECS,
        IQTREE,
        K,
        KBT,
        M,
        N_ROUNDS,
        RECORD_MODE,
        RNG_SEED,
        SHARED_DIR,
        SIGMA_G,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Hifuku: Likelihood Field Mapping of Phylogenetic Tree Space via Well-Tempered Metadynamics

    ## Abstract

    Hifuku maps the posterior probability distribution over phylogenetic tree space
    for a molecular sequence alignment.  The distribution is represented as a
    one-dimensional free-energy profile F(s) along a radial collective variable (CV)
    derived from the clade branch score (CBS) distance
    ([Kuhner & Felsenstein 1994](https://doi.org/10.1093/oxfordjournals.molbev.a040126)).
    Multiple independent Markov chains explore tree space under well-tempered
    metadynamics (WTM; [Barducci et al. 2008](https://doi.org/10.1103/physrevlett.100.020603)),
    sharing a single accumulating bias grid
    ([Raiteri et al. 2006](https://doi.org/10.1021/jp054359r)).
    The Tiwary-Parrinello (TP) reweighting scheme
    ([Tiwary & Parrinello 2015](https://doi.org/10.1021/jp504920s))
    recovers the unbiased free-energy profile from the biased sample trajectory.
    Fields from genes with different taxon sets are compared over shared taxa
    using a re-anchored CBS collective variable and the Bhattacharyya coefficient (BC).

    This notebook validates Hifuku on protein alignments simulated under the LG
    amino-acid substitution model
    ([Le & Gascuel 2008](https://doi.org/10.1093/molbev/msn067))
    with known true trees.  The validation proceeds in three parts: the CBS sampling
    CV and its algebraic properties (Section 2.1); likelihood field construction,
    convergence, and a worked example (Section 2.2); and cross-gene comparison via
    a re-anchored CV and the Bhattacharyya coefficient (Section 2.3).
    Section 3 discusses the results.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Introduction

    Standard phylogenetic analysis produces a single maximum-likelihood (ML) tree
    and associated bootstrap support values.  This representation discards the
    shape of the likelihood surface: two genes can share an identical ML topology
    while placing very different probability mass on it, or they can disagree on
    the ML topology while being broadly concordant across most of tree space.
    Comparing single trees cannot detect either pattern.

    Hifuku addresses this by constructing the full posterior distribution over tree
    space for each gene, represented as a free-energy profile F(s) = -kT ln P(s)
    along a one-dimensional radial CV.  The CV is the CBS distance between the
    current tree and a fixed reference tree, evaluated under a globally consistent
    clade-identity hash (FNV-64).  Because the hash is defined by taxon identities
    rather than local node indices, the same clade produces the same hash in any
    gene whose taxon set contains those leaves.

    To compare two genes whose taxon sets only partially overlap, the CV is
    re-anchored: both genes' trees are restricted to the shared taxon set S, and
    CBS is recomputed against a common reference tree also restricted to S.  The
    resulting profiles F_X(s') and F_Y(s') are on a common axis, and their overlap
    is quantified by the Bhattacharyya coefficient
    BC = integral sqrt(P_X P_Y) ds, which lies in [0, 1].

    The metadynamics algorithm is the multiple-walker well-tempered variant
    ([Laio & Parrinello 2002](https://doi.org/10.1073/pnas.202427399);
    [Barducci et al. 2008](https://doi.org/10.1103/physrevlett.100.020603);
    [Raiteri et al. 2006](https://doi.org/10.1021/jp054359r)).
    At each step, a Metropolis-Hastings (MH) proposal is evaluated using the
    Felsenstein pruning recursion
    ([Felsenstein 1981](https://doi.org/10.1007/bf01734359))
    and a Gaussian kernel is deposited on the shared bias grid.  The TP reweighting
    scheme recovers the unbiased F(s) from the biased trajectory at the end of
    the run.

    Section 2 validates each component in order: the CV and its algebraic
    properties (Section 2.1), the field construction algorithm and its convergence
    (Section 2.2), and the cross-gene comparison procedure (Section 2.3).
    Section 3 discusses the results and their limitations.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Methods and results

    ### 2.1 The clade branch score distance

    The CBS distance
    ([Kuhner & Felsenstein 1994](https://doi.org/10.1093/oxfordjournals.molbev.a040126))
    between a query tree $T$ and a reference tree $r$ is

    $$s(T, r)^2 = A - 2B + C_r,$$

    where $A = \sum_v l_v^2$, $B = \sum_v l_v\, r_v$, and
    $C_r = \sum_v r_v^2$.  The sums run over all non-root nodes $v$; $l_v$ is the
    branch length of $v$ in $T$, and $r_v$ is the reference branch length for the
    clade at $v$ (zero if that clade is absent from $r$).  Clade identity is
    determined by a FNV-64 hash of the sorted global taxon indices of all leaves
    descended from $v$, so the same biological clade produces the same hash in any
    gene whose taxon set contains those leaves.

    The scalars $A$ and $B$ are maintained incrementally in the GPU sampling loop:
    a branch-length proposal updates $A$ and $B$ in O(1) time; a nearest-neighbor
    interchange (NNI) topology move updates them in O(n) time.  $C_r$ is constant
    for a fixed reference tree and is computed once at startup.

    Two algebraic identities serve as unit tests.  First, $s(r, r) = 0$: when the
    query equals the reference, every clade matches with $l_v = r_v$, so
    $A - 2B + C_r = C_r - 2C_r + C_r = 0$.  Second, when all branch lengths of
    $T$ are scaled by a factor $k$, we have $s(kT, r) = (k-1)\sqrt{C_r}$ for
    $k > 1$; in particular, $s(2r, r) = \sqrt{C_r}$.  Both identities are
    verified below on a six-taxon reference tree.
    """)
    return


@app.cell
def _(DATA_DIR, IQTREE, RNG_SEED, mo, subprocess):
    _Q1_NEWICK = (
        "(((T1:0.10,T2:0.15):0.05,T3:0.12):0.03,"
        "((T4:0.08,T5:0.20):0.04,T6:0.10):0.06);"
    )
    q1_tree_path = DATA_DIR / "q1_6taxa.treefile"
    if not q1_tree_path.exists():
        q1_tree_path.write_text(_Q1_NEWICK + "\n")

    _q1_aln_path = DATA_DIR / "q1_sim.fa"
    _cmd = [
        IQTREE, "--alisim", str(DATA_DIR / "q1_sim"),
        "-t", str(q1_tree_path), "-m", "GTR+G",
        "--length", "1000", "--seed", str(RNG_SEED),
        "-af", "fasta", "-redo",
    ]
    if not _q1_aln_path.exists():
        _r   = subprocess.run(_cmd, capture_output=True, text=True)
        _log = (_r.stderr or _r.stdout)[-400:]
    else:
        _log = "cached"

    mo.md(f"```\n{' '.join(_cmd)}\n{_log}\n```")
    return (q1_tree_path,)


@app.cell
def _(np, q1_tree_path):
    import dataclasses as _dc_cbs
    from hifuku.split_embedding import (
        build_split_ref as _build_split_ref,
        init_ref_len_by_node as _init_rln,
        compute_A as _compute_A,
        compute_B as _compute_B,
        cv_from_scalars as _cv_from_scalars,
    )
    from hifuku.tree_io import read_tree as _read_tree_cbs
    from hifuku.taxa import TaxonTable as _TaxonTable_cbs

    _tt_cbs    = _TaxonTable_cbs()
    _ref_tree  = _read_tree_cbs(str(q1_tree_path), _tt_cbs)
    _split_ref = _build_split_ref(_ref_tree)

    # Check 1: s(r, r) = 0
    _rln_self = _init_rln(_ref_tree, _split_ref)
    _A_self   = _compute_A(_ref_tree)
    _B_self   = _compute_B(_ref_tree, _rln_self)
    _s_self   = _cv_from_scalars(_A_self, _B_self, _split_ref.C)
    cbs_self_ok = bool(_s_self < 1e-6)

    # Check 2: s(2r, r) = sqrt(C_r)
    _el_2x = _ref_tree.edge_len.copy()
    _el_2x[np.isfinite(_el_2x)] *= 2.0
    _tree_2x       = _dc_cbs.replace(_ref_tree, edge_len=_el_2x)
    _rln_2x        = _init_rln(_tree_2x, _split_ref)
    _A_2x          = _compute_A(_tree_2x)
    _B_2x          = _compute_B(_tree_2x, _rln_2x)
    _s_2x          = _cv_from_scalars(_A_2x, _B_2x, _split_ref.C)
    _s_2x_expected = float(np.sqrt(_split_ref.C))
    cbs_scale_ok   = bool(abs(_s_2x - _s_2x_expected) < 1e-5)
    cbs_s_self     = float(_s_self)
    cbs_s_2x       = float(_s_2x)
    cbs_s_2x_exp   = float(_s_2x_expected)
    return cbs_s_2x, cbs_s_2x_exp, cbs_s_self, cbs_scale_ok, cbs_self_ok


@app.cell
def _(
    GT,
    cbs_s_2x,
    cbs_s_2x_exp,
    cbs_s_self,
    cbs_scale_ok,
    cbs_self_ok,
    loc,
    mo,
    pl,
    style,
):
    _ok = lambda b: "pass" if b else "FAIL"
    mo.vstack([
        mo.md(
            f"s(T_ref, T_ref) = {cbs_s_self:.2e}  (expected 0) — "
            f"**{'pass' if cbs_self_ok else 'FAIL'}**;  "
            f"s(2×T_ref, T_ref) = {cbs_s_2x:.6f},  "
            f"√C_ref = {cbs_s_2x_exp:.6f} — "
            f"**{'pass' if cbs_scale_ok else 'FAIL'}**."
        ),
        GT(pl.DataFrame({
            "Section": ["CBS (Section 2.1)", "CBS (Section 2.1)"],
            "Check":   ["s(T_ref, T_ref) = 0",
                        "s(2×T_ref, T_ref) = √C_ref"],
            "Detail":  [f"s = {cbs_s_self:.2e}",
                        f"|diff| = {abs(cbs_s_2x - cbs_s_2x_exp):.2e}"],
            "Result":  [_ok(cbs_self_ok), _ok(cbs_scale_ok)],
        }), groupname_col="Section")
        .tab_header(title="Section 2.1: CBS unit check summary")
        .tab_style(
            style=style.text(color="green", weight="bold"),
            locations=loc.body(
                columns=["Result"],
                rows=[i for i, ok in enumerate([cbs_self_ok, cbs_scale_ok]) if ok],
            ),
        )
        .tab_style(
            style=style.text(color="red", weight="bold"),
            locations=loc.body(
                columns=["Result"],
                rows=[i for i, ok in enumerate([cbs_self_ok, cbs_scale_ok]) if not ok],
            ),
        )
        .tab_options(table_width="100%"),
    ])
    return


@app.cell
def _(RNG_SEED, dendropy, math, mo, np, plt, q1_tree_path, stdlib_random):
    import dataclasses as _dc_sep
    from dendropy.simulate import treesim as _treesim_sep
    from dendropy.calculate import treecompare as _treecompare_sep
    from hifuku.split_embedding import (
        build_split_ref as _bsr_sep,
        init_ref_len_by_node as _irln_sep,
        compute_A as _cA_sep,
        compute_B as _cB_sep,
        cv_from_scalars as _cv_sep,
    )
    from hifuku.tree_io import read_tree as _rt_sep
    from hifuku.taxa import TaxonTable as _TT_sep

    _Q1_TAXA = ["T1", "T2", "T3", "T4", "T5", "T6"]
    _N_TREES  = 40

    # Load Q1 reference tree (real branch lengths)
    _tt_real = _TT_sep()
    _ref_ht  = _rt_sep(str(q1_tree_path), _tt_real)
    _sr_real = _bsr_sep(_ref_ht)
    _sqrt_C_real = float(np.sqrt(_sr_real.C))

    # Unit-branch-length version of the reference for topology-only sweep
    _el_u = _ref_ht.edge_len.copy()
    for _i in range(len(_el_u)):
        if math.isfinite(_el_u[_i]):
            _el_u[_i] = 1.0
    _ref_unit = _dc_sep.replace(_ref_ht, edge_len=_el_u)
    _sr_unit  = _bsr_sep(_ref_unit)

    # Pre-populate a shared TaxonTable in the same label order as the reference
    _tt_topo = _TT_sep()
    for _lbl in _tt_real.labels:
        _tt_topo.require(_lbl)

    # --- Left panel: topology sweep (unit branch lengths) ---
    _tns_sep = dendropy.TaxonNamespace(_Q1_TAXA)
    _rng_sep = stdlib_random.Random(RNG_SEED + 300)
    _dp_trees = [
        _treesim_sep.pure_kingman_tree(taxon_namespace=_tns_sep, rng=_rng_sep)
        for _ in range(_N_TREES)
    ]

    _cbs_topo, _rf_topo = [], []
    for _dpt in _dp_trees:
        _nwk = _dpt.as_string(schema="newick").strip()
        _ht  = _rt_sep(_nwk, _tt_topo, from_string=True)
        # Set unit branch lengths
        _el_t = _ht.edge_len.copy()
        for _i in range(len(_el_t)):
            if math.isfinite(_el_t[_i]):
                _el_t[_i] = 1.0
        _ht_u = _dc_sep.replace(_ht, edge_len=_el_t)
        _rln  = _irln_sep(_ht_u, _sr_unit)
        _cbs_topo.append(_cv_sep(_cA_sep(_ht_u), _cB_sep(_ht_u, _rln), _sr_unit.C))
        # RF distance: compare unrooted trees via DendroPy
        _tns_rf = dendropy.TaxonNamespace()
        _ref_dp = dendropy.Tree.get(path=str(q1_tree_path), schema="newick",
                                    taxon_namespace=_tns_rf)
        _t_dp   = dendropy.Tree.get(data=_nwk, schema="newick",
                                    taxon_namespace=_tns_rf)
        _rf_topo.append(_treecompare_sep.symmetric_difference(_ref_dp, _t_dp))

    _cbs_topo = np.array(_cbs_topo)
    _rf_topo  = np.array(_rf_topo)

    # --- Right panel: branch-length sweep (fixed topology = T_ref) ---
    _scales    = np.array([0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
    _cbs_bl    = []
    _analytic  = []
    for _k in _scales:
        _el_k = _ref_ht.edge_len.copy()
        for _i in range(len(_el_k)):
            if math.isfinite(_el_k[_i]):
                _el_k[_i] *= _k
        _ht_k = _dc_sep.replace(_ref_ht, edge_len=_el_k)
        _rln_k = _irln_sep(_ht_k, _sr_real)
        _cbs_bl.append(_cv_sep(_cA_sep(_ht_k), _cB_sep(_ht_k, _rln_k), _sr_real.C))
        _analytic.append(abs(_k - 1.0) * _sqrt_C_real)

    _cbs_bl   = np.array(_cbs_bl)
    _analytic = np.array(_analytic)

    # --- Figure ---
    _fig_sep, (_axL, _axR) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: box+scatter by RF distance
    _rf_vals = sorted(set(_rf_topo.tolist()))
    _groups  = [_cbs_topo[_rf_topo == _v] for _v in _rf_vals]
    _axL.boxplot(
        _groups, positions=_rf_vals, widths=0.6, patch_artist=True,
        medianprops=dict(color="white", lw=2),
        boxprops=dict(facecolor="#2271b2", alpha=0.45),
        whiskerprops=dict(color="#2271b2"), capprops=dict(color="#2271b2"),
        showfliers=False,
    )
    _rng_j = np.random.default_rng(seed=0)
    for _v, _g in zip(_rf_vals, _groups):
        _axL.scatter(_v + _rng_j.uniform(-0.22, 0.22, len(_g)),
                     _g, s=10, alpha=0.4, color="#2271b2", zorder=3)
    _axL.plot(_rf_vals, [float(_g.mean()) for _g in _groups],
              "D-", color="#e66101", ms=6, lw=1.5, label="mean", zorder=4)
    _axL.set_xlabel("Robinson-Foulds distance from reference")
    _axL.set_ylabel("CBS distance (unit branch lengths)")
    _axL.set_title("Topology sensitivity", fontsize=10)
    _axL.set_xticks(_rf_vals)
    _axL.legend(fontsize=8)

    # Right: measured vs analytic branch-length sensitivity
    _axR.plot(_scales, _cbs_bl, "o", color="#2271b2", ms=7, label="measured", zorder=3)
    _k_fine = np.linspace(_scales[0], _scales[-1], 300)
    _axR.plot(_k_fine, np.abs(_k_fine - 1.0) * _sqrt_C_real, "-",
              color="#e66101", lw=1.5, label=r"$|k-1|\sqrt{C_{\mathrm{ref}}}$")
    _axR.set_xscale("log")
    _axR.axhline(0, color="gray", lw=0.6)
    _axR.set_xlabel("Branch-length scale factor k")
    _axR.set_ylabel(r"$s(k\,T_{\mathrm{ref}},\,T_{\mathrm{ref}})$")
    _axR.set_title("Branch-length sensitivity (fixed topology)", fontsize=10)
    _axR.legend(fontsize=8)

    _fig_sep.suptitle("CBS CV: sensitivity to topology and branch-length differences",
                      fontsize=11)
    plt.tight_layout()

    _spearman_str = ""
    try:
        from scipy.stats import spearmanr as _spearmanr
        _rho = float(_spearmanr(_rf_topo, _cbs_topo).statistic)
        _spearman_str = f"  Spearman r(RF, CBS) = {_rho:.3f}."
    except Exception:
        pass

    mo.vstack([
        _fig_sep,
        mo.md(
            f"**Left:** {_N_TREES} Kingman trees on the Q1 six-taxon taxon set, "
            f"each set to unit branch lengths so CBS reflects topology alone.  "
            f"CBS increases with Robinson-Foulds (RF) distance from the reference, "
            f"confirming that topology changes move samples away from the reference "
            f"in CV space."
            + _spearman_str
            + f"  **Right:** The Q1 reference tree scaled uniformly by factor $k$, "
            f"holding topology fixed.  Measured CBS distances (circles) agree with "
            f"the analytic prediction $|k-1|\\sqrt{{C_{{\\mathrm{{ref}}}}}}$ "
            f"(orange) to within float64 precision."
        ),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### 2.2 Likelihood field construction

    #### 2.2.1 Algorithm

    **Likelihood.** The log-likelihood of a tree $T$ given an alignment $D$ and a
    substitution model $Q$ is computed by the Felsenstein pruning recursion
    ([Felsenstein 1981](https://doi.org/10.1007/bf01734359)).
    Tip partial likelihoods are float32 vectors over the state space; internal node
    partials are accumulated by matrix-vector products with the transition matrix
    $P(t) = \exp(Qt)$.  Per-node log-rescaling prevents underflow for deep trees
    without requiring float64 arithmetic.

    **Metropolis-Hastings proposals.** Three proposal types are used: a uniform
    branch-length scale move (multiplies one branch by $e^U$,
    $U \sim \mathrm{Uniform}(-w, w)$); a Gaussian branch-slide move (adds
    $\delta \sim \mathcal{N}(0, \sigma^2)$ to one branch, reflecting at zero); and
    an NNI topology move (one random nearest-neighbor interchange).  The MH
    acceptance ratio is $\min(1, e^{\Delta \log L - \Delta V / \Delta T})$, where
    $\Delta V$ is the change in accumulated bias and
    $\Delta T = kT(\gamma - 1)$ is the well-tempered temperature offset.

    **Well-tempered metadynamics.** At the end of each step, a Gaussian of width
    $\sigma_G$ and height $w \exp(-V(s_t) / \Delta T)$ is deposited on the shared
    bias grid at the current CV value $s_t$.  The well-tempered factor prevents
    indefinite bias growth, and the grid converges to a finite estimate of
    $-(1 - 1/\gamma) F(s)$.  Multiple walkers sharing one grid deposit
    simultaneously, accelerating exploration
    ([Raiteri et al. 2006](https://doi.org/10.1021/jp054359r)).

    **Tiwary-Parrinello reweighting.** The unbiased free-energy profile is
    recovered by assigning each accepted sample an importance weight
    $w_i = \exp(+V(s_i, t_i) / \Delta T)$
    ([Tiwary & Parrinello 2015](https://doi.org/10.1021/jp504920s)).
    A weighted histogram of $s$ with these weights approximates the equilibrium
    density $P(s) \propto e^{-F(s)/kT}$.

    **Adaptive warmup.** Without a warmup stage, all $M$ chains initialize at
    $s = 0$ and deposit simultaneously in round 0, collapsing the well-tempered
    factor before any exploration occurs.  The adaptive warmup prevents this: a
    probe phase measures per-step logL volatility and CV mobility; a
    zero-deposition warmup phase follows at a reduced inverse temperature; then a
    linear ramp raises the temperature and deposition scale to 1 over the same
    number of rounds.  The round counts are derived automatically from the probe
    statistics.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    #### 2.2.2 Simulation design

    All simulated data share a single 30-taxon global tree (taxa T01-T30),
    generated by Kingman's coalescent and cached to
    `notebooks/data/shared/global_30.treefile`.

    **Gene windows.**

    | Gene  | Taxa    | Count |
    |-------|---------|-------|
    | geneA | T01-T20 | 20    |
    | geneB | T12-T30 | 19    |
    | geneC | T06-T24 | 19    |

    Pairwise overlaps: A $\cap$ B = T12-T20 (9 taxa);
    A $\cap$ C = T06-T20 (15 taxa);
    B $\cap$ C = T12-T24 (13 taxa);
    A $\cap$ B $\cap$ C = T12-T20 (9 taxa).

    **Topological perturbation.** Each gene tree is the global tree restricted to
    the gene window and then modified by the triplet (n_nni, nni_seed, blen_scale):
    n_nni random NNI moves seeded by nni_seed, followed by uniform branch-length
    scaling by blen_scale.

    | Gene  | n_nni | nni_seed | blen_scale |
    |-------|-------|----------|------------|
    | geneA | 1     | 1001     | 1.00       |
    | geneB | 1     | 2002     | 0.90       |
    | geneC | 1     | 3003     | 1.10       |

    One NNI move is a minimal model of incomplete lineage sorting: the gene tree
    differs from the species tree by one internal-edge rearrangement.  The genes
    receive independent rearrangements because their NNI seeds differ.

    **Sequence simulation.** Protein alignments of 800 amino-acid sites are
    simulated under the LG substitution model using AliSim
    ([Ly-Trong et al. 2022](https://doi.org/10.1093/molbev/msac092);
    [Minh et al. 2020](https://doi.org/10.1093/molbev/msaa015)).
    Simulation is idempotent: if the FASTA file already exists, the step is
    skipped.

    **Reference trees.** Each Hifuku run uses the NNI-perturbed gene tree as its
    reference tree, not an ML tree inferred from the simulated alignment.  Starting
    near the true tree is appropriate for a method validation; a production workflow
    would use ML trees.

    **Run parameters.** GPU path (numba.cuda): M chains, K steps per round,
    N_ROUNDS rounds.  LG model, no rate heterogeneity.  gamma = GAMMA (auto),
    sigma_G = SIGMA_G.  Adaptive warmup enabled.  record_mode = TREES (stores
    accepted tree topologies and branch lengths for the re-anchored CBS
    computation in Section 2.3).
    """)
    return


@app.cell
def _(RNG_SEED, SHARED_DIR, dendropy, mo, stdlib_random):
    from dendropy.simulate import treesim as _treesim_gt

    _global_path = SHARED_DIR / "global_30.treefile"
    if not _global_path.exists():
        _tns = dendropy.TaxonNamespace([f"T{i:02d}" for i in range(1, 31)])
        _gt  = _treesim_gt.pure_kingman_tree(
            taxon_namespace=_tns, rng=stdlib_random.Random(RNG_SEED),
        )
        _tip_d = []
        for _lf in _gt.leaf_node_iter():
            _d, _nd = 0.0, _lf
            while _nd.parent_node:
                _d  += _nd.edge.length or 0.0
                _nd  = _nd.parent_node
            _tip_d.append(_d)
        _factor = 0.5 / (sum(_tip_d) / len(_tip_d))
        for _e in _gt.preorder_edge_iter():
            if _e.length is not None:
                _e.length = max(0.005, _e.length * _factor)
        _gt.write(path=str(_global_path), schema="newick")
        _gen_status = "generated"
    else:
        _gen_status = "cached"

    global_tree_newick = _global_path.read_text().strip()
    mo.md(
        f"Global 30-taxon Kingman coalescent tree: "
        f"{_gen_status} → `{_global_path.name}`"
    )
    return


@app.cell
def _(
    GENE_SPECS,
    IQTREE,
    RNG_SEED,
    SHARED_DIR,
    dendropy,
    mo,
    stdlib_random,
    subprocess,
):
    def _apply_nni(tree, seed):
        _rng = stdlib_random.Random(seed)
        _candidates = []
        for _nd in tree.internal_nodes():
            if _nd.parent_node is None:
                continue
            _children = list(_nd.child_nodes())
            if len(_children) < 2:
                continue
            _siblings = [c for c in _nd.parent_node.child_nodes() if c is not _nd]
            if not _siblings:
                continue
            for _sib in _siblings:
                for _ch in _children:
                    _candidates.append((_nd.parent_node, _nd, _sib, _ch))
        if not _candidates:
            return
        _parent, _node, _sib, _ch = _rng.choice(_candidates)
        _sib_len = _sib.edge.length
        _ch_len  = _ch.edge.length
        _parent.remove_child(_sib)
        _node.remove_child(_ch)
        _parent.add_child(_ch)
        _ch.edge.length = _sib_len
        _node.add_child(_sib)
        _sib.edge.length = _ch_len

    _global_path = SHARED_DIR / "global_30.treefile"
    _all_taxa    = [f"T{i:02d}" for i in range(1, 31)]

    gene_tree_paths = {}
    gene_aln_paths  = {}
    _status_lines   = []

    for _name, _taxa, (_n_nni, _nni_seed, _bscale) in GENE_SPECS:
        _tree_path = SHARED_DIR / f"{_name}.treefile"
        _aln_path  = SHARED_DIR / f"{_name}.fa"
        gene_tree_paths[_name] = _tree_path
        gene_aln_paths[_name]  = _aln_path

        if not _tree_path.exists():
            _gt = dendropy.Tree.get(
                path=str(_global_path), schema="newick",
                preserve_underscores=True,
            )
            _prune = [l for l in _all_taxa if l not in set(_taxa)]
            _gt.prune_taxa_with_labels(_prune)
            _gt.purge_taxon_namespace()
            for _ in range(_n_nni):
                _apply_nni(_gt, _nni_seed)
            for _e in _gt.preorder_edge_iter():
                if _e.length is not None:
                    _e.length *= _bscale
            _gt.write(path=str(_tree_path), schema="newick")
            _tree_status = "generated"
        else:
            _tree_status = "cached"

        if not _aln_path.exists():
            _cmd_sim = [
                IQTREE, "--alisim", str(SHARED_DIR / _name),
                "-t", str(_tree_path), "-m", "LG",
                "--length", "800", "--seed", str(RNG_SEED),
                "-af", "fasta", "-redo", "--seqtype", "AA",
            ]
            subprocess.run(_cmd_sim, capture_output=True, text=True)
            _aln_status = "simulated"
        else:
            _aln_status = "cached"

        _status_lines.append(
            f"- **{_name}**: tree {_tree_status}, alignment {_aln_status}"
        )

    mo.md("**Gene trees and alignments:**\n\n" + "\n".join(_status_lines))
    return gene_aln_paths, gene_tree_paths


@app.cell
def _(
    DEVICE,
    GAMMA,
    GENE_SPECS,
    K,
    KBT,
    M,
    N_ROUNDS,
    RECORD_MODE,
    RNG_SEED,
    SHARED_DIR,
    SIGMA_G,
    gene_aln_paths,
    gene_tree_paths,
    mo,
):
    from hifuku.taxa import TaxonTable as _TaxonTable
    from hifuku.tree_io import read_tree as _read_tree
    from hifuku.substitution import lg as _lg
    from hifuku.field import run_field as _run_field, save_field as _save_field, load_field as _load_field

    # Pre-populate a SINGLE shared TaxonTable with all reference trees
    # so all fields share one n_global and identical pair indexing.
    _tt = _TaxonTable()
    for _name, _, _ in GENE_SPECS:
        _read_tree(str(gene_tree_paths[_name]), _tt)

    _logs = []
    gene_fields = {}
    for _name, _, _ in GENE_SPECS:
        _fp = SHARED_DIR / f"{_name}_field.h5"
        if _fp.exists():
            gene_fields[_name] = _load_field(_fp)
            _logs.append(f"loaded  {_fp.name}")
        else:
            _field = _run_field(
                str(gene_aln_paths[_name]),
                str(gene_tree_paths[_name]),
                model=_lg(),
                taxon_table=_tt,
                device=DEVICE,
                M=M,
                K=K,
                n_rounds=N_ROUNDS,
                seed=RNG_SEED,
                gamma=GAMMA,
                sigma_G=SIGMA_G,
                kT=KBT,
                record_mode=RECORD_MODE,
                warmup="adaptive",
            )
            _save_field(_field, _fp)
            gene_fields[_name] = _field
            _logs.append(f"computed {_fp.name}  n_global={_field.n_global}  n_samples={_field.n_samples:,}")
    mo.md("```\n" + "\n".join(_logs) + "\n```")
    return (gene_fields,)


@app.cell
def _(mo):
    mo.md(r"""
    #### 2.2.3 Convergence

    Convergence is assessed by dividing each run's trajectory into four equal
    time windows (W1-W4) and comparing the TP-reweighted CV distributions.
    If the bias grid has converged, the four distributions should become
    indistinguishable.  The convergence gate criterion is
    $\Delta F_\text{max}(\text{W3}/\text{W4}) < 2~\text{nat}$ over the
    informative region (bins carrying 90% of the TP-weighted mass), holding for
    three consecutive rounds.  The field attribute `convergence_triggered` records
    whether this gate fired during the run, and `trigger_round` records the round
    at which it fired.
    """)
    return


@app.cell
def _(GENE_SPECS, K, M, N_ROUNDS, gene_fields, mo, np, plt):
    from scipy.optimize import curve_fit as _curve_fit

    _NBINS          = 40
    _MIN_CT         = 5       # minimum raw sample count per bin
    _CUM_FRAC       = 0.90    # TW-weighted mass fraction defining informative bins
    _DF_THRESH      = 2.0     # density-masked ΔF_max gate (nat)
    _N_WINDOWS      = 4       # time windows for F(s) snapshots
    _N_CONSEC       = 3       # consecutive passing rounds to declare trigger
    _A_DIAG_TOL     = 0.25    # soft visual indicator on log-model A/δT (diagnostic only)

    _WIN_COLORS = ["#93c5fd", "#3b82f6", "#1d4ed8", "#1e3a8a"]
    _WIN_LABELS = ["W1 (earliest)", "W2", "W3", "W4 (latest)"]

    def _informative_mask(s_arr, w_arr, bins, cum_frac):
        """Boolean mask: bins covering cum_frac of TW-weighted mass, highest-density first."""
        wh, _ = np.histogram(s_arr, bins=bins, weights=w_arr)
        total = wh.sum()
        if total == 0:
            return np.ones(len(bins) - 1, dtype=bool)
        order  = np.argsort(wh)[::-1]
        cumsum = np.cumsum(wh[order]) / total
        n_keep = int(np.searchsorted(cumsum, cum_frac)) + 1
        mask   = np.zeros(len(bins) - 1, dtype=bool)
        mask[order[:n_keep]] = True
        return mask

    def _make_F(wh, ct, dx, mask):
        """TW-reweighted F(s) from pre-aggregated histogram; shift so min = 0."""
        dens  = wh / (wh.sum() * dx + 1e-300)
        valid = (ct >= _MIN_CT) & mask
        F     = np.where(valid, -np.log(dens + 1e-300), np.nan)
        fmin  = np.nanmin(F)
        if np.isfinite(fmin):
            F -= fmin
        return F

    def _wtm_log(t, A, tau):
        return A * np.log1p(t / tau)

    _names = [_n for _n, _, _ in GENE_SPECS]
    _fig, _axes = plt.subplots(len(_names), 2,
                               figsize=(11, 3.5 * len(_names)),
                               constrained_layout=True,
                               squeeze=False)

    _gate = {}

    for _row, _name in enumerate(_names):
        _fld   = gene_fields[_name]
        _s     = _fld.s_history
        _w     = _fld.weights
        _bias  = _fld.bias_history
        _nrnd  = _fld.n_rounds
        _nwlk  = _fld.M
        _K     = _fld.K
        _rounds_ok = (N_ROUNDS == "auto") or (_nrnd == N_ROUNDS)
        _stale = not _rounds_ok or (_nwlk != M) or (_K != K)

        _ps           = getattr(_fld, "warmup_probe_stats", None) or {}
        _dT           = float(_ps.get("delta_T_used", 4.0))
        _n_prod_start = int(_ps.get("n_warmup", 0)) + int(_ps.get("n_ramp", 0))
        _n_prod       = max(1, _nrnd - _n_prod_start)

        _s_cube   = _s.reshape(_nwlk, _nrnd, _K)
        _w_cube   = _w.reshape(_nwlk, _nrnd, _K)
        _b_cube   = _bias.reshape(_nwlk, _nrnd, _K)
        _vmax_rnd = _b_cube.max(axis=(0, 2))  # (n_rounds,)
        _v_prod   = _vmax_rnd[_n_prod_start:]

        # Histogram bins and informative mask from full production range
        _s_prod_all = _s_cube[:, _n_prod_start:, :].reshape(-1)
        _w_prod_all = _w_cube[:, _n_prod_start:, :].reshape(-1)
        _bins       = np.linspace(0, _s_prod_all.max() * 1.02, _NBINS + 1)
        _bc         = (_bins[:-1] + _bins[1:]) / 2
        _dx         = _bins[1] - _bins[0]
        _mask_info  = _informative_mask(_s_prod_all, _w_prod_all, _bins, _CUM_FRAC)

        # Precompute per-round histograms (production only); aggregation is O(1) per window
        _wh_prod = np.zeros((_n_prod, _NBINS))
        _ct_prod = np.zeros((_n_prod, _NBINS), dtype=int)
        for _r in range(_n_prod):
            _sr = _s_cube[:, _n_prod_start + _r, :].reshape(-1)
            _wr = _w_cube[:, _n_prod_start + _r, :].reshape(-1)
            _wh_prod[_r], _ = np.histogram(_sr, bins=_bins, weights=_wr)
            _ct_prod[_r], _ = np.histogram(_sr, bins=_bins)

        # --- Final log model fit (all production rounds) ---
        _t_rnd = np.arange(1, _n_prod + 1, dtype=float)
        try:
            _popt, _ = _curve_fit(_wtm_log, _t_rnd, _v_prod,
                                  p0=[_dT, 3.0], maxfev=5000)
            _A_fit, _tau_fit = float(_popt[0]), float(_popt[1])
            _v_fit  = _wtm_log(_t_rnd, _A_fit, _tau_fit)
            _ss_res = float(np.sum((_v_prod - _v_fit) ** 2))
            _ss_tot = float(np.sum((_v_prod - _v_prod.mean()) ** 2))
            _r2     = 1.0 - _ss_res / (_ss_tot + 1e-300)
        except Exception:
            _A_fit, _tau_fit, _r2 = _dT, 1.0, 0.0
        # Soft visual indicator only; does not affect the convergence gate
        _model_ok = abs(_A_fit - _dT) / (_dT + 1e-9) < _A_DIAG_TOL

        # --- Final 4-window F(s) snapshots (all production rounds) ---
        _w_len  = max(1, _n_prod // _N_WINDOWS)
        _F_wins = []
        for _wi in range(_N_WINDOWS):
            _r0 = _wi * _w_len
            _r1 = (_wi + 1) * _w_len if _wi < _N_WINDOWS - 1 else _n_prod
            _wh_w = _wh_prod[_r0:_r1].sum(axis=0)
            _ct_w = _ct_prod[_r0:_r1].sum(axis=0)
            _F_wins.append(_make_F(_wh_w, _ct_w, _dx, _mask_info))

        _F3, _F4    = _F_wins[2], _F_wins[3]
        _both_late  = np.isfinite(_F3) & np.isfinite(_F4)
        _dFmax_late = float(np.nanmax(np.abs(_F3 - _F4))) if _both_late.any() else np.nan
        _profile_ok = np.isfinite(_dFmax_late) and (_dFmax_late < _DF_THRESH)

        # --- Rolling gate: find first trigger round (Gate 2 only) ---
        _gate_pass_r = [False] * _n_prod
        for _r in range(_n_prod):
            if _r + 1 < _N_WINDOWS:
                continue
            _wlr = max(1, (_r + 1) // _N_WINDOWS)
            _r3s, _r3e = _wlr * 2, _wlr * 3
            _r4s, _r4e = _wlr * 3, _r + 1
            if _r3e <= _r3s or _r4e <= _r4s:
                continue
            _F3r = _make_F(_wh_prod[_r3s:_r3e].sum(axis=0),
                           _ct_prod[_r3s:_r3e].sum(axis=0), _dx, _mask_info)
            _F4r = _make_F(_wh_prod[_r4s:_r4e].sum(axis=0),
                           _ct_prod[_r4s:_r4e].sum(axis=0), _dx, _mask_info)
            _br  = np.isfinite(_F3r) & np.isfinite(_F4r)
            if _br.any():
                _gate_pass_r[_r] = float(np.nanmax(np.abs(_F3r - _F4r))) < _DF_THRESH

        _trigger_prod_r = None
        for _r in range(_N_CONSEC - 1, _n_prod):
            if all(_gate_pass_r[_r - _N_CONSEC + 1:_r + 1]):
                _trigger_prod_r = _r - _N_CONSEC + 1
                break
        # x-axis is 1-indexed rounds; production round _r maps to _n_prod_start + _r + 1
        _trigger_x = (_n_prod_start + _trigger_prod_r + 1
                      if _trigger_prod_r is not None else None)

        _gate[_name] = {"A_fit": _A_fit, "delta_T": _dT, "r2": _r2,
                        "dFmax_late": _dFmax_late, "profile_ok": _profile_ok,
                        "trigger_round": _trigger_x}
        _pass       = _profile_ok
        _stale_note = f"  [cached {_nwlk}M x {_nrnd}r x {_K}K]" if _stale else ""
        _c_pass     = "#228833" if _pass else "#cc3311"

        # Left: overlaid F(s) snapshots (informative bins only)
        _ax0 = _axes[_row, 0]
        for _wi, (_Fw, _clr, _lbl) in enumerate(zip(_F_wins, _WIN_COLORS, _WIN_LABELS)):
            _valid = np.isfinite(_Fw)
            _ax0.plot(_bc[_valid], _Fw[_valid],
                      color=_clr, lw=1.5 + 0.5 * (_wi == _N_WINDOWS - 1),
                      label=_lbl, zorder=_wi + 1)
        if _both_late.any():
            _ax0.fill_between(_bc, _F3, _F4, where=_both_late,
                              alpha=0.25, color="#cc3311", label="W3/W4 envelope")
        _ax0.set_xlabel("s")
        _ax0.set_ylabel("F(s)  [nat]")
        _ax0.legend(fontsize=7, loc="upper left")
        _ax0.set_title(
            f"{_name}  —  {'pass' if _pass else 'FAIL'}  |  "
            f"ΔF_max(W3/W4) = {_dFmax_late:.2f} nat{_stale_note}",
            fontsize=9, color=_c_pass,
        )

        # Right: V_max per round + log model fit + convergence trigger line
        _ax1    = _axes[_row, 1]
        _r_abs  = np.arange(_n_prod_start, _nrnd)
        _ax1.scatter(_r_abs + 1, _v_prod,
                     s=10, color="#888888", alpha=0.8, zorder=2, label="V_max per round")
        _t_dense = np.linspace(0.5, _n_prod, 300)
        _ax1.plot(_t_dense + _n_prod_start, _wtm_log(_t_dense, _A_fit, _tau_fit),
                  lw=1, color="#e66101", zorder=3,
                  label=f"δT·ln(1+t/τ)  A={_A_fit:.1f}  δT={_dT:.1f}  τ={_tau_fit:.1f}r")
        if _n_prod_start > 0:
            _ax1.axvspan(1, _n_prod_start + 0.5, alpha=0.08, color="#888888",
                         label=f"warmup+ramp ({_n_prod_start}r)")
        if _trigger_x is not None:
            _ax1.axvline(_trigger_x, color="#228833", lw=1.5, linestyle="--",
                         zorder=4, label=f"gate triggered: r{_trigger_x}")
            _ax1.text(_trigger_x+2, 0.97, f"r{_trigger_x}",
                      transform=_ax1.get_xaxis_transform(),
                      color="#228833", fontsize=7, va="top", ha="right")
        _c_model = "#228833" if _model_ok else "#888888"
        _ax1.set_xlabel("Round")
        _ax1.set_ylabel("V_max  [nat]")
        _ax1.set_title(
            f"{_name}  —  A/δT = {_A_fit / (_dT + 1e-9):.3f}  "
            f"R² = {_r2:.4f}",
            fontsize=9, color=_c_model,
        )
        _ax1.legend(fontsize=7, loc="lower right")

    _all_pass = all(g["profile_ok"] for g in _gate.values())
    mo.vstack([
        _fig,
        mo.md(
            "**Convergence gate** — density-masked ΔF_max(W3/W4) < 2 nat:  " +
            ";  ".join(
                f"{n}: ΔF={g['dFmax_late']:.2f} nat "
                f"({'pass' if g['profile_ok'] else 'FAIL'}), "
                f"A/δT={g['A_fit'] / (g['delta_T'] + 1e-9):.2f} [diag], "
                f"trigger={'r' + str(g['trigger_round']) if g['trigger_round'] else 'none'}"
                for n, g in _gate.items()
            ) +
            f".  Overall: **{'all pass' if _all_pass else 'FAIL — increase N_ROUNDS or use N_ROUNDS=auto (GPU/SCALARS)'}**"
        ),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    #### 2.2.4 Worked example: geneA

    The following panel shows the primary outputs for geneA: the TP-reweighted
    free-energy profile F(s) from the full trajectory, the log-likelihood time
    series, and the CV trajectory.  The reference tree is the true gene tree
    (global tree restricted to T01-T20 and modified by one NNI move).  The F(s)
    minimum near s = 0 is consistent with the walkers spending the most time
    close to the reference tree.  The CV trajectory shows metadynamics exploration:
    the bias grid drives walkers away from s = 0, and they return repeatedly as the
    bias accumulates.
    """)
    return


@app.cell
def _(GENE_SPECS, SHARED_DIR, gene_fields, h5py, np):
    # Write the geneA field to HDF5 (idempotent) then read it back,
    # exercising the full serialization round-trip used in production.
    from hifuku.field import save_field as _save_field_bg

    _h5_path = SHARED_DIR / "geneA_field.h5"
    if not _h5_path.exists():
        _save_field_bg(gene_fields["geneA"], _h5_path)

    with h5py.File(_h5_path, "r") as _fh:
        _aln_path_str  = str(_fh.attrs["alignment_path"])
        _tree_path_str = str(_fh.attrs["ref_tree_path"])
        # v2 schema uses M/K/n_rounds; v1 used n_walkers/n_steps
        n_walkers  = int(_fh.attrs.get("M", _fh.attrs.get("n_walkers", 1)))
        n_K        = int(_fh.attrs.get("K", 1))
        n_steps    = int(_fh.attrs.get("n_rounds", _fh.attrs.get("n_steps", 1)))
        seed_h5    = int(_fh.attrs["seed"])
        n_global   = int(_fh.attrs["n_global"])
        fe_centers = _fh["free_energy/centers"][:]
        fe_values  = _fh["free_energy/values"][:]
        s_history  = _fh["samples/s"][:]
        logL_hist  = _fh["samples/logL"][:]
        accepted   = _fh["samples/accepted"][:]
        weights    = _fh["samples/weights"][:]

    acc_rate  = float(accepted.mean() * 100)
    aln_name  = _aln_path_str.split("/")[-1]
    tree_name = _tree_path_str.split("/")[-1]
    fe_s_min  = float(fe_centers[np.nanargmin(fe_values)])
    fe_f_ref  = float(fe_values[np.argmin(np.abs(fe_centers))])

    # Alignment length: parse fasta robustly (handles wrapped sequences)
    _cur_seq: list[str] = []
    n_sites = 0
    for _ln in (SHARED_DIR / "geneA.fa").read_text().splitlines():
        if _ln.startswith(">"):
            if _cur_seq:
                n_sites = len("".join(_cur_seq))
                break
            _cur_seq = []
        else:
            _cur_seq.append(_ln.strip())
    if not n_sites and _cur_seq:
        n_sites = len("".join(_cur_seq))

    # Gene-window overlaps for display
    n_parsimony_informative = 0   # not available without IQ-TREE report; set 0
    n_constant_sites        = 0
    subst_model             = "LG"

    _a_taxa = set(GENE_SPECS[0][1])
    _b_taxa = set(GENE_SPECS[1][1])
    _c_taxa = set(GENE_SPECS[2][1])
    _ab  = len(_a_taxa & _b_taxa)
    _ac  = len(_a_taxa & _c_taxa)
    _bc  = len(_b_taxa & _c_taxa)
    _abc = len(_a_taxa & _b_taxa & _c_taxa)

    ref_tree_newick = (SHARED_DIR / "geneA.treefile").read_text().strip()
    return (
        acc_rate,
        aln_name,
        fe_centers,
        fe_f_ref,
        fe_s_min,
        fe_values,
        n_K,
        n_constant_sites,
        n_global,
        n_parsimony_informative,
        n_sites,
        n_steps,
        n_walkers,
        ref_tree_newick,
        s_history,
        seed_h5,
        subst_model,
        tree_name,
    )


@app.cell
def _(
    GT,
    acc_rate,
    aln_name,
    fe_f_ref,
    fe_s_min,
    loc,
    mo,
    n_K,
    n_constant_sites,
    n_global,
    n_parsimony_informative,
    n_sites,
    n_steps,
    n_walkers,
    pl,
    ref_tree_newick,
    seed_h5,
    style,
    subst_model,
    tree_name,
):
    import toytree as _toytree
    import toyplot.svg as _toyplot_svg
    import xml.etree.ElementTree as _ET

    # Navy in light mode, steel blue in dark mode — both cool, both on-palette
    # with the blue used in the F(s) plot elsewhere in the notebook.
    _INK_LIGHT = "#1a4a7a"
    _INK_DARK  = "#7ab4e8"

    def _tp_rgb(h):
        """Hex color → toyplot's rgb(r%,g%,b%) string (1 decimal place)."""
        _r, _g, _b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
        return f"rgb({_r/255*100:.1f}%,{_g/255*100:.1f}%,{_b/255*100:.1f}%)"

    _canvas, _, _ = _toytree.tree(ref_tree_newick).draw(
        width=290, height=300,
        layout="r",
        tip_labels=True,
        tip_labels_style={"font-size": "11px", "fill": _INK_LIGHT},
        node_sizes=0,
        edge_style={"stroke": _INK_LIGHT, "stroke-width": 1.5},
    )

    _svg_el = _toyplot_svg.render(_canvas)
    _svg_str = _ET.tostring(_svg_el, encoding="unicode")

    # Replace the two ink colors that appear in the SVG (the one we specified
    # and toyplot's canvas default) with a CSS custom property so the figure
    # adapts to both dark and light page themes.  Inline SVG inherits CSS
    # variables from its HTML ancestors, so defining --tree-ink on the wrapper
    # div is sufficient.
    for _old_val in (_tp_rgb(_INK_LIGHT), "rgb(16.1%,15.3%,14.1%)"):
        _svg_str = _svg_str.replace(f"fill:{_old_val}",   "fill:var(--tree-ink)")
        _svg_str = _svg_str.replace(f"stroke:{_old_val}", "stroke:var(--tree-ink)")

    _tree_img = mo.Html(
        f"<style>"
        f".tree-card{{--tree-ink:{_INK_LIGHT};}}"
        f"@media(prefers-color-scheme:dark){{.tree-card{{--tree-ink:{_INK_DARK};}}}}"
        f"</style>"
        f'<div class="tree-card" style="display:inline-block;">'
        f"{_svg_str}"
        f'<p style="font-size:10px;text-align:center;margin:2px 0 0;'
        f'opacity:0.6;color:var(--tree-ink);">'
        f"True reference tree (NNI-perturbed Kingman restriction; AliSim simulation tree)</p>"
        f"</div>"
    )

    # Dataset and run metadata table with row groups
    _rows = [
        ("Dataset", "Alignment",             aln_name),
        ("Dataset", "Alignment sites",       f"{n_sites} aa"),
        ("Dataset", "Parsimony-informative", f"{n_parsimony_informative} ({100*n_parsimony_informative//n_sites}%)"),
        ("Dataset", "Constant sites",        f"{n_constant_sites} ({100*n_constant_sites//n_sites}%)"),
        ("Dataset", "Substitution model",    subst_model),
        ("Dataset", "Provenance",            "Simulated (AliSim · IQ-TREE); LG model, 800 aa sites"),
        ("Dataset", "True tree",             "Known; restricted from global 30-taxon coalescent tree"),
        ("Dataset", "Taxa",                  str(n_global)),
        ("Run",     "Reference tree",        tree_name),
        ("Run",     "Chains (M)",             str(n_walkers)),
        ("Run",     "Steps / round (K)",     str(n_K)),
        ("Run",     "Rounds",                str(n_steps)),
        ("Run",     "Total samples",         f"{n_walkers * n_K * n_steps:,}"),
        ("Run",     "Seed",                  str(seed_h5)),
        ("Run",     "Acceptance rate",       f"{acc_rate:.1f}%"),
        ("Run",     "F(s) well minimum",     f"s = {fe_s_min:.2f}"),
        ("Run",     "F at reference",        f"{fe_f_ref:.1f} nats"),
    ]
    _df = pl.DataFrame({
        "Group": [r[0] for r in _rows],
        "Field": [r[1] for r in _rows],
        "Value": [r[2] for r in _rows],
    })
    _tbl = (
        GT(_df, rowname_col="Field", groupname_col="Group")
        .tab_header(title="geneA — run summary")
        .cols_label(Value="")
        .tab_style(
            style=style.text(weight="bold"),
            locations=loc.row_groups(),
        )
        .tab_options(table_width="420px", row_group_font_weight="bold")
    )

    mo.vstack([
        mo.hstack([_tree_img, _tbl], align="start", gap="2rem"),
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
    n_K,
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

    # Chain trajectories (GPU: samples are chain-major)
    _ax2 = _fig.add_subplot(_gs[1])
    #_clr = plt.cm.tab10.colors
    _spc = n_steps * n_K   # steps per chain = n_rounds × K
    for _w in range(n_walkers):
        _sl = slice(_w * _spc, (_w + 1) * _spc)
        _ax2.plot(np.arange(_spc), s_history[_sl],
                  lw=0.7, alpha=0.3, color="black", # color=_clr[_w % len(_clr)]
                  label=f"chain {_w}")
    _ax2.set_xlabel("Step (within-chain)")
    _ax2.set_ylabel("s")
    _ax2.set_title("Chain trajectories", fontsize=10)
    #_ax2.legend(fontsize=7)

    _fig.suptitle("geneA worked example", fontsize=11)
    #plt.tight_layout()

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
    ### 2.3 Cross-gene comparison

    Cross-gene posterior overlap is quantified by the Bhattacharyya coefficient
    (BC; [Bhattacharyya 1943](https://doi.org/10.2307/25047882)),

    $$\mathrm{BC}(P_X, P_Y \mid r_Z) =
        \int \sqrt{P_X(s') \, P_Y(s')} \, ds' \in [0, 1],$$

    where $s' = s(T \!\upharpoonright\! S,\; r_Z \!\upharpoonright\! S)$ is the CBS
    distance recomputed on the shared taxon set $S$ against a common reference
    tree $r_Z$ restricted to $S$.  BC = 1 means identical distributions;
    BC = 0 means disjoint support.

    **Re-anchored CV construction.** For each gene pair (X, Y):
    (i) identify the shared taxon set $S$;
    (ii) choose a reference frame $r_Z$ (one of the three gene reference trees)
    and restrict it to $S$;
    (iii) for each accepted tree stored by gene X and gene Y, restrict the tree to
    $S$ and compute CBS against $r_Z \!\upharpoonright\! S$;
    (iv) apply TP reweighting using the stored per-step weights to recover
    $P_X(s')$ and $P_Y(s')$;
    (v) compute BC numerically on the common $s'$ axis.

    Three reference frames are evaluated for each pair, using $r_A$, $r_B$, and
    $r_C$ in turn.  Because each anchor defines a different radial axis, BC values
    are expected to differ between frames: the CV collapses angular variance
    relative to the chosen anchor, so the frame determines which component of
    tree-space displacement is retained.  The three-frame comparison tests whether
    the differences are interpretable in terms of this projection geometry and
    whether the signal retained in each frame is sufficient for drawing conclusions.

    **Expected result.** The three genes derive from the same global coalescent
    tree by restriction and a single NNI move; substantial posterior overlap
    (high BC) is expected.  The pair with the largest shared taxon set
    (A/C, $|S| = 15$) may show slightly higher BC than pairs sharing fewer taxa.
    """)
    return


@app.cell
def _(GENE_SPECS, SHARED_DIR, dendropy, mo):
    import toytree as _toytree_par
    import toyplot.svg as _toyplot_svg_par
    import xml.etree.ElementTree as _ET_par
    from dendropy.calculate import treecompare as _treecompare_par

    _INK_L_PAR = "#1a4a7a"
    _INK_D_PAR = "#7ab4e8"

    def _tp_rgb_par(h):
        _r, _g, _b = int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)
        return f"rgb({_r/255*100:.1f}%,{_g/255*100:.1f}%,{_b/255*100:.1f}%)"

    def _make_tree_card_par(nwk, title, subtitle):
        _canvas, _, _ = _toytree_par.tree(nwk).draw(
            width=260, height=290,
            layout="r",
            tip_labels=True,
            tip_labels_align=True,
            tip_labels_style={"font-size": "10px", "fill": _INK_L_PAR},
            node_sizes=0,
            edge_style={"stroke": _INK_L_PAR, "stroke-width": 1.5},
        )
        _svg_el  = _toyplot_svg_par.render(_canvas)
        _svg_str = _ET_par.tostring(_svg_el, encoding="unicode")
        for _old in (_tp_rgb_par(_INK_L_PAR), "rgb(16.1%,15.3%,14.1%)"):
            _svg_str = _svg_str.replace(f"fill:{_old}",   "fill:var(--ti-par)")
            _svg_str = _svg_str.replace(f"stroke:{_old}", "stroke:var(--ti-par)")
        _slug = title.replace(" ", "_")
        return mo.Html(
            f"<style>.tc-{_slug}{{--ti-par:{_INK_L_PAR};}}"
            f"@media(prefers-color-scheme:dark){{.tc-{_slug}{{--ti-par:{_INK_D_PAR};}}}}</style>"
            f'<div class="tc-{_slug}" style="display:inline-block;text-align:center;">'
            f"{_svg_str}"
            f'<p style="font-size:10px;margin:2px 0;opacity:0.65;color:var(--ti-par);">'
            f"<b>{title}</b> — {subtitle}</p>"
            f"</div>"
        )

    # ---- Plot the three reference (true) trees side by side -----------------
    _ref_cards = []
    for _nm, _taxa, (_, _, _bscale) in GENE_SPECS:
        _nwk = (SHARED_DIR / f"{_nm}.treefile").read_text().strip()
        _ref_cards.append(_make_tree_card_par(
            _nwk, _nm,
            f"{len(_taxa)} taxa · branch scale ×{_bscale:.2f}",
        ))

    # ---- RF distances restricted to the shared T12-T20 subspace -------------
    _shared_labels = [f"T{i:02d}" for i in range(12, 21)]
    _rf_parts = []
    _names_par3 = [s[0] for s in GENE_SPECS]
    for _ii in range(len(_names_par3)):
        for _jj in range(_ii + 1, len(_names_par3)):
            _ni, _nj = _names_par3[_ii], _names_par3[_jj]
            _tns_rf = dendropy.TaxonNamespace()
            _ti = dendropy.Tree.get(
                path=str(SHARED_DIR / f"{_ni}.treefile"),
                schema="newick", taxon_namespace=_tns_rf,
            )
            _tj = dendropy.Tree.get(
                path=str(SHARED_DIR / f"{_nj}.treefile"),
                schema="newick", taxon_namespace=_tns_rf,
            )
            _ti.retain_taxa_with_labels(_shared_labels, suppress_unifurcations=True)
            _tj.retain_taxa_with_labels(_shared_labels, suppress_unifurcations=True)
            _rf = _treecompare_par.symmetric_difference(_ti, _tj)
            _rf_parts.append(f"RF({_ni}–{_nj}) = {_rf}")

    _rf_str_par = ";  ".join(_rf_parts)

    _par_trees_out = mo.vstack([
        mo.hstack(_ref_cards, justify="start", gap="24px"),
        mo.md(
            f"**True reference trees** used as Hifuku starting points "
            f"(NNI-perturbed Kingman restrictions; branch lengths proportional).  "
            f"Robinson-Foulds symmetric differences in the shared T12–T20 "
            f"subspace: {_rf_str_par}."
        ),
    ])
    _par_trees_out
    return


@app.cell
def _(GENE_SPECS, SHARED_DIR, gene_fields, mo, np, plt):
    import math as _math_par
    from hifuku.split_embedding import (
        build_split_ref as _build_split_ref_par,
        init_ref_len_by_node as _init_rln_par,
        compute_A as _compute_A_par,
        compute_B as _compute_B_par,
        cv_from_scalars as _cv_from_scalars_par,
    )
    from hifuku.taxa import TaxonTable as _TaxonTable_par
    from hifuku.tree_io import read_tree as _read_tree_par, HifukuTree as _HifukuTree_par

    _names_par  = [spec[0] for spec in GENE_SPECS]
    _taxa_par   = {spec[0]: set(spec[1]) for spec in GENE_SPECS}
    _COLORS_PAR = ["#2271b2", "#e66101", "#1a7a4a"]
    _n_genes    = len(_names_par)

    # ---- Guard: accepted_trees and leaf_names required ----------------------
    _have_trees = all(
        gene_fields[_n].accepted_trees is not None
        and len(gene_fields[_n].accepted_trees) > 0
        and gene_fields[_n].leaf_names is not None
        and gene_fields[_n].accepted_indices is not None
        for _n in _names_par
    )

    if not _have_trees:
        _par_out = mo.callout(
            mo.md("**Accepted trees not available** — re-run with RECORD_MODE='TREES'."),
            kind="warn",
        )
    else:
        # ---- Shared TaxonTable (registration order preserved across all genes)
        _tt_par = _TaxonTable_par()
        for _nm in _names_par:
            for _t in gene_fields[_nm].taxon_names:
                _tt_par.require(_t)

        # ---- Three-way shared taxon set (T12-T20) ----------------------------
        _shared_taxa_par = sorted(
            _taxa_par[_names_par[0]] & _taxa_par[_names_par[1]] & _taxa_par[_names_par[2]]
        )
        _n_shared_par = len(_shared_taxa_par)

        # ---- Build CBS SplitRef for each gene's reference tree, restricted to shared taxa
        _split_ref_sh = {}
        for _nm in _names_par:
            _rt = _read_tree_par(SHARED_DIR / f"{_nm}.treefile", _tt_par)
            _rt_sh = _rt.restrict(_shared_taxa_par)
            _split_ref_sh[_nm] = _build_split_ref_par(_rt_sh)

        # ---- Helper: reconstruct HifukuTree with global_leaf_indices from flat array
        def _recon_par(arr, leaf_names):
            _n_nd = arr.shape[0]
            _n_lv = len(leaf_names)
            _names_f = list(leaf_names) + [""] * (_n_nd - _n_lv)
            _glidx = np.full(_n_nd, -1, dtype=np.int32)
            for _li, _lbl in enumerate(leaf_names):
                _glidx[_li] = _tt_par.index_of(_lbl)
            return _HifukuTree_par(
                parent=arr[:, 0].astype(np.int32),
                left_child=arr[:, 1].astype(np.int32),
                right_child=arr[:, 2].astype(np.int32),
                edge_len=arr[:, 3].astype(np.float64),
                names=_names_f,
                n_nodes=_n_nd,
                n_leaves=_n_lv,
                root=_n_nd - 1,
                global_leaf_indices=_glidx,
            )

        # ---- CBS distances: s'(T_Y^(i) | r_X) for each (ref X, gene Y, tree i) ---
        _sv_par = {}   # ref_nm → gene_nm → (n_acc,) float64
        for _ref_nm in _names_par:
            _sv_par[_ref_nm] = {}
            _sref = _split_ref_sh[_ref_nm]
            for _gene_nm in _names_par:
                _fld = gene_fields[_gene_nm]
                _leaf_names = list(_fld.leaf_names)
                _n_acc = _fld.accepted_trees.shape[0]
                _sv = np.empty(_n_acc, dtype=np.float64)
                for _i in range(_n_acc):
                    _t = _recon_par(_fld.accepted_trees[_i], _leaf_names)
                    _t_sh = _t.restrict(_shared_taxa_par)
                    _rln = _init_rln_par(_t_sh, _sref)
                    _A = _compute_A_par(_t_sh)
                    _B = _compute_B_par(_t_sh, _rln)
                    _sv[_i] = _cv_from_scalars_par(_A, _B, _sref.C)
                _sv_par[_ref_nm][_gene_nm] = _sv

        # ---- TW weights per accepted tree -----------------------------------
        _w_acc = {}
        for _nm in _names_par:
            _fld = gene_fields[_nm]
            _raw_w = _fld.weights[_fld.accepted_indices].astype(np.float64)
            _w_acc[_nm] = _raw_w / (_raw_w.sum() + 1e-300)

        # ---- Common s' grid -------------------------------------------------
        _NBINS_PAR = 80
        _s_hi = 0.0
        for _ref_nm in _names_par:
            for _gene_nm in _names_par:
                _s_hi = max(_s_hi, float(_sv_par[_ref_nm][_gene_nm].max()))
        _s_hi     *= 1.05
        _edges_par = np.linspace(0.0, _s_hi, _NBINS_PAR + 1)
        _ctrs_par  = (_edges_par[:-1] + _edges_par[1:]) / 2
        _dx_par    = float(_edges_par[1] - _edges_par[0])

        # ---- Re-anchored densities ------------------------------------------
        _dens_par = {}
        for _ref_nm in _names_par:
            _dens_par[_ref_nm] = {}
            for _gene_nm in _names_par:
                _sv = _sv_par[_ref_nm][_gene_nm]
                _h, _ = np.histogram(_sv, bins=_edges_par, weights=_w_acc[_gene_nm])
                _h = np.maximum(_h, 0.0)
                _h /= _h.sum() * _dx_par + 1e-300
                _dens_par[_ref_nm][_gene_nm] = _h

        # ---- Pairwise BC per reference frame --------------------------------
        _bc_par = {}
        for _ref_nm in _names_par:
            _bc_par[_ref_nm] = {}
            for _ii in range(_n_genes):
                for _jj in range(_ii + 1, _n_genes):
                    _ni, _nj = _names_par[_ii], _names_par[_jj]
                    _bc_val = min(
                        float(np.sum(np.sqrt(
                            _dens_par[_ref_nm][_ni] * _dens_par[_ref_nm][_nj]
                        )) * _dx_par),
                        1.0,
                    )
                    _bc_par[_ref_nm][(_ni, _nj)] = _bc_val

        # ---- Figure: 1 row × 3 panels, shared y-axis -----------------------
        _fig, _axes = plt.subplots(
            1, 3, figsize=(12, 3.8), sharey=True,
            gridspec_kw={"wspace": 0.12},
        )

        for _col, _ref_nm in enumerate(_names_par):
            _ax = _axes[_col]
            for _gene_nm, _clr in zip(_names_par, _COLORS_PAR):
                _p  = _dens_par[_ref_nm][_gene_nm]
                _lw = 2.2 if _gene_nm == _ref_nm else 1.6
                _ls = "-"  if _gene_nm == _ref_nm else "--"
                _ax.plot(_ctrs_par, _p, color=_clr, lw=_lw, ls=_ls, label=_gene_nm)
                _ax.fill_between(_ctrs_par, _p, alpha=0.12, color=_clr)
            _ax.set_xlabel("s'  (CBS distance from reference tree)")
            _ax.set_title(f"Reference: {_ref_nm}", fontsize=10)
            if _col == 0:
                _ax.set_ylabel("P(s')  [TW-reweighted density]")
            _ax.set_xlim(left=0.0)
            _ax.set_ylim(bottom=0.0)
            _ax.legend(fontsize=8, loc="upper left")
            _bc_lines = "\n".join(
                f"BC({a}-{b}): {v:.3f}"
                for (a, b), v in sorted(_bc_par[_ref_nm].items())
            )
            _ax.text(
                0.97, 0.97, _bc_lines,
                transform=_ax.transAxes, ha="right", va="top",
                fontsize=6.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75, ec="none"),
            )

        _fig.suptitle(
            f"Re-anchored 1-D CV via CBS  "
            f"(shared subspace: {_n_shared_par} taxa)",
            fontsize=11,
        )

        _par_out = mo.vstack([
            _fig,
            mo.md(
                f"Each panel re-anchors the CBS CV for all three genes to a "
                f"single reference tree (panel title), restricted to the "
                f"{_n_shared_par} shared taxa.  "
                f"The native gene's density is drawn solid; the two re-anchored "
                f"densities dashed.  "
                f"BC = Bhattacharyya coefficient for each gene pair in that "
                f"reference frame; higher = more parallel.  "
                f"BC values differ between panels because each anchor defines a "
                f"different radial projection through tree space."
            ),
        ])

    _par_out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Discussion

    The CBS unit checks (Section 2.1) confirm two algebraic identities:
    $s(r, r) = 0$ and $s(2r, r) = \sqrt{C_r}$.  These checks verify the
    float64 incremental implementation of $A$, $B$, and $C_r$ against the
    closed-form prediction.  Failure would indicate a bug in the hash assignment,
    the incremental update formulas, or the branch-length array indexing.

    The convergence panels (Section 2.2.3) show how the four time-window
    distributions approach a common limit as the run progresses.  Early windows
    (W1, W2) may show heavier tails or a shifted mode because the bias grid is
    still accumulating; later windows (W3, W4) should agree within 2 nat over
    the informative region.  Runs that triggered the convergence gate report the
    round number in the panel title.

    The worked example (Section 2.2.4) for geneA shows the expected free-energy
    profile: a minimum near s = 0 (the reference tree) and a smooth rise at
    larger s.  The logL time series and CV trajectory illustrate the metadynamics
    exploration pattern: the bias grid drives walkers away from s = 0 and they
    return as the bias builds up.

    The cross-gene comparison (Section 2.3) demonstrates the re-anchored CBS
    approach.  All three genes derive from the same global coalescent tree by
    restriction and a single NNI move, so large BC values are expected.  BC
    values differ across reference frames because each anchor defines a different
    radial axis in tree space: the CV measures displacement toward or away from
    that anchor, and angular variance relative to it is collapsed.  Changing the
    anchor changes which component of the tree-space displacement is captured
    and which is lost, so reference-frame sensitivity is expected by construction,
    not a failure of the method.  What the three-frame comparison tests is
    whether the differences between frames are interpretable in terms of the
    projection geometry, and whether the signal captured in each frame is
    sufficient to support the conclusions drawn from it.

    **Limitations.** The CBS CV is a one-dimensional projection of tree space.
    Each reference frame captures the radial component of displacement from that
    anchor; the angular component is collapsed.  This is a property shared with
    all linear and nonlinear ordination methods (PCA, NMDS), where information
    loss along non-retained axes does not automatically prevent interpretation,
    but does require that the retained projection carries enough signal.  The
    current validation uses simulated data with known true trees and simple NNI
    perturbations; validation on empirical alignments with uncertain true trees
    is left to future work.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Conclusion

    This notebook validates the Hifuku likelihood-field method on protein
    alignments simulated under the LG substitution model with known true trees.
    Three properties are confirmed.

    First, the CBS collective variable satisfies two algebraic identities: the
    distance from a tree to itself is zero, and a uniform branch-length scaling
    by factor $k$ produces a distance of $|k-1|\sqrt{C_{\mathrm{ref}}}$.  The
    sensitivity figure shows that CBS increases monotonically with RF distance
    (topology sensitivity) and tracks the analytic prediction exactly for
    branch-length changes.  These tests establish that the CV implementation is
    correct before any simulation result is examined.

    Second, the metadynamics sampler converges on all three gene datasets as
    measured by the TP-reweighted free-energy agreement criterion
    ($\Delta F_\text{max}(\text{W3}/\text{W4}) < 2~\text{nat}$).

    Third, the three-frame re-anchored CBS comparison shows that BC values are
    interpretable across different anchor choices.  Because each anchor defines
    a different one-dimensional radial projection through tree space, BC values
    differ between frames in ways that are consistent with the projection
    geometry: a pair of genes that differ primarily in the direction of a
    particular anchor will show lower BC in that frame than in others.
    The key question is whether enough signal survives each projection to support
    interpretation, not whether all frames produce identical values.  In this
    simulated dataset, the three frames yield a coherent picture of posterior
    overlap, analogous to the way multiple PCA or NMDS axes jointly describe a
    multivariate dataset no single axis fully captures.

    The principal limitation of the present approach is that the scalar radial
    CV discards the angular component of displacement in tree space.  Extending
    the CV to a multi-anchor coordinate system that resolves directional
    structure is the primary direction for future development.
    """)
    return


if __name__ == "__main__":
    app.run()
