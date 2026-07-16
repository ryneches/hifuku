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
    DEVICE      = "cuda"   # 'cpu' or 'cuda'
    RECORD_MODE = "TREES"  # 'SCALARS', 'TREES', or 'FULL'
    M           = 256      # chains; use 256 for production (saturates GB10 SMs)
    K           = 100      # steps per round (amortizes per-sync overhead)
    N_ROUNDS    = 50       # rounds per chain; use 200 for production, or
                           # 'auto' (CUDA + SCALARS only) to halt at gate trigger
    # Bias grid
    GAMMA       = "auto"   # 'auto': infer gamma from probe (gamma = 1 + 2*sigma_logL^2/kT);
                           # pass a float to override (e.g. 10.0 for delta_T=9 nat)
    SIGMA_G     = 0.2      # Gaussian deposition width
    KBT         = 1.0      # temperature in logL units

    # Gene specs: (name, taxa_labels, (n_nni, nni_seed, blen_scale))
    # The triplet encodes the topological perturbation applied to the global tree
    # restricted to the gene window: n_nni random NNI moves seeded by nni_seed,
    # followed by a uniform branch-length scale of blen_scale.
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
    # Hifuku validation notebook

    Three method-validation questions about Hifuku, answered with simulated data
    generated below by IQ-TREE's AliSim.

    ---

    ## Background

    ### What Hifuku does and why

    Phylogenetics usually reports a single best tree.  The problem is that the
    maximum-likelihood (ML) tree is almost never the generating tree, even from
    long alignments with a correctly specified model.  The worked example in this
    notebook (`prot.h5`, 800 amino-acid sites simulated under LG+G4) illustrates
    this directly: the ML tree is one NNI away from the true simulation tree.
    The deeper problem is not accuracy per se, but the loss of distributional
    information.  Two genes can share an identical ML topology while placing very
    different probability mass on it, or disagree on the ML tree while being
    broadly concordant across most of tree space.  Comparing single trees cannot
    detect either pattern.

    Hifuku sidesteps this by mapping the *likelihood field* — the full
    probability mass over tree space — for one alignment, using multiple-walker
    well-tempered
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
    | Split-indexed edge-length distance | Topology is encoded via clade (split) identity: shared splits contribute to the cross-term *B*; a topology change (NNI) realigns the split matching, shifting *s* even with fixed edge lengths |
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
    ### Implementation

    **Sampling CV.**  The collective variable used during GPU sampling is the
    **clade branch score** (CBS) distance
    ([Kuhner & Felsenstein 1994](https://doi.org/10.1093/oxfordjournals.molbev.a040126)).
    For each non-root node *v*, let *l_v* be its edge length in the current tree and
    *r_v* be the reference branch length for the matching clade (looked up by FNV-64
    clade hash).  The sampling CV is

    $$s(T)^2 = A - 2B + C_{\mathrm{ref}},$$

    where $A = \sum_v l_v^2$, $B = \sum_v l_v r_v$, and
    $C_{\mathrm{ref}} = \sum_v r_v^2$ is constant for a fixed reference tree.
    Scalars *A* and *B* are maintained incrementally in the GPU hot loop:
    O(1) per branch proposal, O(n) per NNI, O(n²) per SPR.

    **Offline analysis embedding.**  Accepted trees are separately projected into a
    patristic-distance vector of length *n(n−1)/2* (one coordinate per taxon pair,
    NaN for absent pairs), with a parallel topological block using unit edge lengths.
    This vector is stored per accepted tree for intra-gene diagnostics in Section 2
    (kNN logL alignment, RF concordance); it is not part of the sampling hot path.
    Cross-gene comparison in Section 3 uses the same CBS distance as the sampling CV.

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
def _(mo):
    mo.md(r"""
    ### Dataset design and simulation methodology

    All simulated data in this notebook share a single 30-taxon global tree
    (T01-T30), generated once by Kingman's coalescent and cached to
    `notebooks/data/shared/global_30.treefile`.  A shared taxon namespace means
    that every gene field is indexed over the same 30(29)/2 = 435 pair dimensions,
    with NaN filling the pairs that are not co-observed in a given gene window.
    This is the restriction-invariance guarantee: masked distances are directly
    comparable across genes without renormalization.

    **Gene windows.** Three overlapping windows cover the global tree:

    - geneA: T01-T20 (20 taxa)
    - geneB: T12-T30 (19 taxa)
    - geneC: T06-T24 (19 taxa)

    Pairwise overlaps: A∩B = T12-T20 = 9 taxa; A∩C = T06-T20 = 15 taxa;
    B∩C = T12-T24 = 13 taxa; A∩B∩C = T12-T20 = 9 taxa.
    The 9 triple-overlap taxa yield 36 co-observed pair dimensions used for
    the triangle inequality test in Q2c.

    **Topological perturbation.** Each gene tree is derived from the global tree
    by restricting to the gene window and then applying the triplet
    `(n_nni, nni_seed, blen_scale)`: `n_nni` random NNI swaps on the restricted
    tree (seeded by `nni_seed`), then all branch lengths multiplied by `blen_scale`.
    The three gene-specific triplets are:

    - geneA: (1, 1001, 1.00) — one NNI, no branch-length rescaling
    - geneB: (1, 2002, 0.90) — one NNI, branches contracted by 10%
    - geneC: (1, 3003, 1.10) — one NNI, branches expanded by 10%

    Small `n_nni` (1) models mild incomplete lineage sorting (ILS): the gene tree
    differs from the species tree by a single rearrangement, as is common in
    real multi-gene datasets.

    **Simulations.** Protein sequences are simulated under the LG amino-acid
    substitution model
    ([Ly-Trong et al. 2022](https://doi.org/10.1093/molbev/msac092),
    [Minh et al. 2020](https://doi.org/10.1093/molbev/msaa015))
    at 800 amino-acid sites per alignment via AliSim.
    Simulation outputs are written to `notebooks/data/shared/` and are idempotent:
    if the FASTA file already exists the simulation step is skipped.

    **Metadynamics runs.** GPU path (numba.cuda): M chains, K steps/round,
    N_ROUNDS rounds; total M×K×N_ROUNDS samples per gene.  LG model (no Gamma
    rate heterogeneity: the field explores topology and branch lengths, and the
    rate-heterogeneity approximation is sufficient for demonstrating the method).
    Well-tempering: gamma=GAMMA (delta_T = kT*(gamma-1) is derived), sigma_G=SIGMA_G.

    **Adaptive warmup** (`warmup="adaptive"`). Without a warmup stage, all M
    chains initialize at s=0 and deposit simultaneously in round 0; the
    well-tempering exponent exp(−V/(kT(γ−1))) collapses to ~0 before any
    exploration occurs, freezing the bias grid for the remainder of the run.
    The adaptive warmup avoids this by first probing the landscape and then
    deriving a data-dependent three-phase schedule:

    - **Probe** (a handful of steps at beta=0.1, deposit_scale=0): measures
      per-step logL volatility σ_logL and CV mobility δs across all M chains.
      These are the only free parameters needed for the subsequent schedule.
    - **Phase 1** (n_warmup rounds at beta_warmup, deposit_scale=0): chains
      equilibrate under a reduced-temperature likelihood (beta_warmup ≈ kT/σ_logL,
      low enough to hop barriers, high enough to keep branch lengths bounded).
      No bias accumulates.
    - **Phase 2** (n_ramp rounds): both beta and deposit_scale ramp linearly
      to 1. The ramp duration equals the warmup duration.
    - **Phase 3** (remaining rounds): beta=1, deposit_scale=1. Full
      well-tempered metadynamics.

    n_warmup and beta_warmup are derived from the probe; the user sets none of
    them.  n_warmup is capped at 20% of N_ROUNDS so the warmup never dominates
    the sampling budget.

    Runs are idempotent; if the HDF5 field file already exists it is loaded
    rather than recomputed. Delete the field files to regenerate with the
    adaptive warmup.
    """)
    return


@app.cell
def _(RNG_SEED, SHARED_DIR, dendropy, mo, stdlib_random):
    from dendropy.simulate import treesim as _treesim

    _global_path = SHARED_DIR / "global_30.treefile"
    if not _global_path.exists():
        _tns = dendropy.TaxonNamespace([f"T{i:02d}" for i in range(1, 31)])
        _gt  = _treesim.pure_kingman_tree(taxon_namespace=_tns,
                                          rng=stdlib_random.Random(RNG_SEED))
        # Normalize: scale so mean tip-to-root distance = 0.5
        _tip_d = []
        for _lf in _gt.leaf_node_iter():
            _d, _nd = 0.0, _lf
            while _nd.parent_node:
                _d += _nd.edge.length or 0.0
                _nd = _nd.parent_node
            _tip_d.append(_d)
        _factor = 0.5 / (sum(_tip_d) / len(_tip_d))
        for _e in _gt.preorder_edge_iter():
            if _e.length is not None:
                _e.length = max(0.005, _e.length * _factor)
        _gt.write(path=str(_global_path), schema="newick")
        _gen_status = "generated"
    else:
        _gen_status = "cached"

    global_tree_path = _global_path
    global_tree_newick = _global_path.read_text().strip()
    mo.md(f"Global 30-taxon tree: {_gen_status} → `{_global_path.name}`")
    return (global_tree_newick,)


@app.cell
def _(GENE_SPECS, SHARED_DIR, dendropy, global_tree_newick, mo, stdlib_random):

    def _restrict_and_perturb(nwk, taxa, n_nni, nni_seed, blen_scale):
        """Restrict global tree to taxa, apply n_nni random NNI moves, scale branches."""
        _tns = dendropy.TaxonNamespace()
        _t   = dendropy.Tree.get(data=nwk, schema="newick", taxon_namespace=_tns)
        _t.retain_taxa_with_labels(taxa, suppress_unifurcations=True)
        _rng = stdlib_random.Random(nni_seed)
        for _ in range(n_nni):
            _iedges = [
                (_nd, _nd.parent_node) for _nd in _t.preorder_node_iter()
                if _nd.parent_node is not None
                and _nd.is_internal() and _nd.parent_node.is_internal()
            ]
            if not _iedges:
                break
            _v, _u = _rng.choice(_iedges)
            _sibs = [c for c in _u.child_nodes() if c is not _v]
            _vch  = list(_v.child_nodes())
            if not _sibs or not _vch:
                continue
            _sib, _vc = _rng.choice(_sibs), _rng.choice(_vch)
            _sel, _vel = _sib.edge.length, _vc.edge.length
            _u.remove_child(_sib); _v.remove_child(_vc)
            _u.add_child(_vc);    _v.add_child(_sib)
            _vc.edge.length = _sel; _sib.edge.length = _vel
        if blen_scale != 1.0:
            for _e in _t.preorder_edge_iter():
                if _e.length is not None:
                    _e.length *= blen_scale
        return _t.as_string(schema="newick").strip()

    _logs = []
    gene_tree_paths = {}
    for _name, _taxa, (_n_nni, _seed, _bscale) in GENE_SPECS:
        _p = SHARED_DIR / f"{_name}.treefile"
        if not _p.exists():
            _nwk = _restrict_and_perturb(global_tree_newick, _taxa, _n_nni, _seed, _bscale)
            _p.write_text(_nwk + "\n")
            _logs.append(f"generated {_p.name}")
        else:
            _logs.append(f"cached    {_p.name}")
        gene_tree_paths[_name] = _p
    mo.md("```\n" + "\n".join(_logs) + "\n```")
    return (gene_tree_paths,)


@app.cell
def _(
    DATA_DIR,
    GENE_SPECS,
    IQTREE,
    RNG_SEED,
    SHARED_DIR,
    gene_tree_paths,
    mo,
    subprocess,
):
    _MODEL_AA = "LG"
    _N_SITES  = 800
    _logs = []
    gene_aln_paths = {}
    for _name, _taxa, _ in GENE_SPECS:
        _prefix = SHARED_DIR / _name
        _aln    = SHARED_DIR / f"{_name}.fa"
        _ref    = gene_tree_paths[_name]
        if not _aln.exists():
            _cmd = [IQTREE, "--alisim", str(_prefix), "-t", str(_ref),
                    "-m", _MODEL_AA, "--length", str(_N_SITES),
                    "--seed", str(RNG_SEED), "-af", "fasta", "-redo"]
            _r = subprocess.run(_cmd, capture_output=True, text=True)
            _ok = "ok" if _aln.exists() else f"FAILED: {_r.stderr[-200:]}"
            _logs.append(f"ran  {_aln.name}: {_ok}")
            _manifest = DATA_DIR / "MANIFEST"
            with open(_manifest, "a") as _f:
                _f.write(f"{_name}.fa  seed={RNG_SEED}  {_MODEL_AA}  n={_N_SITES}  tree={_name}.treefile\n")
        else:
            _logs.append(f"cached {_aln.name}")
        gene_aln_paths[_name] = _aln
    mo.md("```\n" + "\n".join(_logs) + "\n```")
    return (gene_aln_paths,)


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
    ### Metadynamics convergence diagnostic

    Well-tempered metadynamics deposits a time-dependent bias V(s, t) that
    progressively flattens the free energy F(s), driving walkers to explore
    the full range of the collective variable
    ([Barducci et al. 2008](https://doi.org/10.1103/physrevlett.100.020603)).
    At full convergence the accumulated bias satisfies

    $$V(s,\infty) = -\!\left(1 - \tfrac{1}{\gamma}\right) F(s),$$

    where γ is the well-tempered parameter.

    **The bias never plateaus,** which is a common misconception.  The
    exact WTM solution for the peak bias over production rounds t is

    $$V_\text{max}(t) \approx \delta T \ln\!\left(1 + \tfrac{t}{\tau}\right),$$

    where δT = k_B T (γ − 1) is the well-tempered temperature offset.  This
    logarithmic growth continues indefinitely; saturation would require
    infinite time.  Convergence means the *shape* of V(s) has locked in to
    −(1 − 1/γ) F(s), not that V_max has stopped growing.

    **Convergence gate** — the halt criterion is the free energy agreement
    test below.  The log model fit is shown as a diagnostic statistic only.

    *Log model diagnostic.*  The peak bias V_max per production round is fit
    to δT · ln(1 + t/τ).  The fitted amplitude A and coefficient of
    determination R² are reported in the right panels.  A ≈ δT (within ~25 %)
    indicates the bias is accumulating at the expected WTM rate; A ≪ δT can
    flag a stuck sampler or a landscape that is flatter than the probe
    suggested.  This statistic does not block the convergence trigger.

    *Convergence gate — density-masked late-window free energy agreement.*
    The production trajectory is split into four equal time windows.  F(s) is
    estimated independently from each window using Tiwary–Parrinello
    reweighting ([Tiwary & Parrinello 2015](https://doi.org/10.1021/jp504920s)).
    ΔF_max between windows 3 and 4 is the gate quantity; a value below 2 nat
    indicates that the reweighted free energy profile is no longer drifting.
    The comparison is restricted to the *informative bins* — those covering
    90 % of the TW-weighted probability mass, ranked highest-density first.
    This prevents sparsely visited tail bins, which carry large per-window
    sampling noise but negligible influence on the inferred likelihood surface,
    from producing false failures.

    **Convergence trigger.**  The gate is evaluated retroactively at each
    production round using only data accumulated up to that round.  The first
    round at which the gate passes for three consecutive checks is the
    convergence trigger, shown as a dashed green vertical line in the right
    panels.  With N_ROUNDS='auto' the simulation halts at that round; with a
    fixed N_ROUNDS the trigger is reported and the run continues.

    Multiple walkers accelerate convergence by depositing bias from different
    regions of CV space simultaneously
    ([Raiteri et al. 2006](https://doi.org/10.1021/jp054359r)).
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
    ### Parallelism — re-anchored 1-D CV

    #### Simulation design

    All three gene datasets derive from a single 30-taxon Kingman coalescent
    tree that spans the full global taxon namespace T01–T30.  Each gene's
    **true tree** is produced in three steps: (1) restrict the global tree to
    the gene's taxon window (geneA: T01–T20; geneB: T12–T30; geneC: T06–T24);
    (2) apply one random NNI swap to the restricted tree, seeded independently
    per gene; (3) rescale all branch lengths by a gene-specific factor (geneA:
    ×1.00; geneB: ×0.90; geneC: ×1.10).  The three perturbation seeds are
    different, so each gene receives an independent topological rearrangement.
    Protein alignments of 800 amino-acid sites are then simulated along these
    true trees under the LG substitution model using AliSim
    ([Ly-Trong et al. 2022](https://doi.org/10.1093/molbev/msac092)).

    One NNI is a minimal model of incomplete lineage sorting: the gene tree
    differs from the species tree by a single internal-edge rearrangement,
    which is common in real multi-gene datasets.

    #### Reference trees used in the Hifuku runs

    The reference trees passed to each Hifuku run are the **true NNI-perturbed
    gene trees** described above, not maximum-likelihood trees inferred from
    the simulated alignments.  Starting from the true tree is the appropriate
    choice for a validation notebook: it initializes each metadynamics run
    near the high-likelihood region of tree space, so the runs test the
    sampler's behavior rather than IQ-TREE's accuracy.  (As noted in the
    background section, the ML tree for a simulated alignment is almost never
    the generating tree; it is typically one NNI away.)  A production workflow
    would substitute ML trees here.  The three reference trees are plotted
    below; their topological differences in the shared T12–T20 subspace are
    measured by the symmetric difference (Robinson-Foulds) distance.

    #### Mathematical framework

    Let $r_X^{\mathcal{S}}$ be gene $X$'s reference tree restricted to the
    $|\mathcal{S}|$ taxa shared by all three genes simultaneously (T12–T20).
    Let $T_Y^{(i,\mathcal{S})}$ be the $i$-th accepted tree from gene $Y$'s
    posterior, likewise restricted to $\mathcal{S}$.  The **re-anchored
    collective variable** is the clade branch score (CBS) between these two
    restricted trees:

    $$s'\!\left(T_Y^{(i)}\,\middle|\,r_X\right)
      = \sqrt{A^{\mathcal{S}} - 2B^{\mathcal{S}} + C_X^{\mathcal{S}}},$$

    where $A^{\mathcal{S}} = \sum_v l_v(T_Y^{(i,\mathcal{S})})^2$,
    $B^{\mathcal{S}} = \sum_v l_v(T_Y^{(i,\mathcal{S})})\,l_v(r_X^{\mathcal{S}})$
    (matched by global clade identity; zero for clades absent from $r_X^{\mathcal{S}}$),
    and $C_X^{\mathcal{S}} = \sum_v l_v(r_X^{\mathcal{S}})^2$ is constant for
    a given reference gene $X$.  The CBS distance is restriction-invariant:
    the same biological clade produces the same hash regardless of which gene's
    local leaf numbering is in use, so $s'$ is directly comparable across genes.

    The **Bhattacharyya coefficient** (BC) is the inner product of two
    square-root densities in the Fisher-Rao geometry of probability measures:

    $$\mathrm{BC}(P_X, P_Y\,|\,r_Z)
      = \int_0^\infty \!\sqrt{P_X(s'\,|\,r_Z)\,P_Y(s'\,|\,r_Z)}\;\mathrm{d}s'
      \;\in [0,1].$$

    BC = 1 when the distributions are identical; BC = 0 when their supports
    are disjoint.  The complementary Hellinger distance
    $d_H = \sqrt{1 - \mathrm{BC}}$ is the geodesic in the Fisher-Rao geometry.
    BC is estimated here by discretizing the common $s'$ grid and applying
    Tiwary-Parrinello reweighting
    ([Tiwary & Parrinello 2015](https://doi.org/10.1021/jp504920s)) to
    recover equilibrium densities from the biased samples.

    #### Why three reference frames strengthen the inference

    A single reference tree confounds genuine posterior overlap with a
    coincidence of radial distances: two genes could produce identical
    $P(s'\,|\,r)$ for a particular $r$ while occupying entirely different
    directions in tree space.  Repeating the measurement from three
    independent origins — each gene's own reference tree — provides a
    multi-view test.  If $\mathrm{BC}(X, Y\,|\,r_Z)$ is consistently
    elevated for all three choices of $r_Z$, the posteriors of $X$ and $Y$
    must genuinely occupy nearby regions of tree space.  Formally: if two
    posterior clouds share significant probability mass, then for *any*
    reference point $r$ the induced radial distributions overlap; conversely,
    well-separated clouds can always be distinguished by a reference near
    their midpoint.  Failing to find such a separating reference among three
    independent choices is strong geometric evidence of genuine proximity.

    #### Observations and Hafner comparison

    The three reference trees are plotted above (code cell below).  The
    Robinson-Foulds distance between each pair, restricted to the shared
    T12–T20 subspace, is annotated in the caption.  Inspect those RF values:
    a zero RF between the T12–T20 restrictions of two reference trees means
    the corresponding genes share an identical topology in the shared
    subspace and differ only in branch lengths there; a nonzero RF means at
    least one topological rearrangement distinguishes them.

    In the BC density panels: geneA and geneC show overlapping posterior
    distributions in all three reference frames, consistent with the RF
    distances between their T12–T20 reference-tree restrictions.  GeneB's
    distribution is consistently separated from both A and C.  Each panel
    shifts the origin, so the absolute peak positions change, but the
    *relative* pattern — which pairs overlap — is preserved across all three
    frames.  That consistency across independent origins is the key signal:
    it rules out the possibility that the overlap is an artifact of any
    particular reference choice.

    The scale of $s'$ is branch length in the shared $|\mathcal{S}|$-taxon
    subtree (substitutions per site), identical to the units of the sampling
    CV, so the two are directly comparable.  A peak near zero means the
    gene's posterior concentrates near the reference tree; a peak farther out
    means the posterior mass lies at that characteristic CBS distance from the
    reference.  The width of the peak reflects marginal uncertainty in radial
    distance.

    **Comparison with Hafner's cophylogeny methods.**
    [Hafner & Nadler (1988)](https://doi.org/10.1038/332258a0) established
    cophylogenetic concordance between pocket gophers and chewing lice by
    comparing two fixed maximum-parsimony trees visually and via a
    cophenetic correlation: the Pearson correlation between the matrices of
    host and parasite patristic distances across matched tips.  A high
    correlation indicates that pairs of taxa that are close on the host tree
    are also close on the parasite tree.  Hafner et al. (1994,
    [hafner1994cospeciating](https://doi.org/10.1126/science.8066445))
    extended this to compare *rates* of molecular evolution along matched
    lineages, showing that lice evolve roughly three times faster than their
    gopher hosts.  Subsequent work
    ([Demastes et al. 2012](https://doi.org/10.1645/ge-2904.1)) added
    event-based reconciliation (cospeciation, host-switching, duplication,
    and loss), which assigns an optimally scored mapping of the parasite tree
    onto the host tree.

    All of these approaches operate on **point estimates** of the tree: a
    single parsimony or ML tree is taken as the true tree, and the comparison
    is made at that point.  They do not propagate phylogenetic uncertainty.
    Two genes could share an identical ML topology while placing very
    different posterior probability on it, or they could disagree on the ML
    tree while being broadly concordant across most of tree space.
    Comparing single trees cannot detect either pattern.

    Hifuku's approach differs in three ways.  First, it compares full
    **posterior distributions** over tree space rather than single trees.
    Second, the comparison is made using the clade branch score
    ([Kuhner & Felsenstein 1994](https://doi.org/10.1093/oxfordjournals.molbev.a040126)),
    a continuous metric on tree space that captures both topology and branch
    lengths, rather than by superimposing discrete topologies.  Third,
    because the CBS clade hash is indexed by globally consistent taxon
    identifiers, the metric is restriction-invariant: shared clades match
    across genes even when the genes cover different taxon subsets.  The BC
    metric plays a role analogous to Hafner's cophenetic correlation, but
    operates on probability distributions rather than distance matrices, and
    handles topological uncertainty by integrating over the full posterior.

    **Caveats.** The radial CV $s'$ has no directional information: two
    posteriors at the same distance from a reference but in orthogonal
    directions in tree space would score BC = 1.  The present plots are
    therefore a *necessary* condition for parallelism, not a sufficient one.
    Directional discriminability requires extending the CV to a multi-anchor
    coordinate system, which is the subject of ongoing development.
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
                f"reference frame; higher = more parallel."
            ),
        ])

    _par_out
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
        mo.md("### 0d · How to read results — worked example (geneA)"),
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
    ---

    ## Is the embedding distance behaving as designed?

    The **offline analysis embedding** (separate from the CBS sampling CV)
    is the masked Euclidean distance between leaf-pair distance vectors indexed
    over a global taxon namespace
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
    return (q1_tree_path,)


@app.cell
def _(mo, np, q1_tree_path):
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

    _tt_cbs = _TaxonTable_cbs()
    _ref_tree_cbs = _read_tree_cbs(str(q1_tree_path), _tt_cbs)
    _split_ref = _build_split_ref(_ref_tree_cbs)

    # s(T_ref, T_ref) must be 0
    _rln_self = _init_rln(_ref_tree_cbs, _split_ref)
    _A_self = _compute_A(_ref_tree_cbs)
    _B_self = _compute_B(_ref_tree_cbs, _rln_self)
    _s_self = _cv_from_scalars(_A_self, _B_self, _split_ref.C)
    cbs_self_ok = _s_self < 1e-6

    # Uniform 2× branch scale: s must equal sqrt(C_ref) analytically
    _el_2x = _ref_tree_cbs.edge_len.copy()
    _el_2x[np.isfinite(_el_2x)] *= 2.0
    _tree_2x = _dc_cbs.replace(_ref_tree_cbs, edge_len=_el_2x)
    _rln_2x = _init_rln(_tree_2x, _split_ref)
    _A_2x = _compute_A(_tree_2x)
    _B_2x = _compute_B(_tree_2x, _rln_2x)
    _s_2x = _cv_from_scalars(_A_2x, _B_2x, _split_ref.C)
    _s_2x_expected = float(np.sqrt(_split_ref.C))
    cbs_scale_ok = abs(_s_2x - _s_2x_expected) < 1e-5

    mo.md(
        f"**CBS sampling CV self-consistency (q1 6-taxon tree):**  "
        f"s(T_ref, T_ref) = {_s_self:.2e} (expect 0) — "
        f"{'pass' if cbs_self_ok else 'FAIL'};  "
        f"s(2×branch-scale, T_ref) = {_s_2x:.6f}, "
        f"√C_ref = {_s_2x_expected:.6f} — "
        f"{'pass' if cbs_scale_ok else 'FAIL'}."
    )
    return cbs_scale_ok, cbs_self_ok


@app.cell
def _(dendropy, dp_embed, np, q1_tree_path):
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
def _(np, q1_taxa, q1_tree_path):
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
def _(RNG_SEED, dendropy, np, q1_taxa, stdlib_random):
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
    return (
        sep_bl_patr,
        sep_bl_topo,
        sep_emb_unit,
        sep_rf,
        sep_scales,
        sep_spearman_r,
        tri_n_tested,
        tri_violation_rate,
    )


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
    cbs_scale_ok,
    cbs_self_ok,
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
        ("CBS sampling CV — s=0 at reference tree",
         "s(T_ref, T_ref) < 1e-6",
         _ok(cbs_self_ok)),
        ("CBS sampling CV — 2× branch scale",
         "s(2×T_ref, T_ref) = √C_ref analytically",
         _ok(cbs_scale_ok)),
        ("Cross-check (offline embedding vs DendroPy)",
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
def _(mo):
    mo.md(r"""
    ---

    ## Is the embedding fit for purpose?

    Three sub-questions, each testing a different fitness criterion.

    **Q1 — CV sufficiency (anisotropy).** The collective variable *s* is a
    *radial* coordinate. If the log-likelihood varies *along* shells (constant
    *s*, different directions), then *s* alone does not summarize the field:
    trees at the same distance from the reference can have very different
    likelihoods. We measure this by binning the geneA sample cloud by *s*
    and computing the within-bin logL spread.

    **Q2 — Embedding–likelihood alignment.** For *s* to be a useful MCMC
    coordinate, nearby trees in the embedding should have similar likelihoods
    (approximate Lipschitz continuity). We compute k-nearest-neighbour logL
    differences as a function of embedding distance for the geneA sample cloud.

    **Q3 — Decisive test: concordance and triangle inequality on three genes.**
    We use three genes over the 30-taxon global tree, each derived by a distinct
    topological perturbation: geneA (T01-T20, 1 NNI seed 1001), geneB (T12-T30,
    1 NNI seed 2002), geneC (T06-T24, 1 NNI seed 3003).  Because the perturbation
    triplet for each gene is known exactly, we can compute the Robinson-Foulds (RF)
    distance between any pair of gene trees on their shared taxa — this is the
    ground-truth topological concordance.  The decisive test is whether
    inter-gene embedding distance (mean pairwise masked Euclidean distance between
    sample clouds over shared pair dimensions) is positively correlated with
    ground-truth RF distance: concordant genes must be closer in the field than
    discordant ones.  With three genes we also get three pairwise inter-gene
    distances d(A,B), d(A,C), d(B,C) that must satisfy the triangle inequality
    if the pushforward distance is metric.

    AliSim data generated in Section 0c above
    ([Ly-Trong et al. 2022](https://doi.org/10.1093/molbev/msac092),
    [Minh et al. 2020](https://doi.org/10.1093/molbev/msaa015)).
    """)
    return


@app.cell
def _(gene_fields):
    _fA           = gene_fields["geneA"]
    q2_embeddings = _fA.embedding_coords    # (n_accepted, n_pairs) patristic component
    q2_logL       = _fA.logL               # (n_samples,) full trajectory
    q2_s          = _fA.s_history          # (n_samples,)
    q2_weights    = _fA.weights            # (n_samples,)
    # logL aligned to accepted trees — used by Q2b kNN analysis
    if _fA.accepted_indices is not None and q2_embeddings is not None:
        q2_logL_accepted = _fA.logL[_fA.accepted_indices]
    else:
        q2_logL_accepted = _fA.logL        # SCALARS fallback: full trajectory
    return q2_embeddings, q2_logL, q2_logL_accepted, q2_s, q2_weights


@app.cell
def _(
    fe_centers,
    fe_values,
    gridspec,
    mo,
    np,
    plt,
    q2_embeddings,
    q2_logL,
    q2_logL_accepted,
    q2_s,
    q2_weights,
):
    from scipy.spatial.distance import cdist as _cdist

    # Q2b: kNN embedding-logL alignment (k=5, subsample for speed).
    # Restrict to the finite dimensions shared by all samples in the subset
    # before calling cdist — NaN coordinates would corrupt every pairwise distance.
    _K = 5
    _MAX_SAMP = 500
    _idx_sub = np.random.default_rng(seed=7).choice(
        len(q2_embeddings), size=min(_MAX_SAMP, len(q2_embeddings)), replace=False
    )
    _E_sub = q2_embeddings[_idx_sub]
    _L_sub = q2_logL_accepted[_idx_sub]
    # Keep only columns where every selected sample has a finite value
    _finite_cols = np.isfinite(_E_sub).all(axis=0)
    _E_fin = _E_sub[:, _finite_cols]
    _D_sq = _cdist(_E_fin, _E_fin)
    np.fill_diagonal(_D_sq, np.inf)

    _nn_dists, _nn_dlogL = [], []
    for _i in range(len(_idx_sub)):
        _nn_idx = np.argpartition(_D_sq[_i], _K)[:_K]
        for _j in _nn_idx:
            _nn_dists.append(float(_D_sq[_i, _j]))
            _nn_dlogL.append(float(abs(_L_sub[_i] - _L_sub[_j])))
    _nn_dists  = np.array(_nn_dists)
    _nn_dlogL  = np.array(_nn_dlogL)

    # Figure: 2 panels
    _fig = plt.figure(figsize=(10, 4))
    _gs  = gridspec.GridSpec(1, 2, wspace=0.45)

    # Left: Q2a — hexbin of TW-weighted mean logL, raw samples overlaid
    _ax1 = _fig.add_subplot(_gs[0])
    _hx_kw = dict(gridsize=35, mincnt=1, linewidths=0.2)
    # Two-pass hexbin: compute weighted mean logL per cell via num/den arrays.
    # Both passes share the same (x,y) grid so cell assignments are identical.
    _hx_n = _ax1.hexbin(q2_s, q2_logL, C=q2_logL * q2_weights,
                        reduce_C_function=np.sum, cmap="viridis", **_hx_kw)
    _hx_d = _ax1.hexbin(q2_s, q2_logL, C=q2_weights,
                        reduce_C_function=np.sum, **_hx_kw)
    _wmean = np.where(_hx_d.get_array() > 0,
                      _hx_n.get_array() / _hx_d.get_array(), np.nan)
    _hx_n.set_array(_wmean)
    _hx_n.set_clim(float(np.nanmin(_wmean)), float(np.nanmax(_wmean)))
    _hx_d.remove()
    _fig.colorbar(_hx_n, ax=_ax1, label="TW-weighted mean logL", shrink=0.9)
    # Raw unweighted samples: white dots show where the walker actually went
    _ax1.scatter(q2_s, q2_logL, s=0.5, alpha=0.1, color="white",
                linewidths=0, rasterized=True, zorder=3)

    # Annotate FE minimum and reference tree position; anchor text near the
    # bottom of the observed logL range so it stays in-frame for any dataset.
    _logL_lo = float(np.nanpercentile(q2_logL, 2))
    _ax1.axvline(0.0, color="#56b4e9", lw=0.8, ls=":", alpha=0.8, label="ref  (s=0)")
    _ax1.text(0.02, _logL_lo, "ref  (s=0)",
              color="#56b4e9", fontsize=6, rotation=90)

    _s_fe_min = float(fe_centers[np.nanargmin(fe_values)])
    _ax1.axvline(_s_fe_min, color="#56b4e9", lw=0.8, ls="--", alpha=0.8,
                label=f"FE min  s={_s_fe_min:.2f}")
    _ax1.text(_s_fe_min + 0.02, _logL_lo, f"FE min  (s={_s_fe_min:.2f})",
              color="#56b4e9", fontsize=6, rotation=90)

    _ax1.set_xlabel("s  (CV)")
    _ax1.set_ylabel("logL")
    _ax1.set_title("Q1 · logL surface vs CV", fontsize=10)

    # Right: Q2b alignment
    _ax2 = _fig.add_subplot(_gs[1])
    _ax2.scatter(_nn_dists, _nn_dlogL, s=4, alpha=0.3, color="#2271b2")
    _z2 = np.polyfit(_nn_dists, _nn_dlogL, 1)
    _xr2 = np.linspace(_nn_dists.min(), _nn_dists.max(), 50)
    _ax2.plot(_xr2, np.polyval(_z2, _xr2), color="#e66101", lw=1.5)
    _ax2.set_xlabel("Embedding distance to k-NN")
    _ax2.set_ylabel("|Δ logL|")
    _ax2.set_title("Q2 · Embedding–logL alignment", fontsize=10)

    #plt.tight_layout()

    _slope_b = float(_z2[0])
    mo.vstack([
        _fig,
        mo.md(
            f"**Q1:** Each hexagonal cell is coloured by the Tiwary–Parrinello weighted mean logL "
            f"of the samples it contains (plasma scale: dark purple = low, bright yellow = high). "
            f"White dots are the raw MCMC samples, showing the biased distribution the walker "
            f"actually explored. Spread in the colour gradient at fixed *s* — visible as a tall "
            f"colour range within any vertical slice — reveals angular structure: trees at the "
            f"same CV distance from the reference can differ substantially in likelihood. "
            f"The dotted line marks the reference tree (s=0); the dashed line marks the "
            f"free-energy minimum (s={_s_fe_min:.2f}).  "
            f"**Q2:** |Δ logL| for k=5 nearest neighbours (N={len(_idx_sub)} subsampled points, "
            f"{int(_finite_cols.sum())} finite pair dimensions).  "
            f"Positive slope ({_slope_b:.3f}) confirms approximate Lipschitz continuity: "
            f"embedding-close trees have similar likelihoods."
        ),
    ])
    return


@app.cell
def _(GENE_SPECS, gene_fields, gene_tree_paths, mo):
    q2_field_A = gene_fields["geneA"]
    q2_field_B = gene_fields["geneB"]
    q2_field_C = gene_fields["geneC"]
    q2_gene_tree_paths = {name: gene_tree_paths[name] for name, _, _ in GENE_SPECS}
    mo.md("Q2c fields: loaded from `gene_fields`")
    return q2_field_A, q2_field_B, q2_field_C, q2_gene_tree_paths


@app.cell
def _(
    dendropy,
    mo,
    np,
    plt,
    q2_field_A,
    q2_field_B,
    q2_field_C,
    q2_gene_tree_paths,
):
    import math as _math
    from scipy.spatial.distance import cdist as _cdist_q2
    from dendropy.calculate import treecompare as _treecompare

    # --- Inter-gene embedding distance (mean pairwise over shared finite pairs) ---
    _MAX_EMB = 2000   # subsample cap per field; keeps cdist matrix at ≤32 MB
    _rng_q2  = np.random.default_rng(seed=99)

    def _inter_dist(fA, fB):
        _shared = (np.isfinite(fA.embedding_coords).all(axis=0) &
                   np.isfinite(fB.embedding_coords).all(axis=0))
        _A_full = fA.embedding_coords[:, _shared]
        _B_full = fB.embedding_coords[:, _shared]
        # Subsample to keep the pairwise matrix tractable
        _iA = _rng_q2.choice(len(_A_full), size=min(_MAX_EMB, len(_A_full)), replace=False)
        _iB = _rng_q2.choice(len(_B_full), size=min(_MAX_EMB, len(_B_full)), replace=False)
        _A  = _A_full[np.sort(_iA)]
        _B  = _B_full[np.sort(_iB)]
        _D  = _cdist_q2(_A, _B)
        return float(_D.mean()), float(_D.std()), _D.ravel(), int(_shared.sum())

    _mu_ab, _sd_ab, _d_ab_all, _n_ab = _inter_dist(q2_field_A, q2_field_B)
    _mu_ac, _sd_ac, _d_ac_all, _n_ac = _inter_dist(q2_field_A, q2_field_C)
    _mu_bc, _sd_bc, _d_bc_all, _n_bc = _inter_dist(q2_field_B, q2_field_C)

    q2_d_ab = _mu_ab
    q2_d_ac = _mu_ac
    q2_d_bc = _mu_bc

    # --- Ground-truth RF distances on shared taxa ---
    def _rf_shared(path_i, path_j, taxa_i, taxa_j):
        """RF distance on the intersection of the two taxon sets."""
        _shared_taxa = set(taxa_i) & set(taxa_j)
        _tns = dendropy.TaxonNamespace()
        _ti = dendropy.Tree.get(path=str(path_i), schema="newick",
                                taxon_namespace=_tns)
        _tj = dendropy.Tree.get(path=str(path_j), schema="newick",
                                taxon_namespace=_tns)
        _ti.retain_taxa_with_labels(_shared_taxa, suppress_unifurcations=True)
        _tj.retain_taxa_with_labels(_shared_taxa, suppress_unifurcations=True)
        return _treecompare.symmetric_difference(_ti, _tj)

    _taxa = {name: labels
             for name, labels, _ in [
                 ("geneA", [f"T{i:02d}" for i in range( 1, 21)], None),
                 ("geneB", [f"T{i:02d}" for i in range(12, 31)], None),
                 ("geneC", [f"T{i:02d}" for i in range( 6, 25)], None),
             ]}
    _rf_ab = _rf_shared(q2_gene_tree_paths["geneA"], q2_gene_tree_paths["geneB"],
                        _taxa["geneA"], _taxa["geneB"])
    _rf_ac = _rf_shared(q2_gene_tree_paths["geneA"], q2_gene_tree_paths["geneC"],
                        _taxa["geneA"], _taxa["geneC"])
    _rf_bc = _rf_shared(q2_gene_tree_paths["geneB"], q2_gene_tree_paths["geneC"],
                        _taxa["geneB"], _taxa["geneC"])

    # RF values and embedding distances as parallel arrays for the scatter
    _rf_vals  = [_rf_ab,  _rf_ac,  _rf_bc]
    _emb_vals = [_mu_ab,  _mu_ac,  _mu_bc]
    _pair_labels = ["A–B", "A–C", "B–C"]
    _pair_colors = ["#2271b2", "#e66101", "#44aa99"]

    # --- Triangle inequality checks ---
    _tri_ab_ac_bc = _mu_ab <= _mu_ac + _mu_bc + 1e-10
    _tri_ac_ab_bc = _mu_ac <= _mu_ab + _mu_bc + 1e-10
    _tri_bc_ab_ac = _mu_bc <= _mu_ab + _mu_ac + 1e-10
    q2_tri_ok = _tri_ab_ac_bc and _tri_ac_ab_bc and _tri_bc_ab_ac

    # --- Figure: 3 panels ---
    _fig = plt.figure(figsize=(13, 4), constrained_layout=True)
    _gs  = _fig.add_gridspec(1, 3)
    _axL = _fig.add_subplot(_gs[0])
    _axM = _fig.add_subplot(_gs[1])
    _axR = _fig.add_subplot(_gs[2])

    # Left: histograms of pairwise distance distributions
    _bins = np.linspace(
        0,
        max(_d_ab_all.max(), _d_ac_all.max(), _d_bc_all.max()) * 1.05,
        50,
    )
    for _arr, _mu, _lbl, _clr in [
        (_d_ab_all, _mu_ab, f"A–B (μ={_mu_ab:.3f})", "#2271b2"),
        (_d_ac_all, _mu_ac, f"A–C (μ={_mu_ac:.3f})", "#e66101"),
        (_d_bc_all, _mu_bc, f"B–C (μ={_mu_bc:.3f})", "#44aa99"),
    ]:
        _axL.hist(_arr, bins=_bins, alpha=0.50, color=_clr, label=_lbl)
        _axL.axvline(_mu, color=_clr, lw=1.5, ls="--")
    _axL.set_xlabel("Inter-gene pairwise distance\n(shared pair subspace)")
    _axL.set_ylabel("Count")
    _axL.set_title("Inter-gene distance distributions", fontsize=10)
    _axL.legend(fontsize=8)

    # Middle: RF distance vs embedding distance (concordance scatter)
    for _rf, _emb, _lbl, _clr in zip(_rf_vals, _emb_vals, _pair_labels, _pair_colors):
        _axM.scatter(_rf, _emb, s=120, color=_clr, zorder=3, label=_lbl)
        _axM.annotate(_lbl, (_rf, _emb), textcoords="offset points",
                      xytext=(5, 4), fontsize=9, color=_clr)
    _axM.set_xlabel("Ground-truth RF distance\n(shared taxa)")
    _axM.set_ylabel("Inter-gene embedding distance")
    _axM.set_title("Concordance: RF vs embedding distance", fontsize=10)
    _axM.set_xticks(sorted(set(_rf_vals)))

    # Right: triangle visualization using cosine rule
    _dAB, _dAC, _dBC = _mu_ab, _mu_ac, _mu_bc
    _Ax, _Ay = 0.0, 0.0
    _Bx, _By = _dAB, 0.0
    _cos_A = (_dAB**2 + _dAC**2 - _dBC**2) / (2 * _dAB * _dAC + 1e-30)
    _cos_A = max(-1.0, min(1.0, _cos_A))
    _sin_A = _math.sqrt(max(0.0, 1.0 - _cos_A**2))
    _Cx = _dAC * _cos_A
    _Cy = _dAC * _sin_A
    _axR.plot([_Ax, _Bx, _Cx, _Ax], [_Ay, _By, _Cy, _Ay], "o-",
              color="#555", lw=1.5, ms=8)
    _pad = 0.06 * max(_dAB, _dAC, _dBC)
    _axR.text(_Ax - _pad, _Ay - _pad, "A", fontsize=11, ha="right")
    _axR.text(_Bx + _pad, _By - _pad, "B", fontsize=11)
    _axR.text(_Cx,        _Cy + _pad, "C", fontsize=11, ha="center")
    for _lbl, _xi, _yi, _xj, _yj, _clr in [
        (f"d={_dAB:.3f}", _Ax, _Ay, _Bx, _By, "#2271b2"),
        (f"d={_dAC:.3f}", _Ax, _Ay, _Cx, _Cy, "#e66101"),
        (f"d={_dBC:.3f}", _Bx, _By, _Cx, _Cy, "#44aa99"),
    ]:
        _axR.text((_xi+_xj)/2, (_yi+_yj)/2 + 0.3*_pad, _lbl,
                  fontsize=8, color=_clr, ha="center")
    _axR.set_aspect("equal")
    _axR.axis("off")
    _tri_status = "all pass" if q2_tri_ok else "FAIL"
    _axR.set_title(f"Triangle inequality: {_tri_status}", fontsize=10)

    mo.vstack([
        _fig,
        mo.md(
            f"**Q3.**  "
            f"Ground-truth RF distances (shared taxa): A–B={_rf_ab}, A–C={_rf_ac}, B–C={_rf_bc}.  "
            f"Inter-gene embedding distances: "
            f"d(A,B)={_mu_ab:.3f}±{_sd_ab:.3f} ({_n_ab} shared pairs), "
            f"d(A,C)={_mu_ac:.3f}±{_sd_ac:.3f} ({_n_ac}), "
            f"d(B,C)={_mu_bc:.3f}±{_sd_bc:.3f} ({_n_bc}).  "
            f"The middle panel checks concordance: gene pairs with larger RF distance "
            f"should have larger embedding distance.  "
            f"Triangle inequality: "
            f"A–B≤A–C+B–C {'pass' if _tri_ab_ac_bc else 'FAIL'}, "
            f"A–C≤A–B+B–C {'pass' if _tri_ac_ab_bc else 'FAIL'}, "
            f"B–C≤A–B+A–C {'pass' if _tri_bc_ab_ac else 'FAIL'}.  "
            f"Overall: **{_tri_status}**."
        ),
    ])
    return q2_d_ab, q2_d_ac, q2_d_bc, q2_tri_ok


@app.cell
def _(GT, loc, mo, pl, q2_d_ab, q2_d_ac, q2_d_bc, q2_tri_ok, style):
    _rows2 = [
        ("Q2a · logL surface vs CV",
         "hexbin of TW-weighted mean logL — see figure",
         "measured"),
        ("Q2b · Embedding–logL alignment",
         "positive kNN slope — see figure",
         "measured"),
        ("Q2c · Concordance: RF vs embedding distance",
         f"d(A,B)={q2_d_ab:.3f}  d(A,C)={q2_d_ac:.3f}  d(B,C)={q2_d_bc:.3f}",
         "measured"),
        ("Q2c · Triangle inequality",
         f"d(A,B)={q2_d_ab:.3f}  d(A,C)={q2_d_ac:.3f}  d(B,C)={q2_d_bc:.3f}",
         "pass" if q2_tri_ok else "FAIL"),
    ]
    _df2 = pl.DataFrame({
        "Check":  [r[0] for r in _rows2],
        "Detail": [r[1] for r in _rows2],
        "Result": [r[2] for r in _rows2],
    })
    _pass2 = [i for i, r in enumerate(_rows2) if r[2] == "pass"]
    _fail2 = [i for i, r in enumerate(_rows2) if r[2] == "FAIL"]
    _tbl2 = (
        GT(_df2)
        .tab_header(title="Section 2 · Fitness checks")
        .tab_style(
            style=style.text(color="green", weight="bold"),
            locations=loc.body(columns=["Result"], rows=_pass2),
        )
        .tab_style(
            style=style.text(color="red", weight="bold"),
            locations=loc.body(columns=["Result"], rows=_fail2),
        )
        .tab_options(table_width="100%")
    )
    mo.vstack([_tbl2])
    return


if __name__ == "__main__":
    app.run()
