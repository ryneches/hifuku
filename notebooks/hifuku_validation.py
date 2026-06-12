import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


# ---------------------------------------------------------------------------
# Imports and config
# ---------------------------------------------------------------------------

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
    return (
        GT, Path, dendropy, gridspec, h5py, loc, math, np, pl,
        plt, stdlib_random, style, subprocess,
    )


@app.cell
def _(Path):
    PROT_H5  = Path("datasets/protein/prot.h5")
    DATA_DIR = Path("notebooks/data")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST = DATA_DIR / "MANIFEST"
    IQTREE   = "iqtree"
    RNG_SEED = 42
    return DATA_DIR, IQTREE, MANIFEST, PROT_H5, RNG_SEED


# ---------------------------------------------------------------------------
# Section 0 — Background
# ---------------------------------------------------------------------------

@app.cell
def _(mo):
    mo.md(
        r"""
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
        """
    )
    return


@app.cell
def _(mo):
    mo.md(
        r"""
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
        """
    )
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
        acc_rate, aln_name, accepted, embeddings, fe_centers, fe_f_ref,
        fe_s_min, fe_values, logL_hist, n_global, n_steps, n_walkers,
        s_history, seed_h5, tree_name, weights,
    )


@app.cell
def _(GT, acc_rate, aln_name, fe_f_ref, fe_s_min, mo,
       n_global, n_steps, n_walkers, pl, seed_h5, tree_name):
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
def _(acc_rate, fe_centers, fe_f_ref, fe_s_min, fe_values,
       gridspec, mo, np, n_steps, n_walkers, plt, s_history):
    _fig = plt.figure(figsize=(8, 5))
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


if __name__ == "__main__":
    app.run()
