import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from pathlib import Path
    return Path, gridspec, mo, np, plt


@app.cell
def _(Path):
    DATASET_ROOT = Path("datasets/phylome205")
    return (DATASET_ROOT,)


@app.cell
def _(mo):
    walkers = mo.ui.slider(1, 8, value=4, label="Walkers")
    steps = mo.ui.slider(100, 2000, value=500, step=100, label="Steps")
    seed = mo.ui.number(value=42, label="Seed")
    mo.hstack([walkers, steps, seed], justify="start", gap=2)
    return seed, steps, walkers


@app.cell
def _(DATASET_ROOT):
    genes = []
    for _cat_dir in sorted(DATASET_ROOT.iterdir()):
        if not _cat_dir.is_dir() or _cat_dir.name.startswith("."):
            continue
        for _gene_dir in sorted(_cat_dir.iterdir()):
            if not _gene_dir.is_dir():
                continue
            _aln = _gene_dir / "alignment.fasta"
            _tree = _gene_dir / "tree.treefile"
            if _aln.exists() and _tree.exists():
                genes.append({
                    "category": _cat_dir.name,
                    "gene_id":  _gene_dir.name,
                    "alignment": _aln,
                    "tree":      _tree,
                    "field":     _gene_dir / "field.h5",
                })
    genes
    return (genes,)


@app.cell
def _(mo):
    run_btn = mo.ui.run_button(label="Run / load all fields")
    recompute = mo.ui.checkbox(label="Force recompute existing fields")
    mo.vstack([run_btn, recompute])
    return recompute, run_btn


@app.cell
def _(genes, mo, recompute, run_btn, seed, steps, walkers):
    from hifuku.field import load_field, run_field, save_field
    from hifuku.substitution import lg

    mo.stop(not run_btn.value, mo.md("Press **Run / load all fields** to start."))

    _model = lg()
    fields = {}
    for _g in genes:
        _key = (_g["category"], _g["gene_id"])
        if _g["field"].exists() and not recompute.value:
            fields[_key] = load_field(str(_g["field"]))
        else:
            _f = run_field(
                str(_g["alignment"]),
                str(_g["tree"]),
                _model,
                n_walkers=walkers.value,
                n_steps=steps.value,
                seed=seed.value,
            )
            save_field(_f, str(_g["field"]))
            fields[_key] = _f
    fields
    return (fields,)


@app.cell
def _(fields, mo):
    mo.stop(not fields)
    _rows = [
        "| Category | Gene | Taxa | Acceptance | F_max | s at F_max |",
        "|---|---|---|---|---|---|",
    ]
    for (_cat, _gid), _f in sorted(fields.items()):
        import numpy as _np
        _acc = _f.accepted.mean() * 100
        _finite = _np.isfinite(_f.fe_values)
        if _finite.any():
            _fmax = float(_f.fe_values[_finite].max())
            _s_peak = float(_f.fe_centers[_finite][_f.fe_values[_finite].argmax()])
        else:
            _fmax = float("nan")
            _s_peak = float("nan")
        _rows.append(
            f"| {_cat} | `{_gid}` | {_f.n_global} "
            f"| {_acc:.1f}% | {_fmax:.2f} | {_s_peak:.2f} |"
        )
    mo.md("\n".join(_rows))
    return


@app.cell
def _(fields, gridspec, mo, np, plt):
    mo.stop(not fields)

    _CATEGORY_LABELS = {
        "carbohydrate_metabolism": "Carbohydrate metabolism",
        "filamentous_growth":      "Filamentous growth",
        "translation":             "Translation",
        "transmembrane_transport": "Transmembrane transport",
    }
    _cats = list(_CATEGORY_LABELS.keys())
    _colors = plt.cm.tab10.colors

    _fig = plt.figure(figsize=(11, 8))
    _gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.32)

    for _i, _cat in enumerate(_cats):
        _ax = _fig.add_subplot(_gs[_i // 2, _i % 2])
        _gene_keys = sorted(k for k in fields if k[0] == _cat)
        for _j, _key in enumerate(_gene_keys):
            _f = fields[_key]
            _mask = np.isfinite(_f.fe_values)
            _ax.plot(
                _f.fe_centers[_mask],
                _f.fe_values[_mask],
                lw=1.8,
                color=_colors[_j],
                label=_key[1],
            )
            _ax.fill_between(
                _f.fe_centers[_mask],
                _f.fe_values[_mask],
                alpha=0.08,
                color=_colors[_j],
            )
        _ax.set_title(_CATEGORY_LABELS[_cat], fontsize=10)
        _ax.set_xlabel("s  (distance from reference tree)", fontsize=8)
        _ax.set_ylabel("F(s)  [kT units]", fontsize=8)
        _ax.set_xlim(left=0)
        _ax.set_ylim(bottom=0)
        _ax.axvline(0, color="gray", lw=0.7, ls="--")
        _ax.legend(fontsize=6, loc="upper right")

    _fig.suptitle("Phylome 205 - F(s) profiles by functional category", fontsize=12)
    plt.gcf()
    return


@app.cell
def _(fields, mo, np, plt):
    mo.stop(not fields)

    _cats_order = [
        "carbohydrate_metabolism",
        "filamentous_growth",
        "translation",
        "transmembrane_transport",
    ]
    _cat_labels = {
        "carbohydrate_metabolism": "Carb. metab.",
        "filamentous_growth":      "Fil. growth",
        "translation":             "Translation",
        "transmembrane_transport": "Trans. transport",
    }
    _colors = plt.cm.tab10.colors

    _keys = sorted(fields.keys(), key=lambda k: (_cats_order.index(k[0]), k[1]))
    _labels = [f"{_cat_labels[k[0]]}\n{k[1]}" for k in _keys]
    _acc = [fields[k].accepted.mean() * 100 for k in _keys]
    _bar_colors = [_colors[_cats_order.index(k[0])] for k in _keys]

    _fig2, _ax2 = plt.subplots(figsize=(11, 3.2))
    _x = np.arange(len(_keys))
    _bars = _ax2.bar(_x, _acc, color=_bar_colors, alpha=0.85, width=0.65)
    _ax2.axhline(23.0, color="gray", lw=0.8, ls="--", label="23% (1-D expected)")
    _ax2.set_xticks(_x)
    _ax2.set_xticklabels(_labels, fontsize=6.5)
    _ax2.set_ylabel("Acceptance rate (%)")
    _ax2.set_title("Walker acceptance rates across Phylome 205 genes")
    _ax2.set_ylim(0, 60)
    _ax2.legend(fontsize=8)

    plt.gcf()
    return


if __name__ == "__main__":
    app.run()
