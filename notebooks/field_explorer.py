import marimo

__generated_with = "0.22.5"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    return gridspec, mo, np, plt


@app.cell
def _():
    from hifuku.field import load_field

    field_path = 'datasets/protein/prot.h5'

    field = load_field(field_path)
    return (field,)


@app.cell
def _(field, mo):
    accept_rate = field.accepted.mean() * 100
    mo.md(f"""
    **{field.alignment_path}**

    | | |
    |---|---|
    | Walkers | {field.n_walkers} |
    | Steps | {field.n_steps} |
    | Samples | {field.n_samples} |
    | Seed | {field.seed} |
    | Taxa (global) | {field.n_global} |
    | Taxa (alignment) | {len(field.alignment_labels)} |
    | Acceptance rate | {accept_rate:.1f}% |
    | Reference tree | `{field.ref_tree_path}` |
    """)
    return


@app.cell
def _(field, gridspec, np, plt):
    fig = plt.figure(figsize=(9, 7))
    gs = gridspec.GridSpec(2, 1, height_ratios=[2, 1.2], hspace=0.38)

    # --- F(s) profile ---
    ax_fe = fig.add_subplot(gs[0])
    mask = np.isfinite(field.fe_values)
    ax_fe.plot(field.fe_centers[mask], field.fe_values[mask], lw=2, color="#2271b2")
    ax_fe.fill_between(
        field.fe_centers[mask], field.fe_values[mask],
        alpha=0.15, color="#2271b2",
    )
    ax_fe.set_xlabel("s  (distance from reference tree)")
    ax_fe.set_ylabel("F(s)  [kT units]")
    ax_fe.set_title("Free-energy profile")
    ax_fe.axvline(0, color="gray", lw=0.8, ls="--")
    ax_fe.set_xlim(left=0)
    ax_fe.set_ylim(bottom=0)

    # --- Walker trajectories ---
    ax_traj = fig.add_subplot(gs[1])
    steps_per_walker = field.n_steps
    colors = plt.cm.tab10.colors
    for w in range(field.n_walkers):
        sl = slice(w * steps_per_walker, (w + 1) * steps_per_walker)
        ax_traj.plot(
            np.arange(steps_per_walker),
            field.s_history[sl],
            lw=0.8, alpha=0.8,
            color=colors[w % len(colors)],
            label=f"walker {w}",
        )
    ax_traj.set_xlabel("Step")
    ax_traj.set_ylabel("s")
    ax_traj.set_title("Walker trajectories")
    if field.n_walkers <= 8:
        ax_traj.legend(fontsize=8, loc="upper right")

    plt.gcf()
    return


if __name__ == "__main__":
    app.run()
