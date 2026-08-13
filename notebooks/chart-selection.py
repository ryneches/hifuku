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

    return (mo,)


if __name__ == "__main__":
    app.run()
