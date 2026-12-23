"""Extent of each gene's elites on its quartet chart, and per-gene move steps.

For each NCLDV chart: place every elite of every gene on the chart, and apply
the walk moves to three elites per gene, recording the gene.  Reuses the chart
and move code of move_steps.py.
"""
import json, time
from runs import HERE, new_run
SRC = open(HERE / "move_steps.py").read().split("\nout = {")[0]
exec(SRC)

OUT = new_run("elite_extent") / "elite_extent.json"
out = {"charts": []}
survey, pts = ev.load_cloud()
tt0 = survey.taxon_table
index = survey.index()
for c, ch in enumerate(survey.charts):
    t0 = time.time()
    anchors = [survey.alignment(lbl).nj_tree for lbl in ch.anchors]
    for a in anchors:
        _set_global_leaf_indices(a, tt0)
    genes = sorted(set(index.filter(index["chart"] == c)["gene"].to_list()))
    by_gene = {g: [p.tree for p in pts if p.gene == g] for g in genes}
    taxa = ev.common_taxa(anchors + [t for g in genes for t in by_gene[g]])
    chart = Chart(anchors, sample_quartets(taxa, N_SAMPLE))
    rec = {"label": "/".join(ch.anchors), "anchor_d2": chart.d2.tolist(), "genes": {}}
    for g in genes:
        lam = [chart.place(t).tolist() for t in by_gene[g]]
        moves = []
        for i in rng.choice(len(by_gene[g]), min(3, len(by_gene[g])), replace=False):
            tree = by_gene[g][i]
            lam0 = chart.place(tree)
            for kind, moved, r in moves_of(tree, chart, tt0):
                d = chart.place(moved) - lam0
                moves.append({"kind": kind, "dl1": float(d[0]), "dl2": float(d[1])})
        rec["genes"][g] = {"lam": lam, "moves": moves}
        print(f"chart {c} gene {g}: {len(lam)} elites, {len(moves)} moves, {round(time.time() - t0)} s", flush=True)
    out["charts"].append(rec)
    json.dump(out, open(OUT, "w"))
print("done", flush=True)
