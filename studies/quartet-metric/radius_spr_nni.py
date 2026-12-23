"""Chart steps of SPR by regraft radius and of NNI by predicted step.

SPR: prune the subtree below node v and regraft it on the edge above node t,
with t drawn at a set edge distance d from the pruned position.  d = 1 gives
the NNI neighbors.  d counts edges in the rooted tree with the root as a node,
so a path through the root counts one edge more than in the unrooted tree.

NNI: every NNI of the tree, with its predicted step share * x_edge / cbar,
where share = S(a, b, c, e) / Q is the share of quartets that the NNI changes.

Charts: the four NCLDV charts with three elites per gene, and GTDB NJ trees
pruned to m = 200 and 800 on the chart of three NJ anchors.
"""
import json, time
from collections import deque
from runs import HERE, new_run
SRC = open(HERE / "move_steps.py").read().split("\nout = {")[0]
exec(SRC)

OUT = new_run("radius_spr_nni") / "radius_spr_nni.json"
RADII = [1, 2, 3, 4, 6, 8, 12, 1000]
SPR_PER_RADIUS = 20
NNI_MAX = 120


def subtree_nodes(tree, v):
    out, stack = set(), [v]
    while stack:
        x = stack.pop()
        out.add(x)
        if x >= tree.n_leaves:
            stack.extend((int(tree.left_child[x]), int(tree.right_child[x])))
    return out


def graft_distances(tree, v):
    """Edge distance from the pruned position to the edge above each valid target."""
    p = int(tree.parent[v])
    s = int(tree.right_child[p]) if int(tree.left_child[p]) == v else int(tree.left_child[p])
    g = int(tree.parent[p])
    gone = subtree_nodes(tree, v) | {p}
    adj = {x: [] for x in range(tree.n_nodes) if x not in gone}
    par = {}
    for x in adj:
        if x == tree.root:
            continue
        y = int(tree.parent[x])
        y = g if y == p else y
        par[x] = y
        adj[x].append(y)
        adj[y].append(x)
    dist = {s: 0, g: 0}
    q = deque([s, g])
    while q:
        x = q.popleft()
        for y in adj[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                q.append(y)
    return {t: min(dist[t], dist[par[t]]) + 1 for t in par if t != s}


def spr_moves(tree, rng):
    m = tree.n_leaves
    size = subtree_sizes(tree)
    prunable = [v for v in range(tree.n_nodes)
                if v != tree.root and int(tree.parent[v]) != tree.root and size[v] <= m - 3]
    for r in RADII:
        made = 0
        while made < SPR_PER_RADIUS:
            v = int(rng.choice(prunable))
            dd = graft_distances(tree, v)
            ring = [t for t, d in dd.items() if d == r] if r < 1000 else list(dd)
            if not ring:
                continue
            t = int(rng.choice(ring))
            made += 1
            yield ev.leaf_move(tree, v, t), {"radius": r, "d": dd[t], "b": int(size[v])}


def nni_moves(tree, cbar, rng):
    m = tree.n_leaves
    Q = comb(m, 4)
    size = subtree_sizes(tree)
    edges = [(u, left) for u in range(tree.n_leaves, tree.n_nodes)
             if u != tree.root and int(tree.parent[u]) != tree.root for left in (True, False)]
    pick = rng.choice(len(edges), min(NNI_MAX, len(edges)), replace=False)
    for i in pick:
        u, left = edges[i]
        p = int(tree.parent[u])
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == u else int(tree.left_child[p])
        mv = int(tree.left_child[u]) if left else int(tree.right_child[u])
        st = int(tree.right_child[u]) if left else int(tree.left_child[u])
        a, b, c = int(size[st]), int(size[mv]), int(size[s])
        e = m - a - b - c
        share = s_count(a, b, c, e) / Q
        x = float(tree.edge_len[u]) / cbar
        yield ev.nni_at(tree, u, left), {"share": share, "x_edge": x, "pred": share * x}


def run(chart, trees, tt):
    recs = []
    for tree in trees:
        lam0 = chart.place(tree)
        t, c = quartet_columns(tree, chart.q)[:2]
        cbar = float(c.mean())
        for kind, gen in (("spr", spr_moves(tree, rng)), ("nni", nni_moves(tree, cbar, rng))):
            for moved, rec in gen:
                _set_global_leaf_indices(moved, tt)
                d = chart.place(moved) - lam0
                rec.update({"kind": kind, "dl1": float(d[0]), "dl2": float(d[1])})
                recs.append(rec)
    return recs


out = {"ncldv": {}, "gtdb": {}}
survey, pts = ev.load_cloud()
tt0 = survey.taxon_table
index = survey.index()
for ci, ch in enumerate(survey.charts):
    anchors = [survey.alignment(lbl).nj_tree for lbl in ch.anchors]
    for a in anchors:
        _set_global_leaf_indices(a, tt0)
    genes = sorted(set(index.filter(index["chart"] == ci)["gene"].to_list()))
    by_gene = {g: [p.tree for p in pts if p.gene == g] for g in genes}
    taxa = ev.common_taxa(anchors + [t for g in genes for t in by_gene[g]])
    chart = Chart(anchors, sample_quartets(taxa, N_SAMPLE))
    for g in genes:
        t0 = time.time()
        trees = [by_gene[g][i] for i in rng.choice(len(by_gene[g]), min(3, len(by_gene[g])), replace=False)]
        out["ncldv"][g] = run(chart, trees, tt0)
        print(f"ncldv {g}: {len(out['ncldv'][g])} moves, {round(time.time() - t0)} s", flush=True)
        json.dump(out, open(OUT, "w"))

tt = TaxonTable()
full = {g: nj_tree(load_alignment(R + g + ".faa", tt), tt, label=g, min_occupancy=0.0) for g in ANCHORS + TESTS}
for g in full.values():
    _set_global_leaf_indices(g, tt)
perm = np.random.default_rng(5).permutation(ev.common_taxa(list(full.values())))
for m in (200, 800):
    t0 = time.time()
    keep = set(int(x) for x in perm[:m])
    pr = {}
    for g, t in full.items():
        p = ev.prune(t, keep)
        _set_global_leaf_indices(p, tt)
        pr[g] = p
    chart = Chart([pr[g] for g in ANCHORS], sample_quartets(ev.common_taxa(list(pr.values())), N_SAMPLE))
    out["gtdb"][str(m)] = run(chart, [pr[g] for g in TESTS], tt)
    print(f"gtdb m={m}: {len(out['gtdb'][str(m)])} moves, {round(time.time() - t0)} s", flush=True)
    json.dump(out, open(OUT, "w"))
print("done", flush=True)
