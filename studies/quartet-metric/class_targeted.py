"""Profiles of class-targeted operators, run in parallel over trees.

Predicted chart displacement of an NNI: k * S(a, b, c, e)/Q * x_edge / cbar,
with k fitted on the radius_spr_nni run (PREDICTOR=share), or the
changed-quartet estimate from N_CHANGED quartets of the changed set
(PREDICTOR=changed).  Operators:
  nni_refine   an NNI drawn uniformly among those with predicted displacement < h
  nni_mix      ... with h <= predicted < D
  nni_explore  ... with predicted >= D
  spr_all      an SPR with no radius limit
(each falls back to the NNI nearest the band when the band is empty).
Every operator is applied N_PER times to each tree; the realized moves are
placed on the chart.  NCLDV uses h = W/H_DIV, D = W/D_DIV with W from the
elite_extent run; GTDB uses the anchor triangle, h = 1/(2 H_DIV), D = 1/D_DIV.
Without OUT, the result goes to a new run folder results_class_targeted/<time>/.

Parallel: one task per tree, a fork pool; each worker builds the charts it
needs and limits numba to NUMBA_THREADS threads.
"""
import json, os, sys, time
import multiprocessing as mp
from runs import ELITE_EXTENT, HERE, new_run
SRC = open(HERE / "move_steps.py").read().split("\nout = {")[0]
exec(SRC)

OUT = os.environ.get("OUT")   # default: class_targeted.json in a new run folder, made in __main__
H_DIV = float(os.environ.get("H_DIV", 32))
D_DIV = float(os.environ.get("D_DIV", 16))
K_PRED = 0.38
K_FIT = int(os.environ.get("K_FIT", 0))   # trial NNIs per tree for a per-tree k; 0 uses K_PRED
PREDICTOR = os.environ.get("PREDICTOR", "share")        # share: k*share*x/cbar; changed: changed-quartet estimate
N_CHANGED = int(os.environ.get("N_CHANGED", 256))      # changed quartets per NNI for PREDICTOR=changed
MIX_SHRINK = float(os.environ.get("MIX_SHRINK", 1.0))  # mix band is [h*s, D/s]; NNIs outside it are redrawn
import itertools
N_PER = 40
WORKERS = int(os.environ.get("WORKERS", 10))
NUMBA_THREADS = int(os.environ.get("NUMBA_THREADS", 2))

# ---- data, loaded in the parent before the fork (no numba kernels run here)
J = json.load(open(ELITE_EXTENT))
W = {}
for ch in J["charts"]:
    for g, r in ch["genes"].items():
        lam = np.array(r["lam"])
        W[g] = float(max(np.percentile(lam[:, j], 95) - np.percentile(lam[:, j], 5) for j in (0, 1)))

survey, pts = ev.load_cloud()
tt0 = survey.taxon_table
index = survey.index()
CHARTS = {}     # chart key -> (anchors, taxa)
TASKS = []      # (chart key, label, tree, tt, h, D)
trng = np.random.default_rng(11)
for ci, ch in enumerate(survey.charts):
    anchors = [survey.alignment(lbl).nj_tree for lbl in ch.anchors]
    for a in anchors:
        _set_global_leaf_indices(a, tt0)
    genes = sorted(set(index.filter(index["chart"] == ci)["gene"].to_list()))
    by_gene = {g: [p.tree for p in pts if p.gene == g] for g in genes}
    CHARTS[f"ncldv{ci}"] = (anchors, ev.common_taxa(anchors + [t for g in genes for t in by_gene[g]]))
    for g in genes:
        for i in trng.choice(len(by_gene[g]), min(3, len(by_gene[g])), replace=False):
            TASKS.append((f"ncldv{ci}", g, by_gene[g][i], tt0, W[g] / H_DIV, W[g] / D_DIV))

if "--no-gtdb" not in sys.argv:
    tt = TaxonTable()
    full = {g: nj_tree(load_alignment(R + g + ".faa", tt), tt, label=g, min_occupancy=0.0) for g in ANCHORS + TESTS}
    for t in full.values():
        _set_global_leaf_indices(t, tt)
    perm = np.random.default_rng(5).permutation(ev.common_taxa(list(full.values())))
    for m in (200, 800):
        keep = set(int(x) for x in perm[:m])
        pr = {}
        for g, t in full.items():
            p = ev.prune(t, keep)
            _set_global_leaf_indices(p, tt)
            pr[g] = p
        CHARTS[f"gtdb{m}"] = ([pr[g] for g in ANCHORS], ev.common_taxa(list(pr.values())))
        for g in TESTS:
            TASKS.append((f"gtdb{m}", f"gtdb{m}", pr[g], tt, 1 / 64, 1 / 16))


# ---- worker
_charts = {}


def _init():
    numba.set_num_threads(NUMBA_THREADS)


def get_chart(key):
    if key not in _charts:
        anchors, taxa = CHARTS[key]
        ch = Chart(anchors, sample_quartets(taxa, N_SAMPLE))
        ch.anchors = anchors
        ch.acbar = [float(quartet_columns(a, ch.q)[1].mean()) for a in anchors]
        _charts[key] = ch
    return _charts[key]


# ---- the changed-quartet predictor (derivation:
#      docs/theory/algebra/endres2003metric-estabrook1985comparison-quartet-nni-step.py)
COUNT_VECTORS = [v for v in itertools.product(range(5), repeat=4) if sum(v) == 4
                 and (((v[0] + v[1] == 2) != (v[0] + v[2] == 2)) or v == (1, 1, 1, 1))]


def leaf_globals(tree, v):
    out, stack = [], [v]
    while stack:
        x = stack.pop()
        if x < tree.n_leaves:
            out.append(int(tree.global_leaf_indices[x]))
        else:
            stack.extend((int(tree.left_child[x]), int(tree.right_child[x])))
    return np.array(out, dtype=np.int64)


def changed_sample(groups, n, rng):
    sizes = [len(g) for g in groups]
    w = np.array([np.prod([comb(sizes[i], k) for i, k in enumerate(v)]) for v in COUNT_VECTORS], float)
    picks = rng.choice(len(COUNT_VECTORS), size=n, p=w / w.sum())
    rows = np.empty((n, 4), dtype=np.int64)
    for r, vi in enumerate(picks):
        rows[r] = np.concatenate([rng.choice(groups[i], k, replace=False) for i, k in enumerate(COUNT_VECTORS[vi]) if k])
    return np.sort(rows, axis=1), w.sum()


def changed_prediction(tree, chart, cbar, sq0, u, left, rng):
    """Predicted chart displacement of one NNI from N_CHANGED changed quartets."""
    p = int(tree.parent[u])
    s = int(tree.right_child[p]) if int(tree.left_child[p]) == u else int(tree.left_child[p])
    mv = int(tree.left_child[u]) if left else int(tree.right_child[u])
    st = int(tree.right_child[u]) if left else int(tree.left_child[u])
    A, B, C = leaf_globals(tree, st), leaf_globals(tree, mv), leaf_globals(tree, s)
    held = set(int(g) for g in tree.global_leaf_indices[:tree.n_leaves])
    E = np.array(sorted(held - set(A) - set(B) - set(C)), dtype=np.int64)
    qs, S = changed_sample((A, B, C, E), N_CHANGED, rng)
    moved = ev.nni_at(tree, u, left)
    t0, c0 = quartet_columns(tree, qs, n_chunks=1)[:2]
    t1, c1 = quartet_columns(moved, qs, n_chunks=1)[:2]
    P0, P1 = dist_cbar(t0, c0, cbar), dist_cbar(t1, c1, cbar)
    delta = np.empty(3)
    for j, a in enumerate(chart.anchors):
        ta, ca = quartet_columns(a, qs, n_chunks=1)[:2]
        Pa = dist_cbar(ta, ca, chart.acbar[j])
        delta[j] = (jsd_bits(P1, Pa) - jsd_bits(P0, Pa)).mean() * S / comb(tree.n_leaves, 4)
    return float(np.abs(barycentric(sq0 + delta, chart.d2) - barycentric(sq0, chart.d2)).max())


def nni_table(tree, cbar):
    m = tree.n_leaves
    Q = comb(m, 4)
    size = subtree_sizes(tree)
    rows = []
    for u in range(tree.n_leaves, tree.n_nodes):
        if u == tree.root or int(tree.parent[u]) == tree.root:
            continue
        p = int(tree.parent[u])
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == u else int(tree.left_child[p])
        for left in (True, False):
            mv = int(tree.left_child[u]) if left else int(tree.right_child[u])
            st = int(tree.right_child[u]) if left else int(tree.left_child[u])
            a, b, c = int(size[st]), int(size[mv]), int(size[s])
            e = m - a - b - c
            rows.append((u, left, K_PRED * s_count(a, b, c, e) / Q * float(tree.edge_len[u]) / cbar))
    return rows


def band(rows, lo, hi, rng):
    inside = [r for r in rows if lo <= r[2] < hi]
    if inside:
        return inside[int(rng.integers(len(inside)))], True
    mid = np.sqrt(max(lo, 1e-12) * hi) if np.isfinite(hi) else lo
    return min(rows, key=lambda r: abs(np.log(r[2] + 1e-300) - np.log(mid))), False


def work(i):
    key, label, tree, tt, h, D = TASKS[i]
    rng = np.random.default_rng(1000 + i)
    chart = get_chart(key)
    lam0 = chart.place(tree)
    _, c = quartet_columns(tree, chart.q)[:2]
    rows = nni_table(tree, float(c.mean()))
    k_tree = K_PRED
    if K_FIT:
        # trial NNIs drawn uniformly; k = exp(median(log actual - log predicted))
        ratios = []
        for j in rng.choice(len(rows), min(K_FIT, len(rows)), replace=False):
            u, left, pr = rows[j]
            d = chart.place(ev.nni_at(tree, u, left)) - lam0
            a = float(np.abs(d).max())
            if a > 0 and pr > 0:
                ratios.append(np.log(a) - np.log(pr / K_PRED))
        k_tree = float(np.exp(np.median(ratios)))
        rows = [(u, left, pr / K_PRED * k_tree) for u, left, pr in rows]
    if PREDICTOR == "changed":
        cbar = float(c.mean())
        P = dist_cbar(*quartet_columns(tree, chart.q)[:2], cbar)
        sq0 = np.array([jsd_bits(P, Pa).mean() for Pa in chart.P])
        rows = [(u, left, changed_prediction(tree, chart, cbar, sq0, u, left, rng)) for u, left, _ in rows]
    preds = np.array([r[2] for r in rows])
    rec = {"key": key, "label": label, "h": h, "D": D, "k": k_tree,
           "band_counts": [int((preds < h).sum()), int(((preds >= h) & (preds < D)).sum()), int((preds >= D).sum())],
           "ops": {}}
    bands = {"nni_refine": (0.0, h), "nni_mix": (h * MIX_SHRINK, D / MIX_SHRINK), "nni_explore": (D, np.inf)}
    for op, (lo, hi) in bands.items():
        out = []
        for _ in range(N_PER):
            (u, left, pr), hit = band(rows, lo, hi, rng)
            d = chart.place(ev.nni_at(tree, u, left)) - lam0
            out.append([float(d[0]), float(d[1]), pr, hit])
        rec["ops"][op] = out
    out = []
    while len(out) < N_PER:
        moved, lh = spr_move(tree, tt, rng)
        if not np.isfinite(lh):
            continue
        _set_global_leaf_indices(moved, tt)
        d = chart.place(moved) - lam0
        out.append([float(d[0]), float(d[1]), None, True])
    rec["ops"]["spr_all"] = out
    return rec


if __name__ == "__main__":
    t0 = time.time()
    if OUT is None:
        run = new_run("class_targeted")
        (run / "settings.txt").write_text(
            " ".join(f"{k}={os.environ[k]}" for k in
                     ("H_DIV", "D_DIV", "K_FIT", "PREDICTOR", "N_CHANGED", "MIX_SHRINK",
                      "WORKERS", "NUMBA_THREADS", "NUMBA_THREADING_LAYER") if k in os.environ)
            + (" --no-gtdb" if "--no-gtdb" in sys.argv else "") + "\n")
        OUT = run / "class_targeted.json"
    print(f"{len(TASKS)} trees, {WORKERS} workers x {NUMBA_THREADS} numba threads", flush=True)
    ctx = mp.get_context("fork")
    res = []
    with ctx.Pool(WORKERS, initializer=_init) as pool:
        for r in pool.imap_unordered(work, range(len(TASKS))):
            res.append(r)
            print(f"{len(res)}/{len(TASKS)} {r['label']} {round(time.time() - t0)} s", flush=True)
    json.dump(res, open(OUT, "w"))
    print("done", round(time.time() - t0), "s", flush=True)
