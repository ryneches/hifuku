"""Remaining measurements: convergence in N, leaf moves, NNI continuity,
realizability of chart geometry, and cost."""
import json
import sys
import time

import numba
import numpy as np
from scipy.stats import spearmanr

numba.set_num_threads(8)
import evaluate as ev
from hifuku.metric import BranchScoreMetric
from runs import new_run

PART = sys.argv[1]
OUT = new_run("convergence_continuity_cost") /f"convergence_continuity_cost_{PART}.json"
BS = BranchScoreMetric(w=0.5)

survey, pts = ev.load_cloud()
taxa_all = None


def scaled_matrix(tree_list, quartets):
    topo, central, pendant, held = ev.tree_columns(tree_list, quartets)
    P = ev.scaled_distributions(topo, central, held)
    return np.sqrt(ev._jsd_matrix(np.ascontiguousarray(P), ev.entropies_bits(P))), topo


def bs(t1, t2):
    return BS(t1, t2)[0]


result = {}

if PART == "convergence":
    sel = ev.stratified(pts, 6, seed=3)
    trees = [p.tree for p in sel]
    taxa = ev.all_taxa(trees)
    t0 = time.time()
    Q_all = ev.sample_quartets(taxa, 10 ** 7)
    D_exh, _ = scaled_matrix(trees, Q_all)
    result["n_exhaustive"] = len(Q_all)
    result["exhaustive_s"] = time.time() - t0
    iu = np.triu_indices(len(trees), 1)
    rows = []
    for N in (128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        for salt in range(4):
            D, _ = scaled_matrix(trees, ev.sample_quartets(taxa, N, salt=salt))
            rel = np.abs(D[iu] - D_exh[iu]) / D_exh[iu]
            rows.append({"N": N, "salt": salt, "rel_err_median": float(np.median(rel)),
                         "rel_err_p95": float(np.percentile(rel, 95)),
                         "rel_err_max": float(rel.max()),
                         "spearman": float(spearmanr(D[iu], D_exh[iu]).statistic)})
        print(N, rows[-1])
    result["rows"] = rows

elif PART == "leafmove":
    rng = np.random.default_rng(4)
    sel = ev.stratified(pts, 3, seed=4)
    trees = [p.tree for p in sel]
    genes = [p.gene for p in sel]
    taxa = ev.all_taxa(trees)
    Q = ev.sample_quartets(taxa, 4096, salt=0)

    def depth_path(tree, a, b):
        anc = {}
        v, d = a, 0
        while v != -1:
            anc[v] = d; v = int(tree.parent[v]); d += 1
        v, d = b, 0
        while v not in anc:
            v = int(tree.parent[v]); d += 1
        return anc[v] + d

    rows = []
    for tree in trees:
        for _ in range(20):
            while True:
                leaf = int(rng.integers(tree.n_leaves))
                p = int(tree.parent[leaf])
                if p == tree.root:
                    continue
                s = int(tree.right_child[p]) if int(tree.left_child[p]) == leaf \
                    else int(tree.left_child[p])
                target = int(rng.integers(tree.n_nodes))
                if target not in (tree.root, leaf, p, s):
                    break
            moved = ev.leaf_move(tree, leaf, target)
            D, topo = scaled_matrix([tree, moved], Q)
            rows.append({"path_edges": depth_path(tree, leaf, target),
                         "quartet": float(D[0, 1]), "branch": float(bs(tree, moved)),
                         "changed_fraction": float(np.mean(topo[0] != topo[1]))})
    # Reference: distances between distinct elites of the same gene.
    ref_q, ref_b = [], []
    for g in sorted(set(genes)):
        group = [p.tree for p in pts if p.gene == g][:40]
        D, _ = scaled_matrix(group, Q)
        iu = np.triu_indices(len(group), 1)
        ref_q.extend(D[iu].tolist())
        ref_b.extend(bs(group[i], group[j]) for i, j in zip(*iu))
    result["rows"] = rows
    result["same_gene_median"] = {"quartet": float(np.median(ref_q)), "branch": float(np.median(ref_b))}

elif PART == "nni":
    rng = np.random.default_rng(6)
    sel = ev.stratified(pts, 2, seed=6)
    taxa = ev.all_taxa([p.tree for p in sel])
    Q = ev.sample_quartets(taxa, 4096, salt=0)
    rows = []
    for p_ in sel:
        tree = p_.tree
        internal = [u for u in range(tree.n_leaves, tree.n_nodes)
                    if u != tree.root and int(tree.parent[u]) != tree.root]
        lengths = np.array([tree.edge_len[u] for u in internal])
        med = float(np.median(lengths[lengths > 0]))
        u = int(rng.choice(internal))
        for mult in (0.0, 1e-3, 1e-2, 0.1, 0.3, 1.0, 3.0):
            a = ev._rebuilt(tree, tree.parent.copy(), tree.left_child.copy(),
                            tree.right_child.copy(), tree.edge_len.copy())
            a.edge_len[u] = mult * med
            b = ev.nni_at(a, u, True)
            D, _ = scaled_matrix([a, b], Q)
            rows.append({"mult": mult, "quartet": float(D[0, 1]), "branch": float(bs(a, b))})
    result["rows"] = rows

elif PART == "geometry":
    rng = np.random.default_rng(8)
    sel = ev.stratified(pts, 12, seed=8)
    trees = [p.tree for p in sel]
    genes = np.array([p.gene for p in sel])
    gene_list = sorted(set(genes))
    taxa = ev.all_taxa(trees)
    index = survey.index()
    charts = [sorted(set(ch.anchors) | set(index.filter(index["chart"] == c)["gene"].to_list()))
              for c, ch in enumerate(survey.charts)]
    presence = ev.gtdb_presence()

    def defects(D):
        n = len(D)
        D2 = D ** 2
        J = np.eye(n) - 1.0 / n
        ev_ = np.linalg.eigvalsh(-0.5 * J @ D2 @ J)
        neg = float(-ev_[ev_ < 0].sum() / np.abs(ev_).sum())
        viol = 0
        for k in range(n):
            viol += int(np.sum(D > D[:, [k]] + D[[k], :] + 1e-12))
        return {"negative_eigen_mass": neg, "triangle_violations": viol,
                "ordered_triples": n * (n - 1) * (n - 2)}

    def defects_or_none(D):
        return None if not np.all(np.isfinite(D)) else defects(D)

    reps = []
    for rep, kind in enumerate(("random 0.05", "random 0.05", "gtdb", "gtdb")):
        keep = (ev.random_pattern(gene_list, taxa, 0.05, rng) if kind.startswith("random")
                else ev.gtdb_pattern(gene_list, taxa, presence, rng))
        pruned = [ev.prune(t, keep[g]) for t, g in zip(trees, genes)]
        charts_out = []
        for cg in charts:
            rows = np.flatnonzero(np.isin(genes, cg))
            sub = [pruned[r] for r in rows]
            m = len(sub)
            shared = set(taxa.tolist())
            for g in cg:
                shared &= keep[g]
            D_chart, _ = scaled_matrix(sub, ev.sample_quartets(np.array(sorted(shared)), 4096))
            D_pair = np.zeros((m, m)); D_bs = np.zeros((m, m))
            held = [set(int(v) for v in t.global_leaf_indices[:t.n_leaves]) for t in sub]
            for i in range(m):
                for j in range(i + 1, m):
                    Qp = ev.sample_quartets(np.array(sorted(held[i] & held[j])), 4096)
                    Dp, _ = scaled_matrix([sub[i], sub[j]], Qp)
                    D_pair[i, j] = D_pair[j, i] = Dp[0, 1]
                    D_bs[i, j] = D_bs[j, i] = bs(sub[i], sub[j])
            try:
                D_bs_common = ev.branch_score_matrix(sub)
            except ValueError:
                D_bs_common = np.full((m, m), np.nan)
            charts_out.append({"pattern": kind, "genes": cg, "trees": m,
                               "shared_taxa": len(shared),
                               "quartet_per_chart": defects(D_chart),
                               "quartet_per_pair": defects(D_pair),
                               "branch_per_pair": defects_or_none(D_bs),
                               "branch_undefined_pairs": int(np.sum(~np.isfinite(D_bs[np.triu_indices(m, 1)]))),
                               "branch_common_taxa": defects_or_none(D_bs_common)})
            print(rep, cg, {k: v for k, v in charts_out[-1].items() if k not in ("genes",)})
        reps.append(charts_out)
    result["reps"] = reps

elif PART == "cost":
    import timeit
    from hifuku.alignment import alignment_from_text, load_alignment
    from hifuku.pruning import log_likelihood
    from hifuku.substitution import lg
    from hifuku.taxa import TaxonTable
    from test_quartet import make_tree, random_topology
    from quartet import quartet_columns, jsd_bits, distributions

    numba.set_num_threads(1)
    model = lg()
    rng = np.random.default_rng(9)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))

    def best(fn, reps=7, number=3):
        return min(timeit.repeat(fn, repeat=reps, number=number)) / number

    cases = []
    real = [p for p in pts if p.gene == "rnapol1"][:2]
    info = survey.alignment("rnapol1")
    aln_real = load_alignment(info.alignment_path, survey.taxon_table)
    cases.append(("ncldv rnapol1", real[0].tree, real[1].tree, aln_real))
    for n_taxa in (512, 2048):
        table = TaxonTable()
        topo = random_topology(n_taxa, rng)
        t1, _ = make_tree(topo, rng, table=table)
        t2, _ = make_tree(random_topology(n_taxa, rng), rng, table=table)
        seqs = "".join(f">t{i}\n{''.join(rng.choice(aa, 300))}\n" for i in range(n_taxa))
        aln = alignment_from_text(seqs, table)
        cases.append((f"synthetic {n_taxa}", t1, t2, aln))

    for name, t1, t2, aln in cases:
        taxa = ev.all_taxa([t1])
        row = {"case": name, "taxa": int(t1.n_leaves), "patterns": int(aln.patterns.shape[1])}
        for N in (1024, 4096):
            Q = ev.sample_quartets(taxa, N)
            quartet_columns(t1, Q)
            row[f"columns_{N}_ms"] = 1e3 * best(lambda: quartet_columns(t1, Q))
            c1 = quartet_columns(t1, Q); c2 = quartet_columns(t2, Q)
            P1 = distributions(c1[0], c1[1]); P2 = distributions(c2[0], c2[1])
            row[f"jsd_{N}_ms"] = 1e3 * best(lambda: jsd_bits(P1, P2).mean())
        BS(t1, t2)
        row["branch_score_pair_ms"] = 1e3 * best(lambda: BranchScoreMetric(w=0.5)(t1, t2))
        log_likelihood(t1, aln, model)
        row["peel_ms"] = 1e3 * best(lambda: log_likelihood(t1, aln, model), reps=5, number=1)
        print(row)
        cases_out = result.setdefault("rows", [])
        cases_out.append(row)

json.dump(result, open(OUT, "w"), indent=1)
