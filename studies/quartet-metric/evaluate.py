"""Compare the quartet Jensen-Shannon distance with the branch-score metric.

The functions here read elite trees from a survey file, compute the matrix of
distances under both metrics, and prune trees to imitate missing taxa.  They
are exploration code for the quartet metric study.

Every step is linear in the number of trees times the number of quartets,
except the distance matrix, which is quadratic in the number of trees.  The
callers keep the number of trees in the hundreds.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from quartet import distributions, quartet_columns, sample_quartets  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NCLDV_RUN = (ROOT / "studies" / "ncldv-ordination" / "results_survey"
             / "20261218T181649Z-all-anchors" / "ncldv_ordination.h5")
GTDB_AR = (ROOT / "studies" / "gtdb-archaea" / "results_download"
           / "20260902T054852Z" / "ar")


# -- loading ----------------------------------------------------------------

def load_cloud(path=NCLDV_RUN):
    """Return the survey and its elite points."""
    from hifuku.survey_io import Survey
    survey = Survey.load(path, verify=False)
    return survey, survey.points()


def alignment_lengths(survey) -> dict:
    """Return the number of sites of each gene's alignment."""
    from hifuku.alignment import load_alignment
    from hifuku.taxa import TaxonTable
    out = {}
    for info in survey.alignments:
        out[info.label] = int(load_alignment(info.alignment_path, TaxonTable()).n_sites)
    return out


def stratified(points, per_gene: int, seed: int) -> list:
    """Return up to ``per_gene`` points of each gene, drawn without replacement."""
    rng = np.random.default_rng(seed)
    by_gene = {}
    for p in points:
        by_gene.setdefault(p.gene, []).append(p)
    out = []
    for gene in sorted(by_gene):
        group = by_gene[gene]
        idx = rng.choice(len(group), size=min(per_gene, len(group)), replace=False)
        out.extend(group[i] for i in sorted(idx))
    return out


# -- distance matrices -------------------------------------------------------

def tree_distributions(trees, lengths, quartets) -> np.ndarray:
    """Return the quartet distributions of each tree, shape (n, N, 3).

    A quartet with a taxon that the tree lacks gets the uniform distribution,
    the same as an unresolved quartet.
    """
    n, N = len(trees), len(quartets)
    out = np.full((n, N, 3), 1.0 / 3.0)
    for i, (tree, L) in enumerate(zip(trees, lengths)):
        held = set(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])
        mask = np.array([all(int(t) in held for t in q) for q in quartets],
                        dtype=bool)
        if mask.any():
            topo, central, _ = quartet_columns(tree, quartets[mask])
            out[i, mask] = distributions(topo, central * float(L))
    return out


@numba.njit(parallel=True, cache=False)
def _jsd_matrix(P, H):
    n, N, _ = P.shape
    D2 = np.zeros((n, n))
    inv_ln2 = 1.0 / np.log(2.0)
    for i in numba.prange(n):
        for j in range(i + 1, n):
            acc = 0.0
            for q in range(N):
                hm = 0.0
                for k in range(3):
                    m = 0.5 * (P[i, q, k] + P[j, q, k])
                    if m > 0.0:
                        hm -= m * np.log(m)
                v = hm * inv_ln2 - 0.5 * (H[i, q] + H[j, q])
                if v > 0.0:
                    acc += v
            D2[i, j] = acc / N
            D2[j, i] = acc / N
    return D2


# -- the scaled and Poisson-count forms ---------------------------------------
#
# Derived in docs/theory/algebra/endres2003metric-tavare1986-quartet-scale-and-rate.py.

# The count at which a relative change of central length moves the quartet
# distribution the most: the maximum of x^2 I_x.
X_STAR = 1.7737363239205020


def tree_columns(trees, quartets):
    """Return the quartet columns of each tree, stacked.

    Returns (topology, central, pendant, held), each of shape (n, N).  A
    quartet with a taxon that the tree lacks has topology -1, zero lengths,
    and held False.
    """
    n, N = len(trees), len(quartets)
    topo = np.full((n, N), -1, dtype=np.int8)
    central = np.zeros((n, N))
    pendant = np.zeros((n, N))
    held = np.zeros((n, N), dtype=bool)
    for i, tree in enumerate(trees):
        have = set(int(v) for v in tree.global_leaf_indices[:tree.n_leaves])
        mask = np.array([all(int(t) in have for t in q) for q in quartets],
                        dtype=bool)
        held[i] = mask
        if mask.any():
            topo[i, mask], central[i, mask], pendant[i, mask] = \
                quartet_columns(tree, quartets[mask])
    return topo, central, pendant, held


def mean_over_held(values, held) -> np.ndarray:
    """Return the mean of each row over the quartets the tree holds."""
    count = np.maximum(held.sum(axis=1), 1)
    return np.where(held, values, 0.0).sum(axis=1) / count


def scaled_distributions(topo, central, held, s: float = X_STAR,
                         pendant=None) -> np.ndarray:
    """Return the distributions at x = s * c / D, with D a mean length of the tree.

    Without ``pendant``, D is the tree's mean central length cbar.  With
    ``pendant``, D is the tree's mean total quartet length sbar, the mean of
    central + pendant over the quartets held.
    """
    lengths = central if pendant is None else central + pendant
    D = mean_over_held(lengths, held)
    x = np.where(D[:, None] > 0.0, s * central / np.where(D > 0.0, D, 1.0)[:, None], 0.0)
    out = np.empty(topo.shape + (3,))
    for i in range(topo.shape[0]):
        out[i] = distributions(topo[i], x[i])
    return out


def _normal_jsd_table(delta_max: float = 12.0, n: int = 4801):
    """Return the JSD in bits between N(0, 1) and N(delta, 1), on a grid of delta."""
    deltas = np.linspace(0.0, delta_max, n)
    y = np.linspace(-12.0, delta_max + 12.0, 20001)
    dy = y[1] - y[0]
    p = np.exp(-0.5 * y * y) / np.sqrt(2.0 * np.pi)
    out = np.empty(n)
    for i, d in enumerate(deltas):
        q = np.exp(-0.5 * (y - d) ** 2) / np.sqrt(2.0 * np.pi)
        m = 0.5 * (p + q)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = 0.5 * np.where(p > 0, p * np.log(p / m), 0.0) \
                + 0.5 * np.where(q > 0, q * np.log(q / m), 0.0)
        out[i] = t.sum() * dy / np.log(2.0)
    return deltas, out


_DELTAS, _NORMAL_JSD = _normal_jsd_table()

# Below this count, the Poisson JSD is summed term by term.  Above it, sqrt(K)
# is close to N(sqrt(x), 1/4), and the JSD is read from the normal table at
# delta = 2 |sqrt(x1) - sqrt(x2)|.
POISSON_EXACT_BELOW = 30.0


@numba.njit(cache=False)
def _poisson_jsd_bits(x1, x2, deltas, table):
    delta = 2.0 * abs(np.sqrt(x1) - np.sqrt(x2))
    if delta >= deltas[-1]:
        return table[-1]
    if min(x1, x2) >= POISSON_EXACT_BELOW:
        step = deltas[1] - deltas[0]
        j = int(delta / step)
        w = delta / step - j
        return (1.0 - w) * table[j] + w * table[j + 1]
    hi = max(x1, x2)
    kmax = int(hi + 12.0 * np.sqrt(hi) + 20.0)
    total = 0.0
    for k in range(kmax + 1):
        lp = -x1 + (k * np.log(x1) if x1 > 0.0 else (0.0 if k == 0 else -np.inf)) \
            - math.lgamma(k + 1.0)
        lq = -x2 + (k * np.log(x2) if x2 > 0.0 else (0.0 if k == 0 else -np.inf)) \
            - math.lgamma(k + 1.0)
        p = np.exp(lp)
        q = np.exp(lq)
        m = 0.5 * (p + q)
        if p > 0.0:
            total += 0.5 * p * np.log(p / m)
        if q > 0.0:
            total += 0.5 * q * np.log(q / m)
    return max(total / np.log(2.0), 0.0)


@numba.njit(parallel=True, cache=False)
def _poisson_matrix(topo, x, deltas, table):
    n, N = x.shape
    D2 = np.zeros((n, n))
    inv_ln2 = 1.0 / np.log(2.0)
    for i in numba.prange(n):
        for j in range(i + 1, n):
            acc = 0.0
            for q in range(N):
                t1 = topo[i, q]
                t2 = topo[j, q]
                if t1 == t2 or t1 < 0 or t2 < 0:
                    acc += _poisson_jsd_bits(x[i, q], x[j, q], deltas, table)
                else:
                    a = np.exp(-x[i, q])
                    b = np.exp(-x[j, q])
                    k = 0.0
                    if a > 0.0:
                        k += 0.5 * a * np.log(2.0 * a / (a + b))
                    if b > 0.0:
                        k += 0.5 * b * np.log(2.0 * b / (a + b))
                    acc += 1.0 - 0.5 * (a + b) + k * inv_ln2
            D2[i, j] = acc / N
            D2[j, i] = acc / N
    return D2


def poisson_matrix(topo, x) -> np.ndarray:
    """Return the matrix of Poisson-count quartet distances.

    ``x`` holds the expected substitution count of each quartet in each tree,
    zero where the quartet is unresolved or not held.
    """
    return np.sqrt(_poisson_matrix(np.ascontiguousarray(topo),
                                   np.ascontiguousarray(x, dtype=np.float64),
                                   _DELTAS, _NORMAL_JSD))


def rate_matrix(s) -> np.ndarray:
    """Return the squared Hellinger distances between Exp(s_i) and Exp(s_j)."""
    s = np.asarray(s, dtype=np.float64)
    return 1.0 - 2.0 * np.sqrt(np.outer(s, s)) / (s[:, None] + s[None, :])


def entropies_bits(P: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(P > 0.0, P * np.log2(P), 0.0)
    return -t.sum(axis=-1)


def quartet_matrix(P: np.ndarray) -> np.ndarray:
    """Return the matrix of quartet distances from stacked distributions."""
    P = np.ascontiguousarray(P, dtype=np.float64)
    return np.sqrt(_jsd_matrix(P, entropies_bits(P)))


def branch_score_matrix(trees, w: float = 0.5) -> np.ndarray:
    """Return the matrix of branch-score distances, on the taxa all trees hold."""
    import warnings
    from hifuku.metric import BranchScoreMetric
    from hifuku.ordination import distances
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return distances(list(trees), BranchScoreMetric(w=w))


def all_taxa(trees) -> np.ndarray:
    held = set()
    for t in trees:
        held.update(int(v) for v in t.global_leaf_indices[:t.n_leaves])
    return np.array(sorted(held), dtype=np.int64)


def common_taxa(trees) -> np.ndarray:
    held = None
    for t in trees:
        s = set(int(v) for v in t.global_leaf_indices[:t.n_leaves])
        held = s if held is None else held & s
    return np.array(sorted(held), dtype=np.int64)


# -- missing taxa ------------------------------------------------------------

def gtdb_presence(path=GTDB_AR) -> np.ndarray:
    """Return the presence matrix of the GTDB archaeal markers.

    Rows are markers and columns are genomes.  A genome is present in a marker
    when its sequence there is not all gaps.  The function reads each file once.
    """
    files = sorted(Path(path).glob("*.faa"))
    rows = []
    for f in files:
        seqs, name, buf = {}, None, []
        for line in f.open():
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(buf)
                name, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
        if name is not None:
            seqs[name] = "".join(buf)
        rows.append({g: s.count("-") < len(s) for g, s in seqs.items()})
    genomes = sorted(set().union(*rows))
    return np.array([[r.get(g, False) for g in genomes] for r in rows], dtype=bool)


def random_pattern(genes, taxa, fraction: float, rng) -> dict:
    """Drop each (gene, taxon) independently with probability ``fraction``."""
    return {g: {int(t) for t in taxa if rng.random() >= fraction} for g in genes}


def gtdb_pattern(genes, taxa, presence: np.ndarray, rng) -> dict:
    """Copy the presence of random GTDB markers and genomes onto genes and taxa."""
    rows = rng.choice(presence.shape[0], size=len(genes), replace=False)
    cols = rng.choice(presence.shape[1], size=len(taxa), replace=False)
    block = presence[np.ix_(rows, cols)]
    return {g: {int(t) for t, keep in zip(taxa, block[i]) if keep}
            for i, g in enumerate(genes)}


def _replace_child(lc, rc, parent, old, new):
    if int(lc[parent]) == old:
        lc[parent] = new
    else:
        rc[parent] = new


def _rebuilt(tree, parent, lc, rc, edge_len):
    from hifuku.tree_io import HifukuTree
    out = HifukuTree(parent=parent, left_child=lc, right_child=rc,
                     edge_len=edge_len, names=list(tree.names),
                     n_nodes=tree.n_nodes, n_leaves=tree.n_leaves, root=tree.root)
    out.node_order = out.compute_node_order()
    if tree.global_leaf_indices is not None:
        out.global_leaf_indices = tree.global_leaf_indices.copy()
    return out


def leaf_move(tree, leaf: int, target: int):
    """Move one leaf to the middle of the edge above node ``target``.

    The leaf's parent node goes with it.  Its old sibling joins the old
    grandparent and takes the parent's edge length.  The leaf keeps its own
    edge length.  The parent of the leaf must not be the root, and the target
    must not be the root, the leaf, its parent, or its old sibling.
    """
    parent = tree.parent.copy()
    lc = tree.left_child.copy()
    rc = tree.right_child.copy()
    edge = tree.edge_len.copy()
    p = int(parent[leaf])
    if p == tree.root:
        raise ValueError("the parent of the leaf is the root")
    a, b = int(lc[p]), int(rc[p])
    s = b if a == leaf else a
    if target in (tree.root, leaf, p, s):
        raise ValueError("the target edge is not a valid new place")
    g = int(parent[p])
    parent[s] = g
    _replace_child(lc, rc, g, p, s)
    edge[s] += edge[p]
    t = int(parent[target])
    _replace_child(lc, rc, t, target, p)
    parent[p] = t
    half = edge[target] / 2.0
    edge[p] = half
    edge[target] = half
    parent[target] = p
    lc[p], rc[p] = leaf, target
    return _rebuilt(tree, parent, lc, rc, edge)


def nni_at(tree, u: int, take_left: bool):
    """Return the NNI across the edge above internal node ``u``.

    One child of ``u`` changes place with the sibling of ``u``.  The edge
    above ``u`` keeps its length.  The parent of ``u`` must not be the root,
    because across the root edge the exchange does not change the unrooted
    topology.
    """
    p = int(tree.parent[u])
    if p == tree.root or u < tree.n_leaves or u == tree.root:
        raise ValueError("u must be internal, with a parent that is not the root")
    parent = tree.parent.copy()
    lc = tree.left_child.copy()
    rc = tree.right_child.copy()
    s = int(rc[p]) if int(lc[p]) == u else int(lc[p])
    child = int(lc[u]) if take_left else int(rc[u])
    parent[child] = p
    parent[s] = u
    _replace_child(lc, rc, p, s, child)
    _replace_child(lc, rc, u, child, s)
    return _rebuilt(tree, parent, lc, rc, tree.edge_len.copy())


def prune(tree, keep_global: set):
    """Restrict a tree to the taxa in ``keep_global``."""
    g = tree.global_leaf_indices
    labels = [tree.names[i] for i in range(tree.n_leaves)
              if int(g[i]) in keep_global]
    return tree.restrict(labels)
