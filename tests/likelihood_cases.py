"""Random trees and alignments for the likelihood tests, and a float64 reference.

The reference runs Felsenstein pruning in float64 on the float32 transition
matrices that the engines use, so it differs from an engine only by the
rounding of the partial likelihoods.
"""
import numpy as np

from hifuku.alignment import load_alignment
from hifuku.pruning import _leaf_rows, _tip_partials_aa, _tip_partials_dna
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

DNA_SYMBOLS = "ACGTACGTACGTRN-"
AA_SYMBOLS = "ACDEFGHIKLMNPQRSTVWYX"


def random_newick(n_leaves, seed, lengths=(0.01, 0.9)):
    """A random rooted binary tree with branch lengths drawn from ``lengths``."""
    rng = np.random.default_rng(seed)
    pool = [f"t{i}:{rng.uniform(*lengths):.6g}" for i in range(n_leaves)]
    while len(pool) > 1:
        i, j = (int(x) for x in rng.choice(len(pool), 2, replace=False))
        a, b = pool[max(i, j)], pool[min(i, j)]
        for k in sorted((i, j), reverse=True):
            pool.pop(k)
        pool.append(f"({a},{b}):{rng.uniform(*lengths):.6g}")
    return pool[0].rsplit(":", 1)[0] + ";"


def random_case(tmp_path, n_taxa, n_sites, seq_type, seed, lengths=(0.01, 0.9)):
    """A random tree and a random alignment of ``n_sites`` columns."""
    rng = np.random.default_rng(seed + 1)
    symbols = DNA_SYMBOLS if seq_type == "DNA" else AA_SYMBOLS
    rows = ["".join(rng.choice(list(symbols), n_sites)) for _ in range(n_taxa)]
    fasta = tmp_path / f"case{seed}.fasta"
    fasta.write_text("".join(f">t{i}\n{row}\n" for i, row in enumerate(rows)))
    table = TaxonTable()
    tree = read_tree(random_newick(n_taxa, seed, lengths), table, from_string=True)
    return tree, load_alignment(str(fasta), table)


def reference_pattern_log_likelihoods(tree, alignment, model):
    """Float64 pruning without rescaling, on the engines' float32 matrices."""
    rows = _leaf_rows(tree, alignment, model)
    tips = (_tip_partials_dna if alignment.seq_type == "DNA"
            else _tip_partials_aa)(alignment.patterns).astype(np.float64)
    partial = {i: tips[rows[i]] for i in range(tree.n_leaves)}

    def edge(node):
        P = model.p_t(float(tree.edge_len[node])).astype(np.float32)
        return P.astype(np.float64) @ partial[node]

    for k in list(tree.node_order) + [tree.root]:
        partial[k] = edge(int(tree.left_child[k])) * edge(int(tree.right_child[k]))
    freqs = model.freqs.astype(np.float32).astype(np.float64)
    return np.log(freqs @ partial[tree.root])
