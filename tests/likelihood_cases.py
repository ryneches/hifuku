"""Models, random trees and alignments for the likelihood tests, and a float64 reference.

The reference runs Felsenstein pruning in float64 on the float32 transition
matrices that the engines use, with the model's float64 state frequencies, so
it differs from an engine only by rounding.
"""
import numpy as np

from hifuku.alignment import load_alignment
from hifuku.pruning import _leaf_rows, _tip_partials_aa, _tip_partials_dna
from hifuku.substitution import gtr, jc69, lg
from hifuku.synthetic_trees import random_newick
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

DNA_SYMBOLS = "ACGTACGTACGTRN-"
AA_SYMBOLS = "ACDEFGHIKLMNPQRSTVWYX"


def custom_gtr():
    """GTR with unequal exchange rates and unequal state frequencies."""
    return gtr(np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.8]),
               np.array([0.3, 0.2, 0.25, 0.25]))


#: The models the likelihood tests run, each with the sequence type it fits.
MODELS = {"jc69": (jc69, "DNA"), "gtr": (custom_gtr, "DNA"), "lg": (lg, "AA")}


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
    return np.log(model.freqs.astype(np.float64) @ partial[tree.root])
