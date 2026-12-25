"""Tests for the neighbor-joining implementation.

Two properties matter beyond correctness.

``nj_tree`` must be a function of its inputs.  The survey plan records alignment
paths and SHA-256 digests, and a worker on another host rebuilds the anchor trees
from them.  A tree that changes between calls breaks that, and it breaks the
content digest of a survey task.

The tree must also be canonical.  The rooted representation controls the node
order of the arrays, which controls the order of the floating-point sums in the
metric.  Two representations of one unrooted tree must give one representation
here, so downstream distances do not move at the last bit.

Ref: saitou1987nj.  The identities are verified in
``docs/theory/algebra/saitou1987nj-neighbor-joining.py``.
"""
from __future__ import annotations

import itertools
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.nj import _neighbor_join, nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

from tests.fixture_inputs import SYNTHETIC_2D as _SYNTH  # noqa: E402


def _caterpillar_distances(n, leaf_len, internal_len):
    """Additive distances for a caterpillar tree on ``n`` leaves.

    Leaves 0 and 1 hang from internal node 0.  Leaves n-2 and n-1 hang from
    internal node n-3.  Each leaf between them hangs from its own node.  This is
    the tree of the SymPy verification script.
    """
    def attach(k):
        if k <= 1:
            return 0
        if k >= n - 2:
            return n - 3
        return k - 1

    D = np.zeros((n, n))
    for a, b in itertools.combinations(range(n), 2):
        lo, hi = sorted((attach(a), attach(b)))
        d = leaf_len[a] + leaf_len[b] + sum(internal_len[k] for k in range(lo, hi))
        D[a, b] = D[b, a] = d
    return D


def _splits(newick, labels):
    """The set of bipartitions of a newick tree, each as a frozenset of labels."""
    tt = TaxonTable()
    for lbl in labels:
        tt.require(lbl)
    tree = read_tree(newick, tt, from_string=True)
    out = set()
    for v in range(tree.n_nodes - 1):
        stack, leaves = [v], []
        while stack:
            nd = stack.pop()
            if nd < tree.n_leaves:
                leaves.append(tree.names[nd])
            else:
                for c in (tree.left_child[nd], tree.right_child[nd]):
                    if c >= 0:
                        stack.append(int(c))
        side = frozenset(leaves)
        other = frozenset(labels) - side
        if 1 < len(side) < len(labels) - 1:
            out.add(min(side, other, key=lambda s: sorted(s)))
    return out


# ---- exactness on an additive matrix ---------------------------------------

def test_recovers_an_additive_tree_topology():
    n = 6
    labels = [f"T{k}" for k in range(n)]
    leaf = [0.11, 0.07, 0.13, 0.05, 0.09, 0.17]
    internal = [0.21, 0.19, 0.23]
    D = _caterpillar_distances(n, leaf, internal)
    got = _splits(_neighbor_join(labels, D), labels)
    want = _splits("(((T0:.1,T1:.1):.1,T2:.1):.1,(T3:.1,(T4:.1,T5:.1):.1):.1);",
                   labels)
    assert got == want


def test_recovers_additive_branch_lengths():
    """On an additive matrix the reconstructed distances match the input."""
    n = 6
    labels = [f"T{k}" for k in range(n)]
    leaf = [0.11, 0.07, 0.13, 0.05, 0.09, 0.17]
    internal = [0.21, 0.19, 0.23]
    D = _caterpillar_distances(n, leaf, internal)

    tt = TaxonTable()
    for lbl in labels:
        tt.require(lbl)
    tree = read_tree(_neighbor_join(labels, D), tt, from_string=True)

    # Path distance between every leaf pair on the reconstructed tree.
    parent_of = {int(tree.left_child[v]): v for v in range(tree.n_nodes)
                 if tree.left_child[v] >= 0}
    parent_of.update({int(tree.right_child[v]): v for v in range(tree.n_nodes)
                      if tree.right_child[v] >= 0})

    def to_root(v):
        out, cur = {}, v
        acc = 0.0
        while cur in parent_of:
            acc += float(tree.edge_len[cur])
            cur = parent_of[cur]
            out[cur] = acc
        return out

    idx = {tree.names[k]: k for k in range(tree.n_leaves)}
    for a, b in itertools.combinations(range(n), 2):
        pa, pb = to_root(idx[labels[a]]), to_root(idx[labels[b]])
        common = set(pa) & set(pb)
        d = min(pa[c] + pb[c] for c in common)
        assert d == pytest.approx(D[a, b], abs=1e-12)


def test_three_taxa_give_a_star():
    labels = ["A", "B", "C"]
    D = np.array([[0.0, 0.3, 0.5], [0.3, 0.0, 0.6], [0.5, 0.6, 0.0]])
    nwk = _neighbor_join(labels, D)
    tt = TaxonTable()
    for lbl in labels:
        tt.require(lbl)
    tree = read_tree(nwk, tt, from_string=True)
    assert tree.n_leaves == 3


# ---- determinism -----------------------------------------------------------

def test_neighbor_join_is_a_function_of_its_inputs():
    n = 6
    labels = [f"T{k}" for k in range(n)]
    D = _caterpillar_distances(n, [0.11, 0.07, 0.13, 0.05, 0.09, 0.17],
                               [0.21, 0.19, 0.23])
    assert len({_neighbor_join(labels, D) for _ in range(16)}) == 1


def test_nj_tree_repeats_exactly_within_one_process():
    """Repeated calls on one alignment give one tree."""
    tt = TaxonTable()
    aln = load_alignment(str(_SYNTH / "geneA.fasta"), tt)
    assert len({nj_tree(aln, tt).as_newick() for _ in range(12)}) == 1


def test_nj_tree_repeats_exactly_across_processes():
    """A worker on another host must rebuild the same anchor tree.

    The second process runs with a string hash seed other than this one's, so
    a tree that depends on set or dict order of strings differs between them.
    """
    path = str(_SYNTH / "geneA.fasta")
    script = textwrap.dedent(f"""
        import sys
        sys.path[:0] = {sys.path!r}
        from hifuku.alignment import load_alignment
        from hifuku.nj import nj_tree
        from hifuku.taxa import TaxonTable
        tt = TaxonTable()
        aln = load_alignment({path!r}, tt)
        print(hash({path!r}))
        print(nj_tree(aln, tt).as_newick())
    """)
    seed = os.environ.get("PYTHONHASHSEED", "")
    other = str((int(seed) + 1) % 2**32) if seed.isdigit() else "1"
    child = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        check=True, env={**os.environ, "PYTHONHASHSEED": other},
    ).stdout.split("\n")
    assert int(child[0]) != hash(path), "the two processes hash strings alike"
    tt = TaxonTable()
    assert child[1] == nj_tree(load_alignment(path, tt), tt).as_newick()


def test_relabeling_taxa_does_not_change_the_topology():
    """The tree depends on the distances, not on the order of the labels."""
    n = 6
    leaf = [0.11, 0.07, 0.13, 0.05, 0.09, 0.17]
    internal = [0.21, 0.19, 0.23]
    D = _caterpillar_distances(n, leaf, internal)
    labels = [f"T{k}" for k in range(n)]

    perm = [3, 0, 5, 1, 4, 2]
    p_labels = [labels[k] for k in perm]
    p_D = D[np.ix_(perm, perm)]

    assert _splits(_neighbor_join(labels, D), labels) == \
           _splits(_neighbor_join(p_labels, p_D), labels)


def test_the_newick_is_canonical_under_input_permutation():
    """One unrooted tree gives one rooted representation, so node order is fixed."""
    n = 6
    D = _caterpillar_distances(n, [0.11, 0.07, 0.13, 0.05, 0.09, 0.17],
                               [0.21, 0.19, 0.23])
    labels = [f"T{k}" for k in range(n)]
    perm = [3, 0, 5, 1, 4, 2]
    assert _neighbor_join(labels, D) == \
           _neighbor_join([labels[k] for k in perm], D[np.ix_(perm, perm)])
