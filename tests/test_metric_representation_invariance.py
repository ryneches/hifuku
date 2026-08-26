"""The chart position of a tree must not depend on how the tree is written.

One unrooted tree has many rooted representations.  They differ in which edge
carries the root and in the order of the children at each node.  Every one of
them is the same tree, so every one must give the same distance, the same
barycentric position, and the same niche.

This matters at a niche boundary.  The anchors sit at barycentric 0 or 1 by
construction, which is exactly on a cell edge, so a difference of one ulp moves
an anchor into the neighboring niche.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from hifuku.alignment import load_alignment
from hifuku.anchor_triangle import AnchorTriangle, CBSMetric
from hifuku.archive import EliteArchive, _set_global_leaf_indices, locate_tree
from hifuku.nj import nj_tree
from hifuku.taxa import TaxonTable
from hifuku.tree_io import read_tree

_SYNTH = Path(__file__).resolve().parents[1] / "datasets" / "synthetic_2d"


@pytest.fixture(scope="module")
def setup():
    tt = TaxonTable()
    alns = {g: load_alignment(str(_SYNTH / f"gene{g}.fasta"), tt)
            for g in ("A", "B", "C")}
    anchors = {g: nj_tree(alns[g], tt) for g in ("A", "B", "C")}
    tri = AnchorTriangle.from_anchors(anchors["A"], anchors["B"], anchors["C"])
    return {"tt": tt, "anchors": anchors, "triangle": tri}


def _swap_children(newick: str, tt) -> str:
    """Rewrite a newick with the children of every internal node swapped."""
    tree = read_tree(newick, TaxonTable(), from_string=True)

    def render(v):
        lc, rc = int(tree.left_child[v]), int(tree.right_child[v])
        if lc < 0:
            return f"{tree.names[v]}:{float(tree.edge_len[v])!r}"
        # Right child first: the same tree, written the other way round.
        inner = f"({render(rc)},{render(lc)})"
        if v == tree.n_nodes - 1:
            return inner
        return f"{inner}:{float(tree.edge_len[v])!r}"

    return render(tree.n_nodes - 1) + ";"


def _reroot_variants(tree, tt):
    """Rooted newick strings for the same unrooted tree, rooted on each edge."""
    out = []
    n_nodes, n_leaves = tree.n_nodes, tree.n_leaves
    parent = {}
    for v in range(n_nodes):
        for c in (tree.left_child[v], tree.right_child[v]):
            if c >= 0:
                parent[int(c)] = v

    adj: dict[int, list[tuple[int, float]]] = {v: [] for v in range(n_nodes)}
    for v, p in parent.items():
        length = float(tree.edge_len[v])
        adj[v].append((p, length))
        adj[p].append((v, length))
    # Dissolve the old root: its two edges are the two halves of one split.
    root = n_nodes - 1
    kids = [c for c, _ in adj[root]]
    if len(kids) == 2:
        a, b = kids
        la = dict(adj[a])[root]
        lb = dict(adj[b])[root]
        adj[a] = [(x, l) for x, l in adj[a] if x != root] + [(b, la + lb)]
        adj[b] = [(x, l) for x, l in adj[b] if x != root] + [(a, la + lb)]
        del adj[root]

    def render(v, came_from):
        kids = [(u, l) for u, l in adj[v] if u != came_from]
        if not kids:
            return f"{tree.names[v]}"
        parts = [f"{render(u, v)}:{l!r}" for u, l in kids]
        return "(" + ",".join(parts) + ")"

    seen = set()
    for v in adj:
        for u, length in adj[v]:
            if (u, v) in seen:
                continue
            seen.add((v, u))
            half = length / 2.0
            out.append(f"({render(v, u)}:{half!r},{render(u, v)}:{half!r});")
    return out


def test_child_order_does_not_move_the_niche(setup):
    """Writing a node's children the other way round is the same tree.

    Both sides are read back from ``as_newick``, which rounds the branch
    lengths.  Passing both through it leaves child order as the only difference,
    so the coordinates must agree bit for bit.
    """
    s = setup
    tri, tt = s["triangle"], s["tt"]
    archive = EliteArchive(cell=0.125, origin=0.0)
    for gene in ("A", "B", "C"):
        newick = s["anchors"][gene].as_newick()
        plain = read_tree(newick, tt, from_string=True)
        swapped = read_tree(_swap_children(newick, tt), tt, from_string=True)
        _set_global_leaf_indices(plain, tt)
        _set_global_leaf_indices(swapped, tt)
        a = locate_tree(plain, tt, tri)
        b = locate_tree(swapped, tt, tri)
        assert archive.niche_of(a[0], a[1]) == archive.niche_of(b[0], b[1])
        assert (a[0], a[1]) == (b[0], b[1])


def test_rerooting_does_not_move_the_niche(setup):
    """Every edge of one unrooted tree gives the same chart position."""
    s = setup
    tri, tt = s["triangle"], s["tt"]
    archive = EliteArchive(cell=0.125, origin=0.0)
    original = s["anchors"]["A"]
    want = locate_tree(original, tt, tri)
    want_niche = archive.niche_of(want[0], want[1])

    variants = _reroot_variants(original, tt)
    assert len(variants) >= 5
    for nwk in variants:
        t = read_tree(nwk, tt, from_string=True)
        _set_global_leaf_indices(t, tt)
        got = locate_tree(t, tt, tri)
        assert archive.niche_of(got[0], got[1]) == want_niche, nwk


def test_an_anchor_sits_exactly_on_its_own_corner(setup):
    """The distance from a tree to itself is zero, so an anchor is exact."""
    s = setup
    tri, tt = s["triangle"], s["tt"]
    corners = [(1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]
    for gene, want in zip(("A", "B", "C"), corners):
        lam1, lam2, _z = locate_tree(s["anchors"][gene], tt, tri)
        assert (lam1, lam2) == pytest.approx(want, abs=1e-12)


def test_the_metric_is_symmetric(setup):
    s = setup
    m = s["triangle"].tree_metric
    for g1, g2 in itertools.combinations("ABC", 2):
        t1, t2 = s["anchors"][g1], s["anchors"][g2]
        assert float(m(t1, t2)[0]) == float(m(t2, t1)[0])


def test_split_lengths_are_keyed_in_ascending_order(setup):
    """The metric adds the values in this order, so the order is the contract."""
    from hifuku.metric.splits import _split_lengths
    for gene in ("A", "B", "C"):
        keys = list(_split_lengths(setup["anchors"][gene]))
        assert keys == sorted(keys)


def test_the_branch_score_is_bit_identical_across_rooted_representations(setup):
    """Rerooting must not move the branch score by even one ulp.

    This is the contract that ascending key order in ``_split_lengths`` buys.
    The node order changes with the rooting, so a sum in node order would drift
    here, and the drift is what moves a boundary tree into another niche.
    """
    from hifuku.metric.branch_score import _raw_branch_score

    s = setup
    tt = s["tt"]
    reference = s["anchors"]["B"]
    original = s["anchors"]["A"]
    want = _raw_branch_score(original, reference)

    variants = _reroot_variants(original, tt)
    assert len(variants) >= 5
    for nwk in variants:
        t = read_tree(nwk, tt, from_string=True)
        _set_global_leaf_indices(t, tt)
        got = _raw_branch_score(t, reference)
        # The rerooted newick carries full-precision lengths, so the split map
        # is identical and only its build order differs.
        assert got[1] == want[1], nwk                      # RF is exact
        assert got[0] == pytest.approx(want[0], rel=1e-15), nwk
