"""Check the quartet columns against a method that uses path lengths only.

The reference method reads every leaf-to-leaf path length from the tree.  For a
quartet with topology ab|cd, the four-point condition gives:

- d(a,b) + d(c,d) is the smallest of the three pair sums.
- The other two pair sums are equal, and each is larger by twice the central
  length.
- The Steiner length of the quartet tree is half the sum of the smallest pair
  sum and one of the other pair sums.

The method does not use bit masks or postorder, so it checks the columns
independently.  With unit edge lengths, the same sums give the topology also
where a central path has zero length.

Run:  python -m pytest studies/quartet-metric/test_quartet.py
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hifuku.taxa import TaxonTable  # noqa: E402
from hifuku.tree_io import read_tree  # noqa: E402
from quartet import quartet_columns  # noqa: E402


# -- trees ------------------------------------------------------------------

def _rooted_topologies(leaves):
    """Yield every rooted binary topology on the leaves, as nested tuples."""
    if len(leaves) == 1:
        yield leaves[0]
        return
    *rest, new = leaves
    for t in _rooted_topologies(rest):
        yield from _insert(t, new)


def _insert(t, leaf):
    yield (t, leaf)
    if isinstance(t, tuple):
        left, right = t
        for sub in _insert(left, leaf):
            yield (sub, right)
        for sub in _insert(right, leaf):
            yield (left, sub)


def unrooted_topologies(n):
    """Yield every unrooted binary topology on taxa t0 to t(n-1).

    Each tree is a rooted tree on t1 to t(n-1), with t0 joined at the root.
    """
    names = [f"t{i}" for i in range(n)]
    for t in _rooted_topologies(names[1:]):
        yield (t, names[0])


def newick(t, lengths):
    """Write a nested tuple as Newick.  ``lengths`` gives each edge's length."""
    def walk(x):
        if isinstance(x, tuple):
            body = f"({walk(x[0])},{walk(x[1])})"
        else:
            body = x
        return f"{body}:{next(lengths):.17g}"
    left, right = t
    return f"({walk(left)},{walk(right)});"


def make_tree(t, rng, zero_fraction=0.0, table=None):
    table = table if table is not None else TaxonTable()

    def lengths():
        while True:
            yield 0.0 if rng.random() < zero_fraction else rng.exponential(0.1)
    return read_tree(newick(t, lengths()), table, from_string=True), table


def random_topology(n, rng):
    """A random rooted shape on n taxa, from random joins."""
    nodes = [f"t{i}" for i in range(n)]
    while len(nodes) > 2:
        i, j = sorted(rng.choice(len(nodes), size=2, replace=False))
        b = nodes.pop(j)
        a = nodes.pop(i)
        nodes.append((a, b))
    return (nodes[0], nodes[1])


# -- the reference method ---------------------------------------------------

def leaf_distances(tree, unit=False):
    """Path length between every pair of leaves, by climbing to the root."""
    n = tree.n_leaves
    length = np.ones(tree.n_nodes) if unit else np.nan_to_num(tree.edge_len)
    paths = []
    for leaf in range(n):
        up = {}
        v, acc = leaf, 0.0
        while v != -1:
            up[v] = acc
            if tree.parent[v] != -1:
                acc += length[v]
            v = tree.parent[v]
        paths.append(up)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            # The lowest common ancestor is the first node on j's path that is
            # also on i's path.
            v, acc = j, 0.0
            while v not in paths[i]:
                acc += length[v]
                v = tree.parent[v]
            d[i, j] = d[j, i] = acc + paths[i][v]
    return d


def reference(tree, quartets_global):
    """Topology, central length and pendant length of each quartet."""
    g = tree.global_leaf_indices
    node_of = {int(g[i]): i for i in range(tree.n_leaves)}
    d = leaf_distances(tree)
    du = leaf_distances(tree, unit=True)
    out = []
    for quartet in quartets_global:
        a, b, c, e = (node_of[int(x)] for x in quartet)
        sums = np.array([d[a, b] + d[c, e], d[a, c] + d[b, e], d[a, e] + d[b, c]])
        usums = np.array([du[a, b] + du[c, e], du[a, c] + du[b, e],
                          du[a, e] + du[b, c]])
        topology = int(np.argmin(usums))
        smallest = sums[topology]
        other = np.max(sums)
        central = (other - smallest) / 2.0
        steiner = (smallest + other) / 2.0
        out.append((topology, central, steiner - central))
    return out


def all_quartets(tree):
    g = sorted(int(x) for x in tree.global_leaf_indices[:tree.n_leaves])
    return np.array(list(itertools.combinations(g, 4)), dtype=np.int64)


def check(tree, quartets):
    topology, central, pendant = quartet_columns(tree, quartets)
    for q, (t, c, p) in enumerate(reference(tree, quartets)):
        assert topology[q] == t, (q, topology[q], t)
        assert central[q] == pytest.approx(c, abs=1e-12)
        assert pendant[q] == pytest.approx(p, abs=1e-12)


# -- tests ------------------------------------------------------------------

@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_every_topology(n):
    rng = np.random.default_rng(n)
    for t in unrooted_topologies(n):
        tree, _ = make_tree(t, rng)
        check(tree, all_quartets(tree))


@pytest.mark.parametrize("n", [5, 6, 7])
def test_every_topology_with_zero_length_edges(n):
    rng = np.random.default_rng(100 + n)
    for t in unrooted_topologies(n):
        tree, _ = make_tree(t, rng, zero_fraction=0.4)
        check(tree, all_quartets(tree))


@pytest.mark.parametrize("n,seed", [(40, 1), (97, 2), (200, 3)])
def test_large_random_trees(n, seed):
    rng = np.random.default_rng(seed)
    tree, _ = make_tree(random_topology(n, rng), rng, zero_fraction=0.1)
    g = np.sort(tree.global_leaf_indices[:n])
    quartets = np.array([np.sort(rng.choice(g, size=4, replace=False))
                         for _ in range(3000)])
    check(tree, quartets)


def test_polytomy_gives_zero_central_length():
    table = TaxonTable()
    tree = read_tree("(a:0.1,b:0.2,(c:0.3,d:0.4,e:0.5):0.6);", table,
                     from_string=True)
    q = np.sort(np.array([[table.index_of(x) for x in "acde"]]), axis=1)
    _, central, _ = quartet_columns(tree, q)
    assert central[0] == 0.0


def test_restriction_does_not_change_a_quartet():
    rng = np.random.default_rng(7)
    tree, table = make_tree(random_topology(60, rng), rng)
    keep = [f"t{i}" for i in sorted(rng.choice(60, size=25, replace=False))]
    small = tree.restrict(keep)
    g = np.sort(small.global_leaf_indices[:small.n_leaves])
    quartets = np.array([np.sort(rng.choice(g, size=4, replace=False))
                         for _ in range(2000)])
    full = quartet_columns(tree, quartets)
    part = quartet_columns(small, quartets)
    assert np.array_equal(full[0], part[0])
    np.testing.assert_allclose(full[1], part[1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(full[2], part[2], rtol=0, atol=1e-12)


def test_chunk_count_does_not_change_results():
    rng = np.random.default_rng(11)
    tree, _ = make_tree(random_topology(50, rng), rng)
    quartets = all_quartets(tree)[:5000]
    one = quartet_columns(tree, quartets, n_chunks=1)
    many = quartet_columns(tree, quartets, n_chunks=13)
    for a, b in zip(one, many):
        assert np.array_equal(a, b)


# -- the distance ------------------------------------------------------------

from quartet import QuartetJSMetric, jsd_bits, sample_quartets  # noqa: E402


def _shared_metric(length=1000.0, n=4096):
    return QuartetJSMetric(lambda t: length, n_quartets=n)


def test_distance_to_self_is_zero():
    rng = np.random.default_rng(21)
    tree, _ = make_tree(random_topology(30, rng), rng)
    d, quality = _shared_metric()(tree, tree)
    assert d == 0.0
    assert quality == 1.0


def test_long_central_paths_give_estabrook_counts():
    # With a very long alignment every resolved quartet has f = 1, so d^2 is
    # the fraction of quartets whose types differ (both trees fully resolved).
    rng = np.random.default_rng(22)
    table = TaxonTable()
    t1, _ = make_tree(random_topology(12, rng), rng, table=table)
    t2, _ = make_tree(random_topology(12, rng), rng, table=table)
    metric = QuartetJSMetric(lambda t: 1e9, n_quartets=10_000)
    q = metric.quartets_for(t1, t2)
    a = quartet_columns(t1, q)
    b = quartet_columns(t2, q)
    d, _ = metric.on_quartets(t1, t2, q)
    assert d ** 2 == pytest.approx(np.mean(a[0] != b[0]), abs=1e-9)


def test_triangle_inequality_on_a_fixed_sample():
    rng = np.random.default_rng(23)
    table = TaxonTable()
    trees = []
    for _ in range(6):
        t, _ = make_tree(random_topology(20, rng), rng, zero_fraction=0.1,
                         table=table)
        trees.append(t)
    metric = QuartetJSMetric(lambda t: 300.0, n_quartets=2000)
    q = metric.quartets_for(trees[0], trees[1])
    D = np.array([[metric.on_quartets(a, b, q)[0] for b in trees] for a in trees])
    assert np.allclose(D, D.T)
    for i, j, k in itertools.permutations(range(6), 3):
        assert D[i, j] <= D[i, k] + D[k, j] + 1e-12


def test_distance_is_continuous_through_a_zero_central_edge():
    # ((a,b),(c,d)) and ((a,c),(b,d)) with central length e: as e -> 0 both
    # trees approach the star, and their distance goes to 0.
    def dist(e):
        table = TaxonTable()
        t1 = read_tree(f"((a:0.1,b:0.1):{e},(c:0.1,d:0.1):0.0);", table,
                       from_string=True)
        t2 = read_tree(f"((a:0.1,c:0.1):{e},(b:0.1,d:0.1):0.0);", table,
                       from_string=True)
        return QuartetJSMetric(lambda t: 500.0)(t1, t2)[0]
    values = [dist(e) for e in (1e-2, 1e-3, 1e-4, 1e-5, 0.0)]
    assert values[-1] == 0.0
    assert all(a > b for a, b in zip(values, values[1:]))
    assert values[-2] < 1e-2


def test_sample_is_deterministic_and_exhaustive_when_small():
    taxa = list(range(100, 140))
    a = sample_quartets(taxa, 500, salt=3)
    b = sample_quartets(list(reversed(taxa)), 500, salt=3)
    assert np.array_equal(a, b)
    assert len({tuple(r) for r in a}) == 500
    small = sample_quartets(range(8), 500)
    assert len(small) == 70


def test_unresolved_against_resolved_gives_kappa():
    p = np.array([[1.0, 0.0, 0.0]])
    u = np.full((1, 3), 1.0 / 3.0)
    assert jsd_bits(p, u)[0] == pytest.approx(0.5 * np.log2(3) - 1 / 3, abs=1e-12)


# -- tree operations of the evaluation ---------------------------------------

def _leaves_below(tree, v):
    out, stack = set(), [v]
    while stack:
        x = stack.pop()
        if x < tree.n_leaves:
            out.add(int(tree.global_leaf_indices[x]))
        else:
            stack.extend((int(tree.left_child[x]), int(tree.right_child[x])))
    return out


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_leaf_move_keeps_every_quartet_without_the_leaf(seed):
    from evaluate import leaf_move
    rng = np.random.default_rng(seed)
    tree, _ = make_tree(random_topology(10, rng), rng)
    quartets = all_quartets(tree)
    before = quartet_columns(tree, quartets)
    for leaf in range(tree.n_leaves):
        p = int(tree.parent[leaf])
        if p == tree.root:
            continue
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == leaf \
            else int(tree.left_child[p])
        for target in range(tree.n_nodes):
            if target in (tree.root, leaf, p, s):
                continue
            moved = leaf_move(tree, leaf, target)
            check(moved, quartets)
            after = quartet_columns(moved, quartets)
            g = int(tree.global_leaf_indices[leaf])
            without = ~np.any(quartets == g, axis=1)
            assert np.array_equal(before[0][without], after[0][without])
            assert np.allclose(before[1][without], after[1][without], atol=1e-12)
            assert np.allclose(before[2][without], after[2][without], atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nni_changes_exactly_the_quartets_across_its_edge(seed):
    from evaluate import nni_at
    rng = np.random.default_rng(seed)
    tree, _ = make_tree(random_topology(10, rng), rng)
    quartets = all_quartets(tree)
    before = quartet_columns(tree, quartets)[0]
    everything = _leaves_below(tree, tree.root)
    for u in range(tree.n_leaves, tree.n_nodes):
        if u == tree.root or int(tree.parent[u]) == tree.root:
            continue
        p = int(tree.parent[u])
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == u \
            else int(tree.left_child[p])
        for take_left in (True, False):
            moved = nni_at(tree, u, take_left)
            check(moved, quartets)
            after = quartet_columns(moved, quartets)[0]
            groups = [_leaves_below(tree, int(tree.left_child[u])),
                      _leaves_below(tree, int(tree.right_child[u])),
                      _leaves_below(tree, s)]
            groups.append(everything - groups[0] - groups[1] - groups[2])
            across = np.array([all(sum(int(t) in grp for t in q) == 1 for grp in groups)
                               for q in quartets])
            assert np.array_equal(before != after, across)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nni_changes_the_quartets_of_its_edge(seed):
    """An NNI changes the type or the central length of exactly the quartets
    whose central path gains or loses its edge, plus those that change type.

    With A the child of u that stays, B the child that moves, C the sibling
    of u and E the rest, the edge is on the central path before the move when
    a quartet has two leaves in A and B, and after it when it has two in A
    and C.
    """
    from evaluate import nni_at
    rng = np.random.default_rng(seed)
    tree, _ = make_tree(random_topology(11, rng), rng)
    quartets = all_quartets(tree)
    topo0, central0, _ = quartet_columns(tree, quartets)
    everything = _leaves_below(tree, tree.root)
    for u in range(tree.n_leaves, tree.n_nodes):
        if u == tree.root or int(tree.parent[u]) == tree.root:
            continue
        p = int(tree.parent[u])
        s = int(tree.right_child[p]) if int(tree.left_child[p]) == u \
            else int(tree.left_child[p])
        for take_left in (True, False):
            moving = int(tree.left_child[u]) if take_left else int(tree.right_child[u])
            staying = int(tree.right_child[u]) if take_left else int(tree.left_child[u])
            A, B, C = (_leaves_below(tree, staying), _leaves_below(tree, moving),
                       _leaves_below(tree, s))
            E = everything - A - B - C
            topo1, central1, _ = quartet_columns(nni_at(tree, u, take_left), quartets)
            changed = (topo0 != topo1) | ~np.isclose(central0, central1,
                                                     rtol=1e-12, atol=1e-12)
            expected = []
            for q in quartets:
                n = [sum(int(t) in grp for t in q) for grp in (A, B, C, E)]
                expected.append((n[0] + n[1] == 2) != (n[0] + n[2] == 2)
                                or n == [1, 1, 1, 1])
            assert np.array_equal(changed, np.array(expected))
            a, b, c, e = len(A), len(B), len(C), len(E)
            c2 = lambda x: x * (x - 1) // 2  # noqa: E731
            count = (c2(a + b) * c2(c + e) + c2(a + c) * c2(b + e)
                     - 2 * (c2(a) * c2(e) + a * b * c * e + c2(b) * c2(c)) + a * b * c * e)
            assert int(changed.sum()) == count
