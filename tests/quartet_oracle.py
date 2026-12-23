"""An independent evaluation of a quartet column, for tests only.

The quartet reference (``hifuku.metric.quartet_reference``) reads a quartet
from one postorder pass of bit masks.  This module reads the same quartet from
leaf-to-leaf path lengths, by a different method, and shares no code with the
reference:

- The lowest common ancestor (LCA) of two leaves comes from an Euler tour of
  the tree and a range-minimum query over the node levels of the tour.
- The path length between two leaves is ``D(u) + D(v) - 2 D(lca(u, v))``,
  where ``D`` is the sum of the edge lengths from the root to a node.
- The four-point condition gives the topology.  For a quartet with topology
  ab|cd, ``d(a,b) + d(c,d)`` is the smallest of the three pair sums.  The
  other two sums are equal, and each is larger by twice the central length.
  The smallest sum is the sum of the four pendant lengths.

All arithmetic is exact, in ``fractions.Fraction``.  Each float64 edge length
converts to a fraction without error.  So the oracle gives the exact central
and pendant lengths of the float64 tree, and a central length of exactly zero
identifies an unresolved quartet without a tolerance.

Ref: estabrook1985comparison (quartets and their inherited subtrees, p. 196).
"""
from __future__ import annotations

from fractions import Fraction


class QuartetOracle:
    """The exact path lengths between the leaves of one tree.

    Parameters
    ----------
    tree : HifukuTree
        A tree with ``global_leaf_indices`` set.
    """

    def __init__(self, tree):
        self.tree = tree
        n_nodes = int(tree.n_nodes)
        root = int(tree.root)
        left = [int(v) for v in tree.left_child]
        right = [int(v) for v in tree.right_child]

        # The depth D of each node: the exact sum of the edge lengths from the
        # root to the node.  The level of each node is its edge count from
        # the root.
        self.depth = [Fraction(0)] * n_nodes
        level = [0] * n_nodes
        # The Euler tour: the node sequence of a depth-first walk that lists a
        # node each time the walk reaches it, on the way down and again after
        # each child.
        self.tour = []
        self.first = [-1] * n_nodes
        stack = [(root, 0)]
        while stack:
            v, next_child = stack.pop()
            if self.first[v] < 0:
                self.first[v] = len(self.tour)
            self.tour.append(v)
            children = [c for c in (left[v], right[v]) if c >= 0]
            if next_child < len(children):
                c = children[next_child]
                self.depth[c] = self.depth[v] + Fraction(float(tree.edge_len[c]))
                level[c] = level[v] + 1
                stack.append((v, next_child + 1))
                stack.append((c, 0))
        self.tour_level = [level[v] for v in self.tour]

        # A sparse table for the range-minimum query.  Entry k of row j is
        # the tour position of the smallest level in the 2**j tour positions
        # from k.
        size = len(self.tour)
        self.table = [list(range(size))]
        width = 1
        while 2 * width <= size:
            prev = self.table[-1]
            row = []
            for k in range(size - 2 * width + 1):
                a, b = prev[k], prev[k + width]
                row.append(a if self.tour_level[a] <= self.tour_level[b] else b)
            self.table.append(row)
            width *= 2

        g = tree.global_leaf_indices
        self.leaf_of = {int(g[i]): i for i in range(int(tree.n_leaves))}

    def lca(self, u: int, v: int) -> int:
        """Return the lowest common ancestor of nodes ``u`` and ``v``."""
        lo, hi = sorted((self.first[u], self.first[v]))
        span = hi - lo + 1
        j = span.bit_length() - 1
        a = self.table[j][lo]
        b = self.table[j][hi - (1 << j) + 1]
        return self.tour[a if self.tour_level[a] <= self.tour_level[b] else b]

    def path_length(self, u: int, v: int) -> Fraction:
        """Return the exact path length between nodes ``u`` and ``v``."""
        return self.depth[u] + self.depth[v] - 2 * self.depth[self.lca(u, v)]

    def column(self, quartet):
        """Return the topology, central length and pendant length of a quartet.

        Parameters
        ----------
        quartet : sequence of int
            Four global taxon indices in ascending order, (a, b, c, d).

        Returns
        -------
        topology : int
            0 for ab|cd, 1 for ac|bd, 2 for ad|bc, and -1 when the exact
            central length is zero.
        central : Fraction
            The exact central length.
        pendant : Fraction
            The exact sum of the four pendant lengths.
        """
        a, b, c, d = (self.leaf_of[int(t)] for t in quartet)
        sums = [self.path_length(a, b) + self.path_length(c, d),
                self.path_length(a, c) + self.path_length(b, d),
                self.path_length(a, d) + self.path_length(b, c)]
        smallest = min(sums)
        largest = max(sums)
        central = (largest - smallest) / 2
        if central == 0:
            return -1, central, smallest
        return sums.index(smallest), central, smallest


def oracle_column(tree, quartet):
    """Return the exact (topology, central, pendant) of one quartet of a tree.

    This builds a :class:`QuartetOracle` for one quartet.  A caller that reads
    many quartets of one tree builds the oracle once and calls its
    :meth:`QuartetOracle.column`.
    """
    return QuartetOracle(tree).column(quartet)
