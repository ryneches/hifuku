"""
Tree I/O: iterative Newick parser, array-based tree representation, and
restriction (pruning to a taxon subset).

Data layout (quarimo design pattern, Ref: quarimo)
---------------------------------------------------
Nodes are numbered 0 … n_nodes-1:
  0 … n_leaves-1       leaf nodes, in DFS left-first order
  n_leaves … n_nodes-2 internal nodes (non-root)
  n_nodes-1            root (seed node for unrooted trees)

Per-node arrays (all length n_nodes):
  parent      int32   parent index; -1 for root
  left_child  int32   left child;   -1 for leaves
  right_child int32   right child;  -1 for leaves
  edge_len    float64 edge from node to parent; NaN for root

Multifurcation convention: a k-ary node (k>2) is binarized with
zero-length internal edges; had_multifurcations is set True.

- Ref: quarimo (iterative parser pattern and array layout).
- Ref: minh2020iqtree2 (zero-length branch convention for polytomies).
- Ref: sukumaran2010dendropy (taxon restriction semantics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

import numpy as np
from numba import njit

from hifuku.taxa import TaxonTable

_MASK64: int = 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# Split identity.
#
# An edge cuts the taxa in two, and that bipartition is what a tree is compared
# by.  A tree names its own splits: the value of a clade is built from the
# values of the leaves below it, and the key of a split is that value read the
# same from either side.  The metric compares two trees by their keys but does
# not decide what a key is.

def _collect_subtree_leaves(v, left_child, right_child, n_leaves) -> list[int]:
    """Sorted leaf indices in the subtree of node ``v``."""
    stack = [int(v)]
    leaves: list[int] = []
    while stack:
        node = stack.pop()
        if node < n_leaves:
            leaves.append(node)
        else:
            lc = int(left_child[node])
            rc = int(right_child[node])
            if lc >= 0:
                stack.append(lc)
            if rc >= 0:
                stack.append(rc)
    return sorted(leaves)


def leaf_value(global_index: int) -> int:
    """Well-mixed 64-bit value for a leaf, keyed by its global taxon index.

    Taxon indices are small and consecutive, which is the hardest input for a
    hash to spread.  One round of arithmetic over such an index leaves the
    results in a narrow band: values for neighboring indices then differ by
    small multiples of one constant, and clades built from them collide.  This
    is the SplitMix64 finalizer, three mix rounds of shift, exclusive-or and
    multiply, which spreads consecutive integers over the whole word.

    ntHash draws its per-symbol values from a table of random 64-bit integers
    for the same reason.  A finalizer over the index gives the same spread and
    keeps a run reproducible without carrying a table.

    Ref: mohamadi2016nthash (equation 2, per-symbol values drawn from a seed
         table of random 64-bit integers).
    """
    z = (int(global_index) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def combine_leaf_values(accumulated: int, value: int) -> int:
    """Add one leaf's value into a clade's, as addition modulo 2**64.

    A clade's value has to be built one leaf at a time so that a post-order pass
    fills a whole tree in linear time, which makes it an incremental multiset
    hash: the value of a union is the combination of the two values.

    Addition carries between bit positions, and exclusive-or does not.  Without
    the carry the combination is linear over GF(2), so any 65 leaf values in a
    64-bit word are linearly dependent, sets of leaves whose combined value is
    zero exist, and adding such a set to a clade gives a different clade with
    the same value.  Clarke et al. construct that collision and give the
    additive form as the stronger one: their two constructions differ only in
    carrying or not carrying, which is what separates set-collision resistance
    from multiset-collision resistance.

    Zero is the identity, which is what lets a leaf outside a shared taxon set
    contribute nothing and so restricts a tree without rebuilding it.

    Ref: clarke2003incremental (Definition 1 for the union property; Corollary 1
         and the paragraph after it for the exclusive-or construction and the
         collisions it admits; Corollary 2 for the additive construction).
    """
    return (accumulated + value) & _MASK64


def complement_value(full: int, part: int) -> int:
    """The value of the taxa a clade leaves out.

    An unrooted split names two sides and the key has to read the same from
    either, so a clade is canonicalized against its complement.  Subtraction
    modulo 2**64 undoes :func:`combine_leaf_values` and is its own inverse in
    the sense the canonicalization needs: applying it twice returns the clade.

    ntHash canonicalizes a k-mer the same way, against its reverse complement,
    so that one sequence and its reverse reach one key.

    Ref: mohamadi2016nthash (equation 4, the canonical form of a k-mer).
    """
    return (full - part) & _MASK64


# ---------------------------------------------------------------------------
# Public tree structure

@dataclass
class HifukuTree:
    """
    Unrooted binary phylogenetic tree, stored as parallel numpy arrays.

    Node indices follow the quarimo layout:

    - Leaves occupy indices ``0`` to ``n_leaves - 1``.
    - Non-root internal nodes occupy indices ``n_leaves`` to ``n_nodes - 2``.
    - The root occupies index ``n_nodes - 1``.

    Which leaf holds which index, and which internal node holds which, is not
    fixed by the layout.  Parsing puts the leaves in left-first depth-first
    order and numbers the internal nodes as it goes.  A survey renumbers to one
    shared order instead, because its trees have to be numbered alike to be
    compared, stored and continued, and because a walk rewires nodes in place
    and leaves them wherever its moves put them.  See
    :func:`reference_leaf_order` and :func:`canonical`.

    Parsing binarizes every multifurcation. Each k-ary node (k > 2) becomes
    a chain of binary nodes, joined by zero-length edges.

    Attributes
    ----------
    parent : np.ndarray
        int32, shape (n_nodes,). Parent index of each node. The root has -1.
    left_child : np.ndarray
        int32, shape (n_nodes,). Left child index. Leaf nodes have -1.
    right_child : np.ndarray
        int32, shape (n_nodes,). Right child index. Leaf nodes have -1.
    edge_len : np.ndarray
        float64, shape (n_nodes,). Length of the edge from the node to its
        parent. The root has NaN, because it has no parent edge.
    names : list[str]
        Length n_nodes, one entry per node. Leaf entries hold the taxon
        label. Internal entries hold the empty string. This length equals
        n_nodes, not n_leaves. To get the taxon count, use n_leaves,
        n_taxa, or leaf_labels, not len(names).
    n_nodes : int
        Total number of nodes: leaves, plus internal nodes, plus the root.
    n_leaves : int
        Number of leaf (tip) nodes. This is the taxon count.
    root : int
        Index of the root node. This index always equals n_nodes - 1.
    had_multifurcations : bool
        True if the input Newick string had a polytomy. Parsing binarizes
        every polytomy, so this flag is the only record that one existed.
    global_leaf_indices : np.ndarray or None
        int32, shape (n_nodes,). For leaf nodes 0 to n_leaves - 1, the
        global TaxonTable index of that leaf's taxon. Internal nodes and
        the root hold -1. ``read_tree`` sets this field, and ``restrict``
        carries it forward. Globally consistent CBS clade hashes need this
        field.

    Notes
    -----
    - Ref: quarimo (array layout and iterative parser pattern).
    - Ref: minh2020iqtree2 (zero-length branch convention for polytomies).
    """

    parent: np.ndarray
    left_child: np.ndarray
    right_child: np.ndarray
    edge_len: np.ndarray

    names: list[str]
    n_nodes: int
    n_leaves: int
    root: int
    had_multifurcations: bool = False
    global_leaf_indices: Optional[np.ndarray] = None
    node_order: Optional[np.ndarray] = None
    """int32, shape (n_nodes - n_leaves - 1,). Holds the non-root internal
    nodes in DFS post-order, with each child listed before its parent. The
    Felsenstein peeling traversal uses this order."""

    def compute_node_order(self) -> np.ndarray:
        """
        Compute the non-root internal nodes in DFS post-order.

        This method lists each child before its parent. It walks the tree
        using the left_child and right_child pointers, so the result is
        correct for any node index assignment.

        Returns
        -------
        np.ndarray
            int32, shape (n_nodes - n_leaves - 1,). Non-root internal nodes
            in DFS post-order.
        """
        return _post_order(
            np.ascontiguousarray(self.left_child, dtype=np.int32),
            np.ascontiguousarray(self.right_child, dtype=np.int32),
            int(self.root), int(self.n_leaves), int(self.n_nodes))

    @property
    def leaf_labels(self) -> list[str]:
        """Taxon labels for the leaf nodes, in index order 0 to n_leaves - 1."""
        return [self.names[i] for i in range(self.n_leaves)]

    @property
    def n_taxa(self) -> int:
        """Number of taxa in the tree. This equals n_leaves."""
        return self.n_leaves

    # -- split identity ---------------------------------------------------
    #
    # A split is a property of the tree, so the tree reads its own.  Comparing
    # two trees by their splits belongs to the metric; deciding what a split is
    # does not.

    def _require_global_indices(self) -> np.ndarray:
        if self.global_leaf_indices is None:
            raise ValueError(
                "split identity requires global_leaf_indices; use read_tree to "
                "build the tree.")
        return self.global_leaf_indices

    def full_value(self) -> int:
        """The leaf values of the whole taxon set, combined."""
        g = self._require_global_indices()
        out = 0
        for i in range(self.n_leaves):
            out = combine_leaf_values(out, leaf_value(int(g[i])))
        return out

    def clade_value(self, v: int) -> int:
        """The leaf values below node ``v``, combined.

        Collects the subtree, so the cost is the subtree's size.  A caller that
        wants every node's value sweeps the tree once instead, which
        :meth:`split_lengths` does.
        """
        g = self._require_global_indices()
        if v < self.n_leaves:
            return leaf_value(int(g[v]))
        out = 0
        for leaf in _collect_subtree_leaves(v, self.left_child,
                                            self.right_child, self.n_leaves):
            out = combine_leaf_values(out, leaf_value(int(g[leaf])))
        return out

    def split_key(self, v: int, full: Optional[int] = None) -> int:
        """Bipartition key of the edge above node ``v``.

        The same for a clade and its complement, so it does not depend on where
        the tree is rooted.  ``full`` is :meth:`full_value`, which a caller
        keying many edges computes once.
        """
        if full is None:
            full = self.full_value()
        clade = self.clade_value(v)
        other = complement_value(full, clade)
        return clade if clade < other else other

    def masked_leaf_values(self, shared_labels) -> np.ndarray:
        """Per-leaf values, zero for a leaf outside ``shared_labels``.

        Two trees over different taxon sets are compared on the taxa they share,
        and the comparison reads the subtree each induces on that set.  Zero is
        the identity of :func:`combine_leaf_values`, so a leaf given zero adds
        nothing to any clade above it and the value below a node comes out equal
        to the value below the matching node of ``self.restrict(shared_labels)``.

        Returns
        -------
        np.ndarray
            uint64, shape ``(n_leaves,)``, indexed by leaf position.
        """
        keep = set(shared_labels)
        g = self._require_global_indices()
        out = np.zeros(self.n_leaves, dtype=np.uint64)
        for i in range(self.n_leaves):
            if self.names[i] in keep:
                out[i] = np.uint64(leaf_value(int(g[i])))
        return out

    def split_lengths(self) -> dict[int, float]:
        """Map each unrooted split of the tree to its total branch length.

        This is the vector form of a tree under the branch score: a tree is the
        lengths it assigns to its splits, and two trees are compared by
        comparing those lengths split by split.

        The two root-child edges share a key, because they are the two halves of
        one split, so their lengths sum.  Every other split maps to one edge.
        The map therefore holds ``n_nodes - 2`` entries and describes the
        unrooted tree.

        **The keys are in ascending order, and that order is part of the
        contract.**  A consumer adds the values in the order given, without
        sorting them again, and gets a result that does not depend on the
        rooting.  Rooting the same tree on another edge, or writing the children
        of a node the other way round, visits the nodes in another order, and
        floating-point addition is not associative.  Ascending key order holds a
        sum steady to the last bit, which keeps a tree that sits on a niche
        boundary in one niche.

        The keys come from one compiled post-order sweep, which carries each
        clade's value up to its parent.  Asking each edge for the leaf set below
        it instead collects that subtree, so the work summed to the tree's total
        path length: O(n log n) on a balanced tree and O(n squared) on a
        caterpillar, against O(n) here.  The two agree bit for bit, which
        ``tests/test_split_core.py`` holds them to.

        Ref: kuhner1994branch (the split-length vector a branch score compares).
        """
        keys, lengths = self.split_arrays()
        return dict(zip(keys.tolist(), lengths.tolist()))

    def split_arrays(self):
        """``(keys, lengths)`` of the unrooted splits, sorted by key.

        The array form of :meth:`split_lengths`, holding the same pairs in the
        same order.  A caller comparing two trees matches their keys by
        searching two sorted lists rather than looking each one up in a map.
        """
        from hifuku.split_core import sort_and_group, split_keys_and_lengths

        g = self._require_global_indices()
        # One dtype for each argument, so the sweep compiles once rather than
        # once for every combination a caller happens to hold.
        keys, lengths = split_keys_and_lengths(
            np.ascontiguousarray(self.left_child, dtype=np.int64),
            np.ascontiguousarray(self.right_child, dtype=np.int64),
            np.ascontiguousarray(self.edge_len, dtype=np.float64),
            np.ascontiguousarray(g, dtype=np.int64),
            int(self.n_leaves), int(self.n_nodes))
        keys, lengths, n = sort_and_group(keys, lengths, keys.size)
        return keys[:n], lengths[:n]

    def as_newick(self) -> str:
        """Serialize the tree to a Newick string, with a trailing semicolon."""
        return _arrays_to_newick(self) + ";"

    def write_newick(self, path: Union[str, Path]) -> None:
        """Write the tree to *path* as a UTF-8 Newick file."""
        Path(path).write_text(self.as_newick() + "\n", encoding="utf-8")

    def restrict(self, labels: list[str]) -> "HifukuTree":
        """
        Return a new HifukuTree pruned to the taxa in *labels*.

        Pruning can leave degree-2 internal nodes. This method removes each
        one and adds its edge length to the surviving child's edge.

        Parameters
        ----------
        labels : list[str]
            Taxon labels to keep. Every label must already be a leaf label
            in this tree.

        Returns
        -------
        HifukuTree
            A new, independent tree that contains only the given taxa.

        Raises
        ------
        ValueError
            If a label in *labels* is not a leaf label in this tree.

        Notes
        -----
        - Ref: sukumaran2010dendropy (restriction semantics).
        """
        keep = set(labels)
        missing = keep - set(self.leaf_labels)
        if missing:
            raise ValueError(f"Labels not in tree: {sorted(missing)}")
        new_tree = _restrict_to_arrays(self, keep)
        if self.global_leaf_indices is not None:
            label_to_global = {
                self.names[i]: int(self.global_leaf_indices[i])
                for i in range(self.n_leaves)
            }
            glidx = np.full(new_tree.n_nodes, -1, dtype=np.int32)
            for i in range(new_tree.n_leaves):
                glidx[i] = label_to_global[new_tree.names[i]]
            new_tree.global_leaf_indices = glidx
        return new_tree

    def __repr__(self) -> str:
        return f"HifukuTree(n_taxa={self.n_leaves}, n_nodes={self.n_nodes})"


# ---------------------------------------------------------------------------
# Public I/O

def read_tree(
    source: Union[str, Path],
    taxon_table: TaxonTable,
    *,
    from_string: bool = False,
) -> HifukuTree:
    """
    Parse a Newick tree and register its leaf taxa into *taxon_table*.

    Parameters
    ----------
    source : str or Path
        Path to a Newick file, or a Newick string when *from_string* is True.
    taxon_table : TaxonTable
        Shared global TaxonTable; leaf taxa are registered (added if absent).
    from_string : bool
        If True, treat *source* as a Newick string rather than a file path.

    Returns
    -------
    HifukuTree
        Parsed tree with node_order set in DFS post-order.
    """
    if from_string:
        newick = str(source).strip().rstrip(";")
    else:
        newick = Path(source).read_text(encoding="utf-8").strip().rstrip(";")

    tree = _parse_newick(newick)
    for lbl in tree.leaf_labels:
        taxon_table.require(lbl)
    glidx = np.full(tree.n_nodes, -1, dtype=np.int32)
    for i in range(tree.n_leaves):
        glidx[i] = taxon_table.index_of(tree.names[i])
    tree.global_leaf_indices = glidx
    return tree


# ---------------------------------------------------------------------------
# Label quoting


# Characters that force a label to be single-quoted on output: the structural
# characters, the comment brackets, the quote itself, and any whitespace.
_QUOTE_CHARS = frozenset("()[],:;'") | frozenset(" \t\n\r")


@lru_cache(maxsize=1 << 16)
def _quote_label(name: str) -> str:
    """Return *name* as a Newick label, single-quoted when it holds a character
    the reader would misparse.  A single quote is escaped by doubling it, so the
    result round-trips through ``read_tree``.

    The result is kept for each name.  Every elite of a survey carries the same
    taxon labels, so an archive asks for the same few thousand names once per
    tree."""
    if name and any(c in _QUOTE_CHARS for c in name):
        return "'" + name.replace("'", "''") + "'"
    return name


# ---------------------------------------------------------------------------
# Newick reader

# Byte values the compiled reader tests for.
_B_QUOTE, _B_OPEN, _B_CLOSE, _B_COMMA, _B_SEMI = 39, 40, 41, 44, 59
_B_COLON, _B_LBRACKET, _B_RBRACKET = 58, 91, 93
_B_PLUS, _B_MINUS, _B_POINT, _B_UPPER_E, _B_LOWER_E = 43, 45, 46, 69, 101


@njit(cache=True)
def _is_digit(c):
    return 48 <= c <= 57


@njit(cache=True)
def _stops_unquoted_label(c):
    """True for a byte an unquoted label cannot hold: ``(),;:[]``."""
    return (c == _B_OPEN or c == _B_CLOSE or c == _B_COMMA or c == _B_SEMI
            or c == _B_COLON or c == _B_LBRACKET or c == _B_RBRACKET)


@njit(cache=True)
def _quoted_label_end(buf, p):
    """Index of the quote that closes a quoted label opened at ``p``, or -1.

    The label is ``'(?:[^']|'')*'``: inside it, two quotes stand for one.  A
    run of an odd number of quotes ends the label at its last quote.  A run of
    an even number is read as escaped quotes, and reading goes on.  When the
    text ends before an odd run, the label ends inside the last even run
    instead, one quote before its end, which is where a backtracking regular
    expression finds its match.  With no such run the label is not quoted.
    """
    n = buf.shape[0]
    fallback = -1
    q = p + 1
    while q < n:
        if buf[q] != _B_QUOTE:
            q += 1
            continue
        r = q
        while r < n and buf[r] == _B_QUOTE:
            r += 1
        run = r - q
        if run % 2 == 1:
            return q + run - 1
        fallback = q + run - 2
        q = r
    return fallback


@njit(cache=True)
def _length_end(buf, p):
    """End of the length whose colon is at ``p``, or -1 when none follows.

    The length is ``:[+-]?\\d*\\.?\\d+(?:[eE][+-]?\\d+)?``.  A point that no
    digit follows is not part of it, and neither is an exponent marker that no
    digit follows.  Only ASCII digits are read.
    """
    n = buf.shape[0]
    q = p + 1
    if q < n and (buf[q] == _B_PLUS or buf[q] == _B_MINUS):
        q += 1
    start = q
    while q < n and _is_digit(buf[q]):
        q += 1
    if q + 1 < n and buf[q] == _B_POINT and _is_digit(buf[q + 1]):
        q += 1
        while q < n and _is_digit(buf[q]):
            q += 1
    elif q == start:
        return -1
    if q < n and (buf[q] == _B_UPPER_E or buf[q] == _B_LOWER_E):
        e = q + 1
        if e < n and (buf[e] == _B_PLUS or buf[e] == _B_MINUS):
            e += 1
        if e < n and _is_digit(buf[e]):
            while e < n and _is_digit(buf[e]):
                e += 1
            q = e
    return q


@njit(cache=True)
def _read_newick_arrays(buf):
    """Read newick bytes into node arrays, and spans for the labels and lengths.

    One pass reads the text, in the order a regular expression with these
    alternatives would: a quoted label, a structural character, an unquoted
    label, a length, and a bracketed comment.  A byte that none of them matches
    is skipped.  An open bracket starts a child of the current node, a comma
    starts a sibling, and a close bracket returns to the parent.  A label or a
    length replaces any earlier one on the same node.

    A node with more than two children is then split into a chain that nests to
    the right, with zero-length edges.  The nodes are numbered in left-first
    pre-order: leaves first, then internal nodes, then the root last.

    Returns the parent and child links, the byte span and quoted flag of each
    label, the byte span of each length, a flag for each zero-length edge that a
    split made, the leaf count, whether a polytomy was split, and 1 when a node
    has exactly one child, which the layout cannot hold.

    Ref: quarimo (iterative parser pattern; leaves-first array layout).
    Ref: minh2020iqtree2 (zero-length branch convention for polytomies).
    """
    n = buf.shape[0]
    cap = 1
    for i in range(n):
        if buf[i] == _B_OPEN or buf[i] == _B_COMMA:
            cap += 2
    first_child = np.full(cap, -1, np.int64)
    next_sibling = np.full(cap, -1, np.int64)
    last_child = np.full(cap, -1, np.int64)
    n_children = np.zeros(cap, np.int64)
    label_a = np.full(cap, -1, np.int64)
    label_b = np.full(cap, -1, np.int64)
    label_quoted = np.zeros(cap, np.uint8)
    length_a = np.full(cap, -1, np.int64)
    length_b = np.full(cap, -1, np.int64)
    zero_edge = np.zeros(cap, np.uint8)
    stack = np.empty(cap, np.int64)

    count = 1
    current = 0
    top = 0
    p = 0
    while p < n:
        c = buf[p]
        if c == _B_QUOTE:
            e = _quoted_label_end(buf, p)
            if e >= 0:
                label_a[current], label_b[current] = p, e + 1
                label_quoted[current] = 1
                p = e + 1
                continue
        if c == _B_OPEN:
            stack[top] = current
            top += 1
            child = count
            count += 1
            if n_children[current] == 0:
                first_child[current] = child
            else:
                next_sibling[last_child[current]] = child
            last_child[current] = child
            n_children[current] += 1
            current = child
            p += 1
        elif c == _B_CLOSE:
            if top > 0:
                top -= 1
                current = stack[top]
            p += 1
        elif c == _B_COMMA:
            if top > 0:
                owner = stack[top - 1]
                sibling = count
                count += 1
                next_sibling[last_child[owner]] = sibling
                last_child[owner] = sibling
                n_children[owner] += 1
                current = sibling
            p += 1
        elif c == _B_SEMI:
            p += 1
        elif not _stops_unquoted_label(c):
            q = p
            while q < n and not _stops_unquoted_label(buf[q]):
                q += 1
            label_a[current], label_b[current] = p, q
            label_quoted[current] = 1 if c == _B_QUOTE else 0
            p = q
        elif c == _B_COLON:
            e = _length_end(buf, p)
            if e >= 0:
                length_a[current], length_b[current] = p + 1, e
                p = e
            else:
                p += 1
        elif c == _B_LBRACKET:
            q = p + 1
            while q < n and buf[q] != _B_RBRACKET:
                q += 1
            p = q + 1 if q < n else p + 1
        else:
            p += 1

    # Split each polytomy.  Children c0 to ck become c0 and N(c1, N(c2, ...)).
    had_poly = False
    kids = np.empty(cap, np.int64)
    n_parsed = count
    for v in range(n_parsed):
        k = n_children[v]
        if k <= 2:
            continue
        had_poly = True
        c = first_child[v]
        for i in range(k):
            kids[i] = c
            c = next_sibling[c]
        right = kids[k - 1]
        for i in range(k - 2, 0, -1):
            node = count
            count += 1
            zero_edge[node] = 1
            first_child[node] = kids[i]
            next_sibling[kids[i]] = right
            next_sibling[right] = -1
            last_child[node] = right
            n_children[node] = 2
            right = node
        first_child[v] = kids[0]
        next_sibling[kids[0]] = right
        next_sibling[right] = -1
        last_child[v] = right
        n_children[v] = 2

    # Left-first pre-order: leaves in the order met, internal nodes likewise.
    leaves = np.empty(count, np.int64)
    internals = np.empty(count, np.int64)
    n_leaves = 0
    n_internal = 0
    walk = np.empty(count, np.int64)
    walk[0] = 0
    t = 1
    while t > 0:
        t -= 1
        v = walk[t]
        if n_children[v] == 0:
            leaves[n_leaves] = v
            n_leaves += 1
        elif v != 0:
            internals[n_internal] = v
            n_internal += 1
        k = n_children[v]
        c = first_child[v]
        for i in range(k):
            kids[i] = c
            c = next_sibling[c]
        for i in range(k - 1, -1, -1):
            walk[t] = kids[i]
            t += 1

    n_nodes = n_leaves + n_internal + 1
    index = np.full(count, -1, np.int64)
    for i in range(n_leaves):
        index[leaves[i]] = i
    for i in range(n_internal):
        index[internals[i]] = n_leaves + i
    index[0] = n_nodes - 1

    parent = np.full(n_nodes, -1, np.int32)
    left = np.full(n_nodes, -1, np.int32)
    right_out = np.full(n_nodes, -1, np.int32)
    out_label_a = np.full(n_nodes, -1, np.int64)
    out_label_b = np.full(n_nodes, -1, np.int64)
    out_quoted = np.zeros(n_nodes, np.uint8)
    out_length_a = np.full(n_nodes, -1, np.int64)
    out_length_b = np.full(n_nodes, -1, np.int64)
    out_zero = np.zeros(n_nodes, np.uint8)
    error = 0
    # The root is placed last.  A root with no children is also a leaf, so it is
    # placed twice, and the second placement is the one that holds.
    for part in range(3):
        m = n_leaves if part == 0 else (n_internal if part == 1 else 1)
        for j in range(m):
            v = leaves[j] if part == 0 else (internals[j] if part == 1 else 0)
            i = index[v]
            out_label_a[i], out_label_b[i] = label_a[v], label_b[v]
            out_quoted[i] = label_quoted[v]
            out_length_a[i], out_length_b[i] = length_a[v], length_b[v]
            out_zero[i] = zero_edge[v]
            if n_children[v] == 0:
                continue
            if n_children[v] == 1:
                error = 1
                continue
            lc = index[first_child[v]]
            rc = index[next_sibling[first_child[v]]]
            left[i], right_out[i] = lc, rc
            parent[lc], parent[rc] = i, i
    return (parent, left, right_out, out_label_a, out_label_b, out_quoted,
            out_length_a, out_length_b, out_zero, n_leaves, had_poly, error)


def _parse_newick(newick: str) -> HifukuTree:
    """Parse a newick string into a HifukuTree.

    The compiled reader in :func:`_read_newick_arrays` builds the node arrays.
    The labels and the lengths are then read from the byte spans it returns:
    a quoted label loses its quotes and has each doubled quote made single, a
    label loses the whitespace at its ends, and a length is converted with
    Python's ``float``, which rounds a decimal to the nearest double.
    """
    text = newick.strip().rstrip(";").encode("utf-8")
    (parent, left, right, label_a, label_b, label_quoted, length_a, length_b,
     zero_edge, n_leaves, had_poly, error) = _read_newick_arrays(
        np.frombuffer(text, dtype=np.uint8))
    if error:
        raise IndexError("a newick node has one child, and a node in this "
                         "layout has none or two")
    n_nodes = parent.shape[0]
    names = [""] * n_nodes
    for i in np.flatnonzero(label_a >= 0).tolist():
        label = text[label_a[i]:label_b[i]].decode("utf-8")
        if label_quoted[i]:
            label = label[1:-1].replace("''", "'")
        names[i] = label.strip()
    edge_len = np.full(n_nodes, math.nan)
    edge_len[zero_edge.astype(bool)] = 0.0
    for i in np.flatnonzero(length_a >= 0).tolist():
        edge_len[i] = float(text[length_a[i]:length_b[i]])
    edge_len[n_nodes - 1] = math.nan    # the root has no parent edge
    tree = HifukuTree(parent=parent, left_child=left, right_child=right,
                      edge_len=edge_len, names=names, n_nodes=n_nodes,
                      n_leaves=int(n_leaves), root=n_nodes - 1)
    tree.node_order = tree.compute_node_order()
    tree.had_multifurcations = bool(had_poly)
    return tree


# ---------------------------------------------------------------------------
# Newick writer (iterative, avoids Python recursion limits)

#: The kinds of event in the order a tree is written.
_WRITE_LEAF, _WRITE_OPEN, _WRITE_COMMA, _WRITE_CLOSE = 0, 1, 2, 3


@njit(cache=True)
def _newick_events(left_child, right_child, root):
    """The order in which a tree is written, as ``(node, kind)`` arrays.

    A leaf writes its label and length.  An internal node writes an open
    bracket, then a comma between its children, then a close bracket with its
    own label and length.  The walk follows the child links from the root, left
    child first, so the order depends on the topology and on nothing else.  A
    node with no left child is a leaf.

    A leaf gives one event and an internal node gives three, so three events per
    node is a bound.  The stack holds at most one entry per level of the tree.
    """
    n_nodes = left_child.shape[0]
    node = np.empty(3 * n_nodes, np.int32)
    kind = np.empty(3 * n_nodes, np.int8)
    stack_node = np.empty(n_nodes, np.int64)
    stack_state = np.empty(n_nodes, np.int8)
    stack_node[0], stack_state[0] = root, 0
    top = 1
    k = 0
    while top > 0:
        v = stack_node[top - 1]
        state = stack_state[top - 1]
        if left_child[v] == -1:
            top -= 1
            node[k], kind[k] = v, _WRITE_LEAF
        elif state == 0:
            node[k], kind[k] = v, _WRITE_OPEN
            stack_state[top - 1] = 1
            stack_node[top], stack_state[top] = left_child[v], 0
            top += 1
        elif state == 1:
            node[k], kind[k] = v, _WRITE_COMMA
            stack_state[top - 1] = 2
            stack_node[top], stack_state[top] = right_child[v], 0
            top += 1
        else:
            top -= 1
            node[k], kind[k] = v, _WRITE_CLOSE
        k += 1
    return node[:k], kind[:k]


def _arrays_to_newick(tree: HifukuTree) -> str:
    """
    Serialize a HifukuTree to a Newick string (no trailing semicolon).

    The order of the text comes from the compiled walk in
    :func:`_newick_events`.  The text is assembled in Python, because each
    length is formatted with Python's ``.17g`` float formatting and a result
    digest hashes the exact characters.  A length that is not finite, such as
    the root's, is left out.
    """
    node, kind = _newick_events(
        np.ascontiguousarray(tree.left_child, dtype=np.int32),
        np.ascontiguousarray(tree.right_child, dtype=np.int32),
        int(tree.root))
    names = tree.names
    lengths = [f":{x:.17g}" if math.isfinite(x) else ""
               for x in np.asarray(tree.edge_len, dtype=np.float64).tolist()]
    result: list[str] = []
    append = result.append
    for v, k in zip(node.tolist(), kind.tolist()):
        if k == _WRITE_LEAF:
            append(_quote_label(names[v]) + lengths[v])
        elif k == _WRITE_OPEN:
            append("(")
        elif k == _WRITE_COMMA:
            append(",")
        else:
            append(")" + _quote_label(names[v]) + lengths[v])
    return "".join(result)


# ---------------------------------------------------------------------------
# Restriction

def _restrict_to_arrays(tree: HifukuTree, keep: set[str]) -> HifukuTree:
    """
    Build the subtree that spans only the taxa in *keep*.

    The walk keeps its own stack and writes the node arrays directly, so it
    holds for a tree of any depth and keeps every edge length exact.

    Pruning leaves some internal nodes with one child. This function removes
    each one and adds its edge length to the surviving child.

    Ref: sukumaran2010dendropy (restriction semantics).
    Ref: minh2020iqtree2 (edge lengths add when a node collapses).
    """
    n_leaves = tree.n_leaves
    lc_in, rc_in = tree.left_child, tree.right_child
    el_in = tree.edge_len

    # Pass 1: kept[v] is the number of kept leaves below v. Post-order stack.
    kept = np.zeros(tree.n_nodes, dtype=np.int64)
    stack: list[tuple[int, bool]] = [(tree.root, False)]
    while stack:
        v, ready = stack.pop()
        if v < n_leaves:
            kept[v] = 1 if tree.names[v] in keep else 0
            continue
        if ready:
            kept[v] = kept[lc_in[v]] + kept[rc_in[v]]
        else:
            stack.append((v, True))
            stack.append((int(lc_in[v]), False))
            stack.append((int(rc_in[v]), False))

    if kept[tree.root] == 0:
        raise ValueError("Restriction produced an empty tree")
    if kept[tree.root] < 2:
        raise ValueError(
            f"Restriction kept {int(kept[tree.root])} taxon; a tree needs 2 or more")

    def _edge(v: int) -> float:
        length = float(el_in[v])
        return length if math.isfinite(length) else 0.0

    def _resolve(v: int) -> tuple[int, float]:
        """Descend past each one-child node. Return the node and the summed edge."""
        total = _edge(v)
        while v >= n_leaves:
            lc, rc = int(lc_in[v]), int(rc_in[v])
            l_ok, r_ok = kept[lc] > 0, kept[rc] > 0
            if l_ok and r_ok:
                break
            v = lc if l_ok else rc
            total += _edge(v)
        return v, total

    # Pass 2: the children of each surviving branch point, by old node index.
    root_l, root_r = int(lc_in[tree.root]), int(rc_in[tree.root])
    sides = [s for s in (root_l, root_r) if kept[s] > 0]
    if len(sides) == 1:
        # One side of the root is gone, so the root goes with it. The edge to
        # the absent root has no meaning, so this drops it.
        new_root, _drop = _resolve(sides[0])
    else:
        new_root = tree.root

    children: dict[int, tuple[int, float, int, float]] = {}
    stack2: list[int] = [new_root]
    while stack2:
        v = stack2.pop()
        if v < n_leaves:
            continue
        cl, el = _resolve(int(lc_in[v]))
        cr, er = _resolve(int(rc_in[v]))
        children[v] = (cl, el, cr, er)
        stack2.append(cl)
        stack2.append(cr)

    # Pass 3: quarimo order. Leaves first in left-first DFS order, then the
    # other internal nodes in that same order, then the root.
    leaves: list[int] = []
    internals: list[int] = []
    stack3: list[int] = [new_root]
    while stack3:
        v = stack3.pop()
        if v not in children:
            leaves.append(v)
            continue
        if v != new_root:
            internals.append(v)
        cl, _el, cr, _er = children[v]
        stack3.append(cr)
        stack3.append(cl)

    ordered = leaves + internals + [new_root]
    n_nodes = len(ordered)
    idx = {v: i for i, v in enumerate(ordered)}

    parent = np.full(n_nodes, -1, dtype=np.int32)
    left_child = np.full(n_nodes, -1, dtype=np.int32)
    right_child = np.full(n_nodes, -1, dtype=np.int32)
    edge_len = np.full(n_nodes, math.nan)
    names: list[str] = [""] * n_nodes

    for v in ordered:
        i = idx[v]
        names[i] = tree.names[v].strip()
        if v in children:
            cl, el, cr, er = children[v]
            left_child[i] = idx[cl]
            right_child[i] = idx[cr]
            parent[idx[cl]] = i
            parent[idx[cr]] = i
            edge_len[idx[cl]] = el
            edge_len[idx[cr]] = er

    edge_len[n_nodes - 1] = math.nan  # the root has no parent edge

    out = HifukuTree(
        parent=parent,
        left_child=left_child,
        right_child=right_child,
        edge_len=edge_len,
        names=names,
        n_nodes=n_nodes,
        n_leaves=len(leaves),
        root=n_nodes - 1,
    )
    out.node_order = out.compute_node_order()
    return out




@njit(cache=True)
def _canonical_permutation(left_child, right_child, root, n_leaves, n_nodes):
    """New index of every node, given that leaves keep theirs.

    Internal nodes are numbered in post-order from ``n_leaves``, and the root
    takes the last index.  The walk follows the child pointers, so the answer is
    a function of the topology and of nothing else.

    The traversal visits the left child first.  That is the order of
    ``HifukuTree.compute_node_order`` and of the post-order the device keeps for
    each walker, and the device writes every elite numbered by that post-order.
    The host form and the device form are therefore one form.

    Compiled because it runs once per elite when an archive is finalized, and an
    archive holds as many elites as the survey found.
    """
    new_of = np.arange(n_nodes).astype(np.int64)
    stack_node = np.empty(n_nodes, np.int64)
    stack_done = np.empty(n_nodes, np.uint8)
    stack_node[0], stack_done[0] = root, 0
    top = 1
    nxt = n_leaves
    while top > 0:
        top -= 1
        node, done = stack_node[top], stack_done[top]
        if done:
            if node != root:
                new_of[node] = nxt
                nxt += 1
            continue
        stack_node[top], stack_done[top] = node, 1
        top += 1
        # Right is pushed first, so left is popped first.
        for child in (right_child[node], left_child[node]):
            if child >= n_leaves:
                stack_node[top], stack_done[top] = child, 0
                top += 1
    new_of[root] = n_nodes - 1
    return new_of


@njit(cache=True)
def _post_order(left_child, right_child, root, n_leaves, n_nodes):
    """The non-root internal nodes in left-first post-order.

    The traversal uses an explicit stack, so a deep tree cannot reach a
    recursion limit.  A node is on the stack at most once at a time, so the
    stack never holds more entries than the tree has nodes.  This function is
    compiled because a survey calls it once for each tree that it builds or
    renumbers.
    """
    out = np.empty(max(n_nodes - n_leaves - 1, 0), np.int32)
    stack_node = np.empty(max(n_nodes, 1), np.int64)
    stack_done = np.empty(max(n_nodes, 1), np.uint8)
    stack_node[0], stack_done[0] = root, 0
    top = 1
    k = 0
    while top > 0:
        top -= 1
        node, done = stack_node[top], stack_done[top]
        if done:
            if node != root:
                out[k] = node
                k += 1
            continue
        stack_node[top], stack_done[top] = node, 1
        top += 1
        # Right is pushed first, so left is popped first.
        if right_child[node] >= n_leaves:
            stack_node[top], stack_done[top] = right_child[node], 0
            top += 1
        if left_child[node] >= n_leaves:
            stack_node[top], stack_done[top] = left_child[node], 0
            top += 1
    return out[:k]


@njit(cache=True)
def _renumber_links(parent, left_child, right_child, edge_len, new_of):
    """The four node arrays with node ``old`` moved to ``new_of[old]``.

    Each link names a node, so each link is renamed through ``new_of`` as it
    moves.  A link of -1 names no node and stays -1.
    """
    n_nodes = parent.shape[0]
    p = np.full(n_nodes, -1, np.int32)
    lc = np.full(n_nodes, -1, np.int32)
    rc = np.full(n_nodes, -1, np.int32)
    edge = np.empty(n_nodes, np.float64)
    for old in range(n_nodes):
        new = new_of[old]
        if parent[old] >= 0:
            p[new] = new_of[parent[old]]
        if left_child[old] >= 0:
            lc[new] = new_of[left_child[old]]
        if right_child[old] >= 0:
            rc[new] = new_of[right_child[old]]
        edge[new] = edge_len[old]
    return p, lc, rc, edge


def renumber(tree, new_of):
    """The same tree with node ``old`` moved to index ``new_of[old]``.

    A pure re-indexing: the topology, the taxa and the branch lengths are
    unchanged, and so is every split and every distance.  What changes is which
    integer names which node.
    """
    n_nodes = tree.n_nodes
    new_of = np.ascontiguousarray(new_of, dtype=np.int64)
    parent, lc, rc, edge = _renumber_links(
        np.ascontiguousarray(tree.parent, dtype=np.int32),
        np.ascontiguousarray(tree.left_child, dtype=np.int32),
        np.ascontiguousarray(tree.right_child, dtype=np.int32),
        np.ascontiguousarray(tree.edge_len, dtype=np.float64),
        new_of)
    old_of = np.empty(n_nodes, dtype=np.int64)
    old_of[new_of] = np.arange(n_nodes)
    names = [tree.names[old] for old in old_of]
    out = HifukuTree(parent=parent, left_child=lc, right_child=rc,
                     edge_len=edge, names=names, n_nodes=n_nodes,
                     n_leaves=tree.n_leaves, root=int(new_of[tree.root]))
    glidx = tree.global_leaf_indices
    if glidx is not None and len(glidx) == n_nodes:
        moved = np.full(n_nodes, -1, dtype=np.int32)
        moved[new_of] = np.asarray(glidx)
        out.global_leaf_indices = moved
    out.node_order = out.compute_node_order()
    return out


def reference_leaf_order(tree) -> list:
    """The leaf order every tree of one survey is numbered in.

    A survey needs one leaf order, because the tip partials of a walker are laid
    down once and never re-indexed, so leaf position has to mean the same taxon
    in every tree the survey touches.  The order is the reference tree's own,
    which is the surveyed gene's neighbor-joining tree: parsing puts its leaves
    in left-first depth-first order, the framework stores it, and it does not
    change while a survey runs.

    So the order is a function of the alignment.  It does not depend on which
    alignment a program read first, which is what decides a taxon's global
    index, and it does not depend on which other genes share the framework.
    """
    return list(tree.names[:tree.n_leaves])


def canonical(tree, leaf_names):
    """The same tree under the one numbering every part of the system uses.

    A tree is a topology and a set of branch lengths.  Nothing in that says
    which node is index 0, so an ordering has to be chosen, and every component
    has to choose the same one or two of them will hold one tree and disagree
    about it.  A walk picks a node by drawing an index, so a tree numbered two
    ways walks two ways.

    The form has two halves.  Leaf ``i`` holds ``leaf_names[i]``, which is the
    survey's shared leaf order: every walker's tip partials are laid down once
    in that order and never re-indexed, so leaf position has to mean the same
    taxon in every tree of a survey.  Internal nodes are then numbered in
    post-order with the root last, which is a function of the topology alone.

    Both halves are needed and neither is enough.  Reading a tree back from a
    file gives its leaves in the order the file happened to list them, and a
    walk leaves its internal nodes wherever its moves put them, because
    renumbering after every move would mean a traversal per move.

    This is what an archive holds.  Putting a tree into canonical form when the
    archive is built is what lets that archive be written to a file, read back,
    and continued: the numbering survives because it is derived from the tree
    rather than stored beside it.
    """
    position = {name: i for i, name in enumerate(leaf_names)}
    to_canonical_leaves = np.arange(tree.n_nodes, dtype=np.int64)
    for leaf in range(tree.n_leaves):
        to_canonical_leaves[leaf] = position[tree.names[leaf]]
    placed = renumber(tree, to_canonical_leaves)
    return renumber(placed, _canonical_permutation(
        np.asarray(placed.left_child, dtype=np.int64),
        np.asarray(placed.right_child, dtype=np.int64),
        int(placed.root), int(placed.n_leaves), int(placed.n_nodes)))
